import math

import torch
import torch.nn.functional as F
from torch import nn


def _make_group_norm(num_channels: int, max_groups: int = 8) -> nn.GroupNorm:
    groups = min(max_groups, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, num_channels)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        scale = math.log(10000) / max(half_dim - 1, 1)
        freqs = torch.exp(
            torch.arange(half_dim, device=t.device, dtype=torch.float32) * (-scale)
        )
        angles = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([angles.sin(), angles.cos()], dim=1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, time_dim: int) -> None:
        super().__init__()
        self.norm1 = _make_group_norm(in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1)

        self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, out_channels))

        self.norm2 = _make_group_norm(out_channels)
        self.act2 = nn.SiLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1)

        if in_channels == out_channels:
            self.skip = nn.Identity()
        else:
            self.skip = nn.Conv1d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = h + self.time_proj(t_emb).unsqueeze(-1)
        h = self.conv2(self.act2(self.norm2(h)))
        return h + self.skip(x)


class ICDiffADNet(nn.Module):
    """A compact 1D U-Net style denoiser for multivariate time series."""

    def __init__(
        self,
        input_size: int,
        base_channels: int = 64,
        channel_mults: tuple[int, ...] = (1, 2, 4),
        time_dim: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        del dropout  # kept for config compatibility

        self.input_size = input_size
        self.time_dim = time_dim
        self.time_embed = nn.Sequential(
            SinusoidalTimeEmbedding(time_dim),
            nn.Linear(time_dim, time_dim * 2),
            nn.SiLU(),
            nn.Linear(time_dim * 2, time_dim),
        )

        channels = [base_channels * m for m in channel_mults]

        self.input_proj = nn.Conv1d(input_size, channels[0], kernel_size=3, padding=1)

        self.down1 = ResidualBlock1D(channels[0], channels[0], time_dim)
        self.down2 = ResidualBlock1D(channels[0], channels[1], time_dim)
        self.down3 = ResidualBlock1D(channels[1], channels[2], time_dim)

        self.mid1 = ResidualBlock1D(channels[2], channels[2], time_dim)
        self.mid2 = ResidualBlock1D(channels[2], channels[2], time_dim)

        self.up3 = ResidualBlock1D(channels[2] + channels[2], channels[1], time_dim)
        self.up2 = ResidualBlock1D(channels[1] + channels[1], channels[0], time_dim)
        self.up1 = ResidualBlock1D(channels[0] + channels[0], channels[0], time_dim)

        self.output_head = nn.Sequential(
            _make_group_norm(channels[0]),
            nn.SiLU(),
            nn.Conv1d(channels[0], input_size, kernel_size=3, padding=1),
        )

    @staticmethod
    def _downsample(x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool1d(x, kernel_size=2, stride=2, ceil_mode=True)

    @staticmethod
    def _upsample(x: torch.Tensor, target_len: int) -> torch.Tensor:
        return F.interpolate(x, size=target_len, mode="nearest")

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x: [B, W, C] -> [B, C, W]
        x = x.transpose(1, 2)
        t_emb = self.time_embed(t)

        x0 = self.input_proj(x)
        d1 = self.down1(x0, t_emb)
        d2 = self.down2(self._downsample(d1), t_emb)
        d3 = self.down3(self._downsample(d2), t_emb)

        h = self.mid1(self._downsample(d3), t_emb)
        h = self.mid2(h, t_emb)

        h = self._upsample(h, d3.size(-1))
        h = self.up3(torch.cat([h, d3], dim=1), t_emb)

        h = self._upsample(h, d2.size(-1))
        h = self.up2(torch.cat([h, d2], dim=1), t_emb)

        h = self._upsample(h, d1.size(-1))
        h = self.up1(torch.cat([h, d1], dim=1), t_emb)

        h = self.output_head(h)
        return h.transpose(1, 2)


class SNRScheduler(nn.Module):
    """SNR-controlled schedule used for forward diffusion."""

    def __init__(
        self,
        num_steps: int,
        target_snr_db: float = -5.0,
        schedule_power: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.num_steps = int(num_steps)
        self.target_snr_db = float(target_snr_db)
        self.schedule_power = float(schedule_power)
        self.eps = float(eps)

        target_snr = 10.0 ** (self.target_snr_db / 10.0)
        target_alpha_bar = target_snr / (1.0 + target_snr)
        target_alpha_bar = min(max(target_alpha_bar, self.eps), 1.0 - self.eps)

        steps = torch.arange(1, self.num_steps + 1, dtype=torch.float32)
        progress = (steps / self.num_steps).pow(self.schedule_power)
        alpha_bars = target_alpha_bar ** progress
        alpha_bars = alpha_bars.clamp(self.eps, 1.0 - self.eps)
        prev_alpha_bars = torch.cat([torch.ones(1), alpha_bars[:-1]], dim=0)
        alphas = (alpha_bars / prev_alpha_bars).clamp(self.eps, 1.0)
        betas = (1.0 - alphas).clamp(self.eps, 1.0 - self.eps)

        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("alphas", alphas)
        self.register_buffer("betas", betas)

    def _extract(self, values: torch.Tensor, t: torch.Tensor, ndim: int) -> torch.Tensor:
        out = values.index_select(0, t.long() - 1)
        view_shape = [t.size(0)] + [1] * (ndim - 1)
        return out.view(*view_shape)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self._extract(self.alpha_bars, t, x0.ndim)
        return torch.sqrt(alpha_bar_t) * x0 + torch.sqrt(1.0 - alpha_bar_t) * noise

    def predict_x0(self, xt: torch.Tensor, t: torch.Tensor, noise_pred: torch.Tensor) -> torch.Tensor:
        alpha_bar_t = self._extract(self.alpha_bars, t, xt.ndim)
        return (xt - torch.sqrt(1.0 - alpha_bar_t) * noise_pred) / torch.sqrt(alpha_bar_t)

    def ddim_step(self, xt: torch.Tensor, t: torch.Tensor, noise_pred: torch.Tensor) -> torch.Tensor:
        x0_hat = self.predict_x0(xt, t, noise_pred)
        prev_t = (t - 1).clamp_min(1)
        prev_alpha_bar = self._extract(self.alpha_bars, prev_t, xt.ndim)
        prev_alpha_bar = torch.where(
            (t > 1).view(-1, *([1] * (xt.ndim - 1))),
            prev_alpha_bar,
            torch.ones_like(prev_alpha_bar),
        )
        xt_prev = torch.sqrt(prev_alpha_bar) * x0_hat + torch.sqrt(1.0 - prev_alpha_bar) * noise_pred
        return torch.where(
            (t > 1).view(-1, *([1] * (xt.ndim - 1))),
            xt_prev,
            x0_hat,
        )


class SNRImplicitConditioning(nn.Module):
    """Input-adaptive initialization used during reconstruction."""

    def __init__(
        self,
        alpha_bars: torch.Tensor,
        sigma: float = 2.0,
        kernel_size: int = 9,
        delta: float = 1e-6,
    ) -> None:
        super().__init__()
        self.sigma = float(sigma)
        self.kernel_size = int(kernel_size)
        self.delta = float(delta)
        self.register_buffer("alpha_bars", alpha_bars.clone())

    def _gaussian_kernel(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        radius = self.kernel_size // 2
        coords = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
        kernel = torch.exp(-(coords**2) / (2.0 * self.sigma * self.sigma))
        kernel = kernel / kernel.sum()
        return kernel.view(1, 1, -1)

    def lowpass(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, W, C] -> [B, C, W]
        x_t = x.transpose(1, 2)
        kernel = self._gaussian_kernel(x.device, x.dtype).repeat(x_t.size(1), 1, 1)
        smoothed = F.conv1d(
            x_t,
            kernel,
            padding=self.kernel_size // 2,
            groups=x_t.size(1),
        )
        return smoothed.transpose(1, 2)

    def choose_timesteps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_con = self.lowpass(x)
        residual = x - x_con

        signal_energy = x_con.pow(2).sum(dim=(1, 2))
        residual_energy = residual.pow(2).sum(dim=(1, 2))
        isnr = signal_energy / (residual_energy + self.delta)

        mu_sq = x.mean(dim=(1, 2)).pow(2)
        var = x.var(dim=(1, 2), unbiased=False)
        alpha_star = isnr / (isnr + mu_sq + var + self.delta)
        alpha_star = alpha_star.clamp(
            min=float(self.alpha_bars.min().item()),
            max=float(self.alpha_bars.max().item()),
        )

        distances = torch.abs(self.alpha_bars.unsqueeze(0) - alpha_star.unsqueeze(1))
        t_hat = distances.argmin(dim=1) + 1
        return t_hat.long(), alpha_star
