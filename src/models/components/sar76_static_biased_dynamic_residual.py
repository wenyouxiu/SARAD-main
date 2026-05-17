import math

import einops
import torch
from torch import Tensor, nn


class SpatialEncoding(nn.Module):
    def __init__(self, input_size: int, model_size: int, requires_grad: bool = True):
        super().__init__()
        self.se = nn.Parameter(
            torch.randn(1, 1, input_size, model_size),
            requires_grad=requires_grad,
        )

    def forward(self) -> Tensor:
        return self.se


class Embedding(nn.Module):
    def __init__(self, input_size: int, patch_size: int, model_size: int, dropout: float):
        super().__init__()
        self.encoding = nn.Linear(patch_size, model_size)
        self.spatial_encoding = SpatialEncoding(input_size, model_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.encoding(x) + self.spatial_encoding())


class Patching(nn.Module):
    def __init__(self, num_patches: int):
        super().__init__()
        self.num_patches = num_patches

    def forward(self, x: Tensor) -> Tensor:
        return einops.rearrange(x, "b (p s) i -> b p i s", p=self.num_patches)


class Unpatching(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return einops.rearrange(x, "b p i s -> b (p s) i")


class StaticBiasedAttention(nn.Module):
    def __init__(
        self,
        input_size: int,
        model_size: int,
        n_heads: int,
        dropout: float,
        bias: bool,
        is_diagnoal_masked: bool,
    ):
        super().__init__()
        self.model_size = model_size
        self.n_heads = n_heads
        self.head_size = model_size // n_heads
        assert model_size % n_heads == 0, "model_size must be divisible by n_heads"

        self.Q = nn.Linear(model_size, model_size, bias)
        self.K = nn.Linear(model_size, model_size, bias)
        self.V = nn.Linear(model_size, model_size, bias)
        self.linear = nn.Linear(model_size, model_size)
        self.dropout = nn.Dropout(dropout)
        self.is_diagnoal_masked = is_diagnoal_masked

        diag_mask = 1.0 - torch.eye(input_size, input_size).unsqueeze(0).unsqueeze(0)
        self.register_buffer("diag_mask", diag_mask)

    def forward(self, q: Tensor, k: Tensor, v: Tensor, static_graph: Tensor, rho: float) -> tuple[Tensor, Tensor]:
        batch_size, input_size, _ = q.size()

        v = self.V(v).view(batch_size, input_size, self.n_heads, self.head_size)
        q = self.Q(q).view(batch_size, input_size, self.n_heads, self.head_size)
        k = self.K(k).view(batch_size, input_size, self.n_heads, self.head_size)

        scores = torch.einsum("bqhe,bkhe->bhqk", [q, k]) / math.sqrt(self.head_size)
        scores = scores + float(rho) * torch.log(static_graph.unsqueeze(0).clamp_min(1e-6))

        if self.is_diagnoal_masked:
            scores = scores.masked_fill(self.diag_mask == 0, torch.finfo(scores.dtype).min)

        s = torch.softmax(scores, dim=-1)
        s_d = self.dropout(s)
        attention = torch.einsum("bhql,blhd->bqhd", [s_d, v])
        attention = attention.reshape(batch_size, input_size, self.model_size)
        attention = self.linear(attention)
        return attention, s


class StaticBiasedSpatialEncoder(nn.Module):
    def __init__(
        self,
        input_size: int,
        model_size: int,
        feedforward_size: int,
        num_heads: int,
        dropout: float,
        bias: bool,
        is_diagnoal_masked: bool,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.attention = StaticBiasedAttention(
            input_size,
            model_size,
            num_heads,
            dropout,
            bias,
            is_diagnoal_masked,
        )
        self.norm1 = nn.LayerNorm(model_size)
        self.norm2 = nn.LayerNorm(model_size)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_size, feedforward_size, bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_size, model_size, bias),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor, static_graph: Tensor, rho: float) -> tuple[Tensor, Tensor]:
        if x.dim() == 4:
            batch_size, num_patches, input_size, model_size = x.size()
            z = x.view(batch_size * num_patches, input_size, model_size)
        else:
            z = x

        attention, s = self.attention(z, z, z, static_graph, rho)
        z = self.norm1(z + self.dropout(attention))
        z = self.norm2(z + self.feed_forward(z))

        if x.dim() == 4:
            z = z.view(batch_size, num_patches, input_size, model_size)
            s = s.view(batch_size, num_patches, self.num_heads, input_size, input_size)
        return z, s


class Decoder(nn.Module):
    def __init__(self, patch_size: int, model_size: int):
        super().__init__()
        self.ln = nn.LayerNorm(model_size)
        self.linear = nn.Linear(model_size, patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(self.ln(x))


class StaticGraphPrior(nn.Module):
    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        input_size: int,
        rank: int,
        is_diagnoal_masked: bool,
    ):
        super().__init__()
        self.input_size = input_size
        self.is_diagnoal_masked = is_diagnoal_masked
        self.source = nn.Parameter(torch.randn(num_layers, num_heads, input_size, rank) * 0.02)
        self.target = nn.Parameter(torch.randn(num_layers, num_heads, input_size, rank) * 0.02)

    def forward(self) -> Tensor:
        logits = torch.einsum("lhnr,lhmr->lhnm", self.source, self.target)
        logits = logits / math.sqrt(self.source.size(-1))
        if self.is_diagnoal_masked:
            mask = 1.0 - torch.eye(
                self.input_size,
                self.input_size,
                device=logits.device,
                dtype=logits.dtype,
            ).view(1, 1, self.input_size, self.input_size)
            logits = logits.masked_fill(mask == 0, torch.finfo(logits.dtype).min)
        return torch.softmax(logits, dim=-1)


class SAR76StaticBiasedDynamicResidual(nn.Module):
    """SARAD with static-biased attention and dynamic residual drift."""

    def __init__(
        self,
        input_size: int,
        window_size: int,
        model_size: int,
        num_layers: int,
        num_heads: int,
        num_patches: int,
        detector_size: int,
        dropout: float,
        is_diagnoal_masked: bool = False,
        static_rank: int = 8,
        rho: float = 1.0,
    ):
        super().__init__()
        assert num_patches == 2, "Number of patches must be 2."
        self.rho = rho
        feedforward_size = 4 * model_size
        patch_size = window_size // num_patches

        self.patching = Patching(num_patches)
        self.embedding = Embedding(input_size, patch_size, model_size, dropout)
        self.static_prior = StaticGraphPrior(
            num_layers,
            num_heads,
            input_size,
            static_rank,
            is_diagnoal_masked,
        )
        self.encoders = nn.ModuleList(
            [
                StaticBiasedSpatialEncoder(
                    input_size,
                    model_size,
                    feedforward_size,
                    num_heads,
                    dropout,
                    bias=True,
                    is_diagnoal_masked=is_diagnoal_masked,
                )
                for _ in range(num_layers)
            ]
        )
        self.decoder = Decoder(patch_size, model_size)
        self.unpatching = Unpatching()
        self.detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        x_patch = self.patching(x)
        z = self.embedding(x_patch)
        static_graphs = self.static_prior()

        s_all = []
        for layer_idx, encoder in enumerate(self.encoders):
            z, s_layer = encoder(z, static_graphs[layer_idx], self.rho)
            s_all.append(s_layer)
        s_all = torch.stack(s_all, dim=1)

        x_hat = self.unpatching(self.decoder(z))

        s_detached = s_all.detach()
        static_detached = static_graphs.detach()
        residual = torch.relu(s_detached - static_detached.unsqueeze(0).unsqueeze(2))
        dynamic_drift = torch.relu(residual[:, :, 0] - residual[:, :, 1])
        q = dynamic_drift[:, -1].sum(dim=-2)
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        static_target = static_graphs.unsqueeze(0).expand_as(s_all[:, :, 0])
        cohesion_loss = (
            torch.nn.functional.mse_loss(s_all[:, :, 0], static_target, reduction="none").mean(dim=(1, 2, 3, 4))
            + torch.nn.functional.mse_loss(s_all[:, :, 1], static_target, reduction="none").mean(dim=(1, 2, 3, 4))
        )
        sparse_loss = residual.mean(dim=(1, 2, 3, 4, 5))

        return {
            "x_hat": x_hat,
            "s_all": s_all,
            "static_graphs": static_graphs,
            "q": q,
            "q_bar": q_bar,
            "cohesion_loss": cohesion_loss,
            "sparse_loss": sparse_loss,
        }
