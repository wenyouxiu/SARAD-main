import math
from pathlib import Path
from typing import Optional

import einops
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class SpatialEncoding(nn.Module):
    """Learnable identity vector for each feature/sensor."""

    def __init__(self, input_size: int, model_size: int):
        super().__init__()
        self.encoding = nn.Parameter(torch.randn(1, 1, input_size, model_size))

    def forward(self) -> Tensor:
        return self.encoding


class Patching(nn.Module):
    """[B, W, N] -> [B, P, N, S]"""

    def __init__(self, num_patches: int):
        super().__init__()
        self.num_patches = num_patches

    def forward(self, x: Tensor) -> Tensor:
        return einops.rearrange(x, "b (p s) n -> b p n s", p=self.num_patches)


class Unpatching(nn.Module):
    """[B, P, N, S] -> [B, W, N]"""

    def forward(self, x: Tensor) -> Tensor:
        return einops.rearrange(x, "b p n s -> b (p s) n")


class Embedding(nn.Module):
    """
    Turn one feature patch into a vector, then add feature identity encoding.
    """

    def __init__(self, input_size: int, patch_size: int, model_size: int, dropout: float):
        super().__init__()
        self.value_proj = nn.Linear(patch_size, model_size)
        self.spatial_encoding = SpatialEncoding(input_size, model_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        z = self.value_proj(x)
        z = z + self.spatial_encoding()
        return self.dropout(z)


class Attention(nn.Module):
    """
    Feature-wise multi-head self-attention.

    Input token axis is feature axis N, not time axis W.
    """

    def __init__(
        self,
        input_size: int,
        model_size: int,
        num_heads: int,
        dropout: float,
        bias: bool = True,
        is_diagonal_masked: bool = False,
    ):
        super().__init__()
        if model_size % num_heads != 0:
            raise ValueError("model_size must be divisible by num_heads")

        self.model_size = model_size
        self.num_heads = num_heads
        self.head_size = model_size // num_heads
        self.is_diagonal_masked = is_diagonal_masked

        self.q_proj = nn.Linear(model_size, model_size, bias=bias)
        self.k_proj = nn.Linear(model_size, model_size, bias=bias)
        self.v_proj = nn.Linear(model_size, model_size, bias=bias)
        self.out_proj = nn.Linear(model_size, model_size, bias=True)
        self.dropout = nn.Dropout(dropout)

        diag_mask = 1.0 - torch.eye(input_size, input_size).unsqueeze(0).unsqueeze(0)
        self.register_buffer("diag_mask", diag_mask)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        batch_size, input_size, _ = x.shape

        q = self.q_proj(x).view(batch_size, input_size, self.num_heads, self.head_size)
        k = self.k_proj(x).view(batch_size, input_size, self.num_heads, self.head_size)
        v = self.v_proj(x).view(batch_size, input_size, self.num_heads, self.head_size)

        scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(self.head_size)
        assoc = torch.softmax(scores, dim=-1)

        if self.is_diagonal_masked:
            assoc = assoc * self.diag_mask
            assoc = assoc / assoc.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        assoc_drop = self.dropout(assoc)
        attended = torch.einsum("bhqk,bkhd->bqhd", assoc_drop, v)
        attended = attended.reshape(batch_size, input_size, self.model_size)
        attended = self.out_proj(attended)
        return attended, assoc


class SpatialEncoder(nn.Module):
    """
    One standard transformer encoder block on feature tokens.
    """

    def __init__(
        self,
        input_size: int,
        model_size: int,
        feedforward_size: int,
        num_heads: int,
        dropout: float,
        bias: bool = True,
        is_diagonal_masked: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.attention = Attention(
            input_size=input_size,
            model_size=model_size,
            num_heads=num_heads,
            dropout=dropout,
            bias=bias,
            is_diagonal_masked=is_diagonal_masked,
        )
        self.norm1 = nn.LayerNorm(model_size)
        self.norm2 = nn.LayerNorm(model_size)
        self.dropout = nn.Dropout(dropout)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_size, feedforward_size, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_size, model_size, bias=bias),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        if x.dim() == 4:
            batch_size, num_patches, input_size, model_size = x.shape
            z = x.view(batch_size * num_patches, input_size, model_size)
        else:
            z = x

        attended, assoc = self.attention(z)
        z = self.norm1(z + self.dropout(attended))
        z = self.norm2(z + self.feed_forward(z))

        if x.dim() == 4:
            z = z.view(batch_size, num_patches, input_size, model_size)
            assoc = assoc.view(batch_size, num_patches, self.num_heads, input_size, input_size)
        return z, assoc


class Decoder(nn.Module):
    """Project feature vectors back to raw patch values."""

    def __init__(self, patch_size: int, model_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(model_size)
        self.linear = nn.Linear(model_size, patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(self.norm(x))


class SAR76AllInOne(nn.Module):
    """
    Single-file SAR76 baseline.

    Structure:
        x
        -> patching
        -> embedding
        -> encoder stack
        -> decoder
        -> x_hat

    Baseline anomaly branch:
        assoc_last_patch1 - assoc_last_patch2
        -> relu
        -> q
        -> MLP
        -> q_bar
    """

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
        is_diagonal_masked: bool = False,
    ):
        super().__init__()
        if num_patches != 2:
            raise ValueError("SAR76 requires num_patches == 2")
        if window_size % num_patches != 0:
            raise ValueError("window_size must be divisible by num_patches")

        patch_size = window_size // num_patches
        feedforward_size = 4 * model_size

        self.input_size = input_size
        self.window_size = window_size
        self.model_size = model_size
        self.num_heads = num_heads
        self.num_patches = num_patches
        self.patch_size = patch_size

        self.patching = Patching(num_patches)
        self.embedding = Embedding(input_size, patch_size, model_size, dropout)
        self.encoders = nn.ModuleList(
            [
                SpatialEncoder(
                    input_size=input_size,
                    model_size=model_size,
                    feedforward_size=feedforward_size,
                    num_heads=num_heads,
                    dropout=dropout,
                    bias=True,
                    is_diagonal_masked=is_diagonal_masked,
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

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x_patch = self.patching(x)
        z = self.embedding(x_patch)

        assoc_layers = []
        for encoder in self.encoders:
            z, assoc = encoder(z)
            assoc_layers.append(assoc)

        assoc_all = torch.stack(assoc_layers, dim=1)
        x_hat = self.decoder(z)
        x_hat = self.unpatching(x_hat)

        assoc_detached = assoc_all.detach()
        assoc_drop = assoc_detached[:, :, 0] - assoc_detached[:, :, 1]
        assoc_drop = F.relu(assoc_drop)

        # [B, H, N]
        q = assoc_drop[:, -1].sum(dim=-2)
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        return x_hat, assoc_all, q, q_bar


class SAR76BGAllInOne(nn.Module):
    """
    Single-file version of our improved model.

    We do not inherit from the baseline here.
    Everything needed by our method is declared explicitly inside this class.

    Extra branch beyond SAR76:
        current structure
        -> match nearest normal prototype
        -> structural deviation bg_dev
        -> q_bg
        -> background MLP
        -> q_bg_bar

    The current fixed version we liked most experimentally is:
        final score = z(detec_loss) + z(bg_loss)

    where:
        detec_loss comes from q vs q_bar
        bg_loss comes from q_bg vs q_bg_bar
    """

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
        is_diagonal_masked: bool = False,
        background_path: str | None = None,
        background_momentum: float | None = 0.98,
        ignore_self_assoc: bool = True,
        background_memory_size: int = 4,
        background_temperature: float = 0.05,
        background_init_noise: float = 0.01,
        hard_background_match: bool = True,
        background_max_updates: int | None = None,
    ):
        super().__init__()
        if num_patches != 2:
            raise ValueError("SAR76BG requires num_patches == 2")
        if window_size % num_patches != 0:
            raise ValueError("window_size must be divisible by num_patches")

        patch_size = window_size // num_patches
        feedforward_size = 4 * model_size

        self.input_size = input_size
        self.window_size = window_size
        self.model_size = model_size
        self.num_heads = num_heads
        self.num_patches = num_patches
        self.patch_size = patch_size

        self.ignore_self_assoc = ignore_self_assoc
        self.background_momentum = background_momentum
        self.background_temperature = background_temperature
        self.hard_background_match = hard_background_match
        self.background_max_updates = background_max_updates

        self.patching = Patching(num_patches)
        self.embedding = Embedding(input_size, patch_size, model_size, dropout)
        self.encoders = nn.ModuleList(
            [
                SpatialEncoder(
                    input_size=input_size,
                    model_size=model_size,
                    feedforward_size=feedforward_size,
                    num_heads=num_heads,
                    dropout=dropout,
                    bias=True,
                    is_diagonal_masked=is_diagonal_masked,
                )
                for _ in range(num_layers)
            ]
        )
        self.decoder = Decoder(patch_size, model_size)
        self.unpatching = Unpatching()

        # Original SAR76 detector.
        self.detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

        # Our extra background/prototype detector.
        self.background_detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

        background = self._load_background(background_path, input_size, num_heads)
        if background_memory_size > 1:
            background = background.unsqueeze(0).repeat(background_memory_size, 1, 1, 1)
            if background_init_noise > 0:
                background = background + background_init_noise * torch.rand_like(background)
                background = self._normalize_static_background(background)
        self.register_buffer("background_assoc", background)
        self.register_buffer("background_update_count", torch.tensor(0, dtype=torch.long))

    @staticmethod
    def _load_background(
        background_path: str | None,
        input_size: int,
        num_heads: int,
    ) -> Tensor:
        if background_path is None:
            background = torch.ones(input_size, input_size)
            background = background - torch.eye(input_size)
        else:
            path = Path(background_path)
            if path.suffix == ".npy":
                background = torch.from_numpy(np.load(path)).float()
            elif path.suffix in {".pt", ".pth"}:
                background = torch.load(path, map_location="cpu").float()
            else:
                background = torch.from_numpy(np.loadtxt(path, delimiter=",")).float()

        if background.dim() == 2:
            background = background.unsqueeze(0).repeat(num_heads, 1, 1)

        background = background.clamp_min(0.0)
        diag = torch.eye(input_size, dtype=background.dtype).unsqueeze(0)
        background = background * (1.0 - diag)
        return background / background.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    @staticmethod
    def _normalize_static_background(background: Tensor) -> Tensor:
        input_size = background.size(-1)
        diag = torch.eye(input_size, dtype=background.dtype, device=background.device)
        background = background.clamp_min(0.0)
        background = background * (1.0 - diag)
        return background / background.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def _normalize_assoc(self, assoc: Tensor) -> Tensor:
        assoc = assoc.clamp_min(0.0)
        if self.ignore_self_assoc:
            diag = torch.eye(self.input_size, dtype=assoc.dtype, device=assoc.device)
            assoc = assoc * (1.0 - diag)
        return assoc / assoc.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def _match_background(self, current_assoc: Tensor) -> tuple[Tensor, Tensor | None]:
        if self.background_assoc.dim() == 3:
            return self.background_assoc.unsqueeze(0), None

        distance = torch.abs(
            current_assoc.unsqueeze(1) - self.background_assoc.unsqueeze(0)
        ).mean(dim=(2, 3, 4))
        weights = torch.softmax(
            -distance / max(self.background_temperature, 1e-6),
            dim=1,
        )

        if self.hard_background_match:
            nearest_idx = distance.argmin(dim=1)
            weights = F.one_hot(
                nearest_idx,
                num_classes=self.background_assoc.size(0),
            ).to(dtype=current_assoc.dtype)

        matched_background = torch.einsum("bk,khnm->bhnm", weights, self.background_assoc)
        return matched_background, weights

    @torch.no_grad()
    def _update_background(self, current_assoc: Tensor, weights: Tensor | None) -> None:
        if self.background_momentum is None or not self.training:
            return
        if (
            self.background_max_updates is not None
            and int(self.background_update_count.item()) >= self.background_max_updates
        ):
            return

        if self.background_assoc.dim() == 3:
            batch_background = current_assoc.mean(dim=0)
            updated = (
                self.background_momentum * self.background_assoc
                + (1.0 - self.background_momentum) * batch_background
            )
            self.background_assoc.copy_(self._normalize_assoc(updated))
            self.background_update_count.add_(1)
            return

        if weights is None:
            return

        updated = self.background_assoc.clone()
        for proto_idx in range(self.background_assoc.size(0)):
            proto_weights = weights[:, proto_idx]
            mass = proto_weights.sum()
            if mass <= 1e-6:
                continue
            batch_background = (
                current_assoc * proto_weights[:, None, None, None]
            ).sum(dim=0) / mass
            updated[proto_idx] = (
                self.background_momentum * self.background_assoc[proto_idx]
                + (1.0 - self.background_momentum) * batch_background
            )
        self.background_assoc.copy_(self._normalize_assoc(updated))
        self.background_update_count.add_(1)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        # 1. Backbone.
        x_patch = self.patching(x)
        z = self.embedding(x_patch)

        assoc_layers = []
        for encoder in self.encoders:
            z, assoc = encoder(z)
            assoc_layers.append(assoc)

        assoc_all = torch.stack(assoc_layers, dim=1)
        x_hat = self.decoder(z)
        x_hat = self.unpatching(x_hat)

        # 2. Original SAR76 branch.
        assoc_detached = assoc_all.detach()
        assoc_drop = assoc_detached[:, :, 0] - assoc_detached[:, :, 1]
        assoc_drop = F.relu(assoc_drop)
        q = assoc_drop[:, -1].sum(dim=-2)
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        # 3. Our prototype background branch.
        current_assoc = assoc_detached[:, -1].mean(dim=1)
        current_assoc = self._normalize_assoc(current_assoc)

        matched_background, weights = self._match_background(current_assoc)
        bg_dev = torch.abs(current_assoc - matched_background)
        bg_distance = bg_dev.mean(dim=(1, 2, 3))

        self._update_background(current_assoc, weights)

        q_bg = bg_dev.sum(dim=-2)
        q_bg_bar = self.background_detector(q_bg.flatten(1)).reshape_as(q_bg)

        return x_hat, assoc_all, q, q_bar, q_bg, q_bg_bar, bg_distance


def compute_branch_losses(
    x: Tensor,
    x_hat: Tensor,
    q: Tensor,
    q_bar: Tensor,
    q_bg: Optional[Tensor] = None,
    q_bg_bar: Optional[Tensor] = None,
) -> dict[str, Tensor]:
    """
    Study helper.

    Return the three losses we keep discussing:
        recon_loss
        detec_loss
        bg_loss
    """

    criterion = nn.MSELoss(reduction="none")

    recon_item = criterion(x_hat, x).mean(dim=1)
    recon_loss = recon_item.mean(dim=-1)

    detec_item = criterion(q, q_bar).mean(dim=tuple(range(1, q.dim() - 1)))
    detec_loss = detec_item.mean(dim=-1)

    if q_bg is None or q_bg_bar is None:
        bg_item = torch.zeros_like(detec_item)
        bg_loss = torch.zeros_like(detec_loss)
    else:
        bg_item = criterion(q_bg, q_bg_bar).mean(dim=tuple(range(1, q_bg.dim() - 1)))
        bg_loss = bg_item.mean(dim=-1)

    return {
        "recon_item": recon_item,
        "recon_loss": recon_loss,
        "detec_item": detec_item,
        "detec_loss": detec_loss,
        "bg_item": bg_item,
        "bg_loss": bg_loss,
    }


def dualstruct_score(detec_loss: Tensor, bg_loss: Tensor) -> Tensor:
    """
    Our easiest-to-understand fixed final score:
        z(detec_loss) + z(bg_loss)

    This keeps only two structural signals:
        1. patch-to-patch structure decline
        2. deviation from normal structure prototypes
    """

    detec_z = (detec_loss - detec_loss.mean()) / detec_loss.std().clamp_min(1e-6)
    bg_z = (bg_loss - bg_loss.mean()) / bg_loss.std().clamp_min(1e-6)
    return detec_z + bg_z


if __name__ == "__main__":
    x = torch.randn(4, 100, 25)

    baseline = SAR76AllInOne(
        input_size=25,
        window_size=100,
        model_size=128,
        num_layers=3,
        num_heads=8,
        num_patches=2,
        detector_size=64,
        dropout=0.1,
    )
    baseline_out = baseline(x)
    print("baseline output shapes:")
    print([tuple(t.shape) for t in baseline_out])

    improved = SAR76BGAllInOne(
        input_size=25,
        window_size=100,
        model_size=128,
        num_layers=3,
        num_heads=8,
        num_patches=2,
        detector_size=64,
        dropout=0.1,
    )
    improved_out = improved(x)
    print("\nimproved output shapes:")
    print([tuple(t.shape) for t in improved_out[:-1]], tuple(improved_out[-1].shape))
