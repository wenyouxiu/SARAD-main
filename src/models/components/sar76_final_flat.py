from __future__ import annotations

import math
from typing import Any

import einops
import torch
from torch import Tensor, nn


class Patching(nn.Module):
    """Split one window into a fixed number of temporal patches."""

    def __init__(self, num_patches: int):
        super().__init__()
        self.num_patches = num_patches

    def forward(self, x: Tensor) -> Tensor:
        return einops.rearrange(x, "b (p s) n -> b p n s", p=self.num_patches)


class Unpatching(nn.Module):
    """Restore patched tensors back to the original window layout."""

    def forward(self, x: Tensor) -> Tensor:
        return einops.rearrange(x, "b p n s -> b (p s) n")


class SpatialEncoding(nn.Module):
    """Learnable feature identity embeddings."""

    def __init__(self, input_size: int, model_size: int):
        super().__init__()
        self.encoding = nn.Parameter(torch.randn(1, 1, input_size, model_size))

    def forward(self) -> Tensor:
        return self.encoding


class Embedding(nn.Module):
    """Map each patch vector into model space and add feature identities."""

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
    """Multi-head self-attention across variables inside each patch."""

    def __init__(
        self,
        input_size: int,
        model_size: int,
        num_heads: int,
        dropout: float,
        bias: bool,
        is_diagonal_masked: bool,
    ):
        super().__init__()
        if model_size % num_heads != 0:
            raise ValueError("model_size must be divisible by num_heads")

        self.input_size = input_size
        self.model_size = model_size
        self.num_heads = num_heads
        self.head_size = model_size // num_heads
        self.is_diagonal_masked = is_diagonal_masked

        self.q_proj = nn.Linear(model_size, model_size, bias=bias)
        self.k_proj = nn.Linear(model_size, model_size, bias=bias)
        self.v_proj = nn.Linear(model_size, model_size, bias=bias)
        self.out_proj = nn.Linear(model_size, model_size, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        assoc: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        batch_size, input_size, _ = q.shape

        q_heads = self.q_proj(q).view(batch_size, input_size, self.num_heads, self.head_size)
        k_heads = self.k_proj(k).view(batch_size, input_size, self.num_heads, self.head_size)
        v_heads = self.v_proj(v).view(batch_size, input_size, self.num_heads, self.head_size)

        if assoc is None:
            scores = torch.einsum("bqhd,bkhd->bhqk", q_heads, k_heads) / math.sqrt(self.head_size)
            if self.is_diagonal_masked:
                mask = torch.eye(input_size, device=scores.device, dtype=torch.bool).unsqueeze(0).unsqueeze(0)
                scores = scores.masked_fill(mask, float("-inf"))
            assoc = torch.softmax(scores, dim=-1)

        assoc = self.dropout(assoc)
        attended = torch.einsum("bhqk,bkhd->bqhd", assoc, v_heads)
        attended = attended.reshape(batch_size, input_size, self.model_size)
        attended = self.out_proj(attended)
        return attended, assoc


class SpatialEncoder(nn.Module):
    """One transformer encoder block over the variable dimension."""

    def __init__(
        self,
        input_size: int,
        model_size: int,
        feedforward_size: int,
        num_heads: int,
        dropout: float,
        bias: bool,
        is_diagonal_masked: bool,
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

    def forward(self, x: Tensor, assoc: Tensor | None = None) -> tuple[Tensor, Tensor]:
        if x.dim() == 4:
            batch_size, num_patches, input_size, model_size = x.shape
            z = x.view(batch_size * num_patches, input_size, model_size)
        else:
            z = x

        attention_out, assoc = self.attention(z, z, z, assoc)
        z = self.norm1(z + self.dropout(attention_out))
        z = self.norm2(z + self.feed_forward(z))

        if x.dim() == 4:
            z = z.view(batch_size, num_patches, input_size, model_size)
            assoc = assoc.view(batch_size, num_patches, self.num_heads, input_size, input_size)

        return z, assoc


class Decoder(nn.Module):
    """Reconstruct patch values from encoded patch tokens."""

    def __init__(self, patch_size: int, model_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(model_size)
        self.proj = nn.Linear(model_size, patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.proj(self.norm(x))


class SAR76FinalFlat(nn.Module):
    """Flat, single-file version of the final mainline model for study."""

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
        background_momentum: float | None = 0.98,
        background_memory_size: int = 4,
        background_temperature: float = 0.05,
        background_init_noise: float = 0.01,
        hard_background_match: bool = True,
        ignore_self_assoc: bool = True,
        value_branch_hidden_size: int = 128,
    ):
        super().__init__()
        if num_patches != 2:
            raise ValueError("This flat study model keeps the final setting num_patches == 2")
        if window_size % num_patches != 0:
            raise ValueError("window_size must be divisible by num_patches")
        if background_memory_size < 1:
            raise ValueError("background_memory_size must be >= 1")

        patch_size = window_size // num_patches
        feedforward_size = 4 * model_size

        self.input_size = input_size
        self.window_size = window_size
        self.model_size = model_size
        self.num_heads = num_heads
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.background_momentum = background_momentum
        self.background_temperature = background_temperature
        self.hard_background_match = hard_background_match
        self.ignore_self_assoc = ignore_self_assoc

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

        self.transition_detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

        self.state_detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

        self.value_detector = nn.Sequential(
            nn.Linear(input_size * patch_size, value_branch_hidden_size),
            nn.ReLU(),
            nn.Linear(value_branch_hidden_size, input_size * patch_size),
        )

        base_background = self._make_uniform_background(input_size, num_heads)
        if background_memory_size > 1:
            base_background = base_background.unsqueeze(0).repeat(background_memory_size, 1, 1, 1)
            if background_init_noise > 0:
                base_background = base_background + background_init_noise * torch.rand_like(base_background)
                base_background = self._normalize_static_background(base_background)

        self.register_buffer("background_assoc", base_background)
        self.register_buffer("background_update_count", torch.tensor(0, dtype=torch.long))

    @staticmethod
    def _make_uniform_background(input_size: int, num_heads: int) -> Tensor:
        background = torch.ones(input_size, input_size)
        background = background - torch.eye(input_size)
        background = background / background.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return background.unsqueeze(0).repeat(num_heads, 1, 1)

    @staticmethod
    def _normalize_static_background(background: Tensor) -> Tensor:
        input_size = background.size(-1)
        background = background.clamp_min(0.0)
        diag = torch.eye(input_size, dtype=background.dtype, device=background.device)
        background = background * (1.0 - diag)
        return background / background.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def _normalize_assoc(self, assoc: Tensor) -> Tensor:
        assoc = assoc.clamp_min(0.0)
        if self.ignore_self_assoc:
            diag = torch.eye(
                assoc.size(-1),
                dtype=assoc.dtype,
                device=assoc.device,
            ).view(1, 1, assoc.size(-1), assoc.size(-1))
            assoc = assoc * (1.0 - diag)
        return assoc / assoc.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    def _match_background(self, current_assoc: Tensor) -> tuple[Tensor, Tensor | None]:
        memory = self.background_assoc
        if memory.dim() == 3:
            return memory.unsqueeze(0), None

        distance = torch.abs(
            current_assoc.unsqueeze(1) - memory.unsqueeze(0)
        ).mean(dim=(2, 3, 4))
        weights = torch.softmax(
            -distance / max(self.background_temperature, 1e-6),
            dim=1,
        )
        if self.hard_background_match:
            proto_idx = distance.argmin(dim=1)
            weights = torch.nn.functional.one_hot(
                proto_idx, num_classes=memory.size(0)
            ).to(dtype=current_assoc.dtype)
        matched = torch.einsum("bk,khnm->bhnm", weights, memory)
        return matched, weights

    @torch.no_grad()
    def _update_background(self, current_assoc: Tensor, weights: Tensor | None) -> None:
        if self.background_momentum is None or not self.training:
            return

        memory = self.background_assoc
        momentum = self.background_momentum

        if memory.dim() == 3:
            updated = momentum * memory + (1.0 - momentum) * current_assoc.mean(dim=0)
            self.background_assoc.copy_(self._normalize_assoc(updated))
            self.background_update_count.add_(1)
            return

        if weights is None:
            raise ValueError("Prototype updates require assignment weights")

        updated = memory.clone()
        for proto_idx in range(memory.size(0)):
            proto_weights = weights[:, proto_idx]
            mass = proto_weights.sum()
            if mass <= 1e-6:
                continue
            batch_proto = (
                current_assoc * proto_weights[:, None, None, None]
            ).sum(dim=0) / mass
            updated[proto_idx] = momentum * memory[proto_idx] + (1.0 - momentum) * batch_proto

        self.background_assoc.copy_(self._normalize_assoc(updated))
        self.background_update_count.add_(1)

    def forward(self, x: Tensor) -> dict[str, Any]:
        patches = self.patching(x)
        z = self.embedding(patches)

        assoc_layers = []
        for encoder in self.encoders:
            z, assoc = encoder(z)
            assoc_layers.append(assoc)
        assoc_all = torch.stack(assoc_layers, dim=1)

        decoded_patches = self.decoder(z)
        x_hat = self.unpatching(decoded_patches)

        assoc_detached = assoc_all.detach()

        transition_assoc = assoc_detached[:, :, 0] - assoc_detached[:, :, 1]
        transition_assoc = torch.relu(transition_assoc)
        q_trans = transition_assoc[:, -1].sum(dim=-2)
        q_trans_bar = self.transition_detector(q_trans.flatten(1)).reshape_as(q_trans)

        current_assoc = self._normalize_assoc(assoc_detached[:, -1].mean(dim=1))
        matched_background, match_weights = self._match_background(current_assoc)
        state_dev = torch.abs(current_assoc - matched_background)
        state_distance = state_dev.mean(dim=(1, 2, 3))
        self._update_background(current_assoc, match_weights)
        q_state = state_dev.sum(dim=-2)
        q_state_bar = self.state_detector(q_state.flatten(1)).reshape_as(q_state)

        prev_patch = patches[:, 0].reshape(patches.size(0), -1)
        next_patch = patches[:, 1]
        value_pred = self.value_detector(prev_patch).reshape_as(next_patch)
        value_distance = torch.abs(value_pred - next_patch).mean(dim=(1, 2))

        return {
            "input": x,
            "patches": patches,
            "embedded_tokens": z,
            "assoc_all": assoc_all,
            "decoded_patches": decoded_patches,
            "x_hat": x_hat,
            "transition_assoc": transition_assoc,
            "q_trans": q_trans,
            "q_trans_bar": q_trans_bar,
            "current_assoc": current_assoc,
            "matched_background": matched_background,
            "state_dev": state_dev,
            "state_distance": state_distance,
            "q_state": q_state,
            "q_state_bar": q_state_bar,
            "prev_patch": patches[:, 0],
            "next_patch": next_patch,
            "value_pred": value_pred,
            "value_distance": value_distance,
            "prototype_weights": match_weights,
        }
