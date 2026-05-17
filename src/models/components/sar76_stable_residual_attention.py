from __future__ import annotations

import math
from typing import Optional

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
        x = self.encoding(x) + self.spatial_encoding()
        return self.dropout(x)


class Patching(nn.Module):
    def __init__(self, num_patches: int):
        super().__init__()
        self.num_patches = num_patches

    def forward(self, x: Tensor) -> Tensor:
        return einops.rearrange(x, "b (p s) i -> b p i s", p=self.num_patches)


class Unpatching(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return einops.rearrange(x, "b p i s -> b (p s) i")


class SkeletonGuidedAttention(nn.Module):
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

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        base_logits: Tensor,
        rho: float,
        s: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        batch_size, input_size, _ = q.size()

        v = self.V(v).view(batch_size, input_size, self.n_heads, self.head_size)

        if s is None:
            q = self.Q(q).view(batch_size, input_size, self.n_heads, self.head_size)
            k = self.K(k).view(batch_size, input_size, self.n_heads, self.head_size)
            scores = torch.einsum("bqhe,bkhe->bhqk", [q, k]) / math.sqrt(self.head_size)
            scores = scores + float(rho) * base_logits.unsqueeze(0)
            if self.is_diagnoal_masked:
                scores = scores.masked_fill(self.diag_mask == 0, torch.finfo(scores.dtype).min)
            s = torch.softmax(scores, dim=-1)
        else:
            if self.is_diagnoal_masked:
                s = s * self.diag_mask
            s = s - s.min(dim=1, keepdim=True)[0]
            s = s / s.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        s_d = self.dropout(s)
        attention = torch.einsum("bhql,blhd->bqhd", [s_d, v])
        attention = attention.reshape(batch_size, input_size, self.model_size)
        attention = self.linear(attention)
        return attention, s


class SkeletonGuidedSpatialEncoder(nn.Module):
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
        self.attention = SkeletonGuidedAttention(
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

    def forward(
        self,
        x: Tensor,
        base_logits: Tensor,
        rho: float,
        s: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        if x.dim() == 4:
            batch_size, num_patches, input_size, model_size = x.size()
            z = x.view(batch_size * num_patches, input_size, model_size)
        else:
            z = x

        attention, s = self.attention(z, z, z, base_logits, rho, s)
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


class StableResidualAttentionSAR76(nn.Module):
    """SARAD variant that injects a normal skeleton into attention and drift."""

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
        rho: float = 1.0,
        tau: float = 5.0,
    ):
        super().__init__()
        assert num_patches == 2, "Number of patches must be 2."
        self.input_size = input_size
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.rho = rho
        self.tau = tau
        self.is_diagnoal_masked = is_diagnoal_masked

        feedforward_size = 4 * model_size
        patch_size = window_size // num_patches

        self.patching = Patching(num_patches)
        self.embedding = Embedding(input_size, patch_size, model_size, dropout)
        self.encoders = nn.ModuleList(
            [
                SkeletonGuidedSpatialEncoder(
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

        self.base_logits = nn.Parameter(torch.empty(num_layers, num_heads, input_size, input_size))
        nn.init.normal_(self.base_logits, mean=0.0, std=0.02)

        self.detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

    def _base_graphs(self) -> Tensor:
        logits = self.base_logits
        if self.is_diagnoal_masked:
            mask = 1.0 - torch.eye(
                self.input_size,
                self.input_size,
                device=logits.device,
                dtype=logits.dtype,
            ).unsqueeze(0).unsqueeze(0)
            logits = logits.masked_fill(mask == 0, torch.finfo(logits.dtype).min)
        return torch.softmax(logits, dim=-1)

    def _state_aware_drift(self, s_ref: Tensor, s_tgt: Tensor, base_graph: Tensor) -> Tensor:
        e_ref = (s_ref - base_graph.unsqueeze(0)).abs()
        e_tgt = (s_tgt - base_graph.unsqueeze(0)).abs()
        d_raw = torch.relu(s_ref - s_tgt)
        c_ref = torch.exp(-float(self.tau) * e_ref)
        c_tgt = 1.0 - torch.exp(-float(self.tau) * e_tgt)
        return e_tgt + c_ref * c_tgt * d_raw

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        x_patch = self.patching(x)
        z = self.embedding(x_patch)

        s_all = []
        for layer_idx, encoder in enumerate(self.encoders):
            z, s_layer = encoder(z, self.base_logits[layer_idx], self.rho)
            s_all.append(s_layer)
        s_all = torch.stack(s_all, dim=1)

        x_hat = self.unpatching(self.decoder(z))

        base_graphs = self._base_graphs()
        s_last = s_all[:, -1]
        base_last = base_graphs[-1]

        s_ref = s_last[:, 0]
        s_tgt = s_last[:, 1]
        drift = self._state_aware_drift(s_ref.detach(), s_tgt.detach(), base_last.detach())
        q = drift.sum(dim=-2)
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        base_loss = (
            (s_all[:, :, 0] - base_graphs.unsqueeze(0)).abs().mean()
            + (s_all[:, :, 1] - base_graphs.unsqueeze(0)).abs().mean()
        )

        return {
            "x_hat": x_hat,
            "s_all": s_all,
            "base_graphs": base_graphs,
            "q": q,
            "q_bar": q_bar,
            "base_loss": base_loss,
        }
