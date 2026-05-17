import math
from typing import Optional

import einops
import torch
from torch import Tensor, nn


class SpatialEncoding(nn.Module):
    """Learnable feature identity encoding."""

    def __init__(self, input_size: int, model_size: int, requires_grad: bool = True):
        super().__init__()
        self.encoding = nn.Parameter(
            torch.randn(1, 1, input_size, model_size),
            requires_grad=requires_grad,
        )

    def forward(self) -> Tensor:
        return self.encoding


class Patching(nn.Module):
    def __init__(self, num_patches: int):
        super().__init__()
        self.num_patches = num_patches

    def forward(self, x: Tensor) -> Tensor:
        # [B, W, N] -> [B, P, N, S]
        return einops.rearrange(x, "b (p s) n -> b p n s", p=self.num_patches)


class Unpatching(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        # [B, P, N, S] -> [B, W, N]
        return einops.rearrange(x, "b p n s -> b (p s) n")


class Embedding(nn.Module):
    def __init__(self, input_size: int, patch_size: int, model_size: int, dropout: float):
        super().__init__()
        self.value_proj = nn.Linear(patch_size, model_size)
        self.spatial_encoding = SpatialEncoding(input_size, model_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        # [B, P, N, S] -> [B, P, N, D]
        z = self.value_proj(x)
        z = z + self.spatial_encoding()
        return self.dropout(z)


class Attention(nn.Module):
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

        self.model_size = model_size
        self.num_heads = num_heads
        self.head_size = model_size // num_heads
        self.is_diagonal_masked = is_diagonal_masked

        self.q_proj = nn.Linear(model_size, model_size, bias=bias)
        self.k_proj = nn.Linear(model_size, model_size, bias=bias)
        self.v_proj = nn.Linear(model_size, model_size, bias=bias)
        self.out_proj = nn.Linear(model_size, model_size)
        self.dropout = nn.Dropout(dropout)

        diag_mask = 1.0 - torch.eye(input_size, input_size).unsqueeze(0).unsqueeze(0)
        self.register_buffer("diag_mask", diag_mask)

    def forward(
        self,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        assoc: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        batch_size, input_size, _ = q.shape

        v = self.v_proj(v).view(batch_size, input_size, self.num_heads, self.head_size)

        if assoc is None:
            q = self.q_proj(q).view(batch_size, input_size, self.num_heads, self.head_size)
            k = self.k_proj(k).view(batch_size, input_size, self.num_heads, self.head_size)
            scores = torch.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(self.head_size)
            assoc = torch.softmax(scores, dim=-1)
            if self.is_diagonal_masked:
                assoc = assoc * self.diag_mask
                assoc = assoc / (assoc.sum(dim=-1, keepdim=True) + 1e-6)
        else:
            if self.is_diagonal_masked:
                assoc = assoc * self.diag_mask
            assoc = assoc - assoc.min(dim=1, keepdim=True)[0]
            assoc = assoc / (assoc.sum(dim=-1, keepdim=True) + 1e-6)

        assoc_drop = self.dropout(assoc)
        attention = torch.einsum("bhqk,bkhd->bqhd", assoc_drop, v)
        attention = attention.reshape(batch_size, input_size, self.model_size)
        attention = self.out_proj(attention)
        return attention, assoc


class SpatialEncoder(nn.Module):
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

    def forward(self, x: Tensor, assoc: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        if x.dim() == 4:
            batch_size, num_patches, input_size, model_size = x.shape
            z = x.view(batch_size * num_patches, input_size, model_size)
        else:
            z = x

        attention, assoc = self.attention(z, z, z, assoc)
        z = self.norm1(z + self.dropout(attention))
        z = self.norm2(z + self.feed_forward(z))

        if x.dim() == 4:
            z = z.view(batch_size, num_patches, input_size, model_size)
            assoc = assoc.view(batch_size, num_patches, self.num_heads, input_size, input_size)
        return z, assoc


class Decoder(nn.Module):
    def __init__(self, patch_size: int, model_size: int):
        super().__init__()
        self.norm = nn.LayerNorm(model_size)
        self.linear = nn.Linear(model_size, patch_size)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear(self.norm(x))

