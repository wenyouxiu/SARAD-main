from __future__ import annotations

import torch
from torch import Tensor, nn

from src.models.components.sar76_bg import SAR76BG


class SAR76BGValue(SAR76BG):
    """Dualstruct plus a lightweight value-dynamics branch."""

    def __init__(
        self,
        *args,
        value_branch_hidden_size: int = 128,
        return_value_distance: bool = True,
        **kwargs,
    ):
        num_heads = kwargs["num_heads"]
        input_size = kwargs["input_size"]
        window_size = kwargs["window_size"]
        num_patches = kwargs["num_patches"]
        super().__init__(*args, **kwargs)
        self.return_value_distance = return_value_distance
        patch_size = window_size // num_patches

        self.value_detector = nn.Sequential(
            nn.Linear(input_size * patch_size, value_branch_hidden_size),
            nn.ReLU(),
            nn.Linear(value_branch_hidden_size, input_size * patch_size),
        )

        self.register_buffer("value_avg", torch.tensor(0.0))
        self.register_buffer("value_std", torch.tensor(1.0))
        self.register_buffer("value_recon_avg", torch.tensor(0.0))
        self.register_buffer("value_recon_std", torch.tensor(1.0))
        self.register_buffer("value_dist_avg", torch.tensor(0.0))
        self.register_buffer("value_dist_std", torch.tensor(1.0))

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        outputs = list(super().forward(x))
        x_hat, s_all, q, q_bar = outputs[:4]

        patches = self.patching(x)
        next_patch = patches[:, 1].reshape(patches.size(0), -1)
        prev_patch = patches[:, 0].reshape(patches.size(0), -1)

        value_pred = self.value_detector(prev_patch).reshape_as(patches[:, 1])
        value_distance = torch.abs(value_pred - patches[:, 1]).mean(dim=(1, 2))

        insert_at = 6
        if len(outputs) > insert_at and getattr(self, "enable_delta_branch", False):
            insert_at = 8
        outputs.insert(insert_at, value_pred)
        if self.return_value_distance:
            outputs.append(value_distance)
        return tuple(outputs)
