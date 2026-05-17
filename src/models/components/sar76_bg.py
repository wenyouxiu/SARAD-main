from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn

from src.models.components.sar76 import SAR76


class SAR76BG(SAR76):
    """SAR76 with a lightweight background-association deviation branch.

    If ``background_path`` is provided, the background is loaded from disk.
    Otherwise, the branch falls back to a uniform off-diagonal association.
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
        is_diagnoal_masked: bool = False,
        background_path: str | None = None,
        background_momentum: float | None = None,
        ignore_self_assoc: bool = False,
        background_memory_size: int = 1,
        background_temperature: float = 0.1,
        background_init_noise: float = 0.0,
        hard_background_match: bool = False,
        return_bg_distance: bool = False,
        background_max_updates: int | None = None,
        enable_delta_branch: bool = False,
        delta_background_path: str | None = None,
        return_delta_distance: bool = False,
        enable_paired_transition_branch: bool = False,
    ):
        super().__init__(
            input_size=input_size,
            window_size=window_size,
            model_size=model_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_patches=num_patches,
            detector_size=detector_size,
            dropout=dropout,
            is_diagnoal_masked=is_diagnoal_masked,
        )
        self.background_momentum = background_momentum
        self.ignore_self_assoc = ignore_self_assoc
        self.background_memory_size = background_memory_size
        self.background_temperature = background_temperature
        self.hard_background_match = hard_background_match
        self.return_bg_distance = return_bg_distance
        self.background_max_updates = background_max_updates
        self.enable_delta_branch = enable_delta_branch
        self.return_delta_distance = return_delta_distance
        self.enable_paired_transition_branch = enable_paired_transition_branch

        background = self._load_background(
            background_path=background_path,
            input_size=input_size,
            num_heads=num_heads,
        )
        if background_memory_size < 1:
            raise ValueError("background_memory_size must be >= 1.")
        if background_memory_size > 1:
            background = background.unsqueeze(0).repeat(background_memory_size, 1, 1, 1)
            if background_init_noise > 0:
                background = background + background_init_noise * torch.rand_like(background)
                background = self._normalize_static_background(background)
        self.register_buffer("background_assoc", background)
        self.register_buffer("background_update_count", torch.tensor(0, dtype=torch.long))

        self.background_detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

        if self.enable_paired_transition_branch:
            background_prev = background.clone()
            background_next = background.clone()
            self.register_buffer("background_assoc_prev", background_prev)
            self.register_buffer("background_assoc_next", background_next)
            self.register_buffer("background_pair_update_count", torch.tensor(0, dtype=torch.long))
            if self.enable_delta_branch:
                self.background_delta_detector = nn.Sequential(
                    nn.Linear(num_heads * input_size, detector_size),
                    nn.ReLU(),
                    nn.Linear(detector_size, num_heads * input_size),
                    nn.ReLU(),
                )

        if self.enable_delta_branch and not self.enable_paired_transition_branch:
            delta_background = self._load_background(
                background_path=delta_background_path,
                input_size=input_size,
                num_heads=num_heads,
            )
            if background_memory_size > 1:
                delta_background = delta_background.unsqueeze(0).repeat(
                    background_memory_size, 1, 1, 1
                )
                if background_init_noise > 0:
                    delta_background = delta_background + background_init_noise * torch.rand_like(
                        delta_background
                    )
                    delta_background = self._normalize_static_background(delta_background)
            self.register_buffer("background_delta_assoc", delta_background)
            self.register_buffer("background_delta_update_count", torch.tensor(0, dtype=torch.long))

            self.background_delta_detector = nn.Sequential(
                nn.Linear(num_heads * input_size, detector_size),
                nn.ReLU(),
                nn.Linear(detector_size, num_heads * input_size),
                nn.ReLU(),
            )

        self.register_buffer("bg_avg", torch.tensor(0.0))
        self.register_buffer("bg_std", torch.tensor(1.0))
        self.register_buffer("bg_recon_avg", torch.tensor(0.0))
        self.register_buffer("bg_recon_std", torch.tensor(1.0))
        self.register_buffer("bg_dist_avg", torch.tensor(0.0))
        self.register_buffer("bg_dist_std", torch.tensor(1.0))
        self.register_buffer("bdiag_avg", torch.zeros(input_size))
        self.register_buffer("bdiag_std", torch.ones(input_size))
        if self.enable_delta_branch:
            self.register_buffer("delta_avg", torch.tensor(0.0))
            self.register_buffer("delta_std", torch.tensor(1.0))
            self.register_buffer("delta_recon_avg", torch.tensor(0.0))
            self.register_buffer("delta_recon_std", torch.tensor(1.0))
            self.register_buffer("delta_dist_avg", torch.tensor(0.0))
            self.register_buffer("delta_dist_std", torch.tensor(1.0))
            self.register_buffer("ddelta_avg", torch.zeros(input_size))
            self.register_buffer("ddelta_std", torch.ones(input_size))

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
            if background.shape != (input_size, input_size):
                raise ValueError(
                    f"Background shape {tuple(background.shape)} does not match "
                    f"({input_size}, {input_size})."
                )
            background = background.unsqueeze(0).repeat(num_heads, 1, 1)
        elif background.dim() == 3:
            if background.shape != (num_heads, input_size, input_size):
                raise ValueError(
                    f"Background shape {tuple(background.shape)} does not match "
                    f"({num_heads}, {input_size}, {input_size})."
                )
        else:
            raise ValueError("Background association must be a 2D or 3D matrix.")

        background = background.clamp_min(0.0)
        diag = torch.eye(input_size, dtype=background.dtype).unsqueeze(0)
        background = background * (1.0 - diag)
        background = background / background.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return background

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
            input_size = assoc.size(-1)
            diag = torch.eye(
                input_size,
                dtype=assoc.dtype,
                device=assoc.device,
            )
            assoc = assoc * (1.0 - diag)
        return assoc / assoc.sum(dim=-1, keepdim=True).clamp_min(1e-6)

    @torch.no_grad()
    def _update_memory(
        self,
        current_assoc: Tensor,
        memory_name: str,
        counter_name: str,
        weights: Tensor | None = None,
    ) -> None:
        if self.background_momentum is None or not self.training:
            return
        update_count = getattr(self, counter_name)
        if (
            self.background_max_updates is not None
            and int(update_count.item()) >= self.background_max_updates
        ):
            return

        momentum = self.background_momentum
        current_assoc = current_assoc.detach()
        memory = getattr(self, memory_name)

        if memory.dim() == 3:
            batch_background = current_assoc.mean(dim=0)
            updated = momentum * memory + (1.0 - momentum) * batch_background
            memory.copy_(self._normalize_assoc(updated))
            update_count.add_(1)
            return

        if weights is None:
            raise ValueError("Prototype background update requires assignment weights.")
        weights = weights.detach()
        updated = memory.clone()
        for proto_idx in range(memory.size(0)):
            proto_weights = weights[:, proto_idx]
            mass = proto_weights.sum()
            if mass <= 1e-6:
                continue
            batch_background = (
                current_assoc * proto_weights[:, None, None, None]
            ).sum(dim=0) / mass
            updated[proto_idx] = (
                momentum * memory[proto_idx]
                + (1.0 - momentum) * batch_background
            )
        memory.copy_(self._normalize_assoc(updated))
        update_count.add_(1)

    def _match_memory(
        self,
        current_assoc: Tensor,
        memory_name: str,
    ) -> tuple[Tensor, Tensor | None]:
        memory = getattr(self, memory_name)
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
                proto_idx,
                num_classes=memory.size(0),
            ).to(dtype=current_assoc.dtype)
        matched_background = torch.einsum("bk,khnm->bhnm", weights, memory)
        return matched_background, weights

    def _match_paired_memory(
        self,
        current_prev: Tensor,
        current_next: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor | None]:
        prev_memory = self.background_assoc_prev
        next_memory = self.background_assoc_next
        if prev_memory.dim() == 3:
            return prev_memory.unsqueeze(0), next_memory.unsqueeze(0), None

        prev_distance = torch.abs(
            current_prev.unsqueeze(1) - prev_memory.unsqueeze(0)
        ).mean(dim=(2, 3, 4))
        next_distance = torch.abs(
            current_next.unsqueeze(1) - next_memory.unsqueeze(0)
        ).mean(dim=(2, 3, 4))
        distance = 0.5 * (prev_distance + next_distance)
        weights = torch.softmax(
            -distance / max(self.background_temperature, 1e-6),
            dim=1,
        )
        if self.hard_background_match:
            proto_idx = distance.argmin(dim=1)
            weights = torch.nn.functional.one_hot(
                proto_idx,
                num_classes=prev_memory.size(0),
            ).to(dtype=current_prev.dtype)
        matched_prev = torch.einsum("bk,khnm->bhnm", weights, prev_memory)
        matched_next = torch.einsum("bk,khnm->bhnm", weights, next_memory)
        return matched_prev, matched_next, weights

    @torch.no_grad()
    def _update_paired_memory(
        self,
        current_prev: Tensor,
        current_next: Tensor,
        weights: Tensor | None = None,
    ) -> None:
        if self.background_momentum is None or not self.training:
            return
        if (
            self.background_max_updates is not None
            and int(self.background_pair_update_count.item()) >= self.background_max_updates
        ):
            return

        if self.background_assoc_prev.dim() == 3:
            momentum = self.background_momentum
            updated_prev = momentum * self.background_assoc_prev + (1.0 - momentum) * current_prev.mean(dim=0)
            updated_next = momentum * self.background_assoc_next + (1.0 - momentum) * current_next.mean(dim=0)
            self.background_assoc_prev.copy_(self._normalize_assoc(updated_prev))
            self.background_assoc_next.copy_(self._normalize_assoc(updated_next))
            self.background_pair_update_count.add_(1)
            return

        if weights is None:
            raise ValueError("Paired prototype update requires assignment weights.")

        momentum = self.background_momentum
        weights = weights.detach()
        updated_prev = self.background_assoc_prev.clone()
        updated_next = self.background_assoc_next.clone()
        for proto_idx in range(self.background_assoc_prev.size(0)):
            proto_weights = weights[:, proto_idx]
            mass = proto_weights.sum()
            if mass <= 1e-6:
                continue
            batch_prev = (
                current_prev * proto_weights[:, None, None, None]
            ).sum(dim=0) / mass
            batch_next = (
                current_next * proto_weights[:, None, None, None]
            ).sum(dim=0) / mass
            updated_prev[proto_idx] = (
                momentum * self.background_assoc_prev[proto_idx]
                + (1.0 - momentum) * batch_prev
            )
            updated_next[proto_idx] = (
                momentum * self.background_assoc_next[proto_idx]
                + (1.0 - momentum) * batch_next
            )
        self.background_assoc_prev.copy_(self._normalize_assoc(updated_prev))
        self.background_assoc_next.copy_(self._normalize_assoc(updated_next))
        self.background_pair_update_count.add_(1)

    def forward(self, x: Tensor) -> tuple[Tensor, ...]:
        x_hat, s_all, q, q_bar = super().forward(x)

        s_detached = s_all.detach()
        assoc_last = s_detached[:, -1]
        assoc_prev = self._normalize_assoc(assoc_last[:, 0])
        assoc_next = self._normalize_assoc(assoc_last[:, 1])

        if self.enable_paired_transition_branch:
            matched_prev, matched_next, pair_weights = self._match_paired_memory(
                assoc_prev,
                assoc_next,
            )
            bg_dev = 0.5 * (
                torch.abs(assoc_prev - matched_prev) + torch.abs(assoc_next - matched_next)
            )
            bg_distance = bg_dev.mean(dim=(1, 2, 3))
            self._update_paired_memory(assoc_prev, assoc_next, pair_weights)
            q_bg = bg_dev.sum(dim=-2)
        else:
            current_assoc = self._normalize_assoc(s_detached[:, -1].mean(dim=1))
            matched_background, weights = self._match_memory(current_assoc, "background_assoc")
            bg_dev = torch.abs(current_assoc - matched_background)
            bg_distance = bg_dev.mean(dim=(1, 2, 3))
            self._update_memory(
                current_assoc,
                memory_name="background_assoc",
                counter_name="background_update_count",
                weights=weights,
            )
            q_bg = bg_dev.sum(dim=-2)

        q_bg_bar = self.background_detector(q_bg.flatten(1))
        q_bg_bar = q_bg_bar.reshape_as(q_bg)

        outputs: list[Tensor] = [x_hat, s_all, q, q_bar, q_bg, q_bg_bar]

        if self.enable_delta_branch:
            if self.enable_paired_transition_branch:
                current_delta_assoc = assoc_next - assoc_prev
                matched_delta_assoc = matched_next - matched_prev
                delta_dev = torch.abs(current_delta_assoc - matched_delta_assoc)
                delta_distance = delta_dev.mean(dim=(1, 2, 3))
            else:
                current_delta_assoc = self._normalize_assoc(torch.relu(assoc_prev - assoc_next))
                matched_delta_background, delta_weights = self._match_memory(
                    current_delta_assoc,
                    "background_delta_assoc",
                )
                delta_dev = torch.abs(current_delta_assoc - matched_delta_background)
                delta_distance = delta_dev.mean(dim=(1, 2, 3))
                self._update_memory(
                    current_delta_assoc,
                    memory_name="background_delta_assoc",
                    counter_name="background_delta_update_count",
                    weights=delta_weights,
                )
            q_delta = delta_dev.sum(dim=-2)
            q_delta_bar = self.background_delta_detector(q_delta.flatten(1))
            q_delta_bar = q_delta_bar.reshape_as(q_delta)
            outputs.extend([q_delta, q_delta_bar])

        if self.return_bg_distance:
            outputs.append(bg_distance)
        if self.enable_delta_branch and self.return_delta_distance:
            outputs.append(delta_distance)
        return tuple(outputs)
