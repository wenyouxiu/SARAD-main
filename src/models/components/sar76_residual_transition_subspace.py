import torch
from torch import Tensor, nn

from src.models.components.sar76_static_biased_dynamic_residual import (
    SAR76StaticBiasedDynamicResidual,
)


class SAR76ResidualTransitionSubspace(SAR76StaticBiasedDynamicResidual):
    """Normal transition subspace in dynamic-residual space."""

    def __init__(
        self,
        *args,
        subspace_rank: int = 32,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        input_size = kwargs["input_size"]
        num_heads = kwargs["num_heads"]
        self.transition_dim = num_heads * input_size * input_size
        self.subspace_rank = subspace_rank
        self.U = nn.Parameter(torch.empty(self.transition_dim, subspace_rank))
        nn.init.orthogonal_(self.U)

    def project_transition(self, delta: Tensor) -> tuple[Tensor, Tensor]:
        coeff = delta @ self.U
        delta_hat = coeff @ self.U.T
        residual = delta - delta_hat
        return delta_hat, residual

    def orthogonal_loss(self) -> Tensor:
        eye = torch.eye(self.subspace_rank, device=self.U.device, dtype=self.U.dtype)
        return torch.nn.functional.mse_loss(self.U.T @ self.U, eye)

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
        r_prev = residual[:, -1, 0]
        r_next = residual[:, -1, 1]
        delta_r = (r_next - r_prev).flatten(1)
        delta_hat, orth_residual = self.project_transition(delta_r)
        transition_losses = orth_residual.pow(2).mean(dim=1)

        dynamic_drift = torch.relu(r_next - r_prev)
        q = dynamic_drift.sum(dim=-2)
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
            "delta": delta_r,
            "delta_hat": delta_hat,
            "transition_losses": transition_losses,
            "ortho_loss": self.orthogonal_loss(),
            "cohesion_loss": cohesion_loss,
            "sparse_loss": sparse_loss,
        }
