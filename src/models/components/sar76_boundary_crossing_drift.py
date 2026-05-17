import torch
from torch import Tensor

from src.models.components.sar76_static_biased_dynamic_residual import (
    SAR76StaticBiasedDynamicResidual,
)


class SAR76BoundaryCrossingDrift(SAR76StaticBiasedDynamicResidual):
    """SARAD drift over normal-boundary crossing residuals."""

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

        boundary_crossing = torch.relu(residual[:, :, 1] - residual[:, :, 0])
        q = boundary_crossing[:, -1].sum(dim=-2)
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        static_target = static_graphs.unsqueeze(0).expand_as(s_all[:, :, 0])
        cohesion_loss = (
            torch.nn.functional.mse_loss(s_all[:, :, 0], static_target, reduction="none").mean(dim=(1, 2, 3, 4))
            + torch.nn.functional.mse_loss(s_all[:, :, 1], static_target, reduction="none").mean(dim=(1, 2, 3, 4))
        )
        sparse_loss = residual.mean(dim=(1, 2, 3, 4, 5))
        crossing_energy = boundary_crossing[:, -1].mean(dim=(1, 2, 3))

        return {
            "x_hat": x_hat,
            "s_all": s_all,
            "static_graphs": static_graphs,
            "q": q,
            "q_bar": q_bar,
            "cohesion_loss": cohesion_loss,
            "sparse_loss": sparse_loss,
            "crossing_energy": crossing_energy,
        }
