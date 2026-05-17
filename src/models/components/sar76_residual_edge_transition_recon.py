import torch
from torch import Tensor, nn

from src.models.components.sar76_static_biased_dynamic_residual import (
    SAR76StaticBiasedDynamicResidual,
)


class SAR76ResidualEdgeTransitionRecon(SAR76StaticBiasedDynamicResidual):
    """Reconstruct edge-level transition in dynamic-residual space."""

    def __init__(
        self,
        *args,
        edge_detector_size: int = 256,
        transition_direction: str = "increase",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        input_size = kwargs["input_size"]
        num_heads = kwargs["num_heads"]
        edge_dim = num_heads * input_size * input_size
        self.transition_direction = transition_direction
        self.edge_detector = nn.Sequential(
            nn.Linear(edge_dim, edge_detector_size),
            nn.ReLU(),
            nn.Linear(edge_detector_size, edge_dim),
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
        r_prev = residual[:, -1, 0]
        r_next = residual[:, -1, 1]

        if self.transition_direction == "increase":
            d_edge = torch.relu(r_next - r_prev)
        elif self.transition_direction == "decrease":
            d_edge = torch.relu(r_prev - r_next)
        elif self.transition_direction == "abs":
            d_edge = (r_next - r_prev).abs()
        else:
            raise ValueError(f"Unsupported transition_direction: {self.transition_direction}")

        d_edge_bar = self.edge_detector(d_edge.flatten(1)).reshape_as(d_edge)
        q = d_edge.sum(dim=-2)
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
            "d_edge": d_edge,
            "d_edge_bar": d_edge_bar,
            "q": q,
            "q_bar": q_bar,
            "cohesion_loss": cohesion_loss,
            "sparse_loss": sparse_loss,
        }
