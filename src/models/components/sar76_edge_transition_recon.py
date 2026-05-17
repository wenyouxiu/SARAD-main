import torch
from torch import Tensor, nn

from src.models.components.sar73 import SAR73


class SAR76EdgeTransitionRecon(SAR73):
    """SARAD variant that reconstructs the full edge-level transition matrix."""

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
        edge_detector_size: int = 256,
    ):
        assert num_patches == 2, "Number of patches must be 2."
        super().__init__(
            input_size,
            window_size,
            model_size,
            num_layers,
            num_heads,
            num_patches,
            dropout,
            is_diagnoal_masked,
        )
        edge_dim = num_heads * input_size * input_size
        self.edge_detector = nn.Sequential(
            nn.Linear(edge_dim, edge_detector_size),
            nn.ReLU(),
            nn.Linear(edge_detector_size, edge_dim),
            nn.ReLU(),
        )
        # Keep SARAD's q-level detector for diagnosis only.
        self.detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        x_patch = self.patching(x)
        z = self.embedding(x_patch)

        s_all = []
        for encoder in self.encoders:
            z, s_layer = encoder(z)
            s_all.append(s_layer)
        s_all = torch.stack(s_all, dim=1)
        x_hat = self.unpatching(self.decoder(z))

        s_last = s_all[:, -1].detach()
        d_edge = torch.relu(s_last[:, 0] - s_last[:, 1])
        d_edge_bar = self.edge_detector(d_edge.flatten(1)).reshape_as(d_edge)

        q = d_edge.sum(dim=-2)
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        return {
            "x_hat": x_hat,
            "s_all": s_all,
            "d_edge": d_edge,
            "d_edge_bar": d_edge_bar,
            "q": q,
            "q_bar": q_bar,
        }
