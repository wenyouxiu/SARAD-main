import torch
from torch import Tensor, nn

from src.models.components.sar76 import SAR76


class SAR76GraphReconM2N2Static(SAR76):
    """Graph-space reconstruction sanity check inspired by M2N2.

    SARAD is used as the graph extractor. The target graph is the head-averaged
    association map of the current/target patch, and an MLP autoencoder learns
    to reconstruct normal graph structures.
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
        graph_hidden_size: int = 128,
        graph_latent_size: int = 32,
    ):
        assert num_patches == 2, "Number of patches must be 2."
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
        graph_size = input_size * input_size
        self.detector = nn.Sequential(
            nn.Linear(graph_size, graph_hidden_size),
            nn.ReLU(),
            nn.Linear(graph_hidden_size, graph_latent_size),
            nn.ReLU(),
            nn.Linear(graph_latent_size, graph_hidden_size),
            nn.ReLU(),
            nn.Linear(graph_hidden_size, graph_size),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x_patch = self.patching(x)
        z = self.embedding(x_patch)

        s_all = []
        for encoder in self.encoders:
            z, s_layer = encoder(z)
            s_all.append(s_layer)
        s_all = torch.stack(s_all, dim=1)

        x_hat = self.unpatching(self.decoder(z))

        # Target the current patch graph. Head-averaging gives one graph A_t.
        s_last = s_all[:, -1].detach()
        q = s_last[:, 1].mean(dim=1)
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        return x_hat, s_all, q, q_bar
