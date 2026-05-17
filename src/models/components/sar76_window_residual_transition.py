import torch
from torch import Tensor, nn

from src.models.components.sar76 import SAR76


class SAR76WindowResidualTransition(SAR76):
    """SARAD variant using window-local residual transition descriptors.

    The original SARAD detector models the decay between raw association maps.
    Here each patch first builds its own head-averaged topology as a local state
    skeleton, then the detector models transitions of head-wise residuals.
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
        self.detector = nn.Sequential(
            nn.Linear(2 * num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, 2 * num_heads * input_size),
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

        s_last = s_all[:, -1].detach()
        # shape: [B, 2, 1, N, N]. This is the current-window state skeleton.
        local_skeleton = s_last.mean(dim=2, keepdim=True)
        residual = s_last - local_skeleton
        residual_prev = residual[:, 0]
        residual_next = residual[:, 1]
        delta_residual = residual_next - residual_prev

        # Keep both strengthening and weakening transitions instead of only
        # SARAD-style association decay.
        q_pos = torch.relu(delta_residual).sum(dim=-2)
        q_neg = torch.relu(-delta_residual).sum(dim=-2)
        q = torch.stack([q_pos, q_neg], dim=2)

        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        return x_hat, s_all, q, q_bar
