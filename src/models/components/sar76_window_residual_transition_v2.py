import torch
from torch import Tensor, nn

from src.models.components.sar76 import SAR76


class SAR76WindowResidualTransitionV2(SAR76):
    """Window-local residual transition with richer edge-distribution descriptors."""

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
        topk: int = 3,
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
        self.topk = min(int(topk), input_size)
        self.num_descriptor_terms = 7
        self.detector = nn.Sequential(
            nn.Linear(self.num_descriptor_terms * num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, self.num_descriptor_terms * num_heads * input_size),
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
        local_skeleton = s_last.mean(dim=2, keepdim=True)
        residual = s_last - local_skeleton
        delta_residual = residual[:, 1] - residual[:, 0]

        pos = torch.relu(delta_residual)
        neg = torch.relu(-delta_residual)
        abs_delta = delta_residual.abs()
        eps = torch.finfo(abs_delta.dtype).eps

        pos_sum = pos.sum(dim=-2)
        neg_sum = neg.sum(dim=-2)
        abs_sum = abs_delta.sum(dim=-2)
        abs_max = abs_delta.max(dim=-2).values
        topk_mean = abs_delta.topk(k=self.topk, dim=-2).values.mean(dim=-2)
        concentration = abs_max / (abs_sum + eps)
        turnover = torch.minimum(pos_sum, neg_sum)

        q = torch.stack(
            [
                pos_sum,
                neg_sum,
                abs_sum,
                abs_max,
                topk_mean,
                concentration,
                turnover,
            ],
            dim=2,
        )
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        return x_hat, s_all, q, q_bar
