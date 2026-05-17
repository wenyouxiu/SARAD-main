import torch
from torch import Tensor, nn

from src.models.components.sar76 import SAR76


class SAR76StateConditionedResidualTransition(SAR76):
    """State-conditioned residual transition descriptor.

    This variant uses the current-window residual state as the context of the
    residual transition. It still exposes a single q/q_bar reconstruction loss,
    so the final structural score is not a sum of independent branches.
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
        self.num_descriptor_terms = 14
        self.detector = nn.Sequential(
            nn.Linear(self.num_descriptor_terms * num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, self.num_descriptor_terms * num_heads * input_size),
            nn.ReLU(),
        )

    def _edge_distribution_terms(self, edge_values: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        abs_values = edge_values.abs()
        eps = torch.finfo(abs_values.dtype).eps
        abs_sum = abs_values.sum(dim=-2)
        abs_max = abs_values.max(dim=-2).values
        topk_mean = abs_values.topk(k=self.topk, dim=-2).values.mean(dim=-2)
        concentration = abs_max / (abs_sum + eps)
        return abs_sum, abs_max, topk_mean, concentration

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
        residual_prev = residual[:, 0]
        residual_next = residual[:, 1]
        delta_residual = residual_next - residual_prev

        pos = torch.relu(delta_residual)
        neg = torch.relu(-delta_residual)
        pos_sum = pos.sum(dim=-2)
        neg_sum = neg.sum(dim=-2)
        trans_abs_sum, trans_abs_max, trans_topk, trans_concentration = self._edge_distribution_terms(delta_residual)
        turnover = torch.minimum(pos_sum, neg_sum)

        state_pos_sum = torch.relu(residual_next).sum(dim=-2)
        state_neg_sum = torch.relu(-residual_next).sum(dim=-2)
        state_abs_sum, state_abs_max, state_topk, state_concentration = self._edge_distribution_terms(residual_next)

        # Interaction terms encode that the same transition can mean different
        # things under a diffuse state residual versus a concentrated one.
        conditioned_abs = trans_abs_sum * state_concentration
        conditioned_topk = trans_topk * state_concentration
        conditioned_turnover = turnover * state_concentration

        q = torch.stack(
            [
                pos_sum,
                neg_sum,
                trans_abs_sum,
                trans_abs_max,
                trans_topk,
                trans_concentration,
                turnover,
                state_pos_sum,
                state_neg_sum,
                state_abs_sum,
                state_topk,
                state_concentration,
                conditioned_abs,
                conditioned_turnover,
            ],
            dim=2,
        )
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        return x_hat, s_all, q, q_bar
