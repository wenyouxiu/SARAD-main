import torch
from torch import Tensor, nn

from src.models.components.sar73 import SAR73


class RelationAuditor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, input_size),
            nn.ReLU(),
        )

    def forward(self, s: Tensor) -> Tensor:
        return self.net(s)


class SAR76StateAmplifiedDrift(SAR73):
    """SARAD with structure-state amplified drift.

    The Transformer part is unchanged. The relation auditor does not replace
    SARAD's raw drift; it estimates structural state abnormality and uses it to
    amplify the original drift.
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
        auditor_hidden_size: int = 64,
        amplification_alpha: float = 5.0,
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
        self.amplification_alpha = amplification_alpha
        self.relation_auditor = RelationAuditor(
            input_size=input_size,
            hidden_size=auditor_hidden_size,
            dropout=dropout,
        )
        self.detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

    @staticmethod
    def _normalize_assoc(s: Tensor) -> Tensor:
        s = s.clamp_min(0.0)
        return s / s.sum(dim=-1, keepdim=True).clamp_min(1e-6)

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
        s1 = self._normalize_assoc(s_last[:, 0])
        s2 = self._normalize_assoc(s_last[:, 1])

        s1_hat = self._normalize_assoc(self.relation_auditor(s1))
        s2_hat = self._normalize_assoc(self.relation_auditor(s2))

        state_error = (s2 - s2_hat).abs()
        raw_drift = torch.relu(s1 - s2)
        amplified_drift = (1.0 + float(self.amplification_alpha) * state_error.detach()) * raw_drift
        q = amplified_drift.sum(dim=-2)
        q_bar = self.detector(q.flatten(1)).reshape_as(q)

        struct_loss = (
            torch.nn.functional.mse_loss(s1_hat, s1, reduction="none").mean(dim=(1, 2, 3))
            + torch.nn.functional.mse_loss(s2_hat, s2, reduction="none").mean(dim=(1, 2, 3))
        )

        return {
            "x_hat": x_hat,
            "s1": s1,
            "s2": s2,
            "s1_hat": s1_hat,
            "s2_hat": s2_hat,
            "q": q,
            "q_bar": q_bar,
            "struct_loss": struct_loss,
        }
