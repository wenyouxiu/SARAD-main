import torch
from torch import Tensor, nn

from src.models.components.sar73 import SAR73


class RelationStructureReconstructor(nn.Module):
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


class SAR76RelationReconDrift(SAR73):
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
        relation_hidden_size: int = 128,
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
        self.input_size = input_size
        self.num_heads = num_heads

        self.relation_reconstructor = RelationStructureReconstructor(
            input_size=input_size,
            hidden_size=relation_hidden_size,
            dropout=dropout,
        )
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

        s_last = s_all[:, -1]
        s1 = s_last[:, 0].detach()
        s2 = s_last[:, 1].detach()
        s3 = self.relation_reconstructor(s1)
        s4 = self.relation_reconstructor(s2)

        old_drift = torch.relu(s1 - s2)
        new_drift = torch.relu(s3 - s4)

        q_old = old_drift.sum(dim=-2)
        q_new = new_drift.sum(dim=-2)
        q_bar = self.detector(q_new.flatten(1)).reshape_as(q_new)

        return {
            "x_hat": x_hat,
            "s_all": s_all,
            "s1": s1,
            "s2": s2,
            "s3": s3,
            "s4": s4,
            "q": q_new,
            "q_bar": q_bar,
            "q_target": q_old,
        }
