import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.models_recur.sar73_recur import SAR73Recur


class SAR76Recur(SAR73Recur):
    """Clean reproduction of SAR76 anomaly branch."""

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
        is_diagonal_masked: bool = False,
    ):
        if num_patches != 2:
            raise ValueError("SAR76 requires num_patches == 2")
        super().__init__(
            input_size=input_size,
            window_size=window_size,
            model_size=model_size,
            num_layers=num_layers,
            num_heads=num_heads,
            num_patches=num_patches,
            dropout=dropout,
            is_diagonal_masked=is_diagonal_masked,
        )
        self.detector = nn.Sequential(
            nn.Linear(num_heads * input_size, detector_size),
            nn.ReLU(),
            nn.Linear(detector_size, num_heads * input_size),
            nn.ReLU(),
        )

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        x_hat, assoc_all = super().forward(x)

        assoc_detached = assoc_all.detach()
        assoc_reduced = assoc_detached[:, :, 0] - assoc_detached[:, :, 1]
        assoc_reduced = F.relu(assoc_reduced)

        # q: [B, H, N]
        q = assoc_reduced[:, -1].sum(dim=-2)

        q_bar = self.detector(q.flatten(1))
        q_bar = q_bar.reshape_as(q)
        return x_hat, assoc_all, q, q_bar


if __name__ == "__main__":
    model = SAR76Recur(
        input_size=25,
        window_size=100,
        model_size=128,
        num_layers=3,
        num_heads=8,
        num_patches=2,
        detector_size=64,
        dropout=0.1,
    )
    x = torch.randn(32, 100, 25)
    x_hat, assoc, q, q_bar = model(x)
    print(x.shape, x_hat.shape, assoc.shape, q.shape, q_bar.shape)
