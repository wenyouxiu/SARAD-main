import torch
from torch import Tensor, nn

from src.models_recur.sarad_layers import Decoder, Embedding, Patching, SpatialEncoder, Unpatching


class SAR73Recur(nn.Module):
    """Clean reproduction of the SAR73 backbone."""

    def __init__(
        self,
        input_size: int,
        window_size: int,
        model_size: int,
        num_layers: int,
        num_heads: int,
        num_patches: int,
        dropout: float,
        is_diagonal_masked: bool = True,
    ):
        super().__init__()
        if window_size % num_patches != 0:
            raise ValueError("window_size must be divisible by num_patches")

        patch_size = window_size // num_patches
        feedforward_size = 4 * model_size

        self.patching = Patching(num_patches)
        self.embedding = Embedding(input_size, patch_size, model_size, dropout)
        self.encoders = nn.ModuleList(
            [
                SpatialEncoder(
                    input_size=input_size,
                    model_size=model_size,
                    feedforward_size=feedforward_size,
                    num_heads=num_heads,
                    dropout=dropout,
                    bias=True,
                    is_diagonal_masked=is_diagonal_masked,
                )
                for _ in range(num_layers)
            ]
        )
        self.decoder = Decoder(patch_size, model_size)
        self.unpatching = Unpatching()

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        x_patch = self.patching(x)
        z = self.embedding(x_patch)

        assoc_layers = []
        for encoder in self.encoders:
            z, assoc = encoder(z)
            assoc_layers.append(assoc)

        assoc_all = torch.stack(assoc_layers, dim=1)
        x_hat = self.decoder(z)
        x_hat = self.unpatching(x_hat)
        return x_hat, assoc_all


if __name__ == "__main__":
    model = SAR73Recur(
        input_size=25,
        window_size=100,
        model_size=128,
        num_layers=3,
        num_heads=8,
        num_patches=2,
        dropout=0.1,
    )
    x = torch.randn(32, 100, 25)
    x_hat, assoc = model(x)
    print(x.shape, x_hat.shape, assoc.shape)

