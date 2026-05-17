import torch
from torch import Tensor, nn

from src.models.components.sar76_static_biased_dynamic_residual import (
    SAR76StaticBiasedDynamicResidual,
)


class SAR76DynamicResidualRecon(SAR76StaticBiasedDynamicResidual):
    """Reconstruct dynamic residual maps around a learned static skeleton."""

    def __init__(
        self,
        *args,
        residual_hidden_size: int = 64,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        input_size = kwargs["input_size"]
        num_heads = kwargs["num_heads"]
        residual_size = num_heads * input_size * input_size
        self.residual_reconstructor = nn.Sequential(
            nn.Linear(residual_size, residual_hidden_size),
            nn.ReLU(),
            nn.Linear(residual_hidden_size, residual_size),
            nn.ReLU(),
        )

    def _reconstruct_residual(self, residual: Tensor) -> Tensor:
        return self.residual_reconstructor(residual.flatten(1)).reshape_as(residual)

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
        g_last = static_graphs[-1].detach()
        s_last = s_detached[:, -1]
        r1 = torch.relu(s_last[:, 0] - g_last.unsqueeze(0))
        r2 = torch.relu(s_last[:, 1] - g_last.unsqueeze(0))
        r1_hat = self._reconstruct_residual(r1)
        r2_hat = self._reconstruct_residual(r2)

        static_target = static_graphs.unsqueeze(0).expand_as(s_all[:, :, 0])
        cohesion_loss = (
            torch.nn.functional.mse_loss(s_all[:, :, 0], static_target, reduction="none").mean(dim=(1, 2, 3, 4))
            + torch.nn.functional.mse_loss(s_all[:, :, 1], static_target, reduction="none").mean(dim=(1, 2, 3, 4))
        )
        residual_all = torch.relu(s_detached - static_graphs.detach().unsqueeze(0).unsqueeze(2))
        sparse_loss = residual_all.mean(dim=(1, 2, 3, 4, 5))
        residual_recon_loss = (
            torch.nn.functional.mse_loss(r1_hat, r1, reduction="none").mean(dim=(1, 2, 3))
            + torch.nn.functional.mse_loss(r2_hat, r2, reduction="none").mean(dim=(1, 2, 3))
        )

        return {
            "x_hat": x_hat,
            "s_all": s_all,
            "static_graphs": static_graphs,
            "r1": r1,
            "r2": r2,
            "r1_hat": r1_hat,
            "r2_hat": r2_hat,
            "cohesion_loss": cohesion_loss,
            "sparse_loss": sparse_loss,
            "residual_recon_loss": residual_recon_loss,
        }
