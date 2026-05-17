import torch
from torch import Tensor, nn

from src.models.components.sar76_static_biased_dynamic_residual import (
    SAR76StaticBiasedDynamicResidual,
)


class SAR76StateConditionedDrift(SAR76StaticBiasedDynamicResidual):
    """Static-skeleton residual innovation fused into SARAD structural drift."""

    def __init__(
        self,
        *args,
        predictor_hidden_size: int = 64,
        innovation_alpha: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        input_size = kwargs["input_size"]
        num_heads = kwargs["num_heads"]
        residual_size = num_heads * input_size
        self.innovation_alpha = innovation_alpha
        self.residual_predictor = nn.Sequential(
            nn.Linear(residual_size, predictor_hidden_size),
            nn.ReLU(),
            nn.Linear(predictor_hidden_size, residual_size),
            nn.ReLU(),
        )
        self.innovation_gate = nn.Sequential(
            nn.Linear(residual_size * 2, predictor_hidden_size),
            nn.ReLU(),
            nn.Linear(predictor_hidden_size, residual_size),
        )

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

        s_last = s_all[:, -1].detach()
        g_last = static_graphs[-1].detach()

        s1 = s_last[:, 0]
        s2 = s_last[:, 1]
        r1_map = torch.relu(s1 - g_last.unsqueeze(0))
        r2_map = torch.relu(s2 - g_last.unsqueeze(0))

        r1 = r1_map.sum(dim=-2)
        r2 = r2_map.sum(dim=-2)
        r2_hat = self.residual_predictor(r1.flatten(1)).reshape_as(r2)

        innovation = torch.relu(r2 - r2_hat)
        q_local = torch.relu(s1 - s2).sum(dim=-2)
        gate_input = torch.cat([q_local.flatten(1), innovation.flatten(1)], dim=-1)
        gate = torch.sigmoid(self.innovation_gate(gate_input)).reshape_as(q_local)
        q_fused = q_local + float(self.innovation_alpha) * gate * innovation
        q_bar = self.detector(q_fused.flatten(1)).reshape_as(q_fused)

        static_target = static_graphs.unsqueeze(0).expand_as(s_all[:, :, 0])
        cohesion_loss = (
            torch.nn.functional.mse_loss(s_all[:, :, 0], static_target, reduction="none").mean(dim=(1, 2, 3, 4))
            + torch.nn.functional.mse_loss(s_all[:, :, 1], static_target, reduction="none").mean(dim=(1, 2, 3, 4))
        )
        residual_all = torch.relu(s_all.detach() - static_graphs.detach().unsqueeze(0).unsqueeze(2))
        sparse_loss = residual_all.mean(dim=(1, 2, 3, 4, 5))
        pred_loss = torch.nn.functional.mse_loss(r2_hat, r2, reduction="none").mean(dim=(1, 2))

        return {
            "x_hat": x_hat,
            "s_all": s_all,
            "static_graphs": static_graphs,
            "q": q_fused,
            "q_bar": q_bar,
            "q_local": q_local,
            "innovation": innovation,
            "r1": r1,
            "r2": r2,
            "r2_hat": r2_hat,
            "cohesion_loss": cohesion_loss,
            "sparse_loss": sparse_loss,
            "pred_loss": pred_loss,
        }
