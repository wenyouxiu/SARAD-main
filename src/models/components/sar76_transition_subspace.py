import torch
from torch import Tensor, nn

from src.models.components.sar76 import SAR76


class SAR76TransitionSubspace(SAR76):
    """SARAD transition anomaly via a normal transition subspace.

    The SARAD encoder is kept unchanged. We learn a low-rank subspace of normal
    edge-level structural transitions from normal training windows and score the
    orthogonal transition energy at test time.
    """

    def __init__(
        self,
        *args,
        subspace_rank: int = 32,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        input_size = kwargs["input_size"]
        num_heads = kwargs["num_heads"]
        self.transition_dim = num_heads * input_size * input_size
        self.subspace_rank = subspace_rank
        self.U = nn.Parameter(torch.empty(self.transition_dim, subspace_rank))
        nn.init.orthogonal_(self.U)

    def _transition_vector(self, s_all: Tensor) -> Tensor:
        s_last = s_all[:, -1].detach()
        s_prev = s_last[:, 0]
        s_next = s_last[:, 1]
        # Signed transition keeps direction information that SARAD's ReLU
        # summary discards.
        delta = s_next - s_prev
        return delta.flatten(1)

    def project_transition(self, delta: Tensor) -> tuple[Tensor, Tensor]:
        basis = self.U
        coeff = delta @ basis
        delta_hat = coeff @ basis.T
        residual = delta - delta_hat
        return delta_hat, residual

    def orthogonal_loss(self) -> Tensor:
        eye = torch.eye(self.subspace_rank, device=self.U.device, dtype=self.U.dtype)
        gram = self.U.T @ self.U
        return torch.nn.functional.mse_loss(gram, eye)

    def forward(self, x: Tensor) -> dict[str, Tensor]:
        x_hat, s_all, q, q_bar = super().forward(x)
        delta = self._transition_vector(s_all)
        delta_hat, residual = self.project_transition(delta)
        transition_losses = residual.pow(2).mean(dim=1)
        return {
            "x_hat": x_hat,
            "s_all": s_all,
            "q": q,
            "q_bar": q_bar,
            "delta": delta,
            "delta_hat": delta_hat,
            "transition_losses": transition_losses,
            "ortho_loss": self.orthogonal_loss(),
        }
