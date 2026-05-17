import numpy as np
import torch
from torch import Tensor, nn

from src.models.components.sar73 import SAR73


class SAR76SubsystemEdgeTransition(SAR73):
    """Subsystem-aware edge transition reconstruction."""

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
        cluster_path: str = "data/background/PSM_corr_cluster3.npy",
        edge_detector_size: int = 128,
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
        labels = np.load(cluster_path)
        clusters = [np.where(labels == cid)[0].astype(np.int64) for cid in sorted(np.unique(labels))]
        self.cluster_sizes = [len(c) for c in clusters]
        self.num_heads = num_heads
        for idx, cluster in enumerate(clusters):
            self.register_buffer(f"cluster_{idx}", torch.tensor(cluster, dtype=torch.long))

        self.edge_detectors = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(num_heads * size * size, edge_detector_size),
                    nn.ReLU(),
                    nn.Linear(edge_detector_size, num_heads * size * size),
                    nn.ReLU(),
                )
                for size in self.cluster_sizes
            ]
        )

    def _cluster_indices(self) -> list[Tensor]:
        return [getattr(self, f"cluster_{idx}") for idx in range(len(self.cluster_sizes))]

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
        s_prev = s_last[:, 0]
        s_next = s_last[:, 1]

        cluster_losses = []
        for detector, indices in zip(self.edge_detectors, self._cluster_indices()):
            local_prev = s_prev.index_select(-2, indices).index_select(-1, indices)
            local_next = s_next.index_select(-2, indices).index_select(-1, indices)
            local_d = torch.relu(local_prev - local_next)
            local_hat = detector(local_d.flatten(1)).reshape_as(local_d)
            local_loss = torch.nn.functional.mse_loss(local_hat, local_d, reduction="none").mean(dim=(1, 2, 3))
            cluster_losses.append(local_loss)

        cluster_losses = torch.stack(cluster_losses, dim=1)
        scores = cluster_losses.max(dim=1).values
        mean_losses = cluster_losses.mean(dim=1)

        return {
            "x_hat": x_hat,
            "s_all": s_all,
            "cluster_losses": cluster_losses,
            "scores": scores,
            "mean_losses": mean_losses,
        }
