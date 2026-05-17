from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
from lightning import LightningModule
from torchmetrics import MeanMetric

from src.models.components.sar76_subsystem_edge_transition import SAR76SubsystemEdgeTransition
from src.utils.record import save_scores
from src.utils.vus import calculate_all_metrics


class SAR76SubsystemEdgeTransitionModule(LightningModule):
    def __init__(
        self,
        net: SAR76SubsystemEdgeTransition,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
        output_dir: str,
        dataset: str = "PSM",
        recon_weight: float = 1.0,
        cluster_weight: float = 100.0,
        score_mode: str = "max",
        score_power: float = 2.0,
    ) -> None:
        super().__init__()
        torch.set_float32_matmul_precision("medium")
        self.save_hyperparameters(logger=False, ignore="net")
        self.net = net
        self.criterion = torch.nn.MSELoss(reduction="none")
        self.train_loss = MeanMetric()
        self.train_recon_loss = MeanMetric()
        self.train_cluster_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_recon_loss = MeanMetric()
        self.val_cluster_loss = MeanMetric()
        self.register_buffer("score_mean", torch.tensor(0.0))
        self.register_buffer("score_std", torch.tensor(1.0))
        self.register_buffer("cluster_mean", torch.zeros(1))
        self.register_buffer("cluster_std", torch.ones(1))

    @staticmethod
    def _metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
        metrics = calculate_all_metrics(y, scores)
        keep = {
            "auc-pr",
            "auc-roc",
            "best_f1",
            "best_threshold",
            "best_point_f1",
            "best_point_precision",
            "best_point_recall",
            "best_point_threshold",
        }
        return {k: v for k, v in metrics.items() if k in keep}

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.net(x)

    def model_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> dict[str, Any]:
        x, y = batch
        out = self(x)
        recon_losses = self.criterion(out["x_hat"], x).mean(dim=(1, 2))
        cluster_losses = out["cluster_losses"]
        cluster_loss = cluster_losses.mean(dim=1)
        if self.hparams.score_mode == "max":
            scores = out["scores"]
        elif self.hparams.score_mode == "mean":
            scores = out["mean_losses"]
        elif self.hparams.score_mode in {"power", "power_sum"}:
            cluster_mean = self.cluster_mean.to(cluster_losses.device, cluster_losses.dtype)
            cluster_std = self.cluster_std.to(cluster_losses.device, cluster_losses.dtype).clamp_min(1e-6)
            cluster_z = (cluster_losses - cluster_mean) / cluster_std
            cluster_pos = torch.relu(cluster_z)
            power = max(float(self.hparams.score_power), 1e-6)
            if self.hparams.score_mode == "power":
                scores = (cluster_pos.pow(power).mean(dim=1) + 1e-8).pow(1.0 / power)
            else:
                scores = cluster_pos.pow(power).mean(dim=1)
        else:
            raise ValueError(f"Unsupported score_mode: {self.hparams.score_mode}")
        return {
            "y": y,
            "recon_losses": recon_losses,
            "cluster_losses": cluster_loss,
            "cluster_matrix": cluster_losses,
            "scores": scores,
        }

    def _loss_from_output(self, output: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        recon_loss = output["recon_losses"].mean()
        cluster_loss = output["cluster_losses"].mean()
        loss = self.hparams.recon_weight * recon_loss + self.hparams.cluster_weight * cluster_loss
        return loss, recon_loss, cluster_loss

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> Dict[str, Any]:
        output = self.model_step(batch)
        loss, recon_loss, cluster_loss = self._loss_from_output(output)
        self.train_recon_loss(recon_loss)
        self.train_cluster_loss(cluster_loss)
        self.train_loss(loss)
        self.log("train/recon_loss", self.train_recon_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/cluster_loss", self.train_cluster_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
        return {"loss": loss}

    def on_validation_epoch_start(self) -> None:
        self.val_scores = []
        self.val_cluster_raw = []

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        output = self.model_step(batch)
        loss, recon_loss, cluster_loss = self._loss_from_output(output)
        self.val_recon_loss(recon_loss)
        self.val_cluster_loss(cluster_loss)
        self.val_loss(loss)
        self.log("val/recon_loss", self.val_recon_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/cluster_loss", self.val_cluster_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.val_scores.append(output["scores"].detach().cpu().numpy())
        self.val_cluster_raw.append(output["cluster_matrix"].detach().cpu().numpy())

    def on_validation_epoch_end(self) -> None:
        if not hasattr(self, "val_scores") or len(self.val_scores) == 0:
            return
        if self.hparams.score_mode in {"power", "power_sum"}:
            # Recompute validation scores after fitting per-cluster normalizers.
            cluster_raw = np.concatenate(self.val_cluster_raw)
            self.cluster_mean = torch.tensor(cluster_raw.mean(axis=0), device=self.device, dtype=torch.float32)
            self.cluster_std = torch.tensor(cluster_raw.std(axis=0), device=self.device, dtype=torch.float32).clamp_min(1e-6)
            cluster_z = (cluster_raw - cluster_raw.mean(axis=0)) / np.maximum(cluster_raw.std(axis=0), 1e-6)
            cluster_pos = np.maximum(cluster_z, 0.0)
            power = max(float(self.hparams.score_power), 1e-6)
            if self.hparams.score_mode == "power":
                scores = (np.mean(cluster_pos**power, axis=1) + 1e-8) ** (1.0 / power)
            else:
                scores = np.mean(cluster_pos**power, axis=1)
        else:
            scores = np.concatenate(self.val_scores)
        self.score_mean = torch.tensor(scores.mean(), device=self.device)
        self.score_std = torch.tensor(scores.std(), device=self.device).clamp_min(1e-6)
        self.log("val/scores_mean", scores.mean(), on_epoch=True)
        self.log("val/scores_std", scores.std(), on_epoch=True)

    def on_test_start(self) -> None:
        self.test_ys = []
        self.test_scores = []

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        output = self.model_step(batch)
        scores = (output["scores"] - self.score_mean) / self.score_std.clamp_min(1e-6)
        self.test_ys.append(output["y"].detach().cpu().numpy())
        self.test_scores.append(scores.detach().cpu().numpy())

    def on_test_epoch_end(self) -> None:
        y = np.concatenate(self.test_ys)
        scores = np.concatenate(self.test_scores)
        save_scores(y, scores, 0.0, "SAR76-SubsystemEdgeTransition", self.hparams.dataset, "logs/models/")
        for metric, value in self._metrics(y, scores).items():
            self.log(f"test/{metric}", value, on_epoch=True, prog_bar=True)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(self.net.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler}}
        return {"optimizer": optimizer}
