from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
from lightning import LightningModule
from torchmetrics import MeanMetric

from src.models.components.sar76_stable_residual_attention import (
    StableResidualAttentionSAR76,
)
from src.utils.record import save_scores
from src.utils.vus import calculate_all_metrics


class StableResidualAttentionSAR76Module(LightningModule):
    """Training module for skeleton-guided SARAD structural drift."""

    def __init__(
        self,
        net: StableResidualAttentionSAR76,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
        output_dir: str,
        dataset: str = "MSL",
        recon_weight: float = 1.0,
        detec_weight: float = 100.0,
        base_weight: float = 0.1,
    ) -> None:
        super().__init__()
        torch.set_float32_matmul_precision("medium")
        self.save_hyperparameters(logger=False, ignore="net")
        self.net = net
        self.criterion = torch.nn.MSELoss(reduction="none")
        self.train_loss = MeanMetric()
        self.train_recon_loss = MeanMetric()
        self.train_detec_loss = MeanMetric()
        self.train_base_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_recon_loss = MeanMetric()
        self.val_detec_loss = MeanMetric()
        self.val_base_loss = MeanMetric()
        self.register_buffer("score_mean", torch.tensor(0.0))
        self.register_buffer("score_std", torch.tensor(1.0))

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
        detec_losses = self.criterion(out["q_bar"], out["q"]).mean(dim=(1, 2))
        return {
            "y": y,
            "recon_losses": recon_losses,
            "detec_losses": detec_losses,
            "base_loss": out["base_loss"],
            "scores": detec_losses,
        }

    def _loss_from_output(
        self, output: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        recon_loss = output["recon_losses"].mean()
        detec_loss = output["detec_losses"].mean()
        base_loss = output["base_loss"]
        loss = (
            self.hparams.recon_weight * recon_loss
            + self.hparams.detec_weight * detec_loss
            + self.hparams.base_weight * base_loss
        )
        return loss, recon_loss, detec_loss, base_loss

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> Dict[str, Any]:
        output = self.model_step(batch)
        loss, recon_loss, detec_loss, base_loss = self._loss_from_output(output)
        self.train_recon_loss(recon_loss)
        self.train_detec_loss(detec_loss)
        self.train_base_loss(base_loss)
        self.train_loss(loss)
        self.log("train/recon_loss", self.train_recon_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/detec_loss", self.train_detec_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/base_loss", self.train_base_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
        return {"loss": loss}

    def on_validation_epoch_start(self) -> None:
        self.val_scores = []

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        output = self.model_step(batch)
        loss, recon_loss, detec_loss, base_loss = self._loss_from_output(output)
        self.val_recon_loss(recon_loss)
        self.val_detec_loss(detec_loss)
        self.val_base_loss(base_loss)
        self.val_loss(loss)
        self.log("val/recon_loss", self.val_recon_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/detec_loss", self.val_detec_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/base_loss", self.val_base_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.val_scores.append(output["scores"].detach().cpu().numpy())

    def on_validation_epoch_end(self) -> None:
        if not hasattr(self, "val_scores") or len(self.val_scores) == 0:
            return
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
        save_scores(y, scores, 0.0, "SAR76-StableResidualAttention", self.hparams.dataset, "logs/models/")
        for metric, value in self._metrics(y, scores).items():
            self.log(f"test/{metric}", value, on_epoch=True, prog_bar=True)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(self.net.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler}}
        return {"optimizer": optimizer}
