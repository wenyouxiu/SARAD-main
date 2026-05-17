from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
from lightning import LightningModule
from torchmetrics import MeanMetric

from src.models.components.sar76_residual_transition_subspace import (
    SAR76ResidualTransitionSubspace,
)
from src.utils.record import save_scores
from src.utils.vus import calculate_all_metrics


class SAR76ResidualTransitionSubspaceModule(LightningModule):
    def __init__(
        self,
        net: SAR76ResidualTransitionSubspace,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
        output_dir: str,
        dataset: str = "PSM",
        recon_weight: float = 1.0,
        detec_weight: float = 100.0,
        transition_weight: float = 100.0,
        ortho_weight: float = 1.0,
        cohesion_weight: float = 1.0,
        sparse_weight: float = 0.1,
        score_mode: str = "transition",
    ) -> None:
        super().__init__()
        torch.set_float32_matmul_precision("medium")
        self.save_hyperparameters(logger=False, ignore="net")
        self.net = net
        self.criterion = torch.nn.MSELoss(reduction="none")
        self.train_loss = MeanMetric()
        self.train_recon_loss = MeanMetric()
        self.train_detec_loss = MeanMetric()
        self.train_transition_loss = MeanMetric()
        self.train_cohesion_loss = MeanMetric()
        self.train_sparse_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_recon_loss = MeanMetric()
        self.val_detec_loss = MeanMetric()
        self.val_transition_loss = MeanMetric()
        self.val_cohesion_loss = MeanMetric()
        self.val_sparse_loss = MeanMetric()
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
        if self.hparams.score_mode == "transition":
            scores = out["transition_losses"]
        elif self.hparams.score_mode == "sparse":
            scores = out["sparse_loss"]
        elif self.hparams.score_mode == "detec":
            scores = detec_losses
        else:
            raise ValueError(f"Unsupported score_mode: {self.hparams.score_mode}")
        return {
            "y": y,
            "recon_losses": recon_losses,
            "detec_losses": detec_losses,
            "transition_losses": out["transition_losses"],
            "ortho_loss": out["ortho_loss"],
            "cohesion_losses": out["cohesion_loss"],
            "sparse_losses": out["sparse_loss"],
            "scores": scores,
        }

    def _loss_from_output(
        self, output: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        recon_loss = output["recon_losses"].mean()
        detec_loss = output["detec_losses"].mean()
        transition_loss = output["transition_losses"].mean()
        cohesion_loss = output["cohesion_losses"].mean()
        sparse_loss = output["sparse_losses"].mean()
        loss = (
            self.hparams.recon_weight * recon_loss
            + self.hparams.detec_weight * detec_loss
            + self.hparams.transition_weight * transition_loss
            + self.hparams.ortho_weight * output["ortho_loss"]
            + self.hparams.cohesion_weight * cohesion_loss
            + self.hparams.sparse_weight * sparse_loss
        )
        return loss, recon_loss, detec_loss, transition_loss, cohesion_loss, sparse_loss

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> Dict[str, Any]:
        output = self.model_step(batch)
        loss, recon_loss, detec_loss, transition_loss, cohesion_loss, sparse_loss = self._loss_from_output(output)
        self.train_recon_loss(recon_loss)
        self.train_detec_loss(detec_loss)
        self.train_transition_loss(transition_loss)
        self.train_cohesion_loss(cohesion_loss)
        self.train_sparse_loss(sparse_loss)
        self.train_loss(loss)
        self.log("train/recon_loss", self.train_recon_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/detec_loss", self.train_detec_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/transition_loss", self.train_transition_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/cohesion_loss", self.train_cohesion_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/sparse_loss", self.train_sparse_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
        return {"loss": loss}

    def on_validation_epoch_start(self) -> None:
        self.val_scores = []

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        output = self.model_step(batch)
        loss, recon_loss, detec_loss, transition_loss, cohesion_loss, sparse_loss = self._loss_from_output(output)
        self.val_recon_loss(recon_loss)
        self.val_detec_loss(detec_loss)
        self.val_transition_loss(transition_loss)
        self.val_cohesion_loss(cohesion_loss)
        self.val_sparse_loss(sparse_loss)
        self.val_loss(loss)
        self.log("val/recon_loss", self.val_recon_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/detec_loss", self.val_detec_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/transition_loss", self.val_transition_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/cohesion_loss", self.val_cohesion_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/sparse_loss", self.val_sparse_loss, on_step=False, on_epoch=True, prog_bar=True)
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
        save_scores(y, scores, 0.0, "SAR76-ResidualTransitionSubspace", self.hparams.dataset, "logs/models/")
        for metric, value in self._metrics(y, scores).items():
            self.log(f"test/{metric}", value, on_epoch=True, prog_bar=True)

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(self.net.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler}}
        return {"optimizer": optimizer}
