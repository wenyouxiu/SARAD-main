from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
from lightning import LightningModule
from torchmetrics import MeanMetric

from src.models.components.sar76_static_biased_dynamic_residual import (
    SAR76StaticBiasedDynamicResidual,
)
from src.utils.record import save_scores
from src.utils.vus import calculate_all_metrics


class SAR76StaticBiasedDynamicResidualModule(LightningModule):
    def __init__(
        self,
        net: SAR76StaticBiasedDynamicResidual,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
        output_dir: str,
        dataset: str = "PSM",
        recon_weight: float = 1.0,
        detec_weight: float = 100.0,
        cohesion_weight: float = 1.0,
        sparse_weight: float = 0.1,
        score_mode: str = "detec",
    ) -> None:
        super().__init__()
        torch.set_float32_matmul_precision("medium")
        self.save_hyperparameters(logger=False, ignore="net")
        self.net = net
        self.criterion = torch.nn.MSELoss(reduction="none")
        self.train_loss = MeanMetric()
        self.train_recon_loss = MeanMetric()
        self.train_detec_loss = MeanMetric()
        self.train_cohesion_loss = MeanMetric()
        self.train_sparse_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_recon_loss = MeanMetric()
        self.val_detec_loss = MeanMetric()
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
        return {
            "y": y,
            "recon_losses": recon_losses,
            "detec_losses": detec_losses,
            "cohesion_losses": out["cohesion_loss"],
            "sparse_losses": out["sparse_loss"],
            "scores": detec_losses,
        }

    def _loss_from_output(
        self, output: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        recon_loss = output["recon_losses"].mean()
        detec_loss = output["detec_losses"].mean()
        cohesion_loss = output["cohesion_losses"].mean()
        sparse_loss = output["sparse_losses"].mean()
        loss = (
            self.hparams.recon_weight * recon_loss
            + self.hparams.detec_weight * detec_loss
            + self.hparams.cohesion_weight * cohesion_loss
            + self.hparams.sparse_weight * sparse_loss
        )
        return loss, recon_loss, detec_loss, cohesion_loss, sparse_loss

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> Dict[str, Any]:
        output = self.model_step(batch)
        loss, recon_loss, detec_loss, cohesion_loss, sparse_loss = self._loss_from_output(output)
        self.train_recon_loss(recon_loss)
        self.train_detec_loss(detec_loss)
        self.train_cohesion_loss(cohesion_loss)
        self.train_sparse_loss(sparse_loss)
        self.train_loss(loss)
        self.log("train/recon_loss", self.train_recon_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/detec_loss", self.train_detec_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/cohesion_loss", self.train_cohesion_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/sparse_loss", self.train_sparse_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
        return {"loss": loss}

    def on_validation_epoch_start(self) -> None:
        self.val_scores = []
        self.val_sparse_scores = []
        self.val_detec_scores = []

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        output = self.model_step(batch)
        loss, recon_loss, detec_loss, cohesion_loss, sparse_loss = self._loss_from_output(output)
        self.val_recon_loss(recon_loss)
        self.val_detec_loss(detec_loss)
        self.val_cohesion_loss(cohesion_loss)
        self.val_sparse_loss(sparse_loss)
        self.val_loss(loss)
        self.log("val/recon_loss", self.val_recon_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/detec_loss", self.val_detec_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/cohesion_loss", self.val_cohesion_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/sparse_loss", self.val_sparse_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.val_scores.append(output["scores"].detach().cpu().numpy())
        self.val_sparse_scores.append(output["sparse_losses"].detach().cpu().numpy())
        self.val_detec_scores.append(output["detec_losses"].detach().cpu().numpy())

    def on_validation_epoch_end(self) -> None:
        if not hasattr(self, "val_scores") or len(self.val_scores) == 0:
            return
        scores = np.concatenate(self.val_scores)
        if self.hparams.score_mode == "sparse":
            scores = np.concatenate(self.val_sparse_scores)
        elif self.hparams.score_mode == "detec":
            scores = np.concatenate(self.val_detec_scores)
        else:
            raise ValueError(f"Unsupported score_mode: {self.hparams.score_mode}")
        self.score_mean = torch.tensor(scores.mean(), device=self.device)
        self.score_std = torch.tensor(scores.std(), device=self.device).clamp_min(1e-6)
        self.log("val/scores_mean", scores.mean(), on_epoch=True)
        self.log("val/scores_std", scores.std(), on_epoch=True)

    def on_test_start(self) -> None:
        self.test_ys = []
        self.test_scores = []
        self.test_detec_raw = []
        self.test_cohesion_raw = []
        self.test_sparse_raw = []

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        output = self.model_step(batch)
        if self.hparams.score_mode == "sparse":
            raw_scores = output["sparse_losses"]
        elif self.hparams.score_mode == "detec":
            raw_scores = output["scores"]
        else:
            raise ValueError(f"Unsupported score_mode: {self.hparams.score_mode}")
        scores = (raw_scores - self.score_mean) / self.score_std.clamp_min(1e-6)
        self.test_ys.append(output["y"].detach().cpu().numpy())
        self.test_scores.append(scores.detach().cpu().numpy())
        self.test_detec_raw.append(output["detec_losses"].detach().cpu().numpy())
        self.test_cohesion_raw.append(output["cohesion_losses"].detach().cpu().numpy())
        self.test_sparse_raw.append(output["sparse_losses"].detach().cpu().numpy())

    def on_test_epoch_end(self) -> None:
        y = np.concatenate(self.test_ys)
        scores = np.concatenate(self.test_scores)
        detec_raw = np.concatenate(self.test_detec_raw)
        cohesion_raw = np.concatenate(self.test_cohesion_raw)
        sparse_raw = np.concatenate(self.test_sparse_raw)
        save_scores(y, scores, 0.0, "SAR76-StaticBiasedDynamicResidual", self.hparams.dataset, "logs/models/")
        for metric, value in self._metrics(y, scores).items():
            self.log(f"test/{metric}", value, on_epoch=True, prog_bar=True)
        for name, raw_scores in {
            "detec": detec_raw,
            "cohesion": cohesion_raw,
            "sparse": sparse_raw,
        }.items():
            for metric, value in self._metrics(y, raw_scores).items():
                self.log(f"test/{name}_{metric}", value, on_epoch=True, prog_bar=True)
            normal = raw_scores[y == 0]
            abnormal = raw_scores[y == 1]
            if normal.size > 0 and abnormal.size > 0:
                normal_mean = float(normal.mean())
                abnormal_mean = float(abnormal.mean())
                normal_std = float(normal.std() + 1e-6)
                abnormal_std = float(abnormal.std() + 1e-6)
                pooled_std = float(np.sqrt((normal_std**2 + abnormal_std**2) / 2.0))
                effect_size = (abnormal_mean - normal_mean) / max(pooled_std, 1e-6)
                self.log(f"test/{name}_normal_mean", normal_mean, on_epoch=True)
                self.log(f"test/{name}_abnormal_mean", abnormal_mean, on_epoch=True)
                self.log(f"test/{name}_mean_gap", abnormal_mean - normal_mean, on_epoch=True)
                self.log(f"test/{name}_effect_size", effect_size, on_epoch=True)
                print(
                    f"{name} distribution: "
                    f"normal_mean={normal_mean:.6f}, abnormal_mean={abnormal_mean:.6f}, "
                    f"gap={abnormal_mean - normal_mean:.6f}, effect_size={effect_size:.6f}"
                )

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(self.net.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler}}
        return {"optimizer": optimizer}
