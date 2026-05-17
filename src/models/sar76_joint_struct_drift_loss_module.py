from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import torch
from lightning import LightningModule
from torchmetrics import MeanMetric

from src.models.components.sar76_joint_struct_drift_loss import SAR76JointStructDriftLoss
from src.utils.record import save_scores
from src.utils.vus import calculate_all_metrics


class SAR76JointStructDriftLossModule(LightningModule):
    def __init__(
        self,
        net: SAR76JointStructDriftLoss,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
        output_dir: str,
        dataset: str = "PSM",
        recon_weight: float = 1.0,
        detec_weight: float = 100.0,
        struct_weight: float = 1.0,
        struct_score_weight: float = 1.0,
        detec_score_weight: float = 1.0,
    ) -> None:
        super().__init__()
        torch.set_float32_matmul_precision("medium")
        self.save_hyperparameters(logger=False, ignore="net")
        self.net = net
        self.criterion = torch.nn.MSELoss(reduction="none")
        self.train_loss = MeanMetric()
        self.train_recon_loss = MeanMetric()
        self.train_detec_loss = MeanMetric()
        self.train_struct_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_recon_loss = MeanMetric()
        self.val_detec_loss = MeanMetric()
        self.val_struct_loss = MeanMetric()
        self.register_buffer("detec_mean", torch.tensor(0.0))
        self.register_buffer("detec_std", torch.tensor(1.0))
        self.register_buffer("struct_mean", torch.tensor(0.0))
        self.register_buffer("struct_std", torch.tensor(1.0))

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

    @staticmethod
    def _zscore(value: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return (value - mean.to(value.device)) / std.to(value.device).clamp_min(1e-6)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.net(x)

    def model_step(self, batch: Tuple[torch.Tensor, torch.Tensor]) -> dict[str, Any]:
        x, y = batch
        out = self(x)
        recon_losses = self.criterion(out["x_hat"], x).mean(dim=(1, 2))
        detec_losses = self.criterion(out["q_bar"], out["q"]).mean(dim=(1, 2))
        struct_losses = (
            self.criterion(out["s1_hat"], out["s1"]).mean(dim=(1, 2, 3))
            + self.criterion(out["s2_hat"], out["s2"]).mean(dim=(1, 2, 3))
        )
        detec_scores = self._zscore(detec_losses, self.detec_mean, self.detec_std)
        struct_scores = self._zscore(struct_losses, self.struct_mean, self.struct_std)
        scores = (
            self.hparams.detec_score_weight * detec_scores
            + self.hparams.struct_score_weight * struct_scores
        )
        return {
            "y": y,
            "recon_losses": recon_losses,
            "detec_losses": detec_losses,
            "struct_losses": struct_losses,
            "scores": scores,
        }

    def _loss_from_output(
        self, output: dict[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        recon_loss = output["recon_losses"].mean()
        detec_loss = output["detec_losses"].mean()
        struct_loss = output["struct_losses"].mean()
        loss = (
            self.hparams.recon_weight * recon_loss
            + self.hparams.detec_weight * detec_loss
            + self.hparams.struct_weight * struct_loss
        )
        return loss, recon_loss, detec_loss, struct_loss

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> Dict[str, Any]:
        output = self.model_step(batch)
        loss, recon_loss, detec_loss, struct_loss = self._loss_from_output(output)
        self.train_recon_loss(recon_loss)
        self.train_detec_loss(detec_loss)
        self.train_struct_loss(struct_loss)
        self.train_loss(loss)
        self.log("train/recon_loss", self.train_recon_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/detec_loss", self.train_detec_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/struct_loss", self.train_struct_loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)
        return {"loss": loss}

    def on_validation_epoch_start(self) -> None:
        self.val_detec_scores = []
        self.val_struct_scores = []

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        output = self.model_step(batch)
        loss, recon_loss, detec_loss, struct_loss = self._loss_from_output(output)
        self.val_recon_loss(recon_loss)
        self.val_detec_loss(detec_loss)
        self.val_struct_loss(struct_loss)
        self.val_loss(loss)
        self.log("val/recon_loss", self.val_recon_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/detec_loss", self.val_detec_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/struct_loss", self.val_struct_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.val_detec_scores.append(output["detec_losses"].detach().cpu().numpy())
        self.val_struct_scores.append(output["struct_losses"].detach().cpu().numpy())

    def on_validation_epoch_end(self) -> None:
        detec_scores = np.concatenate(self.val_detec_scores)
        struct_scores = np.concatenate(self.val_struct_scores)
        self.detec_mean = torch.tensor(detec_scores.mean(), device=self.device)
        self.detec_std = torch.tensor(detec_scores.std(), device=self.device).clamp_min(1e-6)
        self.struct_mean = torch.tensor(struct_scores.mean(), device=self.device)
        self.struct_std = torch.tensor(struct_scores.std(), device=self.device).clamp_min(1e-6)
        self.log("val/detec_scores_mean", detec_scores.mean(), on_epoch=True)
        self.log("val/detec_scores_std", detec_scores.std(), on_epoch=True)
        self.log("val/struct_scores_mean", struct_scores.mean(), on_epoch=True)
        self.log("val/struct_scores_std", struct_scores.std(), on_epoch=True)

    def on_test_start(self) -> None:
        self.test_ys = []
        self.test_scores = []
        self.test_detec_scores = []
        self.test_struct_scores = []

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        output = self.model_step(batch)
        detec_scores = self._zscore(output["detec_losses"], self.detec_mean, self.detec_std)
        struct_scores = self._zscore(output["struct_losses"], self.struct_mean, self.struct_std)
        self.test_ys.append(output["y"].detach().cpu().numpy())
        self.test_scores.append(output["scores"].detach().cpu().numpy())
        self.test_detec_scores.append(detec_scores.detach().cpu().numpy())
        self.test_struct_scores.append(struct_scores.detach().cpu().numpy())

    def on_test_epoch_end(self) -> None:
        y = np.concatenate(self.test_ys)
        scores = np.concatenate(self.test_scores)
        detec_scores = np.concatenate(self.test_detec_scores)
        struct_scores = np.concatenate(self.test_struct_scores)
        save_scores(y, scores, 0.0, "SAR76-JointStructDriftLoss", self.hparams.dataset, "logs/models/")
        for metric, value in self._metrics(y, scores).items():
            self.log(f"test/{metric}", value, on_epoch=True, prog_bar=True)
        for metric, value in self._metrics(y, detec_scores).items():
            self.log(f"test/detec_{metric}", value, on_epoch=True, prog_bar=True)
        for metric, value in self._metrics(y, struct_scores).items():
            self.log(f"test/struct_{metric}", value, on_epoch=True, prog_bar=True)

        normal = struct_scores[y == 0]
        abnormal = struct_scores[y == 1]
        if normal.size > 0 and abnormal.size > 0:
            normal_mean = float(normal.mean())
            abnormal_mean = float(abnormal.mean())
            normal_std = float(normal.std() + 1e-6)
            abnormal_std = float(abnormal.std() + 1e-6)
            pooled_std = float(np.sqrt((normal_std**2 + abnormal_std**2) / 2.0))
            effect_size = (abnormal_mean - normal_mean) / max(pooled_std, 1e-6)
            self.log("test/struct_normal_mean", normal_mean, on_epoch=True)
            self.log("test/struct_abnormal_mean", abnormal_mean, on_epoch=True)
            self.log("test/struct_mean_gap", abnormal_mean - normal_mean, on_epoch=True)
            self.log("test/struct_effect_size", effect_size, on_epoch=True)
            print(
                "Struct score distribution: "
                f"normal_mean={normal_mean:.4f}, abnormal_mean={abnormal_mean:.4f}, "
                f"gap={abnormal_mean - normal_mean:.4f}, effect_size={effect_size:.4f}"
            )

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(self.net.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler}}
        return {"optimizer": optimizer}
