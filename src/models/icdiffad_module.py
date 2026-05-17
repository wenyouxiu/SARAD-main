import time
from typing import Any, Dict, Tuple

import numpy as np
import torch
from lightning import LightningModule
from torchmetrics import MeanMetric

from src.models.components.icdiffad import ICDiffADNet, SNRScheduler, SNRImplicitConditioning
from src.utils.logging_utils import log
from src.utils.record import save_diagno, save_scores
from src.utils.vus import calculate_all_metrics


class ICDiffADModule(LightningModule):
    """Minimal Lightning reproduction of ICDiffAD."""

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool,
        output_dir: str,
        dataset: str = "PSM",
        diffusion_steps: int = 64,
        target_snr_db: float = -5.0,
        schedule_power: float = 1.0,
        sic_sigma: float = 2.0,
        sic_kernel_size: int = 9,
        sic_delta: float = 1e-6,
    ) -> None:
        super().__init__()
        torch.set_float32_matmul_precision("medium")
        self.save_hyperparameters(logger=False, ignore="net")

        self.net: ICDiffADNet = net
        self.lr_scheduler_factory = scheduler
        self.diffusion = SNRScheduler(
            num_steps=diffusion_steps,
            target_snr_db=target_snr_db,
            schedule_power=schedule_power,
        )
        self.sic = SNRImplicitConditioning(
            alpha_bars=self.diffusion.alpha_bars,
            sigma=sic_sigma,
            kernel_size=sic_kernel_size,
            delta=sic_delta,
        )

        self.loss_fn = torch.nn.MSELoss()
        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_score = MeanMetric()

    def setup(self, stage: str) -> None:
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    @staticmethod
    def _window_diag(x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        return (x - x_hat).pow(2).mean(dim=2)

    def _score_from_reconstruction(self, x: torch.Tensor, x_hat: torch.Tensor) -> torch.Tensor:
        diagno = self._window_diag(x, x_hat)
        return diagno.mean(dim=1)

    def _sample_noisy_batch(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        t = torch.randint(
            1,
            self.hparams.diffusion_steps + 1,
            (batch_size,),
            device=x.device,
        )
        noise = torch.randn_like(x)
        xt = self.diffusion.q_sample(x, t, noise)
        return xt, t, noise

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(x, t)

    def reconstruct(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        t_hat, alpha_star = self.sic.choose_timesteps(x)
        noise = torch.randn_like(x)
        xt = self.diffusion.q_sample(x, t_hat, noise)

        max_t = int(t_hat.max().item())
        current = xt
        for step in range(max_t, 0, -1):
            active = t_hat >= step
            if not torch.any(active):
                continue
            t_active = torch.full(
                (int(active.sum().item()),),
                step,
                device=x.device,
                dtype=torch.long,
            )
            xt_active = current[active]
            noise_pred = self.net(xt_active, t_active)
            current[active] = self.diffusion.ddim_step(xt_active, t_active, noise_pred)

        return current, alpha_star

    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        del batch_idx
        x, _ = batch
        xt, t, noise = self._sample_noisy_batch(x)
        noise_pred = self.net(xt, t)
        loss = self.loss_fn(noise_pred, noise)
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True)
        return loss

    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        x, _ = batch
        xt, t, noise = self._sample_noisy_batch(x)
        noise_pred = self.net(xt, t)
        loss = self.loss_fn(noise_pred, noise)
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

        x_hat, _ = self.reconstruct(x)
        score = self._score_from_reconstruction(x, x_hat).mean()
        self.val_score(score)
        self.log("val/recon_score", self.val_score, on_step=False, on_epoch=True, prog_bar=False)

    def on_test_start(self) -> None:
        self.test_labels: list[np.ndarray] = []
        self.test_scores: list[np.ndarray] = []
        self.test_diagno: list[np.ndarray] = []
        self.test_alpha_star: list[np.ndarray] = []
        self.start_time = time.time()
        total_params = sum(p.numel() for p in self.net.parameters())
        print(f"Num. of params: {total_params}")

    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        del batch_idx
        x, y = batch
        x_hat, alpha_star = self.reconstruct(x)
        diagno = self._window_diag(x, x_hat)
        scores = diagno.mean(dim=1)

        self.test_labels.append(y.detach().cpu().numpy())
        self.test_scores.append(scores.detach().cpu().numpy())
        self.test_diagno.append(diagno.detach().cpu().numpy())
        self.test_alpha_star.append(alpha_star.detach().cpu().numpy())

    @staticmethod
    def _calculate_fast_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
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

    def on_test_epoch_end(self) -> None:
        y = np.concatenate(self.test_labels)
        scores = np.concatenate(self.test_scores)
        diagno = np.concatenate(self.test_diagno)
        alpha_star = np.concatenate(self.test_alpha_star)

        print(f"Elapsed time: {(time.time() - self.start_time) / 60:.2f} mins")
        print(f"Inference per sample: {(time.time() - self.start_time) / len(scores) * 1e3:.2f} ms")

        ts = save_diagno(y, diagno, "ICDiffAD", self.hparams.dataset, "logs/diagnosis/")
        threshold = float(scores.mean() + scores.std())
        save_scores(y, scores, threshold, "ICDiffAD", self.hparams.dataset, "logs/models/", ts)
        save_scores(
            y,
            alpha_star,
            0.0,
            "ICDiffAD-ALPHA",
            self.hparams.dataset,
            "logs/models/",
            ts,
        )

        if np.sum(y) == 0:
            log.warning("No anomalies in test set!")
            return

        metrics = self._calculate_fast_metrics(y, scores)
        for metric, value in metrics.items():
            self.log(f"test/{metric}", value, on_epoch=True, prog_bar=True)

    def predict_step(
        self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int, dataloader_idx: int = 0
    ) -> Dict[str, torch.Tensor]:
        del batch_idx, dataloader_idx
        x, y = batch
        x_hat, alpha_star = self.reconstruct(x)
        diagno = self._window_diag(x, x_hat)
        scores = diagno.mean(dim=1)
        return {"x_hat": x_hat, "scores": scores, "diagno": diagno, "labels": y, "alpha_star": alpha_star}

    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(self.net.parameters())
        if self.lr_scheduler_factory is not None:
            scheduler = self.lr_scheduler_factory(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                },
            }
        return {"optimizer": optimizer}
