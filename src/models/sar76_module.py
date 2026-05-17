import time
from typing import Any, Dict, Tuple
import numpy as np

import torch
from lightning import LightningModule
from lightning.pytorch.loggers import WandbLogger
from torchmetrics import MeanMetric

from src import utils
from src.models.components.sar76 import SAR76
from src.utils.record import save_diagno, save_scores
from src.utils.vus import calculate_all_metrics

from src.utils.logging_utils import log


class SAR76Module(LightningModule):
    """SAR76 module for anomaly detection.

    A `LightningModule` implements 8 key methods:

    ```python
    def __init__(self):
    # Define initialization code here.

    def setup(self, stage):
    # Things to setup before each stage, 'fit', 'validate', 'test', 'predict'.
    # This hook is called on every process when using DDP.

    def training_step(self, batch, batch_idx):
    # The complete training step.

    def validation_step(self, batch, batch_idx):
    # The complete validation step.

    def test_step(self, batch, batch_idx):
    # The complete test step.

    def predict_step(self, batch, batch_idx):
    # The complete predict step.

    def configure_optimizers(self):
    # Define and configure optimizers and LR schedulers.
    ```

    Docs:
        https://lightning.ai/docs/pytorch/latest/common/lightning_module.html
    """

    def __init__(
            self,
            net: torch.nn.Module,
            optimizer: torch.optim.Optimizer,
            scheduler: torch.optim.lr_scheduler,
            compile: bool,
            output_dir: str,
            dataset: str = 'MSL',
            recon_weight: float = 1.0,
            # weight for diver. loss
            diver_weight: float = 1e-2,
            # weight for detec. loss
            detec_weight: float = 1e-2,
            # weight for background structural loss
            bg_weight: float = 0.0,
            recon_scores: float = 1.0,
            # weight for detec. scores
            detec_scores: float = 1.0,
            bg_scores: float = 1.0,
            bg_recon_scores: float | None = None,
            bg_distance_scores: float | None = None,
            delta_weight: float = 0.0,
            delta_scores: float = 1.0,
            delta_recon_scores: float | None = None,
            delta_distance_scores: float | None = None,
            value_weight: float = 0.0,
            value_scores: float = 1.0,
            value_recon_scores: float | None = None,
            value_distance_scores: float | None = None,
            score_normalization: str = "zscore",
            score_fusion: str = "sum",
            score_positive_only: bool = False,
            score_lse_temperature: float = 1.0,
            score_ecdf_eps: float = 1e-4,
            prototype_init_batches: int = 0,
            prototype_init_max_samples: int = 4096,
    ) -> None:
        """Initialize a `TSADModule`.

        :param net: The model to train.
        :param optimizer: The optimizer to use for training.
        :param scheduler: The learning rate scheduler to use for training.
        :param compile: Whether to compile the model.
        """
        super().__init__()

        # nvidia gpu optimisation
        torch.set_float32_matmul_precision('medium')

        # this line allows to access init params with 'self.hparams' attribute
        # also ensures init params will be stored in ckpt
        self.save_hyperparameters(logger=False, ignore="net")

        self.net: SAR76 = net

        # loss function
        self.criterion = torch.nn.MSELoss(reduction="none")

        # for averaging loss across batches
        self.train_loss = MeanMetric()
        self.train_recon_loss = MeanMetric()
        self.train_detec_loss = MeanMetric()
        self.train_bg_loss = MeanMetric()
        self.train_delta_loss = MeanMetric()
        self.train_value_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.val_recon_loss = MeanMetric()
        self.val_detec_loss = MeanMetric()
        self.val_bg_loss = MeanMetric()
        self.val_delta_loss = MeanMetric()
        self.val_value_loss = MeanMetric()

        self.recon_ref = None
        self.detec_ref = None
        self.bg_ref = None
        self.bg_recon_ref = None
        self.bg_dist_ref = None
        self.delta_ref = None
        self.delta_recon_ref = None
        self.delta_dist_ref = None
        self.value_ref = None
        self.value_recon_ref = None
        self.value_dist_ref = None
        self.score_gate = torch.nn.Sequential(
            torch.nn.Linear(3, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 3),
        )

    @staticmethod
    def _safe_zscore(value: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        mean = mean.to(device=value.device, dtype=value.dtype)
        std = std.to(device=value.device, dtype=value.dtype).clamp_min(1e-6)
        return (value - mean) / std

    def _ecdf_score(self, value: torch.Tensor, ref: torch.Tensor | None) -> torch.Tensor:
        if ref is None or ref.numel() == 0:
            raise ValueError("ECDF normalization requires non-empty validation references.")
        ref = ref.to(device=value.device, dtype=value.dtype)
        ranks = torch.searchsorted(ref, value.detach(), right=True)
        cdf = ranks.to(dtype=value.dtype) / ref.numel()
        tail_prob = (1.0 - cdf).clamp_min(float(self.hparams.score_ecdf_eps))
        return -torch.log(tail_prob)

    def _normalize_score(
        self,
        value: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
        ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.hparams.score_normalization == "zscore" or ref is None:
            return self._safe_zscore(value, mean, std)
        if self.hparams.score_normalization == "ecdf":
            return self._ecdf_score(value, ref)
        raise ValueError(f"Unsupported score_normalization: {self.hparams.score_normalization}")

    def _fuse_scores(self, score_terms: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(score_terms, dim=0)
        if self.hparams.score_positive_only:
            stacked = torch.relu(stacked)

        if self.hparams.score_fusion == "gated":
            if stacked.size(0) < 3:
                return stacked.sum(dim=0)
            gate_input = stacked[:3].transpose(0, 1)
            gate_logits = self.score_gate(gate_input)
            gate_weights = torch.softmax(gate_logits, dim=-1).transpose(0, 1)
            fused = (stacked[:3] * gate_weights).sum(dim=0)
            if stacked.size(0) > 3:
                fused = fused + stacked[3:].sum(dim=0)
            return fused
        if self.hparams.score_fusion == "sum":
            return stacked.sum(dim=0)
        if self.hparams.score_fusion == "mean":
            return stacked.mean(dim=0)
        if self.hparams.score_fusion == "max":
            return stacked.max(dim=0).values
        if self.hparams.score_fusion == "lse":
            temperature = max(float(self.hparams.score_lse_temperature), 1e-6)
            return temperature * torch.logsumexp(stacked / temperature, dim=0)
        raise ValueError(f"Unsupported score_fusion: {self.hparams.score_fusion}")

    @staticmethod
    def _calculate_fast_metrics(y: np.ndarray, scores: np.ndarray) -> dict[str, float]:
        metrics = calculate_all_metrics(y, scores)
        keep = {"auc-pr", "auc-roc", "best_f1", "best_threshold", "best_point_f1", "best_point_precision", "best_point_recall", "best_point_threshold"}
        return {k: v for k, v in metrics.items() if k in keep}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Perform a forward pass through the model `self.net`.

        :param x: The input tensor.
        :return: A tensor of predictions.
        """
        return self.net(x)
    
    
    def model_step(
            self, 
            batch: Tuple[torch.Tensor, torch.Tensor],
            mode: str = "train"
    ) -> torch.Tensor:
        """Perform a single model step.

        :param batch: A tuple containing the input and target tensors.
        :return: A tensor of predictions.
        """

        x, y = batch

        # forward pass
        # s shape: [batch_size, n_layers, 2, n_heads, input_size, input_size]
        # q, q_bar shape: [batch_size, n_heads, input_size]
        model_output = self(x)
        x_hat, s, q, q_bar = model_output[:4]
        offset = 4
        has_bg = len(model_output) >= offset + 2
        has_delta = False
        has_value = False
        has_bg_distance = False
        has_delta_distance = False
        has_value_distance = False
        if has_bg:
            q_bg, q_bg_bar = model_output[offset:offset + 2]
            offset += 2
            if hasattr(self.net, "enable_delta_branch") and self.net.enable_delta_branch:
                has_delta = len(model_output) >= offset + 2
                if has_delta:
                    q_delta, q_delta_bar = model_output[offset:offset + 2]
                    offset += 2
            if hasattr(self.net, "value_detector"):
                remaining_before_dist = len(model_output) - offset
                min_reserved = 0
                if getattr(self.net, "return_bg_distance", False):
                    min_reserved += 1
                if has_delta and getattr(self.net, "return_delta_distance", False):
                    min_reserved += 1
                if getattr(self.net, "return_value_distance", False):
                    min_reserved += 1
                if remaining_before_dist > min_reserved:
                    has_value = True
                    value_pred = model_output[offset]
                    offset += 1
            remaining = len(model_output) - offset
            if remaining >= 1 and getattr(self.net, "return_bg_distance", False):
                has_bg_distance = True
                bg_distance_losses = model_output[offset]
                offset += 1
                remaining -= 1
            if remaining >= 1 and has_delta and getattr(self.net, "return_delta_distance", False):
                has_delta_distance = True
                delta_distance_losses = model_output[offset]
                offset += 1
                remaining -= 1
            if remaining >= 1 and has_value and getattr(self.net, "return_value_distance", False):
                has_value_distance = True
                value_distance_losses = model_output[offset]

        # calculate recon losses
        # shape: [batch_size, input_size]
        l = self.criterion(x_hat, x).mean(dim=1)
        recon_diagno = l.detach()
        recon_losses = l.mean(dim=-1)

        # calculate detection losses
        # shape: [batch_size, input_size]
        l = self.criterion(q, q_bar).mean(dim=tuple(range(1, q.dim()-1)))
        detec_diagno = l.detach()
        detec_losses = l.mean(dim=-1)

        if has_bg:
            l = self.criterion(q_bg, q_bg_bar).mean(dim=tuple(range(1, q_bg.dim()-1)))
            bg_diagno = l.detach()
            bg_losses = l.mean(dim=-1)
            bg_recon_scores = bg_losses
            bg_distance_scores = bg_distance_losses if has_bg_distance else bg_losses
        else:
            bg_diagno = torch.zeros_like(detec_diagno)
            bg_losses = torch.zeros_like(detec_losses)
            bg_recon_scores = bg_losses
            bg_distance_scores = bg_losses

        if has_delta:
            l = self.criterion(q_delta, q_delta_bar).mean(dim=tuple(range(1, q_delta.dim()-1)))
            delta_diagno = l.detach()
            delta_losses = l.mean(dim=-1)
            delta_recon_scores = delta_losses
            delta_distance_scores = delta_distance_losses if has_delta_distance else delta_losses
        else:
            delta_diagno = torch.zeros_like(detec_diagno)
            delta_losses = torch.zeros_like(detec_losses)
            delta_recon_scores = delta_losses
            delta_distance_scores = delta_losses

        if has_value:
            target_patch = self.net.patching(x)[:, 1]
            l = self.criterion(value_pred, target_patch).mean(dim=1)
            value_diagno = l.detach()
            value_losses = l.mean(dim=-1)
            value_recon_scores = value_losses
            value_distance_scores = value_distance_losses if has_value_distance else value_losses
        else:
            value_diagno = torch.zeros_like(detec_diagno)
            value_losses = torch.zeros_like(detec_losses)
            value_recon_scores = value_losses
            value_distance_scores = value_losses

        recon_score_term = self.hparams.recon_scores * self._normalize_score(
            recon_losses, self.net.recon_avg, self.net.recon_std, self.recon_ref
        )
        detec_score_term = self.hparams.detec_scores * self._normalize_score(
            detec_losses, self.net.detec_avg, self.net.detec_std, self.detec_ref
        )
        score_terms = [recon_score_term, detec_score_term]

        if has_bg:
            if self.hparams.bg_recon_scores is None and self.hparams.bg_distance_scores is None:
                score_terms.append(
                    self.hparams.bg_scores
                    * self._normalize_score(
                        bg_distance_scores, self.net.bg_avg, self.net.bg_std, self.bg_ref
                    )
                )
            else:
                score_terms.append(
                    self.hparams.bg_recon_scores
                    * self._normalize_score(
                        bg_recon_scores,
                        self.net.bg_recon_avg,
                        self.net.bg_recon_std,
                        self.bg_recon_ref,
                    )
                )
                score_terms.append(
                    self.hparams.bg_distance_scores
                    * self._normalize_score(
                        bg_distance_scores,
                        self.net.bg_dist_avg,
                        self.net.bg_dist_std,
                        self.bg_dist_ref,
                    )
                )
        if has_delta:
            if self.hparams.delta_recon_scores is None and self.hparams.delta_distance_scores is None:
                score_terms.append(
                    self.hparams.delta_scores
                    * self._normalize_score(
                        delta_distance_scores,
                        self.net.delta_avg,
                        self.net.delta_std,
                        self.delta_ref,
                    )
                )
            else:
                score_terms.append(
                    self.hparams.delta_recon_scores
                    * self._normalize_score(
                        delta_recon_scores,
                        self.net.delta_recon_avg,
                        self.net.delta_recon_std,
                        self.delta_recon_ref,
                    )
                )
                score_terms.append(
                    self.hparams.delta_distance_scores
                    * self._normalize_score(
                        delta_distance_scores,
                        self.net.delta_dist_avg,
                        self.net.delta_dist_std,
                        self.delta_dist_ref,
                    )
                )
        if has_value:
            if self.hparams.value_recon_scores is None and self.hparams.value_distance_scores is None:
                score_terms.append(
                    self.hparams.value_scores
                    * self._normalize_score(
                        value_distance_scores,
                        self.net.value_avg,
                        self.net.value_std,
                        self.value_ref,
                    )
                )
            else:
                score_terms.append(
                    self.hparams.value_recon_scores
                    * self._normalize_score(
                        value_recon_scores,
                        self.net.value_recon_avg,
                        self.net.value_recon_std,
                        self.value_recon_ref,
                    )
                )
                score_terms.append(
                    self.hparams.value_distance_scores
                    * self._normalize_score(
                        value_distance_scores,
                        self.net.value_dist_avg,
                        self.net.value_dist_std,
                        self.value_dist_ref,
                    )
                )
        scores = self._fuse_scores(score_terms)
        
        # alpha = torch.minimum(torch.exp(-scores.detach()), torch.tensor(1.)).unsqueeze(-1)
        alpha = 0.5

        # calculate diagnosis
        diagno = (alpha)*(recon_diagno-self.net.rdiag_avg)/(self.net.rdiag_std) + \
            (1-alpha)*(detec_diagno-self.net.ddiag_avg)/(self.net.ddiag_std)
        # diagno = (1-alpha)*(recon_diagno)/(self.net.recon_avg) + \
        #     (alpha)*(detec_diagno)/(self.net.detec_std)
        # diagno = recon_diagno * detec_diagno
        # diagno = (recon_diagno-self.net.recon_avg) * (detec_diagno-self.net.detec_avg)
        # diagno = recon_diagno * 1/torch.log2(3*torch.argsort(-detec_diagno, dim=-1)+2)
        # diagno = recon_diagno * torch.exp(-torch.argsort(-detec_diagno, dim=-1))
        # diagno = torch.nn.functional.softmax(0.1*detec_diagno) * recon_diagno

        return {
            "recon_losses": recon_losses,
            "recon_scores": recon_losses,
            "recon_diagno": recon_diagno.cpu().numpy(),
            "y": y,
            "scores": scores,
            "detec_losses": detec_losses,
            "detec_scores": detec_losses,
            "detec_diagno": detec_diagno.cpu().numpy(),
            "bg_losses": bg_losses,
            "bg_scores": bg_distance_scores,
            "bg_recon_scores": bg_recon_scores,
            "bg_distance_scores": bg_distance_scores,
            "bg_diagno": bg_diagno.cpu().numpy(),
            "delta_losses": delta_losses,
            "delta_scores": delta_distance_scores,
            "delta_recon_scores": delta_recon_scores,
            "delta_distance_scores": delta_distance_scores,
            "delta_diagno": delta_diagno.cpu().numpy(),
            "value_losses": value_losses,
            "value_scores": value_distance_scores,
            "value_recon_scores": value_recon_scores,
            "value_distance_scores": value_distance_scores,
            "value_diagno": value_diagno.cpu().numpy(),
            "has_bg": has_bg,
            "has_delta": has_delta,
            "has_value": has_value,
            "diagno": diagno.cpu().numpy(),
        }

    def on_train_start(self) -> None:
        if type(self.logger) is WandbLogger:
            log.info(f'Saving code to wandb...')
            import wandb
            wandb.run.log_code(".")
        self.start_time = time.time()
        self._maybe_initialize_prototypes()

    def _maybe_initialize_prototypes(self) -> None:
        if self.hparams.prototype_init_batches <= 0:
            return
        if hasattr(self.net, "prototype_initialized") and bool(self.net.prototype_initialized.item()):
            return

        has_state_init = hasattr(self.net, "initialize_prototypes") and hasattr(
            self.net, "extract_state_pair"
        )
        has_assoc_init = hasattr(self.net, "initialize_prototypes_from_assoc") and hasattr(
            self.net, "extract_assoc_pair"
        )
        if not has_state_init and not has_assoc_init:
            return

        log.info("Initializing prototypes from training windows...")
        train_loader = self.trainer.datamodule.train_dataloader()
        was_training = self.net.training
        self.net.eval()

        max_samples = int(self.hparams.prototype_init_max_samples)

        if has_state_init:
            prev_states = []
            next_states = []
            prev_summaries = []
            next_summaries = []
            prev_assoc = []
            next_assoc = []
            with torch.no_grad():
                for batch_idx, batch in enumerate(train_loader):
                    if batch_idx >= int(self.hparams.prototype_init_batches):
                        break
                    x, _ = batch
                    x = x.to(device=self.device, dtype=torch.float32)
                    prev_state, next_state, prev_summary, next_summary = self.net.extract_state_pair(x)
                    prev_states.append(prev_state)
                    next_states.append(next_state)
                    prev_summaries.append(prev_summary)
                    next_summaries.append(next_summary)
                    current_samples = sum(t.size(0) for t in prev_states)
                    if current_samples >= max_samples:
                        break

            if prev_states:
                prev_states_t = torch.cat(prev_states, dim=0)[:max_samples]
                next_states_t = torch.cat(next_states, dim=0)[:max_samples]
                prev_summaries_t = torch.cat(prev_summaries, dim=0)[:max_samples]
                next_summaries_t = torch.cat(next_summaries, dim=0)[:max_samples]
                self.net.initialize_prototypes(
                    prev_states_t,
                    next_states_t,
                    prev_summaries_t,
                    next_summaries_t,
                )
                log.info(f"Prototype initialization finished with {prev_states_t.size(0)} samples.")
                if was_training:
                    self.net.train()
                return

        if has_assoc_init:
            prev_assoc = []
            next_assoc = []
            with torch.no_grad():
                for batch_idx, batch in enumerate(train_loader):
                    if batch_idx >= int(self.hparams.prototype_init_batches):
                        break
                    x, _ = batch
                    x = x.to(device=self.device, dtype=torch.float32)
                    assoc_prev, assoc_next = self.net.extract_assoc_pair(x)
                    prev_assoc.append(assoc_prev)
                    next_assoc.append(assoc_next)
                    current_samples = sum(t.size(0) for t in prev_assoc)
                    if current_samples >= max_samples:
                        break

            if prev_assoc:
                prev_assoc_t = torch.cat(prev_assoc, dim=0)[:max_samples]
                next_assoc_t = torch.cat(next_assoc, dim=0)[:max_samples]
                self.net.initialize_prototypes_from_assoc(prev_assoc_t, next_assoc_t)
                log.info(f"Graph prototype initialization finished with {prev_assoc_t.size(0)} samples.")

        if was_training:
            self.net.train()

    def on_train_epoch_start(self) -> None:
        """Lightning hook that is called when a training epoch begins."""
        self.train_loss.reset()
        self.train_recon_loss.reset()
        self.train_detec_loss.reset()
        self.train_bg_loss.reset()
        self.train_delta_loss.reset()
        self.train_value_loss.reset()
        
    def training_step(
            self, 
            batch: Tuple[torch.Tensor, torch.Tensor], 
            batch_idx: int,
    ) -> Dict[str, Any]:
        """Perform a single training step.

        :param batch: A tuple containing the input and target tensors.
        :param batch_idx: The index of the batch.
        :return: A dictionary containing the loss and metrics.
        """

        output = self.model_step(batch)

        # calculate loss
        recon_loss = output["recon_losses"].mean()
        self.train_recon_loss(recon_loss)
        self.log("train/recon_loss", self.train_recon_loss, on_step=True, on_epoch=True, prog_bar=True)

        detec_loss = output["detec_losses"].mean()
        self.train_detec_loss(detec_loss)
        self.log("train/detec_loss", self.train_detec_loss, on_step=True, on_epoch=True, prog_bar=True)

        bg_loss = output["bg_losses"].mean()
        self.train_bg_loss(bg_loss)
        if output["has_bg"]:
            self.log("train/bg_loss", self.train_bg_loss, on_step=True, on_epoch=True, prog_bar=True)

        delta_loss = output["delta_losses"].mean()
        self.train_delta_loss(delta_loss)
        if output["has_delta"]:
            self.log("train/delta_loss", self.train_delta_loss, on_step=True, on_epoch=True, prog_bar=True)

        value_loss = output["value_losses"].mean()
        self.train_value_loss(value_loss)
        if output["has_value"]:
            self.log("train/value_loss", self.train_value_loss, on_step=True, on_epoch=True, prog_bar=True)

        loss = (
            self.hparams.recon_weight * recon_loss
            + self.hparams.detec_weight * detec_loss
            + self.hparams.bg_weight * bg_loss
            + self.hparams.delta_weight * delta_loss
            + self.hparams.value_weight * value_loss
        )
        self.train_loss(loss)
        self.log("train/loss", self.train_loss, on_step=True, on_epoch=True, prog_bar=True)

        return {"loss": loss}
    

    def on_validation_epoch_start(self) -> None:
        """Lightning hook that is called when a validation epoch begins."""
        self.val_loss.reset()
        self.val_recon_loss.reset()
        self.val_detec_loss.reset()
        self.val_bg_loss.reset()
        self.val_delta_loss.reset()
        self.val_value_loss.reset()
        # store scores
        self.val_scores = []
        self.val_recon_scores = []
        self.val_detec_scores = []
        self.val_bg_scores = []
        self.val_bg_recon_scores = []
        self.val_bg_distance_scores = []
        self.val_delta_scores = []
        self.val_delta_recon_scores = []
        self.val_delta_distance_scores = []
        self.val_value_scores = []
        self.val_value_recon_scores = []
        self.val_value_distance_scores = []
        # store diagnosis
        self.val_recon_diagno = []
        self.val_detec_diagno = []
        self.val_bg_diagno = []
        self.val_delta_diagno = []
        self.val_value_diagno = []
    
    def on_train_end(self) -> None:
        print(f'Elapsed time: {(time.time() - self.start_time)/60:.2f} mins')

    def validation_step(
            self, 
            batch: Tuple[torch.Tensor, torch.Tensor], 
            batch_idx: int
    ) -> Dict[str, Any]:
        """Perform a single validation step.

        :param batch: A tuple containing the input and target tensors.
        :param batch_idx: The index of the batch.
        """

        output = self.model_step(batch)

        # calculate loss
        recon_loss = output["recon_losses"].mean()
        self.val_recon_loss(recon_loss)
        self.log("val/recon_loss", self.val_recon_loss, on_step=False, on_epoch=True, prog_bar=True)

        detec_loss = output["detec_losses"].mean()
        self.val_detec_loss(detec_loss)
        self.log("val/detec_loss", self.val_detec_loss, on_step=False, on_epoch=True, prog_bar=True)

        bg_loss = output["bg_losses"].mean()
        self.val_bg_loss(bg_loss)
        if output["has_bg"]:
            self.log("val/bg_loss", self.val_bg_loss, on_step=False, on_epoch=True, prog_bar=True)

        delta_loss = output["delta_losses"].mean()
        self.val_delta_loss(delta_loss)
        if output["has_delta"]:
            self.log("val/delta_loss", self.val_delta_loss, on_step=False, on_epoch=True, prog_bar=True)

        value_loss = output["value_losses"].mean()
        self.val_value_loss(value_loss)
        if output["has_value"]:
            self.log("val/value_loss", self.val_value_loss, on_step=False, on_epoch=True, prog_bar=True)

        loss = (
            self.hparams.recon_weight * recon_loss
            + self.hparams.detec_weight * detec_loss
            + self.hparams.bg_weight * bg_loss
            + self.hparams.delta_weight * delta_loss
            + self.hparams.value_weight * value_loss
        )
        self.val_loss(loss)
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True)

        # store scores
        self.val_scores.append(output["scores"].detach().cpu().numpy())
        self.val_recon_scores.append(output["recon_scores"].detach().cpu().numpy())
        self.val_detec_scores.append(output["detec_scores"].detach().cpu().numpy())
        self.val_bg_scores.append(output["bg_scores"].detach().cpu().numpy())
        self.val_bg_recon_scores.append(output["bg_recon_scores"].detach().cpu().numpy())
        self.val_bg_distance_scores.append(output["bg_distance_scores"].detach().cpu().numpy())
        self.val_delta_scores.append(output["delta_scores"].detach().cpu().numpy())
        self.val_delta_recon_scores.append(output["delta_recon_scores"].detach().cpu().numpy())
        self.val_delta_distance_scores.append(output["delta_distance_scores"].detach().cpu().numpy())
        self.val_value_scores.append(output["value_scores"].detach().cpu().numpy())
        self.val_value_recon_scores.append(output["value_recon_scores"].detach().cpu().numpy())
        self.val_value_distance_scores.append(output["value_distance_scores"].detach().cpu().numpy())

        # store diagnosis
        self.val_recon_diagno.append(output["recon_diagno"])
        self.val_detec_diagno.append(output["detec_diagno"])
        self.val_bg_diagno.append(output["bg_diagno"])
        self.val_delta_diagno.append(output["delta_diagno"])
        self.val_value_diagno.append(output["value_diagno"])
    
    def on_validation_epoch_end(self) -> None:
        scores = np.concatenate(self.val_scores)
        recon_scores = np.concatenate(self.val_recon_scores)
        detec_scores = np.concatenate(self.val_detec_scores)
        bg_scores = np.concatenate(self.val_bg_scores)
        bg_recon_scores = np.concatenate(self.val_bg_recon_scores)
        bg_distance_scores = np.concatenate(self.val_bg_distance_scores)
        delta_scores = np.concatenate(self.val_delta_scores)
        delta_recon_scores = np.concatenate(self.val_delta_recon_scores)
        delta_distance_scores = np.concatenate(self.val_delta_distance_scores)
        value_scores = np.concatenate(self.val_value_scores)
        value_recon_scores = np.concatenate(self.val_value_recon_scores)
        value_distance_scores = np.concatenate(self.val_value_distance_scores)
        recon_diagno = np.concatenate(self.val_recon_diagno)
        detec_diagno = np.concatenate(self.val_detec_diagno)
        bg_diagno = np.concatenate(self.val_bg_diagno)
        delta_diagno = np.concatenate(self.val_delta_diagno)
        value_diagno = np.concatenate(self.val_value_diagno)
        
        self.log("val/scores_mean", scores.mean(), on_epoch=True)
        self.log("val/scores_std", scores.std(), on_epoch=True)
        self.log("val/recon_scores_mean", recon_scores.mean(), on_epoch=True)
        self.log("val/recon_scores_std", recon_scores.std(), on_epoch=True)
        self.log("val/detec_scores_mean", detec_scores.mean(), on_epoch=True)
        self.log("val/detec_scores_std", detec_scores.std(), on_epoch=True)
        self.log("val/bg_scores_mean", bg_scores.mean(), on_epoch=True)
        self.log("val/bg_scores_std", bg_scores.std(), on_epoch=True)
        self.log("val/bg_recon_scores_mean", bg_recon_scores.mean(), on_epoch=True)
        self.log("val/bg_recon_scores_std", bg_recon_scores.std(), on_epoch=True)
        self.log("val/bg_distance_scores_mean", bg_distance_scores.mean(), on_epoch=True)
        self.log("val/bg_distance_scores_std", bg_distance_scores.std(), on_epoch=True)
        self.log("val/delta_scores_mean", delta_scores.mean(), on_epoch=True)
        self.log("val/delta_scores_std", delta_scores.std(), on_epoch=True)
        self.log("val/delta_recon_scores_mean", delta_recon_scores.mean(), on_epoch=True)
        self.log("val/delta_recon_scores_std", delta_recon_scores.std(), on_epoch=True)
        self.log("val/delta_distance_scores_mean", delta_distance_scores.mean(), on_epoch=True)
        self.log("val/delta_distance_scores_std", delta_distance_scores.std(), on_epoch=True)
        self.log("val/value_scores_mean", value_scores.mean(), on_epoch=True)
        self.log("val/value_scores_std", value_scores.std(), on_epoch=True)
        self.log("val/value_recon_scores_mean", value_recon_scores.mean(), on_epoch=True)
        self.log("val/value_recon_scores_std", value_recon_scores.std(), on_epoch=True)
        self.log("val/value_distance_scores_mean", value_distance_scores.mean(), on_epoch=True)
        self.log("val/value_distance_scores_std", value_distance_scores.std(), on_epoch=True)

        self.net.recon_avg = torch.tensor(recon_scores.mean())
        self.net.recon_std = torch.tensor(recon_scores.std())
        self.recon_ref = torch.tensor(np.sort(recon_scores), device=self.device, dtype=torch.float32)
        
        self.net.detec_avg = torch.tensor(detec_scores.mean())
        self.net.detec_std = torch.tensor(detec_scores.std())
        self.detec_ref = torch.tensor(np.sort(detec_scores), device=self.device, dtype=torch.float32)
        if hasattr(self.net, "bg_avg"):
            self.net.bg_avg = torch.tensor(bg_scores.mean())
            self.net.bg_std = torch.tensor(bg_scores.std())
            self.net.bg_recon_avg = torch.tensor(bg_recon_scores.mean())
            self.net.bg_recon_std = torch.tensor(bg_recon_scores.std())
            self.net.bg_dist_avg = torch.tensor(bg_distance_scores.mean())
            self.net.bg_dist_std = torch.tensor(bg_distance_scores.std())
            self.bg_ref = torch.tensor(np.sort(bg_scores), device=self.device, dtype=torch.float32)
            self.bg_recon_ref = torch.tensor(
                np.sort(bg_recon_scores), device=self.device, dtype=torch.float32
            )
            self.bg_dist_ref = torch.tensor(
                np.sort(bg_distance_scores), device=self.device, dtype=torch.float32
            )
        if hasattr(self.net, "delta_avg"):
            self.net.delta_avg = torch.tensor(delta_scores.mean())
            self.net.delta_std = torch.tensor(delta_scores.std())
            self.net.delta_recon_avg = torch.tensor(delta_recon_scores.mean())
            self.net.delta_recon_std = torch.tensor(delta_recon_scores.std())
            self.net.delta_dist_avg = torch.tensor(delta_distance_scores.mean())
            self.net.delta_dist_std = torch.tensor(delta_distance_scores.std())
            self.delta_ref = torch.tensor(np.sort(delta_scores), device=self.device, dtype=torch.float32)
            self.delta_recon_ref = torch.tensor(
                np.sort(delta_recon_scores), device=self.device, dtype=torch.float32
            )
            self.delta_dist_ref = torch.tensor(
                np.sort(delta_distance_scores), device=self.device, dtype=torch.float32
            )
        if hasattr(self.net, "value_avg"):
            self.net.value_avg = torch.tensor(value_scores.mean())
            self.net.value_std = torch.tensor(value_scores.std())
            self.net.value_recon_avg = torch.tensor(value_recon_scores.mean())
            self.net.value_recon_std = torch.tensor(value_recon_scores.std())
            self.net.value_dist_avg = torch.tensor(value_distance_scores.mean())
            self.net.value_dist_std = torch.tensor(value_distance_scores.std())
            self.value_ref = torch.tensor(np.sort(value_scores), device=self.device, dtype=torch.float32)
            self.value_recon_ref = torch.tensor(
                np.sort(value_recon_scores), device=self.device, dtype=torch.float32
            )
            self.value_dist_ref = torch.tensor(
                np.sort(value_distance_scores), device=self.device, dtype=torch.float32
            )

        self.net.rdiag_avg = torch.tensor(recon_diagno.mean(0), device=self.device)
        self.net.rdiag_std = torch.tensor(recon_diagno.std(0), device=self.device)

        self.net.ddiag_avg = torch.tensor(detec_diagno.mean(0), device=self.device)
        self.net.ddiag_std = torch.tensor(detec_diagno.std(0), device=self.device)     
        if hasattr(self.net, "bdiag_avg"):
            self.net.bdiag_avg = torch.tensor(bg_diagno.mean(0), device=self.device)
            self.net.bdiag_std = torch.tensor(bg_diagno.std(0), device=self.device)
        if hasattr(self.net, "ddelta_avg"):
            self.net.ddelta_avg = torch.tensor(delta_diagno.mean(0), device=self.device)
            self.net.ddelta_std = torch.tensor(delta_diagno.std(0), device=self.device)

    def on_test_start(self) -> None:
        """Lightning hook that is called when testing begins."""
        self.test_ys = []
        # store scores
        self.test_scores = []
        self.test_recon_scores = []
        self.test_detec_scores = []
        self.test_bg_scores = []
        self.test_bg_recon_scores = []
        self.test_bg_distance_scores = []
        self.test_delta_scores = []
        self.test_delta_recon_scores = []
        self.test_delta_distance_scores = []
        self.test_value_scores = []
        self.test_value_recon_scores = []
        self.test_value_distance_scores = []
        # store diagnosis
        self.test_diagno = []
        self.test_recon_diagno = []
        self.test_detec_diagno = []
        self.test_bg_diagno = []
        self.test_delta_diagno = []
        self.test_value_diagno = []

        # measure complexity and overheads
        self.start_time = time.time()
        total_params = sum(p.numel() for p in self.net.parameters())
        print(f'Num. of params: {total_params}')

    def test_step(
            self, 
            batch: Tuple[torch.Tensor, torch.Tensor], 
            batch_idx: int
    ) -> None:
        """Perform a single test step.

        :param batch: A tuple containing the input and target tensors.
        :param batch_idx: The index of the batch.
        """
        output = self.model_step(batch, mode="test")
        
        self.test_ys.append(output["y"].cpu().numpy())
        self.test_scores.append(output["scores"].detach().cpu().numpy())
        self.test_recon_scores.append(output["recon_scores"].detach().cpu().numpy())
        self.test_detec_scores.append(output["detec_scores"].detach().cpu().numpy())
        self.test_bg_scores.append(output["bg_scores"].detach().cpu().numpy())
        self.test_bg_recon_scores.append(output["bg_recon_scores"].detach().cpu().numpy())
        self.test_bg_distance_scores.append(output["bg_distance_scores"].detach().cpu().numpy())
        self.test_delta_scores.append(output["delta_scores"].detach().cpu().numpy())
        self.test_delta_recon_scores.append(output["delta_recon_scores"].detach().cpu().numpy())
        self.test_delta_distance_scores.append(output["delta_distance_scores"].detach().cpu().numpy())
        self.test_value_scores.append(output["value_scores"].detach().cpu().numpy())
        self.test_value_recon_scores.append(output["value_recon_scores"].detach().cpu().numpy())
        self.test_value_distance_scores.append(output["value_distance_scores"].detach().cpu().numpy())

        self.test_diagno.append(output["diagno"])
        self.test_recon_diagno.append(output["recon_diagno"])
        self.test_detec_diagno.append(output["detec_diagno"])
        self.test_bg_diagno.append(output["bg_diagno"])
        self.test_delta_diagno.append(output["delta_diagno"])
        self.test_value_diagno.append(output["value_diagno"])
    
    def on_test_epoch_end(self) -> None:
        """Lightning hook that is called when a testing epoch ends."""
        # get all scores and labels
        y = np.concatenate(self.test_ys)
        if np.sum(y) == 0:
            log.warning("No anomalies in test set!")
            return
        
        # concat scores
        scores = np.concatenate(self.test_scores)
        recon_scores = np.concatenate(self.test_recon_scores)
        detec_scores = np.concatenate(self.test_detec_scores)
        bg_scores = np.concatenate(self.test_bg_scores)
        bg_recon_scores = np.concatenate(self.test_bg_recon_scores)
        bg_distance_scores = np.concatenate(self.test_bg_distance_scores)
        delta_scores = np.concatenate(self.test_delta_scores)
        delta_recon_scores = np.concatenate(self.test_delta_recon_scores)
        delta_distance_scores = np.concatenate(self.test_delta_distance_scores)
        value_scores = np.concatenate(self.test_value_scores)
        value_recon_scores = np.concatenate(self.test_value_recon_scores)
        value_distance_scores = np.concatenate(self.test_value_distance_scores)
        # concat diagnosis
        diagno = np.concatenate(self.test_diagno)
        recon_diagno = np.concatenate(self.test_recon_diagno)
        detec_diagno = np.concatenate(self.test_detec_diagno)
        bg_diagno = np.concatenate(self.test_bg_diagno)
        delta_diagno = np.concatenate(self.test_delta_diagno)
        value_diagno = np.concatenate(self.test_value_diagno)
        
        print(f'Elapsed time: {(time.time() - self.start_time)/60:.2f} mins')
        print(f'Inference per sample: {(time.time() - self.start_time)/len(scores)*1e3:.2f}')

        # save diagnosis
        ts = save_diagno(y, diagno, 'SAR76', \
            self.hparams.dataset, 'logs/diagnosis/', \
        )
        save_diagno(y, recon_diagno, 'SAR76-RE', \
            self.hparams.dataset, 'logs/diagnosis/', ts, \
        )
        save_diagno(y, detec_diagno, 'SAR76-DE', \
            self.hparams.dataset, 'logs/diagnosis/', ts, \
        )
        if hasattr(self.net, "bg_avg"):
            save_diagno(y, bg_diagno, 'SAR76-BG', \
                self.hparams.dataset, 'logs/diagnosis/', ts, \
            )
        if hasattr(self.net, "delta_avg"):
            save_diagno(y, delta_diagno, 'SAR76-DL', \
                self.hparams.dataset, 'logs/diagnosis/', ts, \
            )
        if hasattr(self.net, "value_avg"):
            save_diagno(y, value_diagno, 'SAR76-VL', \
                self.hparams.dataset, 'logs/diagnosis/', ts, \
            )

        # save scores
        save_scores(y, scores, 0.0, 'SAR76', \
            self.hparams.dataset, 'logs/models/', ts, \
        )
        # calculate metrics
        metrics = self._calculate_fast_metrics(y, scores)
        # log metrics
        for metric, value in metrics.items():
            self.log(f"test/{metric}", value, on_epoch=True, prog_bar=True)

        # save recon scores
        save_scores(y, recon_scores, 0.0, 'SAR76-RE', \
                    self.hparams.dataset, 'logs/models/', ts)
        # calculate metrics
        metrics = self._calculate_fast_metrics(y, recon_scores)
        # log metrics
        for metric, value in metrics.items():
            self.log(f"test/recon_{metric}", value, on_epoch=True, prog_bar=True)

        # save detec. scores
        save_scores(y, detec_scores, 0.0, 'SAR76-DE', \
                    self.hparams.dataset, 'logs/models/', ts)
        # calculate metrics
        metrics = self._calculate_fast_metrics(y, detec_scores)
        # log metrics
        for metric, value in metrics.items():
            self.log(f"test/detec_{metric}", value, on_epoch=True, prog_bar=True)

        if hasattr(self.net, "bg_avg"):
            save_scores(y, bg_scores, 0.0, 'SAR76-BG', \
                        self.hparams.dataset, 'logs/models/', ts)
            metrics = self._calculate_fast_metrics(y, bg_scores)
            for metric, value in metrics.items():
                self.log(f"test/bg_{metric}", value, on_epoch=True, prog_bar=True)
            save_scores(y, bg_recon_scores, 0.0, 'SAR76-BGR', \
                        self.hparams.dataset, 'logs/models/', ts)
            metrics = self._calculate_fast_metrics(y, bg_recon_scores)
            for metric, value in metrics.items():
                self.log(f"test/bgr_{metric}", value, on_epoch=True, prog_bar=True)
            save_scores(y, bg_distance_scores, 0.0, 'SAR76-BGD', \
                        self.hparams.dataset, 'logs/models/', ts)
            metrics = self._calculate_fast_metrics(y, bg_distance_scores)
            for metric, value in metrics.items():
                self.log(f"test/bgd_{metric}", value, on_epoch=True, prog_bar=True)
        if hasattr(self.net, "delta_avg"):
            save_scores(y, delta_scores, 0.0, 'SAR76-DL', \
                        self.hparams.dataset, 'logs/models/', ts)
            metrics = self._calculate_fast_metrics(y, delta_scores)
            for metric, value in metrics.items():
                self.log(f"test/delta_{metric}", value, on_epoch=True, prog_bar=True)
            save_scores(y, delta_recon_scores, 0.0, 'SAR76-DLR', \
                        self.hparams.dataset, 'logs/models/', ts)
            metrics = self._calculate_fast_metrics(y, delta_recon_scores)
            for metric, value in metrics.items():
                self.log(f"test/dlr_{metric}", value, on_epoch=True, prog_bar=True)
            save_scores(y, delta_distance_scores, 0.0, 'SAR76-DLD', \
                        self.hparams.dataset, 'logs/models/', ts)
            metrics = self._calculate_fast_metrics(y, delta_distance_scores)
            for metric, value in metrics.items():
                self.log(f"test/dld_{metric}", value, on_epoch=True, prog_bar=True)
        if hasattr(self.net, "value_avg"):
            save_scores(y, value_scores, 0.0, 'SAR76-VL', \
                        self.hparams.dataset, 'logs/models/', ts)
            metrics = self._calculate_fast_metrics(y, value_scores)
            for metric, value in metrics.items():
                self.log(f"test/value_{metric}", value, on_epoch=True, prog_bar=True)
            save_scores(y, value_recon_scores, 0.0, 'SAR76-VLR', \
                        self.hparams.dataset, 'logs/models/', ts)
            metrics = self._calculate_fast_metrics(y, value_recon_scores)
            for metric, value in metrics.items():
                self.log(f"test/vlr_{metric}", value, on_epoch=True, prog_bar=True)
            save_scores(y, value_distance_scores, 0.0, 'SAR76-VLD', \
                        self.hparams.dataset, 'logs/models/', ts)
            metrics = self._calculate_fast_metrics(y, value_distance_scores)
            for metric, value in metrics.items():
                self.log(f"test/vld_{metric}", value, on_epoch=True, prog_bar=True)


    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers for training.

        :return: A dictionary containing the optimizers and schedulers.
        """
        optimizer1 = self.hparams.optimizer(self.net.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer1)
            return {
                "optimizer": optimizer1,
                "lr_scheduler": {
                    "scheduler": scheduler,
                },
            }
        return  {"optimizer": optimizer1}
