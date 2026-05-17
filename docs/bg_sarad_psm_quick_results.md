# Background-aware SARAD quick PSM results

Date: 2026-04-29

All runs used PSM, GPU, seed 7, batch size 128, one epoch, full test set,
`data.num_workers=0`, `callbacks=none`, `model.scheduler=null`,
and `+test_ckpt_path=current`.

## 200 train batches

| Model | best_f1 | test_f1 | r-auc-pr | r-auc-roc | vus-pr | vus-roc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SAR76 baseline | 0.4774 | 0.3589 | 0.4037 | 0.6120 | 0.4034 | 0.6118 |
| SAR76BG uniform | 0.4906 | 0.3634 | 0.4218 | 0.6310 | 0.4214 | 0.6309 |
| SAR76BG corr top8 | 0.4532 | 0.3632 | 0.3968 | 0.5769 | 0.3966 | 0.5774 |
| SAR76BG MI top8 | 0.4643 | 0.3632 | 0.4021 | 0.5877 | 0.4019 | 0.5879 |
| SAR76BG EMA attention | 0.4937 | 0.3665 | 0.4229 | 0.6312 | 0.4220 | 0.6296 |
| SAR76BG prototype attention memory | 0.5185 | 0.3668 | 0.4411 | 0.6688 | 0.4398 | 0.6665 |
| SAR76BG prototype direct distance | 0.5137 | 0.3683 | 0.4424 | 0.6593 | 0.4419 | 0.6593 |
| SAR76BG prototype combo | 0.5176 | 0.3682 | 0.4436 | 0.6710 | 0.4425 | 0.6691 |

## 500 train batches

| Model | best_f1 | test_f1 | r-auc-pr | r-auc-roc | vus-pr | vus-roc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SAR76 baseline | 0.4861 | 0.1189 | 0.4115 | 0.6187 | 0.4106 | 0.6184 |
| SAR76BG EMA attention | 0.4909 | 0.2399 | 0.4206 | 0.6192 | 0.4201 | 0.6186 |
| SAR76BG prototype combo | 0.4698 | 0.3787 | 0.3848 | 0.5856 | 0.3841 | 0.5846 |

## Diagnostic takeaway

Fixed raw-value priors (`corr`, Gaussian-MI approximation) did not help in this
quick setting. The likely reason is space mismatch: these priors describe raw
sensor value dependence, while SARAD's anomaly branch compares learned attention
association maps.

The EMA attention background is more aligned with SARAD's internal structural
space. It gave consistent but small gains over the baseline in quick runs.

Offline score diagnostics on the 500-batch EMA run showed that the background
branch is useful, but the current fixed additive fusion is weak:

| Score | AP | ROC-AUC | best_f1 |
| --- | ---: | ---: | ---: |
| reconstruction | 0.4304 | 0.6674 | 0.4915 |
| SARAD detection | 0.4004 | 0.6125 | 0.4371 |
| EMA background | 0.4653 | 0.6699 | 0.4717 |
| z(recon) + z(detec) + z(bg) | 0.4835 | 0.6782 | 0.4954 |
| z(recon) + z(detec) + 2 z(bg) | 0.4893 | 0.6809 | 0.4931 |

This suggests the next meaningful direction is not another fixed prior graph,
but a better background-aware structural representation and adaptive fusion
between structural deviation and value reconstruction/forecasting evidence.

## Prototype attention memory update

The prototype version replaces the single EMA background with four normal
attention-structure prototypes. Each current window is matched to its nearest
normal prototype, and the structural deviation is computed against that matched
prototype instead of one global average background.

This is more aligned with non-stationary multivariate systems: heating,
acceleration, and operating mode changes can correspond to different normal
spatial structures. A single averaged background can blur those modes, while
multiple prototypes preserve them.

Offline diagnostics for the 200-batch prototype run:

| Score | AP | ROC-AUC | best_f1 |
| --- | ---: | ---: | ---: |
| reconstruction | 0.4223 | 0.6577 | 0.4993 |
| SARAD detection | 0.3892 | 0.5894 | 0.4345 |
| prototype background | 0.5630 | 0.7588 | 0.5454 |
| z(recon) + z(detec) + z(bg) | 0.5367 | 0.7498 | 0.5439 |
| z(recon) + z(detec) + 2 z(bg) | 0.5499 | 0.7586 | 0.5518 |

This is currently the strongest evidence for the research direction. The
background structural deviation is the strongest individual signal in this
quick experiment, but fixed additive score fusion still underuses it.

## Direct prototype distance update

The direct-distance version keeps the four normal attention-structure
prototypes, but changes the background score from MLP reconstruction error to
the mean distance between the current association map and the nearest normal
prototype.

This is a cleaner replacement for SARAD's association-descending detector:
SARAD detects whether associations decline between two patches, while this
variant detects whether the current association map can be explained by any
normal structural prototype.

The 200-batch quick result is close to the prototype reconstruction variant:
`r-auc-pr` slightly improved from 0.4411 to 0.4424, while `best_f1` decreased
from 0.5185 to 0.5137. This suggests both signals are useful:

- Prototype distance is a cleaner one-class structural anomaly criterion.
- Prototype-deviation reconstruction still captures useful abnormal deviation
  patterns.

The next version should combine both as two structural evidence terms, then use
adaptive fusion instead of a fixed additive score.

## Combo prototype update

The combo version keeps both structural signals:

- prototype-deviation reconstruction score
- direct distance to the nearest normal structural prototype

They are standardized separately on validation data, then fused with fixed
weights. In the 200-batch quick run, this gave the best overall range metrics so
far:

- `r-auc-pr = 0.4436`
- `r-auc-roc = 0.6710`
- `best_f1 = 0.5176`

However, the 500-batch run degraded sharply:

- `r-auc-pr = 0.3848`
- `r-auc-roc = 0.5856`

Increasing the prototype momentum to `0.995` did not fix this and degraded the
background branch even further. This suggests the next bottleneck is not the
existence of structural signal, but prototype-memory stability under longer
training.

Current interpretation:

- The structural prototype idea is valid.
- Short-budget experiments already show gains over the SAR76 baseline.
- Longer training causes prototype drift or collapse.
- The next research step should focus on stabilizing prototype memory, such as
  freezing updates after warm-up, using offline normal prototype initialization,
  or updating prototypes from only the most normal windows.
