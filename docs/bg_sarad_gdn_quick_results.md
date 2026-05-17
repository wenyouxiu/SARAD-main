# Background-aware SARAD quick GDN-data results

Date: 2026-04-29

All runs used GPU, seed `7`, batch size `128`, one epoch, full test set,
`data.num_workers=0`, `callbacks=none`, `model.scheduler=null`,
`+trainer.enable_progress_bar=false`, and `+test_ckpt_path=current`.

## MSL (`data=msl_gdn`, 200 train batches)

| Model | best_f1 | test_f1 | r-auc-pr | r-auc-roc | vus-pr | vus-roc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SAR76 baseline | 0.9237 | 0.1880 | 0.9282 | 0.7530 | 0.9283 | 0.7511 |
| SAR76BG prototype combo | 0.9240 | 0.1880 | 0.9282 | 0.7530 | 0.9283 | 0.7511 |

Key branch diagnostics on MSL:

| Score | best_f1 | r-auc-pr | r-auc-roc |
| --- | ---: | ---: | ---: |
| baseline recon/final | 0.9237 | 0.9282 | 0.7530 |
| combo detec | 0.9418 | 0.9566 | 0.8579 |
| combo bg recon | 0.9163 | 0.9528 | 0.8146 |
| combo final | 0.9240 | 0.9282 | 0.7530 |

Interpretation:

- The structural prototype branch is useful on its own.
- The current fixed final fusion does not exploit that stronger branch on MSL.
- This points to a fusion/calibration issue, not a lack of structural signal.

## SMAP (`data=smap_gdn`, 200 train batches)

| Model | best_f1 | test_f1 | r-auc-pr | r-auc-roc | vus-pr | vus-roc |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SAR76 baseline | 0.2542 | 0.0510 | 0.1234 | 0.3842 | 0.1235 | 0.3841 |
| SAR76BG prototype combo | 0.2649 | 0.0505 | 0.1356 | 0.4606 | 0.1357 | 0.4588 |

Key branch diagnostics on SMAP:

| Score | best_f1 | r-auc-pr | r-auc-roc |
| --- | ---: | ---: | ---: |
| baseline recon/final | 0.2542 | 0.1234 | 0.3842 |
| combo detec | 0.2549 | 0.1203 | 0.3650 |
| combo bg recon | 0.2762 | 0.1407 | 0.5009 |
| combo final | 0.2649 | 0.1356 | 0.4606 |

Interpretation:

- On SMAP, the prototype structural branch improves the final detector.
- The biggest gain comes from the background structural branch rather than the
  original SARAD descending-association detector.
- This supports the direction, but the absolute performance is still low, so
  the method is not yet stable enough to claim strong cross-dataset gains.

## Current takeaway

- The prototype-memory idea transfers beyond PSM, but not uniformly.
- On MSL, the structural branch becomes strong while the final fusion fails.
- On SMAP, the improved model beats the baseline, but both remain weak.
- The next priority is better score fusion / calibration and more stable normal
  prototype updates, not adding yet another small structural prior.

## Follow-up fusion experiments

After the first GDN runs, the main hypothesis was that the original final score
was too rigid: all branches were z-scored and added, so a weak branch could
cancel a strong anomaly signal from another branch.

### Positive-only / max fusion

Two simple alternatives were added:

- positive-only sum of normalized branch scores
- positive-only max of normalized branch scores

On MSL, these did not materially change the final ranking. The main issue was
not only cancellation, but that the reconstruction branch itself was often less
useful than the structural branches.

### Structure-only fusion

Removing the reconstruction score and fusing only structural evidence improved
MSL thresholded metrics:

| Model | r-auc-pr | r-auc-roc | r-f1 |
| --- | ---: | ---: | ---: |
| SAR76 baseline | 0.9282 | 0.7530 | 0.0949 |
| structure-only z-score sum | 0.9367 | 0.6821 | 0.2336 |
| structure-only z-score max | 0.9367 | 0.6821 | 0.2355 |

This showed that `recon` can hurt on MSL, but plain z-score fusion was still
not the right calibration.

### Tail-calibrated structural fusion

A stronger change replaced z-score normalization with empirical tail
calibration against the normal validation set:

- each branch score is converted into a normal-tail surprise score with ECDF
- final structural evidence is fused by `max`
- reconstruction is disabled

Results:

| Dataset / Model | r-auc-pr | r-auc-roc | vus-pr | vus-roc |
| --- | ---: | ---: | ---: | ---: |
| MSL baseline | 0.9282 | 0.7530 | 0.9283 | 0.7511 |
| MSL tailmax (`detec + bg_recon + bg_distance`) | 0.9566 | 0.8462 | 0.9436 | 0.8209 |
| MSL tailmax (`detec + bg_recon`) | 0.9567 | 0.8465 | 0.9437 | 0.8212 |
| SMAP baseline | 0.1234 | 0.3842 | 0.1235 | 0.3841 |
| SMAP first combo | 0.1356 | 0.4606 | 0.1357 | 0.4588 |
| SMAP tailmax (`detec + bg_recon + bg_distance`) | 0.1183 | 0.3524 | 0.1187 | 0.3521 |
| SMAP tailmax (`detec + bg_recon`) | 0.1196 | 0.3607 | 0.1200 | 0.3594 |

### Updated interpretation

- On MSL, normal-tail calibrated structural fusion is clearly the best result
  so far.
- On SMAP, the same fusion hurts; the fixed structural routing is not robust.
- Branch specialization is visible:
  `detec` is strongest on MSL, while `bg_recon` is strongest on SMAP.
- The next meaningful direction is an adaptive structural router or
  reliability-based branch selector, not another fixed global fusion weight.

## Dual-structural fusion update

An additional round of analysis used the saved branch scores directly and
consistently pointed to the same minimal conclusion:

- keep the original SAR76 descending-association detector score (`detec`)
- keep the prototype-deviation reconstruction score (`bg_recon`)
- drop the raw value reconstruction score (`recon`)
- drop the direct prototype distance score (`bg_distance`)

This variant is now formalized as `sar76_bg_dualstruct`.

### Why this version

Across the recent runs, the weaker branches were not just unhelpful; they were
often actively diluting the stronger structural evidence.

The `detec + bg_recon` pair is the cleanest two-branch structural detector:

- `detec` captures whether inter-feature structure declines between the two
  patches.
- `bg_recon` captures whether the current structure deviates from learned normal
  structural prototypes.

### Quick results

| Dataset / Model | r-auc-pr | r-auc-roc | vus-pr | vus-roc | best_f1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PSM baseline SAR76 | 0.4037 | 0.6120 | 0.4034 | 0.6118 | 0.4774 |
| PSM old best proto combo | 0.4436 | 0.6710 | 0.4425 | 0.6691 | 0.5176 |
| PSM dual-structural | 0.5331 | 0.7140 | 0.5313 | 0.7104 | 0.5271 |
| MSL baseline SAR76 | 0.9282 | 0.7530 | 0.9283 | 0.7511 | 0.9237 |
| MSL dual-structural | 0.9798 | 0.9287 | 0.9724 | 0.9128 | 0.9486 |
| SMAP baseline SAR76 | 0.1234 | 0.3842 | 0.1235 | 0.3841 | 0.2542 |
| SMAP old best proto combo | 0.1356 | 0.4606 | 0.1357 | 0.4588 | 0.2649 |
| SMAP dual-structural | 0.1361 | 0.4665 | 0.1366 | 0.4645 | 0.2668 |

### Current interpretation

- This is now the strongest fixed fusion rule across all tested datasets.
- The gain is not from adding another branch, but from removing the wrong ones.
- The most stable evidence is structural and specifically two-part:
  patch-to-patch structural decline plus deviation from normal structure
  prototypes.
- `bg_distance` remains useful as analysis evidence, but not as a stable final
  score term in the current setup.

## Longer-budget PSM check

The main remaining concern was whether the stronger 200-batch result would
survive longer training.

### PSM, 500 train batches

| Model | r-auc-pr | r-auc-roc | vus-pr | vus-roc | best_f1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SAR76 baseline | 0.4115 | 0.6187 | 0.4106 | 0.6184 | 0.4861 |
| old proto combo | 0.3848 | 0.5856 | 0.3841 | 0.5846 | 0.4698 |
| dual-structural | 0.3666 | 0.5612 | 0.3657 | 0.5590 | 0.4405 |
| dual-structural + freeze background after 200 updates | 0.3399 | 0.5348 | 0.3392 | 0.5334 | 0.4436 |
| dual-structural + lower `bg_weight=5` | 0.3652 | 0.5602 | 0.3644 | 0.5581 | 0.4406 |

### Interpretation

- The new dual-structural fusion clearly wins in the short-budget regime.
- The longer-budget instability is still unresolved.
- Freezing prototype updates after 200 batches does not solve it.
- Simply reducing the background loss weight does not solve it either.

Current working conclusion:

- The main gain comes from better structural scoring.
- The remaining weakness is not the final fusion anymore.
- The unresolved problem is longer-training representation drift / overfitting
  inside the structural branches themselves.
