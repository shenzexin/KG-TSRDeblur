# Validation-only preservation and restoration-strength follow-up

These are exploratory follow-ups to the already published CURE video extension. **No old test set was opened in these rounds.** The real validation partition contains only three effective sources (195 ROIs); the virtual partition has five sources (601 ROIs). Selected validation scores do not constitute independent confirmation.

## Findings

The preservation experiment trains three seed42 arms for 500 optimizer steps each from the same initialization: blurred-only zero guidance, 50% identity/50% degraded pairs with zero guidance, and the same identity mixture with causal guidance. Its identity arms receive fewer degraded examples at fixed optimizer budget. Validation selection requires both domains to stay within 0.1 dB of input PSNR and avoid primary-head Top-1 loss. This tolerance permits small quality loss; it is not a strict no-harm guarantee.

Only the identity-mixture arms pass. Their output is close to unchanged input: guided selection improves recognition by just one ROI in each domain. These inference weights are retained for audit under `preservation_round/weights/`; they do not replace the default public weights or prove stable gains.

The next experiment learns scalar residual strength from training sources only, using image statistics, frozen classifier confidence and causal reliability. Three-fold training-source CV selects ridge regularization; the frozen restorers had already trained on these sources, so this is not complete nested backbone refitting. Both restorers also receive fixed-strength controls at alpha 0/0.25/0.5/0.75/1. **Only alpha=0 passes the predefined two-domain validation rule. The learned gates are rejected.** Trained gate JSON is provided to reproduce this negative result, not as a recommended inference component.

Post-hoc validation stratification uses input/reference PSNR <20/20–30/>=30 dB, not predicted blur severity. R0 improves low-PSNR real-source ROIs by 0.4686 dB (55 ROIs from three sources), but damages the >=30 dB group by 5.8198 dB (69 ROIs from two sources). These GT-based strata cannot be used as deployment inputs or independent significance evidence. Pixel metrics recomputed within exact unpadded content rectangles preserve the real-domain degradation finding; see `quality_gate/content_metric_audit.json`.

## Reproduce

First complete the existing [CURE extension workflow](../../docs/CURE_EXTENSION.md), including guidance caching and exported inference weights. Run these commands from the repository root, with fresh output paths:

```powershell
python -m tools.run_cure_preservation --root runs/cure_extension --output runs/cure_preservation
python -m tools.run_cure_quality_gate --root runs/cure_extension --output runs/cure_quality_gate
python -m tools.audit_cure_content --root runs/cure_extension --output runs/cure_content_audit --geometry-json runs/cure_motion_pilot/data/inventory.json
```

The public wrappers expose paths rather than the original local workspace paths. `execution_provenance.json` records hashes of the scripts actually executed. Inputs are obtained separately under CURE-TSD access terms. No raw dataset pixels are redistributed. Per-ROI validation records and selection histories preserve failed candidates. Selected-checkpoint bootstrap comparisons describe the inspected validation sample only; they are not confirmatory intervals after selection.

## Independent evidence still missing

Four previously unevaluated official real sources, 01_05/01_06/01_07/01_08, were nominated before attempting download. The eight video/annotation endpoints all returned HTTP403; no authenticated browser session was available. `fresh_holdout_access.json` records status without credentials or download query strings. No new-source score is claimed.

The compact 0.85M model, synthetic 10fps exposure, limited detector recall and different-training Restormer reference remain limitations. These follow-ups document failure modes and reproducibility; they do not resolve manuscript-architecture reproduction, natural-blur generalization or consistent recognition/guidance superiority.
