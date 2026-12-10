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

## Detector budget and coupled thresholds

The same COCO initialization and seed42 were retrained for 30 epochs. The old 10-epoch run closed mosaic at epoch zero; the new matched run explicitly disables it throughout. A first unmatched attempt was stopped and retained locally, never scored as budget evidence. Total learning-rate schedule changes with the budget. The validation-selected checkpoint matches epoch21 metrics: AP50 33.962% -> 37.598%, AP50:95 20.523% -> 23.260%. These selected validation scores are not independent test gains.

Real-source GT-ROI nonzero-prior availability rises only from 4/195 (2.05%) to 11/195 (5.64%); virtual availability changes from 181/601 to 185/601. At 640x486, 45.45% of real and 56.82% of virtual validation GT boxes have a short side below eight pixels. These observations identify limitations; they do not establish the cause without a resolution control.

Separate threshold scans retain both detector-only and coupled detector/tracker settings at 0.01/0.05/0.10/0.25. Merely lowering detector confidence leaves the tracker cutoff at 0.25 and cannot change prior availability. Coupling both to 0.05 raises real prior coverage to 15.90%, but class-agnostic tracker-candidate precision falls from 36.36% to 23.08% and false candidates rise from 7 to 50 across sampled real validation frames. This is not class recognition, restored performance or fixed-score pipeline recall. Candidate gains must not be substituted for complete pipeline metrics; low detector confidence can still be rejected by downstream confidence-product scoring. **No threshold or default checkpoint is changed on the basis of coverage alone.**

The video CLI now passes the configured tracker confidence/NMS values to the detector instead of hardcoding 0.25/0.5. Defaults remain 0.25/0.5. Two CLI regression cases exercise both the unchanged default and a low-confidence observation surviving the detector plus tracker. A real 12-frame clip also completes inference with a custom 0.05 configuration. The guidance cacher accepts `--confidence` for shared thresholds and `--splits val` to avoid reading test frames.

```powershell
python -m tools.train_cure_detector --data runs/cure_extension/observations/dataset.yaml --initial yolov8n-coco.pt --output runs/cure_extension/detector30_matched --epochs 30 --seed 42 --no-mosaic
python -m tools.cache_cure_guidance --observations runs/cure_extension/observations --pairs runs/cure_motion_pilot/data --geometry-json runs/cure_motion_pilot/data/inventory.json --detector runs/cure_extension/detector30_matched/weights/best.pt --output runs/cure_extension/detector30_val_guidance --splits val --confidence 0.25
python -m tools.run_cure_confidence_sweep --root runs/cure_extension --output runs/cure_extension/detector_budget/confidence_sweep --geometry-json runs/cure_motion_pilot/data/inventory.json --reference-guidance runs/cure_extension/detector30_val_guidance --detector runs/cure_extension/detector30_matched/weights/best.pt
python -m tools.run_cure_coupled_thresholds --root runs/cure_extension --output runs/cure_extension/detector_budget/coupled_thresholds --geometry-json runs/cure_motion_pilot/data/inventory.json --reference-guidance runs/cure_extension/detector30_val_guidance --cache runs/cure_extension/detector_budget/confidence_sweep
```

`detector_budget/` contains histories, selected metrics, native class-sensitive and localization-only diagnostics, full false/missed counts, prior coverage, threshold caches and an audit-only detector export. Native cached AP is confidence-truncated at 0.25 with the explicit 101-point convention, not Ultralytics's full validation mAP. The new observation distribution has not been used to retrain the restoration model, so no new guidance-performance claim is made.

Recompute the native prediction metrics without dataset pixels:

```powershell
python -m tools.evaluate_cure_detector_predictions --records experiments/cure_followup/detector_budget/native_prediction_records.jsonl.gz --output runs/recomputed_detector_metrics.json
```

![Validation budget and prior availability](detector_budget/validation_budget.png)

## Independent evidence still missing

Four previously unevaluated official real sources, 01_05/01_06/01_07/01_08, were nominated before attempting download. The eight video/annotation endpoints all returned HTTP403; no authenticated browser session was available. `fresh_holdout_access.json` records status without credentials or download query strings. No new-source score is claimed.

The compact 0.85M model, synthetic 10fps exposure, limited detector recall and different-training Restormer reference remain limitations. These follow-ups document failure modes and reproducibility; they do not resolve manuscript-architecture reproduction, natural-blur generalization or consistent recognition/guidance superiority.
