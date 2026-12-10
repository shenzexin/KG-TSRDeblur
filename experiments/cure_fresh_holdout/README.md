# Four newly evaluated official real sequence IDs

The earlier HTTP403 acquisition obstacle was resolved using an existing authenticated Chrome session. Four challenge-free videos and matching annotations were downloaded from official IEEE DataPort single-file links: **01_05, 01_06, 01_07, 01_08**. Each fully decodes to 300 frames at10fps without decoder warnings. The fixed ROI preparation yields181 samples. Raw videos and annotation pixels are obtained separately; hashes and integrity records accompany this archive.

The [frozen protocol](plan.json) was committed as [`a8f36badee6d8550a564df72c482160589109288`](https://github.com/shenzexin/KG-TSRDeblur/commit/a8f36badee6d8550a564df72c482160589109288) **before the first model inference on these sources**. These source IDs were nominated before download and were absent from the preceding train/validation/test manifests. No model fitting, new checkpoint selection, threshold tuning or result-dependent sample exclusion occurred here.

## Measured findings

| Frozen method | PSNR (dB) | Top-1 with predeclared classifier42 |
| --- | ---: | ---: |
| Input | 19.9704 | 75.138% |
| R0 seed42 | 20.3468 | 75.138% |
| R0 mean ± sample SD, fine-tuning seeds42/43/44 | 20.3453 ± 0.1056 | 73.297 ± 1.595% |
| Guided seed42 | 20.3379 | 72.376% |
| Same guided weights, zero guidance | 20.3397 | 72.376% |
| Validation-selected preservation, zero | 19.9742 | 74.586% |
| Validation-selected preservation, guided | 19.9719 | 74.586% |

The R0 repeats share static pretraining; they are not independent complete pretraining runs. All three classifier heads, source-specific values, confusion matrices and unchanged predictions are retained. Do not select a favorable test seed. The rejected adaptive-strength workflow had selected alpha0 on validation and therefore equals input; it is not a new learned-gate gain.

Primary fixed-candidate pipeline scoring uses the original10-epoch detector and all annotated signs, including missed/small signs: input F1 at score0.25 is13.445%; R0 and guided F1 are13.223%. Only8 true positives are retained, with85 missed GT. A separate frozen30-epoch native detector diagnostic must not be attributed to restoration. Its prior availability is12/181 versus14/181 for the old detector, despite higher preceding validation mAP.

The secondary30-epoch detector also regresses on these fresh sources: confidence-truncated native AP50 is4.536% versus6.549% for the old detector, and native F1 is8.772% versus14.159%. Higher preceding validation mAP therefore does not establish fresh-source improvement; no detector is reselected using these outcomes.

![Frozen four-source metrics](fresh_metrics.png)

These four previously unevaluated source IDs provide additional out-of-sample evidence for a **limited PSNR increase, without consistent recognition or guidance gains**. They belong to the same CURE dataset and may share acquisition context. Four source clusters are insufficient for broad environmental generalization. ROI bootstrap enumerates all256 source-resampling draws; pipeline F1 retains the established2000-draw paired source bootstrap. Neither interval removes small-sample or model-selection uncertainty from earlier research stages. Reference-frame identity PSNR is numerically capped at120dB by the metric implementation and is not a restoration result.

The compact0.85M implementation, GT-ROI scores, 10fps three-frame exposure proxy and uncertified center-frame reference remain distinct from the manuscript's private120-video experiments, original architecture and natural motion-blur claims. This archive does not justify substituting these scores into manuscript tables for different settings.

## Reproduce with published weights

From the repository root, install the tested GPU/video dependencies and download the eight source files using official dataset access. The input directory may contain other videos: this command copies and evaluates only the four hash-locked source IDs. Use a fresh output directory.

```powershell
python -m tools.evaluate_cure_fresh_holdout --input D:/CURE-TSD --output runs/cure_fresh_holdout --weights weights/cure_tsd --preservation-weights experiments/cure_followup/preservation_round/weights --detector30 experiments/cure_followup/detector_budget/weights/detector30.pt
```

Source and checkpoint hashes must match the archived protocol. This is a reproduction of the archived evaluation, not a new untouched test for later modified models. The wrapper prepares data, caches frozen detector/Kalman observations, evaluates every prescribed ROI model, scores the full pipeline and summarizes saved predictions. It performs no training.

Recompute summaries without GPU model inference:

```powershell
python -m tools.summarize_cure_fresh_holdout --root runs/cure_fresh_holdout
```

The first complete set of predictions was retained when aggregation encountered an empty virtual domain. The scorer was fixed to omit absent domains and given regression coverage. Metrics were recomputed from the identical predictions, with no model or sample change. A subsequent hash-locked full workflow replay reproduced ROI, pipeline and bootstrap results exactly in the measured environment. See [reproduction checks](reproduction_checks.json) and [execution provenance](execution_provenance.json).

Dataset attribution: Dogancan Temel, Tariq Alshawi, Min-Hung Chen and Ghassan AlRegib, [CURE-TSD on IEEE DataPort](https://ieee-dataport.org/open-access/cure-tsd-challenging-unreal-and-real-environment-traffic-sign-detection), DOI[10.21227/en9z-mq69](https://doi.org/10.21227/en9z-mq69); [official protocol](https://github.com/olivesgatech/CURE-TSD). Dataset terms are separate from the repository software license. No credentials or signed download URLs are archived.
