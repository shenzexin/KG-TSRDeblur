# Public reconstruction v2

This is a newly specified public reference study, authorized after the original training materials were confirmed unavailable. It does not recover the original9.1M network, private120-video study or original20-category mapping. The [replacement manuscript draft](../../docs/REBUILT_PUBLIC_STUDY.md), [measured results](RESULTS_ZH.md), [resolution record](resolution.json) and [source/class-map scope](../../configs/class_maps/scope.json) define what can be claimed.

The six compact restoration models were selected on validation only. The [pre-test commit](https://github.com/shenzexin/KG-TSRDeblur/commit/8270ba7acd0cb10f960b0d2f68fdd5217051aa75) locks all six SHA256 hashes, source choices, detector fit, controls and success rules. Both incremental-guidance success criteria fail. Controlled restoration-vs-input gains remain reportable with their stated scope; CURE transfer limitations are retained. Do not replace the original manuscript's tables with these different-protocol scores.

## Artifacts

- `architecture.json` and `../../configs/public_reconstruction_v2.json`: full848,613-parameter configuration;32/64/128 stage widths, four attention blocks,16-entry descriptor. Counted MAC scope is explicit.
- `sources.json`:280 source images, exact image hashes,20 labels, selected boxes and160/60/60 partitions. Source photographs are obtained separately; this local TT100K-code collection is not verified as the official TT100K partition. Missing/mismatched source bytes cause preparation to fail.
- `detector_projection.jsonl`:1,760 frozen projected train/validation annotations; no test labels enter detector fitting.
- `selection_lock.json`, `training_plan.json`, `training_logs/`, `detector_validation.csv`: validation choices and actual budgets. Guided42 selects step400; the other five select step800.
- `weights/`: six selected restoration checkpoints and a newly fitted detector; `WEIGHTS.json` includes exact hashes and frozen dependency hashes. Root `weights/classifier.pt` is the existing20-class5-epoch head, and root `weights/reconstruction.pt` is the shared static pretraining dependency. New detector training adds10 epochs to the root2-epoch initialization, not100 epochs.
- `results.json`, `roi_results.csv`, `paired_deltas.json`, `VERDICT.json`, `predictions/`: all30 frozen synthetic test passes, paired source intervals and explicit failures.
- `cure_transfer/`:2250-ROI independent14-class transfer predictions, intervals and frozen detector priors. No CURE-based tuning of the six new restorers.
- `measured_traces.png`: reliability, learned gate and recognition aggregated over all120 test sequences, generated directly from predictions. Shading marks the five-observation outage. Overlapping recognition curves are retained.
- `replay_verification.json`: all20,160 generated PNGs, source choices and ROI records match a fresh source-manifest regeneration in the measured environment. `regression_tests_final.log` and `environment.json` record software checks and versions.

## Install and replay the published weights

Run from the repository root with Python3.12 and a CUDA-compatible PyTorch installation. Actual measured versions are in `environment.json`. GPU model, codec and library changes may alter floating-point results; cross-environment byte identity is not promised. Raw media are not redistributed. Keep the original train/val/test image subdirectories and filenames beneath `$images`.

```powershell
python -m pip install -e ".[video,dev,plots]"
$images = 'D:/datasets/images'
$run = 'runs/public20_replay'
$pub = 'experiments/public_reconstruction_v2'
python -m tools.prepare_public_motion20 --images $images --source-manifest "$pub/sources.json" --mapping configs/class_maps/local20_source.csv --output "$run/data" --workers 4
python -m tools.cache_public_motion20 --data "$run/data" --detector "$pub/weights/detector.pt" --output "$run/guidance_test" --splits test
New-Item -ItemType Directory -Force "$run/evaluation" | Out-Null
Copy-Item "$pub/training_plan.json" "$run/evaluation/plan.json"
Copy-Item "$pub/selection_lock.json" "$run/evaluation/SELECTION_FROZEN.json"
Copy-Item "$pub/weights" "$run/evaluation/weights" -Recurse
python -m tools.run_public_motion20 --data "$run/data" --test-priors "$run/guidance_test" --initial weights/reconstruction.pt --classifier weights/classifier.pt --output "$run/evaluation" --evaluate-only
```

Use new output folders. Restorer exports use `torch.load(weights_only=True)`; the Ultralytics detector requires its trusted framework checkpoint format. Only load detector checkpoints obtained from a trusted source. Replay does not make the already inspected test set a new confirmatory test.

## Refit with the measured budget

Use a separate fresh `$run`, generate the same data using the preparation command above, then:

```powershell
python -m tools.prepare_motion20_detector --data "$run/data" --projection-manifest "$pub/detector_projection.jsonl" --output "$run/detector_data"
python -m tools.train_motion20_detector --data "$run/detector_data/dataset.yaml" --initial weights/detector.pt --output "$run/detector10"
python -m tools.cache_public_motion20 --data "$run/data" --detector "$run/detector10/weights/best.pt" --output "$run/guidance_fit" --splits train val
python -m tools.run_public_motion20 --data "$run/data" --fit-priors "$run/guidance_fit" --initial weights/reconstruction.pt --classifier weights/classifier.pt --output "$run/fit"
# Preserve SELECTION_FROZEN.json and plan.json before test inference. Do not tune using test scores.
python -m tools.cache_public_motion20 --data "$run/data" --detector "$run/detector10/weights/best.pt" --output "$run/guidance_test" --splits test
python -m tools.run_public_motion20 --data "$run/data" --test-priors "$run/guidance_test" --initial weights/reconstruction.pt --classifier weights/classifier.pt --output "$run/fit" --evaluate-only
```

Both arms use the same data order within each seed and the same joint reconstruction/recognition loss. Six800-step fits share pretraining; this is not a full retraining of every component. AMP skips15 of4,800 attempted updates: each guided run has797 successful updates and each zero run798. Successful-update budgets are not exactly equal; see `training_budget.csv`. All candidate0/400/800 scores remain in the logs. Refit runs may differ across CUDA versions; replay the supplied selected weights to audit the recorded checkpoint results.

## Replay independent CURE transfer

Obtain the challenge-free source videos and their official annotations under [CURE-TSD's distribution terms](https://ieee-dataport.org/open-access/cure-tsd-challenging-unreal-and-real-environment-traffic-sign-detection). Retain the prior decode exclusion of02_40. See the [full source/formation audit](../cure_identity_joint/README.md). The preparer expects source videos and matching annotation files in the supplied input folder.

```powershell
python -m tools.prepare_cure_motion_rois --input D:/CURE-TSD --output runs/cure_complete_pairs
New-Item -ItemType Directory -Force runs/cure_reference/classifier42,runs/cure_reference/classifier43,runs/cure_reference/classifier44 | Out-Null
Copy-Item weights/cure_tsd/classifier.pt runs/cure_reference/classifier42/best.pt
Copy-Item weights/cure_tsd/classifier_seed43.pt runs/cure_reference/classifier43/best.pt
Copy-Item weights/cure_tsd/classifier_seed44.pt runs/cure_reference/classifier44/best.pt
python -m tools.evaluate_motion20_cure_transfer --pairs runs/cure_complete_pairs --frozen-priors "$pub/cure_transfer/roi_priors.jsonl.gz" --classifiers runs/cure_reference --weights "$pub/weights" --output runs/cure_public20_transfer
python -m tools.summarize_public_reconstruction --experiment "$run/evaluation" --transfer runs/cure_public20_transfer --output runs/public20_report
python -m pytest -q
```

The frozen CURE priors were computed causally with the previously fixed14-class detector. Replay verifies every paired image hash, source/frame/box/label identity and the2250-ROI/30-source grid. It does not silently substitute20-class detections or remap CURE labels into the20-class task. Detector/trajectory generation is separately documented in [the CURE extension](../../docs/CURE_EXTENSION.md). The published numerical priors make this restoration-transfer replay independent of hidden local detector caches.
