# KG-TSRDeblur

Public method-reference implementation of the framework described in **KG-TSRDeblur: Kalman-Guided Lightweight Transformer for Traffic Sign Motion Deblurring and Recognition in Autonomous Driving**.

This is not the original author implementation or a verified reproduction of the manuscript tables. See the [equation/configuration audit](docs/PAPER_CORRESPONDENCE_ZH.md) for verified correspondence and unresolved differences.

Architecture, training and tracking settings are configurable. See [IMPLEMENTATION.md](docs/IMPLEMENTATION.md) for equation mappings and the settings used by this implementation.

[Implementation details](docs/IMPLEMENTATION.md) · [Data format](docs/DATA.md) · [Validation record](docs/VALIDATION.md)

## Public reconstruction v2: current evidence

With the original training materials unavailable, the new study uses an explicitly specified **848,613-parameter** model, a frozen20-category map for static images and their derived synthetic sequences, and a separate14-category CURE map. The original9.1M network and120 private videos are **not recovered or reproduced**. Use the [replacement manuscript draft](docs/REBUILT_PUBLIC_STUDY.md), [reproduction commands and seven new checkpoints](experiments/public_reconstruction_v2/README.md), and [all measured outcomes](experiments/public_reconstruction_v2/RESULTS_ZH.md).

On1,440 controlled motion-test ROIs from60 source photographs, input is26.9243dB/90.625% Top-1. Three matched fine-tuning seeds give **31.6549±0.0721dB/94.005±0.223%** with zero guidance and **31.4167±0.1958dB/93.912±0.106%** with guidance. Primary guided-vs-input Top-1 changes+3.403 percentage points, source-bootstrap95% interval[+0.970,+6.321]. However, the frozen incremental-guidance and same-weight motion-use success criteria **both fail**. Independent14-class CURE transfer does not establish universal video gains. These results support a limited restoration experiment; they do not support the original broad Kalman/SOTA claims.

All six selections and decision rules were [committed before new motion-test inference](https://github.com/shenzexin/KG-TSRDeblur/commit/8270ba7acd0cb10f960b0d2f68fdd5217051aa75). Full source-driven regeneration reproduces20,160 PNGs byte for byte in the measured environment. Synthetic sequences are not captured video; source images and CURE tests were inspected in earlier studies, so the study is exploratory. The historical experiments below retain their original protocols and results.

## Executed static-image experiments

Executed training now supplies detector, classifier and restoration inference checkpoints in `weights/`, class mappings, paired predictions, confidence intervals and repeatable commands. On 1,883 fixed static test ROIs, the reconstruction variant achieves 31.9815 dB / 0.923046 SSIM / 97.3978% Top-1; blurred input is 26.1824 dB / 0.806936 / 95.0080%. The validation-selected recognition variant has the same test Top-1 and lower restoration scores. See [the complete static experiment](docs/EXTENDED_STATIC.md) and [the archived short pilot](docs/LOCAL_PILOT.md).

This is a compact 0.85M, ground-truth-box, synthetic-blur experiment with zero motion reliability. It **does not reproduce the manuscript tables, validate temporal guidance, or establish superiority over independently trained baselines**. All test metrics in a row come from one checkpoint; the validation choice was not changed after inspecting test results.

`tools/reproduce.py` runs data checks, staged training, baseline/restored testing, image inference and profiling. `tools/prepare_yolo_pairs.py` converts a local YOLO-format collection with a training-only class selection. `tools/predict_image.py` runs all three trained models on a full image. `tools/aggregate_runs.py` implements dataset-then-seed aggregation and rejects incomplete run grids. `evaluate --zero-reliability` supplies a same-checkpoint motion control.

See [video-data access and confirmatory evaluation](docs/VIDEO_DATA.md) before using the preparation tools or making temporal-performance claims.

## Executed CURE-TSD video extension

The extension uses 39/8/25 training/validation/test source videos and 3,093/796/2,040 GT sign ROIs. It includes three restoration fine-tuning seeds, three 14-class classifier seeds, a trained detector, causal Kalman guidance, matched zero-guidance and recognition-loss controls, observation gaps and an official Restormer GoPro transfer reference. The 10 fps input is a three-frame synthetic exposure proxy; center-frame references are not certified blur-free.

| Test domain | Input PSNR | R0 PSNR, mean ± sample SD across 3 fine-tuning seeds | Input Top-1 | R0 Top-1, mean ± sample SD |
| --- | ---: | ---: | ---: | ---: |
| Real-source video ROIs | 18.3457 dB | 19.0716 ± 0.1731 dB | 74.889% | 74.222 ± 0.444% |
| Virtual-source video ROIs | 24.6427 dB | 25.4598 ± 0.1741 dB | 91.572% | 92.264 ± 0.440% |

The classifier42 head was fixed as primary before testing; restoration seeds share a static pretrained initialization. Guidance does not show a consistent advantage over its separately retrained zero-guidance control. Recognition-loss candidates failed validation selection, which retained the initialization. Candidate-level F1 at score 0.25 changes from 22.727% to 21.782% on real-source video and from 44.041% to 45.391% on virtual-source video with guidance. Low detector recall and real-domain degradation remain unresolved. This **exploratory, previously inspected test subset does not reproduce the manuscript conclusions**.

See [protocol and commands](docs/CURE_EXTENSION.md), [measured results](experiments/cure_extension/RESULTS_ZH.txt), [machine-readable results](experiments/cure_extension/roi_results.csv), and [weight provenance](weights/cure_tsd/WEIGHTS.json). The separate `weights/cure_tsd/` directory contains the 14-class detector/classifiers, validation-selected restoration variants and unselected recognition-training endpoints; the original root weights retain their 20-class mapping.

```powershell
./PREDICT_CURE_VIDEO.ps1 -InputVideo D:/CURE-TSD/01_18_00_00_00.mp4 -Output runs/cure_video.mp4
```

That command accepts a source video; the reported synthetic benchmark requires the degradation/preparation protocol in the extension instructions. An official GoPro model is a different-training transfer reference, not a matched-training SOTA comparison. Raw CURE-TSD videos are obtained separately under the dataset authors' terms.

The later [validation-only follow-up](experiments/cure_followup/README.md) adds identity-preservation training, train-source-fitted restoration strength, fixed-strength controls, degradation stratification and a content-only padding audit. The learned strength gates fail the preset two-domain validation rule; only no restoration passes. These negative findings and the HTTP403 blocker for four new independent sources are retained. Default weights remain unchanged.

The [four-source fresh evaluation](experiments/cure_fresh_holdout/README.md) subsequently resolved the download obstacle and tested frozen models on 181 ROIs from four previously unevaluated official real sequence IDs. R0 fine-tuning replicates yield 20.3453 ± 0.1056 dB versus 19.9704 dB input, but primary-classifier Top-1 averages 73.297 ± 1.595% versus 75.138% input; guided Top-1 is 72.376%. These results do not establish consistent recognition or guidance gains. Source hashes, a pre-inference protocol commit, all predictions and a hash-locked reproduction command are included.

The [expanded-source loss/sampling study](experiments/cure_identity_joint/README.md) adds12 short training runs, a full30-source/2,250-ROI test and a pre-inference selection commit. Every new candidate fails the two-domain validation guard, selecting identity fallback. The old frozen R0 shows a limited PSNR gain; recognition intervals cross zero. All12 rejected trained endpoints, failure logs and actual AMP-update budgets are retained. See [evidence for reviewer questions](docs/REVIEWER_EVIDENCE_ZH.md).

## Included

- Eight-state constant-velocity Kalman filter, IoU/Hungarian association, innovation gating, three-hit confirmation and five-frame propagation.
- Size-normalized state/covariance descriptors and reliability scores, equations (1)--(6).
- NAF-style encoder/decoder, four alternating regular/shifted window attention blocks, reliability-bounded motion adapter and spatial/frequency refinement, equations (7)--(9).
- MobileNetV3-Small sharp-ROI pretraining, reconstruction initialization and frozen-classifier recognition supervision, equations (10)--(11).
- Paired ROI evaluation, class-correct pipeline precision/recall, image/video inference, TT100K conversion, causal sequence caching, software fixtures and regression tests.
- Optional Ultralytics YOLOv8n training and inference integration. The detector requires traffic-sign training data and weights.

[Manuscript experiment correspondence](docs/PAPER_PROTOCOL.md) maps the published method and experiments to the public implementation.

## Datasets

**Manuscript-reported driving-video dataset.** The manuscript describes 120 captured sequences with 36,000 annotated frames, split into 84/12/24 training/validation/test sources. These private sequences were not available for the executed public experiments. Figure 2 reports 18-frame windows from that dataset. See [the dataset split table](docs/DATA.md#manuscript-driving-video-dataset).

**TT100K-derived sequences.** Each selected source image generates a 12-frame sequence with aligned targets. The TT100K pipeline recall experiment uses these sequences. See [generation and inputs](docs/DATA.md#tt100k-derived-12-frame-sequences).

**Public five-frame collection.**
The [KGTSR Synthetic Motion Sequences](datasets/kgtsr_motion/README.md) subset provides 324 five-frame sequences with 1,620 blurred images, derived from 27 unique author-provided photographs. Original stills and clear reference targets are excluded. Download archives, sequence manifests and verification instructions are available in the dataset directory and [dataset release](https://github.com/shenzexin/KG-TSRDeblur/releases/tag/dataset-v1.0.0).

The local [CURE-TSD challenge-free base acquisition](experiments/cure_base_acquisition/README.md) is now complete:98 videos and98 annotations,29,400 decoded frames (~4.41GB). Source02_40 retains decoder warnings and remains excluded by the existing integrity rule. Raw files are not redistributed. Existing trained-subset reports and the four-source frozen benchmark are separate from this expanded acquisition.

A matched [classifier adaptation diagnostic](experiments/cure_classifier_adaptation/README.md) provides six selected weights (two arms, three shared-initialization adaptation seeds). Blur-mixed fine-tuning raises mean input recognition on the previously inspected real test sets, but source-bootstrap intervals cross zero and frozen restoration still trails the same heads on input. These diagnostic heads do not replace primary scores or establish a deblurring gain.

## Install

Python 3.10+ is required. CPU validation used Python 3.12, PyTorch 2.7.1 and torchvision 0.22.1. A CUDA GPU is recommended for research training.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"
python -m pytest -q
```

For CUDA, use the matching wheel command from [PyTorch](https://pytorch.org/get-started/locally/). The tested direct dependency versions are in `requirements-tested.txt`; the file lists direct dependencies. Video/detector extras: `python -m pip install -e ".[video]"`. Ultralytics has its own license; the MIT license here covers the newly written repository code, not third-party packages, datasets or checkpoints.

## Runnable software smoke test

```bash
python tools/smoke_test.py --output runs/smoke
```

The smoke test generates geometric fixtures and checks classifier training, both restoration stages, checkpoint loading, evaluation, and image inference. Its checkpoints are scoped to the smoke test.

## Train with real data

Training and benchmarking default to the documented compact reference (848,613 parameters). `configs/compact_reference.json` selects it explicitly; the old `paper_reference.json` is a compatibility alias. The optional `parameter_matched_9p1m.json` was fitted to aggregate complexity numbers and is **not evidence of the original manuscript architecture**. See [configuration provenance](docs/PAPER_PROTOCOL.md#default-model-configuration).

Obtain data separately and prepare train/validation/test JSONL manifests as described in [DATA.md](docs/DATA.md). All examples below run from the repository root. The classifier and restoration commands reject shared source/group identifiers, hashes, image paths or sequence IDs across training and validation manifests.

```bash
# 1. Classifier on sharp training ROIs: 100 epochs, Adam, batch 64.
python -m kg_tsrdeblur.train_classifier --manifest data/train.jsonl --val-manifest data/val.jsonl --classes 20 --epochs 100 --batch-size 64 --device cuda --output runs/classifier

# 2. Reconstruction initialization: 100,000 iterations, lr=2e-4.
python -m kg_tsrdeblur.train --manifest data/train.jsonl --val-manifest data/val.jsonl --config configs/compact_reference.json --stage init --device cuda --output runs/init

# 3. Recognition-oriented optimization: 50,000 iterations, lr=1e-4.
python -m kg_tsrdeblur.train --manifest data/train.jsonl --val-manifest data/val.jsonl --stage joint --init-checkpoint runs/init/best_psnr.pt --classifier runs/classifier/best.pt --device cuda --output runs/joint

# 4. Test once after selecting checkpoints using validation only.
python -m kg_tsrdeblur.evaluate --manifest data/test.jsonl --checkpoint runs/joint/best_psnr.pt --classifier runs/classifier/best.pt --classes 20 --device cuda --output runs/test_metrics.json
```

Repeat experiments with seeds **42, 43 and 44** (`--seed`) and preserve split files, configuration files, class mappings, environment and logs. `best_psnr.pt` is selected by validation PSNR. For recognition-focused model selection, define the checkpoint selection protocol on validation data before testing.

New checkpoints support strict continuation with `--resume runs/init/latest.pt --stage init`, the same data, classifier, training arguments and total `--steps`, and `--workers 0`. Consumed batches, RNG, optimizer, scheduler, scaler, validation best and early-stop state are restored. Manifest bytes, referenced image bytes and classifier bytes are checked. CPU regression verifies exact equality against uninterrupted training; CUDA bitwise equality is not guaranteed across devices, kernels or software versions. Legacy checkpoints without this state must use `--init-checkpoint` to start an explicitly new experiment. An orderly interruption can use `--stop-after-step` at a scheduled validation step while preserving the total cosine horizon. Resume defaults to the checkpoint folder, requires its consistent validation/best/latest files, and refuses a different output folder. A new run refuses an occupied training output folder. New-stage training clears deployment-only zero-reliability policy; use zero-prior manifests or an image-only configuration for an explicit training ablation. Initialization is evaluated and retained as a valid checkpoint candidate.

## Inference

Supply a checkpoint produced by training. Single images use zero motion reliability.

```bash
python -m kg_tsrdeblur.infer --input sign.png --checkpoint runs/joint/best_psnr.pt --output runs/restored.png
python -m kg_tsrdeblur.pipeline --input driving.mp4 --detector sign_yolov8n.pt --restorer runs/joint/best_psnr.pt --classifier runs/classifier/best.pt --tracker-config configs/tracker_reference.json --output runs/restored_video.mp4
python -m kg_tsrdeblur.evaluate_pipeline --predictions runs/restored_video.jsonl --ground-truth data/video_gt.jsonl --output runs/pipeline_metrics.json
python -m kg_tsrdeblur.benchmark --checkpoint runs/joint/best_psnr.pt --device cuda --output runs/roi_benchmark.json
```

Video inference writes restored frames and per-frame candidate JSONL. Pixels outside expanded ROI crops remain unchanged before video encoding. At most eight ROIs are restored per frame. Pipeline metrics require both category correctness and IoU >= 0.5. The benchmark reports per-ROI restoration latency. Video inference reports complete-pipeline timing separately. The operation counter includes convolution, linear layers and attention matrix products; FFT and elementwise work are excluded and reported separately. Add `--timing-report runs/pipeline_timing.json --timing-warmup 10` to video inference for synchronized pipeline timing excluding video I/O.

## Ablations

Create a copy of the model JSON and set `image_only`, `spatial_only` or `conv_bottleneck` to `true`. For fixed reliability, use `--fixed-reliability` in video inference and a consistently modified training manifest assigning 1 to confirmed tracks only. For the no-recognition-loss variant, pass `--no-recognition-loss` in the joint stage. Image-only and spatial-only variants remove inactive modules from parameter counts and execution. Retrain every architecture/loss variant with the same budget and seeds. Use `evaluate --blurred-baseline` for unprocessed ROIs. Use the ablation switches with the evaluation commands above to produce results for each control.

## Citation and provenance

See [CITATION.cff](CITATION.cff) for the manuscript title/authors. Module docstrings and [IMPLEMENTATION.md](docs/IMPLEMENTATION.md) map code to the method's equations. [PyTorch FFT](https://docs.pytorch.org/docs/stable/fft.html), [scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html), and [torchvision MobileNetV3](https://docs.pytorch.org/vision/stable/models/mobilenetv3.html) supply the underlying APIs.
