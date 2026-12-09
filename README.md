# KG-TSRDeblur

PyTorch implementation of the framework described in **KG-TSRDeblur: Kalman-Guided Lightweight Transformer for Traffic Sign Motion Deblurring and Recognition in Autonomous Driving**.

Architecture, training and tracking settings are configurable. See [IMPLEMENTATION.md](docs/IMPLEMENTATION.md) for equation mappings and the settings used by this implementation.

[Implementation details](docs/IMPLEMENTATION.md) · [Data format](docs/DATA.md) · [Validation record](docs/VALIDATION.md)

## Executed static-image experiments

Executed training now supplies detector, classifier and restoration inference checkpoints in `weights/`, class mappings, paired predictions, confidence intervals and repeatable commands. On 1,883 fixed static test ROIs, the reconstruction variant achieves 31.9815 dB / 0.923046 SSIM / 97.3978% Top-1; blurred input is 26.1824 dB / 0.806936 / 95.0080%. The validation-selected recognition variant has the same test Top-1 and lower restoration scores. See [the complete static experiment](docs/EXTENDED_STATIC.md) and [the archived short pilot](docs/LOCAL_PILOT.md).

This is a compact 0.85M, ground-truth-box, synthetic-blur experiment with zero motion reliability. It **does not reproduce the manuscript tables, validate temporal guidance, or establish superiority over independently trained baselines**. All test metrics in a row come from one checkpoint; the validation choice was not changed after inspecting test results.

`tools/reproduce.py` runs data checks, staged training, baseline/restored testing, image inference and profiling. `tools/prepare_yolo_pairs.py` converts a local YOLO-format collection with a training-only class selection. `tools/predict_image.py` runs all three trained models on a full image. `tools/aggregate_runs.py` implements dataset-then-seed aggregation and rejects incomplete run grids. `evaluate --zero-reliability` supplies a same-checkpoint motion control.

See [video-data access and confirmatory evaluation](docs/VIDEO_DATA.md) before using the preparation tools or making temporal-performance claims.

## Included

- Eight-state constant-velocity Kalman filter, IoU/Hungarian association, innovation gating, three-hit confirmation and five-frame propagation.
- Size-normalized state/covariance descriptors and reliability scores, equations (1)--(6).
- NAF-style encoder/decoder, four alternating regular/shifted window attention blocks, reliability-bounded motion adapter and spatial/frequency refinement, equations (7)--(9).
- MobileNetV3-Small sharp-ROI pretraining, reconstruction initialization and frozen-classifier recognition supervision, equations (10)--(11).
- Paired ROI evaluation, class-correct pipeline precision/recall, image/video inference, TT100K conversion, causal sequence caching, software fixtures and regression tests.
- Optional Ultralytics YOLOv8n training and inference integration. The detector requires traffic-sign training data and weights.

[Manuscript experiment correspondence](docs/PAPER_PROTOCOL.md) maps the published method and experiments to the public implementation.

## Datasets

**Manuscript driving-video dataset.** The experiments use 120 captured sequences with 36,000 annotated frames. The train, validation, and test splits contain 84, 12, and 24 source sequences, respectively. Figure 2 uses 18-frame windows from this dataset. See [the dataset split table](docs/DATA.md#manuscript-driving-video-dataset).

**TT100K-derived sequences.** Each selected source image generates a 12-frame sequence with aligned targets. The TT100K pipeline recall experiment uses these sequences. See [generation and inputs](docs/DATA.md#tt100k-derived-12-frame-sequences).

**Public five-frame collection.**
The [KGTSR Synthetic Motion Sequences](datasets/kgtsr_motion/README.md) subset provides 324 five-frame sequences with 1,620 blurred images, derived from 27 unique author-provided photographs. Original stills and clear reference targets are excluded. Download archives, sequence manifests and verification instructions are available in the dataset directory and [dataset release](https://github.com/shenzexin/KG-TSRDeblur/releases/tag/dataset-v1.0.0).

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

Training and benchmarking use the complexity-aligned configuration by default. Use `configs/paper_reference.json` for the original compact reference architecture. See [model complexity and checkpoint compatibility](docs/PAPER_PROTOCOL.md#default-model-configuration).

Obtain data separately and prepare train/validation/test JSONL manifests as described in [DATA.md](docs/DATA.md). All examples below run from the repository root. The classifier and restoration commands reject shared source/group identifiers, hashes, image paths or sequence IDs across training and validation manifests.

```bash
# 1. Classifier on sharp training ROIs: 100 epochs, Adam, batch 64.
python -m kg_tsrdeblur.train_classifier --manifest data/train.jsonl --val-manifest data/val.jsonl --classes 20 --epochs 100 --batch-size 64 --device cuda --output runs/classifier

# 2. Reconstruction initialization: 100,000 iterations, lr=2e-4.
python -m kg_tsrdeblur.train --manifest data/train.jsonl --val-manifest data/val.jsonl --config configs/parameter_matched_9p1m.json --stage init --device cuda --output runs/init

# 3. Recognition-oriented optimization: 50,000 iterations, lr=1e-4.
python -m kg_tsrdeblur.train --manifest data/train.jsonl --val-manifest data/val.jsonl --stage joint --init-checkpoint runs/init/best_psnr.pt --classifier runs/classifier/best.pt --device cuda --output runs/joint

# 4. Test once after selecting checkpoints using validation only.
python -m kg_tsrdeblur.evaluate --manifest data/test.jsonl --checkpoint runs/joint/best_psnr.pt --classifier runs/classifier/best.pt --classes 20 --device cuda --output runs/test_metrics.json
```

Repeat experiments with seeds **42, 43 and 44** (`--seed`) and preserve split files, configuration files, class mappings, environment and logs. `best_psnr.pt` is selected by validation PSNR. For recognition-focused model selection, define the checkpoint selection protocol on validation data before testing.

Resume a stage with `--resume runs/init/latest.pt --stage init`, the same data and total `--steps`. Optimizer, schedule and best validation PSNR are restored; data-loader/RNG position is not restored, so resumption is not bitwise identical to an uninterrupted run.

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
