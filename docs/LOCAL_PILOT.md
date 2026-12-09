# Local pilot and trained checkpoints

This is a short execution and training experiment, **not a reproduction of the manuscript tables**. The result does not establish a Kalman-guidance benefit.

## Data and protocol

The supplied TT100K-format collection has 6,793/1,949/996 source images in its existing train/validation/test partitions. The 20 most frequent training classes are selected and their order is frozen in `weights/classes.json`. After cropping selected objects, there are 13,794/3,912/1,883 paired ROIs. Matching source IDs and exact image hashes across partitions are rejected; this does not establish geographic independence or exclude perceptual near-duplicates.

Each 128×128 padded RGB ROI uses its source JPEG as a reference proxy. Synthetic line blur has integer length 3–25 pixels and angle in [0,180), with seed 42 and per-source deterministic randomization. These JPEGs are not verified blur-free captures. This is a single-image corruption protocol; motion reliability is zero. No ground-truth boxes enter a claimed temporal motion estimator.

The local paired ROIs are cropped from **ground-truth YOLO annotation boxes**, not detector predictions. This conditional ROI experiment must not be reported as complete-pipeline recall or as robustness to detector localization errors.

## Training

- Model: `configs/paper_reference.json`, 848,613 parameters; not the manuscript's 9.1M configuration.
- Classifier: MobileNetV3-Small, trained from scratch for five epochs, batch 16. Best sharp validation Top-1: 98.006%.
- Restorer: 1,000 initialization steps followed by 500 frozen-classifier supervision steps, batch 16, seed 42. Checkpoints within each stage are selected by validation PSNR. `weights/pilot_restorer.pt` retains this joint-stage checkpoint. The current default restorer is from [the later static experiment](EXTENDED_STATIC.md).
- Detector: YOLOv8n initialized from Ultralytics COCO weights; two completed epochs, batch 8, Adam. A third epoch was stopped for GPU-memory management. Its second-epoch validation mAP50 is 0.33579 and recall is 0.40528 on the selected-class preparation. This is an undertrained integration checkpoint, not a competitive detector. Detector preparation retains source images containing selected classes; it is not a complete official detection benchmark.
- Hardware: RTX 4060 Laptop GPU, 8GB; PyTorch 2.7.1+cu126, torchvision 0.22.1+cu126. See `environment-validated.txt` for the actual environment.

## Independent paired-ROI test

| Input | PSNR dB | SSIM | Top-1 % | Macro-F1 % |
|---|---:|---:|---:|---:|
| Blurred | 26.18244 | 0.806936 | 94.95486 | 93.91810 |
| Joint-stage restoration | 26.12811 | 0.808276 | 95.11418 | 94.06638 |

These are one-seed results on 1,883 ROIs. Top-1 improves by only 0.1593 percentage points, while PSNR decreases. No statistical significance, general improvement, natural-blur robustness, or temporal benefit is established. These values must not replace the manuscript's original reported scores. ROI classification does not measure complete-pipeline recall.

## Run the archived pilot weight

```bash
python -m kg_tsrdeblur.infer --input /path/to/roi.png --checkpoint weights/pilot_restorer.pt --device cuda --output runs/pilot_example.png
```

The exported restorer carries `inference_policy.zero_reliability=true`. The loader and video pipeline honor this policy so an untrained motion adapter is not enabled after track confirmation. Original training checkpoints are retained locally for resumption; the public inference files omit optimizer state and local filesystem paths. The three files are local training products, not author manuscript checkpoints.

## Repeat or extend

Local verification passed **45 tests**. This verifies software behavior, not scientific performance. `train --amp` is available for memory-constrained CUDA training and stores the gradient-scaler state in resumable checkpoints. The pilot above used float32; later mixed-precision extensions must be reported separately.

```bash
python tools/prepare_yolo_pairs.py --images /data/images --labels /data/labels --classes /data/labels/train/classes.txt --output data/local_pairs
python tools/reproduce.py --data data/local_pairs --classes 20 --config configs/paper_reference.json --device cuda --batch-size 16 --epochs 5 --init-steps 1000 --joint-steps 500 --output runs/local_pilot
python tools/export_weights.py --run runs/local_pilot --classes data/local_pairs/classes.json --output weights_new
```

For the original longer budget omit the three budget overrides; this still uses the local protocol, not the manuscript's private-video experiment. True video evidence needs separate training and evaluation with the right class mapping and source-video-disjoint splits. The CURE-TSD importer and paired-video cache are preparatory utilities; their real-data end-to-end validation is pending dataset access. CURE-TSD's provided lens/Gaussian blur must not be described as motion blur.

## Third-party scope

Training data are not redistributed. Verify the source collection's license and attribution before reuse. The detector is derived from Ultralytics YOLOv8n and is subject to its applicable AGPL-3.0/commercial terms; the repository's own software license does not override third-party code, data or model terms. No raw training images are included with this pilot.
