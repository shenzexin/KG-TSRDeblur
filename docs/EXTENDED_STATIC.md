# Executed static-image restoration experiment

This experiment demonstrates restoration and recognition improvement on the supplied **static, synthetically corrupted, ground-truth-box ROI collection**. It does not reproduce the manuscript's video experiments or establish a Kalman-guidance benefit.

## Fixed protocol

The 20-class mapping, original source-image partitions, 10% ROI expansion, 128×128 letterboxing and line-blur generation remain unchanged from [the archived pilot](LOCAL_PILOT.md). There are 13,794 training, 3,912 validation and 1,883 test ROIs. Test ROIs come from 848 source images. The original JPEG is a reference proxy, not a verified blur-free capture. Dataset preparation uses annotation boxes rather than detector predictions.

The model is `configs/paper_reference.json`: 848,613 parameters, not the manuscript's 9.1M architecture. Motion reliability is always zero. The frozen classifier is the same five-epoch MobileNetV3-Small used in the pilot. A seed-42 reconstruction chain runs 1,000 initial iterations, 5,000 AMP extension iterations, then a bounded 15,000-iteration extension with validation early stopping. The latter completed its full budget. Two 1,000-iteration recognition refinements start independently from the same reconstruction checkpoint.

[Selection policy](../experiments/extended_static/selection_policy.json) was committed before the extended test. The original recognition variant and an explicitly recorded classifier-domain follow-up each retain candidates at 250/500/750/1,000 iterations. Selection maximizes validation Top-1, then validation PSNR, then prefers the earlier candidate. The unbounded-input 1,000-iteration recognition checkpoint was selected; the RGB-clamped follow-up did not improve validation Top-1. Both positive and negative results are retained.

## Test results

All rows use batch 8, float32 evaluation, the same frozen classifier and the same 1,883 test ROIs.

| Model/input | PSNR dB | SSIM | Top-1 % | Macro-F1 % |
|---|---:|---:|---:|---:|
| Blurred input | 26.18244 | 0.806936 | 95.00797 | 93.97379 |
| Reconstruction checkpoint | 31.98152 | 0.923046 | 97.39777 | 96.88670 |
| Validation-selected recognition checkpoint | 31.62032 | 0.918438 | 97.39777 | 96.88242 |

Every row uses one checkpoint for all metrics. The default `weights/restorer.pt` remains the validation-selected recognition checkpoint; the reconstruction alternative is `weights/reconstruction.pt`. **The test results were not used to switch this choice.** Recognition refinement did not increase test Top-1 over reconstruction and reduced PSNR/SSIM, so these results do not establish an additional test benefit from the recognition loss.

For the selected checkpoint, correct predictions increase from 1,789 to 1,834: +2.3898 percentage points, or 94 to 49 errors. Source-image cluster bootstrap with 2,000 replicates gives a conditional 95% interval of +1.6181 to +3.2073 percentage points. Its PSNR improvement is 5.4379 dB, with a corresponding interval of 5.1909 to 5.6638 dB. These are sample-resampling intervals for one frozen model, not training-seed intervals or temporal evidence. Source-image independence is an assumption; geographic/near-duplicate independence is not established.

The initial pilot used evaluation batch 16. Its baseline differs by one classification from this final batch-8 comparison because of numerical batching. Use the final internally consistent batch-8 comparison and its paired predictions; do not mix the two baselines.

Raw [metrics](../experiments/extended_static/test_metrics.json), [selection](../experiments/extended_static/selection.json), [paired predictions](../experiments/extended_static/paired_predictions.jsonl), [paired audit](../experiments/extended_static/paired_audit.json), [provenance](../experiments/extended_static/provenance.json) and validation histories are provided. The test split was already inspected in the pilot; this follow-up remains exploratory and needs an untouched external benchmark for confirmation.

![Recorded reconstruction validation history](../experiments/extended_static/validation.png)

## Evaluate the released checkpoints

Install dependencies using the README/`SETUP_GPU.ps1`, obtain the source collection, and create `data/local_pairs` with `tools/prepare_yolo_pairs.py`. Verify its class mapping and manifest hashes against the experiment records.

```bash
python -m kg_tsrdeblur.evaluate --manifest data/local_pairs/test.jsonl --blurred-baseline --classifier weights/classifier.pt --classes 20 --batch-size 8 --device cuda --role test --output runs/check_baseline.json
python -m kg_tsrdeblur.evaluate --manifest data/local_pairs/test.jsonl --checkpoint weights/restorer.pt --classifier weights/classifier.pt --classes 20 --batch-size 8 --device cuda --role test --output runs/check_selected.json
python -m kg_tsrdeblur.evaluate --manifest data/local_pairs/test.jsonl --checkpoint weights/reconstruction.pt --classifier weights/classifier.pt --classes 20 --batch-size 8 --device cuda --role test --output runs/check_reconstruction.json
python tools/paired_audit.py --manifest data/local_pairs/test.jsonl --checkpoint weights/restorer.pt --classifier weights/classifier.pt --device cuda --output runs/check_paired
python tools/predict_image.py --input /path/to/frame.jpg --detector weights/detector.pt --weights weights --device cuda --output runs/prediction
```

`weights/WEIGHTS.json` records SHA256 and class mapping. Exported restoration tensors were checked for exact equality with their training checkpoints. Static exports force zero motion reliability so untrained motion parameters are not enabled by tracking. The detector is only a two-completed-epoch integration model and is not a validated high-recall detector.

## Recreate the optimization chain

Run from the repository root with **fresh output directories**. The exact hyperparameters and class/split metadata are in the experiment records. On this 8GB GPU, later restoration stages use explicit compact configuration, batch 8 and AMP; do not silently substitute the 9.1M model or infer its efficiency from these results.

```bash
python -m kg_tsrdeblur.train_classifier --manifest data/local_pairs/train.jsonl --val-manifest data/local_pairs/val.jsonl --classes 20 --epochs 5 --batch-size 16 --seed 42 --device cuda --output runs/local_pilot/classifier
python -m kg_tsrdeblur.train --manifest data/local_pairs/train.jsonl --val-manifest data/local_pairs/val.jsonl --config configs/paper_reference.json --stage init --steps 1000 --batch-size 16 --seed 42 --device cuda --output runs/local_pilot/init
python -m kg_tsrdeblur.train --manifest data/local_pairs/train.jsonl --val-manifest data/local_pairs/val.jsonl --stage init --init-checkpoint runs/local_pilot/init/best_psnr.pt --steps 5000 --batch-size 8 --amp --seed 42 --device cuda --output runs/validation_extension_amp
python -m kg_tsrdeblur.train --manifest data/local_pairs/train.jsonl --val-manifest data/local_pairs/val.jsonl --stage init --init-checkpoint runs/validation_extension_amp/best_psnr.pt --steps 15000 --learning-rate 0.0001 --batch-size 8 --amp --seed 42 --device cuda --early-stop-patience 3 --minimum-improvement 0.02 --output runs/validation_convergence
python -m kg_tsrdeblur.evaluate --manifest data/local_pairs/val.jsonl --checkpoint runs/validation_convergence/best_psnr.pt --classifier runs/local_pilot/classifier/best.pt --classes 20 --batch-size 8 --device cuda --role validation --output runs/extended_static/reconstruction_validation.json
python -m kg_tsrdeblur.train --manifest data/local_pairs/train.jsonl --val-manifest data/local_pairs/val.jsonl --stage joint --init-checkpoint runs/validation_convergence/best_psnr.pt --classifier runs/local_pilot/classifier/best.pt --steps 1000 --learning-rate 0.00005 --batch-size 8 --amp --seed 42 --device cuda --validate-every 250 --save-validation-checkpoints --output runs/recognition_extension
```

Repeat the last command with `--clamp-recognition-input` and output `runs/recognition_clamped` for the recorded follow-up. Then select **before testing**:

```bash
python tools/select_validation_candidate.py --reconstruction-checkpoint runs/validation_convergence/best_psnr.pt --reconstruction-metrics runs/extended_static/reconstruction_validation.json --joint-dir runs/recognition_extension --clamped-joint-dir runs/recognition_clamped --output runs/extended_static/selection.json
```

Use the checkpoint named in that selection file, not the one with the highest test score. GPU numerical details and RNG/data-loader position can affect exact reproducibility; training is not claimed to be bitwise identical across machines.

## Efficiency and claim boundaries

The selected model's RTX 4060 Laptop float32 benchmark uses batch one, 20 warm-up and 100 timed iterations, with preloaded GPU tensors. Mean restoration time is 10.3158 ms per ROI. Raw timing samples and MAC-counting scope are in [the benchmark record](../experiments/extended_static/benchmark.json). Detection, tracking, ROI preparation, classifier, transfers and video I/O are excluded; this is not complete-pipeline FPS or the manuscript's hardware result.

Supported: restoration and downstream recognition improve under this fixed static corruption/ROI protocol. Not established: Kalman benefit, real motion-video robustness, state-of-the-art superiority over separately trained baselines, complete-pipeline recall, the 9.1M configuration's reported metrics, or multi-seed stability. See [video-data requirements](VIDEO_DATA.md). These results must not be substituted for the original manuscript experiment tables.
