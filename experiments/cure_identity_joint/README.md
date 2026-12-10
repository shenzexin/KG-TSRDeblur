# Expanded-source identity warm-start and recognition-loss diagnostic

The [method/configuration audit](../../docs/PAPER_CORRESPONDENCE_ZH.md) separates equation-level correspondence from missing original architecture and experiment evidence. This study uses the **compact848,613-parameter reference,14-class CURE data and zero motion reliability**. It is an exploratory initialization/loss/sampling diagnostic, not an exact reproduction of the manuscript, a Kalman-gain experiment or a new recommended model.

## Frozen protocol and data

The complete clean base has97 decoded sources after the prior02_40 integrity exclusion. Eight training sources have no eligible ROI under the fixed stride5/native minimum-side8 rule. The effective split is49/10/30 sources and4,248/923/2,250 ROIs. Training has21 real sources/1,112 ROIs and28 virtual sources/3,136 ROIs. Validation has5 sources in each domain. No source is shared across splits. Full decoded RGB-pixel duplicate checks on both reference and degraded images find no cross-split overlap, independent of encoding. Class9(no_right) has no eligible validation ROI; class coverage and this limitation are retained.

The source/annotation hashes, decode audit and matching cached formation protocol were checked before merging caches. One cancelled redundant full preparation left buffered manifest rows; only completion-logged sources were recovered from original annotations and existing image files, with every expected pair and source count verified. Repeated caches were accepted only when record/image fingerprints matched. The preparer now flushes source rows before announcing completion. No images or labels were edited to improve scores.

The uniform plan was saved before fitting. A domain-balanced variant was added after observing uniform **validation** failures, before test inference. [Protocol commit39d1d26](https://github.com/shenzexin/KG-TSRDeblur/commit/39d1d26b1aa3250a6f05484ea1042f79b84a9c94) precedes test inference; [selection/code lock78751d5](https://github.com/shenzexin/KG-TSRDeblur/commit/78751d5389c7358491f7eb42a4ce9e1430fffbb0) fixes all12 selections before testing. Most test sources had been inspected in earlier studies; source01_04 is first model-evaluated in this workflow here, and is reported separately. One newly evaluated source cannot establish broad generalization.

For each sampling policy, compare reconstruction-only and recognition-loss arms with adaptation seeds42/43/44. All start from the same published R0 backbone, explicitly zeroing the RGB residual head, so the initial output equals input. This initialization differs from the manuscript's staged protocol. Use the paper's loss coefficients, frozen sharp classifier42, Adam betas(0.9,0.9), lr0.0001, batch8, cosine floor1e-6, and500 attempted iterations. Uniform and balanced draws differ in exposure distribution; within each policy/seed pair, attempted training images are matched. AMP skips20 updates across6,000 attempted iterations:5,980 updates succeed. This is **not exactly matched successful-update budget**; every run's counters and exposures are archived.

Score candidates0/250/500 on validation only. Require PSNR and primary-classifier Top-1 to be no lower than input in both real and virtual domains; rank eligible candidates by equal-domain Top-1, then PSNR, with earliest ties. All12 runs select step0. They are identity fallbacks, not12 learned gains or12 independent pretraining runs. Three adaptation seeds share pretraining and initialization. Classifier43/44 remain frozen secondary scoring heads and do not receive restoration-loss gradients.

## Results retained, including failures

All trained candidates fail the two-domain validation guard. Reconstruction endpoints improve virtual-domain PSNR but degrade real-domain PSNR. Recognition supervision and balanced sampling do not eliminate the tradeoff at this budget. See validation_candidates.csv and validation_arm_means.json; none is promoted using test outcomes.

| Full official test domain | Input PSNR | Frozen old R0 PSNR | Input Top-1 | Frozen old R0 Top-1 |
| --- | ---: | ---: | ---: | ---: |
| Real,15 sources/660 ROIs | 18.7274 | 19.2639 | 73.636% | 73.939% |
| Virtual,15 sources/1,590 ROIs | 24.6427 | 25.4388 | 91.572% | 91.824% |
| Pooled,30 sources/2,250 ROIs | 22.9076 | 23.6275 | 86.311% | 86.578% |

These are the **previously published R0 seed42**, not gains from the12 new runs. Primary classifier42 was fixed; all other heads are retained. Real-domain paired source-bootstrap95% intervals are[0.2511,0.7556]dB for PSNR and[-2.4005,2.1026]percentage points for Top-1; virtual-domain intervals are[0.6365,0.9860]dB and[-0.3770,0.8948]points. Recognition intervals cross zero. Most sources were previously inspected; these conditional exploratory intervals are not a new confirmatory significance result.

On the reserved01_04 source(29 ROIs), the old frozen R0 changes PSNR16.8920→17.1274dB and primary recognition13/29→16/29(44.828%→55.172%). This positive single-source case must be reported alongside the small pooled recognition change and validation failures. No source-bootstrap interval is presented for one source. None of these ROI scores establishes improved complete-pipeline recall or reliability-guidance benefits.

The12 validation-selected policies all equal input. They share the identical selected tensor state and are deduplicated into **weights/identity_fallback.pt**. selected_weight_aliases.json records every original selection/hash and the shared tensor fingerprint. This is an untrained zero-head fallback. The12 **trained but rejected**500-step endpoints are also provided as weights/unselected_*.pt for audit; they were not promoted or selected on test, and are not recommended replacements. Inference-only exports exclude optimizer state and local paths; full resumable checkpoints remain in local run folders. Original default trained weights remain unchanged.

## Reproduce

Install the tested dependencies, obtain all98 base videos/annotations separately, and preserve the established source split. From the repository root, prepare pairs and stage the published frozen classifiers:

```powershell
python -m tools.prepare_cure_motion_rois --input D:/CURE-TSD --output runs/cure_complete_pairs
$ref = 'runs/cure_frozen_reference'
foreach ($seed in 42,43,44) {
    New-Item -ItemType Directory -Force "$ref/classifier$seed" | Out-Null
    $name = if ($seed -eq 42) { 'classifier.pt' } else { "classifier_seed$seed.pt" }
    Copy-Item "weights/cure_tsd/$name" "$ref/classifier$seed/best.pt"
}
python -m tools.run_cure_identity_joint --pairs runs/cure_complete_pairs --reference-root $ref --initial weights/cure_tsd/restorer_r0.pt --output runs/identity_uniform --fit-only
python -m tools.run_cure_identity_joint --pairs runs/cure_complete_pairs --reference-root $ref --initial weights/cure_tsd/restorer_r0.pt --output runs/identity_balanced --balance-domains --fit-only
# Preserve both SELECTION_FROZEN.json files before any test inference.
python -m tools.run_cure_identity_joint --pairs runs/cure_complete_pairs --reference-root $ref --initial weights/cure_tsd/restorer_r0.pt --output runs/identity_uniform --evaluate-only
python -m tools.run_cure_identity_joint --pairs runs/cure_complete_pairs --reference-root $ref --initial weights/cure_tsd/restorer_r0.pt --output runs/identity_balanced --evaluate-only
python -m tools.summarize_cure_identity_joint --uniform runs/identity_uniform --balanced runs/identity_balanced --pairs runs/cure_complete_pairs --output runs/identity_summary
```

Use fresh output folders. Reproduction after these results are public is not a new untouched test. CUDA retraining is not promised bitwise identical across hardware/kernels/versions. Reference/classifier/manifest hashes are recorded for every run, with image-content hashing and split checks in training. A verified-cache merger is available for existing prepared data; full sequential preparation produces the same defined ROI protocol.

prediction_records.jsonl.gz retains every candidate validation and frozen test prediction. training_budget.csv distinguishes attempted examples from successful updates. The old R0/guided models also reproduce all three classifier predictions and every PSNR value on the earlier181-ROI benchmark after code corrections.91 regression tests pass, including real CPU interrupted/uninterrupted training with both sampling policies, RNG restoration, atomic checkpoint failure, duplicate pixels under reencoding, incompatible controls, invalid geometry and nonfinite-gradient rejection.

The default compact reference profiles848,613 parameters/1,783,719,424 counted MACs and9.653ms mean per ROI on the tested RTX4060 Laptop GPU. This50-iteration untrained-configuration timing excludes detection/classification/video I/O; FFT and elementwise work are excluded from counted MACs. It is not an RTX A4000 manuscript measurement. The optional9.1M parameter-count demonstrator does not recover the original architecture.

Data attribution and access: [CURE-TSD on IEEE DataPort](https://ieee-dataport.org/open-access/cure-tsd-challenging-unreal-and-real-environment-traffic-sign-detection), DOI[10.21227/en9z-mq69](https://doi.org/10.21227/en9z-mq69). Raw dataset media are not redistributed. These14-class10FPS exposure proxies do not replace the manuscript's20-class120-video30FPS experiment,100k+50k restoration budget or matched independent baselines.
