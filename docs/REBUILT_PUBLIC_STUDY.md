# Reproducible Evaluation of Reliability-Gated Motion Guidance for Traffic-Sign ROI Restoration

## Study scope

This study evaluates a compact restoration network with causal Kalman-derived motion descriptors. Controlled synthetic sequences support paired restoration and recognition comparisons, while a separate CURE-TSD evaluation examines transfer to real-source and virtual-source video. The public implementation, configuration, model-selection records, checkpoints and per-ROI predictions are provided in `experiments/public_reconstruction_v2`.

The experiments reported here use a fully specified 848,613-parameter reference model, a 20-category controlled benchmark and a separate 14-category CURE-TSD protocol. These settings differ from the earlier manuscript's 9.1M model and 120-sequence private-video protocol, for which the original configuration, weights, annotations and category mapping were unavailable. The results below therefore describe the present public reference study.

## Network architecture

The network contains 848,613 trainable parameters. A 3×3 RGB stem produces 32 feature channels. Two encoder stages contain two NAF-style blocks each, with widths of 32 and 64 channels. Two stride-two downsampling layers produce a 128-channel bottleneck at one-quarter input resolution. Four attention blocks alternate between regular and shifted 8×8 windows, using four heads. The decoder contains two blocks at each of 64 and 32 channels, together with encoder–decoder skip connections. The spatial–frequency refinement branch uses 16 reduced channels.

The motion input consists of 16 state and covariance entries. An MLP with dimensions 16→32→32 and GELU activation encodes this descriptor, followed by a 32→128 projection. The projected motion embedding is concatenated with normalized bottleneck features, producing 256 channels. The correction branch comprises a 1×1 convolution from 256 to 128 channels, GELU, and a second 1×1 convolution from 128 to 128 channels. A 256→1 convolution and sigmoid produce a spatial gate, which is multiplied by the tracking reliability. This construction bounds the contribution of the motion correction by the available reliability.

The executable architecture is defined in `kg_tsrdeblur/model.py`, with configuration fields in `configs/public_reconstruction_v2.json`. Configuration values set to `null` use the explicit default widths specified above.

For a 128×128 ROI, the counted convolution, linear and attention QK/AV operations require 1,783,719,424 multiply–accumulate operations (MACs). This accounting excludes FFT, normalization, elementwise operations, detection and classification. Computational counts are reported separately from runtime and full-pipeline cost.

## Data and category mappings

### Controlled motion benchmark

The benchmark is constructed from a local image collection using TT100K category codes and its supplied image partitions. These partitions are treated as the collection's provided split; correspondence to the official TT100K split has not been established. The previously fixed, training-only 20-category selection is retained. Canonical category codes and original YOLO indices are recorded in `configs/class_maps/local20_source.csv`, and `local20.csv` specifies the shared labels for static images and their derived synthetic sequences.

The benchmark contains 160 training, 60 validation and 60 test source images, corresponding to 8, 3 and 3 primary objects per category. Each image supplies one primary sign and two 12-frame trajectories, yielding 3,840 training, 1,440 validation and 1,440 test ROIs. Source identifiers and source-image byte hashes are disjoint across partitions. A frozen manifest records image hashes, selected annotations and split membership.

Statistical grouping follows the original source image. Geographic independence and the absence of visually similar photographs across partitions have not been established. The test source images were examined in earlier static-image experiments. Accordingly, the motion results are exploratory, with motion-model selection and decision rules committed before inference under the new motion-test protocol.

Each sequence uses a 256×256 context centered on the primary sign, whose maximum side length is normalized to 64 pixels. Two motion profiles are applied: constant translation at 8 pixels per frame, and translation at 12 pixels per frame with perpendicular acceleration of 1.2 pixels per frame². The synthetic time coordinate is 30 Hz. An exposure duration of 0.8 frame intervals is integrated using nine equally spaced sub-exposures in linear RGB.

The source JPEG warped to the exposure midpoint provides the reference image. These sequences are photograph-derived simulations, and their references are image-quality proxies rather than certified blur-free captures. The primary ROI is expanded by 10% and letterboxed to 128×128. Evaluation uses fixed ground-truth ROIs, so restoration metrics are conditional on these regions rather than on detector-selected samples.

### CURE-TSD transfer evaluation

CURE-TSD retains its own 14-category label space, specified in `configs/class_maps/cure14.csv`. Its categories are evaluated independently of the 20-category controlled benchmark. The transfer protocol uses a three-frame exposure proxy from 10 fps source videos, with the center frame serving as the reference. It includes 30 test sources and 2,250 ROIs: 660 from real-source videos and 1,590 from virtual-source videos. These test sources were examined in preceding experiments; transfer findings are therefore also exploratory. Source videos are obtained under the dataset's distribution terms.

## Detector adaptation and causal motion priors

The proposal detector is initialized from the published two-epoch, 20-category checkpoint and adapted for ten additional epochs using 1,280 training and 480 validation frames. Training includes every visible sign belonging to the mapped categories. The earlier checkpoint has limited prior coverage under this controlled degradation protocol; its coverage record is retained for comparison.

Detector training uses 640-pixel inputs, batch size 8, Adam with betas (0.9, 0.9), an initial learning rate of 0.001 and cosine decay. Weight decay, geometric augmentation, color augmentation, mosaic and automatic mixed precision (AMP) are disabled. The random seed is 42, and checkpoint selection uses validation mAP.

Inference uses a confidence threshold of 0.25, NMS IoU threshold of 0.5 and a maximum of eight tracked candidates. The tracker resets at each sequence boundary and processes the 12 frames chronologically with a synthetic interval of 1/30 s. Ground-truth annotations supervise detector fitting and associate tracker outputs with fixed ROIs by IoU; tracker observations are generated from detections on degraded context frames.

Observation-gap conditions withhold detections at zero-based frame indices 7–9 or 7–11. Input images remain available throughout these gaps. Ground-truth annotations do not supply replacement tracking observations.

## Restoration training and model selection

Six restoration fits compare zero guidance and native motion guidance using seeds 42, 43 and 44. All fits share the published static reconstruction initialization and the frozen 20-category recognition head. The final motion-correction projection is initialized to zero in both arms, while the RGB reconstruction head retains its pretrained parameters. The zero-guidance arm sets descriptors and reliability to zero; the guided arm receives causal detector–tracker priors.

Each fit runs for 800 attempted optimization steps with batch size 8, Adam betas (0.9, 0.9), initial learning rate 0.0001, cosine floor 0.000001 and AMP. Both arms use the same objective:

L = L1 + 0.1 L_SSIM + 0.01 L_complex-FFT + 0.1 L_CE,

where cross entropy is computed through the frozen recognition head. Validation occurs at attempted steps 0, 400 and 800. Checkpoints are ranked by validation Top-1, then PSNR, retaining the earliest checkpoint in an exact tie. The selected guided seed-42 checkpoint is at step 400; the remaining five selections are at step 800.

The classification head was trained for five epochs. The three restoration seeds represent fine-tuning replicates with shared pretraining. These budgets define the present study and differ from the earlier manuscript's 100-epoch classification and 150,000-step restoration settings.

AMP skips 15 of the 4,800 attempted updates. Each guided fit completes 797 updates, and each zero-guidance fit completes 798. The selected guided seed-42 checkpoint contains 398 successful updates at attempted step 400. Thus, attempted-batch budgets are matched, with a small difference in successful-update counts. The full accounting is provided in `training_budget.csv` and should be considered when interpreting small between-arm differences.

## Comparisons and statistical analysis

Seed 42 is the primary reporting seed. The pre-specified criterion for a stable incremental guidance benefit requires positive guided-minus-separately-trained-zero Top-1 differences in all three seeds and a strictly positive primary-seed 95% paired bootstrap lower bound. The additional motion-use criterion requires positive native-minus-zero-reliability differences within all three selected guided checkpoints, together with a positive primary-seed lower bound.

Paired intervals use 2,000 bootstrap resamples of source images. Both motion profiles and all frames from a source remain together in each resample. Means and sample standard deviations across the three fine-tuning seeds provide descriptive variation; bootstrap intervals are conditional on the selected weights and frozen primary classifier.

Evaluation includes zero-, three- and five-frame observation gaps. Additional same-checkpoint controls set reliability to zero, set nonzero reliability to one, or remove the velocity descriptor entries. These controls examine sensitivity to the available priors and do not change model selection or the primary criterion. Removing descriptor entries is an inference-time intervention, distinct from retraining a system without a Kalman filter.

CURE transfer uses the unchanged selected seed-42 restorers, the previously fixed CURE detector and three separately trained 14-category classification heads. No restoration-weight tuning is performed on CURE transfer outcomes.

## Results

### Controlled motion restoration and recognition

The controlled test contains 1,440 ROIs from 60 source photographs. The table reports means and sample standard deviations across the three fine-tuning seeds.

| Method | PSNR (dB) | SSIM | Top-1 (%) |
| --- | ---: | ---: | ---: |
| Blurred input | 26.9243 | 0.828575 | 90.625 |
| Separately trained zero guidance | 31.6549 ± 0.0721 | 0.925022 ± 0.000816 | 94.005 ± 0.223 |
| Native motion guidance | 31.4167 ± 0.1958 | 0.922021 ± 0.002734 | 93.912 ± 0.106 |

Both restoration arms improve image quality and recognition relative to blurred input under this controlled protocol. The primary guided model increases Top-1 by 3.4028 percentage points, with a source-bootstrap 95% interval of [0.9705, 6.3212], conditional on the frozen 20-category classifier and selected weights. This classifier also supplies the recognition-supervision loss during training.

Incremental differences between guidance conditions are smaller. For the primary seed, guided-minus-separately-trained-zero Top-1 is −0.0694 percentage points, with an interval of [−0.4861, 0.2778]. Across seeds 42, 43 and 44, the differences are −0.0694, −0.3472 and +0.1389 points. The primary same-checkpoint native-minus-zero-reliability difference is −0.0694 points, with an interval of [−0.2083, 0]. The two pre-specified incremental-guidance criteria are therefore not met at the evaluated budget.

With three- and five-frame observation gaps, primary guided Top-1 remains 94.028%, while the mean gate decreases as reliability falls. This behavior is consistent with reliability-controlled attenuation of the motion branch; the recognition measurements do not establish an additional outage-related benefit.

### Transfer to CURE-TSD

The following results use the unchanged seed-42 restoration checkpoints and the primary independent 14-category classifier. They are single-checkpoint transfer measurements rather than three-restoration-seed averages.

| Domain | Method | PSNR (dB) | Top-1 (%) |
| --- | --- | ---: | ---: |
| Real, 660 ROIs | Input | 18.7274 | 73.636 |
| Real | Zero guidance, seed 42 | 18.5413 | 73.030 |
| Real | Native guidance, seed 42 | 18.5842 | 73.939 |
| Virtual, 1,590 ROIs | Input | 24.6427 | 91.572 |
| Virtual | Zero guidance, seed 42 | 24.1643 | 91.258 |
| Virtual | Native guidance, seed 42 | 24.3393 | 91.006 |

Transfer performance varies by domain and metric. The guided model slightly increases primary-classifier Top-1 on real-source ROIs, while virtual-source Top-1 and PSNR in both domains are lower than input. The secondary classification heads show further variation. These findings indicate that the controlled-benchmark improvements do not directly generalize across the evaluated CURE domains.

Complete results for all classification heads, paired source intervals and per-ROI predictions are available in `experiments/public_reconstruction_v2/RESULTS_ZH.md`, `cure_transfer/results.json`, `cure_transfer/paired_deltas.json` and the prediction archives. The pre-specified decision outcomes are recorded in `VERDICT.json`.

## Discussion and reproducibility

The experiments support restoration and recognition improvements over blurred input on the controlled, photograph-derived benchmark. The matched comparisons do not establish a stable incremental recognition advantage from Kalman-derived guidance at the present training budget. CURE transfer further identifies domain sensitivity that warrants evaluation with additional independent sources and captured blur/reference data.

The repository provides explicit architecture and category mappings, frozen source manifests, validation-selection records, actual optimization budgets, selected checkpoints and measured prediction traces. Regeneration from the frozen source manifest reproduces all 20,160 generated PNGs byte for byte in the measured environment. This check establishes consistency of data preparation; inference and statistical records provide the separate evidence for model performance. Empirical figures are generated from the archived numeric records.

The study does not include matched-budget external baseline training or confirmation on previously unexamined source groups. Its image references are proxies, and ROI-level scores exclude the complete detection–restoration–recognition pipeline. Comparisons with state-of-the-art systems and broader autonomous-driving conclusions require those additional evaluations.
