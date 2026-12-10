# Public reconstruction: manuscript replacement draft

This draft replaces the unavailable original experiment protocol. It describes the executed public reference study, not a recovery of the manuscript's 9.1M network, 120 private videos, or original 20-category labels. Numerical results are inserted from archived machine-readable evaluations in `experiments/public_reconstruction_v2`; unsupported original tables and empirical curves must not be carried into this draft.

## Proposed title and scope

**A reproducible evaluation of reliability-gated motion guidance for traffic-sign ROI restoration.**

We implement a compact image restorer with causal Kalman-derived motion descriptors and study whether guidance provides additional recognition benefit over matched image-only training. Controlled motion sequences permit paired image comparisons; a separate CURE-TSD extension tests transfer to real and virtual video sources. The current evidence supports a bounded restoration study rather than a verified reproduction of the original autonomous-driving performance claims.

## Fully specified model

The restoration network has 848,613 trainable parameters. A 3×3 RGB stem produces 32 channels. Two encoder stages have two NAF-style blocks each, with channel widths 32 and 64; two stride-two downsamplings produce a 128-channel bottleneck at quarter resolution. Four alternating regular/shifted 8×8 window-attention blocks use four heads. The decoder has two blocks at each of 64 and 32 channels and skip connections. The motion descriptor has 16 state/covariance entries; its MLP produces a 32-dimensional embedding. Motion residuals are bounded by reliability and a learned sigmoid gate. The spatial/frequency refinement width is 16. The executable definition is `kg_tsrdeblur/model.py`, and all configuration fields are saved in `configs/public_reconstruction_v2.json`.

At 128×128, counted convolution, linear and QK/AV multiplication cost is 1,783,719,424 MAC. FFT, normalization, elementwise operations, detector and classifier computation are excluded. This count is neither a full pipeline FLOP count nor an inference-time measurement. No 9.1M or RTX A4000 runtime result is claimed.

The motion MLP is16→32→32 with GELU, followed by a32→128 projection. Normalized bottleneck and projected motion concatenate to256 channels; the correction branch is1×1 convolution256→128, GELU,1×1 convolution128→128. Its scalar spatial gate is a256→1 convolution and sigmoid multiplied by reliability. Defaults marked null in the configuration resolve to these explicit widths, not an unknown original architecture.

## Data, mappings and independence

The controlled benchmark uses a local collection with TT100K category codes and its provided image partitions. Its provenance does not establish that these are the official TT100K partitions. The previously frozen training-only 20-category mapping is retained verbatim. Canonical codes and original YOLO indices are recorded in `configs/class_maps/local20_source.csv`; `local20.csv` defines shared static/derived-sequence labels without guessing semantic translations.

We select 160 training, 60 validation and 60 test images, with 8/3/3 primary objects per category. Each image contributes exactly one primary sign and two synthetic trajectories of 12 frames, producing 3,840/1,440/1,440 ROIs. No source identifier or identical source-image byte hash crosses partitions. The source manifest locks image hashes, annotations and partitions. Independence between geographic locations or visually similar photographs is not established. Test source images were used in earlier static experiments: the new motion evaluation is exploratory, although motion model selection and decision rules were committed before new motion-test inference.

Each sequence is generated from a 256×256 context around a selected sign, with primary sign maximum side 64 pixels. Profiles use 8 pixels/frame constant motion or 12 pixels/frame plus perpendicular acceleration of 1.2 pixels/frame². A 30 Hz time coordinate, exposure duration 0.8 frames and nine equally spaced linear-RGB sub-exposures define the forward degradation. They do not constitute captured 30 fps video. The source JPEG at exposure midpoint is a reference proxy, not a certified blur-free image. The primary ROI, enlarged by 10%, is resized to 128×128. Metrics use fixed ground-truth ROIs, not detector-selected samples.

CURE-TSD is evaluated separately with its 14 categories and `configs/class_maps/cure14.csv`. We do not map coarse CURE classes into the 20 fine categories. Public source videos remain governed by their original distribution terms. Their 10 fps three-frame exposure proxy is distinct from the controlled benchmark. The 30-source, 2,250-ROI transfer subset was inspected in preceding work and is explicitly exploratory.

## Training and causal observations

All six restoration fits start from the same published static reconstruction backbone and frozen 20-class recognition head. In both arms the final motion correction projection is zero initialized, leaving the RGB head unchanged. The zero-guidance arm sets reliability and descriptors to zero. The guided arm uses detections on degraded full context frames, causal tracker state and reliability. Ground-truth boxes only supervise detector training and attach tracker predictions to fixed evaluation ROIs by IoU; they never replace detector observations.

The original two-epoch detector supplied almost no usable priors on this benchmark. It is retained as a failed configuration. We train ten additional detector epochs on 1,280 training and 480 validation frames, including every visible mapped sign. Settings are 640 pixels, batch eight, Adam with betas (0.9, 0.9), learning rate 0.001, cosine decay, no weight decay, no geometric/color/mosaic augmentation, no AMP, and seed 42. The checkpoint is selected by validation mAP. Detection threshold 0.25, NMS IoU 0.5 and a maximum of eight candidates are fixed. Trackers reset at sequence boundaries, process all twelve frames chronologically and use actual 1/30 s intervals. Missing-observation conditions suppress frames 7 through 9 or 7 through 11; ground-truth boxes cannot fill those observations.

Restoration arms use seeds 42/43/44, 800 attempted steps each, batch eight, Adam betas (0.9, 0.9), learning rate 0.0001, cosine floor 0.000001 and AMP. Both optimize L1 + 0.1 SSIM loss + 0.01 complex FFT loss + 0.1 frozen-classifier cross entropy. We validate at steps 0, 400 and 800, choose maximum Top-1 then PSNR, and retain the earliest exact tie. Shared pretraining means these are three fine-tuning replicates, not three independently trained complete systems. The classification head was trained for five epochs; this budget is not the original 100-epoch/150,000-step protocol.

## Hypotheses and statistics

The800-step budgets are matched by attempted batches. AMP skips three updates in each guided run and two in each zero-guidance run:4,785 successful updates across4,800 attempts. The selected guided42 checkpoint has398 successful updates at attempted step400; the other selected guided checkpoints have797 and zero checkpoints798. Thus successful-update budgets are not exactly equal. `training_budget.csv` discloses this limitation; small differences must not be attributed uniquely to motion guidance.

Seed 42 is primary. A stable incremental guidance claim requires a positive guided-minus-separately-trained-zero Top-1 difference in all three seeds and a strictly positive primary-seed 95% paired bootstrap lower bound. A motion-use claim additionally requires positive native-minus-zero-reliability effects within all three selected guided checkpoints and a positive primary lower bound. Bootstrap sampling uses 2,000 samples of original source images, keeping both profiles and every frame together. Three-seed sample standard deviations are descriptive; the source interval is conditional on the frozen primary classifier and selected weights.

No-observation-gap, three-frame-gap and five-frame-gap results are reported. Same-checkpoint zero reliability, available-one reliability and removed velocity descriptor controls distinguish model training differences from actual dependence on priors. Secondary controls do not alter selection or the primary criterion. Zeroing descriptor entries is an intervention on an encoded state; it is not equivalent to retraining without a Kalman filter.

The independent CURE transfer uses unchanged selected seed-42 restorers, frozen CURE detector and three independently fitted CURE classification heads. No CURE transfer tuning is performed. This tests restoration transfer; it cannot validate a shared cross-dataset 20-class label space.

## Results and conclusion

On the1,440-ROI controlled test, source grouping is by60 photographs rather than1,440 independent observations. The table reports means and sample standard deviations across the three shared-pretraining fine-tuning seeds.

| Method | PSNR dB | SSIM | Top-1 % |
| --- | ---: | ---: | ---: |
| Blurred input | 26.9243 | 0.828575 | 90.625 |
| Separately trained zero guidance | 31.6549 ± 0.0721 | 0.925022 ± 0.000816 | 94.005 ± 0.223 |
| Native motion guidance | 31.4167 ± 0.1958 | 0.922021 ± 0.002734 | 93.912 ± 0.106 |

The primary guided model improves Top-1 by3.4028 percentage points over input, with source-bootstrap95% interval[0.9705,6.3212], conditional on the frozen20-class teacher and selected weights. Against the separately trained zero-guidance model, its difference is−0.0694 points, interval[−0.4861,0.2778]; the three seed differences are−0.0694,−0.3472,+0.1389 points. Against its own zero-reliability control, the primary difference is−0.0694 points, interval[−0.2083,0]. Neither preregistered incremental-guidance criterion passes. Three- and five-observation gaps leave primary Top-1 at94.028%, while the mean gate decreases. This demonstrates gate response, not a recognition benefit under outages.

Unchanged seed42 restorers transfer to CURE as follows; these are single selected restoration weights evaluated by the primary independent14-class head, not three restoration-seed means.

| Domain | Method | PSNR dB | Top-1 % |
| --- | --- | ---: | ---: |
| Real,660 ROIs | Input | 18.7274 | 73.636 |
| Real | New zero42 | 18.5413 | 73.030 |
| Real | New guided42 | 18.5842 | 73.939 |
| Virtual,1590 ROIs | Input | 24.6427 | 91.572 |
| Virtual | New zero42 | 24.1643 | 91.258 |
| Virtual | New guided42 | 24.3393 | 91.006 |

Both new restoration arms reduce PSNR relative to input on CURE. The small real-domain recognition increase does not establish broad transfer: the virtual-domain primary score decreases and the secondary classifier heads differ. See `experiments/public_reconstruction_v2/RESULTS_ZH.md`, all three heads in `cure_transfer/results.json`, source intervals in `cure_transfer/paired_deltas.json`, per-ROI prediction archives and `VERDICT.json`. The supported conclusion is controlled restoration benefit over blurred input; a stable incremental Kalman recognition advantage remains unproven and is not claimed.

Without matched external baseline training, untouched-source confirmation and real captured blur/sharp supervision, superiority to state-of-the-art methods and general autonomous-driving deployment benefits are not established. Original private-video, original 9.1M-complexity and original numeric superiority assertions are withdrawn from this replacement protocol. Figure curves must be generated from supplied inference records, with any illustrative sequence clearly labelled as such.
