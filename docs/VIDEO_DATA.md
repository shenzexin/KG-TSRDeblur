# Video data and confirmatory evaluation

Access update: the [challenge-free base collection](../experiments/cure_base_acquisition/README.md) now contains all98 base videos and matching annotations. The [four-source frozen evaluation](../experiments/cure_fresh_holdout/README.md) resolved the previous HTTP403 blocker through an authenticated browser. Archived403 records describe the earlier stage. Preparation scans available files, so adding sources creates a different manifest; reproduce a historical subset using its recorded source inventory. The fresh benchmark wrapper instead copies exactly four hash-locked sources and checks published weight hashes.

The initial local pilot used static images. The later [CURE-TSD extension](CURE_EXTENSION.md) executes video-derived synthetic exposure, detector/classifier training, causal guidance and matched controls. These exploratory results do not establish natural-blur performance or reproduce the manuscript tables.

## Candidate datasets and access

- [CURE-TSD official repository](https://github.com/olivesgatech/CURE-TSD): continuous annotated videos and source-video-level train/test assignments. Its 14 labels differ from the local 20-class TT100K-format mapping. Lens blur and Gaussian blur in its existing challenge definitions are not motion blur.
- [IEEE DataPort CURE-TSD entry](https://ieee-dataport.org/open-access/cure-tsd-challenging-unreal-and-real-environment-traffic-sign-detection): retrieve a documented subset with matching annotations and challenge-free counterparts. The executed extension uses the downloaded subset recorded by source hashes and split inventory; raw videos are not redistributed here.
- [MTSVD official dataset catalogue](https://insaan.iiit.ac.in/datasets/): a candidate for genuine temporal recognition and tracking evidence. Confirm the current release, annotation scope and access terms before use. Do not assume paired sharp references are available.

## Preparation utilities

`tools/import_cure_annotations.py` converts official quadrilaterals into xyxy boxes and zero-based frames/classes. Coordinate origin must be specified explicitly. Check overlays on real frames against the official coordinate diagram before training. Parser tests alone do not validate the real dataset convention.

`tools/cache_paired_video.py` checks FPS, dimensions and complete frame coverage of an aligned pair. It obtains detector observations from degraded frames only. Ground truth is used only for labels and matching. It then invokes the causal tracker/ROI cache, resetting state for each sequence. Equal FPS and frame counts do not establish geometric alignment; inspect that separately.

The detector's class names must exactly match the target dataset mapping. A local 20-class checkpoint must not be applied as a 14-class CURE-TSD model. Train appropriate detector and classifier heads. All corruptions of a source video share `source_id`/`group_id`; they must remain in the same partition. Select validation sources from the official training sources before any model selection.

## Separate experimental questions

1. **Controlled motion blur on continuous real footage:** freeze an exposure-integration and alignment protocol, keep the exposure-midpoint reference, and record severity independently of predictions. Evaluate PSNR/SSIM and recognition on held-out source videos.
2. **Existing CURE-TSD lens/Gaussian blur:** evaluate the named disturbance; do not relabel it as natural motion blur.
3. **Naturally blurred video without paired references:** report detection/recognition and qualitative restoration. Do not derive PSNR against another blurred frame or an unaligned neighboring frame.

Use identical detector checkpoints, candidate boxes, labels and splits for comparisons. Report ROI metrics separately from complete-pipeline recall, including missed detections. Required controls include same-checkpoint zero reliability, a separately retrained image-only variant, fixed reliability, no spectral refinement and no recognition loss. Evaluate observation gaps only after track confirmation and run multiple seeds before making stability claims.

The previously inspected local pilot test set is exploratory. A later confirmatory claim needs a genuinely untouched split; continued validation tuning does not turn an inspected test set into a new independent benchmark. Headline scores across different datasets, class maps or degradation definitions are not interchangeable.

## Multi-video restoration pilot

`RUN_CURE_PILOT.ps1 -Python <python.exe> -VideoRoot <CURE-TSD-directory>` prepares the currently available challenge-free videos with matching annotations, then runs a fixed 3,000-step restoration fine-tune from `weights/reconstruction.pt`. The official text files contain an underscore-delimited header and rows; the importer accepts this format. Top-left coordinates were verified against overlays from both real and virtual sequences in the downloaded subset.

`tools/prepare_cure_motion_rois.py` uses center-frame ground-truth sign boxes, with 10% expansion. The same box crops frames t-1, t and t+1, each letterboxed to 128 pixels; their linear-light average is the input and the center crop is the reference. At 10 fps this is a coarse synthetic exposure proxy that can produce ghosting. References are not certified blur-free. This does not reproduce high-frame-rate exposure acquisition or natural motion-blur ground truth.

The script preserves official test sources and reserves fixed validation sources from the official training partition. It checks source separation, fully decodes each included video, and records source/annotation hashes. A separate-process, single-thread decode audit excludes videos with decoder warnings or an incomplete frame count before fitting. Missing annotations are excluded; sources with no eligible annotated crops contribute no samples. The initialization and every 500-step validation candidate compete by validation PSNR. Test evaluation occurs after selection and is reported separately for real and virtual footage. `restorer.pt`, complete training state, metrics, selection and negative outcomes are retained in the output directory.

This experiment has zero motion reliability, uses ground-truth ROIs, and does not train a CURE-TSD detector or classifier. It can assess restoration under the stated synthetic protocol; it cannot establish end-to-end detection, recognition gains, Kalman-guidance gains or the manuscript's full conclusions. `tools/preview_cure_pilot.py` selects the first ROI from each of the first three available test sources per domain for reproducible visual inspection.
