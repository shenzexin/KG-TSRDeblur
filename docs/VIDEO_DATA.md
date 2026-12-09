# Video data and confirmatory evaluation

The local pilot uses static images. It cannot validate temporal reliability, observation-gap robustness, or a Kalman-guidance contribution. No real-video performance is claimed by the added preparation utilities.

## Candidate datasets and access

- [CURE-TSD official repository](https://github.com/olivesgatech/CURE-TSD): continuous annotated videos and source-video-level train/test assignments. Its 14 labels differ from the local 20-class TT100K-format mapping. Lens blur and Gaussian blur in its existing challenge definitions are not motion blur.
- [IEEE DataPort CURE-TSD entry](https://ieee-dataport.org/open-access/cure-tsd-challenging-unreal-and-real-environment-traffic-sign-detection): the public entry lists a 233.61GB dataset and requires login for data-file access. Retrieve a documented subset after authenticating, with its matching annotations and challenge-free counterparts; the complete archive is unnecessary for an initial integration check. Dataset access was not available to the execution environment during the pilot.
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
