# CURE-TSD exploratory extension

The extension evaluates source-disjoint synthetic exposure on the downloaded CURE-TSD subset. The first pilot test was already inspected; this is **exploratory**, not an untouched confirmatory benchmark or a reproduction of the manuscript tables. The model remains the compact local implementation, not the manuscript architecture.

The [fixed plan](../experiments/cure_extension/plan.json) records budgets, seeds, validation-only selection, observation gaps and inference diagnostics. The plan was recorded in commit `93c6ad3b56ff4ea30472749069d0b753e213bdb7` before the new extension test evaluation. Initial static and single-video tests had already occurred. Do not describe this as a prospective confirmation of the original paper.

## Data and scope

Obtain [CURE-TSD](https://github.com/olivesgatech/CURE-TSD) challenge-free source videos and matching underscore-delimited annotation files. Citation and access information are provided by the dataset authors. The preparation tool audits full decoding and excludes warnings/incomplete videos; it does not download the full archive. For this run, training source `02_40` was excluded due to H.264 errors. Missing labels and sources without eligible sign boxes are recorded.

The ROI input averages frames t-1/t/t+1 in linear light, after cropping the same center-frame GT box and letterboxing to 128 pixels. The center crop is the reference proxy. At 10 fps this can produce ghosting and is not a calibrated high-frame-rate exposure or certified natural blur/sharp pair. GT ROI metrics do not measure missed detections.

A separate full-frame degraded sequence at 640x486/JPEG95 supplies detector observations. The 14-class detector is trained only on training-source degraded frames and selected on validation mAP. The tracker consumes every frame, resets at each source, and never reads GT geometry to estimate state. GT is used only to match a detector-derived prior to a fixed ROI. Observation outages drop two or five recurring consecutive detections while still updating the tracker every frame.

## Executable workflow

Use Python 3.12 and the GPU environment in `SETUP_GPU.ps1`. For the measured dependency versions, see [environment](../experiments/cure_extension/environment.json) and [requirements](../experiments/cure_extension/requirements.txt). Install `.[dev,video,comparison]` for testing, video data and the optional official Restormer transfer reference.

First run `RUN_CURE_PILOT.ps1` to prepare source-disjoint ROI manifests and the seed42 restoration initialization. Then run, from the repository root:

```powershell
./RUN_CURE_PILOT.ps1 -Python python -VideoRoot D:/CURE-TSD
./RUN_CURE_EXTENSION.ps1 -Python python -VideoRoot D:/CURE-TSD -PairData runs/cure_motion_pilot/data -RoiInitialization runs/cure_motion_pilot/experiment/restorer.pt -CocoInitialization yolov8n-coco.pt -OutputRoot runs/cure_extension
```

Supply the COCO YOLOv8n initialization checkpoint explicitly. The original 20-class local detector/classifier must not be reused as the 14-class CURE model. A geometry inventory needs native `width`/`height` and a `video` or `name` field; current preparation writes these fields. Output directories and completed-stage markers preserve prior runs rather than silently mixing validation histories.

The workflow trains three classifier seeds, repeats two additional restoration fine-tuning seeds, adapts a spectral-branch removal, runs matched recognition-loss/control refinements, trains the 14-class detector, caches causal observations, and runs matched guided/zero-guidance training. Selection freezes on validation before new test metrics are read. Velocity/uncertainty removal and fixed-reliability tests are same-checkpoint **inference sensitivity diagnostics**, not independently retrained component ablations. All fine-tuning seeds share the static pretraining checkpoint; they are not independent complete pretraining runs.

Restormer uses [the author's official GoPro release](https://github.com/swz30/Restormer/releases/tag/v1.0) with a pinned source commit, license and SHA256. It is a zero-shot transfer reference with different training data and capacity, not a matched-training superiority comparison.

The candidate-level evaluation samples every tenth test frame while updating temporal state every frame. Restoration arms share the same top-eight candidates, and retain all unmatched GT and false candidates. It reports explicit 101-point AP50/AP50:95 and P/R/F1 at score 0.25; it does not claim full equivalence to COCO area/ignore/maxDet conventions. Native detector results have different candidates and must not be attributed solely to restoration.

Final metrics, per-ROI records, source bootstrap comparisons, seed summaries and compact inference weights are packaged under the experiment output. Positive, null and negative results are all retained. Bootstrap intervals describe conditional source sampling, not training-seed uncertainty. Complete original-architecture, natural-blur and matched-training baseline evidence remains outside this protocol.
