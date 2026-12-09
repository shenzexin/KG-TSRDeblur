# Measured exploratory CURE-TSD extension

See [protocol](../../docs/CURE_EXTENSION.md), [Chinese measured report](RESULTS_ZH.txt), [ROI table](roi_results.csv) and [inference weights](../../weights/cure_tsd/WEIGHTS.json).

`roi_results.json` retains confusion matrices and source bootstrap intervals; `per_roi_predictions.jsonl.gz` records every method/sample. `per_candidate_predictions.jsonl` includes all candidate predictions and the `ground_truth` records, including missed signs. `selection.json` freezes validation choices and includes initialization fallback. Paths in selection/method metadata refer to the archived measured run; use the portable workflow to regenerate a new run.

`roi_manifest.jsonl` records source splits and ROI geometry without redistributing pixels. `guidance_manifest.jsonl.gz` records every matched detector/tracker prior, including zero reliability, keyed by source/frame/image basename; filenames alone are not globally unique. Source video and annotation hashes are in `source_inventory.json`. Raw videos must be obtained from [CURE-TSD authors](https://github.com/olivesgatech/CURE-TSD) under their access terms. Qualitative crops here are a small attributed evaluation illustration; they are not covered by this repository's software MIT license.

The official Restormer GoPro reference has a different training domain/capacity; see provenance and the download helper. It is not redistributed here. Timing uses the first lexical test source with very few candidates and excludes video I/O. All findings are exploratory; negative recognition/guidance effects remain unresolved.
