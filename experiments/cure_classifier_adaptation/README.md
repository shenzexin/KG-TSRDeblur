# Matched classifier adaptation diagnostic

This exploratory follow-up asks whether the sharp-only recognition head is sensitive to the degraded image distribution. It does not change or retrain restoration models and does not replace the published primary classifier or manuscript scores. Both test sets had already been inspected before this diagnostic was designed; they are not new untouched confirmation sets.

## Protocol

All six runs start from the same published classifier42 checkpoint. For each adaptation seed42/43/44, compare sharp-only fine-tuning with a Bernoulli(0.5) sharp/blur mixture. Use the existing source-disjoint3093-sample training manifest and796-sample validation manifest. Each run makes147 Adam updates over3 epochs at learning rate0.0001, batch64; identical sample permutations are used within each seed pair. Mixed runs see fewer sharp examples and replace approximately half with existing degraded counterparts. This is matched optimizer budget, not matched exposure per condition.

Select by the macro mean of real/unreal x sharp/blur validation accuracy, including epoch0 and using earliest ties. Freeze all six choices before any test inference. Sharp controls select epochs0/0/2; mixed arms select2/3/2. All three adaptation seeds share initialization and training sources; their SD measures adaptation variability, not full training uncertainty. The plan was saved locally before fitting; it was not externally preregistered.

## Recognition findings

Percent Top-1 below averages all three selected adaptation seeds; ± values are sample SD. R0 and guided restoration remain the frozen seed42 models.

| Real source set | Classifier | Input | R0 | Guided |
| --- | --- | ---: | ---: | ---: |
| Previous real test,450 ROIs/10 sources | Original | 74.89 | 74.67 | 74.44 |
| Previous real test | Sharp control | 74.44 ± 0.77 | 74.00 ± 1.15 | 73.70 ± 1.28 |
| Previous real test | Mixed blur | 78.67 ± 1.74 | 77.26 ± 2.31 | 76.59 ± 1.58 |
| Four-source test,181 ROIs | Original | 75.14 | 75.14 | 72.38 |
| Four-source test | Sharp control | 75.32 ± 0.32 | 75.14 ± 0.00 | 72.56 ± 0.32 |
| Four-source test | Mixed blur | 76.98 ± 1.28 | 75.51 ± 1.39 | 74.40 ± 2.09 |

Mixed adaptation raises mean input recognition by3.78 percentage points on the previous real test and1.84 points on the four-source test. However, paired source-bootstrap95% intervals versus the original head are[-2.09,6.77] and[-2.27,4.56] percentage points. These intervals cross zero; small source counts and exploratory design limit inference. Mean correctness across adaptation seeds is used for these intervals; bootstrap is conditional on selected heads and does not model pretraining uncertainty.

Under the mixed heads, R0/guided still trail unprocessed input. This supports investigating classifier domain sensitivity, but provides no evidence that the current restoration or Kalman guidance improves recognition. Improved classifier scores must not be attributed to deblurring. Reference-image scores, virtual-domain results, all heads and paired restoration deltas are retained in the machine-readable archive.

There is also a clean-reference tradeoff: on the four-source set, mean reference-image recognition falls from83.43% with the original head to81.77% with mixed adaptation; on the previous real set it changes from86.67% to87.41%. Mixed adaptation is therefore not a uniform quality improvement and is not adopted as a new default.

## Reproduction

Use the original archived extension directory (source-disjoint manifests, ROI pixels and classifier42 checkpoint) and the previously reproduced four-source directory. All initialization, manifest and restoration hashes are recorded in plan.json. Outputs must be new directories.

```powershell
python -m tools.run_cure_classifier_adaptation --root runs/cure_extension --fresh runs/cure_fresh_holdout --output runs/cure_classifier_adaptation
python -m tools.summarize_cure_classifier_adaptation --root runs/cure_classifier_adaptation
```

The six selected classifiers are provided under weights/ with SHA256 hashes. Load with kg_tsrdeblur.classifier.load_classifier. They are diagnostic alternatives; existing default weights remain unchanged. Original and mixed heads must be scored on the same pixels when comparing methods. prediction_records.jsonl.gz contains all validation/test predictions; results.json and summary.csv contain aggregate values. No raw dataset media are redistributed.

61 repository regression tests passed in the measured environment. The exact original-head results on both tests agree with archived evaluation; no restoration model was fitted and no test data entered classifier training or selection. This is a GT-ROI synthetic-exposure experiment, not evidence for the private120-video manuscript setting, a new detector result or full paper reproduction.
