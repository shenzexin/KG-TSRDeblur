# CURE-TSD inference checkpoints (14 classes)

These measured compact-model weights are separate from the root 20-class static experiment. Check `WEIGHTS.json` for hashes and selection status. Use `PREDICT_CURE_VIDEO.ps1`, which checks detector/classifier class order.

`restorer.pt`: validation-selected guided arm. `restorer_r0.pt`: seed42 zero-guidance arm. `restorer_guided_zero.pt`: identical guided tensors with zero-reliability policy. `restorer_r0_retrained.pt`: matched independent zero-guidance training. The other restoration files cover seeds43/44, spectral-branch removal and recognition workflows.

`restorer_recognition.pt` retained its initialization after validation; it does not demonstrate a trained CE gain. The two `*_unselected_endpoint.pt` files contain actual 1,500-step recognition/control endpoints for audit, with no selected test row claimed. Classifier files contain three seeds (42 primary); detector is the 10-epoch validation-selected YOLOv8n.

See the [measured report](../../experiments/cure_extension/RESULTS_ZH.txt). Synthetic exposure, compact architecture and inspected test subset do not reproduce manuscript results. Third-party Ultralytics and dataset terms remain applicable; the repository MIT license does not replace them.
