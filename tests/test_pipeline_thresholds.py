"""A lower tracker threshold must reach the detector and survive the whole CLI."""

import json
import sys
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from kg_tsrdeblur import pipeline


class IdentityRestorer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))

    def forward(self, x, descriptor, reliability, return_gate=False):
        return x, torch.zeros((len(x), 1))


class OneClass(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = SimpleNamespace(classifier=[SimpleNamespace(out_features=1)])

    def forward(self, x):
        return torch.zeros((len(x), 1))


@pytest.mark.parametrize("custom,expected_candidates", [(False, 0), (True, 1)])
def test_cli_threshold_reaches_detector_and_tracker(
    tmp_path, monkeypatch, custom, expected_candidates
):
    requests = []

    class Detector:
        names = {0: "sign"}

        def predict(self, image, **kwargs):
            requests.append(kwargs)
            keep = kwargs["conf"] <= 0.1
            boxes = SimpleNamespace(
                xyxy=torch.tensor([[2.0, 2.0, 12.0, 12.0]]) if keep else torch.empty(0, 4),
                conf=torch.tensor([0.1]) if keep else torch.empty(0),
            )
            return [SimpleNamespace(boxes=boxes)]

    class Capture:
        def __init__(self, *args):
            self.index = 0

        def isOpened(self):
            return True

        def get(self, key):
            return {1: 10.0, 2: 16.0, 3: 16.0}[key]

        def read(self):
            self.index += 1
            return (
                (True, np.zeros((16, 16, 3), dtype=np.uint8)) if self.index == 1 else (False, None)
            )

        def release(self):
            pass

    class Writer:
        def __init__(self, *args):
            pass

        def isOpened(self):
            return True

        def write(self, image):
            pass

        def release(self):
            pass

    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda _: Detector()))
    monkeypatch.setitem(
        sys.modules,
        "cv2",
        SimpleNamespace(
            VideoCapture=Capture,
            VideoWriter=Writer,
            VideoWriter_fourcc=lambda *args: 0,
            CAP_PROP_FPS=1,
            CAP_PROP_FRAME_WIDTH=2,
            CAP_PROP_FRAME_HEIGHT=3,
            COLOR_BGR2RGB=4,
            COLOR_RGB2BGR=5,
            cvtColor=lambda x, _: x,
        ),
    )
    monkeypatch.setattr(pipeline, "load_restorer", lambda *args: (IdentityRestorer(), {}))
    monkeypatch.setattr(pipeline, "load_classifier", lambda *args: OneClass())
    output = tmp_path / "out.mp4"
    argv = [
        "pipeline",
        "--input",
        "fixture.mp4",
        "--detector",
        "fixture.pt",
        "--restorer",
        "fixture.pt",
        "--classifier",
        "fixture.pt",
        "--output",
        str(output),
        "--device",
        "cpu",
    ]
    if custom:
        cfg = tmp_path / "tracker.json"
        cfg.write_text(json.dumps(dict(min_confidence=0.05, nms_iou=0.4)))
        argv += ["--tracker-config", str(cfg)]
    monkeypatch.setattr(sys, "argv", argv)
    pipeline.main()
    record = json.loads(output.with_suffix(".jsonl").read_text())
    assert len(record["candidates"]) == expected_candidates
    assert requests[0]["conf"] == (0.05 if custom else 0.25)
    assert requests[0]["iou"] == (0.4 if custom else 0.5)
