import pytest
from tools.cure_detection_metrics import detection_metrics


def test_perfect_candidate_has_perfect_ap():
    g = [dict(frame_key="v:0", box=[0, 0, 10, 10], label=0)]
    p = [dict(g[0], score=0.9)]
    m = detection_metrics(p, g, classes=2)
    assert m["ap50_95"] == pytest.approx(1)
    assert m["recall_at_025"] == 1


def test_false_positive_before_true_positive_reduces_ap():
    g = [dict(frame_key="v:0", box=[0, 0, 10, 10], label=0)]
    p = [dict(frame_key="v:1", box=[0, 0, 10, 10], label=0, score=0.95), dict(g[0], score=0.9)]
    m = detection_metrics(p, g, classes=1)
    assert m["ap50"] == pytest.approx(0.5)
    assert m["fp"] == 1 and m["fn"] == 0


def test_missed_frame_and_wrong_class_are_not_dropped():
    g = [
        dict(frame_key="v:0", box=[0, 0, 10, 10], label=0),
        dict(frame_key="v:1", box=[0, 0, 10, 10], label=1),
    ]
    p = [dict(frame_key="v:0", box=[0, 0, 10, 10], label=1, score=0.9)]
    m = detection_metrics(p, g, classes=2)
    assert m["ap50"] == 0 and m["fn"] == 2 and m["fp"] == 1


def test_predictions_of_a_class_without_gt_still_count_as_false_positives():
    g = [dict(frame_key="v:0", box=[0, 0, 10, 10], label=0)]
    p = [dict(frame_key="v:0", box=[0, 0, 10, 10], label=1, score=0.9)]
    m = detection_metrics(p, g, classes=2)
    assert m["fp"] == 1 and m["fn"] == 1 and m["ap50"] == 0
