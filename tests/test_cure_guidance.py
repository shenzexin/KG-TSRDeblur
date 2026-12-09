import numpy as np
from tools.cache_cure_guidance import attach_prior


def test_gt_only_matches_detector_prior_and_does_not_replace_it():
    candidate = dict(
        box=[10, 10, 30, 30],
        descriptor=np.arange(16, dtype=np.float32),
        reliability=0.4,
        track_id=7,
    )
    matched = attach_prior([candidate], [11, 11, 29, 29])
    assert matched["descriptor"] == list(range(16))
    assert matched["reliability"] == 0.4
    assert matched["matched_track_id"] == 7
    unmatched = attach_prior([candidate], [100, 100, 120, 120])
    assert unmatched["reliability"] == 0 and unmatched["descriptor"] == [0.0] * 16
    assert attach_prior([], [10, 10, 30, 30])["reliability"] == 0
