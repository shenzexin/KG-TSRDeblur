import pytest
from tools.evaluate_cure_pipeline import paired_source_f1_bootstrap


def test_single_domain_bootstrap_has_no_fictitious_unreal_result():
    counts = {
        "baseline": {"01_05": [1, 0, 1], "01_06": [1, 0, 1]},
        "improved": {"01_05": [2, 0, 0], "01_06": [2, 0, 0]},
    }
    result = paired_source_f1_bootstrap(
        counts, {"comparison": ("improved", "baseline")}, ["01_05", "01_06"]
    )
    assert set(result) == {"real"}
    assert result["real"]["comparison"]["delta"] == pytest.approx(1 / 3)
    assert result["real"]["comparison"]["cluster_95_ci"] == pytest.approx([1 / 3, 1 / 3])


def test_empty_source_bootstrap_rejects_missing_evidence():
    with pytest.raises(ValueError, match="source"):
        paired_source_f1_bootstrap({}, {}, [])
