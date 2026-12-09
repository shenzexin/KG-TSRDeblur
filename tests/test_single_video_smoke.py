import json
import pytest
from kg_tsrdeblur.utils import ensure_single_video_smoke_split, ensure_split_disjoint


def test_explicit_temporal_pilot_preserves_source(tmp_path):
    def write(name, center, source="video1"):
        p = tmp_path / name
        p.write_text(
            json.dumps(
                dict(
                    source_id=source,
                    experiment_scope="single_video_smoke",
                    exposure_frames=[center - 1, center, center + 1],
                    blur=f"{center}b.png",
                    sharp=f"{center}s.png",
                )
            )
        )
        return p

    train, val = write("train.jsonl", 10), write("val.jsonl", 200)
    ensure_single_video_smoke_split(train, val)
    with pytest.raises(ValueError, match="leakage"):
        ensure_split_disjoint(train, val)
    with pytest.raises(ValueError, match="overlap"):
        ensure_single_video_smoke_split(train, write("val.jsonl", 11))
    with pytest.raises(ValueError, match="source ID"):
        ensure_single_video_smoke_split(train, write("val.jsonl", 200, "video2"))
