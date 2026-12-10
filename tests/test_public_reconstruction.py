import json
from dataclasses import asdict
import numpy as np
import torch
import pytest
from kg_tsrdeblur.model import KGTSRDeblur, ModelConfig
from tools.evaluate_public_motion20 import aggregate, cluster_deltas
from tools.run_public_motion20 import source_fingerprint


def row(source, profile, label, prediction, psnr=20.0):
    return dict(
        source_id=source,
        sequence_id=source + "_" + str(profile),
        frame_index=0,
        profile=profile,
        label=label,
        prediction=prediction,
        psnr=psnr,
        ssim=0.8,
    )


def test_twenty_class_metrics_keep_last_class_and_undefined_classes():
    result = aggregate([row("a", 0, 19, 19), row("b", 1, 0, 1)])
    assert len(result["all"]["confusion"]) == 20
    assert result["all"]["confusion"][19][19] == 1
    assert result["all"]["top1"] == 0.5
    assert result["profile0"]["top1"] == 1.0
    assert result["all"]["macro_f1"] == 0.05


def test_cluster_interval_resamples_sources_not_frames():
    baseline = [row("a", 0, 0, 1), row("a", 1, 0, 1), row("b", 0, 1, 0), row("b", 1, 1, 0)]
    restored = [dict(r, prediction=r["label"], psnr=21.0) for r in baseline]
    result = cluster_deltas(restored, baseline)
    assert result["top1_fraction"]["source_bootstrap95"] == [1.0, 1.0]
    assert result["psnr_db"]["delta"] == 1.0


def test_paired_intervals_reject_label_changes():
    baseline = [row("a", 0, 0, 1)]
    with pytest.raises(ValueError, match="identities"):
        cluster_deltas([dict(baseline[0], label=1)], baseline)


def test_source_fingerprint_is_relocatable_but_binds_labels(tmp_path):
    path = tmp_path / "sources.json"
    rows = [
        dict(
            source_id="1",
            image="old/train/1.jpg",
            annotation=dict(label=0, box=[1, 2, 10, 12]),
            split="train",
            source_sha256="abc",
        )
    ]
    path.write_text(json.dumps(rows))
    before = source_fingerprint(path)
    rows[0]["image"] = "new/train/1.jpg"
    path.write_text(json.dumps(rows))
    assert source_fingerprint(path) == before
    rows[0]["annotation"]["label"] = 1
    path.write_text(json.dumps(rows))
    assert source_fingerprint(path) != before


def test_zero_motion_correction_starts_equal_and_can_learn():
    torch.manual_seed(42)
    model = KGTSRDeblur(
        ModelConfig(
            width=4,
            encoder_depths=(0, 0),
            decoder_depths=(0, 0),
            transformer_blocks=0,
            refinement_channels=2,
        )
    )
    torch.nn.init.zeros_(model.motion.correction[-1].weight)
    torch.nn.init.zeros_(model.motion.correction[-1].bias)
    x = torch.rand(2, 3, 16, 16)
    descriptor = torch.randn(2, 16)
    reliability = torch.ones(2) * 0.8
    with torch.no_grad():
        assert torch.equal(model(x, descriptor, reliability), model(x, descriptor, torch.zeros(2)))
    initial = model.motion.encoder[0].weight.detach().clone()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for step in range(2):
        optimizer.zero_grad()
        loss = (model(x, descriptor, reliability) - x * 0.5).square().mean()
        loss.backward()
        optimizer.step()
    assert not torch.equal(initial, model.motion.encoder[0].weight)


def test_detector_projection_cannot_relabel_test_frame_as_training(tmp_path, monkeypatch):
    from tools.prepare_motion20_detector import main

    data = tmp_path / "data"
    data.mkdir()
    frame = dict(
        image="test/example.png", split="test", source_id="a", sequence_id="a0", frame_index=0
    )
    (data / "frames.jsonl").write_text(json.dumps(frame) + "\n")
    manifest = tmp_path / "projection.jsonl"
    manifest.write_text(json.dumps(dict(frame, split="train", labels=["0 0.5 0.5 0.2 0.2"])) + "\n")
    monkeypatch.setattr(
        "sys.argv",
        [
            "prepare",
            "--data",
            str(data),
            "--projection-manifest",
            str(manifest),
            "--output",
            str(tmp_path / "out"),
        ],
    )
    with pytest.raises(ValueError, match="registry"):
        main()
