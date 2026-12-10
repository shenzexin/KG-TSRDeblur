import argparse
import json
import random
import sys
from dataclasses import asdict

import numpy as np
import pytest
import torch
from PIL import Image

from kg_tsrdeblur.model import ModelConfig, KGTSRDeblur
from kg_tsrdeblur.tracking import TrackerConfig, MultiObjectTracker
from kg_tsrdeblur.training_state import (
    ConsumedBatchSampler,
    capture_rng,
    restore_rng,
    training_signature,
    validate_resume,
)


def test_sampler_resume_after_prefetch():
    sampler = ConsumedBatchSampler(9, 2, 42)
    prefetched = list(iter(sampler))
    sampler.advance(2)
    resumed = ConsumedBatchSampler(9, 2, 999)
    resumed.load_state_dict(sampler.state_dict())
    assert list(iter(resumed)) == prefetched[1:]
    for batch in list(iter(resumed)):
        resumed.advance(len(batch))
    for batch in prefetched[1:]:
        sampler.advance(len(batch))
    assert list(iter(resumed)) == list(iter(sampler))


def test_rng_roundtrip_is_weights_only_loadable(tmp_path):
    path = tmp_path / "rng.pt"
    torch.save(capture_rng(), path)
    expected = (random.random(), np.random.rand(), torch.rand(3))
    restore_rng(torch.load(path, weights_only=True))
    assert expected[0] == random.random()
    assert expected[1] == np.random.rand()
    assert torch.equal(expected[2], torch.rand(3))


def test_failed_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch):
    from kg_tsrdeblur.utils import save_restorer

    model = KGTSRDeblur(ModelConfig(width=4, transformer_blocks=0))
    opt = torch.optim.Adam(model.parameters())
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 2)
    path = tmp_path / "latest.pt"
    path.write_bytes(b"last complete checkpoint")

    def broken_save(payload, temporary):
        temporary.write_bytes(b"incomplete new data")
        raise OSError("simulated write failure")

    monkeypatch.setattr(torch, "save", broken_save)
    with pytest.raises(OSError, match="simulated"):
        save_restorer(path, model, opt, sched, 1, argparse.Namespace(stage="init"))
    assert path.read_bytes() == b"last complete checkpoint"
    assert list(tmp_path.glob("*.tmp")) == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"heads": 0},
        {"width": -1},
        {"window": 0},
        {"encoder_depths": [-1, 2]},
        {"transformer_blocks": -1},
        {"bottleneck_width": 7},
    ],
)
def test_invalid_model_config_rejected(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"measurement_std": 0},
        {"alpha": -1},
        {"gamma": float("nan")},
        {"min_confidence": 1.1},
        {"max_missing": -1},
        {"confirm_hits": 0},
    ],
)
def test_invalid_tracker_config_rejected(kwargs):
    with pytest.raises(ValueError):
        TrackerConfig(**kwargs)


def test_tracker_rejects_nonfinite_frame_geometry():
    with pytest.raises(ValueError):
        MultiObjectTracker().step([], (float("nan"), 100))


def test_default_reference_not_parameter_fitted():
    assert ModelConfig.default_architecture() == ModelConfig()
    assert sum(p.numel() for p in KGTSRDeblur().parameters()) == 848613


def test_zero_mode_cache_keys_ignore_only_metadata(tmp_path):
    from tools.run_cure_identity_joint import zero_mode_model_fingerprint

    cfg = ModelConfig(width=4, transformer_blocks=0)
    model = KGTSRDeblur(cfg)
    a, b = tmp_path / "a.pt", tmp_path / "b.pt"
    payload = dict(model_config=asdict(cfg), model=model.state_dict(), epoch=0)
    torch.save(payload, a)
    payload["epoch"] = 500
    torch.save(payload, b)
    assert a.read_bytes() != b.read_bytes()
    assert zero_mode_model_fingerprint(a) == zero_mode_model_fingerprint(b)
    payload["model"]["head.bias"] = payload["model"]["head.bias"] + 1
    torch.save(payload, b)
    assert zero_mode_model_fingerprint(a) != zero_mode_model_fingerprint(b)


def test_pipeline_rejects_ambiguous_controls_and_invalid_budget():
    from kg_tsrdeblur.pipeline import PerceptionPipeline

    model = KGTSRDeblur(ModelConfig(width=4, transformer_blocks=0))
    with pytest.raises(ValueError, match="positive integer"):
        PerceptionPipeline(model, max_rois=-1)
    with pytest.raises(ValueError, match="mutually exclusive"):
        PerceptionPipeline(model, fixed_reliability=True, zero_reliability=True)
    model.inference_zero_reliability = True
    with pytest.raises(ValueError, match="checkpoint policy"):
        PerceptionPipeline(model, fixed_reliability=True)


def fixture_manifests(root):
    result = []
    for split, count in [("train", 5), ("val", 2)]:
        rows = []
        for i in range(count):
            name = f"{split}_{i}.png"
            pixels = np.random.default_rng(i if split == "train" else i + 100).integers(
                0, 256, (12, 12, 3), dtype=np.uint8
            )
            Image.fromarray(pixels).save(root / name)
            rows.append(
                dict(
                    blur=name,
                    sharp=name,
                    label=0,
                    source_id=f"{split}_{i}",
                    domain="real" if i % 2 == 0 else "unreal",
                )
            )
        path = root / (split + ".jsonl")
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        result.append(path)
    return result


def test_signature_detects_image_edits(tmp_path):
    train, val = fixture_manifests(tmp_path)
    before = training_signature(train, val)
    Image.new("RGB", (12, 12), "red").save(tmp_path / "train_0.png")
    assert before != training_signature(train, val)


def test_signature_rejects_renamed_duplicate_images(tmp_path):
    train, val = fixture_manifests(tmp_path)
    (tmp_path / "val_0.png").write_bytes((tmp_path / "train_0.png").read_bytes())
    with pytest.raises(ValueError, match="image-content leakage"):
        training_signature(train, val)


def test_signature_rejects_reencoded_duplicate_pixels(tmp_path):
    train, val = fixture_manifests(tmp_path)
    with Image.open(tmp_path / "train_0.png") as image:
        image.save(tmp_path / "val_0.png", compress_level=0)
    assert (tmp_path / "train_0.png").read_bytes() != (tmp_path / "val_0.png").read_bytes()
    with pytest.raises(ValueError, match="decoded RGB pixels"):
        training_signature(train, val)


def test_resume_rejects_changed_loss_or_classifier(tmp_path):
    fields = [
        "stage",
        "steps",
        "batch_size",
        "seed",
        "amp",
        "no_recognition_loss",
        "clamp_recognition_input",
        "learning_rate",
        "workers",
        "validate_every",
        "early_stop_patience",
        "minimum_improvement",
        "single_video_smoke",
        "device",
    ]
    args = argparse.Namespace(**{f: 0 for f in fields})
    old = vars(args).copy()
    args.no_recognition_loss = True
    with pytest.raises(ValueError, match="no_recognition_loss"):
        validate_resume(old, args, {}, {})
    args.no_recognition_loss = 0
    with pytest.raises(ValueError, match="classifier bytes changed"):
        validate_resume(old, args, {"classifier": "old"}, {"classifier": "new"})


@pytest.mark.parametrize("damage", ["ahead_log", "missing_best", "wrong_best"])
def test_resume_rejects_incomplete_run_transaction(tmp_path, damage):
    from kg_tsrdeblur.training_state import validate_resume_folder

    path = tmp_path / "latest.pt"
    checkpoint = dict(step=2, best_psnr=30.0)
    log = tmp_path / "validation.jsonl"
    log.write_text(
        json.dumps(dict(step=0, psnr=29.0)) + "\n" + json.dumps(dict(step=2, psnr=30.0)) + "\n"
    )
    torch.save(checkpoint, tmp_path / "best_psnr.pt")
    validate_resume_folder(path, checkpoint)
    if damage == "ahead_log":
        with log.open("a") as f:
            f.write(json.dumps(dict(step=4, psnr=31.0)) + "\n")
    elif damage == "missing_best":
        (tmp_path / "best_psnr.pt").unlink()
    else:
        torch.save(dict(step=2, best_psnr=31.0), tmp_path / "best_psnr.pt")
    with pytest.raises(ValueError, match="Resume"):
        validate_resume_folder(path, checkpoint)


@pytest.mark.parametrize("balance", [False, True])
def test_actual_training_resume_matches_uninterrupted(tmp_path, monkeypatch, balance):
    from kg_tsrdeblur.train import main

    train, val = fixture_manifests(tmp_path)
    cfg = ModelConfig(
        width=4,
        encoder_depths=(0, 0),
        decoder_depths=(0, 0),
        transformer_blocks=0,
        refinement_channels=2,
    )
    config = tmp_path / "config.json"
    config.write_text(json.dumps(asdict(cfg)))
    base = [
        "train",
        "--manifest",
        str(train),
        "--val-manifest",
        str(val),
        "--config",
        str(config),
        "--steps",
        "6",
        "--batch-size",
        "2",
        "--validate-every",
        "2",
        "--device",
        "cpu",
    ]
    if balance:
        base.append("--balance-domains")
    full, part = tmp_path / "full", tmp_path / "part"
    monkeypatch.setattr(sys, "argv", base + ["--output", str(full)])
    main()
    monkeypatch.setattr(sys, "argv", base + ["--output", str(part), "--stop-after-step", "2"])
    main()
    interrupted = torch.load(part / "latest.pt", weights_only=True)
    assert interrupted["step"] == 2 and interrupted["runtime_state"]["sampler"]["cursor"] == 4
    monkeypatch.setattr(sys, "argv", base + ["--resume", str(part / "latest.pt")])
    main()
    a, b = [torch.load(p / "latest.pt", weights_only=True) for p in [full, part]]
    assert a["step"] == b["step"] == 6
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert a["scheduler"] == b["scheduler"]
    assert a["best_psnr"] == b["best_psnr"]
    assert (full / "validation.jsonl").read_text() == (part / "validation.jsonl").read_text()


def test_nonfinite_gradient_does_not_overwrite_initial_checkpoint(tmp_path, monkeypatch):
    import kg_tsrdeblur.train as trainer

    train, val = fixture_manifests(tmp_path)
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            asdict(
                ModelConfig(
                    width=4,
                    encoder_depths=(0, 0),
                    decoder_depths=(0, 0),
                    transformer_blocks=0,
                    refinement_channels=2,
                )
            )
        )
    )

    class BadDerivative(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.save_for_backward(x)
            return x.sum() * 0 + 1

        @staticmethod
        def backward(ctx, grad):
            return torch.full_like(ctx.saved_tensors[0], float("nan"))

    monkeypatch.setattr(
        trainer, "restoration_loss", lambda pred, *args, **kwargs: (BadDerivative.apply(pred), {})
    )
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--manifest",
            str(train),
            "--val-manifest",
            str(val),
            "--config",
            str(config),
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--validate-every",
            "1",
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
    )
    with pytest.raises(RuntimeError, match="non-finite"):
        trainer.main()
    saved = torch.load(output / "latest.pt", weights_only=True)
    assert saved["step"] == 0
    assert all(torch.isfinite(v).all() for v in saved["model"].values())


def test_new_training_does_not_inherit_deployment_zero_policy(tmp_path, monkeypatch):
    from kg_tsrdeblur.train import main

    train, val = fixture_manifests(tmp_path)
    for path in [train, val]:
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        for row in rows:
            row.update(
                reliability=0.8, descriptor=[0.1] * 16, sequence_id=row["source_id"] + "_seq"
            )
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    cfg = ModelConfig(
        width=4,
        encoder_depths=(0, 0),
        decoder_depths=(0, 0),
        transformer_blocks=0,
        refinement_channels=2,
    )
    model = KGTSRDeblur(cfg)
    initial = tmp_path / "inference.pt"
    torch.save(
        dict(
            kind="restorer",
            model_config=asdict(cfg),
            model=model.state_dict(),
            inference_policy=dict(zero_reliability=True),
        ),
        initial,
    )
    output = tmp_path / "output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--manifest",
            str(train),
            "--val-manifest",
            str(val),
            "--init-checkpoint",
            str(initial),
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--validate-every",
            "1",
            "--device",
            "cpu",
            "--output",
            str(output),
        ],
    )
    main()
    final = torch.load(output / "latest.pt", weights_only=True)
    assert final["runtime_state"]["training_zero_reliability"] is False
    assert not torch.equal(
        final["model"]["motion.encoder.0.weight"], model.state_dict()["motion.encoder.0.weight"]
    )
