"""Serializable consumed-batch state and strict same-experiment resume contracts."""

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image


class ConsumedBatchSampler:
    """Prefetch may request indices, but only the training loop advances the cursor."""

    def __init__(self, size, batch_size, seed, weights=None):
        self.size, self.batch_size = size, batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.order = torch.empty(0, dtype=torch.int64)
        self.cursor = 0
        self.weights = (
            torch.as_tensor(weights, dtype=torch.float64).clone() if weights is not None else None
        )
        if self.weights is not None and (
            self.weights.shape != (size,)
            or not torch.isfinite(self.weights).all()
            or (self.weights <= 0).any()
        ):
            raise ValueError("Sampling weights must be finite positive values, one per sample")

    def __iter__(self):
        if self.cursor >= len(self.order):
            self.order = (
                torch.randperm(self.size, generator=self.generator)
                if self.weights is None
                else torch.multinomial(
                    self.weights, self.size, replacement=True, generator=self.generator
                )
            )
            self.cursor = 0
        for start in range(self.cursor, self.size, self.batch_size):
            yield self.order[start : start + self.batch_size].tolist()

    def __len__(self):
        return (self.size + self.batch_size - 1) // self.batch_size

    def advance(self, consumed):
        if consumed <= 0 or self.cursor + consumed > self.size:
            raise ValueError("Invalid consumed sample count")
        self.cursor += consumed

    def state_dict(self):
        return dict(
            size=self.size,
            batch_size=self.batch_size,
            order=self.order.clone(),
            cursor=self.cursor,
            generator=self.generator.get_state(),
            weights=self.weights,
        )

    def load_state_dict(self, state):
        if (state["size"], state["batch_size"]) != (self.size, self.batch_size):
            raise ValueError("Resume sampler size or batch size changed")
        order = state["order"].cpu()
        if len(order) not in (0, self.size) or not 0 <= state["cursor"] <= len(order):
            raise ValueError("Invalid saved sampler cursor/order")
        saved_weights = state.get("weights")
        if (saved_weights is None) != (self.weights is None) or (
            self.weights is not None and not torch.equal(saved_weights.cpu(), self.weights)
        ):
            raise ValueError("Resume sampling weights changed")
        if len(order) and ((order < 0).any() or (order >= self.size).any()):
            raise ValueError("Invalid saved sample indices")
        if (
            self.weights is None
            and len(order)
            and not torch.equal(order.sort().values, torch.arange(self.size))
        ):
            raise ValueError("Invalid saved sample permutation")
        self.order, self.cursor = order.clone(), state["cursor"]
        self.generator.set_state(state["generator"].cpu())


def capture_rng():
    state = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=[state[0], state[1].tolist(), *state[2:]],
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    random.setstate(state["python"])
    name, values, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.array(values, dtype=np.uint32), position, has_gauss, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the same CUDA device count")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def training_signature(train_manifest, val_manifest, classifier=None):
    """Hash manifest bytes AND referenced image bytes, not just mutable filenames."""
    result = {}
    cache = {}
    pixel_cache = {}
    image_sets = {}
    for split, path in [("train", train_manifest), ("val", val_manifest)]:
        path = Path(path).resolve()
        h = hashlib.sha256()
        rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]
        image_sets[split] = set()
        for row in rows:
            for field in ["blur", "sharp"]:
                image = (path.parent / row[field]).resolve()
                if image not in cache:
                    cache[image] = hashlib.sha256(image.read_bytes()).hexdigest()
                h.update(field.encode() + b"\0" + cache[image].encode() + b"\n")
                if cache[image] not in pixel_cache:
                    with Image.open(image) as pixels:
                        pixels = pixels.convert("RGB")
                        pixel_cache[cache[image]] = hashlib.sha256(
                            str(pixels.size).encode() + b"\0" + pixels.tobytes()
                        ).hexdigest()
                image_sets[split].add(pixel_cache[cache[image]])
        result[split] = dict(
            manifest=hashlib.sha256(path.read_bytes()).hexdigest(),
            images=h.hexdigest(),
            samples=len(rows),
        )
    result["classifier"] = (
        hashlib.sha256(Path(classifier).read_bytes()).hexdigest() if classifier else None
    )
    if image_sets["train"] & image_sets["val"]:
        raise ValueError(
            "Training/validation image-content leakage: identical decoded RGB pixels across splits"
        )
    return result


def validate_resume(saved_args, args, saved_signature, signature):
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
        "balance_domains",
    ]
    changed = [
        field
        for field in fields
        if saved_args.get(field, False if field == "balance_domains" else None)
        != getattr(args, field, False if field == "balance_domains" else None)
    ]
    if changed:
        raise ValueError(
            "Resume changes experiment settings: "
            + ", ".join(changed)
            + ". Use --init-checkpoint for a new experiment."
        )
    if saved_signature != signature:
        raise ValueError(
            "Resume training/validation data or classifier bytes changed. Use --init-checkpoint for a new experiment."
        )


def validate_resume_folder(path, checkpoint):
    """Fail closed for incomplete run transactions instead of mixing log histories."""
    path = Path(path).resolve()
    if path.name != "latest.pt":
        raise ValueError(
            "Exact resume requires latest.pt in its complete run folder; use --init-checkpoint to fork"
        )
    log = path.parent / "validation.jsonl"
    best = path.parent / "best_psnr.pt"
    if not log.is_file() or not best.is_file():
        raise ValueError("Resume requires the complete validation log and best checkpoint")
    rows = [json.loads(s) for s in log.read_text(encoding="utf-8").splitlines() if s.strip()]
    steps = [r["step"] for r in rows]
    if not steps or steps != sorted(set(steps)) or steps[-1] != checkpoint["step"]:
        raise ValueError(
            "Resume validation log does not match latest checkpoint; preserve the inconsistent folder and start a new experiment"
        )
    expected = checkpoint["best_psnr"]
    if (
        not np.isfinite(expected)
        or any(not np.isfinite(r["psnr"]) for r in rows)
        or max(r["psnr"] for r in rows) != expected
    ):
        raise ValueError("Resume best score does not match validation history")
    saved_best = torch.load(best, map_location="cpu", weights_only=True)
    if saved_best["step"] > checkpoint["step"] or saved_best["best_psnr"] != expected:
        raise ValueError("Resume best checkpoint does not match latest checkpoint")
