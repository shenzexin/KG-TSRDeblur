import json
import random
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from .model import ModelConfig, KGTSRDeblur


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_config(path):
    return (
        ModelConfig(**json.loads(Path(path).read_text(encoding="utf-8")))
        if path
        else ModelConfig.default_architecture()
    )


def load_restorer(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=True)
    if ckpt.get("kind") != "restorer":
        raise ValueError("Not a KG-TSRDeblur restorer checkpoint")
    model = KGTSRDeblur(ModelConfig(**ckpt["model_config"])).to(device)
    state = ckpt["model"]
    # Older ablation checkpoints retained these inactive modules.
    inactive = []
    if model.config.image_only:
        inactive.append("motion.")
    if model.config.spatial_only:
        inactive.extend(["refine.spectral.", "refine.fusion."])
    state = {k: v for k, v in state.items() if not any(k.startswith(p) for p in inactive)}
    model.load_state_dict(state)
    model.inference_zero_reliability = bool(
        ckpt.get("inference_policy", {}).get("zero_reliability", False)
    )
    return model, ckpt


def save_restorer(
    path, model, optimizer, scheduler, step, args, best_psnr=None, scaler=None, runtime_state=None
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        kind="restorer",
        model=model.state_dict(),
        model_config=asdict(model.config),
        optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict(),
        step=step,
        args=vars(args),
        best_psnr=best_psnr,
        scaler=scaler.state_dict() if scaler is not None else None,
        runtime_state=runtime_state,
        torch_version=str(torch.__version__),
        provenance="paper-based-reference",
    )
    # An interrupted write must not destroy the last complete checkpoint.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as f:
        temporary = Path(f.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def resume_best_psnr(checkpoint, checkpoint_path):
    """Recover selection state, including validation logs from older checkpoints."""
    score = checkpoint.get("best_psnr")
    if score is not None:
        return float(score)
    log = Path(checkpoint_path).parent / "validation.jsonl"
    if log.exists():
        scores = [
            float(r["psnr"])
            for line in log.read_text(encoding="utf-8").splitlines()
            if line.strip() and (r := json.loads(line))["step"] <= checkpoint["step"]
        ]
        if scores:
            return max(scores)
    raise ValueError(
        "Checkpoint has no best-PSNR state or validation log. "
        "Use --init-checkpoint to start a new run without resuming selection state."
    )


def ensure_split_disjoint(train_manifest, val_manifest):
    """Reject overlap in sequence, source, scene group, content hash or image paths."""

    def identifiers(path):
        p = Path(path).resolve()
        rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        ids = {
            (key, str(r[key]))
            for r in rows
            for key in ("sequence_id", "source_id", "group_id", "source_sha256")
            if r.get(key)
        }
        ids.update(
            ("source_id", str(r["source_image"]))
            for r in rows
            if r.get("source_image") is not None and r["source_image"] != ""
        )
        paths = {
            str((p.parent / r[key]).resolve()).casefold()
            for r in rows
            for key in ("sharp", "blur", "blur_path")
            if isinstance(r.get(key), str)
        }
        paths.update(
            str((p.parent / value).resolve()).casefold()
            for r in rows
            for value in r.get("frames", [])
            if isinstance(value, str)
        )
        return ids, paths

    ts, tp = identifiers(train_manifest)
    vs, vp = identifiers(val_manifest)
    if ts & vs or tp & vp:
        raise ValueError(
            "Train/validation leakage: shared sequence, source, group, hash or image path"
        )


def ensure_single_video_smoke_split(train_manifest, val_manifest):
    """Narrow opt-in for a single-source smoke test; retain true source identity."""
    paths = [Path(train_manifest).resolve(), Path(val_manifest).resolve()]
    rows = [
        [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        for p in paths
    ]
    if not all(rows):
        raise ValueError("Both temporal partitions must be nonempty")
    ids = {r.get("source_id") for part in rows for r in part}
    if (
        None in ids
        or len(ids) != 1
        or any(r.get("experiment_scope") != "single_video_smoke" for part in rows for r in part)
    ):
        raise ValueError("Single-video smoke requires one preserved source ID and explicit scope")
    supports = []
    image_paths = []
    for p, part in zip(paths, rows):
        supports.append({int(i) for r in part for i in r["exposure_frames"]})
        image_paths.append(
            {str((p.parent / r[k]).resolve()).casefold() for r in part for k in ["blur", "sharp"]}
        )
    if supports[0] & supports[1] or image_paths[0] & image_paths[1]:
        raise ValueError("Temporal exposure support or image paths overlap")
    if max(supports[0]) + 10 >= min(supports[1]):
        raise ValueError("Reserve a temporal buffer of more than ten frames")
