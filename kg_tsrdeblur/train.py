"""Restoration initialization and recognition-oriented optimization (Sec. 3.1)."""

import argparse
import json
import math
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .data import ROIDataset
from .model import KGTSRDeblur
from .classifier import load_classifier
from .losses import restoration_loss, psnr_per_image, ssim_per_image
from .utils import (
    seed_everything,
    load_config,
    load_restorer,
    save_restorer,
    ensure_split_disjoint,
    resume_best_psnr,
)
from .training_state import (
    ConsumedBatchSampler,
    capture_rng,
    restore_rng,
    training_signature,
    validate_resume,
    validate_resume_folder,
)


@torch.no_grad()
def validate(model, loader, device, classifier=None):
    model.eval()
    psnr, ssim, n = 0.0, 0.0, 0
    correct = 0
    for batch in loader:
        x = batch["blur"].to(device)
        gt = batch["sharp"].to(device)
        y = model(x, batch["descriptor"].to(device), batch["reliability"].to(device)).clamp(0, 1)
        psnr += psnr_per_image(y, gt).sum().item()
        ssim += ssim_per_image(y, gt).sum().item()
        if classifier is not None:
            labels = batch["label"].to(device)
            logits = classifier(y)
            if (labels < 0).any() or (labels >= logits.shape[1]).any():
                raise ValueError("Recognition validation requires valid labels")
            correct += (logits.argmax(1) == labels).sum().item()
        n += len(x)
    model.train()
    result = dict(psnr=psnr / n, ssim=ssim / n, samples=n)
    if classifier is not None:
        result["top1"] = correct / n
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--val-manifest", required=True)
    p.add_argument("--config")
    p.add_argument("--stage", choices=["init", "joint"], default="init")
    p.add_argument("--init-checkpoint")
    p.add_argument("--resume", help="Resume same stage; includes optimizer and schedule")
    p.add_argument("--classifier")
    p.add_argument("--steps", type=int)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--amp", action="store_true", help="CUDA mixed precision; spectral loss stays float32"
    )
    p.add_argument(
        "--learning-rate", type=float, help="Override stage default; record exploratory changes"
    )
    p.add_argument(
        "--early-stop-patience",
        type=int,
        default=0,
        help="Validation checks without meaningful PSNR improvement; zero disables",
    )
    p.add_argument(
        "--minimum-improvement",
        type=float,
        default=0.02,
        help="PSNR dB threshold for optional early stopping",
    )
    p.add_argument(
        "--save-validation-checkpoints",
        action="store_true",
        help="Retain candidates for a prespecified validation-only selection rule",
    )
    p.add_argument(
        "--clamp-recognition-input",
        action="store_true",
        help="Match the classifier training/inference RGB domain [0,1]; explicit experimental variant",
    )
    p.add_argument(
        "--single-video-smoke",
        action="store_true",
        help="Explicit within-source temporal holdout; software pilot only, not independent validation",
    )
    p.add_argument(
        "--output", help="New run directory; on resume defaults to the latest checkpoint folder"
    )
    p.add_argument("--validate-every", type=int, default=1000)
    p.add_argument("--no-recognition-loss", action="store_true", help="Joint-stage ablation only")
    p.add_argument(
        "--stop-after-step",
        type=int,
        help="Orderly checkpointed interruption; total --steps and cosine horizon remain unchanged",
    )
    p.add_argument(
        "--balance-domains",
        action="store_true",
        help="Explicit experimental variant: inverse domain-frequency sampling with replacement; requires domain on every training row",
    )
    args = p.parse_args()
    args.output = args.output or (
        str(Path(args.resume).resolve().parent) if args.resume else "runs/restoration"
    )
    if args.resume and Path(args.output).resolve() != Path(args.resume).resolve().parent:
        p.error(
            "Resume output must be the checkpoint run folder; use --init-checkpoint for a new experiment"
        )
    if args.resume and args.init_checkpoint:
        p.error("Use --resume or --init-checkpoint, not both")
    if args.stage == "joint" and not (args.init_checkpoint or args.resume):
        p.error("Joint stage requires --init-checkpoint or --resume")
    if args.stage == "joint" and not args.no_recognition_loss and not args.classifier:
        p.error("Joint stage requires a pretrained --classifier")
    args.steps = (
        args.steps if args.steps is not None else (100000 if args.stage == "init" else 50000)
    )
    if args.steps < 1 or args.batch_size < 1 or args.validate_every < 1:
        p.error("Steps, batch-size and validation interval must be positive")
    if args.workers < 0 or (
        args.stop_after_step is not None and not 1 <= args.stop_after_step <= args.steps
    ):
        p.error("Workers must be nonnegative; stop-after-step must be within total steps")
    if (
        args.stop_after_step is not None
        and args.stop_after_step != args.steps
        and args.stop_after_step % args.validate_every
    ):
        p.error("stop-after-step must coincide with a scheduled validation checkpoint")
    if args.resume and args.workers:
        p.error("Exact resume currently requires --workers 0")
    if (
        args.early_stop_patience < 0
        or not math.isfinite(args.minimum_improvement)
        or args.minimum_improvement < 0
        or (
            args.learning_rate is not None
            and (not math.isfinite(args.learning_rate) or args.learning_rate <= 0)
        )
    ):
        p.error("Invalid optimization or early-stopping settings")
    seed_everything(args.seed)
    if args.single_video_smoke:
        from .utils import ensure_single_video_smoke_split

        ensure_single_video_smoke_split(args.manifest, args.val_manifest)
        print(
            "SINGLE-VIDEO SMOKE: shared source; temporal holdout is NOT independent validation.",
            flush=True,
        )
    else:
        ensure_split_disjoint(args.manifest, args.val_manifest)
    device = torch.device(args.device)
    ckpt = None
    if args.resume or args.init_checkpoint:
        model, ckpt = load_restorer(args.resume or args.init_checkpoint, device)
        if args.config and load_config(args.config) != model.config:
            p.error("Config differs from checkpoint architecture")
    else:
        model = KGTSRDeblur(load_config(args.config)).to(device)
    # Deployment fallback is an inference policy, not a permanent training ablation.
    # The new experiment's manifest/config controls whether motion is available.
    if not args.resume:
        model.inference_zero_reliability = False
    lc = 0.1 if args.stage == "joint" and not args.no_recognition_loss else 0.0
    classifier = load_classifier(args.classifier, device) if lc else None
    train_set = ROIDataset(args.manifest)
    val_loader = DataLoader(
        ROIDataset(args.val_manifest),
        batch_size=args.batch_size,
        num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed + 200000),
    )
    sampling_weights = None
    if args.balance_domains:
        from collections import Counter

        domains = [r.get("domain") for r in train_set.records]
        if any(not isinstance(d, str) or not d for d in domains) or len(set(domains)) < 2:
            p.error("Domain balancing requires at least two nonempty named domains")
        counts = Counter(domains)
        sampling_weights = [1 / counts[d] for d in domains]
    sampler = ConsumedBatchSampler(len(train_set), args.batch_size, args.seed, sampling_weights)
    # Iterator creation must not consume the model/dropout RNG stream.
    loader = DataLoader(
        train_set,
        batch_sampler=sampler,
        num_workers=args.workers,
        generator=torch.Generator().manual_seed(args.seed + 100000),
    )
    signature = training_signature(
        args.manifest, args.val_manifest, args.classifier if lc else None
    )
    opt = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate or (2e-4 if args.stage == "init" else 1e-4),
        betas=(0.9, 0.9),
        weight_decay=0.0,
    )
    if args.amp and device.type != "cuda":
        p.error("--amp requires a CUDA device")
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=1e-6)
    start = 0
    if args.resume:
        runtime = ckpt.get("runtime_state")
        if not runtime:
            p.error(
                "Legacy checkpoint has no consumed-batch/RNG state; use --init-checkpoint for a new experiment"
            )
        try:
            validate_resume(ckpt["args"], args, runtime["signature"], signature)
            validate_resume_folder(args.resume, ckpt)
        except ValueError as exc:
            p.error(str(exc))
        if ckpt["args"]["stage"] != args.stage or ckpt["args"]["steps"] != args.steps:
            p.error("Resume requires same stage and total steps")
        if args.amp != ckpt["args"].get("amp", False):
            p.error("Resume requires the same mixed-precision setting")
        if args.clamp_recognition_input != ckpt["args"].get("clamp_recognition_input", False):
            p.error("Resume requires the same classifier-input domain setting")
        if args.learning_rate is not None and args.learning_rate != ckpt["args"].get(
            "learning_rate"
        ):
            p.error(
                "Resume restores the saved optimizer rate; use --init-checkpoint for a new schedule"
            )
        opt.load_state_dict(ckpt["optimizer"])
        schedule.load_state_dict(ckpt["scheduler"])
        if ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start = ckpt["step"]
        sampler.load_state_dict(runtime["sampler"])
        model.inference_zero_reliability = runtime.get("training_zero_reliability", False)
        restore_rng(runtime["rng"])
        if start >= args.steps or (
            args.stop_after_step is not None and args.stop_after_step <= start
        ):
            p.error("Resume checkpoint already reached the requested stopping step")
    output = Path(args.output)
    if not args.resume and any(
        (output / name).exists() for name in ("latest.pt", "best_psnr.pt", "validation.jsonl")
    ):
        p.error("Output already contains training results; use a new output directory or --resume")
    output.mkdir(parents=True, exist_ok=True)
    (output / "arguments.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    model.train()
    best = resume_best_psnr(ckpt, args.resume) if args.resume else -float("inf")
    stale_checks = runtime["stale_checks"] if args.resume else 0

    def save(path, step):
        state = dict(
            signature=signature,
            sampler=sampler.state_dict(),
            rng=capture_rng(),
            stale_checks=stale_checks,
            training_zero_reliability=getattr(model, "inference_zero_reliability", False),
        )
        save_restorer(path, model, opt, schedule, step, args, best, scaler, state)

    # Initialization is a valid candidate; never silently discard a better starting model.
    if not args.resume:
        initial_metrics = validate(model, val_loader, device, classifier)
        best = initial_metrics["psnr"]
        with (output / "validation.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(dict(step=0, **initial_metrics)) + "\n")
        print(json.dumps(dict(step=0, validation=initial_metrics)), flush=True)
        save(output / "best_psnr.pt", 0)
        save(output / "latest.pt", 0)
        if args.save_validation_checkpoints:
            save(output / "validation_000000.pt", 0)
    iterator = iter(loader)
    for step in range(start + 1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast(device_type=device.type, enabled=args.amp):
            pred = model(batch["blur"], batch["descriptor"], batch["reliability"])
        # Structural and spectral losses are evaluated in float32.
        loss, terms = restoration_loss(
            pred.float(),
            batch["sharp"],
            classifier,
            batch["label"],
            lambda_c=lc,
            clamp_recognition=args.clamp_recognition_input,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}")
        opt.zero_grad(set_to_none=True)
        old_scale = scaler.get_scale()
        scaler.scale(loss).backward()
        if not args.amp:
            # No clipping at an infinite limit; fail before corrupting parameters
            # when a finite forward loss nevertheless has non-finite derivatives.
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float("inf"), error_if_nonfinite=True
            )
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= old_scale:
            schedule.step()
        sampler.advance(len(batch["blur"]))
        if step == 1 or step % 100 == 0:
            print(
                json.dumps(
                    dict(
                        step=step,
                        loss=loss.item(),
                        lr=opt.param_groups[0]["lr"],
                        **{k: v.item() for k, v in terms.items()},
                    )
                ),
                flush=True,
            )
        if step % args.validate_every == 0 or step == args.steps or step == args.stop_after_step:
            metrics = validate(model, val_loader, device, classifier)
            with (output / "validation.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(dict(step=step, **metrics)) + "\n")
            print(json.dumps(dict(step=step, validation=metrics)), flush=True)
            stale_checks = (
                0 if metrics["psnr"] > best + args.minimum_improvement else stale_checks + 1
            )
            improved = metrics["psnr"] > best
            if improved:
                best = metrics["psnr"]
                save(output / "best_psnr.pt", step)
            save(output / "latest.pt", step)
            if args.save_validation_checkpoints:
                save(output / f"validation_{step:06d}.pt", step)
            if step == args.stop_after_step:
                print(json.dumps(dict(stopped_after_step=step, total_steps=args.steps)), flush=True)
                break
            if args.early_stop_patience and stale_checks >= args.early_stop_patience:
                print(
                    json.dumps(
                        dict(
                            early_stop=True,
                            step=step,
                            best_validation_psnr=best,
                            patience=args.early_stop_patience,
                            minimum_improvement=args.minimum_improvement,
                        )
                    ),
                    flush=True,
                )
                break


if __name__ == "__main__":
    main()
