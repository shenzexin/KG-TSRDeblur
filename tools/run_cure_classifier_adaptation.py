"""Matched classifier adaptation diagnostic; restoration weights remain frozen."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from kg_tsrdeblur.classifier import load_classifier
from kg_tsrdeblur.data import ROIDataset
from kg_tsrdeblur.utils import ensure_split_disjoint, seed_everything
from tools.evaluate_cure_extension import Evaluator, aggregate


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fresh", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    root, fresh, out = a.root.resolve(), a.fresh.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifests = {s: root / "guidance/gap0" / (s + ".jsonl") for s in ["train", "val", "test"]}
    fresh_test = fresh / "experiment/guidance/gap0/test.jsonl"
    ensure_split_disjoint(manifests["train"], manifests["val"])
    ensure_split_disjoint(manifests["train"], manifests["test"])
    ensure_split_disjoint(manifests["train"], fresh_test)
    initial = root / "classifier42/best.pt"
    weights = Path(__file__).resolve().parents[1] / "weights/cure_tsd"
    restorers = {"r0": weights / "restorer_r0.pt", "guided": weights / "restorer.pt"}
    plan = dict(
        scope="Exploratory classifier adaptation sensitivity; previously inspected tests; not a new untouched confirmation or a replacement primary metric",
        arms=["sharp_control", "mixed_blur"],
        adaptation_seeds=[42, 43, 44],
        initialization="same published sharp classifier42 for all six runs",
        initial_sha256=digest(initial),
        epochs=3,
        batch_size=64,
        lr=0.0001,
        optimizer="Adam betas=(0.9,0.9), no schedule, no weight decay",
        mixture="mixed_blur uses an independent Bernoulli(0.5) blur mask per sample; sharp_control uses sharp; same permutations and update budget per seed",
        selection="highest macro mean of real/unreal x sharp/blur validation accuracy, including initialization; earliest tie; no test selection",
        inference="input, center reference, fixed R0 seed42, fixed guided seed42; all heads applied identically",
        limitations=[
            "Three adaptation seeds share pretraining and initial classifier",
            "Restoration models unchanged",
            "GT ROI exposure proxy, not end-to-end detection",
            "Diagnostic is motivated by earlier test findings",
        ],
        manifest_sha256={s: digest(v) for s, v in {**manifests, "fresh_test": fresh_test}.items()},
        restorer_sha256={s: digest(v) for s, v in restorers.items()},
    )
    (out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print("PLAN_FROZEN", flush=True)
    datasets = {s: ROIDataset(manifests[s]) for s in ["train", "val"]}
    # Cache training/validation pixels only. No test pixels enter fitting or selection.
    cache = {}
    for split, ds in datasets.items():
        batches = list(torch.utils.data.DataLoader(ds, batch_size=64))
        cache[split] = {k: torch.cat([b[k] for b in batches]) for k in ["sharp", "blur", "label"]}
    val = cache["val"]
    groups = {
        d: torch.tensor([r["domain"] == d for r in datasets["val"].records])
        for d in ["real", "unreal"]
    }

    @torch.no_grad()
    def validate(model):
        model.eval()
        scores = {}
        for condition in ["sharp", "blur"]:
            pred = torch.cat([model(x.cuda()).argmax(1).cpu() for x in val[condition].split(64)])
            for domain, mask in groups.items():
                if mask.any():
                    scores[domain + "_" + condition] = float(
                        (pred[mask] == val["label"][mask]).float().mean()
                    )
        return dict(score=float(np.mean(list(scores.values()))), conditions=scores)

    training = {}
    selected = {}
    for seed in plan["adaptation_seeds"]:
        for arm in plan["arms"]:
            seed_everything(seed)
            model = load_classifier(initial, "cuda", frozen=False)
            opt = torch.optim.Adam(model.parameters(), lr=plan["lr"], betas=(0.9, 0.9))
            perm_rng = torch.Generator().manual_seed(seed)
            mask_rng = torch.Generator().manual_seed(seed + 10000)
            folder = out / f"{arm}_{seed}"
            folder.mkdir()
            best, history, best_epoch = validate(model), [], 0

            def save(epoch, metrics):
                torch.save(
                    dict(
                        kind="classifier",
                        model={k: v.cpu() for k, v in model.state_dict().items()},
                        num_classes=14,
                        epoch=epoch,
                        validation=metrics,
                        plan=plan,
                    ),
                    folder / "best.pt",
                )

            save(0, best)
            history.append(dict(epoch=0, **best))
            train = cache["train"]
            updates = 0
            blur_count = 0
            for epoch in range(1, plan["epochs"] + 1):
                model.train()
                indices = torch.randperm(len(train["label"]), generator=perm_rng)
                losses = []
                for ids in indices.split(plan["batch_size"]):
                    if len(ids) < 2:
                        continue
                    x = train["sharp"][ids].clone()
                    mask = torch.rand(len(ids), generator=mask_rng) < 0.5
                    if arm == "mixed_blur":
                        x[mask] = train["blur"][ids[mask]]
                        blur_count += int(mask.sum())
                    loss = F.cross_entropy(model(x.cuda()), train["label"][ids].cuda())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    updates += 1
                    losses.append(float(loss.detach()))
                metrics = validate(model)
                history.append(dict(epoch=epoch, loss=float(np.mean(losses)), **metrics))
                if metrics["score"] > best["score"]:
                    best, best_epoch = metrics, epoch
                    save(epoch, metrics)
                print(json.dumps(dict(arm=arm, seed=seed, epoch=epoch, **metrics)), flush=True)
            key = f"{arm}_{seed}"
            selected[key] = folder / "best.pt"
            training[key] = dict(
                selected_epoch=best_epoch,
                validation=best,
                history=history,
                updates=updates,
                blur_samples=blur_count,
                sha256=digest(selected[key]),
            )
            (out / "selection.json").write_text(json.dumps(training, indent=2))
            del model, opt
            torch.cuda.empty_cache()
    # Only after all six selections are frozen do we evaluate the inspected tests.
    (out / "SELECTION_FROZEN.json").write_text(json.dumps(training, indent=2))
    ev = Evaluator(root)
    original = ev.classifiers["42"]
    ev.classifiers = {
        "original": original,
        **{k: load_classifier(v, "cuda") for k, v in selected.items()},
    }
    results = {}
    for split, manifest in [
        ("validation", manifests["val"]),
        ("old_test", manifests["test"]),
        ("four_source_test", fresh_test),
    ]:
        results[split] = {}
        for method, kwargs in [
            ("input", {}),
            ("reference", dict(sharp=True)),
            ("r0", dict(checkpoint=restorers["r0"], force_zero=True)),
            ("guided", dict(checkpoint=restorers["guided"])),
        ]:
            metrics, rows = ev.measure(manifest, all_classifiers=True, **kwargs)
            results[split][method] = metrics
            (out / f"{split}_{method}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
            (out / "results.json").write_text(json.dumps(results, indent=2))
            print("EVALUATED", split, method, flush=True)
    (out / "COMPLETED.json").write_text(
        json.dumps(dict(runs=6, restoration_fitting=False, selection_before_test=True), indent=2)
    )


if __name__ == "__main__":
    main()
