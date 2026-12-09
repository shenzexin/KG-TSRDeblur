"""Run the fixed-budget multi-video restoration pilot and report all outcomes."""

import json, subprocess, sys, hashlib, shutil
from pathlib import Path
from kg_tsrdeblur.utils import ensure_split_disjoint

ROOT = Path(__file__).resolve().parents[1]


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--initial", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)

    def run(args, name):
        with (a.output / (name + ".log")).open("w", encoding="utf-8") as f:
            subprocess.run(
                [sys.executable, *map(str, args)], stdout=f, stderr=subprocess.STDOUT, check=True
            )

    def evaluate(manifest, checkpoint, name, role="test"):
        out = a.output / (name + ".json")
        args = [
            "-m",
            "kg_tsrdeblur.evaluate",
            "--manifest",
            manifest,
            "--batch-size",
            8,
            "--device",
            "cuda",
            "--role",
            role,
            "--output",
            out,
        ]
        args += ["--checkpoint", checkpoint] if checkpoint else ["--blurred-baseline"]
        run(args, name)
        return json.loads(out.read_text())

    for x, y in [("train", "val"), ("train", "test"), ("val", "test")]:
        ensure_split_disjoint(a.data / (x + ".jsonl"), a.data / (y + ".jsonl"))
    initial = evaluate(a.data / "val.jsonl", a.initial, "validation_initial", "validation")
    print("Initial validation", initial["psnr_db"], flush=True)
    run(
        [
            "-m",
            "kg_tsrdeblur.train",
            "--manifest",
            a.data / "train.jsonl",
            "--val-manifest",
            a.data / "val.jsonl",
            "--stage",
            "init",
            "--init-checkpoint",
            a.initial,
            "--steps",
            3000,
            "--batch-size",
            8,
            "--amp",
            "--learning-rate",
            0.0001,
            "--device",
            "cuda",
            "--output",
            a.output / "training",
            "--validate-every",
            500,
        ],
        "training",
    )
    trained = evaluate(
        a.data / "val.jsonl", a.output / "training/best_psnr.pt", "validation_trained", "validation"
    )
    selected = (
        a.output / "training/best_psnr.pt" if trained["psnr_db"] > initial["psnr_db"] else a.initial
    )
    selection = dict(
        initial_validation_psnr=initial["psnr_db"],
        trained_validation_psnr=trained["psnr_db"],
        selected=str(selected),
        criterion="maximum validation PSNR including initialization; no test feedback",
    )
    (a.output / "selection.json").write_text(json.dumps(selection, indent=2))
    print("Selection", selection, flush=True)
    import torch

    ckpt = torch.load(selected, map_location="cpu", weights_only=True)
    inference = {k: ckpt[k] for k in ["kind", "model", "model_config"]}
    inference.update(
        inference_policy={"zero_reliability": True},
        scope="CURE-TSD synthetic three-frame exposure, GT ROI restoration pilot; not full paper reproduction",
        step=ckpt.get("step"),
        provenance="measured exploratory pilot",
    )
    torch.save(inference, a.output / "restorer.pt")
    summary = dict(
        selection=selection,
        metrics={},
        checkpoint_sha256=hashlib.sha256((a.output / "restorer.pt").read_bytes()).hexdigest(),
    )
    # Create reporting subsets only; all selection finished before any test evaluation.
    testrows = [json.loads(s) for s in (a.data / "test.jsonl").read_text().splitlines()]
    for domain in ["real", "unreal"]:
        (a.data / f"test_{domain}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in testrows if r["domain"] == domain)
        )
    for domain in ["real", "unreal"]:
        manifest = a.data / f"test_{domain}.jsonl"
        if not manifest.stat().st_size:
            continue
        summary["metrics"][domain] = {}
        for name, checkpoint in [
            ("blurred", None),
            ("initial", a.initial),
            ("selected", a.output / "restorer.pt"),
        ]:
            metrics = evaluate(manifest, checkpoint, f"test_{domain}_{name}")
            summary["metrics"][domain][name] = metrics
            print(domain, name, metrics["samples"], metrics["psnr_db"], metrics["ssim"], flush=True)
    (a.output / "summary.json").write_text(json.dumps(summary, indent=2))
    lines = [
        "CURE-TSD 多视频运动模糊代理训练实测",
        "",
        "已训练3000步；从静态数据预训练恢复权重开始，batch=8，AMP，学习率1e-4。",
        "验证集PSNR选择权重，测试集未参与选择。真实与虚拟场景分开汇报。",
        "",
    ]
    for domain, methods in summary["metrics"].items():
        lines.append(domain)
        for name, m in methods.items():
            lines.append(
                f"  {name}: N={m['samples']}, PSNR={m['psnr_db']:.4f} dB, SSIM={m['ssim']:.6f}"
            )
    lines += [
        "",
        "实验范围：官方标注GT框交通标志ROI；三个相邻帧在线性光域平均模拟曝光，中心帧作参考。",
        "10fps曝光平均会出现重影，不等同于高帧率真实曝光采集。参考视频未认证无模糊。",
        "本轮motion reliability=0，未训练检测器/分类器，也未证明KF指导与识别收益。",
        "这是单种子探索性恢复实验，不能作为论文全结论已复现的证明。",
        "文件：restorer.pt为选中推理权重；training/保存微调权重、优化器和验证日志。",
    ]
    (a.output / "RESULTS_ZH.txt").write_text("\n".join(lines), encoding="utf-8")
    print("DONE", a.output, flush=True)


if __name__ == "__main__":
    main()
