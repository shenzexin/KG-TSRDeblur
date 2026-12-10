"""Render result tables and measured curves from frozen public reconstruction records."""

import argparse
import csv
import json
from pathlib import Path
import statistics


def read_json(path):
    return json.loads(path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--transfer", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    results = read_json(a.experiment / "results.json")
    paired = read_json(a.experiment / "paired_deltas.json")
    verdict = read_json(a.experiment / "VERDICT.json")
    transfer = read_json(a.transfer / "results.json")
    lines = [
        "# 公开重建实测结果",
        "",
        "新实验是848,613参数参考网络与20类合成运动序列研究；不声称恢复原9.1M模型或120段私有视频。测试有60张源图像、120条合成序列、1,440个ROI；同源帧不当作独立统计样本。",
        "",
        "## 无缺失观测：全部测试ROI",
        "",
        "| 方法 | PSNR dB | SSIM | Top-1 % |",
        "| --- | ---: | ---: | ---: |",
    ]
    baseline = results["0"]["input"]["all"]
    lines.append(
        f"| 模糊输入 | {baseline['psnr_db']:.4f} | {baseline['ssim']:.6f} | {baseline['top1']*100:.3f} |"
    )
    for arm in ["zero", "guided"]:
        metrics = [results["0"][f"{arm}_{s}"]["all"] for s in [42, 43, 44]]
        values = []
        for key, scale, digits in [("psnr_db", 1, 4), ("ssim", 1, 6), ("top1", 100, 3)]:
            v = [r[key] * scale for r in metrics]
            values.append(f"{statistics.mean(v):.{digits}f} ± {statistics.stdev(v):.{digits}f}")
        lines.append(
            "| "
            + ("分别训练的零引导" if arm == "zero" else "运动引导")
            + "，3种子均值±样本SD | "
            + " | ".join(values)
            + " |"
        )
    lines += [
        "",
        "## 预先锁定的识别判定",
        "",
        f"- 三种子稳定增益标准通过：**{verdict['stable_recognition_gain']}**。",
        f"- 同权重运动使用收益标准通过：**{verdict['motion_use_positive']}**。",
        "- 源图像配对bootstrap 2,000次；以下区间固定主种子42和原冻结20类分类器。",
        "",
        "| 主种子42比较 | Top-1变化 pp | 源bootstrap95%区间 pp | PSNR变化 dB |",
        "| --- | ---: | ---: | ---: |",
    ]
    for control in [
        "input",
        "zero_42",
        "guided_42_same_zero",
        "guided_42_fixed",
        "guided_42_no_velocity",
    ]:
        v = paired["gap0/guided_42-vs-" + control]
        t = v["top1_fraction"]
        lo, hi = [x * 100 for x in t["source_bootstrap95"]]
        lines.append(
            f"| guided42 − {control} | {t['delta']*100:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {v['psnr_db']['delta']:+.4f} |"
        )
    lines += [
        "",
        "## 观测缺失：主种子42",
        "",
        "| 缺失帧数 | native Top-1 % | 同权重r=0 Top-1 % | native PSNR dB |",
        "| --- | ---: | ---: | ---: |",
    ]
    for gap in ["0", "3", "5"]:
        g, z = [results[gap][name]["all"] for name in ["guided_42", "guided_42_same_zero"]]
        lines.append(f"| {gap} | {g['top1']*100:.3f} | {z['top1']*100:.3f} | {g['psnr_db']:.4f} |")
    lines += [
        "",
        "这些是检测观测缺失，图像始终存在。r=0仍会进行图像恢复。去掉速度描述子是同权重干预，并非重新训练的无Kalman对照。",
        "",
        "## CURE独立14类分类器迁移",
        "",
        "保持新模型权重不变，沿用此前固定的CURE检测器及3个14类分类头。30源/2,250 ROI，源域与虚拟域分别报告。该测试集此前已查看，属于探索性迁移。",
        "",
        "| 域 | 方法 | PSNR dB | Top-1 classifier42 % | Top-1 classifier43 % | Top-1 classifier44 % |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for domain in ["real", "unreal"]:
        for method, value in transfer.items():
            v = value[domain]
            scores = " | ".join(f"{v['recognition'][str(s)]['top1']*100:.3f}" for s in [42, 43, 44])
            lines.append(f"| {domain} | {method} | {v['psnr_db']:.4f} | {scores} |")
    lines += [
        "",
        "## 结论边界",
        "",
        "恢复相对模糊输入的收益、引导相对分别训练零引导的收益、同权重是否依赖运动信息，是三个不同问题。只按上述冻结判定报告。未通过的强结论应从新稿删除，不用静态合成帧冒充真实视频。",
        "",
        "三个微调种子共享预训练，分类器也曾作为CE教师；CURE独立分类头用于暴露迁移退化。没有同预算SOTA对照、认证清晰真实视频、或未查看源级确认测试，不能推断普遍驾驶场景收益。原始曲线与私有材料未被补造。",
        "",
        "数据重建已复核全部20,160张PNG逐字节相同；这验证生成流程，不等于确认实验结论。完整预测、选择日志、模型哈希与环境随附。",
    ]
    (a.output / "RESULTS_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (a.output / "roi_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["gap", "method", "group", "samples", "psnr_db", "ssim", "top1", "macro_f1"],
        )
        writer.writeheader()
        for gap, methods in results.items():
            for method, groups in methods.items():
                for group, value in groups.items():
                    writer.writerow(
                        dict(
                            gap=gap,
                            method=method,
                            group=group,
                            **{
                                k: value[k]
                                for k in ["samples", "psnr_db", "ssim", "top1", "macro_f1"]
                            },
                        )
                    )
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(a.output.resolve() / ".matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for gap in [0, 5]:
        rows = [
            json.loads(l)
            for l in (a.experiment / f"test_gap{gap}_guided_42.jsonl").read_text().splitlines()
        ]
        by_frame = [[r for r in rows if r["frame_index"] == t] for t in range(12)]
        for ax, key in zip(axes[:2], ["reliability", "mean_gate"]):
            ax.plot(
                range(12),
                [statistics.mean(r[key] for r in part) for part in by_frame],
                marker="o",
                label=f"gap={gap}",
            )
            ax.set_ylabel(key)
        axes[2].plot(
            range(12),
            [
                100 * statistics.mean(r["prediction"] == r["label"] for r in part)
                for part in by_frame
            ],
            marker="o",
            label=f"gap={gap}",
        )
    for ax in axes:
        ax.axvspan(6.5, 11.5, alpha=0.08, color="gray")
        ax.legend()
        ax.grid(alpha=0.2)
    axes[2].set_ylabel("Top-1 (%)")
    axes[2].set_xlabel("Synthetic frame index (0-based); all120 test sequences averaged")
    fig.suptitle("Primary-seed response to missing detector observations")
    fig.tight_layout()
    fig.savefig(a.output / "measured_traces.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
