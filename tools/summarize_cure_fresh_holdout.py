"""Recompute the archived four-source metrics from saved predictions, without fitting."""

import argparse
import json, itertools, csv, shutil, hashlib, gzip
from pathlib import Path
import numpy as np
from tools.cure_detection_metrics import detection_metrics
from tools.evaluate_cure_pipeline import paired_source_f1_bootstrap
from tools.evaluate_cure_extension import aggregate


def summarize(root):

    root = Path(root).resolve()
    exp = root / "experiment"
    out = root / "evaluation"
    pipe = exp / "pipeline_evaluation"
    sources = ["01_05", "01_06", "01_07", "01_08"]
    read = lambda p: [json.loads(s) for s in p.read_text().splitlines()]
    gt = read(pipe / "ground_truth.jsonl")
    pred = {p.stem: read(p) for p in sorted(pipe.glob("*.jsonl")) if p.stem != "ground_truth"}
    assert len(pred) == 8
    report = {
        "source_counts": {
            s: dict(
                frames=30,
                candidates=sum(r["source_id"] == s for r in pred["unrestored"]),
                gt=sum(r["source_id"] == s for r in gt),
            )
            for s in sources
        },
        "methods": {},
    }
    for name, rs in pred.items():
        report["methods"][name] = {d: detection_metrics(rs, gt) for d in ["all", "real"]}
    counts = {
        n: {
            s: [
                detection_metrics(
                    [r for r in rs if r["source_id"] == s], [r for r in gt if r["source_id"] == s]
                )[k]
                for k in ["tp", "fp", "fn"]
            ]
            for s in sources
        }
        for n, rs in pred.items()
    }
    pairs = {n: (n, "unrestored") for n in pred if n != "unrestored"}
    pairs.update(
        guided_vs_retrained_zero=("guided", "guidance_retrained_zero"),
        guided_vs_same_weight_zero=("guided", "guided_same_weight_zero"),
        ce_vs_control=("recognition_ce", "recognition_control"),
    )
    report.update(
        source_confusions=counts,
        paired_f1_bootstrap=paired_source_f1_bootstrap(counts, pairs, sources),
        scope="First frozen evaluation on four previously unevaluated real sequence IDs; every10th frame, all GT incl small/missed; confidence-product score .25 and explicit101point AP; native reference has different boxes",
        recovery="GPU predictions completed once; only empty-domain aggregation fixed; no model/threshold/sample selection changed",
    )
    (pipe / "results.json").write_text(json.dumps(report, indent=2))
    native = {"old10": pred["native_detector_top8"]}
    rs = []
    for s in sources:
        for entry in read(exp / "guidance30/detections" / (s + ".jsonl")):
            i = entry["frame_index"]
            if i % 10:
                continue
            for j in sorted(
                range(len(entry["detections"])), key=lambda j: -entry["detections"][j][4]
            )[:8]:
                d = entry["detections"][j]
                rs.append(
                    dict(
                        source_id=s,
                        domain="real",
                        frame_key=f"{s}:{i}",
                        box=d[:4],
                        label=entry["classes"][j],
                        score=d[4],
                    )
                )
    native["new30"] = rs
    native_metrics = {n: detection_metrics(v, gt) for n, v in native.items()}
    (out / "native_detector_comparison.json").write_text(
        json.dumps(
            dict(
                scope="Frozen detector native top8, conf>=.25, first four real source evaluation; confidence-truncated explicit101point AP, not full Ultralytics mAP or restoration-only effect",
                methods=native_metrics,
            ),
            indent=2,
        )
    )
    metrics = json.loads((out / "results.json").read_text())
    seed = {
        k: dict(values=[metrics[f"r0_seed{s}"]["real"][k] for s in [42, 43, 44]])
        for k in ["psnr_db", "ssim"]
    }
    seed["top1"] = {
        "values": [
            metrics[f"r0_seed{s}"]["real"]["recognition"]["42"]["top1"] for s in [42, 43, 44]
        ]
    }
    for k, v in seed.items():
        v.update(mean=float(np.mean(v["values"])), sample_std=float(np.std(v["values"], ddof=1)))
    (out / "seed_summary.json").write_text(json.dumps(seed, indent=2))
    coverage = {}
    for n, folder in [("old10", exp / "guidance"), ("new30", exp / "guidance30")]:
        rows = read(folder / "gap0/test.jsonl")
        coverage[n] = dict(
            samples=len(rows),
            positive=sum(r["reliability"] > 0 for r in rows),
            above005=sum(r["reliability"] > 0.05 for r in rows),
            mean_reliability=float(np.mean([r["reliability"] for r in rows])),
        )
    (out / "coverage.json").write_text(json.dumps(coverage, indent=2))
    lines = [
        "四个新增官方真实序列：冻结模型评估",
        "",
        "视频与标注均从已登录的官方IEEE DataPort单文件链接取得；原命令行403记录保留。",
        "01_05/01_06/01_07/01_08，各300帧10fps，完整解码无警告，共181个GT ROI。",
        "评估方案在首次新序列模型推理前提交：a8f36badee6d8550a564df72c482160589109288。",
        "模型与阈值冻结；没有新拟合、测试选模、阈值调整或按结果排除样本。",
        "仍为10fps三帧合成曝光代理、中心参考帧、0.85M紧凑模型；不等同原稿私有120序列/自然模糊真值。",
        "",
        "一、GT ROI指标（主分类器42；输入/参考/恢复均使用同一映射与样本）",
    ]
    table = []
    for n, domains in metrics.items():
        m = domains["real"]
        c = m["recognition"]["42"]
        lines.append(
            f"{n}: PSNR={m['psnr_db']:.5f}, SSIM={m['ssim']:.6f}, Top1={100*c['top1']:.3f}%, MacroF1(all14)={100*c['macro_f1']:.3f}%"
        )
        for s, c in m["recognition"].items():
            table.append(
                dict(
                    method=n,
                    classifier_seed=s,
                    samples=m["samples"],
                    sources=m["sources"],
                    psnr=m["psnr_db"],
                    ssim=m["ssim"],
                    top1=c["top1"],
                    macro_f1_all14=c["macro_f1"],
                    macro_f1_supported=c["macro_f1_supported"],
                )
            )
    with (out / "roi_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    lines += [
        "",
        "R0三种子共享静态初始化，非全流程独立预训练重复：",
        json.dumps(seed, indent=2),
        "",
        "成对源级bootstrap：四源所有256种重抽样；见paired_deltas.json，只有四簇，区间不能代表广泛场景。",
        "按源结果、三分类器种子、完整混淆矩阵均保留。参考帧PSNR为恒等比较，不是有效恢复成绩。",
        "保真模型为此前验证选中的次要对照；强度预测流程先前选择alpha0，其流程成绩等于输入，不作为新算法收益。",
        "",
        "二、完整流程：固定原10轮检测器/同候选框，保留漏检与误检",
    ]
    for n, domains in report["methods"].items():
        m = domains["real"]
        lines.append(
            f"{n}: AP50={100*m['ap50']:.3f}%, AP50:95={100*m['ap50_95']:.3f}%, P={100*m['precision_at_025']:.3f}%, R={100*m['recall_at_025']:.3f}%, F1={100*m['f1_at_025']:.3f}%, GT={m['gt']}, TP={m['tp']}, FP={m['fp']}, FN={m['fn']}"
        )
    lines += ["", "原生检测器10轮/30轮为次要预算诊断；不能把检测器更换收益当成恢复模块收益。"]
    for n, m in native_metrics.items():
        lines.append(
            f"{n}: confidence-truncated AP50={100*m['ap50']:.3f}%, R={100*m['recall_at_025']:.3f}%, F1={100*m['f1_at_025']:.3f}%"
        )
    lines += [
        "",
        "先验覆盖：",
        json.dumps(coverage, indent=2),
        "",
        "统计说明：本轮只含真实来源，不为缺失的虚拟域生成零成绩；首次聚合因空域报错，预测已保存，修复后从原记录重算，未重新选模型。",
        "这是此前未评估的四个官方源ID，不是新增外部数据集；可能存在共同采集背景，四簇不足以保证跨环境泛化。",
        "新数据障碍已解决；是否支持恢复、识别及指导收益，应分别依据本轮正负结果判断，不能直接替换原稿表格。",
    ]
    (root / "RESULTS_ZH.txt").write_text("\n".join(lines), encoding="utf-8")
    (root / "COMPLETED.json").write_text(
        json.dumps(
            dict(
                completed=True,
                sources=sources,
                roi_samples=181,
                total_video_frames=1200,
                model_fitted=False,
                recovery="empty absent-domain statistics fixed; predictions unchanged",
            )
        )
    )
    print(
        json.dumps(
            {
                "input": metrics["input"]["real"]["recognition"]["42"]["top1"],
                "r0_seed42": metrics["r0_seed42"]["real"]["recognition"]["42"]["top1"],
                "input_psnr": metrics["input"]["real"]["psnr_db"],
                "r0_psnr": metrics["r0_seed42"]["real"]["psnr_db"],
                "guided_top1": metrics["guided"]["real"]["recognition"]["42"]["top1"],
                "pipeline": {
                    n: {k: m["real"][k] for k in ["ap50", "f1_at_025", "tp", "fp", "fn"]}
                    for n, m in report["methods"].items()
                },
            },
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    summarize(a.root)


if __name__ == "__main__":
    main()
