"""Package measured CURE extension outcomes, including null and negative effects."""

import argparse, csv, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np, torch
from tools.evaluate_cure_extension import cluster_deltas
from tools.import_cure_annotations import CLASSES


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    a = p.parse_args()
    root = a.root
    ev = root / "evaluation"
    out = root / "deliverables"
    out.mkdir(exist_ok=True)
    weights = out / "weights"
    weights.mkdir(exist_ok=True)
    reports = json.loads((ev / "results.json").read_text())
    selection = json.loads((ev / "selection.json").read_text())
    methods = json.loads((ev / "methods.json").read_text())
    pipeline = json.loads((root / "pipeline_evaluation/results.json").read_text())
    coverage = json.loads((root / "guidance/coverage.json").read_text())
    seed = json.loads((ev / "seed_summary.json").read_text())
    comparisons = {}
    for name, left, right in [
        ("guidance_same_weight", "guided", "guided_same_weight_zero"),
        ("guidance_retrained_control", "guided", "guidance_retrained_zero"),
        ("recognition_loss", "recognition_ce", "recognition_control"),
        ("spectral_finetuning", "r0_seed42", "spatial_only"),
        ("velocity_sensitivity", "guided", "guided_no_velocity"),
        ("uncertainty_sensitivity", "guided", "guided_no_uncertainty"),
        ("reliability_sensitivity", "guided", "guided_fixed_reliability"),
    ]:
        read = lambda n: [json.loads(x) for x in (ev / (n + ".jsonl")).read_text().splitlines()]
        comparisons[name] = cluster_deltas(read(left), read(right))
    (out / "paired_comparisons.json").write_text(json.dumps(comparisons, indent=2))
    entries = {}
    export_names = {
        "restorer.pt": "guided",
        "restorer_r0.pt": "r0_seed42",
        "restorer_guided_zero.pt": "guided_same_weight_zero",
        "restorer_r0_retrained.pt": "guidance_retrained_zero",
        "restorer_recognition.pt": "recognition_ce",
        "restorer_recognition_control.pt": "recognition_control",
        "restorer_spatial.pt": "spatial_only",
        "restorer_seed43.pt": "r0_seed43",
        "restorer_seed44.pt": "r0_seed44",
    }
    for filename, name in export_names.items():
        ckpt = torch.load(methods[name]["checkpoint"], map_location="cpu", weights_only=True)
        zero = name != "guided"
        retained_initialization = (
            name in selection
            and selection[name]["selected"] == selection[name]["candidates"][0]["checkpoint"]
        )
        export = {k: ckpt[k] for k in ["kind", "model", "model_config"]}
        export.update(
            inference_policy={"zero_reliability": zero},
            selected_step=ckpt.get("step"),
            scope="Exploratory CURE-TSD synthetic-exposure, compact architecture; not manuscript weights",
            method=name,
            validation_retained_initialization=retained_initialization,
        )
        assert all(torch.isfinite(v).all() for v in export["model"].values())
        torch.save(export, weights / filename)
        entries[filename] = dict(
            method=name,
            selected_step=ckpt.get("step"),
            zero_reliability=zero,
            validation_retained_initialization=retained_initialization,
            sha256=hashlib.sha256((weights / filename).read_bytes()).hexdigest(),
        )
    for name in ["recognition_ce", "recognition_control"]:
        ckpt = torch.load(root / name / "latest.pt", map_location="cpu", weights_only=True)
        filename = name + "_unselected_endpoint.pt"
        export = {k: ckpt[k] for k in ["kind", "model", "model_config"]}
        export.update(
            inference_policy={"zero_reliability": True},
            completed_step=ckpt["step"],
            scope="Unselected fixed-budget endpoint for audit; not the validation-selected test row",
            method=name,
        )
        torch.save(export, weights / filename)
        entries[filename] = dict(
            method=name,
            completed_step=ckpt["step"],
            selection_status="unselected fixed-budget endpoint; no test row claimed",
            sha256=hashlib.sha256((weights / filename).read_bytes()).hexdigest(),
        )
    for s in [42, 43, 44]:
        ckpt = torch.load(root / f"classifier{s}/best.pt", map_location="cpu", weights_only=True)
        export = {k: ckpt[k] for k in ["kind", "model", "num_classes", "epoch", "sharp_val_top1"]}
        export.update(
            classes=CLASSES,
            scope="14-class CURE-TSD sharp-ROI classifier; not original 20-class mapping",
        )
        name = "classifier.pt" if s == 42 else f"classifier_seed{s}.pt"
        torch.save(export, weights / name)
        entries[name] = dict(
            seed=s,
            epoch=ckpt["epoch"],
            sharp_val_top1=ckpt["sharp_val_top1"],
            sha256=hashlib.sha256((weights / name).read_bytes()).hexdigest(),
        )
    detector = weights / "detector.pt"
    if not detector.exists():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.export_detector_weights",
                "--checkpoint",
                str(root / "detector/weights/best.pt"),
                "--output",
                str(detector),
                "--completed-epochs",
                "10",
            ],
            check=True,
        )
    entries["detector.pt"] = dict(
        completed_epochs=10,
        selection="validation mAP",
        sha256=hashlib.sha256(detector.read_bytes()).hexdigest(),
    )
    (weights / "classes.json").write_text(json.dumps(CLASSES, indent=2))
    (weights / "WEIGHTS.json").write_text(
        json.dumps(
            dict(
                scope="CURE-TSD extension, compact model, synthetic exposure; exploratory inspected test subset",
                files=entries,
            ),
            indent=2,
        )
    )
    rows = []
    for name, r in reports.items():
        for domain, m in r["metrics"].items():
            for classifier, c in m["recognition"].items():
                rows.append(
                    dict(
                        method=name,
                        domain=domain,
                        classifier_seed=classifier,
                        samples=m["samples"],
                        sources=m["sources"],
                        psnr_db=m["psnr_db"],
                        ssim=m["ssim"],
                        top1=c["top1"],
                        macro_f1_all14=c["macro_f1"],
                        macro_f1_supported=c["macro_f1_supported"],
                        validation_retained_initialization=(
                            selection[name]["selected"]
                            == selection[name]["candidates"][0]["checkpoint"]
                            if name in selection
                            else ""
                        ),
                    )
                )
    with (out / "roi_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "CURE-TSD 扩展实验实测报告（2026-12-10）",
        "",
        "范围：已查看过的测试子集上的扩展探索实验；新模型选模仅用验证集。",
        "紧凑恢复模型；39训练源/8验证源/25测试源；3093/796/2040个GT ROI。",
        "三帧线性光平均曝光代理，10fps；非自然模糊或高帧率曝光真值。",
        "分类器14类、20轮、3种子；恢复重复3种子，每个3000步，共享静态预训练初始化。",
        "频域删支消融沿用共享预训练参数再微调，并非各架构等预算从头预训练。",
        "识别损失与零识别损失：相同初始化/1500步/种子42，验证Top1再PSNR选模。",
        "检测器YOLOv8n，14类，10轮，模糊帧训练，验证mAP选模；KF只读取模糊帧检测观测。",
        "",
        "一、GT ROI恢复及识别（主分类器种子42；Top1/F1以百分比列出）",
    ]
    retained = [
        name for name, s in selection.items() if s["selected"] == s["candidates"][0]["checkpoint"]
    ]
    lines += [
        "各流程包含初始化候选；回退时，该测试行是初始化性能，不能解释为训练该模块后的收益。",
        "本轮回退初始化的流程：" + (", ".join(retained) if retained else "无"),
        "未选中的CE/对照训练终点另存为*_unselected_endpoint.pt，不冒充验证选中的测试权重。",
    ]
    order = [
        "blurred",
        "sharp_reference",
        "static_initial",
        "r0_seed42",
        "r0_seed43",
        "r0_seed44",
        "spatial_only",
        "recognition_ce",
        "recognition_control",
        "guided",
        "guided_same_weight_zero",
        "guidance_retrained_zero",
        "guided_gap2",
        "guided_gap5",
        "guided_no_velocity",
        "guided_no_uncertainty",
        "guided_fixed_reliability",
        "restormer_gopro_transfer",
    ]
    for domain in ["real", "unreal"]:
        lines += ["", domain]
        for name in order:
            m = reports[name]["metrics"][domain]
            c = m["recognition"]["42"]
            ps = (
                "参考帧"
                if name == "sharp_reference"
                else f"PSNR={m['psnr_db']:.4f}, SSIM={m['ssim']:.6f}"
            )
            lines.append(
                f"{name}: {ps}, Top1={100*c['top1']:.3f}%, MacroF1(all14)={100*c['macro_f1']:.3f}%"
            )
    lines += ["", "分类器种子敏感性（同一恢复器r0_seed42，测试Top1）"]
    for domain in ["real", "unreal"]:
        for s in ["42", "43", "44"]:
            before = reports["blurred"]["metrics"][domain]["recognition"][s]["top1"]
            after = reports["r0_seed42"]["metrics"][domain]["recognition"][s]["top1"]
            sharp = reports["sharp_reference"]["metrics"][domain]["recognition"][s]["top1"]
            lines.append(
                f"{domain} classifier{s}: input={100*before:.3f}%, restored={100*after:.3f}%, reference={100*sharp:.3f}%"
            )
    lines += ["", "二、成对消融差值与源视频bootstrap 95%区间（左侧方法减对照）"]
    for name, domains in comparisons.items():
        lines.append(name)
        for domain, m in domains.items():
            for key, v in m.items():
                scale = 100 if "fraction" in key else 1
                ci = [x * scale for x in v["cluster_95_ci"]]
                lines.append(
                    f"  {domain} {key}: {v['delta']*scale:.5f}, CI=[{ci[0]:.5f},{ci[1]:.5f}]"
                )
    lines += [
        "",
        "三、恢复微调种子42/43/44均值与样本标准差（并非全流程预训练种子独立重复）",
        json.dumps(seed, indent=2),
        "",
        "四、先验覆盖率与观测缺口",
        json.dumps(coverage, indent=2),
        "",
        "五、固定候选框完整计分（每10帧评估一次，跟踪器逐帧更新；不丢弃误检/漏检）",
    ]
    for name, r in pipeline["methods"].items():
        for domain in ["real", "unreal"]:
            m = r[domain]
            lines.append(
                f"{name} {domain}: AP50={100*m['ap50']:.3f}%, AP50:95={100*m['ap50_95']:.3f}%, P={100*m['precision_at_025']:.3f}%, R={100*m['recall_at_025']:.3f}%, F1={100*m['f1_at_025']:.3f}%, GT={m['gt']}, TP={m['tp']}, FP={m['fp']}, FN={m['fn']}"
            )
    lines += [
        "",
        "完整计分F1差值的成对源视频bootstrap（数值为比例）",
        json.dumps(pipeline.get("paired_f1_bootstrap", {}), indent=2),
    ]
    lines += [
        "",
        "计分约定：101个召回采样点、GT存在类别平均、检测阈值0.25、最多8个跟踪候选；分类分数为检测置信度乘分类概率。没有声称完全等同COCO官方面积/忽略/maxDet协议。",
        "native_detector_top8与跟踪恢复管线候选框不同，只作检测器参照；恢复效果应在同候选框方法之间比较。",
        "",
        "六、外部参照与结论边界",
        "Restormer使用作者官方GoPro预训练权重，无CURE微调；训练数据/模型容量不同，只是零样本迁移参考，不能据此声称公平超越SOTA。",
        "官方来源：https://github.com/swz30/Restormer/releases/tag/v1.0；固定代码提交与SHA见external/restormer/provenance.json。",
        "MacroF1(all14)对无定义类别记零；CSV另列有GT支持类别的MacroF1。",
        "速度/不确定性/固定可靠性额外对照属于同检查点推理敏感性，不等同独立重训组件消融。",
        "Bootstrap反映测试源抽样，不代表训练种子或未见场景的全部不确定性；区间未经多重比较校正，不能作为确认性显著性声明。",
        "当前数据、紧凑架构、类别映射与论文原始实验不等同；正结果、零收益、负结果均保留，不宣称论文全结论已复现。",
        "",
        "交付：weights中包含指导、r0、识别损失、对照、频域删支、重复种子、14类分类器及检测器权重。",
        "默认restorer.pt是验证选中的guided方法，非按测试结果选择的全局最佳模型。",
        "所有选模候选分数见evaluation/selection.json；原始逐ROI预测、漏检/误检、训练状态与日志保留。",
    ]
    (out / "RESULTS_ZH.txt").write_text("\n".join(lines), encoding="utf-8")
    os.environ.setdefault("MPLCONFIGDIR", str((out / "mpl_config").resolve()))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    names = [
        "blurred",
        "r0_seed42",
        "spatial_only",
        "recognition_ce",
        "recognition_control",
        "guided",
        "guidance_retrained_zero",
        "restormer_gopro_transfer",
    ]
    labels = [
        "Blurred",
        "R0",
        "No spectral",
        "CE workflow (init retained)",
        "CE control",
        "Guided",
        "Guide control",
        "Restormer transfer",
    ]
    for i, domain in enumerate(["real", "unreal"]):
        for j, key in enumerate(["psnr_db", "top1"]):
            vals = [
                (
                    reports[n]["metrics"][domain][key]
                    if key == "psnr_db"
                    else 100 * reports[n]["metrics"][domain]["recognition"]["42"]["top1"]
                )
                for n in names
            ]
            axes[i, j].bar(
                np.arange(len(names)), vals, color=["gray"] + ["steelblue"] * 6 + ["darkorange"]
            )
            axes[i, j].set_xticks(np.arange(len(names)), labels, rotation=35, ha="right")
            axes[i, j].set_ylabel("PSNR (dB)" if j == 0 else "Top1 (%)")
            axes[i, j].set_title(domain)
            axes[i, j].grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Exploratory CURE synthetic exposure: ROI metrics (different-training transfer reference in orange)"
    )
    fig.tight_layout()
    fig.savefig(out / "roi_metrics.png", dpi=160)
    plt.close(fig)
    (out / "COMPLETED.json").write_text(json.dumps(dict(completed=True, weight_files=len(entries))))
    print("DELIVERED", out, flush=True)


if __name__ == "__main__":
    main()
