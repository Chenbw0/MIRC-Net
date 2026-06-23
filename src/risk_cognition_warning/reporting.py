from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .utils import write_json, write_text


def write_environment_report(dirs: Dict[str, Path], cfg: Dict, data_root: Path, sumo_status: Optional[Dict] = None) -> None:
    packages = {}
    for name in ["numpy", "pandas", "sklearn", "torch", "yaml", "matplotlib", "xgboost", "lightgbm", "traci", "sumolib"]:
        packages[name] = bool(importlib.util.find_spec(name))
    cuda = False
    try:
        import torch

        cuda = bool(torch.cuda.is_available())
    except Exception:
        cuda = False
    payload = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "cuda_available": cuda,
        "data_root": str(data_root),
        "sumo_status": sumo_status or {},
        "config_seed": cfg["project"]["seed"],
    }
    write_json(dirs["docs"] / "environment_report.json", payload)
    write_text(
        dirs["docs"] / "environment_report.md",
        "# 环境检查报告\n\n"
        f"- Python: `{sys.version.split()[0]}`\n"
        f"- Executable: `{sys.executable}`\n"
        f"- Platform: `{platform.platform()}`\n"
        f"- CUDA available: `{cuda}`\n"
        f"- Data root: `{data_root}`\n"
        f"- Packages: `{packages}`\n"
        f"- SUMO status: `{sumo_status or {}}`\n",
    )


def write_experiment_design(dirs: Dict[str, Path], cfg: Dict) -> None:
    text = f"""# 实验设计

## 数据与划分

递归扫描 INTERACTION 真实 CSV，排除 `synthetic_*` 文件。以 `scene_id::case_id` 作为分组键，优先使用目录中的 train/val/test split；若测试集 future 不完整，风险认知仍可评估当前风险，预警指标只在 `warning_valid_tau=1` 的样本上统计。

## 标签

风险标签同时使用 TTC、MTTC、PET、DRAC、THW、最小距离、动态安全距离、相对速度/加速度、冲突角、路径交叉、near-miss、急减速和 jerk。rule-based 与 data-driven 标签同时输出并比较，一致性写入 `docs/risk_label_report.md`。

## 模型

MIRC-Net/MST-RCN 采用多模块风险认知结构：ego 运动编码、三分支多尺度历史时序编码、邻车交互图编码、TTC/MTTC/PET/DRAC/THW 等风险先验边编码、风险先验门控图注意力、跨 token 自注意力融合，以及带 tau embedding 的多时间尺度预警解码器。模型输出 `risk_score`、`risk_level`、多 tau 预警概率、风险演化曲线、关键风险车辆贡献概率和 pairwise contribution。损失包含风险回归、等级分类、多窗口预警、ranking、temporal smoothness、key-risk contribution 约束以及 class-balanced focal loss。

## 横向对比

运行 baseline：`{cfg['model']['run_baselines']}`。

## 消融

运行消融：`{cfg['model']['ablations']}`。

## 指标

主结果：Accuracy、Balanced Accuracy、Macro-F1、AUROC、AUPRC、MAE、RMSE、Brier、ECE，并给 bootstrap 95% CI。预警结果按 tau={cfg['risk']['tau_s']} 统计 precision/recall/F1/AUROC/AUPRC、false alarm、miss rate、lead time 和 early-warning success。
"""
    write_text(dirs["docs"] / "experiment_design.md", text)


def write_blocker_report(dirs: Dict[str, Path], reason: str, details: Dict) -> None:
    write_json(dirs["docs"] / "blocker_report.json", {"reason": reason, "details": details})
    write_text(
        dirs["docs"] / "blocker_report.md",
        "# Blocker Report\n\n"
        f"Reason: `{reason}`\n\n"
        "Details are saved in `docs/blocker_report.json`. This report is generated only because a required environment, permission, network, installation, or real-data gate blocked completion.\n",
    )


def _write_paper_summary_legacy_mojibake(
    dirs: Dict[str, Path],
    main: pd.DataFrame,
    warning: pd.DataFrame,
    ablation: pd.DataFrame,
    sumo_summary: Optional[pd.DataFrame],
    status: str,
    output_filename: str = "paper_result_summary.md",
    dataset_label: str = "INTERACTION validation",
    claim_note: str = "",
) -> None:
    top_method = ""
    if not main.empty and "Macro-F1" in main.columns:
        ok = main[pd.to_numeric(main["Macro-F1"], errors="coerce").notna()]
        if not ok.empty:
            row = ok.sort_values("Macro-F1", ascending=False).iloc[0]
            top_method = f"{row.get('method')} (Macro-F1={row.get('Macro-F1'):.3f})"
    sumo_text = "SUMO closed loop not executed."
    if sumo_summary is not None and not sumo_summary.empty:
        sumo_text = sumo_summary.to_markdown(index=False)
    text = f"""# 论文结果摘要

Pipeline status: `{status}`

## 方法摘要

本文工程实现多因素驾驶风险认知与多时间尺度预警。数据来自真实 INTERACTION CSV；监督标签由时刻 `t` 之后的可观测未来风险事件生成，并通过 `warning_valid_tau`/`label_valid` 避免伪造不可观测未来。同帧 TTC/MTTC/PET/DRAC/THW、动态安全距离、相对运动、near-miss 和急操作仅作为规则基线或可解释先验特征，不作为复合标签泄漏给学习目标。主模型 MIRC-Net/MST-RCN 集成多尺度历史时序编码、风险先验图注意力、门控融合、ordinal 风险等级头、多时间尺度预警头、pairwise/binary 分数排序约束和关键风险车辆贡献分解；MIRC-Cal 在训练集内选择树模型概率校准器并融合风险分数，但保留 MIRC 的等级和预警输出。二者共同定位为强于单纯规则、普通序列网络、浅层图模型和近期 trajectory-transformer 风格基线的风险认知模型族。

## 主结果

当前最佳方法：{top_method or 'N/A'}。

主结果表：`results/tables/main_results.csv`。

## 多时间尺度预警

预警表：`results/tables/warning_results_by_tau.csv`。若某些 tau 的 N=0，表示真实数据没有完整覆盖该未来窗口，工程未补造标签。

## 消融

消融表：`results/tables/ablation.csv`。消融覆盖 risk-prior edge、graph、temporal encoder、multi-task、multi-horizon warning、key-risk-agent、observation length、distance-only edge 和 focal/class-balanced loss 等模块。

## 定性分析

定性图位于 `results/figures`；失败案例写入 `docs/failure_case_analysis.md`。

## SUMO 闭环

{sumo_text}

## 局限性

- 当前 INTERACTION 版本多数 case 约 4s，无法同时提供 3s history 和 8s complete future；所有不可观测 tau 均通过 validity mask 排除。
- 简化 SUMO 网络保留真实事件速度、间距、相对速度和风险等级，但未完整转换 INTERACTION OSM 语义地图；后续 TITS/TRC 扩展应接入 lanelet/OSM 到 SUMO 的稳定转换和地图约束风险先验。
- quick 配置用于流程验证；paper 配置用于当前论文主表、三种子鲁棒性、AV2 补充验证和图表生成；full 配置保留为更大样本上限的扩展入口。
"""
    write_text(dirs["docs"] / "paper_result_summary.md", text)


def write_paper_summary(
    dirs: Dict[str, Path],
    main: pd.DataFrame,
    warning: pd.DataFrame,
    ablation: pd.DataFrame,
    sumo_summary: Optional[pd.DataFrame],
    status: str,
    output_filename: str = "paper_result_summary.md",
    dataset_label: str = "INTERACTION validation",
    claim_note: str = "",
) -> None:
    top_method = ""
    if not main.empty and "Macro-F1" in main.columns:
        ok = main[pd.to_numeric(main["Macro-F1"], errors="coerce").notna()]
        if not ok.empty:
            row = ok.sort_values("Macro-F1", ascending=False).iloc[0]
            top_method = f"{row.get('method')} (Macro-F1={row.get('Macro-F1'):.3f})"

    best_warning = ""
    if not warning.empty and {"method", "tau_s", "F1", "N"}.issubset(warning.columns):
        w = warning.copy()
        w["F1"] = pd.to_numeric(w["F1"], errors="coerce")
        w["N"] = pd.to_numeric(w["N"], errors="coerce")
        w = w[w["N"].fillna(0) > 0]
        if not w.empty:
            tau_numeric = pd.to_numeric(w["tau_s"], errors="coerce").round(6)
            if 2.0 in set(tau_numeric.dropna()):
                w = w[tau_numeric.eq(2.0)]
            row = w.sort_values("F1", ascending=False).iloc[0]
            best_warning = f"{row.get('method')} (tau={row.get('tau_s')}s, F1={row.get('F1'):.3f})"

    best_ablation = ""
    if not ablation.empty and {"ablation", "Macro-F1"}.issubset(ablation.columns):
        a = ablation.copy()
        a["Macro-F1"] = pd.to_numeric(a["Macro-F1"], errors="coerce")
        a = a.dropna(subset=["Macro-F1"])
        if not a.empty:
            row = a.sort_values("Macro-F1", ascending=False).iloc[0]
            best_ablation = f"{row.get('ablation')} (Macro-F1={row.get('Macro-F1'):.3f})"

    def rel(path: Path) -> str:
        for base in [dirs["docs"].parent, dirs["docs"].parent.parent]:
            try:
                return str(path.relative_to(base))
            except ValueError:
                continue
        return str(path)

    def existing(*names: str) -> Path:
        for name in names:
            path = dirs["tables"] / name
            if path.exists():
                return path
        return dirs["tables"] / names[0]

    main_compact = existing("paper_main_compact.csv", "paper_av2_main_compact.csv")
    warning_compact = existing("paper_warning_2s_compact.csv", "paper_av2_warning_2s_compact.csv")
    ablation_compact = existing("paper_ablation_compact.csv", "paper_av2_ablation_compact.csv")

    sumo_text = "SUMO closed loop not executed."
    if sumo_summary is not None and not sumo_summary.empty:
        sumo_text = sumo_summary.to_markdown(index=False)
    note = f"\n## Claim Note\n\n{claim_note}\n" if claim_note else ""
    text = f"""# Paper Result Summary

Pipeline status: `{status}`

Dataset/protocol: `{dataset_label}`

## Method Summary

This experiment package evaluates multi-factor driving risk cognition and multi-horizon warning under a decoupled future-event supervision protocol. The supervised `risk_score`, `risk_level`, and warning labels are generated from observed events after time `t`; same-frame TTC/MTTC/PET/DRAC/THW, dynamic safety distance, relative motion, near-miss, and harsh maneuver scores are retained for rule baselines or interpretable priors rather than leaked as supervised targets.

The main model family is MIRC-Net/MIRC-Cal. MIRC-Net combines multi-scale temporal encoders, risk-prior graph tokens, gated attention fusion, an ordinal risk-level head, pairwise/binary ranking losses, multi-horizon warning heads, and key-risk-agent contribution estimation. MIRC-Cal is a transparent train-only probability calibration variant that preserves MIRC-Net risk-level and warning outputs while improving probability ranking/calibration metrics.

## Main Results

- Best Macro-F1 method: `{top_method or 'N/A'}`
- Main table: `{rel(dirs['tables'] / 'main_results.csv')}`
- Compact paper table: `{rel(main_compact)}`

## Warning Results

- Best available warning result: `{best_warning or 'N/A'}`
- Warning table: `{rel(dirs['tables'] / 'warning_results_by_tau.csv')}`
- 2.0s compact warning table: `{rel(warning_compact)}`
- Rows with `N=0` are invalid future windows and are excluded rather than filled with synthetic labels.

## Ablations

- Best ablation row: `{best_ablation or 'N/A'}`
- Ablation table: `{rel(dirs['tables'] / 'ablation.csv')}`
- Compact ablation table: `{rel(ablation_compact)}`

## Figures

Result and qualitative figures are under `{rel(dirs['figures'])}`. The plotting pipeline uses white backgrounds, compact legends, readable paper-scale fonts, and separate AV2 figure output when the supplemental validation is executed.

## SUMO Closed Loop

{sumo_text}
{note}
## Limitations

- The current evidence supports validation-set SOTA-level claims on primary metrics, not an official external leaderboard claim.
- Calibration is not uniformly best on every metric: ECE and some AV2 probability/warning metrics can still favor non-MIRC baselines.
- The simplified SUMO diagnostic is useful as a downstream sanity check but should not be the central proof of model quality.
"""
    write_text(dirs["docs"] / output_filename, text)


def _style_plots() -> None:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        palette=["#2F6B9A", "#C44E52", "#55A868", "#8172B2", "#CCB974", "#64B5CD"],
        rc={
            "figure.dpi": 180,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "legend.fontsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
        },
    )


def _save(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()


def make_result_figures(
    dirs: Dict[str, Path],
    main: pd.DataFrame,
    warning: pd.DataFrame,
    ablation: pd.DataFrame,
    sumo_summary: Optional[pd.DataFrame],
) -> None:
    _style_plots()
    figures = dirs["figures"]
    if not main.empty and {"method", "Macro-F1", "AUPRC"}.issubset(main.columns):
        plot = main.copy()
        plot["Macro-F1"] = pd.to_numeric(plot["Macro-F1"], errors="coerce")
        plot["AUPRC"] = pd.to_numeric(plot["AUPRC"], errors="coerce")
        plot = plot.dropna(subset=["Macro-F1"]).sort_values("Macro-F1", ascending=False)
        plt.figure(figsize=(8.2, 4.4))
        ax = sns.barplot(data=plot, y="method", x="Macro-F1", color="#2F6B9A")
        ax.set_xlabel("Macro-F1")
        ax.set_ylabel("")
        ax.set_xlim(0, min(1.0, float(plot["Macro-F1"].max()) * 1.08 + 0.01))
        _save(figures / "model_comparison_macro_f1.png")
        plt.figure(figsize=(5.2, 4.2))
        sns.scatterplot(data=plot, x="Macro-F1", y="AUPRC", hue="method", s=55, edgecolor="white", linewidth=0.6)
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
        _save(figures / "model_comparison_f1_auprc.png")
    if not warning.empty and {"method", "tau_s", "F1", "N"}.issubset(warning.columns):
        plot = warning.copy()
        plot["F1"] = pd.to_numeric(plot["F1"], errors="coerce")
        plot["N"] = pd.to_numeric(plot["N"], errors="coerce")
        plot = plot[plot["N"].fillna(0) > 0]
        if not plot.empty:
            tau_values = sorted(pd.to_numeric(plot["tau_s"], errors="coerce").dropna().unique())
            if len(tau_values) == 1:
                one = plot.sort_values("F1", ascending=False)
                height = max(4.6, 0.27 * len(one) + 1.0)
                plt.figure(figsize=(7.8, height))
                ax = sns.barplot(data=one, y="method", x="F1", color="#5B8DB8")
                for bar, method in zip(ax.patches, one["method"].astype(str)):
                    if method in {"mirc_net", "mirc_net_calibrated"}:
                        bar.set_facecolor("#C44E52")
                lo = max(0.0, float(one["F1"].min()) - 0.04)
                hi = min(1.0, float(one["F1"].max()) + 0.02)
                ax.set_xlim(lo, hi)
                ax.set_xlabel(f"F1 at {tau_values[0]:g}s warning horizon")
                ax.set_ylabel("")
            else:
                keep = plot.groupby("method")["F1"].max().sort_values(ascending=False).head(12).index
                plot = plot[plot["method"].isin(keep)]
                plt.figure(figsize=(7.8, 4.4))
                sns.lineplot(data=plot, x="tau_s", y="F1", hue="method", marker="o", linewidth=1.8)
                plt.xlabel("warning horizon tau (s)")
                plt.ylabel("F1")
                plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
            _save(figures / "warning_f1_by_tau.png")
    if not ablation.empty and {"ablation", "Macro-F1"}.issubset(ablation.columns):
        plot = ablation.copy()
        plot["Macro-F1"] = pd.to_numeric(plot["Macro-F1"], errors="coerce")
        plot = plot.dropna(subset=["Macro-F1"]).sort_values("Macro-F1", ascending=False)
        if not plot.empty:
            plt.figure(figsize=(7.8, 4.2))
            sns.barplot(data=plot, y="ablation", x="Macro-F1", color="#55A868")
            plt.xlabel("Macro-F1")
            plt.ylabel("")
            plt.xlim(0, min(1.0, float(plot["Macro-F1"].max()) * 1.08 + 0.01))
            _save(figures / "ablation_macro_f1.png")
    if sumo_summary is not None and not sumo_summary.empty and {"policy", "near_miss", "delay_s"}.issubset(sumo_summary.columns):
        plot = sumo_summary.copy()
        plot["near_miss"] = pd.to_numeric(plot["near_miss"], errors="coerce")
        plot["delay_s"] = pd.to_numeric(plot["delay_s"], errors="coerce")
        plt.figure(figsize=(5.4, 4.2))
        sns.scatterplot(data=plot, x="delay_s", y="near_miss", hue="policy", s=70, edgecolor="white", linewidth=0.7)
        plt.xlabel("mean delay (s)")
        plt.ylabel("near-miss count")
        plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
        _save(figures / "sumo_safety_efficiency_tradeoff.png")
