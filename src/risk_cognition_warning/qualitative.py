from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

from .utils import write_text


def _set_plot_style() -> None:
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


def _proposed_col(df: pd.DataFrame) -> str:
    if "mirc_net_pred_score" in df.columns:
        return "mirc_net_pred_score"
    if "weighted_surrogate_pred_score" in df.columns:
        return "weighted_surrogate_pred_score"
    score_cols = [c for c in df.columns if c.endswith("_pred_score")]
    return score_cols[0] if score_cols else "risk_score"


def _savefig(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def make_confusion_matrix(pred: pd.DataFrame, figures: Path, proposed: str) -> Path:
    pred_level_col = proposed.replace("_pred_score", "_pred_level")
    if pred_level_col not in pred.columns:
        pred_level = np.digitize(pred[proposed].to_numpy(float), [0.25, 0.50, 0.75])
    else:
        pred_level = pd.to_numeric(pred[pred_level_col], errors="coerce")
        pred_level = pred_level.fillna(pd.Series(np.digitize(pred[proposed].to_numpy(float), [0.25, 0.50, 0.75]), index=pred.index))
        pred_level = pred_level.to_numpy(int)
    cm = confusion_matrix(pred["risk_level"].to_numpy(int), pred_level, labels=[0, 1, 2, 3])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0, 1, 2, 3], yticklabels=[0, 1, 2, 3])
    plt.xlabel("Predicted")
    plt.ylabel("True")
    path = figures / "confusion_matrix_proposed.png"
    _savefig(path)
    return path


def make_reliability(pred: pd.DataFrame, figures: Path, proposed: str) -> Path:
    y = (pred["risk_level"].to_numpy(int) >= 2).astype(int)
    p = np.clip(pred[proposed].to_numpy(float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, 11)
    xs, ys = [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (p >= lo) & (p < hi if hi < 1.0 else p <= hi)
        if mask.any():
            xs.append(float(p[mask].mean()))
            ys.append(float(y[mask].mean()))
    plt.figure(figsize=(5, 4))
    plt.plot([0, 1], [0, 1], color="0.6", linestyle="--", linewidth=1)
    plt.plot(xs, ys, marker="o", color="#1f77b4")
    plt.xlabel("Predicted probability")
    plt.ylabel("Observed high-risk rate")
    path = figures / "reliability_diagram_proposed.png"
    _savefig(path)
    return path


def make_heatmap(samples: pd.DataFrame, figures: Path) -> Path:
    plt.figure(figsize=(6, 5))
    sc = plt.scatter(samples["x"], samples["y"], c=samples["risk_score"], s=7, cmap="magma", alpha=0.65)
    plt.colorbar(sc, label="risk score")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    path = figures / "risk_heatmap_all_eval.png"
    _savefig(path)
    return path


def make_proposed_vs_ttc(pred: pd.DataFrame, figures: Path, proposed: str) -> Path:
    ttc_score = np.clip((3.0 - np.minimum(pred["ttc_s"].to_numpy(float), 99.0)) / 3.0, 0.0, 1.0)
    plt.figure(figsize=(5, 4))
    plt.scatter(ttc_score, pred[proposed], s=8, alpha=0.5)
    plt.xlabel("TTC rule score")
    plt.ylabel("Proposed score")
    path = figures / "proposed_vs_ttc.png"
    _savefig(path)
    return path


def make_key_agent_contribution(samples: pd.DataFrame, figures: Path) -> Path:
    sub = samples[samples["key_risk_agent"].fillna("").astype(str).ne("")].copy()
    if sub.empty:
        grouped = pd.DataFrame({"key_risk_agent": ["none"], "pairwise_risk_contribution": [0.0]})
    else:
        grouped = (
            sub.groupby("key_risk_agent", as_index=False)["pairwise_risk_contribution"]
            .mean()
            .sort_values("pairwise_risk_contribution", ascending=False)
            .head(15)
        )
    plt.figure(figsize=(7, 4))
    sns.barplot(data=grouped, x="key_risk_agent", y="pairwise_risk_contribution", color="#4C78A8")
    plt.xlabel("key risk agent")
    plt.ylabel("mean pairwise contribution")
    plt.xticks(rotation=45, ha="right")
    path = figures / "key_risk_agent_contribution.png"
    _savefig(path)
    return path


def make_case_figures(samples: pd.DataFrame, figures: Path, n_cases: int) -> List[Path]:
    paths: List[Path] = []
    high = samples.sort_values("risk_score", ascending=False)
    case_ids = list(dict.fromkeys(high["global_case_id"].tolist()))[:n_cases]
    for i, case_id in enumerate(case_ids, start=1):
        sub = samples[samples["global_case_id"].eq(case_id)].sort_values("timestamp_s")
        plt.figure(figsize=(6, 5))
        sc = plt.scatter(sub["x"], sub["y"], c=sub["risk_score"], s=14, cmap="magma", alpha=0.8)
        for track_id, tr in sub.groupby("track_id"):
            tr = tr.sort_values("timestamp_s")
            plt.plot(tr["x"], tr["y"], linewidth=0.8, alpha=0.45)
        plt.colorbar(sc, label="risk score")
        plt.xlabel("x (m)")
        plt.ylabel("y (m)")
        path = figures / f"high_risk_case_{i:02d}.png"
        _savefig(path)
        paths.append(path)
    return paths


def make_warning_timeline(pred: pd.DataFrame, figures: Path, proposed: str) -> Path:
    high = pred.sort_values("risk_score", ascending=False).head(1)
    if high.empty:
        path = figures / "warning_timeline_empty.png"
        plt.figure(figsize=(5, 2))
        plt.text(0.5, 0.5, "No samples", ha="center", va="center")
        _savefig(path)
        return path
    case_id = high["global_case_id"].iloc[0]
    track_id = high["track_id"].iloc[0]
    sub = pred[pred["global_case_id"].eq(case_id) & pred["track_id"].eq(track_id)].sort_values("timestamp_s")
    plt.figure(figsize=(8, 4))
    plt.plot(sub["timestamp_s"], sub["risk_score"], label="label score", linewidth=1.8)
    plt.plot(sub["timestamp_s"], sub[proposed], label="proposed", linewidth=1.8)
    tau_cols = [c for c in sub.columns if c.startswith(proposed.replace("_pred_score", "_warning_prob_tau_"))]
    for col in tau_cols[:3]:
        plt.plot(sub["timestamp_s"], sub[col], linestyle="--", linewidth=1, label=col.split("_tau_")[-1])
    plt.xlabel("time (s)")
    plt.ylabel("score/probability")
    plt.legend(fontsize=8)
    path = figures / "multi_horizon_warning_timeline.png"
    _savefig(path)
    return path


def run_qualitative(samples: pd.DataFrame, predictions: pd.DataFrame, cfg: Dict, dirs: Dict[str, Path], logger) -> List[Path]:
    _set_plot_style()
    figures = dirs["figures"]
    pred = predictions.loc[:, ~predictions.columns.duplicated()].copy()
    if "ttc_s" not in pred.columns:
        join_cols = ["sample_id", "split", "ttc_s", "mttc_s", "pet_s", "drac_mps2", "thw_s", "x", "y", "key_risk_agent"]
        pred = pred.merge(samples[join_cols].drop_duplicates(["sample_id", "split"]), on=["sample_id", "split"], how="left")
    proposed = _proposed_col(pred)
    paths: List[Path] = []
    paths.append(make_confusion_matrix(pred, figures, proposed))
    paths.append(make_reliability(pred, figures, proposed))
    paths.append(make_heatmap(samples, figures))
    paths.append(make_proposed_vs_ttc(pred, figures, proposed))
    paths.append(make_key_agent_contribution(samples, figures))
    paths.append(make_warning_timeline(pred, figures, proposed))
    case_paths = make_case_figures(samples, figures, int(cfg["qualitative"].get("high_risk_cases") or 20))
    paths.extend(case_paths)
    pred_level_col = proposed.replace("_pred_score", "_pred_level")
    if pred_level_col in pred.columns:
        pred_level = pd.to_numeric(pred[pred_level_col], errors="coerce")
        fallback_level = pd.Series(np.digitize(pred[proposed].to_numpy(float), [0.25, 0.50, 0.75]), index=pred.index)
        pred_bin = pred_level.fillna(fallback_level).astype(int) >= 2
    else:
        pred_bin = pred[proposed].astype(float) >= 0.5
    true_bin = pred["risk_level"].astype(int) >= 2
    failures = pred[pred_bin.ne(true_bin)].sort_values("risk_score", ascending=False)
    failure_cases = failures.head(int(cfg["qualitative"].get("failure_cases") or 10))
    lines = [
        "# 失败案例分析",
        "",
        f"- proposed column: `{proposed}`",
        f"- evaluated rows: `{len(pred)}`",
        f"- high-risk qualitative cases generated: `{len(case_paths)}`",
        f"- failure rows available: `{len(failures)}`",
        "",
        "## 失败案例清单",
        "",
    ]
    if failure_cases.empty:
        lines.append("当前 quick 子集未产生二分类不一致样本；full 实验应扩大样本后复核。")
    else:
        for i, (_, row) in enumerate(failure_cases.iterrows(), start=1):
            lines.append(
                f"{i}. scene/case `{row['global_case_id']}`, track `{row['track_id']}`, t={row['timestamp_s']:.2f}s, "
                f"risk_level={int(row['risk_level'])}, score={row['risk_score']:.3f}, proposed={row[proposed]:.3f}, "
                f"key_agent=`{row.get('key_risk_agent', '')}`."
            )
    lines.extend(
        [
            "",
            "## 已生成定性图",
            "",
            *[f"- `{p.relative_to(dirs['docs'].parent)}`" for p in paths],
            "",
            "## 解释",
            "",
            "失败样本主要用于定位两类问题：一是 TTC 分数低但横向冲突、DRAC 或安全距离异常导致的中高风险；二是模型概率偏高但真实 future validity 不足或邻车贡献弱导致的误报。论文结果中不应删除这些失败案例，而应作为局限性和后续地图约束增强的证据。",
        ]
    )
    write_text(dirs["docs"] / "failure_case_analysis.md", "\n".join(lines))
    logger.info("Qualitative figures generated: %s", len(paths))
    return paths
