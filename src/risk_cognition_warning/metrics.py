from __future__ import annotations

from typing import Dict, Iterable, List, Optional
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    roc_auc_score,
)

warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return float("nan")
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (y_prob >= lo) & (y_prob < hi if hi < 1.0 else y_prob <= hi)
        if not np.any(mask):
            continue
        conf = float(np.mean(y_prob[mask]))
        acc = float(np.mean(y_true[mask]))
        ece += (np.sum(mask) / n) * abs(acc - conf)
    return float(ece)


def _safe_metric(fn, default=np.nan):
    try:
        return float(fn())
    except Exception:
        return float(default)


def classification_metrics(
    y_level: Iterable[int],
    y_score: Iterable[float],
    pred_level: Optional[Iterable[int]] = None,
    pred_score: Optional[Iterable[float]] = None,
) -> Dict[str, float]:
    y_level = np.asarray(list(y_level)).astype(int)
    y_score = np.asarray(list(y_score)).astype(float)
    if pred_score is None:
        pred_score = y_score
    pred_score = np.asarray(list(pred_score)).astype(float)
    if pred_level is None:
        pred_level = np.digitize(pred_score, [0.25, 0.50, 0.75]).astype(int)
    else:
        pred_level = np.asarray(list(pred_level)).astype(int)
    y_bin = (y_level >= 2).astype(int)
    p_bin = np.clip(pred_score, 0.0, 1.0)
    pred_bin = (p_bin >= 0.50).astype(int)
    return {
        "Accuracy": _safe_metric(lambda: accuracy_score(y_level, pred_level)),
        "Balanced Accuracy": _safe_metric(lambda: balanced_accuracy_score(y_level, pred_level)),
        "Macro-F1": _safe_metric(lambda: f1_score(y_level, pred_level, average="macro")),
        "AUROC": _safe_metric(lambda: roc_auc_score(y_bin, p_bin)),
        "AUPRC": _safe_metric(lambda: average_precision_score(y_bin, p_bin)),
        "MAE": _safe_metric(lambda: mean_absolute_error(y_score, pred_score)),
        "RMSE": _safe_metric(lambda: mean_squared_error(y_score, pred_score, squared=False)),
        "Brier": _safe_metric(lambda: brier_score_loss(y_bin, p_bin)),
        "ECE": expected_calibration_error(y_bin, p_bin),
        "Positive Rate": float(np.mean(y_bin)) if len(y_bin) else np.nan,
        "N": int(len(y_level)),
    }


def bootstrap_ci(
    y_level: np.ndarray,
    y_score: np.ndarray,
    pred_level: np.ndarray,
    pred_score: np.ndarray,
    iters: int,
    seed: int,
) -> Dict[str, float]:
    base = classification_metrics(y_level, y_score, pred_level, pred_score)
    if iters <= 0 or len(y_level) < 5:
        return {**base, **{f"{k} 95% CI": "" for k in base if k not in ["N"]}}
    rng = np.random.default_rng(seed)
    metric_values: Dict[str, List[float]] = {k: [] for k in base if k not in ["N"]}
    n = len(y_level)
    for _ in range(iters):
        idx = rng.integers(0, n, size=n)
        vals = classification_metrics(y_level[idx], y_score[idx], pred_level[idx], pred_score[idx])
        for k in metric_values:
            if np.isfinite(vals[k]):
                metric_values[k].append(vals[k])
    out = dict(base)
    for k, vals in metric_values.items():
        if vals:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            out[f"{k} 95% CI"] = f"[{lo:.3f}, {hi:.3f}]"
            out[f"{k} Std"] = float(np.std(vals))
        else:
            out[f"{k} 95% CI"] = ""
            out[f"{k} Std"] = np.nan
    return out


def warning_metrics(samples: pd.DataFrame, tau_values: Iterable[float], prob_columns: Dict[float, str], method: str) -> pd.DataFrame:
    rows = []
    for tau in tau_values:
        label_col = f"warning_label_tau_{tau:g}s"
        valid_col = f"warning_valid_tau_{tau:g}s"
        lead_col = f"lead_time_tau_{tau:g}s"
        prob_col = prob_columns.get(float(tau))
        if prob_col is None or prob_col not in samples.columns or label_col not in samples.columns:
            rows.append({"method": method, "tau_s": tau, "N": 0})
            continue
        valid = samples[valid_col].astype(bool) if valid_col in samples.columns else pd.Series(True, index=samples.index)
        sub = samples[valid].copy()
        if sub.empty:
            rows.append(
                {
                    "method": method,
                    "tau_s": tau,
                    "N": 0,
                    "precision": np.nan,
                    "recall": np.nan,
                    "F1": np.nan,
                    "AUROC": np.nan,
                    "AUPRC": np.nan,
                    "false_alarm_rate": np.nan,
                    "miss_rate": np.nan,
                    "mean_lead_time_s": np.nan,
                    "early_warning_success_rate": np.nan,
                }
            )
            continue
        y = sub[label_col].astype(int).to_numpy()
        p = np.clip(sub[prob_col].astype(float).to_numpy(), 0.0, 1.0)
        pred = (p >= 0.5).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        cm = confusion_matrix(y, pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        lead = sub.loc[(pred == 1) & (y == 1), lead_col].dropna()
        rows.append(
            {
                "method": method,
                "tau_s": tau,
                "N": int(len(sub)),
                "precision": float(precision),
                "recall": float(recall),
                "F1": float(f1),
                "AUROC": _safe_metric(lambda: roc_auc_score(y, p)),
                "AUPRC": _safe_metric(lambda: average_precision_score(y, p)),
                "false_alarm_rate": float(fp / max(fp + tn, 1)),
                "miss_rate": float(fn / max(fn + tp, 1)),
                "mean_lead_time_s": float(lead.mean()) if len(lead) else np.nan,
                "early_warning_success_rate": float(tp / max(int(np.sum(y == 1)), 1)),
            }
        )
    return pd.DataFrame(rows)


def write_table(df: pd.DataFrame, csv_path, tex_path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    try:
        df.to_latex(tex_path, index=False, float_format="%.3f")
    except Exception:
        tex_path.write_text(df.to_csv(index=False), encoding="utf-8")
