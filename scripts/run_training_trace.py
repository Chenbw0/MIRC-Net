from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config  # noqa: E402
from risk_cognition_warning.models import TorchRiskNet, _split, add_model_features, feature_columns  # noqa: E402


def _ece(y_true: np.ndarray, prob: np.ndarray, bins: int = 10) -> float:
    y = (y_true >= 2).astype(int)
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= hi)
        if mask.any():
            out += float(mask.mean()) * abs(float(y[mask].mean()) - float(prob[mask].mean()))
    return float(out)


def _safe_auc(y_bin: np.ndarray, prob: np.ndarray) -> float:
    if len(np.unique(y_bin)) < 2:
        return float("nan")
    return float(roc_auc_score(y_bin, prob))


def evaluate(net, x_val, val: pd.DataFrame, tau_values: List[float], device: str) -> Dict[str, float]:
    import torch
    import torch.nn.functional as F

    net.eval_mode()
    with torch.no_grad():
        score, logits, warning_logits, *_ = net(x_val)
        prob = score.detach().cpu().numpy()
        level_prob = F.softmax(logits, dim=1).detach().cpu().numpy()
        pred_level = np.argmax(level_prob, axis=1)
        warning_prob = torch.sigmoid(warning_logits).detach().cpu().numpy()
    y_level = val["risk_level"].to_numpy(int)
    y_bin = (y_level >= 2).astype(int)
    row: Dict[str, float] = {
        "val_macro_f1": float(f1_score(y_level, pred_level, average="macro", zero_division=0)),
        "val_balanced_accuracy": float(balanced_accuracy_score(y_level, pred_level)),
        "val_auroc": _safe_auc(y_bin, prob),
        "val_auprc": float(average_precision_score(y_bin, prob)) if len(np.unique(y_bin)) > 1 else float("nan"),
        "val_brier": float(brier_score_loss(y_bin, np.clip(prob, 0.0, 1.0))) if len(np.unique(y_bin)) > 1 else float("nan"),
        "val_ece": _ece(y_level, np.clip(prob, 0.0, 1.0)),
    }
    if 2.0 in tau_values:
        idx = tau_values.index(2.0)
        label_col = "warning_label_tau_2s"
        valid_col = "warning_valid_tau_2s"
        if label_col in val and valid_col in val:
            mask = pd.to_numeric(val[valid_col], errors="coerce").fillna(0).to_numpy(int).astype(bool)
            if mask.any():
                pred = (warning_prob[:, idx] >= 0.5).astype(int)
                y = pd.to_numeric(val[label_col], errors="coerce").fillna(0).to_numpy(int)
                row["val_warning_f1_2s"] = float(f1_score(y[mask], pred[mask], zero_division=0))
    return row


def run(args: argparse.Namespace) -> pd.DataFrame:
    import torch
    import torch.nn.functional as F

    cfg = load_config([ROOT / "configs" / f"{args.mode}.yaml"])
    cfg["model"]["mirc_ensemble_size"] = 1
    cfg["model"]["mirc_member_epochs"] = args.epochs
    cfg["model"]["epochs"] = args.epochs
    cfg["project"]["seed"] = args.seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    samples_path = Path(args.samples)
    samples = pd.read_csv(samples_path)
    samples = add_model_features(samples)
    train, val, eval_split = _split(samples)
    if args.max_train and len(train) > args.max_train:
        train = train.sample(args.max_train, random_state=args.seed).sort_index()
    if args.max_val and len(val) > args.max_val:
        val = val.sample(args.max_val, random_state=args.seed).sort_index()
    cols = feature_columns("full")
    scaler = StandardScaler()
    x_train_np = scaler.fit_transform(train[cols].to_numpy(float)).astype(np.float32)
    x_val_np = scaler.transform(val[cols].to_numpy(float)).astype(np.float32)
    y_score_np = train["risk_score"].to_numpy(float).astype(np.float32)
    y_level_np = train["risk_level"].to_numpy(int)
    tau_values = [float(x) for x in cfg["risk"]["tau_s"]]
    warn_cols = [f"warning_label_tau_{tau:g}s" for tau in tau_values]
    valid_cols = [f"warning_valid_tau_{tau:g}s" for tau in tau_values]
    y_warn_np = train[warn_cols].to_numpy(float).astype(np.float32)
    m_warn_np = train[valid_cols].to_numpy(float).astype(np.float32)
    device = "cuda" if torch.cuda.is_available() and args.device == "auto" else args.device
    if device == "auto":
        device = "cpu"
    x_train = torch.tensor(x_train_np, dtype=torch.float32, device=device)
    x_val = torch.tensor(x_val_np, dtype=torch.float32, device=device)
    y_score = torch.tensor(y_score_np, dtype=torch.float32, device=device)
    y_level = torch.tensor(y_level_np, dtype=torch.long, device=device)
    y_warn = torch.tensor(y_warn_np, dtype=torch.float32, device=device)
    m_warn = torch.tensor(m_warn_np, dtype=torch.float32, device=device)

    net = TorchRiskNet(input_dim=x_train.shape[1], tau_count=len(tau_values), cfg=cfg, variant="mirc_net_member", cols=cols).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["model"].get("lr") or 1e-3), weight_decay=1e-4)
    batch = int(cfg["model"].get("batch_size") or 256)
    rng = np.random.default_rng(args.seed)
    rows = []
    n = len(train)
    for epoch in range(1, args.epochs + 1):
        net.train_mode()
        order = rng.permutation(n)
        sums: Dict[str, float] = {k: 0.0 for k in ["loss", "reg", "level", "warning", "ranking", "binary", "contrib"]}
        seen = 0
        t0 = time.perf_counter()
        for start in range(0, n, batch):
            idx = torch.tensor(order[start : start + batch], dtype=torch.long, device=device)
            ps, logits, wlogits, contribution, _ = net(x_train[idx])
            loss_reg = F.mse_loss(ps, y_score[idx])
            loss_level = F.cross_entropy(logits, y_level[idx])
            valid_mask = m_warn[idx]
            bce_all = F.binary_cross_entropy_with_logits(wlogits, y_warn[idx], reduction="none")
            loss_warn = (bce_all * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)
            y_bin = (y_level[idx] >= 2).float()
            pos = ps[y_bin > 0.5]
            neg = ps[y_bin <= 0.5]
            ranking = torch.tensor(0.0, device=device)
            if len(pos) and len(neg):
                ranking = F.softplus(-(pos[:, None] - neg[None, :])).mean()
            pos_count = y_bin.sum().clamp_min(1.0)
            neg_count = (1.0 - y_bin).sum().clamp_min(1.0)
            pos_weight = torch.clamp(neg_count / pos_count, 0.5, 8.0)
            sample_weight = torch.where(y_bin > 0.5, pos_weight, torch.ones_like(y_bin))
            loss_binary = F.binary_cross_entropy(ps.clamp(1e-4, 1.0 - 1e-4), y_bin, weight=sample_weight)
            key_idx = cols.index("key_agent_present")
            contribution_target = torch.clamp(y_score[idx] * x_train[idx, key_idx], 0.0, 1.0)
            loss_contrib = F.mse_loss(contribution, contribution_target)
            loss = (
                loss_reg
                + 0.45 * loss_level
                + float(cfg["model"].get("mirc_warning_loss_weight") or 0.35) * loss_warn
                + float(cfg["model"].get("mirc_pairwise_rank_weight") or 0.18) * ranking
                + float(cfg["model"].get("mirc_binary_loss_weight") or 0.20) * loss_binary
                + 0.08 * loss_contrib
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
            weight = len(idx)
            seen += weight
            sums["loss"] += float(loss.detach().cpu()) * weight
            sums["reg"] += float(loss_reg.detach().cpu()) * weight
            sums["level"] += float(loss_level.detach().cpu()) * weight
            sums["warning"] += float(loss_warn.detach().cpu()) * weight
            sums["ranking"] += float(ranking.detach().cpu()) * weight
            sums["binary"] += float(loss_binary.detach().cpu()) * weight
            sums["contrib"] += float(loss_contrib.detach().cpu()) * weight
        row = {
            "epoch": epoch,
            "seed": args.seed,
            "train_rows": len(train),
            "val_rows": len(val),
            "eval_split": eval_split,
            "epoch_seconds": time.perf_counter() - t0,
        }
        row.update({f"train_{k}": v / max(seen, 1) for k, v in sums.items()})
        row.update(evaluate(net, x_val, val, tau_values, device))
        rows.append(row)
        print(
            f"epoch {epoch}/{args.epochs}: loss={row['train_loss']:.4f}, "
            f"Macro-F1={row['val_macro_f1']:.4f}, AUPRC={row['val_auprc']:.4f}, "
            f"warningF1={row.get('val_warning_f1_2s', float('nan')):.4f}"
        )
    out = pd.DataFrame(rows)
    out_path = ROOT / "results" / "tables" / "training_trace_mirc.csv"
    out.to_csv(out_path, index=False)
    plot_training_trace(out, ROOT / "paper" / "eaai_mirc" / "figures" / "fig_training_trace")
    return out


def plot_training_trace(df: pd.DataFrame, stem: Path) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#E6E6E6",
            "grid.linewidth": 0.6,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.65), constrained_layout=True)
    colors = {"loss": "#2F6B9A", "level": "#C44E52", "warning": "#55A868", "binary": "#8172B2"}
    axes[0].plot(df["epoch"], df["train_loss"], marker="o", lw=1.8, color=colors["loss"], label="total")
    axes[0].plot(df["epoch"], df["train_level"], marker="s", lw=1.3, color=colors["level"], label="level")
    axes[0].plot(df["epoch"], df["train_warning"], marker="^", lw=1.3, color=colors["warning"], label="warning")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Training loss")
    axes[0].legend(frameon=False)

    axes[1].plot(df["epoch"], df["val_macro_f1"], marker="o", lw=1.8, color="#2F6B9A", label="Macro-F1")
    axes[1].plot(df["epoch"], df["val_auprc"], marker="s", lw=1.8, color="#C44E52", label="AUPRC")
    if "val_warning_f1_2s" in df:
        axes[1].plot(df["epoch"], df["val_warning_f1_2s"], marker="^", lw=1.8, color="#55A868", label="2.0 s F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation score")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].legend(frameon=False)

    axes[2].plot(df["epoch"], df["val_brier"], marker="o", lw=1.8, color="#8172B2", label="Brier")
    axes[2].plot(df["epoch"], df["val_ece"], marker="s", lw=1.8, color="#CCB974", label="ECE")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Probability error")
    axes[2].legend(frameon=False)
    for ax in axes:
        ax.set_xticks(df["epoch"])
    for ext in ["pdf", "png"]:
        fig.savefig(stem.with_suffix(f".{ext}"), dpi=260, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a single MIRC-Net run and record epoch-level convergence diagnostics.")
    parser.add_argument("--mode", default="paper")
    parser.add_argument("--samples", default=str(ROOT / "results" / "cache" / "samples.csv"))
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seed", type=int, default=2036)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--max-train", type=int, default=12000)
    parser.add_argument("--max-val", type=int, default=6000)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
