from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from risk_cognition_warning.config import load_config, prepare_project_dirs
from risk_cognition_warning.models import TorchRiskNet, _split, add_model_features, feature_columns
from risk_cognition_warning.utils import set_seed, write_text


JETSON_BENCHMARK_SCRIPT = r'''#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch


def percentile(values, q):
    if not values:
        return float("nan")
    arr = sorted(values)
    idx = min(len(arr) - 1, max(0, int(round((q / 100.0) * (len(arr) - 1)))))
    return float(arr[idx])


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak_memory_mb(device):
    if device.type != "cuda":
        return 0.0
    return float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))


def benchmark(model, x_all, device, batch_size, repeats, warmup, ensemble_passes):
    n = int(x_all.shape[0])
    if n == 0:
        raise RuntimeError("No benchmark inputs found.")
    rng = np.random.default_rng(2026 + batch_size + ensemble_passes)
    for _ in range(warmup):
        idx = rng.integers(0, n, size=batch_size)
        xb = torch.from_numpy(x_all[idx]).to(device)
        with torch.inference_mode():
            acc = None
            for _ in range(ensemble_passes):
                out = model(xb)[0]
                acc = out if acc is None else acc + out
        sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    latencies = []
    total_samples = 0
    t0 = time.perf_counter()
    for _ in range(repeats):
        idx = rng.integers(0, n, size=batch_size)
        xb = torch.from_numpy(x_all[idx]).to(device)
        start = time.perf_counter()
        with torch.inference_mode():
            acc = None
            for _ in range(ensemble_passes):
                out = model(xb)[0]
                acc = out if acc is None else acc + out
            _ = acc / float(ensemble_passes)
        sync(device)
        latencies.append((time.perf_counter() - start) * 1000.0)
        total_samples += batch_size
    elapsed = time.perf_counter() - t0
    return {
        "batch_size": batch_size,
        "ensemble_passes": ensemble_passes,
        "repeats": repeats,
        "latency_mean_ms": statistics.fmean(latencies),
        "latency_p50_ms": percentile(latencies, 50),
        "latency_p95_ms": percentile(latencies, 95),
        "latency_p99_ms": percentile(latencies, 99),
        "throughput_samples_s": float(total_samples / max(elapsed, 1e-9)),
        "fps_equivalent": float(1000.0 / max(statistics.fmean(latencies), 1e-9)),
        "peak_memory_mb": peak_memory_mb(device),
        "realtime_budget_ms": 100.0,
        "p95_meets_10hz": bool(percentile(latencies, 95) < 100.0),
    }


def main():
    parser = argparse.ArgumentParser(description="One-click Jetson runtime benchmark for MIRC-Net warning inference.")
    parser.add_argument("--package-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 4, 8, 16, 32])
    parser.add_argument("--ensemble-passes", nargs="+", type=int, default=[1, 3])
    parser.add_argument("--repeats", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=40)
    args = parser.parse_args()

    package = Path(args.package_dir)
    model_path = package / "weights" / "mirc_net_traced.pt"
    data_path = package / "data" / "runtime_inputs.npz"
    meta_path = package / "metadata.json"
    out_dir = package / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    payload = np.load(data_path)
    x_all = np.asarray(payload["x"], dtype=np.float32)
    model = torch.jit.load(str(model_path), map_location=device)
    model.eval()

    rows = []
    for passes in args.ensemble_passes:
        for batch in args.batch_sizes:
            rows.append(benchmark(model, x_all, device, batch, args.repeats, args.warmup, passes))
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    for row in rows:
        row.update(
            {
                "device": str(device),
                "platform": platform.platform(),
                "torch_version": torch.__version__,
                "cuda_available": bool(torch.cuda.is_available()),
                "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
                "model": "mirc_net_single" if row["ensemble_passes"] == 1 else f"mirc_net_ensemble{row['ensemble_passes']}_sequential",
                "source_dataset": metadata.get("source_dataset", ""),
                "feature_dim": metadata.get("feature_dim", ""),
            }
        )
    csv_path = out_dir / "jetson_runtime_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = out_dir / "jetson_runtime_summary.json"
    summary_path.write_text(json.dumps({"rows": rows, "metadata": metadata}, indent=2), encoding="utf-8")
    print(json.dumps({"csv": str(csv_path), "summary": str(summary_path), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
'''


RUN_SH = r'''#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 "$SCRIPT_DIR/run_jetson_benchmark.py" --package-dir "$SCRIPT_DIR" "$@"
'''


RUN_PS1 = r'''$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
python "$ScriptDir\run_jetson_benchmark.py" --package-dir "$ScriptDir" @args
'''


class MircTraceWrapper:
    def __init__(self, trained: TorchRiskNet):
        import torch
        import torch.nn as nn

        class _Wrapper(nn.Module):
            def __init__(self, source: TorchRiskNet):
                super().__init__()
                self.hidden = int(source.hidden)
                self.group_indices = source.group_indices
                self.encoders = source.encoders
                self.temporal_scales = source.temporal_scales
                self.temporal_gate = source.temporal_gate
                self.attn = source.attn
                self.graph_prior_gate = source.graph_prior_gate
                self.module_gate = source.module_gate
                self.single_fusion = source.single_fusion
                self.fusion = source.fusion
                self.residual_score = source.residual_score
                self.score_head = source.score_head
                self.level_head = source.level_head
                self.warning_decoder = source.warning_decoder
                self.contribution_head = source.contribution_head
                self.token_type = nn.Parameter(source.token_type.detach().clone())
                self.tau_embedding = nn.Parameter(source.tau_embedding.detach().clone())

            def _encode_group(self, x, name: str):
                idx = self.group_indices.get(name, [])
                if not idx:
                    return x.new_zeros((x.shape[0], self.hidden))
                return self.encoders[name](x[:, idx])

            def forward(self, x):
                ego = self._encode_group(x, "ego")
                temporal = self._encode_group(x, "temporal")
                graph = self._encode_group(x, "graph")
                risk = self._encode_group(x, "risk")
                scales = torch.cat([branch(temporal) for branch in self.temporal_scales], dim=1)
                temporal = temporal + self.temporal_gate(scales) * scales.view(x.shape[0], 3, self.hidden).mean(dim=1)
                prior = self.graph_prior_gate(torch.cat([graph, risk], dim=1))
                graph = graph + prior * risk
                tokens = torch.stack([ego, temporal, graph, risk], dim=1) + self.token_type.unsqueeze(0)
                attended, _ = self.attn(tokens, tokens, tokens)
                gate = self.module_gate(torch.cat([ego, temporal, graph, risk], dim=1)).unsqueeze(-1)
                adaptive_context = (tokens * gate).sum(dim=1)
                fused = (
                    self.fusion(attended.reshape(x.shape[0], -1))
                    + self.single_fusion(adaptive_context)
                    + self.residual_score(x)
                )
                contribution_context = torch.cat([attended[:, 2, :], attended[:, 3, :]], dim=1)
                score = torch.sigmoid(self.score_head(fused)).squeeze(-1)
                level = self.level_head(fused)
                horizon_tokens = fused.unsqueeze(1) + self.tau_embedding.unsqueeze(0)
                warning = torch.sigmoid(self.warning_decoder(horizon_tokens).squeeze(-1))
                contribution = torch.sigmoid(self.contribution_head(contribution_context)).squeeze(-1)
                return score, level, warning, contribution

        self.module = _Wrapper(trained)


def _train_deployment_model(
    train: pd.DataFrame,
    cols: List[str],
    tau_values: List[float],
    cfg: Dict,
    epochs: int,
    device: str,
) -> tuple[TorchRiskNet, StandardScaler, Dict[str, float]]:
    import torch
    import torch.nn.functional as F

    scaler = StandardScaler()
    x_train_np = scaler.fit_transform(train[cols].to_numpy(float)).astype(np.float32)
    y_score_np = train["risk_score"].to_numpy(float).astype(np.float32)
    y_level_np = train["risk_level"].to_numpy(int)
    warn_cols = [f"warning_label_tau_{tau:g}s" for tau in tau_values]
    valid_cols = [f"warning_valid_tau_{tau:g}s" for tau in tau_values]
    y_warn_np = train[warn_cols].to_numpy(float).astype(np.float32) if all(c in train for c in warn_cols) else np.zeros((len(train), len(tau_values)), dtype=np.float32)
    m_warn_np = train[valid_cols].to_numpy(float).astype(np.float32) if all(c in train for c in valid_cols) else np.zeros_like(y_warn_np)

    x_train = torch.tensor(x_train_np, dtype=torch.float32, device=device)
    y_score = torch.tensor(y_score_np, dtype=torch.float32, device=device)
    y_level = torch.tensor(y_level_np, dtype=torch.long, device=device)
    y_warn = torch.tensor(y_warn_np, dtype=torch.float32, device=device)
    m_warn = torch.tensor(m_warn_np, dtype=torch.float32, device=device)
    train_cfg = json.loads(json.dumps(cfg))
    train_cfg["model"]["mirc_ensemble_size"] = 1
    train_cfg["model"]["mirc_member_epochs"] = epochs
    net = TorchRiskNet(input_dim=x_train.shape[1], tau_count=len(tau_values), cfg=train_cfg, variant="mirc_net_member", cols=cols).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=float(cfg["model"].get("lr") or 1e-3), weight_decay=1e-4)
    counts = np.bincount(y_level_np, minlength=4).astype(float)
    weights = counts.sum() / np.maximum(counts, 1.0)
    weights = weights / weights.mean()
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    batch = int(cfg["model"].get("batch_size") or 128)
    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    n = len(train)
    loss_last = 0.0
    for _ in range(epochs):
        net.train_mode()
        order = rng.permutation(n)
        for start in range(0, n, batch):
            idx = torch.tensor(order[start : start + batch], dtype=torch.long, device=device)
            ps, logits, wlogits, contribution, _ = net(x_train[idx])
            loss_reg = F.mse_loss(ps, y_score[idx])
            ce = F.cross_entropy(logits, y_level[idx], weight=class_weights)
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
            binary_score_loss = F.binary_cross_entropy(ps.clamp(1e-4, 1.0 - 1e-4), y_bin, weight=sample_weight)
            key_col = cols.index("key_agent_present") if "key_agent_present" in cols else None
            contribution_target = y_score[idx] * (x_train[idx, key_col] if key_col is not None else 1.0)
            contribution_target = torch.clamp(contribution_target, 0.0, 1.0)
            loss_contrib = F.mse_loss(contribution, contribution_target)
            loss = loss_reg + 0.45 * ce + 0.35 * loss_warn + 0.18 * ranking + 0.20 * binary_score_loss + 0.08 * loss_contrib
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_last = float(loss.detach().cpu())
    net.eval_mode()
    return net, scaler, {"train_loss_last": loss_last, "train_rows": float(len(train)), "epochs": float(epochs)}


def _evaluate_exported_model(net: TorchRiskNet, scaler: StandardScaler, test: pd.DataFrame, cols: List[str], tau_values: List[float], device: str) -> Dict[str, float]:
    import torch
    import torch.nn.functional as F

    x = scaler.transform(test[cols].to_numpy(float)).astype(np.float32)
    xt = torch.tensor(x, dtype=torch.float32, device=device)
    net.eval_mode()
    with torch.no_grad():
        ps, logits, wlogits, _, _ = net(xt)
        prob = ps.detach().cpu().numpy()
        pred_level = np.argmax(F.softmax(logits, dim=1).detach().cpu().numpy(), axis=1)
        warning_prob = torch.sigmoid(wlogits).detach().cpu().numpy()
    y_level = test["risk_level"].to_numpy(int)
    macro_f1 = f1_score(y_level, pred_level, average="macro")
    out = {"eval_rows": float(len(test)), "macro_f1": float(macro_f1)}
    for i, tau in enumerate(tau_values):
        label_col = f"warning_label_tau_{tau:g}s"
        valid_col = f"warning_valid_tau_{tau:g}s"
        if label_col not in test or valid_col not in test:
            continue
        valid = pd.to_numeric(test[valid_col], errors="coerce").fillna(0).astype(int).eq(1)
        if not valid.any():
            continue
        y = test.loc[valid, label_col].astype(int).to_numpy()
        pred = (warning_prob[valid.to_numpy(), i] >= 0.5).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
        out[f"warning_precision_{tau:g}s"] = float(precision)
        out[f"warning_recall_{tau:g}s"] = float(recall)
        out[f"warning_f1_{tau:g}s"] = float(f1)
    return out


def _run_local_package_benchmark(package_dir: Path) -> pd.DataFrame:
    cmd = [
        sys.executable,
        str(package_dir / "run_jetson_benchmark.py"),
        "--package-dir",
        str(package_dir),
        "--batch-sizes",
        "1",
        "4",
        "8",
        "16",
        "32",
        "--ensemble-passes",
        "1",
        "3",
        "--repeats",
        "160",
        "--warmup",
        "30",
    ]
    subprocess.run(cmd, check=True)
    results_dir = package_dir / "results"
    csv_path = results_dir / "jetson_runtime_results.csv"
    json_path = results_dir / "jetson_runtime_summary.json"
    local_csv = results_dir / "local_smoke_runtime_results.csv"
    local_json = results_dir / "local_smoke_runtime_summary.json"
    local = pd.read_csv(csv_path)
    shutil.copy2(csv_path, local_csv)
    if json_path.exists():
        shutil.copy2(json_path, local_json)
    csv_path.unlink(missing_ok=True)
    json_path.unlink(missing_ok=True)
    return local


def _write_runtime_report(
    dirs: Dict[str, Path],
    package_dir: Path,
    local: pd.DataFrame,
    train_meta: Dict[str, float],
    eval_meta: Dict[str, float],
    complexity: Dict[str, float],
) -> None:
    tables = dirs["tables"]
    docs = dirs["docs"]
    figures = dirs["figures"]
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    out_csv = tables / "eaai_runtime_local.csv"
    local.to_csv(out_csv, index=False)
    batch1 = local[local["batch_size"].astype(int).eq(1)].copy()
    compact_cols = [
        "model",
        "device",
        "batch_size",
        "latency_mean_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "throughput_samples_s",
        "peak_memory_mb",
        "p95_meets_10hz",
    ]
    compact = batch1[compact_cols].copy() if not batch1.empty else local[compact_cols].copy()
    for col in ["latency_mean_ms", "latency_p95_ms", "latency_p99_ms", "throughput_samples_s", "peak_memory_mb"]:
        compact[col] = pd.to_numeric(compact[col], errors="coerce").round(3)
    compact_csv = tables / "eaai_runtime_local_compact.csv"
    compact_tex = tables / "eaai_runtime_local_compact.tex"
    compact.to_csv(compact_csv, index=False)
    try:
        compact.to_latex(compact_tex, index=False, float_format="%.3f")
    except Exception:
        compact_tex.write_text(compact.to_csv(index=False), encoding="utf-8")
    latency_fig = figures / "eaai_runtime_p95_latency.png"
    if not batch1.empty:
        plot = batch1.copy()
        plot["latency_p95_ms"] = pd.to_numeric(plot["latency_p95_ms"], errors="coerce")
        plt.figure(figsize=(5.8, 3.2))
        bars = plt.bar(plot["model"], plot["latency_p95_ms"], color=["#2F6B9A", "#C44E52"][: len(plot)])
        plt.axhline(100.0, color="0.25", linestyle="--", linewidth=1.0, label="10 Hz budget")
        plt.ylabel("p95 latency (ms)")
        plt.xticks(rotation=15, ha="right")
        plt.legend(frameon=False)
        for bar in bars:
            height = bar.get_height()
            plt.text(
                bar.get_x() + bar.get_width() / 2,
                height + max(0.4, 0.02 * height),
                f"{height:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        plt.tight_layout()
        plt.savefig(latency_fig, dpi=220, bbox_inches="tight")
        plt.close()
    lines = [
        "# EAAI Engineering Feasibility Addendum",
        "",
        "This addendum is a lightweight runtime feasibility check, not a new real-time-optimized method contribution.",
        "",
        "## Deployment Package",
        "",
        f"- package directory: `{package_dir.relative_to(ROOT)}`",
        "- one-click Jetson command: `bash run_jetson_benchmark.sh`",
        "- Windows/local command: `powershell -ExecutionPolicy Bypass -File run_windows_benchmark.ps1`",
        "",
        "## Exported Runtime Checkpoint",
        "",
        f"- training rows used for deployment checkpoint: `{int(train_meta.get('train_rows', 0))}`",
        f"- training epochs: `{int(train_meta.get('epochs', 0))}`",
        f"- parameters: `{int(complexity.get('parameter_count', 0))}`",
        f"- TorchScript weight size: `{complexity.get('torchscript_size_mb', float('nan')):.3f}` MB",
        f"- exported checkpoint Macro-F1 on held-out AV2 validation rows: `{eval_meta.get('macro_f1', float('nan')):.4f}`",
    ]
    for key, val in eval_meta.items():
        if key.startswith("warning_f1_"):
            tau = key.replace("warning_f1_", "")
            lines.append(f"- exported checkpoint warning F1 at {tau}: `{val:.4f}`")
    lines.extend(["", "## Local Runtime Result", ""])
    lines.extend(
        [
            f"- full local runtime table: `{out_csv.relative_to(ROOT)}`",
            f"- compact runtime table: `{compact_csv.relative_to(ROOT)}`",
            f"- latency figure: `{latency_fig.relative_to(ROOT)}`",
            "",
        ]
    )
    if not batch1.empty:
        for _, row in batch1.iterrows():
            lines.append(
                f"- `{row['model']}` batch=1 on `{row['device']}`: mean `{row['latency_mean_ms']:.3f}` ms, "
                f"p95 `{row['latency_p95_ms']:.3f}` ms, p99 `{row['latency_p99_ms']:.3f}` ms, "
                f"meets 10 Hz budget: `{row['p95_meets_10hz']}`."
            )
    lines.extend(
        [
            "",
            "The local machine result is only a pre-deployment sanity check. The Jetson AGX Orin result should be reported after running the packaged one-click benchmark on the target board.",
        ]
    )
    write_text(docs / "eaai_engineering_feasibility.md", "\n".join(lines) + "\n")


def build_package(args: argparse.Namespace) -> Dict[str, str]:
    import torch

    cfg = load_config([ROOT / "configs" / f"{args.mode}.yaml"])
    set_seed(int(cfg["project"]["seed"]))
    dirs = prepare_project_dirs(cfg)
    cache_path = dirs["cache"] / "av2" / "samples.csv" if args.dataset == "av2" else dirs["cache"] / "samples.csv"
    if not cache_path.exists():
        raise FileNotFoundError(cache_path)
    samples = pd.read_csv(cache_path)
    samples = add_model_features(samples)
    train, test, _ = _split(samples)
    if args.max_train:
        train = train.sample(n=min(args.max_train, len(train)), random_state=int(cfg["project"]["seed"]))
    if args.max_eval:
        test = test.sample(n=min(args.max_eval, len(test)), random_state=int(cfg["project"]["seed"]) + 1)
    cols = feature_columns("full")
    tau_values = [float(x) for x in cfg["risk"]["tau_s"]]
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    start = time.perf_counter()
    net, scaler, train_meta = _train_deployment_model(train, cols, tau_values, cfg, args.epochs, device)
    train_meta["train_seconds"] = float(time.perf_counter() - start)
    eval_meta = _evaluate_exported_model(net, scaler, test, cols, tau_values, device)

    package_dir = Path(args.output).resolve()
    if package_dir.exists() and args.force:
        shutil.rmtree(package_dir)
    for sub in ["weights", "data", "results"]:
        (package_dir / sub).mkdir(parents=True, exist_ok=True)

    x_eval = scaler.transform(test[cols].to_numpy(float)).astype(np.float32)
    np.savez_compressed(
        package_dir / "data" / "runtime_inputs.npz",
        x=x_eval,
        risk_level=test["risk_level"].to_numpy(int),
        risk_score=test["risk_score"].to_numpy(float),
    )
    np.savez_compressed(
        package_dir / "data" / "feature_scaler.npz",
        mean=scaler.mean_.astype(np.float32),
        scale=scaler.scale_.astype(np.float32),
        feature_names=np.asarray(cols),
    )

    wrapper = MircTraceWrapper(net).module.cpu().eval()
    example = torch.from_numpy(x_eval[: max(1, min(8, len(x_eval)))])
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, example, strict=False)
    traced.save(str(package_dir / "weights" / "mirc_net_traced.pt"))
    complexity = {
        "parameter_count": int(sum(p.numel() for p in wrapper.parameters())),
        "trainable_parameter_count": int(sum(p.numel() for p in wrapper.parameters() if p.requires_grad)),
        "torchscript_size_mb": float((package_dir / "weights" / "mirc_net_traced.pt").stat().st_size / (1024.0 * 1024.0)),
    }

    metadata = {
        "source_dataset": "AV2 supplemental validation" if args.dataset == "av2" else "INTERACTION validation",
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "host_platform": platform.platform(),
        "python": sys.version,
        "torch_version": torch.__version__,
        "device_used_for_export": device,
        "feature_dim": len(cols),
        "features": cols,
        "tau_values_s": tau_values,
        "train_meta": train_meta,
        "eval_meta": eval_meta,
        "complexity": complexity,
        "real_time_budget_ms": 100.0,
        "claim_boundary": "Runtime feasibility package only; not an official Jetson result until executed on the target board.",
    }
    (package_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (package_dir / "run_jetson_benchmark.py").write_text(JETSON_BENCHMARK_SCRIPT, encoding="utf-8")
    (package_dir / "run_jetson_benchmark.sh").write_text(RUN_SH, encoding="utf-8")
    (package_dir / "run_windows_benchmark.ps1").write_text(RUN_PS1, encoding="utf-8")
    readme = f"""# Jetson MIRC-Net Runtime Package

This folder is self-contained for inference benchmarking. It does not train on Jetson.

## One-Click Jetson Command

```bash
bash run_jetson_benchmark.sh
```

Optional:

```bash
bash run_jetson_benchmark.sh --batch-sizes 1 4 8 16 32 --ensemble-passes 1 3 --repeats 500
```

Outputs are written to `results/jetson_runtime_results.csv` and `results/jetson_runtime_summary.json`.

## Notes

- The model is a TorchScript MIRC-Net runtime checkpoint.
- The benchmark verifies embedded inference feasibility against a 10 Hz warning budget (`p95 latency < 100 ms`).
- This is a runtime feasibility check, not a new lightweight-model contribution.
- Files named `local_smoke_*` are generated on the build machine only; run the command above on Jetson to create the actual Jetson result files.
"""
    (package_dir / "README_JETSON.md").write_text(readme, encoding="utf-8")

    local = _run_local_package_benchmark(package_dir)
    _write_runtime_report(dirs, package_dir, local, train_meta, eval_meta, complexity)
    return {
        "package": str(package_dir),
        "local_runtime_csv": str(dirs["tables"] / "eaai_runtime_local.csv"),
        "report": str(dirs["docs"] / "eaai_engineering_feasibility.md"),
        "metadata": str(package_dir / "metadata.json"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a self-contained EAAI/Jetson runtime benchmark package.")
    parser.add_argument("--mode", choices=["quick", "paper", "full"], default="paper")
    parser.add_argument("--dataset", choices=["av2", "interaction"], default="av2")
    parser.add_argument("--output", default=str(ROOT / "deployment" / "jetson_mirc_runtime"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--max-train", type=int, default=8192)
    parser.add_argument("--max-eval", type=int, default=4096)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(json.dumps(build_package(args), indent=2))


if __name__ == "__main__":
    main()
