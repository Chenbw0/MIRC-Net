#!/usr/bin/env python3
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
