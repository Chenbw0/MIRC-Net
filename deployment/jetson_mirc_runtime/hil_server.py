#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import platform
import socketserver
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import torch


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _percentile(values: Iterable[float], q: float) -> float:
    vals = sorted(float(v) for v in values)
    if not vals:
        return float("nan")
    idx = int(round((q / 100.0) * (len(vals) - 1)))
    return float(vals[min(len(vals) - 1, max(0, idx))])


class MircRuntime:
    def __init__(self, package_dir: Path, device_arg: str):
        self.package_dir = package_dir
        self.meta = json.loads((package_dir / "metadata.json").read_text(encoding="utf-8"))
        scaler = np.load(package_dir / "data" / "feature_scaler.npz", allow_pickle=True)
        self.mean = np.asarray(scaler["mean"], dtype=np.float32)
        self.scale = np.asarray(scaler["scale"], dtype=np.float32)
        self.feature_names = [str(x) for x in scaler["feature_names"].tolist()]
        self.tau_values = [float(x) for x in self.meta.get("tau_values_s", [2.0, 3.2, 4.5, 6.0, 8.0])]
        if device_arg == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_arg)
        self.model = torch.jit.load(str(package_dir / "weights" / "mirc_net_traced.pt"), map_location=self.device)
        self.model.eval()
        self.request_count = 0
        self.latencies_ms: List[float] = []

    def _vector_from_payload(self, payload: Dict[str, Any]) -> np.ndarray:
        if "features" in payload and isinstance(payload["features"], dict):
            raw = np.asarray([float(payload["features"].get(name, 0.0)) for name in self.feature_names], dtype=np.float32)
        elif "features" in payload:
            raw = np.asarray(payload["features"], dtype=np.float32)
        else:
            raise ValueError("request must contain a features list or features object")
        if raw.shape[-1] != len(self.feature_names):
            raise ValueError(f"feature dimension mismatch: got {raw.shape[-1]}, expected {len(self.feature_names)}")
        if bool(payload.get("standardized", False)):
            return raw.reshape(1, -1).astype(np.float32)
        return ((raw - self.mean) / np.where(self.scale == 0.0, 1.0, self.scale)).reshape(1, -1).astype(np.float32)

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        x_np = self._vector_from_payload(payload)
        x = torch.from_numpy(x_np).to(self.device)
        t0 = _now_ms()
        with torch.inference_mode():
            score, level_logits, warning_logits, contribution, *_ = self.model(x)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
        latency = _now_ms() - t0
        self.request_count += 1
        self.latencies_ms.append(float(latency))
        level_prob = torch.softmax(level_logits, dim=1).detach().cpu().numpy()[0]
        warning_prob = torch.sigmoid(warning_logits).detach().cpu().numpy()[0]
        return {
            "type": "prediction",
            "request_id": payload.get("request_id", ""),
            "risk_score": float(score.detach().cpu().numpy()[0]),
            "risk_level": int(np.argmax(level_prob)),
            "level_prob": [float(x) for x in level_prob],
            "warning_prob": [float(x) for x in warning_prob],
            "tau_values_s": self.tau_values,
            "key_risk_contribution_prob": float(contribution.detach().cpu().numpy()[0]),
            "server_latency_ms": float(latency),
            "request_count": int(self.request_count),
            "device": str(self.device),
        }

    def info(self) -> Dict[str, Any]:
        return {
            "type": "info",
            "device": str(self.device),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
            "feature_names": self.feature_names,
            "tau_values_s": self.tau_values,
            "request_count": int(self.request_count),
            "latency_mean_ms": float(np.mean(self.latencies_ms)) if self.latencies_ms else 0.0,
            "latency_p95_ms": _percentile(self.latencies_ms, 95),
            "metadata": self.meta,
        }


class HilHandler(socketserver.StreamRequestHandler):
    runtime: MircRuntime
    log_writer: csv.DictWriter | None = None
    log_file: Any = None

    def handle(self) -> None:
        peer = f"{self.client_address[0]}:{self.client_address[1]}"
        for line in self.rfile:
            started = _now_ms()
            try:
                payload = json.loads(line.decode("utf-8"))
                msg_type = payload.get("type", "predict")
                if msg_type == "ping":
                    response = {"type": "pong", "request_id": payload.get("request_id", ""), "server_time_unix": time.time()}
                elif msg_type == "info":
                    response = self.runtime.info()
                    response["request_id"] = payload.get("request_id", "")
                elif msg_type == "predict":
                    response = self.runtime.predict(payload)
                elif msg_type == "stop":
                    response = {"type": "stopping", "request_id": payload.get("request_id", "")}
                    self._write_response(response)
                    return
                else:
                    response = {"type": "error", "request_id": payload.get("request_id", ""), "error": f"unknown type: {msg_type}"}
            except Exception as exc:
                response = {"type": "error", "error": repr(exc)}
            response["server_round_ms"] = float(_now_ms() - started)
            self._log(peer, response)
            self._write_response(response)

    def _write_response(self, response: Dict[str, Any]) -> None:
        self.wfile.write((json.dumps(response, separators=(",", ":")) + "\n").encode("utf-8"))
        self.wfile.flush()

    def _log(self, peer: str, response: Dict[str, Any]) -> None:
        if self.log_writer is None:
            return
        self.log_writer.writerow(
            {
                "unix_time": f"{time.time():.6f}",
                "peer": peer,
                "type": response.get("type", ""),
                "request_id": response.get("request_id", ""),
                "risk_score": response.get("risk_score", ""),
                "risk_level": response.get("risk_level", ""),
                "server_latency_ms": response.get("server_latency_ms", ""),
                "server_round_ms": response.get("server_round_ms", ""),
                "request_count": response.get("request_count", ""),
            }
        )
        self.log_file.flush()


class ThreadedTCPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> None:
    parser = argparse.ArgumentParser(description="MIRC-Net TCP server for SUMO hardware-in-the-loop inference.")
    parser.add_argument("--package-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--bind", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()

    package_dir = Path(args.package_dir).resolve()
    runtime = MircRuntime(package_dir, args.device)
    results_dir = package_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "hil_server_requests.csv"
    is_new = not log_path.exists()
    log_file = log_path.open("a", newline="", encoding="utf-8")
    fields = [
        "unix_time",
        "peer",
        "type",
        "request_id",
        "risk_score",
        "risk_level",
        "server_latency_ms",
        "server_round_ms",
        "request_count",
    ]
    writer = csv.DictWriter(log_file, fieldnames=fields)
    if is_new:
        writer.writeheader()

    HilHandler.runtime = runtime
    HilHandler.log_writer = writer
    HilHandler.log_file = log_file
    server = ThreadedTCPServer((args.bind, args.port), HilHandler)
    print(
        json.dumps(
            {
                "status": "listening",
                "bind": args.bind,
                "port": args.port,
                "device": str(runtime.device),
                "feature_dim": len(runtime.feature_names),
                "request_log": str(log_path),
            },
            indent=2,
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    finally:
        server.server_close()
        log_file.close()


if __name__ == "__main__":
    main()
