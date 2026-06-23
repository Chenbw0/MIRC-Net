# Jetson MIRC-Net Runtime Package

This folder is self-contained for embedded inference and TCP hardware-in-the-loop
serving. It does not train on Jetson.

## One-Click Jetson Command

```bash
bash run_jetson_benchmark.sh
```

Optional:

```bash
bash run_jetson_benchmark.sh --batch-sizes 1 4 8 16 32 --ensemble-passes 1 3 --repeats 500
```

Outputs are written to `results/jetson_runtime_results.csv` and `results/jetson_runtime_summary.json`.

## One-Click Jetson HIL Server

Copy this folder to Jetson, connect the Jetson and Windows machine to the same
LAN, then run. The LAN can be the same WiFi network or a wired connection; a
wired connection usually gives lower latency jitter.

```bash
bash run_jetson_hil_server.sh 5055
```

The server listens on `0.0.0.0:5055` and accepts JSON-lines requests. Each
`predict` request returns risk score, risk level, warning probability, and
server-side inference latency.

## One-Click Windows SUMO-HIL Client

On the Windows machine, run from the project root:

```powershell
.\deployment\jetson_mirc_runtime\run_windows_hil_client.ps1 -JetsonHost <JETSON_IP> -Port 5055
```

The client builds procedural SUMO scenarios for roundabout, merge, and
intersection maps under low, medium, and high traffic densities. Outputs are
written to `results/hil/jetson_hil/`, `results/tables/sumo_hil_summary_jetson_hil.csv`,
and `results/tables/sumo_hil_latency_jetson_hil.csv`.

For multi-vehicle fleet HIL, add `-Fleet`. The client queries the highest-risk
controlled vehicles in each SUMO step and applies warning-driven
speed advisories:

```powershell
.\deployment\jetson_mirc_runtime\run_windows_hil_client.ps1 -JetsonHost <JETSON_IP> -Port 5055 -Fleet -Penetrations "0,25,50,100" -FleetQueryCap 4
```

For the matched target-vehicle protocol used to compare local loopback and
Jetson HIL, keep the event window at 30 s:

```powershell
.\deployment\jetson_mirc_runtime\run_windows_hil_matched_target.ps1 -JetsonHost <JETSON_IP> -Port 5055
```

This command reruns the local loopback baseline, reruns the Jetson TCP protocol
with the same maps, densities, seeds, policies, threshold, and duration, and
writes matched comparison tables under `results\tables`.

## Notes

- The model is a TorchScript MIRC-Net runtime checkpoint.
- The benchmark verifies embedded inference feasibility against a 10 Hz warning budget (`p95 latency < 100 ms`).
- This is a runtime feasibility check, not a new lightweight-model contribution.
- Files named `local_smoke_*` are generated on the build machine only; run the command above on Jetson to create the actual Jetson result files.
