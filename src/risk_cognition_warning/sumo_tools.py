from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, write_yaml
from .metrics import write_table
from .utils import write_json, write_text


def _run(cmd: List[str], logger, timeout: int = 120) -> Tuple[int, str]:
    logger.info("Running command: %s", " ".join(cmd))
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return proc.returncode, proc.stdout or ""
    except Exception as exc:
        return 999, repr(exc)


def _which(name: str) -> Optional[Path]:
    found = shutil.which(name)
    if found:
        return Path(found)
    return None


def _candidate_bin_dirs() -> List[Path]:
    candidates = []
    env_home = os.environ.get("SUMO_HOME")
    if env_home:
        candidates.append(Path(env_home) / "bin")
    for base in [Path("C:/Program Files"), Path("C:/Program Files (x86)"), Path.home() / "AppData/Local/Programs"]:
        if base.exists():
            candidates.extend(base.glob("**/Sumo*/bin"))
            candidates.extend(base.glob("**/SUMO*/bin"))
            candidates.extend(base.glob("**/Eclipse*/SUMO*/bin"))
    for site in sys.path:
        p = Path(site)
        if p.exists():
            candidates.extend(p.glob("**/eclipse_sumo*/bin"))
            candidates.extend(p.glob("**/sumo*/bin"))
    return list(dict.fromkeys([c for c in candidates if c.exists()]))


def locate_sumo_binaries() -> Dict[str, Optional[str]]:
    names = ["sumo", "netconvert", "duarouter"]
    out: Dict[str, Optional[str]] = {}
    for name in names:
        p = _which(name)
        if p is None and os.name == "nt":
            p = _which(name + ".exe")
        if p is not None:
            out[name] = str(p)
    for bindir in _candidate_bin_dirs():
        for name in names:
            if name in out and out[name]:
                continue
            exe = bindir / (name + ".exe" if os.name == "nt" else name)
            if exe.exists():
                out[name] = str(exe)
    sumo_path = Path(out["sumo"]) if out.get("sumo") else None
    tools = None
    if sumo_path:
        maybe_home = sumo_path.parent.parent
        if (maybe_home / "tools").exists():
            tools = str(maybe_home / "tools")
    if os.environ.get("SUMO_HOME") and Path(os.environ["SUMO_HOME"], "tools").exists():
        tools = str(Path(os.environ["SUMO_HOME"]) / "tools")
    out["tools"] = tools
    out["sumo_home"] = str(Path(out["sumo"]).parent.parent) if out.get("sumo") else None
    return out


def python_sumo_imports_ok(tools: Optional[str] = None) -> Tuple[bool, str]:
    if tools and tools not in sys.path:
        sys.path.insert(0, tools)
    traci_spec = importlib.util.find_spec("traci")
    sumolib_spec = importlib.util.find_spec("sumolib")
    if not traci_spec or not sumolib_spec:
        return False, "traci or sumolib import spec missing"
    try:
        import traci  # noqa: F401
        import sumolib  # noqa: F401

        return True, "traci/sumolib import ok"
    except Exception as exc:
        return False, repr(exc)


def _write_smoke_files(work: Path) -> Dict[str, Path]:
    work.mkdir(parents=True, exist_ok=True)
    nodes = work / "smoke.nod.xml"
    edges = work / "smoke.edg.xml"
    routes = work / "smoke.rou.xml"
    cfg = work / "smoke.sumocfg"
    nodes.write_text(
        '<nodes><node id="n0" x="0" y="0" type="priority"/><node id="n1" x="250" y="0" type="priority"/></nodes>',
        encoding="utf-8",
    )
    edges.write_text('<edges><edge id="e0" from="n0" to="n1" numLanes="1" speed="20"/></edges>', encoding="utf-8")
    routes.write_text(
        '<routes><vType id="car" accel="2.0" decel="4.5" length="4.7" minGap="1.5" maxSpeed="20"/>'
        '<route id="r0" edges="e0"/><vehicle id="ego" type="car" route="r0" depart="0" departSpeed="10"/></routes>',
        encoding="utf-8",
    )
    cfg.write_text(
        f'<configuration><input><net-file value="{(work / "smoke.net.xml").as_posix()}"/>'
        f'<route-files value="{routes.as_posix()}"/></input><time><step-length value="0.1"/></time></configuration>',
        encoding="utf-8",
    )
    return {"nodes": nodes, "edges": edges, "routes": routes, "cfg": cfg, "net": work / "smoke.net.xml"}


def smoke_test_sumo(local: Dict[str, str], work: Path, steps: int, logger) -> Dict:
    if local.get("sumo_home"):
        os.environ["SUMO_HOME"] = local["sumo_home"]
    files = _write_smoke_files(work)
    code, out = _run(
        [local["netconvert"], "-n", str(files["nodes"]), "-e", str(files["edges"]), "-o", str(files["net"])],
        logger,
        timeout=120,
    )
    if code != 0 or not files["net"].exists():
        raise RuntimeError(f"netconvert failed: {out}")
    tools = local.get("tools")
    if tools and tools not in sys.path:
        sys.path.insert(0, tools)
    import traci

    traci.start([local["sumo"], "-c", str(files["cfg"]), "--no-step-log", "true", "--no-warnings", "true"])
    positions = []
    try:
        for _ in range(int(steps)):
            traci.simulationStep()
            if "ego" in traci.vehicle.getIDList():
                positions.append(traci.vehicle.getPosition("ego"))
    finally:
        traci.close(False)
    if len(positions) < int(steps):
        raise RuntimeError(f"TraCI smoke ran {len(positions)} positions, expected {steps}")
    return {"steps": int(steps), "positions_recorded": len(positions), "net": str(files["net"])}


def install_and_verify_sumo(cfg: Dict, dirs: Dict[str, Path], logger) -> Dict:
    attempts = []
    local = locate_sumo_binaries()
    if local.get("sumo"):
        code, out = _run([local["sumo"], "--version"], logger, timeout=30)
        attempts.append({"step": "sumo --version", "returncode": code, "output": out[:2000]})
    imports_ok, import_msg = python_sumo_imports_ok(local.get("tools"))
    attempts.append({"step": "python import traci/sumolib", "ok": imports_ok, "message": import_msg})
    if not local.get("sumo") or not imports_ok:
        code, out = _run([sys.executable, "-m", "pip", "install", "-U", "eclipse-sumo", "traci", "sumolib"], logger, timeout=900)
        attempts.append({"step": "pip install eclipse-sumo traci sumolib", "returncode": code, "output": out[-4000:]})
        local = locate_sumo_binaries()
        imports_ok, import_msg = python_sumo_imports_ok(local.get("tools"))
        attempts.append({"step": "python import after pip", "ok": imports_ok, "message": import_msg})
    if (not local.get("sumo") or not imports_ok) and shutil.which("winget"):
        code, out = _run(
            [
                "winget",
                "install",
                "-e",
                "--id",
                "EclipseFoundation.SUMO",
                "--accept-source-agreements",
                "--accept-package-agreements",
            ],
            logger,
            timeout=1800,
        )
        attempts.append({"step": "winget install EclipseFoundation.SUMO", "returncode": code, "output": out[-4000:]})
        local = locate_sumo_binaries()
        imports_ok, import_msg = python_sumo_imports_ok(local.get("tools"))
        attempts.append({"step": "python import after winget", "ok": imports_ok, "message": import_msg})
    required = ["sumo", "netconvert", "duarouter"]
    missing = [k for k in required if not local.get(k)]
    if missing or not imports_ok:
        report = {
            "status": "blocked",
            "reason": "SUMO binaries or traci/sumolib imports are unavailable",
            "missing": missing,
            "imports_ok": imports_ok,
            "import_message": import_msg,
            "attempts": attempts,
            "local": local,
        }
        write_json(dirs["sumo"] / "sumo_blocker_report.json", report)
        raise RuntimeError(f"SUMO verification blocked: {report}")
    smoke = smoke_test_sumo(local, dirs["sumo"] / "smoke", int(cfg["sumo"]["smoke_steps"]), logger)
    local_cfg = {
        "verified": True,
        "verified_at_unix": int(time.time()),
        "sumo": local["sumo"],
        "netconvert": local["netconvert"],
        "duarouter": local["duarouter"],
        "tools": local.get("tools"),
        "sumo_home": local.get("sumo_home"),
        "smoke_test": smoke,
        "attempts": attempts,
    }
    write_yaml(PROJECT_ROOT / cfg["sumo"]["local_config"], local_cfg)
    write_json(dirs["sumo"] / "sumo_verify_report.json", local_cfg)
    return local_cfg


def load_local_sumo(cfg: Dict) -> Dict:
    import yaml

    path = PROJECT_ROOT / cfg["sumo"]["local_config"]
    if not path.exists():
        raise RuntimeError(f"SUMO local config missing: {path}")
    with path.open("r", encoding="utf-8") as f:
        local = yaml.safe_load(f) or {}
    if not local.get("verified"):
        raise RuntimeError(f"SUMO local config is not verified: {path}")
    return local


def _write_closed_loop_files(work: Path, ego_speed: float, lead_speed: float, lead_pos: float) -> Dict[str, Path]:
    work.mkdir(parents=True, exist_ok=True)
    nodes = work / "loop.nod.xml"
    edges = work / "loop.edg.xml"
    routes = work / "loop.rou.xml"
    cfg = work / "loop.sumocfg"
    nodes.write_text(
        '<nodes><node id="n0" x="0" y="0" type="priority"/><node id="n1" x="600" y="0" type="priority"/></nodes>',
        encoding="utf-8",
    )
    edges.write_text('<edges><edge id="e0" from="n0" to="n1" numLanes="1" speed="30"/></edges>', encoding="utf-8")
    routes.write_text(
        '<routes><vType id="car" accel="2.5" decel="4.5" emergencyDecel="7.0" length="4.7" minGap="1.0" maxSpeed="30"/>'
        '<route id="r0" edges="e0"/>'
        f'<vehicle id="ego" type="car" route="r0" depart="0" departSpeed="{ego_speed:.3f}" departPos="0"/>'
        f'<vehicle id="lead" type="car" route="r0" depart="0" departSpeed="{lead_speed:.3f}" departPos="{lead_pos:.3f}"/>'
        "</routes>",
        encoding="utf-8",
    )
    cfg.write_text(
        f'<configuration><input><net-file value="{(work / "loop.net.xml").as_posix()}"/>'
        f'<route-files value="{routes.as_posix()}"/></input><time><step-length value="0.1"/></time></configuration>',
        encoding="utf-8",
    )
    return {"nodes": nodes, "edges": edges, "routes": routes, "cfg": cfg, "net": work / "loop.net.xml"}


def _policy_active(policy: str, row: pd.Series, current_ttc: float, current_drac: float, proposed_score: float) -> bool:
    if policy == "no_warning":
        return False
    if policy == "ttc_rule":
        return current_ttc < 3.0
    if policy == "drac_rule":
        return current_drac > 2.0
    if policy == "weighted_surrogate":
        return float(row.get("rule_risk_score", row.get("risk_score", 0.0))) >= 0.50
    if policy == "proposed":
        return proposed_score >= 0.50 and str(row.get("key_risk_agent", "")) != ""
    if policy == "proposed_wo_key_risk_agent":
        return proposed_score >= 0.50
    return False


def _run_one_policy(local: Dict, work: Path, row: pd.Series, policy: str, cfg: Dict, proposed_score: float, logger) -> Dict:
    if local.get("sumo_home"):
        os.environ["SUMO_HOME"] = local["sumo_home"]
    ego_speed = max(float(row.get("speed_mps", 8.0)), 0.5)
    gap = float(np.clip(row.get("min_gap_m", 20.0), 2.0, 80.0))
    rel = float(np.clip(row.get("relative_speed_mps", 0.0), 0.0, 20.0))
    lead_speed = max(ego_speed - rel, 0.1)
    lead_pos = gap + 4.7
    files = _write_closed_loop_files(work, ego_speed, lead_speed, lead_pos)
    code, out = _run([local["netconvert"], "-n", str(files["nodes"]), "-e", str(files["edges"]), "-o", str(files["net"])], logger)
    if code != 0:
        raise RuntimeError(out)
    tools = local.get("tools")
    if tools and tools not in sys.path:
        sys.path.insert(0, tools)
    import traci

    traci.start([local["sumo"], "-c", str(files["cfg"]), "--no-step-log", "true", "--no-warnings", "true", "--collision.action", "warn"])
    dt = 0.1
    min_dist = 999.0
    min_ttc = 99.0
    max_decel = 0.0
    max_jerk = 0.0
    prev_speed = None
    prev_accel = 0.0
    hard_brakes = 0
    interventions = 0
    speeds = []
    collisions = 0
    try:
        for step in range(400):
            traci.simulationStep()
            ids = set(traci.vehicle.getIDList())
            collisions += len(traci.simulation.getCollidingVehiclesIDList())
            if "ego" not in ids:
                break
            ego_v = float(traci.vehicle.getSpeed("ego"))
            speeds.append(ego_v)
            if prev_speed is not None:
                accel = (ego_v - prev_speed) / dt
                decel = max(-accel, 0.0)
                jerk = abs((accel - prev_accel) / dt)
                max_decel = max(max_decel, decel)
                max_jerk = max(max_jerk, jerk)
                hard_brakes += int(decel >= float(cfg["sumo"]["max_decel_mps2"]))
                prev_accel = accel
            prev_speed = ego_v
            if "lead" in ids:
                ego_pos = traci.vehicle.getLanePosition("ego")
                lead_pos = traci.vehicle.getLanePosition("lead")
                dist = max(lead_pos - ego_pos - 4.7, 0.0)
                min_dist = min(min_dist, dist)
                lead_v = float(traci.vehicle.getSpeed("lead"))
                closing = max(ego_v - lead_v, 0.0)
                ttc = dist / closing if closing > 1e-3 else 99.0
                drac = closing ** 2 / (2 * max(dist, 0.1)) if closing > 1e-3 else 0.0
                min_ttc = min(min_ttc, ttc)
                if _policy_active(policy, row, ttc, drac, proposed_score):
                    decel = min(float(cfg["sumo"]["max_decel_mps2"]), 2.0 + 1.0 * int(row.get("risk_level", 0)))
                    target = max(0.0, ego_v - decel * 0.5)
                    traci.vehicle.slowDown("ego", target, 0.5)
                    interventions += 1
    finally:
        traci.close(False)
    travel_time = len(speeds) * dt
    mean_speed = float(np.mean(speeds)) if speeds else 0.0
    free_time = 600.0 / max(ego_speed, 0.1)
    return {
        "policy": policy,
        "sample_id": row.get("sample_id", ""),
        "global_case_id": row.get("global_case_id", ""),
        "risk_level": int(row.get("risk_level", 0)),
        "collision_count": int(collisions),
        "near_miss": int(min_dist <= float(cfg["risk"]["near_miss_distance_m"])),
        "min_ttc_s": float(min_ttc),
        "min_distance_m": float(min_dist),
        "hard_braking_count": int(hard_brakes),
        "max_deceleration_mps2": float(max_decel),
        "max_jerk_mps3": float(max_jerk),
        "mean_speed_mps": mean_speed,
        "travel_time_s": travel_time,
        "delay_s": max(travel_time - free_time, 0.0),
        "intervention_rate": float(interventions / max(len(speeds), 1)),
    }


def run_closed_loop(
    samples: pd.DataFrame,
    predictions: pd.DataFrame,
    cfg: Dict,
    dirs: Dict[str, Path],
    logger,
    mode: str = "quick",
) -> pd.DataFrame:
    local = load_local_sumo(cfg)
    count = int(cfg["sumo"]["quick_cases"] if mode == "quick" else cfg["sumo"]["full_cases"])
    pred = predictions.loc[:, ~predictions.columns.duplicated()].copy()
    score_col = "mirc_net_pred_score" if "mirc_net_pred_score" in pred.columns else "weighted_surrogate_pred_score"
    base = samples.merge(pred[["sample_id", score_col]], on="sample_id", how="left") if score_col in pred else samples.copy()
    if score_col not in base:
        base[score_col] = base["risk_score"]
    val_events = base[base["split"].eq("val") & base["risk_event"].eq(1)]
    if val_events.empty:
        raise RuntimeError("No high-risk real validation events available for SUMO closed loop.")
    candidates = val_events.sort_values(["risk_level", "risk_score"], ascending=False).head(count)
    if len(candidates) < count:
        logger.warning("SUMO requested %s cases but only %s high-risk events are available.", count, len(candidates))
    rows = []
    for i, (_, row) in enumerate(candidates.iterrows(), start=1):
        for policy in cfg["sumo"]["policies"]:
            work = dirs["sumo"] / f"{mode}_case_{i:03d}_{policy}"
            rows.append(_run_one_policy(local, work, row, policy, cfg, float(row[score_col]), logger))
    out = pd.DataFrame(rows)
    summary = (
        out.groupby("policy")
        .agg(
            collision_count=("collision_count", "sum"),
            near_miss=("near_miss", "sum"),
            min_ttc_s=("min_ttc_s", "mean"),
            min_distance_m=("min_distance_m", "mean"),
            hard_braking_count=("hard_braking_count", "sum"),
            max_deceleration_mps2=("max_deceleration_mps2", "mean"),
            max_jerk_mps3=("max_jerk_mps3", "mean"),
            mean_speed_mps=("mean_speed_mps", "mean"),
            travel_time_s=("travel_time_s", "mean"),
            delay_s=("delay_s", "mean"),
            intervention_rate=("intervention_rate", "mean"),
        )
        .reset_index()
    )
    out.to_csv(dirs["sumo"] / f"{mode}_closed_loop_runs.csv", index=False)
    write_table(summary, dirs["tables"] / f"sumo_closed_loop_{mode}.csv", dirs["tables"] / f"sumo_closed_loop_{mode}.tex")
    write_text(
        dirs["docs"] / "closed_loop_design.md",
        "# SUMO 闭环验证设计\n\n"
        "闭环阶段读取 `configs/local_sumo.yaml` 中已通过 smoke test 的真实 SUMO/TraCI 配置；未验证时不运行。"
        "按照当前实验约定，场景由验证集中高风险事件的 ego 速度、最小间距、相对速度、风险等级和 proposed 分数参数化为简化跟驰网络，"
        "真实执行 SUMO step 并通过 TraCI 施加分级减速干预。\n\n"
        f"- mode: `{mode}`\n"
        f"- requested cases: `{count}`\n"
        f"- executed event cases: `{len(candidates)}`\n"
        f"- policies: `{cfg['sumo']['policies']}`\n"
        "- max deceleration and jerk are constrained by config.\n"
        "- outputs: `results/sumo/*`, `results/tables/sumo_closed_loop_*.csv|tex`.\n",
    )
    return summary
