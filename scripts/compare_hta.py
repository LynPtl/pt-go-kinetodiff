#!/usr/bin/env python3
"""Cross-validate kinetodiff against Meta Holistic Trace Analysis (HTA) on real PyTorch traces.

Usage:
    python scripts/compare_hta.py --trace-dir /path/to/traces --kinetodiff ./kinetodiff

Compares:
  - Wall-clock runtime (HTA vs kinetodiff speedup factor)
  - GPU Temporal Breakdown (Compute %, Non-Overlapped Comm %, Idle %)
  - GPU Idle Breakdown (Host Wait %, Kernel Wait %)
  - Communication-Computation Overlap Ratio (%)
  - Top-5 GPU Kernels by total duration
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple


def find_trace_file(trace_dir: str) -> str:
    if os.path.isfile(trace_dir):
        return trace_dir
    patterns = ["*.json.gz", "*.json"]
    for pat in patterns:
        matches = sorted(glob.glob(os.path.join(trace_dir, pat)))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"No .json or .json.gz trace found in {trace_dir}")


def run_kinetodiff(
    kinetodiff_bin: str,
    trace_path: str,
    kernel_wait_us: float,
    clip_to_steps: bool = False,
    hta_compat_idle: bool = False,
) -> Tuple[Dict[str, Any], float]:
    cmd = [
        kinetodiff_bin,
        "analyze",
        trace_path,
        "--format",
        "json",
        "--kernel-wait-us",
        str(kernel_wait_us),
    ]
    if clip_to_steps:
        cmd.append("--clip-to-steps")
    if hta_compat_idle:
        cmd.append("--hta-compat-idle")
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"kinetodiff failed (rc={proc.returncode}): {proc.stderr}")
    return json.loads(proc.stdout), elapsed


def run_hta(trace_path: str, kernel_wait_us: float) -> Tuple[Dict[str, Any], float]:
    try:
        from hta.trace_analysis import TraceAnalysis  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "Meta Holistic Trace Analysis (hta) is not installed. "
            "Install it with: pip install HolisticTraceAnalysis"
        ) from exc

    # Always isolate the exact single trace file in a fresh temp directory so
    # kinetodiff and Meta HTA analyze the exact same file (never mixing sibling traces
    # and never writing into read-only input directories).
    with tempfile.TemporaryDirectory(prefix="kinetodiff_hta_") as temp_dir:
        dst = os.path.join(temp_dir, os.path.basename(trace_path))
        try:
            os.symlink(os.path.abspath(trace_path), dst)
        except OSError:
            shutil.copy2(trace_path, dst)

        t0 = time.perf_counter()
        analyzer = TraceAnalysis(trace_dir=temp_dir)
        tb_df = analyzer.get_temporal_breakdown(visualize=False)
        idle_df = analyzer.get_idle_time_breakdown(
            consecutive_kernel_delay=int(kernel_wait_us),
            visualize=False,
        )
        if isinstance(idle_df, tuple):
            idle_df = idle_df[0]

        overlap_df = None
        try:
            overlap_df = analyzer.get_comm_comp_overlap(visualize=False)
        except Exception:
            overlap_df = None

        kern_df = None
        try:
            kern_res = analyzer.get_gpu_kernel_breakdown(visualize=False)
            if isinstance(kern_res, tuple) and len(kern_res) >= 2:
                kern_df = kern_res[1]
            else:
                kern_df = kern_res
        except Exception:
            kern_df = None

        elapsed = time.perf_counter() - t0

    result: Dict[str, Any] = {
        "compute_pct": float(tb_df["compute_time_pctg"].mean()) if "compute_time_pctg" in tb_df else 0.0,
        "non_compute_comm_pct": float(tb_df["non_compute_time_pctg"].mean()) if "non_compute_time_pctg" in tb_df else 0.0,
        "idle_pct": float(tb_df["idle_time_pctg"].mean()) if "idle_time_pctg" in tb_df else 0.0,
        "host_wait_share_pct": 0.0,
        "kernel_wait_share_pct": 0.0,
        "comm_overlap_pct": None,
        "top_kernels": [],
    }

    if idle_df is not None and not idle_df.empty and "idle_category" in idle_df.columns:
        # Base scaling strictly on the column name (ratio in [0,1] vs percentage in [0,100])
        # so small percentage values (e.g. <= 1.0%) are never mis-scaled by 100x.
        if "idle_time_ratio" in idle_df.columns:
            pct_col = "idle_time_ratio"
            scale = 100.0
        elif "percentage" in idle_df.columns:
            pct_col = "percentage"
            scale = 1.0
        else:
            pct_col = ""
            scale = 1.0
        if pct_col:
            for cat, grp in idle_df.groupby("idle_category"):
                val = float(grp[pct_col].mean()) * scale
                if str(cat).lower() == "host_wait":
                    result["host_wait_share_pct"] = val
                elif str(cat).lower() == "kernel_wait":
                    result["kernel_wait_share_pct"] = val

    if overlap_df is not None and not overlap_df.empty:
        for col in ("comp_comm_overlap_pctg", "overlap_pct", "comm_comp_overlap"):
            if col in overlap_df.columns:
                result["comm_overlap_pct"] = float(overlap_df[col].mean())
                break

    if kern_df is not None and not kern_df.empty and "name" in kern_df.columns:
        sum_col = "sum (us)" if "sum (us)" in kern_df.columns else ("sum" if "sum" in kern_df.columns else None)
        if sum_col:
            top = kern_df.sort_values(sum_col, ascending=False).head(5)
            result["top_kernels"] = [
                {"name": str(row["name"]), "total_us": float(row[sum_col])}
                for _, row in top.iterrows()
            ]

    return result, elapsed


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-validate kinetodiff against Meta HTA")
    ap.add_argument("--trace-dir", required=True, help="Directory containing Kineto trace(s) or path to a single trace")
    ap.add_argument("--kinetodiff", default="kinetodiff", help="Path to kinetodiff binary")
    ap.add_argument("--kernel-wait-us", type=float, default=30.0, help="Kernel wait threshold in us (default 30)")
    ap.add_argument("--clip-to-steps", action="store_true", help="Pass --clip-to-steps to kinetodiff for HTA-exact iteration bounds")
    ap.add_argument("--hta-compat-idle", action="store_true", help="Pass --hta-compat-idle to kinetodiff for Meta HTA 0.5.0 idle precedence")
    ap.add_argument("--tolerance-pp", type=float, default=2.5, help="Max allowed percentage-point delta (default 2.5 pp)")
    ap.add_argument("--json-out", default="", help="Optional path to save comparison JSON")
    args = ap.parse_args()

    trace_path = find_trace_file(args.trace_dir)
    print(f"Trace file: {trace_path} ({os.path.getsize(trace_path) / (1024 * 1024):.2f} MiB)")

    kd_rep, kd_sec = run_kinetodiff(
        args.kinetodiff,
        trace_path,
        args.kernel_wait_us,
        args.clip_to_steps,
        args.hta_compat_idle,
    )
    hta_rep, hta_sec = run_hta(trace_path, args.kernel_wait_us)

    speedup = hta_sec / max(kd_sec, 1e-6)
    print(f"\nRuntime: kinetodiff={kd_sec:.3f}s | Meta HTA={hta_sec:.3f}s | Speedup={speedup:.1f}x\n")

    t = kd_rep["temporal"]
    idle = kd_rep["idle"]
    # Note: Meta HTA groups memcpy + memset + non-overlapped comm into non_compute_time_pctg.
    kd_non_compute_pct = (
        t["non_overlapped_comm_pct"]
        + t["non_overlapped_memory_pct"]
        + t.get("non_overlapped_other_pct", 0.0)
    )
    # Note: kinetodiff breaks Sync Stall out of Host Wait; HTA groups host-side waits under host_wait/other.
    kd_host_plus_sync_share = idle["host_wait_share_pct"] + idle["sync_stall_share_pct"]

    checks: List[Tuple[str, float, float]] = [
        ("Compute %", t["compute_pct"], hta_rep["compute_pct"]),
        ("Non-Compute (Comm+Mem) %", kd_non_compute_pct, hta_rep["non_compute_comm_pct"]),
        ("GPU Idle %", t["idle_pct"], hta_rep["idle_pct"]),
        ("Idle Share: Host+Sync %", kd_host_plus_sync_share, hta_rep["host_wait_share_pct"]),
        ("Idle Share: Kernel Wait %", idle["kernel_wait_share_pct"], hta_rep["kernel_wait_share_pct"]),
    ]
    if t.get("has_comm") and hta_rep["comm_overlap_pct"] is not None:
        checks.append(("Comm-Compute Overlap %", t["comm_compute_overlap_pct"], hta_rep["comm_overlap_pct"]))

    print(f"{'Metric':<28} {'kinetodiff':>12} {'Meta HTA':>12} {'Delta (pp)':>12} {'Status':>8}")
    print("-" * 76)
    all_pass = True
    summary_rows = []
    for name, kd_v, hta_v in checks:
        delta = kd_v - hta_v
        ok = abs(delta) <= args.tolerance_pp
        if not ok:
            all_pass = False
        print(f"{name:<28} {kd_v:>11.2f}% {hta_v:>11.2f}% {delta:>+11.2f} {'PASS' if ok else 'DIFF':>8}")
        summary_rows.append({
            "metric": name,
            "kinetodiff": round(kd_v, 3),
            "meta_hta": round(hta_v, 3),
            "delta_pp": round(delta, 3),
            "within_tolerance": ok,
        })

    if args.json_out:
        out = {
            "trace_path": trace_path,
            "kinetodiff_sec": round(kd_sec, 4),
            "meta_hta_sec": round(hta_sec, 4),
            "speedup": round(speedup, 2),
            "tolerance_pp": args.tolerance_pp,
            "all_within_tolerance": all_pass,
            "metrics": summary_rows,
            "kinetodiff_top_kernels": [
                {"name": k["name"], "total_us": k["total_us"]}
                for k in kd_rep.get("kernels", [])[:5]
            ],
            "meta_hta_top_kernels": hta_rep["top_kernels"],
        }
        Path(args.json_out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved comparison JSON to {args.json_out}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
