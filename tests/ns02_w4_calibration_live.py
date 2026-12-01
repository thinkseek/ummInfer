#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""W4 NS-02 frozen fidelity-calibrated Wan2.2 TeaCache comparison (Task #96).

This is the frozen Before/After instrument for the W4 NS-02 candidate. It
mirrors the C++ schedule policy in native/video/wan_dit.hpp so the deterministic
contract can be checked on any host without CUDA or models:

    python3 -I tests/ns02_w4_calibration_live.py --self-check

The SM90 matrix is executed only on the scheduled GPU window (W1 five-card
deployment); this task does not occupy SM90 and never selects GPU 0/1/7 for new
work. The live mode drives a running umm-infer / umm-native-stage-video stack
built from this branch with the W4 schedule flags/fields:

    UMMINFER_LIVE_OPT_IN=1 python3 -I tests/ns02_w4_calibration_live.py --live \
        --server-url http://127.0.0.1:8123 \
        --baseline-evidence <task86-sealed-evidence-dir> \
        --ffmpeg /usr/bin/ffmpeg --ffprobe /usr/bin/ffprobe \
        --out-dir <fresh-evidence-dir>

The three arms are:
  baseline  : TeaCache off (thresh 0.0, legacy schedule) -- the 11 s path
  boundary2 : Task #86 reproduction (thresh 0.25, protected {0,1,18,19})
  w4        : W4 candidate (thresh 0.25, boundary boundaries plus late
              segment + portrait threshold adaptation)

Gates (same strict shape as Task #86, plus the W4 SSIM target): every measured
public complete artifact must be strictly below 5000 ms and every W4 geometry
must reach ffmpeg-libavfilter SSIM All >= 0.90 against the paired uncached
baseline MP4. SSIM is computed with the same ffmpeg `ssim` filter as
tests/i2v_geometry_latency_live.py so the 0.896092 tall reference stays
comparable.
"""

import argparse
import base64
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

FORMAT = "umminfer-ns02-w4-calibrated-schedule-v1"
TASK = "W4-NS02"

# Frozen generation contract (identical to Task #86).
SEED = 42
FRAMES = 29
STEPS = 20
FPS = 16
GUIDANCE = 5.0
REPETITIONS = 5
WARMUP_PER_ARM_SHAPE = 1
INTERLEAVING_SEED = 96025  # new W4 seed; the Task #86 seed 79025 stays frozen
LIMIT_MS = 5000.0
MIN_SSIM = 0.90
MIN_PSNR_DB = 24.0
MOTION_RATIO_MIN = 0.5
MOTION_RATIO_MAX = 1.5

GEOMETRIES = {
    "wide": {"source": (704, 480), "target": (704, 480),
             "source_file": "wide-source.png"},
    "tall": {"source": (480, 704), "target": (480, 704),
             "source_file": "tall-source.png"},
    "square": {"source": (512, 512), "target": (704, 480),
               "source_file": "square-source.png"},
}

ARMS = {
    "baseline": {"teacache_thresh": 0.0, "teacache_schedule": "legacy",
                 "cache": False},
    "boundary2": {"teacache_thresh": 0.25, "teacache_schedule": "boundary2",
                  "cache": True},
    "w4": {"teacache_thresh": 0.25, "teacache_schedule": "w4",
           "cache": True},
}
ARM_ORDER = ("baseline", "boundary2", "w4")

# Task #86 measured reference (docs/ns02-fidelity-speedup.md), kept as the
# regression fixture for the decision logic.
TASK86_REFERENCE = {
    "wide": {"ssim": 0.925993, "median_ms": 4583.901644},
    "tall": {"ssim": 0.896092, "median_ms": 4606.393572},
    "square": {"ssim": 0.960630, "median_ms": 4581.172696},
}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


# --- Python mirror of native/video/wan_dit.hpp schedule semantics ------------

def protected_steps(schedule, total_steps=STEPS):
    """Return the set of step indices forced to full DiT computation."""
    if schedule == "legacy":
        head, tail, late_scale, late_start, portrait_scale = 1, 1, 1.0, 13, 1.0
    elif schedule == "boundary2":
        head, tail, late_scale, late_start, portrait_scale = 2, 2, 1.0, 13, 1.0
    elif schedule in ("w4", "w4-calibrated"):
        head, tail, late_scale, late_start, portrait_scale = 2, 2, 0.80, 13, 0.85
    else:
        raise ValueError(f"unknown schedule {schedule!r}")
    protected = set(range(0, min(head, total_steps)))
    protected.update(range(max(0, total_steps - tail), total_steps))
    return protected


def effective_threshold(schedule, base_threshold, step, total_steps,
                        height, width):
    if schedule == "legacy" or schedule == "boundary2":
        return base_threshold
    scale = 1.0
    # W4 confines all tightening to the late interior segment (steps
    # late_start..total-tail-1; 13..17 at the frozen 20-step horizon). The
    # portrait extra multiplier applies only inside that segment, so early
    # tall steps keep the flat Task #86 threshold and its hit schedule.
    if 13 <= step < total_steps - 2:
        scale *= 0.80
        if height > width:
            scale *= 0.85
    return base_threshold * scale


def build_interleaved_order(seed=INTERLEAVING_SEED):
    """Deterministic per-repetition arm/geometry order (seeded, no wall clock)."""
    rng = random.Random(seed)
    order = []
    for rep in range(REPETITIONS):
        items = [(arm, geo) for arm in ARM_ORDER for geo in GEOMETRIES]
        rng.shuffle(items)
        order.append({"rep": rep, "items": items})
    return order


def decide_scorecard(rows):
    """Apply the frozen dual gate to measured run rows.

    Each row: {arm, geometry, rep, latency_ms, ssim_all (float|None),
               psnr_db (float|None), motion_ratio (float|None)}.
    Returns a scorecard dict with per-arm/geometry summaries and failures.
    """
    failures = []
    expected_runs = len(ARM_ORDER) * len(GEOMETRIES) * REPETITIONS
    if len(rows) != expected_runs:
        failures.append(
            f"run_count_mismatch: expected {expected_runs}, got {len(rows)}")

    by_arm_geo = {}
    for row in rows:
        key = (row["arm"], row["geometry"])
        by_arm_geo.setdefault(key, []).append(row)

    arm_geometry = {}
    for arm in ARM_ORDER:
        arm_geometry[arm] = {}
        for geo in GEOMETRIES:
            group = by_arm_geo.get((arm, geo), [])
            latencies = [r["latency_ms"] for r in group]
            ssims = [r["ssim_all"] for r in group if r["ssim_all"] is not None]
            psnrs = [r["psnr_db"] for r in group if r["psnr_db"] is not None]
            motions = [r["motion_ratio"] for r in group
                       if r["motion_ratio"] is not None]
            summary = {
                "runs": len(group),
                "latency_max_ms": max(latencies) if latencies else None,
                "latency_median_ms": statistics.median(latencies)
                if latencies else None,
                "ssim_min": min(ssims) if ssims else None,
                "ssim_median": statistics.median(ssims) if ssims else None,
                "psnr_min_db": min(psnrs) if psnrs else None,
                "motion_ratio_min": min(motions) if motions else None,
                "motion_ratio_max": max(motions) if motions else None,
            }
            arm_geometry[arm][geo] = summary
            if arm == "w4":
                if summary["runs"] != REPETITIONS:
                    failures.append(f"w4/{geo}: expected {REPETITIONS} runs")
                if summary["latency_max_ms"] is None or \
                        summary["latency_max_ms"] >= LIMIT_MS:
                    failures.append(
                        f"w4/{geo}: latency max "
                        f"{summary['latency_max_ms']} >= {LIMIT_MS} ms")
                if summary["ssim_min"] is None or summary["ssim_min"] < MIN_SSIM:
                    failures.append(
                        f"w4/{geo}: SSIM min {summary['ssim_min']} < {MIN_SSIM}")
                if summary["psnr_min_db"] is not None and \
                        summary["psnr_min_db"] < MIN_PSNR_DB:
                    failures.append(f"w4/{geo}: PSNR {summary['psnr_min_db']}")
                if summary["motion_ratio_min"] is not None and (
                        summary["motion_ratio_min"] < MOTION_RATIO_MIN or
                        summary["motion_ratio_max"] > MOTION_RATIO_MAX):
                    failures.append(f"w4/{geo}: motion ratio out of range")

    # The boundary2 arm is the Task #86 control: it must reproduce the known
    # tall SSIM shortfall when the same policy is measured, proving the
    # instrument is comparable. This is a diagnostic, not a promotion gate.
    control = arm_geometry.get("boundary2", {}).get("tall", {})
    control_note = None
    if control.get("ssim_min") is not None:
        control_note = {
            "task86_tall_ssim": TASK86_REFERENCE["tall"]["ssim"],
            "measured_tall_ssim_min": control["ssim_min"],
            "reproduces_shortfall": control["ssim_min"] < MIN_SSIM,
        }

    promoted = not failures
    return {
        "format": FORMAT,
        "task": TASK,
        "seed": SEED,
        "frames": FRAMES,
        "steps": STEPS,
        "fps": FPS,
        "guidance": GUIDANCE,
        "repetitions": REPETITIONS,
        "gates": {"latency_every_run_below_ms": LIMIT_MS,
                  "w4_ssim_min": MIN_SSIM, "psnr_min_db": MIN_PSNR_DB,
                  "motion_ratio_range": [MOTION_RATIO_MIN, MOTION_RATIO_MAX]},
        "arms": ARMS,
        "arm_geometry": arm_geometry,
        "boundary2_control": control_note,
        "promotion_status": "PROMOTED" if promoted else "NOT_PROMOTED",
        "failures": failures,
    }


def self_check():
    # 1. Schedule mirrors the C++ constants exactly at the frozen horizon.
    assert protected_steps("legacy") == {0, 19}, protected_steps("legacy")
    assert protected_steps("boundary2") == {0, 1, 18, 19}
    assert protected_steps("w4") == {0, 1, 18, 19}
    assert protected_steps("w4-calibrated") == {0, 1, 18, 19}
    for step in (2, 12, 13, 16, 17):
        assert step not in protected_steps("w4")
    # 2. Effective thresholds match the C++ table.
    assert effective_threshold("boundary2", 0.25, 13, 20, 480, 704) == 0.25
    assert effective_threshold("w4", 0.25, 12, 20, 480, 704) == 0.25
    # Tall geometry early interior must keep the base threshold: the portrait
    # scale is gated to the late segment (this case caught the C++/mirror
    # divergence where portrait scaled every step).
    assert effective_threshold("w4", 0.25, 12, 20, 704, 480) == 0.25
    assert effective_threshold("w4", 0.25, 5, 20, 88, 60) == 0.25
    assert abs(effective_threshold("w4", 0.25, 13, 20, 480, 704) - 0.20) < 1e-9
    assert abs(effective_threshold("w4", 0.25, 17, 20, 512, 512) - 0.20) < 1e-9
    assert abs(effective_threshold("w4", 0.25, 13, 20, 704, 480) - 0.17) < 1e-9
    # Latent geometry seen by the controller is 8x60x88 (wide/square target)
    # and 8x88x60 (tall); the aspect test is height > width.
    assert effective_threshold("w4", 0.25, 13, 20, 60, 88) == 0.20
    assert abs(effective_threshold("w4", 0.25, 13, 20, 88, 60) - 0.17) < 1e-9
    # 3. Interleaving plan is deterministic and complete.
    plan = build_interleaved_order()
    assert len(plan) == REPETITIONS
    for block in plan:
        assert sorted(item for arm, geo in block["items"]
                      for item in (arm, geo))  # non-empty
        assert len(block["items"]) == len(ARM_ORDER) * len(GEOMETRIES)
    assert build_interleaved_order() == plan
    # 4. Decision logic rejects the Task #86 tall shortfall for a w4 arm that
    #    behaves like boundary2, and accepts a calibrated passing matrix.
    def row(arm, geo, rep, latency, ssim):
        return {"arm": arm, "geometry": geo, "rep": rep,
                "latency_ms": latency, "ssim_all": ssim,
                "psnr_db": 28.0, "motion_ratio": 1.0}

    failing_rows = []
    for arm in ARM_ORDER:
        for geo in GEOMETRIES:
            for rep in range(REPETITIONS):
                ref = TASK86_REFERENCE[geo]
                ssim = ref["ssim"] if arm == "w4" else 0.95
                failing_rows.append(row(arm, geo, rep, ref["median_ms"], ssim))
    verdict = decide_scorecard(failing_rows)
    assert verdict["promotion_status"] == "NOT_PROMOTED"
    assert any("w4/tall: SSIM" in f for f in verdict["failures"]), verdict["failures"]

    passing_rows = []
    for arm in ARM_ORDER:
        for geo in GEOMETRIES:
            for rep in range(REPETITIONS):
                ssim = 0.93 if geo == "wide" else (
                    0.91 if geo == "tall" else 0.96)
                passing_rows.append(row(arm, geo, rep, 4600.0, ssim))
    verdict_ok = decide_scorecard(passing_rows)
    assert verdict_ok["promotion_status"] == "PROMOTED", verdict_ok["failures"]
    # Latency gate is strict: exactly 5000.0 is a failure.
    boundary_rows = [dict(r) for r in passing_rows]
    for r in boundary_rows:
        if r["arm"] == "w4" and r["geometry"] == "wide":
            r["latency_ms"] = 5000.0
    assert decide_scorecard(boundary_rows)["promotion_status"] == "NOT_PROMOTED"
    print(f"{TASK} SELF_CHECK PASS: schedule mirror, threshold table, "
          f"interleaving ({REPETITIONS} blocks), gate decisions "
          f"(task86 tall 0.896092 -> NOT_PROMOTED; calibrated -> PROMOTED)")
    return 0


def _load_harness():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "i2v_geometry_latency_live",
        ROOT / "tests" / "i2v_geometry_latency_live.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_live(args):
    if os.environ.get("UMMINFER_LIVE_OPT_IN") != "1":
        raise SystemExit(
            "live SM90 matrix requires UMMINFER_LIVE_OPT_IN=1 and an explicitly "
            "scheduled GPU window; use --self-check for the deterministic contract")
    harness = _load_harness()
    out = Path(args.out_dir)
    require(not out.exists(), f"out-dir must not pre-exist: {out}")
    (out / "media").mkdir(parents=True)
    (out / "requests").mkdir()
    (out / "responses").mkdir()
    evidence = Path(args.baseline_evidence)
    server_url = args.server_url.rstrip("/")
    from urllib.parse import urlparse
    parsed_url = urlparse(server_url)
    server_port = parsed_url.port or 80
    plan = build_interleaved_order()
    rows = []
    baseline_media = {}  # (geo, rep) -> Path
    run_index = 0
    for block in plan:
        for arm, geo in block["items"]:
            run_index += 1
            case = GEOMETRIES[geo]
            source_path = evidence / "media" / case["source_file"]
            require(source_path.is_file(), f"frozen source missing: {source_path}")
            source_bytes = source_path.read_bytes()
            require(harness.png_dimensions(source_bytes) == case["source"],
                    f"source geometry mismatch for {geo}")
            payload = {
                "kind": "video",
                "prompt": harness.MOTION_PROMPT,
                "size": f"{case['target'][0]}x{case['target'][1]}",
                "steps": STEPS,
                "num_frames": FRAMES,
                "fps": FPS,
                "guidance_scale": GUIDANCE,
                "seed": SEED,
                "image": harness.source_data_url(source_bytes),
                "teacache_thresh": ARMS[arm]["teacache_thresh"],
                "teacache_schedule": ARMS[arm]["teacache_schedule"],
            }
            name = f"w4-r{run_index:03d}-{block['rep']}-{arm}-{geo}"
            timing, raw = harness.public_render(
                server_port, json.dumps(payload).encode("utf-8"), out, name,
                args.timeout)
            media_path = out / "media" / f"{name}.mp4"
            media_path.write_bytes(raw)
            harness.probe_video(args.ffprobe, media_path, case["target"])
            ssim = None
            psnr = None
            motion_ratio = None
            if arm == "baseline":
                baseline_media[(geo, block["rep"])] = media_path
            else:
                baseline_path = baseline_media.get((geo, block["rep"]))
                if baseline_path is None:
                    candidates = sorted((out / "media").glob(
                        f"w4-r*-{block['rep']}-baseline-{geo}.mp4"))
                    baseline_path = candidates[0] if candidates else None
                if baseline_path is not None:
                    ssim = harness.ssim_all(
                        args.ffmpeg, baseline_path, media_path)["all"]
                    # PSNR and temporal-motion ratio on the same target//8
                    # rgb24 downscale used by the Task #86 verifier.
                    evaluation = (case["target"][0] // 8,
                                  case["target"][1] // 8)
                    before_frames = harness.ffmpeg_all_rgb(
                        args.ffmpeg, baseline_path, *case["target"], evaluation)
                    after_frames = harness.ffmpeg_all_rgb(
                        args.ffmpeg, media_path, *case["target"], evaluation)
                    before = b"".join(before_frames)
                    after = b"".join(after_frames)
                    squared = sum((a - b) ** 2 for a, b in zip(before, after))
                    mse = squared / len(before)
                    psnr = 999.0 if mse == 0.0 else \
                        10.0 * math.log10(255.0 * 255.0 / mse)
                    before_motion = statistics.mean(
                        harness.mean_absolute(before_frames[i - 1],
                                              before_frames[i])
                        for i in range(1, FRAMES))
                    after_motion = statistics.mean(
                        harness.mean_absolute(after_frames[i - 1],
                                               after_frames[i])
                        for i in range(1, FRAMES))
                    motion_ratio = after_motion / max(before_motion, 1e-9)
            row = {"arm": arm, "geometry": geo, "rep": block["rep"],
                   "latency_ms": timing["public_complete_artifact_ms"],
                   "ssim_all": ssim, "psnr_db": psnr,
                   "motion_ratio": motion_ratio,
                   "media_file": media_path.name,
                   "request_sha256": timing["public_request_sha256"],
                   "response_sha256": timing["public_response_sha256"]}
            rows.append(row)
            print(f"[{run_index}/{len(plan) * len(ARM_ORDER) * len(GEOMETRIES)}] "
                  f"{arm}/{geo} rep={block['rep']} "
                  f"{row['latency_ms']:.1f}ms ssim={ssim}")
    scorecard = decide_scorecard(rows)
    scorecard["rows"] = rows
    scorecard["server_url"] = server_url
    scorecard["baseline_evidence"] = str(evidence)
    harness.write_json(out / "ns02-w4-scorecard.json", scorecard)
    print(json.dumps({k: scorecard[k] for k in
                      ("format", "promotion_status", "failures")}, indent=2))
    return 0 if scorecard["promotion_status"] == "PROMOTED" else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-check", action="store_true",
                        help="run the deterministic contract checks and exit")
    parser.add_argument("--live", action="store_true",
                        help="run the frozen SM90 matrix (opt-in, GPU window)")
    parser.add_argument("--server-url", default="http://127.0.0.1:8123")
    parser.add_argument("--baseline-evidence", default="")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args(argv)
    if args.self_check:
        return self_check()
    if args.live:
        require(args.baseline_evidence and args.out_dir,
                "--live requires --baseline-evidence and --out-dir")
        return run_live(args)
    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
