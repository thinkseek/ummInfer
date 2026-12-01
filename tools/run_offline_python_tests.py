#!/usr/bin/env python3
"""Run tests/*_test.py that do not need a binary, a model, pinned jieba, or the
pinned FFmpeg/libx264 encoder.

Those cases are skipped unless UMMINFER_PYTHON_TESTS_ALL=1. Each file is a
separate python3 -I process with a 90 second limit. zig build test still runs
online_attestation_test.py with the built binary.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_S = 90
SKIP = {
    "ns03_history_prompt_replay_test.py": "needs --binary",
    "native_video_stage_contract_test.py": "needs --server-bin and --stage-bin",
    "online_attestation_test.py": "needs the umm-infer binary path",
    "joint_dpo_live_test.py": "needs a model path and an evidence directory",
    "joint_sft_live_test.py": "needs a model path and an evidence directory",
    "joint_grpo_live_test.py": "needs a model path and an evidence directory",
    "multimodal_stability_test.py": "needs pinned jieba 0.42.1",
    "long_video_temporal_test.py": "needs the pinned FFmpeg/libx264 encoder",
    "temporal_clean_test.py": "needs the pinned FFmpeg/libx264 encoder",
    "temporal_heldout_test.py": "needs the pinned FFmpeg/libx264 encoder",
    "temporal_motion_run_test.py": "needs the pinned FFmpeg/libx264 encoder",
    "temporal_natural_test.py": "needs the pinned FFmpeg/libx264 encoder",
    "temporal_quality_r4_test.py": "needs the pinned FFmpeg/libx264 encoder",
}


def main():
    run_all = os.environ.get("UMMINFER_PYTHON_TESTS_ALL") == "1"
    files = sorted((ROOT / "tests").glob("*_test.py"))
    failed = []
    skipped = 0
    passed = 0
    for path in files:
        reason = None if run_all else SKIP.get(path.name)
        if reason:
            skipped += 1
            print(f"SKIP {path.name}: {reason}", flush=True)
            continue
        try:
            result = subprocess.run(
                [sys.executable, "-I", str(path)], cwd=ROOT, timeout=TIMEOUT_S)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = 124
        if code == 0:
            passed += 1
            print(f"PASS {path.name}", flush=True)
        else:
            failed.append(f"{path.name} exit {code}")
            print(f"FAIL {path.name} exit {code}", flush=True)
    print(
        f"python tests: {passed} passed, {len(failed)} failed, {skipped} skipped",
        flush=True)
    if failed:
        print("failed: " + ", ".join(failed), flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
