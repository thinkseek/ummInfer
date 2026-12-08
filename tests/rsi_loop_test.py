#!/usr/bin/env python3
"""Offline unit tests for tools/umminfer_rsi_loop.py (P3b Closed-Loop RSI Driver).

Verifies:
  1. Deterministic champion promotion across 4+ simulated generations (programmatic & CLI).
  2. Fail-closed rejection + automatic atomic rollback on live P3b stage when a faster
     candidate breaks parity (low cos, parity_ok=False, missing parity_ok, sha256 mismatch)
     or regresses performance.
  3. Strict deduplication of repeated candidate config hashes, clean search-space
     exhaustion, --resume deduplication, and append-only JSONL ledger integrity.

Usage: python3 -I tests/rsi_loop_test.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RSI_TOOL = ROOT / "tools" / "umminfer_rsi_loop.py"


def load_rsi_module():
    spec = importlib.util.spec_from_file_location("umminfer_rsi_loop", str(RSI_TOOL))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {RSI_TOOL}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["umminfer_rsi_loop"] = mod
    spec.loader.exec_module(mod)
    return mod


rsi = load_rsi_module()


class RsiLoopTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="umm-rsi-loop-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # ------------------------------------------------------------------
    # 1. Deterministic champion promotion across 4+ simulated generations
    # ------------------------------------------------------------------
    def test_deterministic_champion_promotion_four_generations(self) -> None:
        # Smooth unimodal landscape where each axis has an optimal value so
        # coordinate hill-climbing promotes 4 distinct champions deterministically.
        axes = {
            "TILE_M": [16, 32, 64],
            "SPLIT_K": [1, 2, 4],
            "WARPS": [4, 8],
            "PREFETCH": [0, 1, 2],
        }
        baseline = {"TILE_M": 16, "SPLIT_K": 1, "WARPS": 4, "PREFETCH": 0}

        def score_ms(cfg: dict) -> float:
            # Strictly decreasing latency as each axis moves toward its optimum.
            val = 100.0
            val -= {16: 0.0, 32: 12.0, 64: 22.0}[cfg["TILE_M"]]
            val -= {1: 0.0, 2: 10.0, 4: 18.0}[cfg["SPLIT_K"]]
            val -= {4: 0.0, 8: 15.0}[cfg["WARPS"]]
            val -= {0: 0.0, 1: 8.0, 2: 14.0}[cfg["PREFETCH"]]
            return val

        def run_once(run_dir: Path) -> tuple[dict, list[dict]]:
            spec = rsi.RsiSpec(
                name="sim-4gen",
                axes=axes,
                baseline=baseline,
                parity_gate=rsi.ParityGate(require_parity_ok=True, min_cos=0.99999),
                budget_gens=10,
                min_speedup=1.01,
                mode="hill_climb",
                seed=12345,
            )

            def eval_fn(cfg, gen, trial_id, cubin_path):
                ms = score_ms(cfg)
                return rsi.EvalMetrics(
                    compile_ok=True,
                    exec_ok=True,
                    compile_ms=15.0,
                    median_ms=ms,
                    p95_ms=ms * 1.03,
                    parity_ok=True,
                    cos=0.9999985,
                    output_sha256="deadbeef" * 8,
                )

            engine = rsi.RsiLoopEngine(
                spec=spec,
                out_dir=run_dir,
                ledger_path=run_dir / "rsi_ledger.jsonl",
                eval_fn=eval_fn,
            )
            summary = engine.run()
            rows = rsi.RsiLedger(run_dir / "rsi_ledger.jsonl").read_all()
            return summary, rows

        sum_a, rows_a = run_once(self.tmp / "run_a")
        sum_b, rows_b = run_once(self.tmp / "run_b")

        # Must promote at least 4 distinct champions across generations.
        self.assertGreaterEqual(sum_a["promotions"], 4)
        self.assertEqual(sum_a["baseline"]["median_ms"], 100.0)
        # Should reach global optimum (100 - 22 - 18 - 15 - 14 = 31.0 ms).
        self.assertAlmostEqual(sum_a["champion"]["median_ms"], 31.0, places=5)
        self.assertEqual(
            sum_a["champion"]["config"],
            {"TILE_M": 64, "SPLIT_K": 4, "WARPS": 8, "PREFETCH": 2},
        )

        # Deterministic reproducibility with identical seed.
        self.assertEqual(
            [r["config_hash"] for r in rows_a],
            [r["config_hash"] for r in rows_b],
        )
        self.assertEqual(
            [r["decision"] for r in rows_a],
            [r["decision"] for r in rows_b],
        )

        # Champion speedup curve must be monotonically non-decreasing.
        curve = [r["champion_speedup_vs_baseline"] for r in rows_a]
        self.assertEqual(curve[0], 1.0)
        for prev, cur in zip(curve, curve[1:]):
            self.assertGreaterEqual(cur, prev)
        self.assertGreater(curve[-1], 3.0)

    # ------------------------------------------------------------------
    # 2. CLI end-to-end with --spec and --bench-cmd subprocess
    # ------------------------------------------------------------------
    def test_cli_bench_cmd_end_to_end(self) -> None:
        fake_bench = self.tmp / "fake_bench.py"
        fake_bench.write_text(
            "import json, sys\n"
            "cfg = json.loads(sys.argv[1])\n"
            "ms = 40.0 - 8.0 * int(cfg['VEC128']) - 4.0 * int(cfg['SPLITS'])\n"
            "print('noise log line before json')\n"
            "print(json.dumps({'median_ms': ms, 'p95_ms': ms * 1.02, 'parity_ok': True, 'cos': 0.999999, 'bw_gbs': 32000.0 / ms}))\n",
            encoding="utf-8",
        )
        spec_path = self.tmp / "spec.json"
        spec_path.write_text(
            json.dumps({
                "name": "cli-e2e",
                "axes": {"VEC128": [0, 1], "SPLITS": [1, 2, 4]},
                "baseline": {"VEC128": 0, "SPLITS": 1},
                "arch": "sm_90a",
                "parity_gate": "cos>=0.99999",
                "budget_gens": 5,
                "min_speedup": 1.01,
            }),
            encoding="utf-8",
        )
        out_dir = self.tmp / "cli_out"
        ledger_path = out_dir / "rsi_ledger.jsonl"
        cmd = [
            sys.executable, "-I", str(RSI_TOOL),
            "--spec", str(spec_path),
            "--arch", "sm_90a",
            "--parity-gate", "cos>=0.99999",
            "--budget-gens", "5",
            "--bench-cmd", f"{sys.executable} -I {fake_bench} {{config_json}}",
            "--out-dir", str(out_dir),
            "--ledger", str(ledger_path),
            "--seed", "7",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["champion"]["config"], {"VEC128": 1, "SPLITS": 4})
        self.assertAlmostEqual(summary["champion"]["median_ms"], 16.0, places=5)
        self.assertTrue(ledger_path.exists())
        rows = rsi.RsiLedger(ledger_path).read_all()
        self.assertEqual(len(rows), summary["trials_evaluated"])

    # ------------------------------------------------------------------
    # 3. Fail-closed parity rejection + atomic rollback on live P3b stage
    # ------------------------------------------------------------------
    def test_fail_closed_parity_rejection_and_atomic_rollback(self) -> None:
        axes = {
            "FAST_BUGGY": [0, 1, 2, 3],
        }
        # 0 = baseline (20 ms, good parity)
        # 1 = 2x faster (10 ms) but cos=0.995 < 0.99999 -> MUST REJECT + ROLLBACK
        # 2 = 3x faster (6 ms) with parity_ok=None (missing) -> FAIL-CLOSED REJECT + ROLLBACK
        # 3 = slower (25 ms) with valid parity -> REJECT_PERF + ROLLBACK
        control_log: list[dict] = []
        active_cubin = {"sha": None, "prev_sha": None}

        def fake_compile(cfg, gen, trial_id, out_dir):
            p = out_dir / f"cand_{trial_id}.cubin"
            payload = json.dumps(cfg, sort_keys=True).encode("utf-8")
            p.write_bytes(payload)
            return 12.5, p, hashlib.sha256(payload).hexdigest()

        def fake_control(endpoint, payload):
            control_log.append(dict(payload))
            op = payload["op"]
            if op == "reload_cubin":
                active_cubin["prev_sha"] = active_cubin["sha"]
                active_cubin["sha"] = payload["expected_sha256"]
                return {"committed": True, "active_sha256": active_cubin["sha"]}
            if op == "rollback":
                active_cubin["sha"] = active_cubin["prev_sha"]
                return {"committed": True, "active_sha256": active_cubin["sha"]}
            raise AssertionError(f"Unexpected op: {op}")

        def fake_probe(cfg, gen, trial_id, cubin_path):
            mode = cfg["FAST_BUGGY"]
            if mode == 0:
                return rsi.EvalMetrics(
                    median_ms=20.0, p95_ms=20.5, parity_ok=True, cos=0.999999,
                    output_sha256="aa" * 32,
                )
            if mode == 1:
                # 2x faster, but breaks cosine parity!
                return rsi.EvalMetrics(
                    median_ms=10.0, p95_ms=10.2, parity_ok=True, cos=0.995000,
                    output_sha256="aa" * 32,
                )
            if mode == 2:
                # 3x faster, but parity_ok missing (None) -> must fail closed!
                return rsi.EvalMetrics(
                    median_ms=6.0, p95_ms=6.1, parity_ok=None, cos=0.999999,
                    output_sha256="aa" * 32,
                )
            # mode == 3: valid parity, but slower -> reject_perf + rollback
            return rsi.EvalMetrics(
                median_ms=25.0, p95_ms=25.5, parity_ok=True, cos=0.999999,
                output_sha256="aa" * 32,
            )

        spec = rsi.RsiSpec(
            name="live-p3b-rollback",
            axes=axes,
            baseline={"FAST_BUGGY": 0},
            parity_gate=rsi.ParityGate(require_parity_ok=True, min_cos=0.99999, exact_sha256=True),
            budget_gens=5,
            min_speedup=1.02,
            reload_endpoint="ipc:///tmp/fake-p3b-stage.sock",
            seed=99,
        )
        engine = rsi.RsiLoopEngine(
            spec=spec,
            out_dir=self.tmp / "rollback_run",
            eval_fn=fake_probe,
            compile_fn=fake_compile,
            control_fn=fake_control,
        )
        summary = engine.run()
        rows = rsi.RsiLedger(Path(summary["ledger_path"])).read_all()

        # Baseline must remain champion; ALL 3 mutations rejected and rolled back!
        self.assertEqual(summary["promotions"], 0)
        self.assertEqual(summary["rejections"], 3)
        self.assertEqual(summary["rollbacks"], 3)
        self.assertEqual(summary["champion"]["config"], {"FAST_BUGGY": 0})
        self.assertEqual(summary["champion"]["median_ms"], 20.0)

        # Verify active live stage cubin was restored to baseline SHA!
        self.assertEqual(active_cubin["sha"], rows[0]["cubin_sha256"])

        by_val = {r["config"]["FAST_BUGGY"]: r for r in rows}
        self.assertEqual(by_val[0]["decision"], "baseline")
        self.assertFalse(by_val[0]["rolled_back"])

        self.assertEqual(by_val[1]["decision"], "reject_parity")
        self.assertIn("cos_below_gate", by_val[1]["reason"])
        self.assertTrue(by_val[1]["rolled_back"])

        self.assertEqual(by_val[2]["decision"], "reject_parity")
        self.assertIn("parity_ok_not_true", by_val[2]["reason"])
        self.assertTrue(by_val[2]["rolled_back"])

        self.assertEqual(by_val[3]["decision"], "reject_perf")
        self.assertTrue(by_val[3]["rolled_back"])

        # Control RPC sequence must show 4 reloads and 3 atomic rollbacks.
        ops = [c["op"] for c in control_log]
        self.assertEqual(ops.count("reload_cubin"), 4)
        self.assertEqual(ops.count("rollback"), 3)

    # ------------------------------------------------------------------
    # 4. Exact SHA-256 parity gate rejects mismatching faster candidate
    # ------------------------------------------------------------------
    def test_exact_sha256_gate_rejects_drift(self) -> None:
        spec = rsi.RsiSpec(
            name="sha-gate",
            axes={"OPT": [0, 1]},
            parity_gate=rsi.ParityGate.parse("sha256_exact"),
            budget_gens=2,
            min_speedup=1.01,
        )

        def eval_fn(cfg, gen, trial_id, cubin_path):
            if cfg["OPT"] == 0:
                return rsi.EvalMetrics(median_ms=10.0, parity_ok=True, output_sha256="aaa")
            return rsi.EvalMetrics(median_ms=5.0, parity_ok=True, output_sha256="bbb")

        engine = rsi.RsiLoopEngine(spec=spec, out_dir=self.tmp / "sha", eval_fn=eval_fn)
        summary = engine.run()
        self.assertEqual(summary["promotions"], 0)
        self.assertEqual(summary["champion"]["config"], {"OPT": 0})
        rows = rsi.RsiLedger(Path(summary["ledger_path"])).read_all()
        self.assertEqual(rows[1]["decision"], "reject_parity")
        self.assertIn("sha256_mismatch", rows[1]["reason"])

    # ------------------------------------------------------------------
    # 5. Candidate deduplication, exhaustion & append-only ledger + resume
    # ------------------------------------------------------------------
    def test_dedup_exhaustion_and_append_only_resume(self) -> None:
        axes = {"A": [1, 2], "B": [10, 20, 30]}  # Total space = 6 unique configs
        seen_by_eval: list[str] = []

        def eval_fn(cfg, gen, trial_id, cubin_path):
            h = rsi.canonical_config_hash(cfg)
            seen_by_eval.append(h)
            ms = 50.0 - 5.0 * cfg["A"] - 0.5 * cfg["B"]
            return rsi.EvalMetrics(median_ms=ms, p95_ms=ms * 1.01, parity_ok=True, cos=0.999999)

        out_dir = self.tmp / "dedup_run"
        ledger_path = out_dir / "rsi_ledger.jsonl"

        # Run 1: budget=2 -> evaluates baseline + 2 unique configs = 3 trials.
        spec1 = rsi.RsiSpec(
            name="dedup-test",
            axes=axes,
            parity_gate=rsi.ParityGate(min_cos=0.99999),
            budget_gens=2,
            min_speedup=1.001,
            seed=42,
        )
        sum1 = rsi.RsiLoopEngine(
            spec=spec1, out_dir=out_dir, ledger_path=ledger_path, eval_fn=eval_fn
        ).run()
        self.assertEqual(sum1["trials_evaluated"], 3)
        self.assertFalse(sum1["exhausted"])

        # Run 2 (--resume): budget=10 (> remaining 3 configs) -> must ONLY evaluate
        # the remaining 3 unseen configs and stop cleanly with exhausted=True!
        spec2 = rsi.RsiSpec(
            name="dedup-test",
            axes=axes,
            parity_gate=rsi.ParityGate(min_cos=0.99999),
            budget_gens=10,
            min_speedup=1.001,
            seed=42,
        )
        sum2 = rsi.RsiLoopEngine(
            spec=spec2, out_dir=out_dir, ledger_path=ledger_path, eval_fn=eval_fn, resume=True
        ).run()

        self.assertTrue(sum2["exhausted"])
        self.assertEqual(sum2["trials_evaluated"], 6)
        self.assertEqual(sum2["unique_configs"], 6)
        self.assertEqual(len(seen_by_eval), 6)
        self.assertEqual(len(set(seen_by_eval)), 6, "Duplicate config hash was evaluated!")

        # Validate append-only JSONL ledger integrity line by line.
        raw_lines = [ln for ln in ledger_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        self.assertEqual(len(raw_lines), 6)
        parsed = [json.loads(ln) for ln in raw_lines]
        self.assertEqual([r["trial_id"] for r in parsed], [0, 1, 2, 3, 4, 5])
        self.assertEqual(len({r["config_hash"] for r in parsed}), 6)
        for r in parsed:
            for req_key in (
                "timestamp", "gen", "trial_id", "config", "config_hash",
                "macro_flags", "median_ms", "parity_ok", "decision",
                "champion_median_ms", "champion_speedup_vs_baseline",
            ):
                self.assertIn(req_key, r)

        # Final champion should be global optimum {A: 2, B: 30} -> 50 - 10 - 15 = 25.0 ms.
        self.assertEqual(sum2["champion"]["config"], {"A": 2, "B": 30})
        self.assertAlmostEqual(sum2["champion"]["median_ms"], 25.0, places=5)

    # ------------------------------------------------------------------
    # 6. Macro flags & parity gate parser determinism
    # ------------------------------------------------------------------
    def test_macro_flags_and_parity_gate_parser(self) -> None:
        flags = rsi.config_to_macro_flags({"Z_FLAG": True, "A_TILE": 64, "M_PREF": False})
        self.assertEqual(flags, ["-DA_TILE=64", "-DM_PREF=0", "-DZ_FLAG=1"])

        g = rsi.ParityGate.parse("cos>=0.9996,sha256_exact")
        self.assertAlmostEqual(g.min_cos, 0.9996)
        self.assertTrue(g.exact_sha256)
        self.assertTrue(g.require_parity_ok)

        with self.assertRaises(ValueError):
            rsi.ParityGate.parse("invalid_clause")


if __name__ == "__main__":
    unittest.main(verbosity=2)
