#!/usr/bin/env python3
"""Autonomous Closed-Loop P3b .cubin RSI (Recursive Self-Improvement) Driver.

Turns ummInfer's P3b .cubin hot-reload (or standalone SM90 benchmark targets)
into a repeatable, fail-closed, multi-generation kernel evolution loop:

  1. Evaluates Gen 0 baseline and establishes the parity & latency anchor.
  2. Runs multi-generation hybrid Coordinate Hill-Climbing + Evolutionary search
     over mutable -D macro / tile / split-K / warp / prefetch parameter axes,
     strictly deduplicating candidate config hashes.
  3. Enforces a strict fail-closed parity gate (parity_ok, optional min_cos,
     optional exact sha256) and minimum speedup threshold.
  4. Promotes strictly better champions; on live P3b stages, automatically
     triggers atomic `rollback` whenever parity or performance fails.
  5. Appends every trial to an auditable append-only `rsi_ledger.jsonl`.

Zero external dependencies (Python 3 stdlib; optional pyzmq loaded lazily only
when talking to a live ZMQ --reload-endpoint).
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import shlex
import subprocess
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Canonical hashing & macro formatting
# ---------------------------------------------------------------------------

def canonical_config_json(config: Dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, separators=(",", ":"))


def canonical_config_hash(config: Dict[str, Any]) -> str:
    return hashlib.sha256(canonical_config_json(config).encode("utf-8")).hexdigest()[:16]


def config_to_macro_flags(config: Dict[str, Any]) -> List[str]:
    flags: List[str] = []
    for key in sorted(config.keys()):
        val = config[key]
        if isinstance(val, bool):
            val_str = "1" if val else "0"
        else:
            val_str = str(val)
        flags.append(f"-D{key}={val_str}")
    return flags


def _is_finite_pos(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and val > 0.0


def _is_finite_num(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


# ---------------------------------------------------------------------------
# Parity gate & campaign spec
# ---------------------------------------------------------------------------

@dataclass
class ParityGate:
    require_parity_ok: bool = True
    min_cos: Optional[float] = None
    exact_sha256: bool = False

    @classmethod
    def parse(cls, raw: Any) -> "ParityGate":
        if raw is None or raw == "":
            return cls()
        if isinstance(raw, ParityGate):
            return raw
        if isinstance(raw, dict):
            return cls(
                require_parity_ok=bool(raw.get("require_parity_ok", True)),
                min_cos=float(raw["min_cos"]) if raw.get("min_cos") is not None else None,
                exact_sha256=bool(raw.get("exact_sha256", False)),
            )
        if isinstance(raw, str):
            gate = cls()
            parts = [p.strip() for p in raw.split(",") if p.strip()]
            for part in parts:
                low = part.lower()
                if low in ("sha256", "sha256_exact", "exact_sha256", "exact"):
                    gate.exact_sha256 = True
                elif low.startswith("cos>="):
                    gate.min_cos = float(part[5:].strip())
                elif low.startswith("min_cos="):
                    gate.min_cos = float(part[8:].strip())
                elif low == "parity_ok":
                    gate.require_parity_ok = True
                else:
                    raise ValueError(f"Unsupported parity gate clause: {part!r}")
            return gate
        raise TypeError(f"Unsupported parity gate specification: {type(raw).__name__}")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "require_parity_ok": self.require_parity_ok,
            "min_cos": self.min_cos,
            "exact_sha256": self.exact_sha256,
        }


@dataclass
class RsiSpec:
    name: str
    axes: Dict[str, List[Any]]
    baseline: Dict[str, Any] = field(default_factory=dict)
    source: Optional[Path] = None
    arch: str = "sm_90a"
    nvcc: str = "nvcc"
    extra_nvcc_flags: List[str] = field(default_factory=list)
    parity_gate: ParityGate = field(default_factory=ParityGate)
    budget_gens: int = 8
    candidates_per_gen: int = 1
    min_speedup: float = 1.005
    mode: str = "hybrid"
    seed: int = 42
    reload_endpoint: Optional[str] = None
    http_url: Optional[str] = None
    model: str = "qwen3-native"
    prompt: str = "Explain Newton's first law briefly."
    max_tokens: int = 64
    runs: int = 3
    bench_cmd: Optional[str] = None
    probe_cmd: Optional[str] = None
    timeout_s: float = 300.0

    def resolved_baseline(self) -> Dict[str, Any]:
        base: Dict[str, Any] = {}
        for axis, values in self.axes.items():
            if not values:
                raise ValueError(f"Search axis {axis!r} must have at least one value")
            if axis in self.baseline:
                val = self.baseline[axis]
                if val not in values:
                    raise ValueError(
                        f"Baseline value {val!r} for axis {axis!r} not in {values!r}"
                    )
                base[axis] = val
            else:
                base[axis] = values[0]
        return base

    @classmethod
    def from_dict(cls, data: Dict[str, Any], spec_dir: Optional[Path] = None) -> "RsiSpec":
        axes = data.get("axes") or data.get("search_space")
        if not isinstance(axes, dict) or not axes:
            raise ValueError("RSI spec requires a non-empty 'axes' mapping")
        clean_axes: Dict[str, List[Any]] = {}
        for k, v in axes.items():
            if not isinstance(v, list) or not v:
                raise ValueError(f"Axis {k!r} must be a non-empty list")
            # Deduplicate preserving order
            dedup: List[Any] = []
            for item in v:
                if item not in dedup:
                    dedup.append(item)
            clean_axes[str(k)] = dedup

        source_raw = data.get("source")
        source_path: Optional[Path] = None
        if source_raw:
            p = Path(source_raw)
            if not p.is_absolute() and spec_dir is not None:
                p = (spec_dir / p).resolve()
            source_path = p

        return cls(
            name=str(data.get("name", "rsi-campaign")),
            axes=clean_axes,
            baseline=dict(data.get("baseline", {})),
            source=source_path,
            arch=str(data.get("arch", "sm_90a")),
            nvcc=str(data.get("nvcc", "nvcc")),
            extra_nvcc_flags=list(data.get("extra_nvcc_flags", [])),
            parity_gate=ParityGate.parse(data.get("parity_gate")),
            budget_gens=int(data.get("budget_gens", 8)),
            candidates_per_gen=max(1, int(data.get("candidates_per_gen", 1))),
            min_speedup=float(data.get("min_speedup", 1.005)),
            mode=str(data.get("mode", "hybrid")),
            seed=int(data.get("seed", 42)),
            reload_endpoint=data.get("reload_endpoint"),
            http_url=data.get("http_url"),
            model=str(data.get("model", "qwen3-native")),
            prompt=str(data.get("prompt", "Explain Newton's first law briefly.")),
            max_tokens=int(data.get("max_tokens", 64)),
            runs=int(data.get("runs", 3)),
            bench_cmd=data.get("bench_cmd"),
            probe_cmd=data.get("probe_cmd"),
            timeout_s=float(data.get("timeout_s", 300.0)),
        )


# ---------------------------------------------------------------------------
# Trial evaluation & ledger records
# ---------------------------------------------------------------------------

@dataclass
class EvalMetrics:
    compile_ok: bool = True
    exec_ok: bool = True
    compile_ms: float = 0.0
    cubin_path: Optional[str] = None
    cubin_sha256: Optional[str] = None
    median_ms: Optional[float] = None
    p95_ms: Optional[float] = None
    parity_ok: Optional[bool] = None
    cos: Optional[float] = None
    output_sha256: Optional[str] = None
    error: Optional[str] = None
    extra_metrics: Dict[str, Any] = field(default_factory=dict)
    reloaded_live: bool = False


def check_parity_gate(
    metrics: EvalMetrics,
    gate: ParityGate,
    baseline_sha256: Optional[str] = None,
) -> Tuple[bool, str]:
    """Strict fail-closed parity gate."""
    if not metrics.compile_ok:
        return False, f"compile_failed: {metrics.error or 'unknown'}"
    if not metrics.exec_ok:
        return False, f"exec_failed: {metrics.error or 'unknown'}"
    if not _is_finite_pos(metrics.median_ms):
        return False, f"invalid_median_ms: {metrics.median_ms!r}"
    if gate.require_parity_ok:
        if metrics.parity_ok is not True:
            return False, f"parity_ok_not_true: {metrics.parity_ok!r}"
    if gate.min_cos is not None:
        if not _is_finite_num(metrics.cos):
            return False, f"missing_or_nan_cos: {metrics.cos!r}"
        if float(metrics.cos) < gate.min_cos:
            return False, f"cos_below_gate: {metrics.cos:.7f} < {gate.min_cos:.7f}"
    if gate.exact_sha256:
        if not metrics.output_sha256:
            return False, "missing_output_sha256"
        if baseline_sha256 is not None and metrics.output_sha256 != baseline_sha256:
            return False, f"sha256_mismatch: {metrics.output_sha256} != {baseline_sha256}"
    return True, "ok"


# ---------------------------------------------------------------------------
# P3b compile, ZMQ control, HTTP & command evaluation helpers
# ---------------------------------------------------------------------------

def compile_cubin(
    source: Path,
    output: Path,
    arch: str = "sm_90a",
    nvcc: str = "nvcc",
    macro_flags: Sequence[str] = (),
    extra_flags: Sequence[str] = (),
    timeout_s: float = 180.0,
) -> Tuple[float, str, int]:
    cmd = [
        nvcc,
        "--cubin",
        f"-arch={arch}",
        "-O3",
        *extra_flags,
        *macro_flags,
        str(source),
        "-o",
        str(output),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    compile_ms = (time.monotonic() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"nvcc failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
        )
    data = output.read_bytes()
    return compile_ms, hashlib.sha256(data).hexdigest(), len(data)


def send_zmq_control(endpoint: str, payload: Dict[str, Any], timeout_ms: int = 30000) -> Dict[str, Any]:
    import zmq  # lazy import so offline & --bench-cmd modes require zero external deps

    ctx = zmq.Context.instance()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, timeout_ms)
    sock.setsockopt(zmq.SNDTIMEO, timeout_ms)
    try:
        sock.connect(endpoint)
        sock.send(json.dumps(payload).encode("utf-8"))
        raw = sock.recv()
        return json.loads(raw.decode("utf-8"))
    finally:
        sock.close()


def probe_http_endpoint(
    url: str, model: str, prompt: str, max_tokens: int, runs: int = 3
) -> EvalMetrics:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }).encode("utf-8")
    latencies: List[float] = []
    texts: List[str] = []
    for _ in range(max(1, runs)):
        req = urllib.request.Request(
            url, data=body, headers={"Content-Type": "application/json"}, method="POST"
        )
        t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=120) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        latencies.append((time.monotonic() - t0) * 1000.0)
        texts.append(payload["choices"][0]["message"]["content"])
    latencies.sort()
    median_ms = latencies[len(latencies) // 2]
    p95_idx = min(len(latencies) - 1, int(math.ceil(0.95 * len(latencies))) - 1)
    p95_ms = latencies[p95_idx]
    sha = hashlib.sha256(texts[-1].encode("utf-8")).hexdigest()
    return EvalMetrics(
        compile_ok=True,
        exec_ok=True,
        median_ms=round(median_ms, 4),
        p95_ms=round(p95_ms, 4),
        parity_ok=True,
        output_sha256=sha,
        extra_metrics={"latencies_ms": [round(x, 3) for x in latencies]},
    )


def parse_json_metrics_from_stdout(stdout: str) -> Dict[str, Any]:
    text = stdout.strip()
    if not text:
        raise ValueError("Benchmark command produced empty stdout")
    # Try whole stdout first.
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fall back to the last JSON-object line in stdout.
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"No JSON metrics object found in stdout: {text[-400:]!r}")


def metrics_from_payload(payload: Dict[str, Any]) -> EvalMetrics:
    known = {
        "compile_ok", "exec_ok", "compile_ms", "cubin_path", "cubin_sha256",
        "median_ms", "p95_ms", "parity_ok", "cos", "output_sha256", "sha256",
        "text_sha256", "error", "extra_metrics",
    }
    sha = payload.get("output_sha256") or payload.get("sha256") or payload.get("text_sha256")
    extra = dict(payload.get("extra_metrics") or {})
    for k, v in payload.items():
        if k not in known:
            extra[k] = v
    return EvalMetrics(
        compile_ok=bool(payload.get("compile_ok", True)),
        exec_ok=bool(payload.get("exec_ok", True)),
        compile_ms=float(payload.get("compile_ms", 0.0)),
        cubin_path=payload.get("cubin_path"),
        cubin_sha256=payload.get("cubin_sha256"),
        median_ms=float(payload["median_ms"]) if _is_finite_num(payload.get("median_ms")) else None,
        p95_ms=float(payload["p95_ms"]) if _is_finite_num(payload.get("p95_ms")) else None,
        parity_ok=payload.get("parity_ok") if isinstance(payload.get("parity_ok"), bool) else None,
        cos=float(payload["cos"]) if _is_finite_num(payload.get("cos")) else None,
        output_sha256=str(sha) if sha is not None else None,
        error=payload.get("error"),
        extra_metrics=extra,
    )


def run_shell_template(
    template: str,
    context: Dict[str, Any],
    timeout_s: float = 300.0,
) -> EvalMetrics:
    cmd = template.format(**context)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=timeout_s
        )
    except subprocess.TimeoutExpired as exc:
        return EvalMetrics(
            compile_ok=True,
            exec_ok=False,
            error=f"timeout after {timeout_s}s: {exc}",
        )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[-400:]
        return EvalMetrics(
            compile_ok=True,
            exec_ok=False,
            error=f"rc={proc.returncode}: {err}",
        )
    try:
        payload = parse_json_metrics_from_stdout(proc.stdout)
    except Exception as exc:
        return EvalMetrics(
            compile_ok=True,
            exec_ok=False,
            error=f"parse_error: {exc}",
        )
    m = metrics_from_payload(payload)
    m.extra_metrics.setdefault("wall_ms", round(elapsed_ms, 2))
    return m


# ---------------------------------------------------------------------------
# Search strategy: Coordinate Hill-Climbing + Evolutionary Search
# ---------------------------------------------------------------------------

class CandidateProposer:
    """Deterministic multi-generation proposer with strict config-hash dedup."""

    def __init__(
        self,
        axes: Dict[str, List[Any]],
        mode: str = "hybrid",
        seed: int = 42,
        seen_hashes: Optional[Iterable[str]] = None,
    ) -> None:
        self.axes = {k: list(v) for k, v in axes.items()}
        self.axis_names = sorted(self.axes.keys())
        self.mode = mode
        self.rng = random.Random(seed)
        self.seen_hashes: set[str] = set(seen_hashes or ())
        self.axis_wins: Dict[str, int] = {k: 0 for k in self.axis_names}
        self._last_improved_axis: Optional[str] = None
        self._last_improved_dir: int = 0
        self._axis_order: List[str] = list(self.axis_names)
        self.rng.shuffle(self._axis_order)
        self._axis_cursor: int = 0
        self._suboptimal_vals: Dict[str, set] = {k: set() for k in self.axis_names}
        self._total_space = 1
        for vals in self.axes.values():
            self._total_space *= len(vals)

    @property
    def total_space(self) -> int:
        return self._total_space

    def mark_seen(self, config: Dict[str, Any]) -> str:
        h = canonical_config_hash(config)
        self.seen_hashes.add(h)
        return h

    def record_promotion(self, prev_champ: Dict[str, Any], new_champ: Dict[str, Any]) -> None:
        changed = [a for a in self.axis_names if prev_champ.get(a) != new_champ.get(a)]
        for axis in changed:
            self.axis_wins[axis] += 1
            self._suboptimal_vals[axis].add(prev_champ.get(axis))
        if len(changed) == 1:
            axis = changed[0]
            vals = self.axes[axis]
            try:
                old_i = vals.index(prev_champ[axis])
                new_i = vals.index(new_champ[axis])
                self._last_improved_axis = axis
                self._last_improved_dir = 1 if new_i > old_i else -1
            except ValueError:
                self._last_improved_axis = None
                self._last_improved_dir = 0
        else:
            self._last_improved_axis = None
            self._last_improved_dir = 0

    def _coordinate_neighbors(self, center: Dict[str, Any]) -> List[Dict[str, Any]]:
        primary: List[Dict[str, Any]] = []
        secondary: List[Dict[str, Any]] = []

        # 1. If a single axis just improved, try continuing in the same direction first.
        if self._last_improved_axis is not None and self._last_improved_dir != 0:
            axis = self._last_improved_axis
            vals = self.axes[axis]
            try:
                cur_i = vals.index(center[axis])
            except ValueError:
                cur_i = -1
            next_i = cur_i + self._last_improved_dir
            if 0 <= next_i < len(vals):
                cand = dict(center)
                cand[axis] = vals[next_i]
                if canonical_config_hash(cand) not in self.seen_hashes:
                    primary.append(cand)

        # 2. Sweep all axes in round-robin order, trying fresh values before
        #    values previously beaten during promotions.
        n_axes = len(self._axis_order)
        if n_axes > 0:
            rotated = [
                self._axis_order[(self._axis_cursor + k) % n_axes]
                for k in range(n_axes)
            ]
            self._axis_cursor = (self._axis_cursor + 1) % n_axes
        else:
            rotated = []

        for axis in rotated:
            vals = self.axes[axis]
            if len(vals) <= 1:
                continue
            cur = center[axis]
            try:
                idx = vals.index(cur)
            except ValueError:
                idx = 0
            order = sorted(
                (i for i in range(len(vals)) if i != idx),
                key=lambda i: (abs(i - idx), i),
            )
            for i in order:
                cand = dict(center)
                cand[axis] = vals[i]
                h = canonical_config_hash(cand)
                if h in self.seen_hashes:
                    continue
                if vals[i] in self._suboptimal_vals[axis]:
                    secondary.append(cand)
                else:
                    primary.append(cand)
        return primary + secondary

    def _evolutionary_candidate(
        self, champion: Dict[str, Any], archive: Sequence[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        # Try crossover between champion & an archive parent + 1-2 axis mutations.
        mutable_axes = [a for a in self.axis_names if len(self.axes[a]) > 1]
        if not mutable_axes:
            return None
        for _ in range(64):
            cand = dict(champion)
            if len(archive) >= 2 and self.rng.random() < 0.5:
                parent_b = self.rng.choice(archive)
                for axis in mutable_axes:
                    if self.rng.random() < 0.5:
                        cand[axis] = parent_b[axis]
            n_mut = min(len(mutable_axes), 2 if len(mutable_axes) >= 2 else 1)
            for axis in self.rng.sample(mutable_axes, n_mut):
                choices = [v for v in self.axes[axis] if v != cand[axis]]
                if choices:
                    cand[axis] = self.rng.choice(choices)
            if canonical_config_hash(cand) not in self.seen_hashes:
                return cand
        return None

    def _exhaustive_fallback(self) -> Optional[Dict[str, Any]]:
        # When search space is small and randomized probing collides, find any unseen point.
        if self._total_space > 50000:
            return None
        value_lists = [self.axes[a] for a in self.axis_names]
        for combo in itertools.product(*value_lists):
            cand = dict(zip(self.axis_names, combo))
            if canonical_config_hash(cand) not in self.seen_hashes:
                return cand
        return None

    def propose(
        self,
        gen: int,
        champion: Dict[str, Any],
        archive: Sequence[Dict[str, Any]],
        count: int = 1,
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        local_seen = set(self.seen_hashes)

        def accept(cand: Optional[Dict[str, Any]]) -> bool:
            if cand is None:
                return False
            h = canonical_config_hash(cand)
            if h in local_seen:
                return False
            local_seen.add(h)
            out.append(cand)
            return True

        while len(out) < count:
            if len(local_seen) >= self._total_space:
                break

            cand: Optional[Dict[str, Any]] = None
            if self.mode == "hill_climb":
                for nb in self._coordinate_neighbors(champion):
                    if canonical_config_hash(nb) not in local_seen:
                        cand = nb
                        break
                if cand is None:
                    cand = self._evolutionary_candidate(champion, archive)
            elif self.mode == "evolutionary":
                cand = self._evolutionary_candidate(champion, archive)
                if cand is None:
                    for nb in self._coordinate_neighbors(champion):
                        if canonical_config_hash(nb) not in local_seen:
                            cand = nb
                            break
            else:  # hybrid: primarily coordinate hill-climbing, periodic evolutionary jump
                do_evo = (gen >= 3 and gen % 3 == 0 and len(archive) >= 2)
                if do_evo:
                    cand = self._evolutionary_candidate(champion, archive)
                if cand is None:
                    for nb in self._coordinate_neighbors(champion):
                        if canonical_config_hash(nb) not in local_seen:
                            cand = nb
                            break
                if cand is None:
                    cand = self._evolutionary_candidate(champion, archive)

            if cand is None or canonical_config_hash(cand) in local_seen:
                # Deterministic fallback scan for small spaces.
                cand = None
                if self._total_space <= 50000:
                    value_lists = [self.axes[a] for a in self.axis_names]
                    for combo in itertools.product(*value_lists):
                        probe = dict(zip(self.axis_names, combo))
                        if canonical_config_hash(probe) not in local_seen:
                            cand = probe
                            break

            if not accept(cand):
                break
        return out


# ---------------------------------------------------------------------------
# Append-only JSONL Ledger
# ---------------------------------------------------------------------------

class RsiLedger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, record: Dict[str, Any]) -> None:
        line = json.dumps(record, ensure_ascii=False, sort_keys=False)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())

    def read_all(self) -> List[Dict[str, Any]]:
        if not self.path.exists():
            return []
        rows: List[Dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                rows.append(json.loads(raw))
        return rows


# ---------------------------------------------------------------------------
# Core RSI Closed-Loop Engine
# ---------------------------------------------------------------------------

CompileFn = Callable[[Dict[str, Any], int, int, Path], Tuple[float, Path, str]]
ControlFn = Callable[[str, Dict[str, Any]], Dict[str, Any]]
EvalFn = Callable[[Dict[str, Any], int, int, Optional[Path]], EvalMetrics]


class RsiLoopEngine:
    def __init__(
        self,
        spec: RsiSpec,
        out_dir: Path,
        ledger_path: Optional[Path] = None,
        eval_fn: Optional[EvalFn] = None,
        compile_fn: Optional[CompileFn] = None,
        control_fn: Optional[ControlFn] = None,
        resume: bool = False,
    ) -> None:
        self.spec = spec
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = RsiLedger(ledger_path or (self.out_dir / "rsi_ledger.jsonl"))
        self.eval_fn = eval_fn
        self.compile_fn = compile_fn
        self.control_fn = control_fn or send_zmq_control
        self.resume = resume

        self.seen_hashes: set[str] = set()
        self.baseline_record: Optional[Dict[str, Any]] = None
        self.champion_record: Optional[Dict[str, Any]] = None
        self.archive: List[Dict[str, Any]] = []  # sorted by median_ms ascending
        self.trial_counter: int = 0
        self.start_gen: int = 1
        self.promotions: int = 0
        self.rejections: int = 0
        self.rollbacks: int = 0

        if self.resume:
            self._load_existing_ledger()

    def _load_existing_ledger(self) -> None:
        rows = self.ledger.read_all()
        if not rows:
            return
        for row in rows:
            ch = row.get("config_hash")
            if ch:
                self.seen_hashes.add(ch)
            tid = int(row.get("trial_id", 0))
            if tid >= self.trial_counter:
                self.trial_counter = tid + 1
            gen = int(row.get("gen", 0))
            if gen >= self.start_gen:
                self.start_gen = gen + 1
            dec = row.get("decision")
            if dec == "baseline" and self.baseline_record is None:
                self.baseline_record = row
                self.champion_record = row
                self._add_to_archive(row)
            elif dec == "promote":
                self.champion_record = row
                self._add_to_archive(row)
                self.promotions += 1
            elif dec and dec.startswith("reject"):
                self.rejections += 1
            if row.get("rolled_back"):
                self.rollbacks += 1

    def _add_to_archive(self, rec: Dict[str, Any], max_k: int = 8) -> None:
        if not _is_finite_pos(rec.get("median_ms")):
            return
        self.archive.append(rec)
        self.archive.sort(key=lambda r: float(r["median_ms"]))
        if len(self.archive) > max_k:
            del self.archive[max_k:]

    def _default_compile(
        self, config: Dict[str, Any], gen: int, trial_id: int
    ) -> Tuple[float, Path, str]:
        if self.compile_fn is not None:
            return self.compile_fn(config, gen, trial_id, self.out_dir)
        if self.spec.source is None:
            raise ValueError("Cannot compile .cubin without spec.source")
        cfg_hash = canonical_config_hash(config)
        cubin_path = self.out_dir / f"{self.spec.source.stem}_g{gen}_t{trial_id}_{cfg_hash}.cubin"
        compile_ms, sha, _ = compile_cubin(
            source=self.spec.source,
            output=cubin_path,
            arch=self.spec.arch,
            nvcc=self.spec.nvcc,
            macro_flags=config_to_macro_flags(config),
            extra_flags=self.spec.extra_nvcc_flags,
            timeout_s=self.spec.timeout_s,
        )
        return compile_ms, cubin_path, sha

    def _evaluate_candidate(
        self, config: Dict[str, Any], gen: int, trial_id: int
    ) -> EvalMetrics:
        macro_flags = config_to_macro_flags(config)
        macro_str = " ".join(shlex.quote(f) for f in macro_flags)
        cfg_json = canonical_config_json(config)
        cfg_hash = canonical_config_hash(config)

        # Case 1: Live P3b ZMQ hot-reload endpoint
        if self.spec.reload_endpoint:
            try:
                compile_ms, cubin_path, cubin_sha = self._default_compile(config, gen, trial_id)
            except Exception as exc:
                return EvalMetrics(compile_ok=False, exec_ok=False, error=str(exc))

            try:
                reply = self.control_fn(
                    self.spec.reload_endpoint,
                    {
                        "op": "reload_cubin",
                        "cubin_path": str(cubin_path),
                        "expected_sha256": cubin_sha,
                    },
                )
            except Exception as exc:
                return EvalMetrics(
                    compile_ok=True,
                    exec_ok=False,
                    compile_ms=round(compile_ms, 3),
                    cubin_path=str(cubin_path),
                    cubin_sha256=cubin_sha,
                    error=f"reload_rpc_error: {exc}",
                )

            if not reply.get("committed"):
                return EvalMetrics(
                    compile_ok=True,
                    exec_ok=False,
                    compile_ms=round(compile_ms, 3),
                    cubin_path=str(cubin_path),
                    cubin_sha256=cubin_sha,
                    error=f"reload_not_committed: {reply}",
                )

            # Live kernel is now active; any failure below requires rollback!
            if self.eval_fn is not None:
                m = self.eval_fn(config, gen, trial_id, cubin_path)
            elif self.spec.probe_cmd:
                m = run_shell_template(
                    self.spec.probe_cmd,
                    {
                        "macro_flags": macro_str,
                        "macros": macro_str,
                        "config_json": shlex.quote(cfg_json),
                        "config_hash": cfg_hash,
                        "cubin": shlex.quote(str(cubin_path)),
                        "out_dir": shlex.quote(str(self.out_dir)),
                        "work_dir": shlex.quote(str(self.out_dir)),
                        "gen": gen,
                        "trial_id": trial_id,
                        "arch": self.spec.arch,
                    },
                    timeout_s=self.spec.timeout_s,
                )
            elif self.spec.http_url:
                try:
                    m = probe_http_endpoint(
                        self.spec.http_url,
                        self.spec.model,
                        self.spec.prompt,
                        self.spec.max_tokens,
                        runs=self.spec.runs,
                    )
                except Exception as exc:
                    m = EvalMetrics(compile_ok=True, exec_ok=False, error=str(exc))
            else:
                m = EvalMetrics(
                    compile_ok=True,
                    exec_ok=False,
                    error="reload_endpoint requires eval_fn, probe_cmd, or http_url",
                )

            m.compile_ms = round(compile_ms, 3)
            m.cubin_path = str(cubin_path)
            m.cubin_sha256 = cubin_sha
            m.reloaded_live = True
            return m

        # Case 2: Injected Python evaluator (used by tests or custom orchestrators)
        if self.eval_fn is not None:
            cubin_path = None
            compile_ms = 0.0
            cubin_sha = None
            if self.compile_fn is not None:
                try:
                    compile_ms, cubin_path, cubin_sha = self._default_compile(config, gen, trial_id)
                except Exception as exc:
                    return EvalMetrics(compile_ok=False, exec_ok=False, error=str(exc))
            m = self.eval_fn(config, gen, trial_id, cubin_path)
            if cubin_path is not None:
                m.compile_ms = round(compile_ms, 3)
                m.cubin_path = str(cubin_path)
                m.cubin_sha256 = cubin_sha
            return m

        # Case 3: Standalone benchmark command (--bench-cmd)
        if not self.spec.bench_cmd:
            raise ValueError("RSI spec requires either reload_endpoint, bench_cmd, or eval_fn")

        cubin_path_str = ""
        compile_ms = 0.0
        cubin_sha = None
        if "{cubin}" in self.spec.bench_cmd and self.spec.source is not None:
            try:
                compile_ms, cubin_path, cubin_sha = self._default_compile(config, gen, trial_id)
                cubin_path_str = str(cubin_path)
            except Exception as exc:
                return EvalMetrics(compile_ok=False, exec_ok=False, error=str(exc))

        m = run_shell_template(
            self.spec.bench_cmd,
            {
                "macro_flags": macro_str,
                "macros": macro_str,
                "config_json": shlex.quote(cfg_json),
                "config_hash": cfg_hash,
                "cubin": shlex.quote(cubin_path_str),
                "out_dir": shlex.quote(str(self.out_dir)),
                "work_dir": shlex.quote(str(self.out_dir)),
                "gen": gen,
                "trial_id": trial_id,
                "arch": self.spec.arch,
            },
            timeout_s=self.spec.timeout_s,
        )
        if compile_ms > 0.0 and m.compile_ms == 0.0:
            m.compile_ms = round(compile_ms, 3)
        if cubin_sha and not m.cubin_sha256:
            m.cubin_sha256 = cubin_sha
            m.cubin_path = cubin_path_str
        return m

    def _trigger_rollback(self) -> Tuple[bool, Optional[Dict[str, Any]]]:
        if not self.spec.reload_endpoint:
            return False, None
        try:
            reply = self.control_fn(self.spec.reload_endpoint, {"op": "rollback"})
            self.rollbacks += 1
            return True, reply
        except Exception as exc:
            self.rollbacks += 1
            return True, {"committed": False, "error": str(exc)}

    def _make_record(
        self,
        gen: int,
        trial_id: int,
        config: Dict[str, Any],
        metrics: EvalMetrics,
        decision: str,
        reason: str,
        rolled_back: bool = False,
        rollback_reply: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg_hash = canonical_config_hash(config)
        base_ms = (
            float(self.baseline_record["median_ms"])
            if self.baseline_record and _is_finite_pos(self.baseline_record.get("median_ms"))
            else None
        )
        champ_ms = (
            float(self.champion_record["median_ms"])
            if self.champion_record and _is_finite_pos(self.champion_record.get("median_ms"))
            else None
        )
        med = float(metrics.median_ms) if _is_finite_pos(metrics.median_ms) else None

        speedup_vs_base = round(base_ms / med, 6) if (base_ms and med) else None
        speedup_vs_champ = round(champ_ms / med, 6) if (champ_ms and med) else None

        # Effective champion after this trial's decision
        eff_champ_hash = (
            cfg_hash
            if decision in ("baseline", "promote")
            else (self.champion_record["config_hash"] if self.champion_record else None)
        )
        eff_champ_ms = (
            med
            if decision in ("baseline", "promote")
            else champ_ms
        )
        eff_champ_speedup = (
            round(base_ms / eff_champ_ms, 6)
            if (base_ms and eff_champ_ms)
            else (1.0 if decision == "baseline" and med else None)
        )

        rec: Dict[str, Any] = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "campaign": self.spec.name,
            "gen": gen,
            "trial_id": trial_id,
            "config": config,
            "config_hash": cfg_hash,
            "macro_flags": config_to_macro_flags(config),
            "compile_ms": round(metrics.compile_ms, 3),
            "cubin_sha256": metrics.cubin_sha256,
            "median_ms": round(med, 6) if med is not None else None,
            "p95_ms": round(float(metrics.p95_ms), 6) if _is_finite_num(metrics.p95_ms) else None,
            "parity_ok": metrics.parity_ok,
            "cos": round(float(metrics.cos), 7) if _is_finite_num(metrics.cos) else None,
            "output_sha256": metrics.output_sha256,
            "speedup_vs_baseline": speedup_vs_base if decision != "baseline" else 1.0,
            "speedup_vs_champion": speedup_vs_champ if decision != "baseline" else 1.0,
            "decision": decision,
            "reason": reason,
            "rolled_back": rolled_back,
            "champion_config_hash": eff_champ_hash,
            "champion_median_ms": round(eff_champ_ms, 6) if eff_champ_ms is not None else None,
            "champion_speedup_vs_baseline": eff_champ_speedup,
            "extra_metrics": metrics.extra_metrics,
        }
        if rollback_reply is not None:
            rec["rollback_reply"] = rollback_reply
        if metrics.error:
            rec["error"] = metrics.error
        return rec

    def run(self) -> Dict[str, Any]:
        proposer = CandidateProposer(
            axes=self.spec.axes,
            mode=self.spec.mode,
            seed=self.spec.seed,
            seen_hashes=self.seen_hashes,
        )

        # ---- Gen 0: Baseline ----
        if self.baseline_record is None:
            base_cfg = self.spec.resolved_baseline()
            proposer.mark_seen(base_cfg)
            self.seen_hashes.add(canonical_config_hash(base_cfg))
            tid = self.trial_counter
            self.trial_counter += 1

            base_metrics = self._evaluate_candidate(base_cfg, gen=0, trial_id=tid)
            ok, reason = check_parity_gate(base_metrics, self.spec.parity_gate, baseline_sha256=None)
            if not ok:
                rolled_back = False
                rb_reply = None
                if base_metrics.reloaded_live:
                    rolled_back, rb_reply = self._trigger_rollback()
                rec = self._make_record(
                    0, tid, base_cfg, base_metrics,
                    decision="reject_baseline",
                    reason=reason,
                    rolled_back=rolled_back,
                    rollback_reply=rb_reply,
                )
                self.ledger.append(rec)
                raise RuntimeError(f"Gen 0 baseline failed parity/eval gate: {reason}")

            rec = self._make_record(
                0, tid, base_cfg, base_metrics,
                decision="baseline",
                reason="baseline_established",
            )
            self.baseline_record = rec
            self.champion_record = rec
            self._add_to_archive(rec)
            self.ledger.append(rec)

        assert self.baseline_record is not None
        assert self.champion_record is not None
        baseline_sha = self.baseline_record.get("output_sha256")
        exhausted = False

        # ---- Generations 1 .. budget_gens ----
        end_gen = self.start_gen + self.spec.budget_gens - 1
        for gen in range(self.start_gen, end_gen + 1):
            archive_cfgs = [r["config"] for r in self.archive]
            candidates = proposer.propose(
                gen=gen,
                champion=self.champion_record["config"],
                archive=archive_cfgs,
                count=self.spec.candidates_per_gen,
            )
            if not candidates:
                exhausted = True
                break

            for cand_cfg in candidates:
                cand_hash = proposer.mark_seen(cand_cfg)
                self.seen_hashes.add(cand_hash)
                tid = self.trial_counter
                self.trial_counter += 1

                metrics = self._evaluate_candidate(cand_cfg, gen=gen, trial_id=tid)
                parity_pass, parity_reason = check_parity_gate(
                    metrics, self.spec.parity_gate, baseline_sha256=baseline_sha
                )

                rolled_back = False
                rb_reply = None

                if not metrics.compile_ok:
                    decision = "reject_compile"
                    reason = parity_reason
                    self.rejections += 1
                elif not metrics.exec_ok:
                    decision = "reject_exec"
                    reason = parity_reason
                    self.rejections += 1
                    if metrics.reloaded_live:
                        rolled_back, rb_reply = self._trigger_rollback()
                elif not parity_pass:
                    decision = "reject_parity"
                    reason = parity_reason
                    self.rejections += 1
                    if metrics.reloaded_live:
                        rolled_back, rb_reply = self._trigger_rollback()
                else:
                    champ_ms = float(self.champion_record["median_ms"])
                    cand_ms = float(metrics.median_ms)  # validated positive finite
                    speedup_vs_champ = champ_ms / cand_ms
                    if speedup_vs_champ >= self.spec.min_speedup:
                        decision = "promote"
                        reason = (
                            f"speedup_vs_champion={speedup_vs_champ:.4f}x "
                            f">= {self.spec.min_speedup:.4f}x"
                        )
                        prev_champ_cfg = dict(self.champion_record["config"])
                        rec = self._make_record(
                            gen, tid, cand_cfg, metrics,
                            decision=decision,
                            reason=reason,
                        )
                        self.champion_record = rec
                        self._add_to_archive(rec)
                        proposer.record_promotion(prev_champ_cfg, cand_cfg)
                        self.promotions += 1
                        self.ledger.append(rec)
                        continue
                    else:
                        decision = "reject_perf"
                        reason = (
                            f"speedup_vs_champion={speedup_vs_champ:.4f}x "
                            f"< {self.spec.min_speedup:.4f}x"
                        )
                        self.rejections += 1
                        if metrics.reloaded_live:
                            rolled_back, rb_reply = self._trigger_rollback()
                        # Valid parity point can still help evolutionary diversity.
                        rec = self._make_record(
                            gen, tid, cand_cfg, metrics,
                            decision=decision,
                            reason=reason,
                            rolled_back=rolled_back,
                            rollback_reply=rb_reply,
                        )
                        self._add_to_archive(rec)
                        self.ledger.append(rec)
                        continue

                rec = self._make_record(
                    gen, tid, cand_cfg, metrics,
                    decision=decision,
                    reason=reason,
                    rolled_back=rolled_back,
                    rollback_reply=rb_reply,
                )
                self.ledger.append(rec)

        all_rows = self.ledger.read_all()
        speedup_curve = [
            {
                "gen": r["gen"],
                "trial_id": r["trial_id"],
                "decision": r["decision"],
                "median_ms": r["median_ms"],
                "champion_median_ms": r["champion_median_ms"],
                "champion_speedup_vs_baseline": r["champion_speedup_vs_baseline"],
            }
            for r in all_rows
        ]
        return {
            "campaign": self.spec.name,
            "arch": self.spec.arch,
            "parity_gate": self.spec.parity_gate.to_dict(),
            "trials_evaluated": len(all_rows),
            "unique_configs": len(self.seen_hashes),
            "search_space_size": proposer.total_space,
            "exhausted": exhausted,
            "promotions": self.promotions,
            "rejections": self.rejections,
            "rollbacks": self.rollbacks,
            "baseline": self.baseline_record,
            "champion": self.champion_record,
            "speedup_curve": speedup_curve,
            "ledger_path": str(self.ledger.path),
        }


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ummInfer Autonomous P3b .cubin Closed-Loop RSI Kernel Evolver"
    )
    p.add_argument("--spec", type=Path, required=True, help="JSON search-space / campaign spec")
    p.add_argument("--arch", help="Override CUDA arch (default: spec.arch or sm_90a)")
    p.add_argument("--nvcc", help="Override nvcc binary path")
    p.add_argument(
        "--parity-gate",
        help="Override parity gate (e.g. 'cos>=0.99999', 'sha256_exact', 'cos>=0.9996,sha256_exact')",
    )
    p.add_argument("--budget-gens", type=int, help="Override number of evolution generations")
    p.add_argument("--candidates-per-gen", type=int, help="Override candidates per generation")
    p.add_argument("--min-speedup", type=float, help="Override minimum speedup ratio to promote")
    p.add_argument("--mode", choices=["hybrid", "hill_climb", "evolutionary"], help="Search mode")
    p.add_argument("--seed", type=int, help="Deterministic RNG seed")
    p.add_argument("--reload-endpoint", help="Live stage ZMQ REP endpoint for P3b hot-reload")
    p.add_argument("--http-url", help="Live stage /v1/chat/completions probe URL")
    p.add_argument("--probe-cmd", help="Custom probe command run after live P3b hot-reload")
    p.add_argument("--bench-cmd", help="Standalone SM90 benchmark command template")
    p.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()) / "umminfer_rsi")
    p.add_argument("--ledger", type=Path, help="Append-only JSONL ledger path (default: <out-dir>/rsi_ledger.jsonl)")
    p.add_argument("--resume", action="store_true", help="Resume from existing ledger skipping seen configs")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    spec_data = json.loads(args.spec.read_text(encoding="utf-8"))
    spec = RsiSpec.from_dict(spec_data, spec_dir=args.spec.resolve().parent)

    if args.arch:
        spec.arch = args.arch
    if args.nvcc:
        spec.nvcc = args.nvcc
    if args.parity_gate is not None:
        spec.parity_gate = ParityGate.parse(args.parity_gate)
    if args.budget_gens is not None:
        spec.budget_gens = args.budget_gens
    if args.candidates_per_gen is not None:
        spec.candidates_per_gen = max(1, args.candidates_per_gen)
    if args.min_speedup is not None:
        spec.min_speedup = args.min_speedup
    if args.mode:
        spec.mode = args.mode
    if args.seed is not None:
        spec.seed = args.seed
    if args.reload_endpoint:
        spec.reload_endpoint = args.reload_endpoint
    if args.http_url:
        spec.http_url = args.http_url
    if args.probe_cmd:
        spec.probe_cmd = args.probe_cmd
    if args.bench_cmd:
        spec.bench_cmd = args.bench_cmd

    engine = RsiLoopEngine(
        spec=spec,
        out_dir=args.out_dir,
        ledger_path=args.ledger,
        resume=args.resume,
    )
    summary = engine.run()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
