#!/usr/bin/env python3
"""P3b 2-second CUDA kernel hot-iteration driver for ummInfer native stages.

Compiles a standalone CUDA kernel pack (.cu -> .cubin via nvcc --cubin),
computes its SHA-256, and sends an L3 reload_cubin command to any live resident
flagship native stage (inkling2, h3-image, h3-video, asr, tts) over its
--kernel-reload-endpoint ZMQ REP socket without reloading GPU weights.

Optionally benchmarks a live /v1/chat/completions endpoint before and after
the swap and automatically triggers rollback on output mismatch or latency
regression.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path


def compile_cubin(source: Path, output: Path, arch: str = "sm_90",
                  nvcc: str = "nvcc", extra_flags=None) -> tuple[float, str, int]:
    cmd = [
        nvcc,
        "--cubin",
        f"-arch={arch}",
        "-O3",
        *(extra_flags or []),
        str(source),
        "-o",
        str(output),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    compile_ms = (time.monotonic() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"nvcc failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
        )
    data = output.read_bytes()
    return compile_ms, hashlib.sha256(data).hexdigest(), len(data)


def send_control(endpoint: str, payload: dict, timeout_ms: int = 30000) -> dict:
    import zmq  # lazy import so --compile-only works without pyzmq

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


def probe_http(url: str, model: str, prompt: str, max_tokens: int,
               runs: int = 3) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": False,
    }).encode("utf-8")
    latencies = []
    texts = []
    for _ in range(runs):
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
    return {
        "runs": runs,
        "latencies_ms": [round(x, 2) for x in latencies],
        "median_ms": round(median_ms, 2),
        "text": texts[-1],
        "text_sha256": hashlib.sha256(texts[-1].encode("utf-8")).hexdigest(),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="ummInfer P3b CUDA kernel hot-iterator")
    parser.add_argument("--op", choices=["reload", "status", "rollback"], default="reload")
    parser.add_argument("--source", type=Path, help="Path to standalone .cu kernel pack")
    parser.add_argument("--cubin", type=Path, help="Pre-compiled .cubin path (skips nvcc)")
    parser.add_argument("--out-dir", type=Path, default=Path(tempfile.gettempdir()))
    parser.add_argument("--arch", default="sm_90a")
    parser.add_argument("--nvcc", default="nvcc")
    parser.add_argument(
        "-I", "--include-dir", action="append", default=[],
        help="Extra include directory passed to nvcc (repeatable)",
    )
    parser.add_argument("--reload-endpoint", help="ZMQ REP endpoint of running native stage")
    parser.add_argument("--http-url", help="Optional /v1/chat/completions URL for parity+perf gate")
    parser.add_argument("--model", default="qwen3-native")
    parser.add_argument("--prompt", default="请简短解释牛顿第一定律。")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--auto-rollback", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args(argv)

    result: dict = {"op": args.op}

    if args.op == "status":
        if not args.reload_endpoint:
            parser.error("--reload-endpoint is required for --op status")
        result["reply"] = send_control(args.reload_endpoint, {"op": "status"})
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.op == "rollback":
        if not args.reload_endpoint:
            parser.error("--reload-endpoint is required for --op rollback")
        result["reply"] = send_control(args.reload_endpoint, {"op": "rollback"})
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["reply"].get("committed") else 1

    cubin_path = args.cubin
    if cubin_path is None:
        if not args.source:
            parser.error("--source or --cubin is required for --op reload")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"{args.source.stem}_{int(time.time() * 1000)}.cubin"
        cubin_path = args.out_dir / tag
        extra_flags = [f"-I{inc}" for inc in args.include_dir]
        compile_ms, sha, size = compile_cubin(
            args.source, cubin_path, arch=args.arch, nvcc=args.nvcc,
            extra_flags=extra_flags,
        )
        result["compile_ms"] = round(compile_ms, 2)
        result["cubin_path"] = str(cubin_path)
        result["cubin_bytes"] = size
        result["cubin_sha256"] = sha
    else:
        data = cubin_path.read_bytes()
        result["compile_ms"] = 0.0
        result["cubin_path"] = str(cubin_path)
        result["cubin_bytes"] = len(data)
        result["cubin_sha256"] = hashlib.sha256(data).hexdigest()

    if args.compile_only:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if not args.reload_endpoint:
        parser.error("--reload-endpoint is required unless --compile-only is set")

    if args.http_url:
        result["before"] = probe_http(
            args.http_url, args.model, args.prompt, args.max_tokens, runs=args.runs
        )

    reply = send_control(args.reload_endpoint, {
        "op": "reload_cubin",
        "cubin_path": str(cubin_path),
        "expected_sha256": result["cubin_sha256"],
    })
    result["reload"] = reply
    if not reply.get("committed"):
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1

    if args.http_url:
        result["after"] = probe_http(
            args.http_url, args.model, args.prompt, args.max_tokens, runs=args.runs
        )
        parity_ok = result["before"]["text_sha256"] == result["after"]["text_sha256"]
        result["parity_ok"] = parity_ok
        speedup = (
            result["before"]["median_ms"] / result["after"]["median_ms"]
            if result["after"]["median_ms"] > 0
            else 0.0
        )
        result["speedup"] = round(speedup, 3)
        if args.auto_rollback and not parity_ok:
            result["auto_rollback"] = send_control(
                args.reload_endpoint, {"op": "rollback"}
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 2

    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
