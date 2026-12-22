#!/usr/bin/env python3
"""Live, billable N252 integration test. Requires Python 3.11, pyzmq, websocket-client."""
import base64
import contextlib
import http.client
import json
import math
import os
import socket
import struct
import subprocess
import tempfile
import threading
import time
import tomllib
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import websocket
import zmq

HOST = "127.0.0.1"
GATE = "http://127.0.0.1:18080/v1"
BASE = os.getenv("UMMINFER_API_BASE_URL", GATE)
PREFIX = ("passthrough/" if BASE == GATE else "") + "accounts/fireworks/routers/"
DS = PREFIX + "deepseek-v4p1-flash-1214-ultrafast"
GLM = PREFIX + "glm-5p3-flash-ultrafast"
BIN = Path(__file__).resolve().parents[1] / "zig-out/bin/umm-infer"
now = time.monotonic


def png(rgb):
    def block(tag, raw):
        return struct.pack(">I", len(raw)) + tag + raw + struct.pack(">I", zlib.crc32(tag + raw))
    size = struct.pack(">IIBBBBB", 360, 640, 8, 2, 0, 0, 0)
    pixels = zlib.compress((b"\0" + bytes(rgb) * 360) * 640)
    raw = b"\x89PNG\r\n\x1a\n" + block(b"IHDR", size) + block(b"IDAT", pixels) + block(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(raw).decode()


def port():
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        return sock.getsockname()[1]


def token():
    if BASE != GATE:
        if not BASE.startswith("https://"):
            raise ValueError("direct upstream requires HTTPS")
        return os.environ["FIREWORKS_API_KEY"]
    with (Path.home() / ".codex/config.toml").open("rb") as config:
        providers = tomllib.load(config)["model_providers"]
    return providers["openai/ag"]["experimental_bearer_token"]


def control(ep, op="visual_status", sid="probe", **extra):
    with zmq.Context.instance().socket(zmq.REQ) as sock:
        sock.linger = 0
        sock.connect(ep)
        sock.send_json(dict(op=op, session_id=sid, **extra))
        if not sock.poll(2000):
            raise TimeoutError("control endpoint")
        reply = sock.recv_json()
        assert reply["status"] == "ok"
        return reply


def post(port, path, body):
    conn = http.client.HTTPConnection(HOST, port, timeout=70)
    conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json",
                                                  "Connection": "close"})
    return conn.getresponse()


@contextlib.contextmanager
def cluster(models):
    if isinstance(models, str):
        models = (DS, models, DS, DS)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("UMM", "FIREWORKS_", "OPENAI_"))}
    tmp_root = os.getenv("TMPDIR") or "/data01/tmp"
    os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as tmp:
        ipc = "ipc://" + tmp + "/"
        http_port, ws_port = port(), port()
        while ws_port == http_port:
            ws_port = port()
        workers, controls = [], []

        def start(args, **extra):
            workers.append(subprocess.Popen([BIN, *args], env=env | extra,
                                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))

        common = ["--coordinator", ipc + "done", "--abort", ipc + "abort"]
        serve = ["serve", "--host", HOST, "--port", str(http_port), "--realtime-port",
                 str(ws_port), "--completion", ipc + "done", "--abort", ipc + "abort",
                 "--entry", "entry", "--entry-endpoint", ipc + "entry"]
        try:
            # Readiness requires an ASR entry. No audio is sent to this echo stage.
            start(["stage", "--name", "entry", "--recv", ipc + "entry", *common])
            key = token()
            for i, suffix in enumerate(("", "-secondary", "-tertiary", "-quaternary")):
                flag, name = "--vlm" + suffix, "vlm" + (str(i + 1) if i else "")
                ctrl = ipc + name + "-ctrl"
                controls.append(ctrl)
                serve.extend([flag + "-entry", name, flag + "-entry-endpoint", ipc + name,
                              flag + "-ctrl-endpoint", ctrl])
                start(["api-stage", "--name", name, "--recv", ipc + name, *common,
                       "--ctrl-endpoint", ctrl, "--api-base-url", BASE, "--api-model",
                       models[i], "--max-concurrency", "4",
                       "--reasoning-effort", "none"], UMMINFER_UPSTREAM_API_KEY=key)
            start(serve)
            for _ in range(120):
                if any(p.poll() is not None for p in workers):
                    raise RuntimeError("worker startup failed")
                try:
                    conn = http.client.HTTPConnection(HOST, http_port, timeout=1)
                    conn.request("GET", "/ready")
                    if conn.getresponse().status == 200:
                        break
                except OSError:
                    pass
                finally:
                    conn.close()
                time.sleep(.1)
            else:
                raise TimeoutError("readiness")
            for ep in controls:
                control(ep)
            yield http_port, ws_port, controls, workers
        finally:
            for p in reversed(workers):
                p.terminate()
            for p in workers:
                try:
                    p.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait()


def is_429(r):
    return r.get("http") == 429 or "429" in str(r.get("error", ""))


def is_5xx(r):
    http_code = r.get("http") or 0
    err = str(r.get("error", ""))
    return 500 <= http_code < 600 or any(f" {c}" in err for c in range(500, 505))


def chat(port, lane, prompt, limit=256, sid=None, on_delta=None):
    sid = sid or f"fw-{time.time_ns()}"
    body = dict(stream=True, messages=[dict(role="user", content=prompt)], vlm_lane=lane,
                max_tokens=limit, temperature=0, session_id=sid)
    start = now()
    content_times, stream_times, text, usage = [], [], [], {}
    result = dict(lane=lane, start=start, ok=False)
    with post(port, "/v1/chat/completions", body) as resp:
        result["http"] = resp.status
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            if line.strip() == b"data: [DONE]":
                result["ok"] = bool(content_times and result.get("finish"))
                break
            item = json.loads(line[5:])
            if "error" in item:
                result["error"] = item["error"].get("message") or item["error"].get("type", "SSE failure")
                break
            choice = item["choices"][0]
            if choice["finish_reason"]:
                result["finish"] = choice["finish_reason"]
            delta_obj = choice["delta"]
            content = delta_obj.get("content") or ""
            reasoning = delta_obj.get("reasoning_content") or ""
            if content or reasoning:
                ts = now()
                stream_times.append(ts)
                if content:
                    content_times.append(ts)
                    text.append(content)
                if on_delta:
                    on_delta(item["id"], sid, ts)
            if "usage" in item:
                usage = item["usage"]
            if item.get("unified", {}).get("kind") == "cancelled":
                result["cancelled"] = True
    end = now()
    first_ts = content_times[0] if content_times else (stream_times[0] if stream_times else None)
    result.update(end=end, ms=round(1000*(end-start), 1), chunks=len(content_times),
                  stream_chunks=len(stream_times),
                  ttft=round(1000*(first_ts-start), 1) if first_ts else None,
                  first_delta_ms=round(1000*(stream_times[0]-start), 1) if stream_times else None,
                  tokens=usage.get("completion_tokens"), prompt=usage.get("prompt_tokens"),
                  cached=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                  text="".join(text))
    if (len(stream_times) >= 5 and result["tokens"] and result["tokens"] >= 10 and
            (stream_times[-1] - stream_times[0]) >= 0.05):
        result["tps"] = round((result["tokens"]-1)/(stream_times[-1]-stream_times[0]), 1)
    return result


def report(name, result):
    print(name, json.dumps({k: v for k, v in result.items() if k not in ("text", "start", "end")}),
          flush=True)


def visual(ws_port, controls):
    url = f"ws://{HOST}:{ws_port}/v1/realtime?intent=transcription&model=omni"
    results = []
    with contextlib.closing(websocket.create_connection(url, timeout=30, http_no_proxy=[HOST])) as ws:
        def send(kind, **kwargs):
            ws.send(json.dumps(dict(type=kind, **kwargs)))

        def receive():
            event = json.loads(ws.recv())
            if event["type"] in ("error", "response.failed", "computer.live_input_queued"):
                raise RuntimeError(event["type"])
            return event

        send("session.update", session=dict(audio_output=None, reasoning_effort="none",
             max_new_tokens=160, computer_use=dict(enabled=True, interleaved_dual_engine=True,
                                                  async_tools=True, fuse_frame_query=False)))
        assert receive()["type"] == "transcription_session.updated"
        marker = str(time.time_ns())[-6:]
        for i, (color, rgb) in enumerate(zip(("red", "blue", "green", "yellow"),
                                            ((250, 0, 0), (0, 0, 255), (0, 230, 0), (255, 255, 0)))):
            send("input_screen_frame", image=png(rgb), frame_seq=i+1, width=360, height=640)
            event = receive()
            assert event["type"] == "screen.memory.updated"
            sid = event["session_id"]
            assert sid.endswith(f":lane{i}")
            prompt = (f"Remember the secret number {marker}." if i == 0 else
                      "Recall the number from our first turn.")
            start = now()
            send("input_text", vlm_lane=i, text=prompt + " What color is the LAST screenshot? "
                 "Answer with only the English color and the number. Do not call tools.")
            text, first = "", None
            while True:
                item = receive()
                if item["type"] == "response.text.delta":
                    first = first or now()
                    text += item["text"]
                if item["type"] == "computer.commands":
                    text += json.dumps(item["commands"])
                if item["type"] == "response.completed":
                    break
            assert item["lane"] == i
            usage = item.get("usage", {})
            status = control(controls[i], sid=sid)
            prompt_tok = usage.get("prompt_tokens")
            cached_tok = usage.get("prompt_tokens_details", {}).get("cached_tokens")
            hit_pct = round(100.0 * cached_tok / prompt_tok, 1) if (prompt_tok and cached_tok is not None) else None
            result = dict(lane=i, ttft=round(1000*(first-start), 1) if first else None,
                          frames=status["frames"], turns=status["committed_turns"],
                          correct=color in text.lower(), recall=marker in text,
                          cached=cached_tok, prompt=prompt_tok, cache_hit_pct=hit_pct)
            if i < 3:
                peer = sid[:-1] + str(i+1)
                deadline = now() + 2
                while control(controls[i+1], sid=peer)["committed_turns"] < i+1 and now() < deadline:
                    time.sleep(.01)
                result["synced"] = control(controls[i+1], sid=peer)["committed_turns"] == i+1
            report("visual", result)
            results.append(result)
        # Verify the native tool wire without executing any external command.
        send("input_text", text="Verification has completed. Call only finish_task with "
             "summary PINE77. Do nothing else.")
        done = False
        while True:
            event = receive()
            if event["type"] == "computer.commands":
                done = event["has_done"] and "PINE77" in json.dumps(event["commands"])
            if event["type"] == "response.completed":
                break
        report("sky", dict(finish_task=done))
        assert done
    return results


LONG = "Write 150 numbered lines of dialogue between a sailor and a cartographer about weather. " \
       "Use complete English sentences, no introduction."


def parse_json_payload(raw):
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
    return json.loads(text.strip())


def parallel(port, controls, models, label="parallel"):
    tasks = [LONG, [dict(type="text", text="Name the solid color of this picture in English."),
                    dict(type="image_url", image_url=dict(url=png((255, 0, 0))))],
             'Return only valid JSON with a key "primes" listing the first 20 prime numbers.',
             "用中文分三点解释满双工通信的优点。"]
    barrier = threading.Barrier(4)

    def run(i):
        barrier.wait(timeout=5)
        limit = 512 if i == 0 else (1200 if models[i] == GLM else 256)
        r = chat(port, i, tasks[i], limit)
        r["model"] = models[i].rsplit("/", 1)[-1]
        return r

    max_live_active = 0
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(run, i) for i in range(4)]
        deadline = now() + 5
        while now() < deadline:
            active_now = sum(control(ep)["active"] for ep in controls)
            if active_now > max_live_active:
                max_live_active = active_now
            if active_now >= 4:
                break
            time.sleep(.005)
        else:
            raise RuntimeError(f"did not observe four active transfers (max={max_live_active})")
        overlap = now()
        rows = [j.result() for j in jobs]
    t0 = min(r["start"] for r in rows)
    events = []
    for r in rows:
        r["t0_ms"] = round(1000 * (r["start"] - t0), 1)
        r["t1_ms"] = round(1000 * (r["end"] - t0), 1)
        events.extend([(r["start"], 1), (r["end"], -1)])
        report(f"{label}_lane", r)
    events.sort(key=lambda e: (e[0], e[1]))
    cur, max_ts_active = 0, 0
    for _, delta in events:
        cur += delta
        max_ts_active = max(max_ts_active, cur)
    wall = (max(r["end"] for r in rows) - t0) * 1000
    try:
        structured = parse_json_payload(rows[2]["text"])["primes"][-1] == 71
    except (ValueError, TypeError, KeyError, IndexError):
        structured = False
    total = sum(r["ms"] for r in rows)
    result = dict(http200=sum(r["http"] == 200 for r in rows), ok=sum(r["ok"] for r in rows),
                  errors_429=sum(is_429(r) for r in rows), errors_5xx=sum(is_5xx(r) for r in rows),
                  max_in_flight=max_live_active, max_in_flight_ts=max_ts_active,
                  red="red" in rows[1]["text"].lower(), structured=structured,
                  wall=round(wall, 1), total=round(total, 1), speedup=round(total/wall, 2),
                  overlap_ms=round(1000*(min(r["end"] for r in rows)-overlap), 1))
    report(label, result)
    return result


def interrupt(port, lane, ep, pivot=False, pivot_lane=None):
    before = control(ep)["cancelled"]
    times = []
    state = {}

    def delta(rid, sid, at):
        times.append(at)
        if len(times) == 1:
            state.update(rid=rid, sid=sid)
            first.set()

    first = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        old = pool.submit(chat, port, lane, LONG, 900, None, delta)
        if not first.wait(25):
            raise RuntimeError("no interruptible stream")
        start = now()
        with post(port, "/abort", dict(request_id=state["rid"], session_id=state["sid"])) as resp:
            assert json.load(resp)["success"]
        ack = now()
        if pivot:
            target = lane if pivot_lane is None else pivot_lane
            fresh = pool.submit(chat, port, target, "Reply with only PIVOT", 1024, state["sid"])
        while control(ep)["cancelled"] == before and now()-start < 2:
            time.sleep(.001)
        stop = now()
        r = old.result()
        after = control(ep)["cancelled"]
        r.update(abort_ms=round(1000*(r["end"]-start), 1), ack_ms=round(1000*(ack-start), 1),
                 stage_ms=round(1000*(stop-start), 1), post_ack=sum(t > ack for t in times),
                 post_send=sum(t > start for t in times), cancelled_delta=after - before)
        r["ok"] = bool(r.get("cancelled") and r["post_ack"] == 0 and after == before + 1)
        if pivot:
            answer = fresh.result()
            r.update(pivot_lane=target, pivot_http=answer["http"], pivot_ttft=answer["ttft"],
                     pivot_ms=answer["ms"], pivot_ok=answer["ok"] and "PIVOT" in answer["text"],
                     pivot_error=answer.get("error"))
        return r


def percentiles(rows):
    values = sorted(rows)
    return [values[math.ceil(len(values)*q)-1] for q in (.5, .95)] if values else []


def total_fds(workers):
    count = 0
    for p in workers:
        fd_dir = Path(f"/proc/{p.pid}/fd")
        if fd_dir.exists():
            count += len(list(fd_dir.iterdir()))
    return count


def stress(port, controls, workers):
    stop = threading.Event()
    fds_before = total_fds(workers)

    def frames():
        seq = 0
        image = png((0, 230, 0))
        while not stop.is_set():
            control(controls[seq % 4], "visual_live_append", "watch", image_url=image,
                    frame_seq=seq+1)
            seq += 1
            stop.wait(.05)
        return seq

    req_rows = []
    aborts = []
    stages = []
    pivots = []
    leaked_post_ack = 0
    with ThreadPoolExecutor(3) as pool:
        pushes = pool.submit(frames)
        try:
            for cycle in range(12):
                lane = cycle % 4
                if cycle in (1, 4, 7, 10):
                    pivot_lane = (lane + 1) % 4
                    r = interrupt(port, lane, controls[lane], pivot=True, pivot_lane=pivot_lane)
                    report("stress_bargein", r)
                    req_rows.append(dict(ok=r["ok"], http=r["http"], error=r.get("error"), ttft=r["ttft"]))
                    req_rows.append(dict(ok=r["pivot_ok"], http=r["pivot_http"], error=r.get("pivot_error"), ttft=r["pivot_ttft"]))
                    aborts.append(r["abort_ms"])
                    stages.append(r["stage_ms"])
                    leaked_post_ack += r["post_ack"]
                    if r["pivot_ttft"] is not None:
                        pivots.append(r["pivot_ttft"])
                elif cycle in (2, 5, 8, 11):
                    bg_lane = (lane + 2) % 4
                    f1 = pool.submit(chat, port, lane,
                                     f"Write a concise two-sentence status update for milestone {cycle+1}.",
                                     1024, sid=f"stress-fg-{cycle}")
                    f2 = pool.submit(chat, port, bg_lane,
                                     f"List three short bullet points on async telemetry step {cycle+1}.",
                                     1024, sid=f"stress-bg-{cycle}")
                    r1, r2 = f1.result(), f2.result()
                    report("stress_pair_fg", r1)
                    report("stress_pair_bg", r2)
                    req_rows.extend([r1, r2])
                else:
                    r = chat(port, lane, f"Write a two-sentence office status update for day {cycle+1}.",
                             1024, sid="stress")
                    report("stress_turn", r)
                    req_rows.append(r)
        finally:
            stop.set()
    time.sleep(0.1)
    fds_after = total_fds(workers)
    alive = sum(p.poll() is None for p in workers)
    total_reqs = len(req_rows)
    ok_reqs = sum(1 for r in req_rows if r["ok"])
    result = dict(
        cycles=12,
        total_requests=total_reqs,
        success=ok_reqs,
        success_rate_pct=round(100.0 * ok_reqs / total_reqs, 1),
        errors_429=sum(is_429(r) for r in req_rows),
        errors_5xx=sum(is_5xx(r) for r in req_rows),
        leaked_post_ack=leaked_post_ack,
        frames=pushes.result(),
        ttft_p50_p95=percentiles([r["ttft"] for r in req_rows if r["ttft"] is not None]),
        abort_p50_p95=percentiles(aborts),
        stage_p50_p95=percentiles(stages),
        pivot_ttft_p50_p95=percentiles(pivots),
        workers_alive=f"{alive}/{len(workers)}",
        fds_before=fds_before,
        fds_after=fds_after,
    )
    report("stress", result)
    return result


if __name__ == "__main__":
    with cluster((DS, DS, DS, DS)) as (port_http, _, ctrl, _):
        single = chat(port_http, 0, LONG, 512)
        report("single", single)
        time.sleep(0.15)
        homogeneous = parallel(port_http, ctrl, (DS, DS, DS, DS), label="homo")
    time.sleep(0.2)
    hetero_models = (DS, DS, GLM, GLM)
    with cluster(hetero_models) as (port_http, port_ws, ctrl, workers):
        mixed = parallel(port_http, ctrl, hetero_models, label="hetero")
        time.sleep(0.15)
        cancel = interrupt(port_http, 0, ctrl[0], pivot=True)
        report("interrupt", cancel)
        time.sleep(0.15)
        qa = visual(port_ws, ctrl)
        time.sleep(0.15)
        sustained = stress(port_http, ctrl, workers)
    assert single["ok"] and single["chunks"] > 1
    for group in (homogeneous, mixed):
        assert group["ok"] == group["http200"] == 4 and group["max_in_flight"] >= 4 and group["overlap_ms"] > 0
        assert group["red"] and group["structured"]
    assert cancel["ok"] and cancel["pivot_ok"] and cancel["post_ack"] == 0 and cancel["stage_ms"] < 50
    assert all(r["correct"] and r["recall"] and r.get("synced", True) for r in qa)
    assert sustained["success"] == sustained["total_requests"] == 20
    assert sustained["leaked_post_ack"] == 0 and sustained["stage_p50_p95"][1] < 50
