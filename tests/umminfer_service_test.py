#!/usr/bin/env python3
"""Offline lifecycle tests for python/umminfer_service.py.

The supervisor is driven end to end: config validation, start/status/logs/stop
against a dummy server binary and a dummy stage binary, health-failure restart
with a backoff counter, PID start-time ownership, the rolling log cap, and the
zero-orphan guarantee on exit.

Everything is stdlib, uses ephemeral temp directories and an ephemeral port, and
needs no GPU, no model and no network beyond loopback.

Usage: python3 -I tests/umminfer_service_test.py
"""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request


REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICE = REPO_ROOT / "python" / "umminfer_service.py"
LOG_CAP = 4096
START_TIMEOUT_S = 20
STOP_TIMEOUT_S = 20


def load_module():
    spec = importlib.util.spec_from_file_location("umminfer_service", SERVICE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["umminfer_service"] = module
    spec.loader.exec_module(module)
    return module


SERVICE_MODULE = load_module()


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


DUMMY_SERVER = '''#!/usr/bin/env python3
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
def value(name, fallback):
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError):
        return fallback

host = value("--host", "127.0.0.1")
port = int(value("--port", "0"))
mode = os.environ.get("DUMMY_HEALTH", "ok")
print("dummy server argv: " + " ".join(args), flush=True)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, body, kind="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if mode == "fail" and self.path.startswith("/health"):
            self.reply(500, b'{"error":"unhealthy"}')
            return
        if self.path.startswith("/health"):
            self.reply(200, json.dumps({"in_flight": 0}).encode())
            return
        if self.path.startswith("/ready"):
            self.reply(200, b'{"ready":true}')
            return
        self.reply(404, b'{"error":"not found"}')


def chatter():
    line = b"x" * 200 + b"\\n"
    while True:
        try:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
        except Exception:
            return
        time.sleep(0.005)


if os.environ.get("DUMMY_CHATTER") == "1":
    threading.Thread(target=chatter, daemon=True).start()

ThreadingHTTPServer((host, port), Handler).serve_forever()
'''

DUMMY_STAGE = '''#!/usr/bin/env python3
import signal
import sys
import time

signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
print("stage " + " ".join(sys.argv[1:]), flush=True)
while True:
    time.sleep(0.1)
'''


def write_script(path, body):
    path.write_text(body)
    path.chmod(0o755)
    return path


def config_for(root, port, **overrides):
    config = {
        "name": "umminfer-test",
        "host": "127.0.0.1",
        "port": port,
        "model": "demo-model",
        "binary": str(root / "dummy-server.py"),
        "stage_binary_dir": str(root / "stages"),
        "run_dir": str(root / "run"),
        "log_dir": str(root / "log"),
        "ipc_dir": str(root / "ipc"),
        "native_stages": [{"name": "omni", "model": "demo-model", "gpu": 0}],
        "health_grace_s": 0.2,
        "health_interval_s": 0.2,
        "ready_grace_s": 0.2,
        "ready_failures": 5,
        "stop_grace_s": 2,
        "backoff_s": [0.1],
        "stable_s": 30,
        "log_cap_bytes": LOG_CAP,
        "env": {"PYTHONUNBUFFERED": "1"},
    }
    config.update(overrides)
    return config


def write_config(root, config, name="service.json"):
    path = root / name
    path.write_text(json.dumps(config, indent=2))
    return path


def service_command(config_path, *args):
    return [sys.executable, "-I", str(SERVICE), "--config", str(config_path), *args]


def run_service(config_path, *args, timeout=30):
    return subprocess.run(service_command(config_path, *args), capture_output=True,
                          text=True, timeout=timeout)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def wait_for(predicate, timeout_s, message):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError(message)


def state_payload(root):
    return read_json(root / "run" / "state.json")


def child_record(root, name):
    state = state_payload(root) or {}
    for child in state.get("children", []):
        if child.get("name") == name:
            return child
    return None


def alive(pid):
    return SERVICE_MODULE.pid_alive(pid)


def make_root():
    root = Path(tempfile.mkdtemp(prefix="umminfer-service-test-"))
    (root / "stages").mkdir()
    (root / "run").mkdir()
    (root / "log").mkdir()
    write_script(root / "dummy-server.py", DUMMY_SERVER)
    write_script(root / "stages" / "umm-native-stage-omni", DUMMY_STAGE)
    return root


def stop(root, config_path):
    result = run_service(config_path, "stop")
    require(result.returncode == 0, f"stop failed: {result.stderr}")
    return json.loads(result.stdout)


def cleanup(root):
    pidfile = root / "run" / "supervisor.pid"
    record = read_json(pidfile) or {}
    pid = record.get("pid")
    if pid and alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------- config

def test_config_rejects_wildcard_hosts():
    root = make_root()
    try:
        for host in ("0.0.0.0", "::", "[::]", " 0.0.0.0 "):
            config_path = write_config(
                root, config_for(root, free_port(), host=host), f"bad-{abs(hash(host))}.json")
            result = run_service(config_path, "status")
            require(result.returncode != 0, f"{host!r} must be refused")
            require("refusing to bind" in (result.stderr + result.stdout),
                    f"{host!r} must be refused with a reason: {result.stderr}")
    finally:
        cleanup(root)


def test_config_rejects_empty_and_whitespace_hosts():
    root = make_root()
    try:
        for idx, host in enumerate(("", " ", "   \t\n ", None)):
            config_path = write_config(
                root, config_for(root, free_port(), host=host), f"empty-host-{idx}.json")
            result = run_service(config_path, "status")
            require(result.returncode != 0, f"host={host!r} must be refused")
            require("refusing to bind" in (result.stderr + result.stdout),
                    f"host={host!r} must explain refusal: {result.stderr}")
        missing = config_for(root, free_port())
        del missing["host"]
        config_path = write_config(root, missing, "missing-host.json")
        result = run_service(config_path, "status")
        require(result.returncode != 0, "missing host must be refused")
        require("refusing to bind" in (result.stderr + result.stdout),
                f"missing host must explain refusal: {result.stderr}")
    finally:
        cleanup(root)


def test_config_ws_port_validation_and_forwarding():
    root = make_root()
    try:
        port = free_port()
        for idx, bad_ws in enumerate((True, False, 0, -1, 65536, "9000", port)):
            config_path = write_config(
                root, config_for(root, port, ws_port=bad_ws), f"bad-ws-{idx}.json")
            result = run_service(config_path, "status")
            require(result.returncode != 0 and "ws_port" in (result.stderr + result.stdout),
                    f"ws_port={bad_ws!r} must be rejected: {result.stderr}")

        # ws_port=None behaves like omitted: no --realtime-port and no ws_address.
        cfg_none = config_for(root, port, ws_port=None)
        cfg_none_path = write_config(root, cfg_none, "ws-none.json")
        loaded_none = SERVICE_MODULE.load_config(cfg_none_path)
        sup_none = SERVICE_MODULE.Supervisor(loaded_none)
        require("--realtime-port" not in sup_none.by_name["server"].argv,
                f"ws_port=None must not pass --realtime-port: {sup_none.by_name['server'].argv}")
        require("ws_address" not in sup_none.state(),
                "ws_port=None must not include ws_address in state")

        # Valid ws_port forwards --realtime-port and exposes ws_address in state.
        ws_port = free_port()
        while ws_port == port:
            ws_port = free_port()
        cfg_ok = config_for(root, port, ws_port=ws_port)
        cfg_ok_path = write_config(root, cfg_ok, "ws-ok.json")
        loaded_ok = SERVICE_MODULE.load_config(cfg_ok_path)
        sup_ok = SERVICE_MODULE.Supervisor(loaded_ok)
        argv = sup_ok.by_name["server"].argv
        require("--realtime-port" in argv,
                f"valid ws_port must pass --realtime-port: {argv}")
        idx = argv.index("--realtime-port")
        require(argv[idx + 1] == str(ws_port),
                f"--realtime-port value mismatch: {argv[idx:idx + 2]}")
        state = sup_ok.state()
        require(state.get("ws_address") == f"127.0.0.1:{ws_port}",
                f"unexpected ws_address in state: {state.get('ws_address')!r}")
        for key in ("service", "stopped", "supervisor", "address", "ipc_dir",
                    "health", "children"):
            require(key in state, f"state lost existing key {key!r}")
    finally:
        cleanup(root)


def test_config_accepts_loopback():
    root = make_root()
    try:
        config_path = write_config(root, config_for(root, free_port()))
        result = run_service(config_path, "status")
        # status exits 1 when no supervisor runs, but the config must load and
        # produce a JSON payload rather than a config error.
        payload = json.loads(result.stdout)
        require(payload["running"] is False, "a fresh run dir has no supervisor")
        require(payload["state"] == {}, "a fresh run dir has no state")
    finally:
        cleanup(root)


def test_config_rejects_unknown_vlm_stage():
    root = make_root()
    try:
        config_path = write_config(root, config_for(root, free_port(), vlm_stage="asr"))
        result = run_service(config_path, "status")
        require(result.returncode != 0 and "vlm_stage" in (result.stderr + result.stdout),
                "vlm_stage must name a started stage")
    finally:
        cleanup(root)


def test_config_rejects_duplicate_stage_names():
    root = make_root()
    try:
        stages = [{"name": "omni", "model": "m", "gpu": 0},
                  {"name": "omni", "model": "m", "gpu": 0}]
        config_path = write_config(
            root, config_for(root, free_port(), native_stages=stages))
        result = run_service(config_path, "status")
        require(result.returncode != 0 and "duplicate" in (result.stderr + result.stdout),
                "duplicate stage names must be refused")
    finally:
        cleanup(root)


# ---------------------------------------------------------------- lifecycle

def test_full_lifecycle():
    root = make_root()
    config_path = write_config(root, config_for(root, free_port()))
    try:
        result = run_service(config_path, "start")
        require(result.returncode == 0, f"start failed: {result.stderr}")
        started = json.loads(result.stdout)
        require(started["started"] is True, "start must report started")
        supervisor_pid = started["supervisor"]["pid"]
        require(alive(supervisor_pid), "supervisor must be alive after start")

        def healthy():
            record = child_record(root, "server")
            state = state_payload(root) or {}
            health = state.get("health", {})
            return (record and record["alive"] and record["pid"]
                    and health.get("ok") is True and record["pid"])

        server_pid = wait_for(healthy, START_TIMEOUT_S,
                              "the dummy server never became healthy")

        status = run_service(config_path, "status")
        require(status.returncode == 0, "status must exit 0 while running")
        payload = json.loads(status.stdout)
        require(payload["running"] is True, "status must report running")
        require(payload["supervisor"]["pid"] == supervisor_pid,
                "status must report the supervisor pid")
        names = {child["name"] for child in payload["state"]["children"]}
        require(names == {"server", "omni"}, f"unexpected children: {names}")

        logs = run_service(config_path, "logs", "--name", "server")
        require(logs.returncode == 0, "logs must exit 0 for an existing log")
        require("dummy-server.py" in logs.stdout or "serve" in logs.stdout,
                f"server log must record its argv: {logs.stdout[:200]!r}")
        missing = run_service(config_path, "logs", "--name", "absent")
        require(missing.returncode == 1, "logs must exit 1 for a missing log")

        stage_pid = wait_for(lambda: (child_record(root, "omni") or {}).get("pid"),
                             START_TIMEOUT_S, "the stage child never started")
        require(alive(stage_pid), "the stage child must be alive")

        stopped = stop(root, config_path)
        require(stopped["supervisor_was_running"] is True,
                "stop must report the running supervisor")
        require(stopped["stopped"], "stop must list what it signalled")

        require(not alive(supervisor_pid), "the supervisor must exit on stop")
        for pid in (server_pid, stage_pid):
            require(not alive(pid), f"child {pid} must be gone after stop")
        require(not (root / "run" / "supervisor.pid").exists(),
                "stop must remove the pid file")

        final = state_payload(root) or {}
        require(final.get("stopped") is True, "the final state must be stopped")
        final_pids = [child["pid"] for child in final.get("children", [])]
        require(all(pid is None for pid in final_pids),
                f"no owned child may remain in the final state: {final_pids}")

        status_after = run_service(config_path, "status")
        require(status_after.returncode == 1, "status must exit 1 after stop")
    finally:
        cleanup(root)


def test_health_failure_restarts_server_with_backoff_counter():
    root = make_root()
    port = free_port()
    config = config_for(root, port, health_failures=1,
                        env={"DUMMY_HEALTH": "fail", "PYTHONUNBUFFERED": "1"})
    config_path = write_config(root, config)
    try:
        result = run_service(config_path, "start")
        require(result.returncode == 0, f"start failed: {result.stderr}")

        supervisor_log = root / "log" / "supervisor.log"

        def restarted():
            text = supervisor_log.read_text(errors="replace") if supervisor_log.exists() else ""
            started = text.count("server started pid=")
            failed = "health check failed (1)" in text
            threshold = "health threshold reached, restarting server" in text
            return text if (started >= 2 and failed and threshold) else None

        text = wait_for(restarted, START_TIMEOUT_S,
                        "health failure never restarted the server")
        # A 500 raises urllib.error.HTTPError, which check_health records as an
        # unreachable status rather than the numeric code.
        require("status=None" in text or "status=500" in text,
                "the failed health check must be logged with its status")
        state = state_payload(root) or {}
        require(state["health"]["ok"] is False, "health must report not ok while failing")
        require(state["health"]["checked_at"] is not None,
                "the health check time must be recorded")

        stop(root, config_path)
    finally:
        cleanup(root)


def test_server_restart_preserves_running_workers():
    root = make_root()
    port = free_port()
    config = config_for(root, port, ready_path="/ready", ready_grace_s=0.2,
                        health_grace_s=0.1)
    config_path = write_config(root, config)
    try:
        result = run_service(config_path, "start")
        require(result.returncode == 0, f"start failed: {result.stderr}")

        def healthy():
            record = child_record(root, "server")
            stage = child_record(root, "omni")
            state = state_payload(root) or {}
            if not (record and record["alive"] and state.get("health", {}).get("ok") is True):
                return None
            if not (stage and stage["alive"] and stage["pid"]):
                return None
            return record["pid"], stage["pid"]

        server_pid, stage_pid = wait_for(healthy, START_TIMEOUT_S,
                                         "the service never became healthy")

        # Crash only the gateway. The stage process must survive the restart.
        os.kill(server_pid, signal.SIGKILL)

        def recovered():
            record = child_record(root, "server")
            stage = child_record(root, "omni")
            state = state_payload(root) or {}
            if not (record and record["alive"] and record["pid"] != server_pid):
                return None
            if not (stage and stage["alive"] and stage["pid"] == stage_pid):
                return None
            if state.get("health", {}).get("ok") is not True:
                return None
            try:
                with urllib.request.urlopen(
                        f"http://127.0.0.1:{port}/ready", timeout=2) as response:
                    ready = response.status
            except (urllib.error.URLError, OSError):
                return None
            return record["pid"] if ready == 200 else None

        wait_for(recovered, START_TIMEOUT_S,
                 "the server did not restart while preserving the stage")

        stage_after = child_record(root, "omni") or {}
        require(stage_after.get("pid") == stage_pid,
                "the stage PID changed across the server restart")
        require(stage_after.get("restarts") == 0,
                f"the stage must not be restarted: {stage_after.get('restarts')}")

        supervisor_log = (root / "log" / "supervisor.log").read_text(errors="replace")
        require("stages preserved because server" in supervisor_log,
                "the supervisor did not record worker preservation")

        stop(root, config_path)
    finally:
        cleanup(root)


def test_sighup_reloads_server_only_and_preserves_workers():
    root = make_root()
    port = free_port()
    ws_port = free_port()
    while ws_port == port:
        ws_port = free_port()
    config = config_for(root, port, health_grace_s=0.1,
                        server_args=["--reload-tag", "v1"])
    config_path = write_config(root, config)
    try:
        result = run_service(config_path, "start")
        require(result.returncode == 0, f"start failed: {result.stderr}")
        supervisor_pid = json.loads(result.stdout)["supervisor"]["pid"]

        def healthy():
            record = child_record(root, "server")
            stage = child_record(root, "omni")
            state = state_payload(root) or {}
            if not (record and record["alive"] and state.get("health", {}).get("ok") is True):
                return None
            if not (stage and stage["alive"] and stage["pid"]):
                return None
            return record["pid"], stage["pid"]

        server_pid, stage_pid = wait_for(healthy, START_TIMEOUT_S,
                                         "the service never became healthy")
        require("ws_address" not in (state_payload(root) or {}),
                "initial state without ws_port must not expose ws_address")

        # An invalid reloaded config must be logged and ignored without crashing
        # the supervisor or restarting the server/stage.
        write_config(root, config_for(root, port, host="   "))
        os.kill(supervisor_pid, signal.SIGHUP)
        supervisor_log = root / "log" / "supervisor.log"
        wait_for(
            lambda: supervisor_log.exists()
            and "SIGHUP reload ignored" in supervisor_log.read_text(errors="replace"),
            START_TIMEOUT_S,
            "supervisor did not log ignored invalid SIGHUP reload",
        )
        require(alive(supervisor_pid), "supervisor must survive invalid SIGHUP config")
        require((child_record(root, "server") or {}).get("pid") == server_pid,
                "invalid SIGHUP reload must not restart server")
        require((child_record(root, "omni") or {}).get("pid") == stage_pid,
                "invalid SIGHUP reload must not restart stage")

        # A valid reloaded config updates only server.argv and restarts only
        # the gateway while keeping GPU stages hot.
        updated = config_for(root, port, ws_port=ws_port, health_grace_s=0.1,
                             server_args=["--reload-tag", "v2"])
        write_config(root, updated)
        os.kill(supervisor_pid, signal.SIGHUP)

        def reloaded():
            record = child_record(root, "server")
            stage = child_record(root, "omni")
            state = state_payload(root) or {}
            if not (record and record["alive"] and record["pid"] != server_pid):
                return None
            if not (stage and stage["alive"] and stage["pid"] == stage_pid):
                return None
            if state.get("health", {}).get("ok") is not True:
                return None
            if state.get("ws_address") != f"127.0.0.1:{ws_port}":
                return None
            return record["pid"]

        new_server_pid = wait_for(reloaded, START_TIMEOUT_S,
                                  "SIGHUP did not restart server with new config")
        require(new_server_pid != server_pid, "server PID must change after SIGHUP reload")
        stage_after = child_record(root, "omni") or {}
        require(stage_after.get("pid") == stage_pid,
                "stage PID must be preserved across SIGHUP reload")
        require(stage_after.get("restarts") == 0,
                f"stage restarts must remain 0: {stage_after.get('restarts')}")

        server_log = (root / "log" / "server.log").read_text(errors="replace")
        require(f"--realtime-port {ws_port}" in server_log,
                f"reloaded server did not receive --realtime-port: {server_log!r}")
        require("--reload-tag v2" in server_log,
                f"reloaded server did not receive updated server_args: {server_log!r}")
        require("SIGHUP reload applied" in supervisor_log.read_text(errors="replace"),
                "supervisor log must record applied SIGHUP reload")

        stop(root, config_path)
    finally:
        cleanup(root)


def test_foreign_pid_is_not_signalled():
    root = make_root()
    victim = subprocess.Popen(["sleep", "30"])
    try:
        require(alive(victim.pid), "the victim must start")
        child = SERVICE_MODULE.Child("server", ["true"])
        child.pid = victim.pid
        # A start time that cannot match any live process.
        child.starttime = "proc:0"
        require(child.alive() is False, "a mismatched start time must not be alive")

        supervisor = SERVICE_MODULE.Supervisor(config_for(root, free_port()))
        supervisor.terminate(child, grace=0.2)
        require(victim.poll() is None,
                "terminate must not signal a PID whose start time changed")

        # The real start time is accepted by the same check.
        child.pid = victim.pid
        child.starttime = SERVICE_MODULE.process_starttime(victim.pid)
        require(child.alive() is True, "a matching start time must be alive")
    finally:
        victim.terminate()
        victim.wait(timeout=5)
        cleanup(root)


def test_rolling_log_cap():
    root = make_root()
    config = config_for(root, free_port(),
                        env={"DUMMY_CHATTER": "1", "PYTHONUNBUFFERED": "1"})
    config_path = write_config(root, config)
    try:
        require(run_service(config_path, "start").returncode == 0, "start failed")
        server_log = root / "log" / "server.log"
        wait_for(lambda: server_log.exists() and server_log.stat().st_size > 0,
                 START_TIMEOUT_S, "the dummy server never logged")
        # 200 bytes every 5 ms overflows the 4 KiB cap in well under a second.
        time.sleep(1.0)
        require(server_log.stat().st_size <= LOG_CAP,
                f"server.log must stay within the cap: {server_log.stat().st_size}")

        tail = run_service(config_path, "logs", "--name", "server", "--bytes", "1048576")
        require(tail.returncode == 0, "logs failed")
        require(len(tail.stdout.encode()) <= LOG_CAP,
                "logs must clamp --bytes to the configured cap")
        require(len(tail.stdout) > 0, "the capped tail must not be empty")

        supervisor_log = root / "log" / "supervisor.log"
        require(supervisor_log.stat().st_size <= LOG_CAP,
                "supervisor.log must stay within the cap")
        stop(root, config_path)
    finally:
        cleanup(root)


def test_config_loads_shipped_native_service_and_launcher_stages():
    shipped = SERVICE_MODULE.load_config(REPO_ROOT / "service" / "native-service.json")
    optional = {stage["name"]: stage for stage in shipped.get("optional_stages", [])}
    require("flux2" in optional and optional["flux2"]["kind"] == "flux2",
            "shipped config must load optional flux2 stage")
    require("video" in optional and optional["video"]["kind"] == "video",
            "shipped config must load optional video stage")

    root = make_root()
    try:
        stages = [
            {"name": "omni", "model": "demo-model", "gpu": 0},
            {"name": "flux2", "kind": "flux2", "model": "/models/flux2", "gpu": 6,
             "launcher": "python/umminfer_flux2_stage.py",
             "args": ["--backend", "mock"]},
            {"name": "video", "kind": "video", "model": "/models/wan22", "gpu": 7,
             "args": ["--video-backend", "cuda"]},
        ]
        sup = SERVICE_MODULE.Supervisor(config_for(root, free_port(), native_stages=stages))
        server = sup.by_name["server"]
        require("--image-entry" in server.argv and "flux2" in server.argv,
                f"flux2 should wire image-entry when no image stage is named: {server.argv}")
        require("--video-entry" in server.argv and "video" in server.argv,
                f"started video stage should wire --video-entry: {server.argv}")
        flux2 = sup.by_name["flux2"]
        require(flux2.argv[1] == "python/umminfer_flux2_stage.py",
                f"launcher stage should invoke Python script: {flux2.argv}")
        require("--recv" in flux2.argv and "--coordinator" in flux2.argv,
                f"launcher stage should pass Python stage flags: {flux2.argv}")
        video = sup.by_name["video"]
        require(video.argv[0].endswith("umm-native-stage-video"),
                f"native video stage should invoke native binary: {video.argv}")
    finally:
        cleanup(root)


def test_tcp_loopback_control_endpoints_for_external_container_stage():
    root = make_root()
    try:
        tcp_done = "tcp://127.0.0.1:43321"
        tcp_abort = "tcp://127.0.0.1:43322"
        tcp_image = "tcp://127.0.0.1:43320"
        stages = [
            {"name": "asr", "model": "m", "gpu": 2},
            {"name": "qwen38", "kind": "qwen38", "model": "m", "gpu": 3},
            {"name": "tts", "model": "m", "gpu": 2},
            {"name": "h3", "kind": "h3_image", "model": "/data01/models/h3",
             "gpu": 0, "launcher": "python/umminfer_h3_image_stage.py",
             "python": "/data01/umm-h3-venv/bin/python",
             "recv_endpoint": tcp_image,
             "args": ["--text-encoder-gpu", "1"]},
        ]
        config = config_for(
            root, free_port(), vlm_stage="qwen38", image_stage="h3",
            image_entry_endpoint=tcp_image,
            completion_endpoint=tcp_done, abort_endpoint=tcp_abort,
            native_stages=stages)
        config_path = write_config(root, config, "tcp-endpoints.json")
        loaded = SERVICE_MODULE.load_config(config_path)
        sup = SERVICE_MODULE.Supervisor(loaded)
        server_argv = sup.by_name["server"].argv

        def argv_value(argv, flag):
            return argv[argv.index(flag) + 1]

        require(argv_value(server_argv, "--image-entry") == "h3",
                f"server must name the external h3 image entry: {server_argv}")
        require(argv_value(server_argv, "--image-entry-endpoint") == tcp_image,
                "server image entry must use the TCP loopback endpoint")
        require(argv_value(server_argv, "--completion") == tcp_done,
                "server completion must use the configured TCP endpoint")
        require(argv_value(server_argv, "--abort") == tcp_abort,
                "server abort must use the configured TCP endpoint")
        # Local IPC legs stay on the ipc_dir.
        require(argv_value(server_argv, "--entry-endpoint").startswith("ipc://"),
                "ASR entry remains IPC")
        require(argv_value(server_argv, "--tts-entry-endpoint").startswith("ipc://"),
                "TTS entry remains IPC")

        asr_argv = sup.by_name["asr"].argv
        require(argv_value(asr_argv, "--coordinator-endpoint") == tcp_done,
                "native stage coordinator must share the TCP completion endpoint")
        require(argv_value(asr_argv, "--abort-endpoint") == tcp_abort,
                "native stage abort must share the TCP abort endpoint")
        require(argv_value(asr_argv, "--recv-endpoint").startswith("ipc://"),
                "native stage recv stays IPC")

        h3_argv = sup.by_name["h3"].argv
        require(h3_argv[1] == "python/umminfer_h3_image_stage.py",
                f"h3 launcher argv wrong: {h3_argv}")
        require(argv_value(h3_argv, "--recv") == tcp_image,
                "launcher stage recv override must reach the child argv")
        require(argv_value(h3_argv, "--coordinator") == tcp_done,
                "launcher stage coordinator must use TCP completion")
        require(argv_value(h3_argv, "--abort") == tcp_abort,
                "launcher stage abort must use TCP abort")
        require("--text-encoder-gpu" in h3_argv and h3_argv[h3_argv.index("--text-encoder-gpu") + 1] == "1",
                "stage args must be appended verbatim")

        # Default configs keep the historical all-IPC wiring.
        default_cfg = config_for(root, free_port())
        default_sup = SERVICE_MODULE.Supervisor(SERVICE_MODULE.load_config(
            write_config(root, default_cfg, "default-ipc.json")))
        d_argv = default_sup.by_name["server"].argv
        require(argv_value(d_argv, "--completion").startswith("ipc://"),
                "default completion must remain IPC")
        require(argv_value(d_argv, "--abort").startswith("ipc://"),
                "default abort must remain IPC")

        # Malformed endpoints are refused at config load.
        for bad in ("http://127.0.0.1:1", "tcp://127.0.0.1", "tcp://127.0.0.1:99999",
                    "ipc://relative/path", ""):
            bad_path = write_config(
                root, config_for(root, free_port(), completion_endpoint=bad),
                f"bad-ep-{abs(hash(bad))}.json")
            result = run_service(bad_path, "status")
            require(result.returncode != 0 and "endpoint" in (result.stderr + result.stdout),
                    f"endpoint {bad!r} must be rejected: {result.stderr}")
    finally:
        cleanup(root)


def test_zmp_endpoint_and_stage_args_hardening():
    # Direct validator contract: concrete loopback/IPC accepted and trimmed.
    validate = SERVICE_MODULE.validate_zmp_endpoint
    require(validate("  tcp://127.0.0.1:43320  ", "t") == "tcp://127.0.0.1:43320",
            "TCP endpoint must be stripped and returned normalized")
    require(validate("ipc:///tmp/umm/x", "t") == "ipc:///tmp/umm/x",
            "absolute IPC endpoint accepted")
    for bad in ("tcp://0.0.0.0:43321", "tcp://[::]:43321", "tcp://:::43321",
                "tcp://*:43321", "tcp://127.0.0.1:abc",
                "tcp://127.0.0.1:99999", "tcp://127.0.0.1",
                "ipc://relative/path", "http://127.0.0.1:1", "", "   "):
        try:
            validate(bad, "bad")
        except SystemExit:
            pass
        else:
            raise AssertionError(f"endpoint {bad!r} must be rejected")

    root = make_root()
    try:
        # Wildcard ZMQ completion endpoint is refused at config load.
        bad_ep = write_config(
            root, config_for(root, free_port(),
                             completion_endpoint="tcp://0.0.0.0:43321"),
            "wildcard-zmq.json")
        result = run_service(bad_ep, "status")
        require(result.returncode != 0 and "concrete host" in (result.stderr + result.stdout),
                f"wildcard ZMQ endpoint must be rejected: {result.stderr}")

        # Non-string stage argv elements are refused (argv must stay exec-safe).
        stages_with_bad_args = [
            {"name": "qwen38", "kind": "qwen38", "model": "m", "gpu": 3},
            {"name": "h3", "kind": "h3_image", "model": "m", "gpu": 0,
             "launcher": "python/umminfer_h3_image_stage.py",
             "recv_endpoint": "tcp://127.0.0.1:43320",
             "args": ["--text-encoder-gpu", 1]},
        ]
        bad_args_path = write_config(
            root, config_for(root, free_port(), vlm_stage="qwen38",
                             native_stages=stages_with_bad_args),
            "bad-args.json")
        result = run_service(bad_args_path, "status")
        require(result.returncode != 0 and "args must contain only strings"
                in (result.stderr + result.stdout),
                f"non-string args must be rejected: {result.stderr}")

        # Padded stage recv_endpoint is normalized in place and reaches argv.
        padded_stages = [
            {"name": "qwen38", "kind": "qwen38", "model": "m", "gpu": 3},
            {"name": "h3", "kind": "h3_image", "model": "m", "gpu": 0,
             "launcher": "python/umminfer_h3_image_stage.py",
             "recv_endpoint": "  tcp://127.0.0.1:43320  ",
             "args": ["--text-encoder-gpu", "1"]},
        ]
        ok_path = write_config(
            root, config_for(root, free_port(), vlm_stage="qwen38",
                             native_stages=padded_stages),
            "padded-recv.json")
        loaded = SERVICE_MODULE.load_config(ok_path)
        require(loaded["native_stages"][1]["recv_endpoint"]
                == "tcp://127.0.0.1:43320",
                "load_config must write the normalized endpoint back")
        sup = SERVICE_MODULE.Supervisor(loaded)
        h3_argv = sup.by_name["h3"].argv
        require(h3_argv[h3_argv.index("--recv") + 1] == "tcp://127.0.0.1:43320",
                f"normalized recv endpoint must reach launcher argv: {h3_argv}")
    finally:
        cleanup(root)


def test_inkling2_optional_vlm_registration():
    # kind "inkling2" is a valid launcher stage and can be selected as the VLM
    # leg via vlm_stage; the shipped default config must stay on qwen38.
    require("inkling2" in SERVICE_MODULE.STAGE_KINDS,
            "inkling2 must be a registered STAGE_KIND")
    root = make_root()
    try:
        inkling_stage = {
            "name": "inkling2", "kind": "inkling2",
            "model": "/data01/models/Inkling-2-Mini", "gpu": 3,
            "launcher": "python/umminfer_inkling2_stage.py",
            "args": ["--backend", "transformers"],
        }
        SERVICE_MODULE.validate_stage(inkling_stage, "test inkling2")
        config = config_for(
            root, free_port(), vlm_stage="inkling2",
            native_stages=[
                {"name": "qwen38", "kind": "qwen38",
                 "model": "models/qwen38", "gpu": 3},
                inkling_stage,
            ])
        config_path = write_config(root, config, "inkling2.json")
        loaded = SERVICE_MODULE.load_config(config_path)
        supervisor = SERVICE_MODULE.Supervisor(loaded)
        server_argv = supervisor.by_name["server"].argv
        require(server_argv[server_argv.index("--vlm-entry") + 1] == "inkling2",
                "server must route the VLM entry to the inkling2 stage")
        require(server_argv[server_argv.index("--vlm-entry-endpoint") + 1]
                == f"ipc://{root / 'ipc'}/inkling2",
                "vlm-entry-endpoint must match the inkling2 recv endpoint")
        child_argv = supervisor.by_name["inkling2"].argv
        require(child_argv[1] == "python/umminfer_inkling2_stage.py",
                f"inkling2 must launch the new stage script: {child_argv}")
        for flag, value in (("--name", "inkling2"), ("--model",
                                                    "/data01/models/Inkling-2-Mini"),
                           ("--gpu", "3"), ("--backend", "transformers")):
            require(flag in child_argv and child_argv[child_argv.index(flag) + 1]
                    == value, f"inkling2 launcher argv must carry {flag}={value}: "
                              f"{child_argv}")
        require(child_argv[child_argv.index("--recv") + 1]
                == f"ipc://{root / 'ipc'}/inkling2",
                "launcher --recv must equal the server vlm-entry-endpoint")

        # The openai backend variant is just stage args plus an upstream URL.
        openai_stage = dict(inkling_stage, name="inkling2-openai",
                            args=["--backend", "openai",
                                  "--upstream-url", "http://127.0.0.1:8000"])
        SERVICE_MODULE.validate_stage(openai_stage, "test inkling2 openai")

        # A launcher-only kind without a launcher must fail closed (there is no
        # umm-native-stage-inkling2 binary).
        no_launcher = dict(inkling_stage)
        del no_launcher["launcher"]
        try:
            SERVICE_MODULE.validate_stage(no_launcher, "test inkling2")
        except SystemExit:
            pass
        else:
            raise AssertionError(
                "inkling2 stage without launcher must be rejected")

        # A cross-container TCP VLM leg overrides the server vlm-entry endpoint.
        tcp_stage = dict(inkling_stage,
                         recv_endpoint="tcp://127.0.0.1:43391")
        tcp_config = config_for(
            root, free_port(), vlm_stage="inkling2",
            vlm_entry_endpoint="tcp://127.0.0.1:43391",
            native_stages=[
                {"name": "qwen38", "kind": "qwen38",
                 "model": "models/qwen38", "gpu": 3},
                tcp_stage,
            ])
        tcp_path = write_config(root, tcp_config, "inkling2-tcp.json")
        loaded_tcp = SERVICE_MODULE.load_config(tcp_path)
        tcp_supervisor = SERVICE_MODULE.Supervisor(loaded_tcp)
        tcp_argv = tcp_supervisor.by_name["server"].argv
        require(tcp_argv[tcp_argv.index("--vlm-entry-endpoint") + 1]
                == "tcp://127.0.0.1:43391",
                "vlm_entry_endpoint must reach the server argv")
        tcp_child = tcp_supervisor.by_name["inkling2"].argv
        require(tcp_child[tcp_child.index("--recv") + 1]
                == "tcp://127.0.0.1:43391",
                "inkling2 --recv must match the TCP vlm-entry-endpoint")

        shipped = json.loads(
            (REPO_ROOT / "service" / "native-service.json").read_text(
                encoding="utf-8"))
        require(shipped["vlm_stage"] == "qwen38",
                "shipped config must keep qwen38 as the default VLM stage")
        shipped_kinds = [item.get("kind")
                         for item in shipped["native_stages"]
                         + shipped.get("optional_stages", [])]
        require("inkling2" not in shipped_kinds,
                "inkling2 must remain an opt-in stage absent from shipped config")
    finally:
        cleanup(root)


def main():
    tests = [
        test_config_rejects_wildcard_hosts,
        test_config_rejects_empty_and_whitespace_hosts,
        test_config_ws_port_validation_and_forwarding,
        test_config_accepts_loopback,
        test_config_rejects_unknown_vlm_stage,
        test_config_rejects_duplicate_stage_names,
        test_config_loads_shipped_native_service_and_launcher_stages,
        test_tcp_loopback_control_endpoints_for_external_container_stage,
        test_zmp_endpoint_and_stage_args_hardening,
        test_inkling2_optional_vlm_registration,
        test_full_lifecycle,
        test_health_failure_restarts_server_with_backoff_counter,
        test_server_restart_preserves_running_workers,
        test_sighup_reloads_server_only_and_preserves_workers,
        test_foreign_pid_is_not_signalled,
        test_rolling_log_cap,
    ]
    failures = 0
    for test in tests:
        started = time.monotonic()
        try:
            test()
        except Exception as error:  # noqa: BLE001 - one report per failure
            failures += 1
            print(f"FAIL {test.__name__}: {error}", flush=True)
        else:
            print(f"ok {test.__name__} ({time.monotonic() - started:.1f}s)", flush=True)
    if failures:
        print(f"{failures} of {len(tests)} tests failed", flush=True)
        return 1
    print(f"{len(tests)} tests passed", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
