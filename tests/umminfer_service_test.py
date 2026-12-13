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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

# Drain-aware dummy server for the P1 reload tests. It implements the same
# /admin/drain + /admin/undrain contract as the C++ server and exposes a
# deterministic in-flight counter driven by /_test/hold and /_test/release.
HOT_DUMMY_SERVER = r'''#!/usr/bin/env python3
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]


def value(name, fallback):
    try:
        return args[args.index(name) + 1]
    except (ValueError, IndexError):
        return fallback


host = value("--host", "127.0.0.1")
port = int(value("--port", "0"))
tag = value("--reload-tag", "v1")

STATE_LOCK = threading.Lock()
STATE = {"draining": False, "in_flight": 0, "drains": 0, "undrains": 0}
HOLD_RELEASE = threading.Event()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, status, body):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path.startswith("/health"):
            with STATE_LOCK:
                body = {"status": "draining" if STATE["draining"] else "ok",
                        "draining": STATE["draining"],
                        "in_flight": STATE["in_flight"]}
            self.reply(200, json.dumps(body))
            return
        if path.startswith("/ready"):
            self.reply(200, json.dumps({"status": "ready"}))
            return
        if path == "/_test/state":
            with STATE_LOCK:
                self.reply(200, json.dumps(dict(STATE)))
            return
        self.reply(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path == "/admin/drain":
            with STATE_LOCK:
                STATE["draining"] = True
                STATE["drains"] += 1
                in_flight = STATE["in_flight"]
            self.reply(200, json.dumps(
                {"status": "draining", "draining": True, "in_flight": in_flight}))
            return
        if path == "/admin/undrain":
            with STATE_LOCK:
                STATE["draining"] = False
                STATE["undrains"] += 1
                in_flight = STATE["in_flight"]
            self.reply(200, json.dumps(
                {"status": "ok", "draining": False, "in_flight": in_flight}))
            return
        if path == "/_test/hold":
            with STATE_LOCK:
                STATE["in_flight"] += 1
            HOLD_RELEASE.wait(timeout=30)
            HOLD_RELEASE.clear()
            with STATE_LOCK:
                STATE["in_flight"] -= 1
            self.reply(200, json.dumps({"held": True}))
            return
        if path == "/_test/release":
            HOLD_RELEASE.set()
            self.reply(200, json.dumps({"released": True}))
            return
        self.reply(404, json.dumps({"error": "not found"}))


print("hot dummy server argv: " + " ".join(args) + " tag=" + tag, flush=True)
ThreadingHTTPServer((host, port), Handler).serve_forever()
'''

# Broken reload candidate. BROKEN_MODE=crash exits immediately; BROKEN_MODE=503
# serves 503 on every endpoint so ready verification times out.
BROKEN_SERVER = r'''#!/usr/bin/env python3
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

mode = os.environ.get("BROKEN_MODE", "crash")
args = sys.argv[1:]
port = 0
if "--port" in args:
    try:
        port = int(args[args.index("--port") + 1])
    except (ValueError, IndexError):
        port = 0

if mode == "crash":
    print("broken server: crashing immediately mode=crash", flush=True)
    sys.exit(2)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply_503(self):
        body = b'{"error":{"message":"broken candidate","type":"broken"}}'
        self.send_response(503)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.reply_503()

    def do_POST(self):
        self.reply_503()


print("broken server: serving 503 mode=" + mode, flush=True)
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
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


def make_hot_root():
    root = make_root()
    write_script(root / "hot-server.py", HOT_DUMMY_SERVER)
    write_script(root / "broken-server.py", BROKEN_SERVER)
    return root


def http_json(port, path, method="GET", timeout=5):
    """Loopback JSON call against a dummy server; returns (status, body)."""
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}", method=method)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8", "replace")
            return response.status, (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as error:
        try:
            body = json.loads(error.read().decode("utf-8", "replace"))
        except (ValueError, OSError):
            body = None
        return error.code, body
    except (urllib.error.URLError, OSError, ValueError):
        return None, None


def wait_healthy(root, expect_incarnation=1):
    """Wait until server + stage are alive and health is ok; return PIDs."""
    def healthy():
        record = child_record(root, "server")
        stage = child_record(root, "omni")
        state = state_payload(root) or {}
        if not (record and record["alive"] and record["pid"]
                and state.get("health", {}).get("ok") is True):
            return None
        if not (stage and stage["alive"] and stage["pid"]):
            return None
        if expect_incarnation is not None and \
                state.get("incarnation") != expect_incarnation:
            return None
        return record["pid"], stage["pid"]

    return wait_for(healthy, START_TIMEOUT_S, "service never became healthy")


def wait_hot_state(port, **expected):
    """Wait until the hot dummy's /_test/state matches every key/value."""
    def predicate():
        status, body = http_json(port, "/_test/state")
        if status != 200 or not isinstance(body, dict):
            return None
        return body if all(body.get(key) == value
                           for key, value in expected.items()) else None

    return wait_for(predicate, START_TIMEOUT_S,
                    f"hot dummy state {expected} never reached")


def start_hold(port):
    """Open one blocking in-flight request on the hot dummy; return thread."""
    def hold():
        try:
            http_json(port, "/_test/hold", method="POST", timeout=35)
        except Exception:  # the test releases or tears the server down
            pass

    thread = threading.Thread(target=hold, daemon=True)
    thread.start()
    wait_for(
        lambda: (http_json(port, "/_test/state")[1] or {}).get("in_flight") == 1,
        START_TIMEOUT_S, "the hold request did not register in_flight=1")
    return thread


def release_hold(port, thread):
    http_json(port, "/_test/release", method="POST")
    thread.join(timeout=10)


def best_effort_stop(config_path):
    try:
        run_service(config_path, "stop", timeout=25)
    except Exception:
        pass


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

        # The native umm-native-stage-inkling2 binary exists, so a stage
        # without a launcher is accepted and spawns the native executable.
        no_launcher = dict(inkling_stage)
        del no_launcher["launcher"]
        SERVICE_MODULE.validate_stage(no_launcher, "test inkling2")
        native_config = config_for(
            root, free_port(), vlm_stage="inkling2",
            native_stages=[
                {"name": "qwen38", "kind": "qwen38",
                 "model": "models/qwen38", "gpu": 3},
                no_launcher,
            ])
        native_sup = SERVICE_MODULE.Supervisor(SERVICE_MODULE.load_config(
            write_config(root, native_config, "inkling2-native.json")))
        native_argv = native_sup.by_name["inkling2"].argv
        require(native_argv[0].endswith("umm-native-stage-inkling2"),
                f"inkling2 without launcher must use the native binary: "
                f"{native_argv}")
        require("--kind" in native_argv and
                native_argv[native_argv.index("--kind") + 1] == "inkling2",
                "native inkling2 argv must carry --kind")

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


# ---------------------------------------------------------------- h3-unified

def h3_unified_stage(**overrides):
    stage = {
        "name": "h3-unified",
        "kind": "h3-unified",
        "image_model": "/models/MiniMax-H3-Image",
        "video_model": "/models/MiniMax-H3",
        "text_gpu": 1,
        "image_gpu": 0,
        "video_gpu": 0,
    }
    stage.update(overrides)
    return stage


def test_h3_unified_config_validation():
    validate = SERVICE_MODULE.validate_stage
    # The spec-only field set is valid without generic model/gpu.
    validate(h3_unified_stage(), "test unified")
    # Generic model/gpu may coexist for schema uniformity.
    validate(h3_unified_stage(model="/m/img", gpu=0), "test unified+generic")
    validate(h3_unified_stage(image_dit_gpu2=2, video_dit_gpu2=3),
             "test unified dit gpu2")

    for key in ("image_model", "video_model", "text_gpu", "image_gpu",
                "video_gpu"):
        stage = h3_unified_stage()
        del stage[key]
        try:
            validate(stage, "test unified")
        except SystemExit:
            pass
        else:
            raise AssertionError(f"unified missing {key} must fail closed")

    for key in ("text_gpu", "image_gpu", "video_gpu", "image_dit_gpu2",
                "video_dit_gpu2", "gpu"):
        for bad in (-1, True, "0", 1.5):
            stage = h3_unified_stage(**{key: bad})
            try:
                validate(stage, "test unified")
            except SystemExit:
                pass
            else:
                raise AssertionError(
                    f"unified {key}={bad!r} must be rejected")

    for key in ("image_model", "video_model"):
        for bad in ("", "   ", 7):
            stage = h3_unified_stage(**{key: bad})
            try:
                validate(stage, "test unified")
            except SystemExit:
                pass
            else:
                raise AssertionError(f"unified {key}={bad!r} must be rejected")

    for key in ("image_name", "video_name"):
        for bad in ("", "  ", 5, "a/b", "a b"):
            stage = h3_unified_stage(**{key: bad})
            try:
                validate(stage, "test unified")
            except SystemExit:
                pass
            else:
                raise AssertionError(f"unified {key}={bad!r} must be rejected")

    # Equal leg names, a generic recv_endpoint, and launcher keys are rejected.
    try:
        validate(h3_unified_stage(image_name="v", video_name="v"), "test unified")
    except SystemExit:
        pass
    else:
        raise AssertionError("equal image/video leg names must be rejected")
    for extra in ({"recv_endpoint": "ipc:///tmp/x"},
                  {"launcher": "python/x.py"}, {"python": "/bin/python"}):
        try:
            validate(h3_unified_stage(**extra), "test unified")
        except SystemExit:
            pass
        else:
            raise AssertionError(f"unified {extra} must be rejected")

    # Per-leg endpoint overrides are accepted and normalized.
    validated = h3_unified_stage(
        image_recv_endpoint="  tcp://127.0.0.1:43320  ",
        video_recv_endpoint="tcp://127.0.0.1:43321")
    validate(validated, "test unified")
    require(validated["image_recv_endpoint"] == "tcp://127.0.0.1:43320",
            "leg endpoint must be trimmed/normalized")

    bad_args = h3_unified_stage(args=["--fp8", 1])
    try:
        validate(bad_args, "test unified")
    except SystemExit:
        pass
    else:
        raise AssertionError("unified args must be all strings")


def test_h3_unified_topology_omitted_kind_and_endpoint_overrides():
    root = make_root()
    try:
        ipc = root / "ipc"
        qwen = {"name": "qwen38", "kind": "qwen38",
                "model": "models/qwen38", "gpu": 1}

        # A stage named h3-unified without an explicit kind still routes both legs.
        bare = h3_unified_stage(name="h3-unified")
        del bare["kind"]
        cfg = config_for(root, free_port(), vlm_stage="qwen38",
                         native_stages=[qwen, bare])
        sup = SERVICE_MODULE.Supervisor(
            SERVICE_MODULE.load_config(write_config(root, cfg, "bare-kind.json")))

        def value(argv, flag):
            return argv[argv.index(flag) + 1]

        server = sup.by_name["server"].argv
        require(value(server, "--image-entry") == "image" and
                value(server, "--video-entry") == "video",
                "omitted kind must still route both entries")
        child = sup.by_name["h3-unified"].argv
        require(value(child, "--image-recv-endpoint") == f"ipc://{ipc}/image" and
                value(child, "--video-recv-endpoint") == f"ipc://{ipc}/video",
                "omitted kind must still derive leg endpoints")

        # Leg-name collision with another started stage is rejected at load.
        collision = h3_unified_stage(image_name="qwen38")
        bad_cfg = config_for(root, free_port(), vlm_stage="qwen38",
                             native_stages=[qwen, collision])
        try:
            SERVICE_MODULE.load_config(write_config(root, bad_cfg, "collide.json"))
        except SystemExit:
            pass
        else:
            raise AssertionError("leg colliding with a stage name must fail")

        # Two unified instances are rejected.
        two = config_for(root, free_port(), vlm_stage="qwen38",
                         native_stages=[qwen, h3_unified_stage(),
                                        h3_unified_stage(name="h3u2")])
        try:
            SERVICE_MODULE.load_config(write_config(root, two, "two.json"))
        except SystemExit:
            pass
        else:
            raise AssertionError("two h3-unified stages must fail")

        # Cross-container per-leg overrides reach both server and child argv.
        overrides = h3_unified_stage(
            image_recv_endpoint="tcp://127.0.0.1:43320",
            video_recv_endpoint="tcp://127.0.0.1:43321")
        tcp_cfg = config_for(
            root, free_port(), vlm_stage="qwen38",
            image_entry_endpoint="tcp://127.0.0.1:43320",
            video_entry_endpoint="tcp://127.0.0.1:43321",
            native_stages=[qwen, overrides])
        tcp_sup = SERVICE_MODULE.Supervisor(SERVICE_MODULE.load_config(
            write_config(root, tcp_cfg, "tcp-unified.json")))
        tcp_server = tcp_sup.by_name["server"].argv
        require(value(tcp_server, "--image-entry-endpoint") ==
                "tcp://127.0.0.1:43320", "server image endpoint override")
        require(value(tcp_server, "--video-entry-endpoint") ==
                "tcp://127.0.0.1:43321", "server video endpoint override")
        tcp_child = tcp_sup.by_name["h3-unified"].argv
        require(value(tcp_child, "--image-recv-endpoint") ==
                "tcp://127.0.0.1:43320", "child image endpoint override")
        require(value(tcp_child, "--video-recv-endpoint") ==
                "tcp://127.0.0.1:43321", "child video endpoint override")

        # Hyphen-kind native h3-video/h3-image stages route their entries too.
        h3v = {"name": "h3v", "kind": "h3-video", "model": "/m/h3", "gpu": 0}
        h3i = {"name": "h3i", "kind": "h3-image", "model": "/m/img", "gpu": 0}
        alias_cfg = config_for(root, free_port(), vlm_stage="qwen38",
                               native_stages=[qwen, h3i, h3v])
        alias_sup = SERVICE_MODULE.Supervisor(SERVICE_MODULE.load_config(
            write_config(root, alias_cfg, "alias-kinds.json")))
        alias_server = alias_sup.by_name["server"].argv
        require(value(alias_server, "--image-entry") == "h3i",
                "h3-image kind must route the image entry")
        require(value(alias_server, "--video-entry") == "h3v",
                "h3-video kind must route the video entry")
    finally:
        cleanup(root)


def test_standalone_video_entry_endpoint_override_matches_child():
    root = make_root()
    try:
        ipc = root / "ipc"
        qwen = {"name": "qwen38", "kind": "qwen38",
                "model": "models/qwen38", "gpu": 1}
        h3v = {"name": "h3v", "kind": "h3-video", "model": "/m/h3",
               "gpu": 0, "recv_endpoint": "tcp://127.0.0.1:43321"}

        # A global video_entry_endpoint reaches the standalone video server leg.
        cfg = config_for(root, free_port(), vlm_stage="qwen38",
                         video_entry_endpoint="tcp://127.0.0.1:43399",
                         native_stages=[qwen, h3v])
        sup = SERVICE_MODULE.Supervisor(
            SERVICE_MODULE.load_config(write_config(root, cfg, "video-global.json")))

        def value(argv, flag):
            return argv[argv.index(flag) + 1]

        server = sup.by_name["server"].argv
        require(value(server, "--video-entry") == "h3v",
                "standalone video entry name routes to the h3-video stage")
        require(value(server, "--video-entry-endpoint") ==
                "tcp://127.0.0.1:43399",
                "global video_entry_endpoint must reach the standalone server leg")
        child = sup.by_name["h3v"].argv
        require(value(child, "--recv-endpoint") == "tcp://127.0.0.1:43321",
                "child binds the stage recv_endpoint")

        # Without a global override the server must follow the stage recv endpoint
        # so both sides dial/bind the same address.
        cfg2 = config_for(root, free_port(), vlm_stage="qwen38",
                          native_stages=[qwen, h3v])
        sup2 = SERVICE_MODULE.Supervisor(
            SERVICE_MODULE.load_config(write_config(root, cfg2, "video-stage.json")))
        server2 = sup2.by_name["server"].argv
        require(value(server2, "--video-entry-endpoint") ==
                "tcp://127.0.0.1:43321",
                "server video endpoint must fall back to the stage recv_endpoint")

        # Default local IPC is unchanged when no override is configured.
        h3v_ipc = {"name": "h3v2", "kind": "h3-video", "model": "/m/h3", "gpu": 0}
        cfg3 = config_for(root, free_port(), vlm_stage="qwen38",
                          native_stages=[qwen, h3v_ipc])
        sup3 = SERVICE_MODULE.Supervisor(
            SERVICE_MODULE.load_config(write_config(root, cfg3, "video-ipc.json")))
        server3 = sup3.by_name["server"].argv
        require(value(server3, "--video-entry-endpoint") == f"ipc://{ipc}/h3v2",
                "default standalone video endpoint stays on IPC")
    finally:
        cleanup(root)


def test_h3_unified_dual_entry_argv_wiring():
    root = make_root()
    try:
        ipc = root / "ipc"
        qwen = {"name": "qwen38", "kind": "qwen38",
                "model": "models/qwen38", "gpu": 1}
        stages = [
            qwen,
            h3_unified_stage(args=["--fp8", "1", "--image-size", "1024x1024",
                                   "--image-kernel-reload-endpoint",
                                   "ipc:///tmp/u/img-rel"]),
        ]
        cfg = config_for(root, free_port(), vlm_stage="qwen38",
                         native_stages=stages)
        sup = SERVICE_MODULE.Supervisor(
            SERVICE_MODULE.load_config(write_config(root, cfg, "unified.json")))

        def value(argv, flag):
            return argv[argv.index(flag) + 1]

        server = sup.by_name["server"].argv
        require(value(server, "--image-entry") == "image",
                f"server image entry must be image: {server}")
        require(value(server, "--image-entry-endpoint") == f"ipc://{ipc}/image",
                f"server image endpoint mismatch: {server}")
        require(value(server, "--video-entry") == "video",
                f"server video entry must be video: {server}")
        require(value(server, "--video-entry-endpoint") == f"ipc://{ipc}/video",
                f"server video endpoint mismatch: {server}")

        child = sup.by_name["h3-unified"].argv
        require(child[0].endswith("umm-native-stage-h3-unified"),
                f"unified child must use the unified binary: {child[0]}")
        expected = {
            "--kind": "h3-unified",
            "--image-model": "/models/MiniMax-H3-Image",
            "--video-model": "/models/MiniMax-H3",
            "--image-name": "image",
            "--video-name": "video",
            "--image-recv-endpoint": f"ipc://{ipc}/image",
            "--video-recv-endpoint": f"ipc://{ipc}/video",
            "--coordinator-endpoint": f"ipc://{ipc}/done",
            "--abort-endpoint": f"ipc://{ipc}/abort",
            "--text-gpu": "1", "--image-gpu": "0", "--video-gpu": "0",
        }
        for flag, want in expected.items():
            require(flag in child and value(child, flag) == want,
                    f"unified argv {flag} must be {want}: {child}")
        require("--fp8" in child and value(child, "--fp8") == "1",
                f"stage args must be appended verbatim: {child}")
        require("--recv-endpoint" not in child and "--model" not in child,
                f"unified child must not use single-stage transport flags: "
                f"{child}")

        # Custom leg names and optional second DiT GPUs propagate end to end.
        custom = h3_unified_stage(
            name="h3u", image_name="img", video_name="vid",
            image_dit_gpu2=2, video_dit_gpu2=3)
        cfg2 = config_for(root, free_port(), vlm_stage="qwen38",
                           native_stages=[qwen, custom])
        sup2 = SERVICE_MODULE.Supervisor(SERVICE_MODULE.load_config(
            write_config(root, cfg2, "unified-custom.json")))
        server2 = sup2.by_name["server"].argv
        require(value(server2, "--image-entry") == "img" and
                value(server2, "--image-entry-endpoint") == f"ipc://{ipc}/img",
                "custom image leg must reach server argv")
        require(value(server2, "--video-entry") == "vid" and
                value(server2, "--video-entry-endpoint") == f"ipc://{ipc}/vid",
                "custom video leg must reach server argv")
        child2 = sup2.by_name["h3u"].argv
        require(value(child2, "--image-recv-endpoint") == f"ipc://{ipc}/img" and
                value(child2, "--video-recv-endpoint") == f"ipc://{ipc}/vid",
                "custom leg endpoints must match server entries")
        require(value(child2, "--image-dit-gpu2") == "2" and
                value(child2, "--video-dit-gpu2") == "3",
                "optional dit gpu2 flags must be emitted")
    finally:
        cleanup(root)


def test_hopper_flagship_service_config_loads_unified():
    path = REPO_ROOT / "service" / "hopper-flagship-service.json"
    cfg = SERVICE_MODULE.load_config(path)
    stages = cfg["native_stages"]
    kinds = [stage.get("kind", stage["name"]) for stage in stages]
    require(kinds.count("h3-unified") == 1,
            f"flagship config must contain exactly one h3-unified: {kinds}")
    require("h3-image" not in kinds and "h3-video" not in kinds,
            f"separate h3 stages must be replaced: {kinds}")
    unified = next(stage for stage in stages if stage["kind"] == "h3-unified")
    require(unified["image_name"] == "image" and
            unified["video_name"] == "video", "default leg names")
    require(unified["text_gpu"] == 3 and unified["image_gpu"] == 2 and
            unified["video_gpu"] == 2,
            f"unified must use GPUs 2/3 layout: {unified}")

    supervisor = SERVICE_MODULE.Supervisor(cfg)

    def value(argv, flag):
        return argv[argv.index(flag) + 1]

    server = supervisor.by_name["server"].argv
    require(value(server, "--image-entry") == "image" and
            value(server, "--video-entry") == "video",
            "flagship server must route both image and video entries")
    child = supervisor.by_name[unified["name"]].argv
    require(child[0].endswith("umm-native-stage-h3-unified"),
            f"flagship unified child binary wrong: {child[0]}")
    require(value(child, "--image-model").endswith("MiniMax-H3-Image") and
            value(child, "--video-model").endswith("MiniMax-H3"),
            "unified child must receive both model dirs")
    require(value(child, "--text-gpu") == "3" and
            value(child, "--image-gpu") == "2" and
            value(child, "--video-gpu") == "2",
            "unified child must receive the 2/3 GPU layout")
    # Inkling stays a native stage in the same four-stage stack.
    inkling = supervisor.by_name["inkling2"].argv
    require(inkling[0].endswith("umm-native-stage-inkling2"),
            f"inkling2 must spawn the native binary: {inkling[0]}")
    stage_children = [c for c in supervisor.children if c.name != "server"]
    require(len(stage_children) == 4,
            f"flagship stack must have four stage children, got "
            f"{[c.name for c in stage_children]}")


def test_h3_dit_gpus_list_validation_and_argv():
    validate = SERVICE_MODULE.validate_stage
    valid_lists = ([0], [0, 1], [0, 1, 2, 3])
    for gpus in valid_lists:
        validate(h3_unified_stage(image_dit_gpus=gpus,
                                  video_dit_gpus=gpus), "test unified gpus")
        stage = {"name": "h3i", "kind": "h3-image",
                 "model": "/models/H3-Image", "gpu": 0, "dit_gpus": gpus}
        validate(stage, "test h3-image gpus")
        stage = {"name": "h3v", "kind": "h3-video",
                 "model": "/models/H3", "gpu": 0, "dit_gpus": gpus}
        validate(stage, "test h3-video gpus")

    bad_lists = ([], [0, 1, 2], [0, 1, 2, 3, 4], [0, 0], [-1, 0],
                 [True, 0], ["0", "1"], [0, 1.0])
    for key in ("image_dit_gpus", "video_dit_gpus"):
        for bad in bad_lists:
            try:
                validate(h3_unified_stage(**{key: bad}), "test unified bad")
            except SystemExit:
                pass
            else:
                raise AssertionError(
                    f"unified {key}={bad!r} must be rejected")
    for bad in bad_lists:
        stage = {"name": "h3i", "kind": "h3-image",
                 "model": "/m", "gpu": 0, "dit_gpus": bad}
        try:
            validate(stage, "test standalone bad")
        except SystemExit:
            pass
        else:
            raise AssertionError(f"h3-image dit_gpus={bad!r} must be rejected")

    # Generic dit_gpus/dit_gpu2 on h3-unified must be rejected: unified has
    # per-leg image_/video_ keys and a generic key would be silently dropped.
    for key in ("dit_gpus", "dit_gpu2"):
        try:
            validate(h3_unified_stage(**{key: [0, 1, 2, 3]}),
                      "test unified generic " + key)
        except SystemExit:
            pass
        else:
            raise AssertionError(
                f"h3-unified generic {key} must be rejected")

    # dit_gpus is only meaningful for the native h3 stage kinds.
    for kind in ("asr", "tts", "qwen38"):
        stage = {"name": kind, "kind": kind, "model": "/m", "gpu": 0,
                 "dit_gpus": [0, 1]}
        try:
            validate(stage, "test wrong kind")
        except SystemExit:
            pass
        else:
            raise AssertionError(f"{kind} must reject dit_gpus")

    # Argv emission: unified CSV and standalone --dit-gpus.
    root = make_root()
    try:
        qwen = {"name": "qwen38", "kind": "qwen38",
                "model": "models/qwen38", "gpu": 1}
        unified = h3_unified_stage(
            image_dit_gpus=[2, 3, 4, 5], video_dit_gpus=[2, 3, 4, 5])
        img = {"name": "h3i", "kind": "h3-image",
               "model": "/models/H3-Image", "gpu": 0,
               "dit_gpus": [0, 1, 2, 3]}
        vid = {"name": "h3v", "kind": "h3-video",
               "model": "/models/H3", "gpu": 1, "dit_gpus": [1, 2]}
        cfg = config_for(root, free_port(), vlm_stage="qwen38",
                         native_stages=[qwen, unified, img, vid])
        sup = SERVICE_MODULE.Supervisor(
            SERVICE_MODULE.load_config(write_config(root, cfg, "gpus.json")))

        def value(argv, flag):
            return argv[argv.index(flag) + 1]

        uchild = sup.by_name["h3-unified"].argv
        require(value(uchild, "--image-dit-gpus") == "2,3,4,5" and
                value(uchild, "--video-dit-gpus") == "2,3,4,5",
                f"unified dit gpus csv must be emitted: {uchild}")
        ichild = sup.by_name["h3i"].argv
        require("--dit-gpus" in ichild and
                value(ichild, "--dit-gpus") == "0,1,2,3",
                f"h3-image --dit-gpus must be emitted: {ichild}")
        vchild = sup.by_name["h3v"].argv
        require("--dit-gpus" in vchild and
                value(vchild, "--dit-gpus") == "1,2",
                f"h3-video --dit-gpus must be emitted: {vchild}")
    finally:
        cleanup(root)


def test_hopper_flagship_8gpu_tp4_config_loads():
    path = REPO_ROOT / "service" / "hopper-flagship-8gpu-tp4.json"
    cfg = SERVICE_MODULE.load_config(path)
    stages = cfg["native_stages"]
    kinds = [stage.get("kind", stage["name"]) for stage in stages]
    require(kinds.count("h3-unified") == 1,
            f"8gpu config must contain one h3-unified: {kinds}")
    unified = next(s for s in stages if s["kind"] == "h3-unified")
    require(unified["text_gpu"] == 6,
            f"shared text encoder must be on GPU 6: {unified['text_gpu']}")
    require(unified["image_gpu"] == 2 and unified["video_gpu"] == 2,
            "image/video rank 0 must be GPU 2")
    require(unified["image_dit_gpus"] == [2, 3, 4, 5] and
            unified["video_dit_gpus"] == [2, 3, 4, 5],
            f"both legs must use TP=4 on GPUs 2-5: {unified}")
    asr = next(s for s in stages if s["name"] == "asr")
    tts = next(s for s in stages if s["name"] == "tts")
    ink = next(s for s in stages if s["name"] == "inkling2")
    require(asr["gpu"] == 0 and tts["gpu"] == 0, "asr/tts share GPU 0")
    require(ink["gpu"] == 1, "inkling2 on GPU 1")

    supervisor = SERVICE_MODULE.Supervisor(cfg)

    def value(argv, flag):
        return argv[argv.index(flag) + 1]

    child = supervisor.by_name["h3-unified"].argv
    require(value(child, "--image-dit-gpus") == "2,3,4,5" and
            value(child, "--video-dit-gpus") == "2,3,4,5",
            f"8gpu unified argv must carry TP4 lists: {child}")
    require(value(child, "--text-gpu") == "6",
            "unified argv must place the shared text tower on GPU 6")
    stage_children = [c for c in supervisor.children if c.name != "server"]
    require(len(stage_children) == 4,
            f"8gpu stack must have four stage children: "
            f"{[c.name for c in stage_children]}")


# ---------------------------------------------------------------- P1 hot reload

def hot_config(root, port, name="service.json", **overrides):
    options = {
        "binary": str(root / "hot-server.py"),
        "ready_path": "/ready",
        "health_grace_s": 0.1,
        "health_interval_s": 0.1,
        "reload_drain_timeout_s": 15.0,
        "reload_ready_timeout_s": 10.0,
    }
    options.update(overrides)
    config = config_for(root, port, **options)
    return write_config(root, config, name)


def test_hot_reload_drain_waits_for_inflight_then_commits():
    root = make_hot_root()
    port = free_port()
    config_path = hot_config(root, port, server_args=["--reload-tag", "v1"])
    hold_thread = None
    try:
        result = run_service(config_path, "start")
        require(result.returncode == 0, f"start failed: {result.stderr}")
        supervisor_pid = json.loads(result.stdout)["supervisor"]["pid"]
        server_pid, stage_pid = wait_healthy(root)

        # One admitted request is still in flight in the old server.
        hold_thread = start_hold(port)

        # New generation config: same binary, new argv tag.
        updated_path = hot_config(
            root, port, server_args=["--reload-tag", "v2"])
        require(str(updated_path) == str(config_path),
                "the reload must read the same config path")
        os.kill(supervisor_pid, signal.SIGHUP)

        # The drain POST reached the old server while the hold is open. The
        # transaction must not swap until in_flight reaches zero: settle for
        # 0.3 s and the original server PID must still be alive.
        wait_hot_state(port, drains=1)
        time.sleep(0.3)
        require(alive(server_pid),
                "the old server was terminated before the in-flight request drained")
        state = http_json(port, "/_test/state")[1]
        require(state and state.get("in_flight") == 1 and state.get("draining") is True,
                f"old server must still be draining with the hold open: {state}")

        release_hold(port, hold_thread)
        hold_thread = None

        def committed():
            payload = state_payload(root) or {}
            last = payload.get("last_reload") or {}
            record = child_record(root, "server")
            stage = child_record(root, "omni")
            if last.get("status") != "committed":
                return None
            if payload.get("incarnation") != 2:
                return None
            if not (record and record["alive"] and record["pid"] != server_pid):
                return None
            if not (stage and stage["alive"] and stage["pid"] == stage_pid):
                return None
            return last

        last = wait_for(committed, START_TIMEOUT_S,
                        "drain reload did not commit with incarnation 1 -> 2")
        require(last.get("incarnation") == 2, f"ledger incarnation wrong: {last}")
        require(last.get("stages_preserved") is True,
                "committed ledger must record stages_preserved=True")
        for key in ("drain_ms", "swap_ms", "elapsed_ms"):
            require(isinstance(last.get(key), int) and last[key] >= 0,
                    f"ledger timing field {key} missing or wrong: {last}")

        stage_after = child_record(root, "omni") or {}
        require(stage_after.get("pid") == stage_pid, "stage PID changed across reload")
        require(stage_after.get("restarts") == 0, "the stage must not be restarted")

        status, body = http_json(port, "/health")
        require(status == 200 and body.get("in_flight") == 0
                and body.get("draining") is False and body.get("status") == "ok",
                f"new server /health wrong: {status} {body}")
        require(http_json(port, "/ready")[0] == 200, "new server /ready must be 200")

        server_log = (root / "log" / "server.log").read_text(errors="replace")
        require("tag=v2" in server_log,
                f"the new server must run the v2 argv: {server_log[-400:]!r}")

        stop(root, config_path)
    finally:
        if hold_thread is not None:
            try:
                http_json(port, "/_test/release", method="POST")
            except Exception:
                pass
        best_effort_stop(config_path)
        cleanup(root)


def test_hot_reload_drain_timeout_aborts_and_keeps_server():
    root = make_hot_root()
    port = free_port()
    config_path = hot_config(root, port, reload_drain_timeout_s=0.6)
    hold_thread = None
    try:
        result = run_service(config_path, "start")
        require(result.returncode == 0, f"start failed: {result.stderr}")
        supervisor_pid = json.loads(result.stdout)["supervisor"]["pid"]
        server_pid, stage_pid = wait_healthy(root)

        hold_thread = start_hold(port)
        hot_config(root, port, reload_drain_timeout_s=0.6,
                   server_args=["--reload-tag", "timeout"])
        os.kill(supervisor_pid, signal.SIGHUP)

        def aborted():
            last = (state_payload(root) or {}).get("last_reload") or {}
            return last if last.get("status") == "drain_timeout_aborted" else None

        last = wait_for(aborted, START_TIMEOUT_S,
                        "drain timeout did not record drain_timeout_aborted")
        require(last.get("in_flight") == 1, f"abort ledger in_flight wrong: {last}")
        require((state_payload(root) or {}).get("incarnation") == 1,
                "incarnation must not advance when a reload aborts")

        # The abort transaction must have called /admin/undrain and left the
        # original server process in service.
        wait_hot_state(port, undrains=1, draining=False)
        require(alive(server_pid), "the old server must survive drain timeout")
        record = child_record(root, "server")
        require(record and record.get("pid") == server_pid,
                "state.json must still name the original server PID")
        stage_after = child_record(root, "omni") or {}
        require(stage_after.get("pid") == stage_pid
                and stage_after.get("restarts") == 0,
                "no worker may restart on drain timeout")

        supervisor_log = (root / "log" / "supervisor.log").read_text(errors="replace")
        require("drain timeout" in supervisor_log,
                "supervisor log must record the drain timeout abort")

        release_hold(port, hold_thread)
        hold_thread = None
        status, body = http_json(port, "/health")
        require(status == 200 and body.get("in_flight") == 0,
                f"old server must keep serving after abort: {status} {body}")

        stop(root, config_path)
    finally:
        if hold_thread is not None:
            try:
                http_json(port, "/_test/release", method="POST")
            except Exception:
                pass
        best_effort_stop(config_path)
        cleanup(root)


def test_hot_reload_broken_binary_triggers_atomic_rollback():
    root = make_hot_root()
    port = free_port()
    config_path = hot_config(root, port, reload_ready_timeout_s=5.0)
    try:
        result = run_service(config_path, "start")
        require(result.returncode == 0, f"start failed: {result.stderr}")
        supervisor_pid = json.loads(result.stdout)["supervisor"]["pid"]
        server_pid, stage_pid = wait_healthy(root)

        def rolled_back(seq):
            last = (state_payload(root) or {}).get("last_reload") or {}
            return last if (last.get("status") == "rolled_back"
                            and last.get("seq") == seq) else None

        def hot_ready():
            status, body = http_json(port, "/ready")
            return body if status == 200 else None

        # Phase A: candidate crashes immediately. Drive it through the `reload`
        # CLI, which must print the summary and exit non-zero.
        crash_path = write_config(root, config_for(
            root, port, binary=str(root / "broken-server.py"),
            ready_path="/ready", health_grace_s=0.1,
            reload_drain_timeout_s=5.0, reload_ready_timeout_s=5.0,
            env={"BROKEN_MODE": "crash", "PYTHONUNBUFFERED": "1"}),
            "broken-crash.json")
        # The supervisor watches config_path (service.json); point the reload at
        # the broken generation by copying it over the watched path.
        shutil.copyfile(crash_path, config_path)
        cli = run_service(config_path, "reload",
                          "--drain-timeout-s", "10", "--ready-timeout-s", "10",
                          timeout=45)
        require(cli.returncode == 1,
                f"rollback CLI must exit 1: rc={cli.returncode} "
                f"stdout={cli.stdout} stderr={cli.stderr}")
        summary = json.loads(cli.stdout)
        require(summary["reload"]["status"] == "rolled_back",
                f"CLI summary must report rolled_back: {cli.stdout}")
        require(summary["incarnation"] == 1,
                "rollback must not increment incarnation")
        require(summary["reload"].get("stages_preserved") is True,
                "rollback ledger must preserve stages")

        last = wait_for(lambda: rolled_back(1), START_TIMEOUT_S,
                        "crash candidate rollback ledger missing")
        require(last.get("rollback_ready") is True,
                f"restored previous server must pass ready: {last}")
        wait_for(hot_ready, START_TIMEOUT_S,
                 "the previous hot server did not become ready after rollback")

        stage_after = child_record(root, "omni") or {}
        require(stage_after.get("pid") == stage_pid
                and stage_after.get("restarts") == 0,
                "stage PID must be untouched by rollback")
        record = child_record(root, "server")
        require(record and record["alive"] and record["pid"] != server_pid,
                "rollback must respawn the previous server binary as a new PID")
        server_log = (root / "log" / "server.log").read_text(errors="replace")
        require("hot dummy server argv" in server_log,
                "the rolled-back hot server must write its own startup banner")

        # Phase B: candidate stays alive but answers 503; ready timeout drives
        # the same atomic rollback. Trigger via SIGHUP directly.
        broken_503 = write_config(root, config_for(
            root, port, binary=str(root / "broken-server.py"),
            ready_path="/ready", health_grace_s=0.1,
            reload_drain_timeout_s=5.0, reload_ready_timeout_s=0.6,
            env={"BROKEN_MODE": "503", "PYTHONUNBUFFERED": "1"}),
            "broken-503.json")
        shutil.copyfile(broken_503, config_path)
        os.kill(supervisor_pid, signal.SIGHUP)
        last2 = wait_for(lambda: rolled_back(2), START_TIMEOUT_S,
                         "503 candidate rollback ledger missing")
        reason = last2.get("reason", "")
        require("503" in reason or "ready" in reason,
                f"rollback reason must name the ready/503 failure: {last2}")
        wait_for(hot_ready, START_TIMEOUT_S,
                 "hot server was not restored after the 503 rollback")
        stage_after = child_record(root, "omni") or {}
        require(stage_after.get("pid") == stage_pid,
                "stage PID must survive the second rollback")
        require((state_payload(root) or {}).get("incarnation") == 1,
                "incarnation must remain 1 after rollbacks")

        stop(root, config_path)
    finally:
        best_effort_stop(config_path)
        cleanup(root)


def test_reload_cli_end_to_end():
    root = make_hot_root()
    port = free_port()
    config_path = hot_config(root, port, server_args=["--reload-tag", "cli-v1"])
    try:
        result = run_service(config_path, "start")
        require(result.returncode == 0, f"start failed: {result.stderr}")
        supervisor_pid = json.loads(result.stdout)["supervisor"]["pid"]
        server_pid, stage_pid = wait_healthy(root)

        hot_config(root, port, server_args=["--reload-tag", "cli-v2"])
        cli = run_service(config_path, "reload",
                          "--drain-timeout-s", "8", "--ready-timeout-s", "8",
                          timeout=40)
        require(cli.returncode == 0,
                f"reload CLI must exit 0: rc={cli.returncode} "
                f"stdout={cli.stdout} stderr={cli.stderr}")
        summary = json.loads(cli.stdout)
        require(summary.get("supervisor_pid") == supervisor_pid,
                f"CLI must signal the verified supervisor: {summary}")
        require(summary.get("incarnation") == 2,
                f"CLI summary incarnation must be 2: {summary}")
        last = summary.get("reload") or {}
        require(last.get("status") == "committed",
                f"CLI reload status must be committed: {last}")
        require(last.get("incarnation") == 2 and (last.get("seq") or 0) >= 1,
                f"CLI reload ledger fields wrong: {last}")
        require(last.get("stages_preserved") is True,
                "CLI summary must report stages_preserved")

        state = state_payload(root) or {}
        require(state.get("incarnation") == 2,
                "state.json incarnation must advance to 2")
        require((state.get("last_reload") or {}).get("status") == "committed",
                "state.json last_reload must be committed")
        stage_after = child_record(root, "omni") or {}
        require(stage_after.get("pid") == stage_pid,
                "the stage must survive the CLI reload")
        require((child_record(root, "server") or {}).get("pid") != server_pid,
                "the server PID must change on commit")
        server_log = (root / "log" / "server.log").read_text(errors="replace")
        require("tag=cli-v2" in server_log,
                f"CLI reload must apply the new argv: {server_log[-400:]!r}")

        stop(root, config_path)

        # The CLI fails closed with a structured error and exit 2 when no
        # verified supervisor is running.
        missing = run_service(config_path, "reload")
        require(missing.returncode == 2,
                f"reload without a supervisor must exit 2: {missing.stdout}")
        require("error" in missing.stdout,
                f"missing supervisor must print a JSON error: {missing.stdout}")
    finally:
        best_effort_stop(config_path)
        cleanup(root)


def test_reload_control_plane_api_key_resolution_and_argv():
    # The drain call must present the same key the server enforces, and a
    # config api_key must reach the server argv as --api-key.
    root = make_root()
    try:
        cfg_key = config_for(root, free_port(), api_key="cfg-secret")
        sup_key = SERVICE_MODULE.Supervisor(cfg_key)
        require(sup_key._api_key() == "cfg-secret",
                "config api_key must be used for admin calls")
        argv = sup_key.by_name["server"].argv
        require("--api-key" in argv and argv[argv.index("--api-key") + 1]
                == "cfg-secret",
                f"api_key must be forwarded as --api-key: {argv}")

        cfg_env = config_for(
            root, free_port(), env={"UMMINFER_API_KEY": "env-secret",
                                    "PYTHONUNBUFFERED": "1"})
        sup_env = SERVICE_MODULE.Supervisor(cfg_env)
        require(sup_env._api_key() == "env-secret",
                "config env UMMINFER_API_KEY must be resolved for admin calls")
        require("--api-key" not in sup_env.by_name["server"].argv,
                "env-based key stays in the child environment, not argv")

        old = os.environ.get("UMMINFER_API_KEY")
        os.environ["UMMINFER_API_KEY"] = "proc-secret"
        try:
            sup_proc = SERVICE_MODULE.Supervisor(config_for(root, free_port()))
            require(sup_proc._api_key() == "proc-secret",
                    "supervisor process UMMINFER_API_KEY must be the last fallback")
        finally:
            if old is None:
                os.environ.pop("UMMINFER_API_KEY", None)
            else:
                os.environ["UMMINFER_API_KEY"] = old

        # No key anywhere: admin calls send no Authorization header.
        sup_none = SERVICE_MODULE.Supervisor(config_for(root, free_port()))
        require(sup_none._api_key() == "", "missing key must resolve to empty")
    finally:
        cleanup(root)


def test_check_health_sends_api_key():
    # The periodic health/ready probes must carry the Bearer key; otherwise an
    # api-key-protected healthy server is counted as failed and killed.
    root = make_root()
    port = free_port()
    received = {"auth": None}

    class AuthHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def do_GET(self):
            received["auth"] = self.headers.get("Authorization", "")
            if self.path.startswith("/health"):
                if self.headers.get("Authorization") != "Bearer secret-key":
                    body = b'{"error":"unauthorized"}'
                    self.send_response(401)
                else:
                    body = json.dumps({"status": "ok", "in_flight": 0}).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            body = b"{}"
            self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", port), AuthHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        good = SERVICE_MODULE.Supervisor(config_for(root, port, api_key="secret-key"))
        good.check_health()
        require(good.health_ok is True and good.health_failures == 0,
                f"authenticated /health must pass: ok={good.health_ok} "
                f"failures={good.health_failures}")
        require(received["auth"] == "Bearer secret-key",
                f"check_health must send the Bearer key: {received['auth']!r}")

        bad = SERVICE_MODULE.Supervisor(config_for(root, port, api_key="wrong-key"))
        bad.check_health()
        require(bad.health_ok is False and bad.health_failures == 1,
                "a 401 health probe must be recorded as one failure")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
        cleanup(root)


def test_hot_reload_preflight_rejects_bad_binary_without_touching_server():
    root = make_hot_root()
    port = free_port()
    config_path = hot_config(root, port)
    try:
        result = run_service(config_path, "start")
        require(result.returncode == 0, f"start failed: {result.stderr}")
        supervisor_pid = json.loads(result.stdout)["supervisor"]["pid"]
        server_pid, stage_pid = wait_healthy(root)

        def reload_expect_rejected(config_obj, phase):
            write_config(root, config_obj, "service.json")
            cli = run_service(config_path, "reload",
                              "--drain-timeout-s", "2", "--ready-timeout-s", "2",
                              timeout=40)
            require(cli.returncode == 1,
                    f"phase {phase}: rejected reload CLI must exit 1: "
                    f"rc={cli.returncode} stdout={cli.stdout} stderr={cli.stderr}")
            summary = json.loads(cli.stdout)
            require(summary["reload"]["status"] == "rejected",
                    f"phase {phase}: CLI summary must be rejected: {cli.stdout}")
            state = state_payload(root) or {}
            last = state.get("last_reload") or {}
            require(last.get("status") == "rejected" and last.get("seq") == phase,
                    f"phase {phase}: ledger rejected seq={phase}: {last}")
            require(state.get("incarnation") == 1,
                    "a rejected reload must not advance incarnation")
            record = child_record(root, "server")
            require(record and record.get("pid") == server_pid and alive(server_pid),
                    f"phase {phase}: the original server PID must stay alive")
            stage = child_record(root, "omni")
            require(stage and stage.get("pid") == stage_pid
                    and stage.get("restarts") == 0,
                    f"phase {phase}: the stage must be untouched")
            hot = http_json(port, "/_test/state")[1]
            require(hot and hot.get("drains") == 0,
                    f"phase {phase}: pre-flight must run before any drain: {hot}")
            require(http_json(port, "/health")[0] == 200,
                    f"phase {phase}: the old server must still serve /health")

        # Phase 1: the candidate binary path does not exist.
        missing = config_for(
            root, port, binary=str(root / "does-not-exist-server"),
            ready_path="/ready", health_grace_s=0.1,
            reload_drain_timeout_s=2.0, reload_ready_timeout_s=2.0)
        reload_expect_rejected(missing, 1)

        # Phase 2: the binary exists but has no execute bit (even root's
        # os.access(X_OK) reports False for a mode without any x bit).
        noexec = root / "noexec-server.py"
        noexec.write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(0)\n")
        noexec.chmod(0o644)
        noexec_cfg = config_for(
            root, port, binary=str(noexec),
            ready_path="/ready", health_grace_s=0.1,
            reload_drain_timeout_s=2.0, reload_ready_timeout_s=2.0)
        reload_expect_rejected(noexec_cfg, 2)

        require(alive(supervisor_pid), "supervisor must survive rejected reloads")
        stop(root, config_path)
    finally:
        best_effort_stop(config_path)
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
        test_h3_unified_config_validation,
        test_h3_unified_dual_entry_argv_wiring,
        test_h3_unified_topology_omitted_kind_and_endpoint_overrides,
        test_standalone_video_entry_endpoint_override_matches_child,
        test_hopper_flagship_service_config_loads_unified,
        test_h3_dit_gpus_list_validation_and_argv,
        test_hopper_flagship_8gpu_tp4_config_loads,
        test_full_lifecycle,
        test_health_failure_restarts_server_with_backoff_counter,
        test_server_restart_preserves_running_workers,
        test_sighup_reloads_server_only_and_preserves_workers,
        test_foreign_pid_is_not_signalled,
        test_rolling_log_cap,
        test_hot_reload_drain_waits_for_inflight_then_commits,
        test_hot_reload_drain_timeout_aborts_and_keeps_server,
        test_hot_reload_broken_binary_triggers_atomic_rollback,
        test_reload_cli_end_to_end,
        test_reload_control_plane_api_key_resolution_and_argv,
        test_check_health_sends_api_key,
        test_hot_reload_preflight_rejects_bad_binary_without_touching_server,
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
