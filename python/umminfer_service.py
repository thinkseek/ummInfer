#!/usr/bin/env python3
"""Resident supervisor for ummInfer servers and their native model stages.

The configuration owns the C++ server plus each listed `native_stages` entry.
There is no Python worker or SGLang URL on the serving path. It records each
child's PID and kernel start time, restarts a dead or unhealthy child with
bounded backoff, keeps at most 64 KiB of each log, and refuses to signal a PID
whose start time no longer matches the recorded one.

It uses only the Python standard library and detaches from the controlling
terminal, so it survives the SSH session that started it.
"""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

LOG_CAP = 64 * 1024
POLL_S = 0.2
FORBIDDEN_HOSTS = {"0.0.0.0", "::", "[::]"}


def process_starttime(pid):
    """Return a stable start-time identity for a PID, or None.

    Linux reads field 22 of /proc/<pid>/stat. Other systems use the process
    start timestamp from ps. Both values change if the PID is reused.
    """
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            data = handle.read()
    except OSError:
        data = None
    if data is not None:
        end = data.rfind(b")")
        if end < 0:
            return None
        fields = data[end + 2:].split()
        if len(fields) < 20:
            return None
        return f"proc:{fields[19].decode()}"
    try:
        result = subprocess.run(["ps", "-o", "lstart=", "-p", str(pid)],
                                capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    value = result.stdout.strip()
    return f"ps:{value}" if value else None


def pid_alive(pid, starttime=None):
    if pid is None or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    now = process_starttime(pid)
    if now is None:
        return False
    try:
        with open(f"/proc/{pid}/stat", "rb") as handle:
            data = handle.read()
        if data[data.rfind(b")") + 2:].split()[0] == b"Z":
            return False
    except OSError:
        pass
    return starttime is None or now == starttime


def write_json(path, payload):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def tail_bytes(path, cap=LOG_CAP):
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - cap))
            return handle.read()
    except OSError:
        return b""


class CappedLog:
    """Write a child's merged output, keeping only the last `cap` bytes."""

    def __init__(self, path, cap=LOG_CAP):
        self.path = Path(path)
        self.cap = cap
        self.bytes = bytearray()
        self.lock = threading.Lock()
        self.thread = None

    def attach(self, process):
        self.thread = threading.Thread(
            target=self._drain, args=(process,), daemon=True)
        self.thread.start()

    def _drain(self, process):
        fd = process.stdout.fileno()
        while True:
            try:
                data = os.read(fd, 4096)
            except OSError:
                break
            if not data:
                break
            with self.lock:
                self.bytes.extend(data)
                if len(self.bytes) > self.cap:
                    del self.bytes[:len(self.bytes) - self.cap]
                self._flush()

    def _flush(self):
        tmp = Path(str(self.path) + ".tmp")
        tmp.write_bytes(bytes(self.bytes))
        os.replace(tmp, self.path)

    def text(self, limit=None):
        limit = self.cap if limit is None else limit
        with self.lock:
            return bytes(self.bytes[-limit:]).decode("utf-8", "replace")


class Child:
    def __init__(self, name, argv, cwd=None, depends_on=None):
        self.name = name
        self.argv = argv
        self.cwd = cwd
        self.depends_on = depends_on
        self.process = None
        self.pid = None
        self.starttime = None
        self.started_at = None
        self.started_mono = 0.0
        self.failures = 0
        self.restarts = 0
        self.next_start = 0.0
        self.log = None

    def alive(self):
        return pid_alive(self.pid, self.starttime)


class Supervisor:
    def __init__(self, config, config_path=None):
        self.config = config
        self.config_path = Path(config_path).resolve() if config_path is not None else None
        self.run_dir = Path(config["run_dir"])
        self.log_dir = Path(config["log_dir"])
        self.state_path = self.run_dir / "state.json"
        self.pid_path = self.run_dir / "supervisor.pid"
        self.stop_requested = False
        self.reload_requested = False
        self.log_cap = int(config.get("log_cap_bytes", LOG_CAP))
        self.health_ok = None
        self.ready_ok = None
        self.health_failures = 0
        self.ready_failures = 0
        self.health_checked_mono = 0.0
        self.health_checked_at = None
        self.in_flight = None
        self.children = self._build_children()
        self.by_name = {child.name: child for child in self.children}

    def _control_endpoints(self, cfg=None):
        """Completion/abort endpoints shared by the server and every stage.

        Defaults stay on the per-config IPC directory. A deployment with a
        stage in a separate container sharing only a network namespace sets
        ``completion_endpoint``/``abort_endpoint`` to loopback TCP; all local
        children then use the same TCP endpoints.
        """
        cfg = self.config if cfg is None else cfg
        ipc = cfg["ipc_dir"]
        return (
            cfg.get("completion_endpoint") or f"ipc://{ipc}/done",
            cfg.get("abort_endpoint") or f"ipc://{ipc}/abort",
        )

    def _build_server_argv(self, cfg=None):
        cfg = self.config if cfg is None else cfg
        ipc = cfg["ipc_dir"]
        # The VLM leg is whichever started stage the config names, so the
        # deployment can run omni or qwen38 on the same server binary.
        vlm = cfg.get("vlm_stage", "omni")
        started_by_kind = {
            stage.get("kind", stage["name"]): stage["name"]
            for stage in cfg["native_stages"]
        }
        image_entry = cfg.get(
            "image_stage",
            "image"
            if any(s["name"] == "image" for s in cfg["native_stages"])
            else started_by_kind.get(
                "flux2", started_by_kind.get("h3_image", "image")),
        )
        completion_ep, abort_ep = self._control_endpoints(cfg)
        image_entry_endpoint = cfg.get(
            "image_entry_endpoint") or f"ipc://{ipc}/{image_entry}"
        # The VLM entry endpoint defaults to the per-stage IPC path; a
        # cross-container TCP VLM leg overrides it exactly like the image leg.
        vlm_entry_endpoint = cfg.get(
            "vlm_entry_endpoint") or f"ipc://{ipc}/{vlm}"
        server_argv = [
            cfg["binary"], "serve",
            "--host", cfg["host"], "--port", str(cfg["port"]),
            "--model", cfg["model"],
            "--entry", "asr", "--entry-endpoint", f"ipc://{ipc}/asr",
            "--vlm-entry", vlm, "--vlm-entry-endpoint", vlm_entry_endpoint,
            "--image-entry", image_entry,
            "--image-entry-endpoint", image_entry_endpoint,
            "--tts-entry", "tts", "--tts-entry-endpoint", f"ipc://{ipc}/tts",
            "--completion", completion_ep,
            "--abort", abort_ep,
        ]
        if cfg.get("ws_port") is not None:
            server_argv += ["--realtime-port", str(cfg["ws_port"])]
        if "video" in started_by_kind:
            video_entry = started_by_kind["video"]
            server_argv += [
                "--video-entry", video_entry,
                "--video-entry-endpoint", f"ipc://{ipc}/{video_entry}",
            ]
        return server_argv + list(cfg.get("server_args", []))

    def _build_children(self):
        cfg = self.config
        ipc = cfg["ipc_dir"]
        completion_ep, abort_ep = self._control_endpoints(cfg)
        children = [Child("server", self._build_server_argv(cfg))]
        binary_dir = cfg["stage_binary_dir"]
        for stage in cfg["native_stages"]:
            name = stage["name"]
            kind = stage.get("kind", name)
            launcher = stage.get("launcher")
            recv_ep = stage.get("recv_endpoint") or f"ipc://{ipc}/{name}"
            if launcher:
                argv = [
                    str(stage.get("python", sys.executable)),
                    str(launcher),
                    "--name", name,
                    "--model", stage["model"], "--gpu", str(stage["gpu"]),
                    "--recv", recv_ep,
                    "--coordinator", completion_ep,
                    "--abort", abort_ep,
                ]
            else:
                argv = [
                    str(Path(binary_dir) / f"umm-native-stage-{kind}"),
                    "--kind", kind, "--name", name,
                    "--model", stage["model"], "--gpu", str(stage["gpu"]),
                    "--recv-endpoint", recv_ep,
                    "--coordinator-endpoint", completion_ep,
                    "--abort-endpoint", abort_ep,
                ]
                if stage.get("image_backend"):
                    argv += ["--image-backend", str(stage["image_backend"])]
            argv += list(stage.get("args", []))
            children.append(Child(name, argv, depends_on="server"))
        return children

    def log(self, message):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} supervisor {message}\n"
        path = self.log_dir / "supervisor.log"
        data = tail_bytes(path, self.log_cap) + line.encode()
        if len(data) > self.log_cap:
            data = data[-self.log_cap:]
        tmp = Path(str(path) + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)

    def spawn(self, child):
        child.log = CappedLog(self.log_dir / f"{child.name}.log", self.log_cap)
        env = dict(os.environ)
        env.update(self.config.get("env", {}))
        try:
            child.process = subprocess.Popen(
                child.argv, cwd=child.cwd, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True, env=env)
        except OSError as error:
            child.process = None
            child.pid = None
            child.starttime = None
            child.failures += 1
            child.next_start = time.monotonic() + self.backoff(child)
            self.log(f"{child.name} spawn failed: {error}")
            return False
        child.pid = child.process.pid
        child.starttime = process_starttime(child.pid)
        child.started_at = time.time()
        child.started_mono = time.monotonic()
        child.log.attach(child.process)
        self.log(f"{child.name} started pid={child.pid} "
                 f"starttime={child.starttime} argv={child.argv}")
        return True

    def backoff(self, child):
        schedule = self.config.get("backoff_s", [1, 2, 4, 8, 15, 30])
        index = min(max(child.failures - 1, 0), len(schedule) - 1)
        return schedule[index]

    def terminate(self, child, grace=None):
        """Stop one owned child. Signals only a matching PID/start-time pair."""
        if not child.alive():
            return
        grace = self.config.get("stop_grace_s", 10) if grace is None else grace
        pid = child.pid
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except PermissionError as error:
            self.log(f"{child.name} SIGTERM denied: {error}")
            return
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if child.process is not None:
                if child.process.poll() is not None:
                    break
            if not pid_alive(pid, child.starttime):
                break
            time.sleep(0.1)
        if pid_alive(pid, child.starttime):
            try:
                os.kill(pid, signal.SIGKILL)
                self.log(f"{child.name} SIGKILL pid={pid}")
            except ProcessLookupError:
                pass
        if child.process is not None:
            try:
                child.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        child.process = None
        child.pid = None
        child.starttime = None

    def restart_workers(self, reason, force=False):
        # Stages now re-announce stage_ready periodically, so a restarted
        # gateway re-registers them without a stage restart. Reloading 120+ GiB
        # of GPU weights is the expensive path, so it is opt-in and forced only
        # when /ready proves re-registration did not happen.
        if not (force or self.config.get("restart_workers_on_server_restart", False)):
            self.log(f"stages preserved because server {reason}; "
                     "they re-register by heartbeat")
            return
        for child in self.children:
            if child.name == "server":
                continue
            self.terminate(child)
            child.failures = 0
            child.next_start = 0.0
        self.log(f"stages restarted because server {reason}")

    def check_health(self):
        url = (f"http://{self.config['host']}:{self.config['port']}"
               f"{self.config.get('health_path', '/health')}")
        status = None
        in_flight = None
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                status = response.status
                body = json.loads(response.read().decode("utf-8", "replace"))
                in_flight = body.get("in_flight")
        except (urllib.error.URLError, OSError, ValueError):
            status = None
        self.health_checked_mono = time.monotonic()
        self.health_checked_at = time.time()
        if status == 200:
            self.health_ok = True
            self.health_failures = 0
            self.in_flight = in_flight
            ready_path = self.config.get("ready_path")
            if ready_path:
                server = self.by_name["server"]
                ready_grace = self.config.get("ready_grace_s", 180)
                if server.started_at and time.time() - server.started_at >= ready_grace:
                    ready_url = (f"http://{self.config['host']}:{self.config['port']}"
                                 f"{ready_path}")
                    ready_status = None
                    try:
                        with urllib.request.urlopen(ready_url, timeout=2) as resp:
                            ready_status = resp.status
                    except urllib.error.HTTPError as err:
                        ready_status = err.code
                    except (urllib.error.URLError, OSError):
                        ready_status = None
                    if ready_status == 200:
                        self.ready_ok = True
                        self.ready_failures = 0
                    else:
                        self.ready_ok = False
                        self.ready_failures += 1
                        self.log(f"ready check failed ({self.ready_failures}) "
                                 f"status={ready_status} url={ready_url}")
                        if self.ready_failures >= self.config.get("ready_failures", 5):
                            self.ready_failures = 0
                            self.log("ready threshold reached, restarting stages")
                            self.restart_workers("remained unready past grace",
                                                 force=True)
            return
        self.health_ok = False
        self.health_failures += 1
        self.log(f"health check failed ({self.health_failures}) "
                 f"status={status} url={url}")
        if self.health_failures >= self.config.get("health_failures", 3):
            server = self.by_name["server"]
            self.health_failures = 0
            self.health_ok = False
            self.log("health threshold reached, restarting server")
            self.terminate(server)
            server.failures += 1
            server.next_start = time.monotonic() + self.backoff(server)
            self.restart_workers("restarted after failed health check")

    def state(self, stopped=False):
        now = time.time()
        children = []
        for child in self.children:
            alive = child.alive()
            children.append({
                "name": child.name,
                "pid": child.pid,
                "starttime": child.starttime,
                "alive": alive,
                "restarts": child.restarts,
                "uptime_s": round(now - child.started_at, 1)
                if alive and child.started_at else None,
                "log": str(self.log_dir / f"{child.name}.log"),
                "log_bytes": (self.log_dir / f"{child.name}.log").stat().st_size
                if (self.log_dir / f"{child.name}.log").exists() else 0,
            })
        payload = {
            "service": self.config.get("name", "umminfer"),
            "stopped": stopped,
            "supervisor": {
                "pid": os.getpid(),
                "starttime": process_starttime(os.getpid()),
            },
            "address": f"{self.config['host']}:{self.config['port']}",
            "ipc_dir": self.config["ipc_dir"],
            "health": {
                "ok": self.health_ok,
                "checked_at": self.health_checked_at,
                "age_s": round(time.monotonic() - self.health_checked_mono, 1)
                if self.health_checked_at else None,
                "in_flight": self.in_flight,
            },
            "children": children,
        }
        if self.config.get("ws_port") is not None:
            payload["ws_address"] = f"{self.config['host']}:{self.config['ws_port']}"
        return payload

    def save_state(self, stopped=False):
        write_json(self.state_path, self.state(stopped))

    def _handle_reload(self, server):
        if self.config_path is None:
            self.log("SIGHUP reload requested without config_path; ignoring")
            return
        try:
            new_config = load_config(self.config_path)
            new_server_argv = self._build_server_argv(new_config)
        except (SystemExit, OSError, ValueError, KeyError, TypeError) as error:
            self.log(f"SIGHUP reload ignored due to invalid config "
                     f"{self.config_path}: {error}")
            return
        self.config = new_config
        self.log_cap = int(new_config.get("log_cap_bytes", LOG_CAP))
        server.argv = new_server_argv
        self.log(f"SIGHUP reload applied from {self.config_path}; "
                 "restarting server only while preserving stages")
        self.terminate(server)
        server.restarts += 1
        server.failures = 0
        server.next_start = 0.0
        self.health_ok = None
        self.health_failures = 0
        self.ready_ok = None
        self.ready_failures = 0

    def run(self):
        os.makedirs(self.run_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
        ipc_existed = os.path.exists(self.config["ipc_dir"])
        os.makedirs(self.config["ipc_dir"], mode=0o700, exist_ok=True)
        if not ipc_existed:
            try:
                os.chmod(self.config["ipc_dir"], 0o700)
            except OSError:
                pass
        self.pid_path.write_text(json.dumps({
            "pid": os.getpid(),
            "starttime": process_starttime(os.getpid()),
        }) + "\n")
        self.log(f"supervisor pid={os.getpid()} config={json.dumps(self.config, sort_keys=True)}")

        def request_stop(signum, frame):
            self.stop_requested = True

        def request_reload(signum, frame):
            self.reload_requested = True

        signal.signal(signal.SIGTERM, request_stop)
        signal.signal(signal.SIGINT, request_stop)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, request_reload)

        server = self.by_name["server"]
        try:
            while not self.stop_requested:
                if self.reload_requested:
                    self.reload_requested = False
                    self._handle_reload(server)
                now = time.monotonic()
                for child in self.children:
                    if child.process is not None and child.process.poll() is not None:
                        code = child.process.returncode
                        child.process = None
                        child.pid = None
                        child.starttime = None
                        child.failures += 1
                        child.restarts += 1
                        child.next_start = now + self.backoff(child)
                        self.log(f"{child.name} exited code={code} "
                                 f"failures={child.failures} "
                                 f"restart_in={child.next_start - now:.1f}s")
                        if child.name == "server":
                            self.health_ok = None
                            self.restart_workers("exited")
                    if child.process is None and now >= child.next_start:
                        if child.depends_on == "server" and not (
                                server.alive() and self.health_ok is True):
                            continue
                        self.spawn(child)
                    if (child.process is not None and child.started_mono
                            and now - child.started_mono
                            >= self.config.get("stable_s", 30)):
                        child.failures = 0
                interval = self.config.get("health_interval_s", 2)
                grace = self.config.get("health_grace_s", 10)
                starting = (server.started_at is None
                            or time.time() - server.started_at < grace)
                if time.monotonic() - self.health_checked_mono >= interval:
                    if server.alive() and not starting:
                        self.check_health()
                self.save_state()
                time.sleep(POLL_S)
        finally:
            for child in self.children:
                self.terminate(child)
            self.save_state(stopped=True)
            self.log("supervisor stopped, no owned child remains")
            try:
                self.pid_path.unlink()
            except OSError:
                pass


STAGE_KINDS = ("asr", "omni", "qwen38", "tts", "image", "flux2", "h3_image",
               "video", "inkling2")

# Kinds that exist only as Python launcher stages: there is no
# umm-native-stage-<kind> binary for them. A stage of one of these kinds must
# name a launcher. ("video" is excluded because the native video stage exists.)
LAUNCHER_ONLY_KINDS = ("flux2", "h3_image", "inkling2")


def validate_zmp_endpoint(value, where):
    """Accept only the IPC/TCP ZeroMQ endpoint shapes the supervisor wires."""
    if not isinstance(value, str) or not value.strip():
        raise SystemExit(f"{where} must be a nonempty endpoint string")
    value = value.strip()
    if value.startswith("ipc://"):
        if len(value) <= len("ipc://") or not value[len("ipc://"):].startswith("/"):
            raise SystemExit(f"{where} IPC endpoint must be ipc:///absolute/path")
    elif value.startswith("tcp://"):
        rest = value[len("tcp://"):]
        if not rest or ":" not in rest:
            raise SystemExit(f"{where} TCP endpoint must be tcp://host:port")
        host, port = rest.rsplit(":", 1)
        if (not host or host in FORBIDDEN_HOSTS or host in ("*", "0.0.0.0")
                or not port.isascii() or not port.isdigit()
                or not (1 <= int(port) <= 65535)):
            raise SystemExit(
                f"{where} TCP endpoint must use a concrete host and port 1..65535")
    else:
        raise SystemExit(f"{where} endpoint must use ipc:// or tcp://")
    return value


def validate_stage(stage, where):
    if not isinstance(stage, dict):
        raise SystemExit(f"{where} must be an object")
    for key in ("name", "model", "gpu"):
        if key not in stage:
            raise SystemExit(f"{where} is missing {key}")
    name = stage["name"]
    if not isinstance(name, str) or not name:
        raise SystemExit(f"{where} name must be a nonempty string")
    kind = stage.get("kind", name)
    if kind not in STAGE_KINDS:
        raise SystemExit(f"{where} {name} has unknown kind '{kind}'")
    if kind in LAUNCHER_ONLY_KINDS and not stage.get("launcher"):
        raise SystemExit(
            f"{where} {name} has kind '{kind}' which is launcher-only; "
            "set 'launcher' to the Python stage script")
    if not isinstance(stage["model"], str) or not stage["model"]:
        raise SystemExit(f"{where} {name} model must be a nonempty string")
    gpu = stage["gpu"]
    if not isinstance(gpu, int) or isinstance(gpu, bool) or gpu < 0:
        raise SystemExit(f"{where} {name} gpu must be a non-negative integer")
    if not isinstance(stage.get("args", []), list):
        raise SystemExit(f"{where} {name} args must be an array")
    if not all(isinstance(arg, str) for arg in stage.get("args", [])):
        raise SystemExit(f"{where} {name} args must contain only strings")
    for opt_key in ("launcher", "python"):
        if opt_key in stage and (not isinstance(stage[opt_key], str)
                                 or not stage[opt_key]):
            raise SystemExit(
                f"{where} {name} {opt_key} must be a nonempty string")
    if "recv_endpoint" in stage:
        stage["recv_endpoint"] = validate_zmp_endpoint(
            stage["recv_endpoint"], f"{where} {name} recv_endpoint")


def load_config(path):
    config = read_json(path)
    if config is None:
        raise SystemExit(f"cannot read config: {path}")
    host = config.get("host", "")
    if not isinstance(host, str) or not host.strip():
        raise SystemExit(
            "refusing to bind empty host: use the container private address "
            "or loopback")
    host = host.strip()
    if host in FORBIDDEN_HOSTS:
        raise SystemExit(
            f"refusing to bind {host}: use the container private address "
            "or loopback")
    for endpoint_key in ("completion_endpoint", "abort_endpoint",
                         "image_entry_endpoint", "vlm_entry_endpoint"):
        if endpoint_key in config:
            config[endpoint_key] = validate_zmp_endpoint(
                config[endpoint_key], f"config {endpoint_key}")
    ws_port = config.get("ws_port")
    if ws_port is not None:
        if (not isinstance(ws_port, int) or isinstance(ws_port, bool)
                or not (1 <= ws_port <= 65535)):
            raise SystemExit("ws_port must be an integer in 1..65535")
        if ws_port == config.get("port"):
            raise SystemExit(
                f"ws_port ({ws_port}) must not equal port ({config.get('port')})")
    for key in ("run_dir", "log_dir", "ipc_dir", "binary", "model"):
        if key not in config:
            raise SystemExit(f"config is missing {key}")
    if "stage_binary_dir" not in config:
        raise SystemExit("config is missing stage_binary_dir")
    if not isinstance(config.get("native_stages"), list) or not config["native_stages"]:
        raise SystemExit("native_stages must be a nonempty array")
    names = set()
    kinds = {}
    for stage in config["native_stages"]:
        validate_stage(stage, "native stage")
        if stage["name"] in names:
            raise SystemExit(f"duplicate native stage name: {stage['name']}")
        names.add(stage["name"])
        kinds[stage["name"]] = stage.get("kind", stage["name"])

    # Configured-but-not-started stages. They are validated the same way so an
    # entry can be re-enabled by moving it into native_stages.
    optional = config.get("optional_stages", [])
    if not isinstance(optional, list):
        raise SystemExit("optional_stages must be an array")
    for stage in optional:
        validate_stage(stage, "optional stage")
        if stage["name"] in names:
            raise SystemExit(
                f"stage {stage['name']} is both started and optional")

    # The server needs exactly one VLM entry, and it must be a started stage
    # that implements the text/image VLM contract. ``inkling2`` is the optional
    # external Python VLM stage (python/umminfer_inkling2_stage.py) speaking
    # the same ZeroMQ/MessagePack protocol; the shipped default stays qwen38.
    vlm = config.get("vlm_stage", "omni")
    if not isinstance(vlm, str) or vlm not in names:
        raise SystemExit(f"vlm_stage '{vlm}' must name a started native stage")
    if kinds[vlm] not in ("omni", "qwen38", "inkling2"):
        raise SystemExit(f"vlm_stage '{vlm}' kind '{kinds[vlm]}' is not a VLM stage")
    return config


def read_state(config):
    return read_json(Path(config["run_dir"]) / "state.json")


def supervisor_identity(config):
    pidfile = Path(config["run_dir"]) / "supervisor.pid"
    record = read_json(pidfile)
    if not record:
        return None
    if pid_alive(record.get("pid"), record.get("starttime")):
        return record
    return None


def cmd_start(config, config_path=None):
    if supervisor_identity(config):
        print(json.dumps({"error": "already running",
                          "pidfile": str(Path(config["run_dir"])
                                          / "supervisor.pid")}))
        return 1
    run_dir = Path(config["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    pid_path = run_dir / "supervisor.pid"
    try:
        pid_path.unlink()
    except OSError:
        pass
    pid = os.fork()
    if pid > 0:
        os.waitpid(pid, 0)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            record = supervisor_identity(config)
            if record:
                print(json.dumps({"started": True, "supervisor": record}))
                return 0
            time.sleep(0.1)
        print(json.dumps({"error": "supervisor did not write a pid file"}))
        return 1
    os.setsid()
    if os.fork() > 0:
        os._exit(0)
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    supervisor = Supervisor(config, config_path=config_path)
    try:
        supervisor.run()
    finally:
        os._exit(0)


def cmd_stop(config):
    state = read_state(config) or {}
    identity = supervisor_identity(config)
    stopped = []
    if identity:
        try:
            os.kill(identity["pid"], signal.SIGTERM)
        except ProcessLookupError:
            identity = None
    if identity:
        grace = config.get("stop_grace_s", 10)
        deadline = time.monotonic() + grace + 10
        while time.monotonic() < deadline:
            if not pid_alive(identity["pid"], identity["starttime"]):
                break
            time.sleep(0.1)
        if pid_alive(identity["pid"], identity["starttime"]):
            os.kill(identity["pid"], signal.SIGKILL)
            stopped.append({"pid": identity["pid"], "signal": "SIGKILL"})
        else:
            stopped.append({"pid": identity["pid"], "signal": "SIGTERM"})
    # A supervisor that died without cleanup leaves children behind. Signal
    # only PIDs whose recorded start time still matches.
    for child in state.get("children", []):
        pid = child.get("pid")
        starttime = child.get("starttime")
        if pid_alive(pid, starttime):
            os.kill(pid, signal.SIGTERM)
            grace = config.get("stop_grace_s", 10)
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline and pid_alive(pid, starttime):
                time.sleep(0.1)
            if pid_alive(pid, starttime):
                os.kill(pid, signal.SIGKILL)
            stopped.append({"name": child.get("name"), "pid": pid})
    pid_path = Path(config["run_dir"]) / "supervisor.pid"
    try:
        pid_path.unlink()
    except OSError:
        pass
    print(json.dumps({"stopped": stopped, "supervisor_was_running": bool(identity)}))
    return 0


def cmd_status(config):
    identity = supervisor_identity(config)
    state = read_state(config) or {}
    payload = {
        "running": bool(identity),
        "supervisor": identity,
        "state": state,
        "pidfile": str(Path(config["run_dir"]) / "supervisor.pid"),
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if identity else 1


def cmd_logs(config, name, size):
    cap = int(config.get("log_cap_bytes", LOG_CAP))
    size = min(max(size, 1), cap)
    path = Path(config["log_dir"]) / f"{name}.log"
    sys.stdout.write(tail_bytes(path, size).decode("utf-8", "replace"))
    return 0 if path.exists() else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("start")
    commands.add_parser("stop")
    commands.add_parser("status")
    logs = commands.add_parser("logs")
    logs.add_argument("--name", default="supervisor")
    logs.add_argument("--bytes", type=int, default=LOG_CAP)
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "start":
        return cmd_start(config, config_path=args.config)
    if args.command == "stop":
        return cmd_stop(config)
    if args.command == "status":
        return cmd_status(config)
    return cmd_logs(config, args.name, args.bytes)


if __name__ == "__main__":
    sys.exit(main())
