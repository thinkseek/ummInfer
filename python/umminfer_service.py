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
        # P1 hot-reload ledger. incarnation increments only after a committed
        # server swap; reload_seq numbers every transaction (including
        # aborted/rejected ones) so the `reload` CLI can wait for the exact
        # transaction it signalled. Seed both from the previous state.json so
        # the ledger stays monotonic across a supervisor restart.
        prior_state = read_json(self.state_path) or {}
        try:
            self.incarnation = max(1, int(prior_state.get("incarnation") or 1))
        except (TypeError, ValueError):
            self.incarnation = 1
        try:
            self.reload_seq = max(
                0, int((prior_state.get("last_reload") or {}).get("seq", 0) or 0))
        except (TypeError, ValueError):
            self.reload_seq = 0
        self.last_reload = None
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
        # A co-resident h3-unified stage owns both the image and video entries
        # under its configured leg names (defaults "image"/"video"). The kind
        # defaults to the stage name, so a stage named "h3-unified" needs no kind.
        unified = next(
            (stage for stage in cfg["native_stages"]
             if stage.get("kind", stage["name"]) == "h3-unified"),
            None)
        if unified is not None:
            image_entry = unified.get("image_name", "image")
        elif cfg.get("image_stage"):
            image_entry = cfg["image_stage"]
        elif any(s["name"] == "image" for s in cfg["native_stages"]):
            image_entry = "image"
        else:
            image_entry = (started_by_kind.get("flux2")
                           or started_by_kind.get("h3_image")
                           or started_by_kind.get("h3-image")
                           or "image")
        completion_ep, abort_ep = self._control_endpoints(cfg)
        if unified is not None:
            # The child binds the same endpoint; precedence: global
            # image_entry_endpoint (cross-container recipe), then a per-leg
            # override on the stage, then the local IPC default.
            image_entry_endpoint = (
                cfg.get("image_entry_endpoint")
                or unified.get("image_recv_endpoint")
                or f"ipc://{ipc}/{image_entry}")
        else:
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
        # A configured key is forwarded to the server so the same boundary
        # protects /admin/*; the drain calls below present the same key.
        if cfg.get("api_key"):
            server_argv += ["--api-key", str(cfg["api_key"])]
        if cfg.get("ws_port") is not None:
            server_argv += ["--realtime-port", str(cfg["ws_port"])]
        if unified is not None:
            video_entry = unified.get("video_name", "video")
            video_entry_endpoint = (
                cfg.get("video_entry_endpoint")
                or unified.get("video_recv_endpoint")
                or f"ipc://{ipc}/{video_entry}")
            server_argv += [
                "--video-entry", video_entry,
                "--video-entry-endpoint", video_entry_endpoint,
            ]
        else:
            video_kind = next((k for k in ("video", "h3-video")
                               if k in started_by_kind), None)
            if video_kind is not None:
                video_entry = started_by_kind[video_kind]
                video_stage = next(
                    (s for s in cfg["native_stages"]
                     if s["name"] == video_entry), None)
                # Match the child's --recv-endpoint resolution in
                # _build_children so a cross-container override cannot split
                # the server entry endpoint from the bound stage socket.
                video_entry_endpoint = (
                    cfg.get("video_entry_endpoint")
                    or (video_stage or {}).get("recv_endpoint")
                    or f"ipc://{ipc}/{video_entry}")
                server_argv += [
                    "--video-entry", video_entry,
                    "--video-entry-endpoint", video_entry_endpoint,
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
            if kind == "h3-unified":
                # One process, two Stage legs sharing one Qwen3VL encoder.
                image_name = stage.get("image_name", "image")
                video_name = stage.get("video_name", "video")
                # Keep these identical to _build_server_argv's entry endpoints.
                image_recv = (
                    cfg.get("image_entry_endpoint")
                    or stage.get("image_recv_endpoint")
                    or f"ipc://{ipc}/{image_name}")
                video_recv = (
                    cfg.get("video_entry_endpoint")
                    or stage.get("video_recv_endpoint")
                    or f"ipc://{ipc}/{video_name}")
                unified_argv = [
                    str(Path(binary_dir) / "umm-native-stage-h3-unified"),
                    "--kind", "h3-unified",
                    "--image-model", stage["image_model"],
                    "--video-model", stage["video_model"],
                    "--image-name", image_name,
                    "--video-name", video_name,
                    "--image-recv-endpoint", image_recv,
                    "--video-recv-endpoint", video_recv,
                    "--coordinator-endpoint", completion_ep,
                    "--abort-endpoint", abort_ep,
                    "--text-gpu", str(stage["text_gpu"]),
                    "--image-gpu", str(stage["image_gpu"]),
                    "--video-gpu", str(stage["video_gpu"]),
                ]
                if "image_dit_gpu2" in stage:
                    unified_argv += [
                        "--image-dit-gpu2", str(stage["image_dit_gpu2"])]
                if "video_dit_gpu2" in stage:
                    unified_argv += [
                        "--video-dit-gpu2", str(stage["video_dit_gpu2"])]
                if stage.get("image_dit_gpus"):
                    unified_argv += [
                        "--image-dit-gpus", _gpu_list_csv(stage["image_dit_gpus"])]
                if stage.get("video_dit_gpus"):
                    unified_argv += [
                        "--video-dit-gpus", _gpu_list_csv(stage["video_dit_gpus"])]
                unified_argv += list(stage.get("args", []))
                children.append(Child(name, unified_argv, depends_on="server"))
                continue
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
                if stage.get("dit_gpus"):
                    argv += ["--dit-gpus", _gpu_list_csv(stage["dit_gpus"])]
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
        try:
            env.update(self.config.get("env", {}))
            child.process = subprocess.Popen(
                child.argv, cwd=child.cwd, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                start_new_session=True, env=env)
        except (OSError, TypeError, ValueError) as error:
            # A malformed config (non-string argv/env values) or a missing
            # binary must return False and back off, never escape into the
            # run loop and tear down the preserved stage children.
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
        health_path = self.config.get('health_path', '/health')
        # _http_json carries the same Bearer key as the reload control calls;
        # without it an api-key-protected server answers 401 on every probe
        # and the threshold logic would kill a healthy server.
        status, body = self._http_json("GET", health_path, timeout=2)
        in_flight = body.get("in_flight") if isinstance(body, dict) else None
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
                    ready_status, _ = self._http_json("GET", ready_path, timeout=2)
                    if ready_status == 200:
                        self.ready_ok = True
                        self.ready_failures = 0
                    else:
                        self.ready_ok = False
                        self.ready_failures += 1
                        self.log(f"ready check failed ({self.ready_failures}) "
                                 f"status={ready_status} path={ready_path}")
                        if self.ready_failures >= self.config.get("ready_failures", 5):
                            self.ready_failures = 0
                            self.log("ready threshold reached, restarting stages")
                            self.restart_workers("remained unready past grace",
                                                 force=True)
            return
        self.health_ok = False
        self.health_failures += 1
        self.log(f"health check failed ({self.health_failures}) "
                 f"status={status} path={health_path}")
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
            "incarnation": self.incarnation,
            "last_reload": self.last_reload,
        }
        if self.config.get("ws_port") is not None:
            payload["ws_address"] = f"{self.config['host']}:{self.config['ws_port']}"
        return payload

    def save_state(self, stopped=False):
        write_json(self.state_path, self.state(stopped))

    def _api_key(self):
        """Resolve the server API key the same way the child sees it.

        Order: explicit config ``api_key``, then ``env.UMMINFER_API_KEY``
        (the env block spawn() passes to the server child), then the
        supervisor process environment, then a ``--api-key`` token in
        ``server_args`` (both ``--api-key K`` and ``--api-key=K`` forms).
        """
        env = self.config.get("env") or {}
        if not isinstance(env, dict):
            env = {}
        key = (self.config.get("api_key")
               or env.get("UMMINFER_API_KEY")
               or os.environ.get("UMMINFER_API_KEY")
               or "")
        if key:
            return str(key)
        server_args = self.config.get("server_args") or []
        if isinstance(server_args, list):
            for index, arg in enumerate(server_args):
                if not isinstance(arg, str):
                    continue
                if arg.startswith("--api-key="):
                    return arg.split("=", 1)[1]
                if arg == "--api-key" and index + 1 < len(server_args):
                    return str(server_args[index + 1])
        return ""

    def _http_json(self, method, path, timeout=2.0):
        """Call a loopback server control endpoint.

        Returns ``(status, body)`` where body is the parsed JSON when possible.
        Transport failures return ``(None, None)``; HTTP error statuses are
        returned with their code so callers can distinguish "endpoint absent"
        (404/405/501) from a successful drain acknowledgement.
        """
        url = f"http://{self.config['host']}:{self.config['port']}{path}"
        request = urllib.request.Request(url, method=method)
        key = self._api_key()
        if key:
            request.add_header("Authorization", "Bearer " + key)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8", "replace")
                return response.status, json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as error:
            try:
                body = json.loads(error.read().decode("utf-8", "replace"))
            except (ValueError, OSError):
                body = None
            return error.code, body
        except (urllib.error.URLError, OSError, ValueError):
            return None, None

    def _health_in_flight(self):
        status, body = self._http_json("GET",
                                       self.config.get("health_path", "/health"))
        if status == 200 and isinstance(body, dict):
            return body.get("in_flight")
        return None

    def _wait_server_ready(self, server, timeout_s):
        """Poll the configured ready path, else /health.

        Returns ``(True, "")`` on 200, otherwise ``(False, reason)``. An early
        child exit is detected immediately instead of waiting out the budget.
        """
        path = self.config.get("ready_path") or "/health"
        if not path.startswith("/"):
            path = "/" + path
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        last_status = None
        while time.monotonic() < deadline:
            if self.stop_requested:
                return False, "supervisor is stopping"
            if server.process is not None and server.process.poll() is not None:
                return False, (f"server exited early with code "
                               f"{server.process.returncode}")
            status, _ = self._http_json("GET", path, timeout=1.0)
            last_status = status
            if status == 200:
                return True, ""
            time.sleep(0.05)
        return False, (f"server did not answer {path} 200 within "
                       f"{float(timeout_s):.1f}s (last status={last_status})")

    def _wait_drain_settled(self, timeout_s):
        """Wait until /health reports in_flight == 0 twice in a row.

        Two consecutive zero samples 50 ms apart close the check-then-count
        admission race: a request that crossed the drain gate just before the
        flag was set has already incremented the server-side gate ticket or
        one of the work counters, so the first zero can be a registration
        window rather than a true drain. Returns ``(drained, in_flight)``;
        ``drained`` is False on timeout or supervisor shutdown.
        """
        deadline = time.monotonic() + max(0.05, float(timeout_s))
        zero_streak = 0
        in_flight = None
        while True:
            if self.stop_requested:
                return False, in_flight
            in_flight = self._health_in_flight()
            if in_flight == 0:
                zero_streak += 1
                if zero_streak >= 2:
                    return True, 0
            else:
                zero_streak = 0
            if time.monotonic() >= deadline:
                return False, in_flight
            time.sleep(0.05)

    @staticmethod
    def _reload_timeout(value, default):
        try:
            return max(0.05, float(value))
        except (TypeError, ValueError):
            return default

    def _record_reload(self, seq, status, **details):
        record = {
            "seq": seq,
            "status": status,
            "incarnation": self.incarnation,
            "stages_preserved": True,
            "recorded_at": time.time(),
        }
        record.update(details)
        self.last_reload = record
        self.save_state()
        return record

    @staticmethod
    def _elapsed_ms(started):
        return int((time.monotonic() - started) * 1000)

    def _rollback_server(self, server, old_config, old_argv, old_log_cap,
                         seq, t0, drain_ms, swap_ms, reason):
        """Restore the previous server config/argv and respawn it."""
        rollback_start = time.monotonic()
        self.config = old_config
        self.log_cap = old_log_cap
        server.argv = old_argv
        server.failures = 0
        server.next_start = 0.0
        self.health_ok = None
        self.health_failures = 0
        self.ready_ok = None
        self.ready_failures = 0
        spawned = self.spawn(server)
        # Persist the restored server PID immediately so a concurrent `stop`
        # or a supervisor kill can still reach and clean up this child.
        self.save_state()
        old_ready = False
        if spawned:
            old_ready, wait_reason = self._wait_server_ready(
                server, self._reload_timeout(
                    old_config.get("reload_ready_timeout_s"), 30.0))
            if not old_ready:
                reason = f"{reason}; restored server also unhealthy: {wait_reason}"
        else:
            reason = f"{reason}; restored previous server failed to spawn"
        record = self._record_reload(
            seq, "rolled_back", reason=reason,
            incarnation=self.incarnation, drain_ms=drain_ms,
            swap_ms=swap_ms, rollback_ms=self._elapsed_ms(rollback_start),
            elapsed_ms=self._elapsed_ms(t0), rollback_ready=old_ready)
        self.log(f"hot-reload rolled back to previous server: {reason}; "
                 f"elapsed_ms={record['elapsed_ms']}")
        return record

    def _handle_reload(self, server, drain_timeout_s=None, ready_timeout_s=None):
        """P1 control-plane transaction: drain -> swap server only -> verify.

        Stage worker children are never signalled: their GPU weights, KV pools
        and ZMQ endpoints stay resident and re-announce stage_ready to the new
        gateway. Every terminal outcome is written to state.json last_reload.
        """
        if self.config_path is None:
            self.log("SIGHUP reload requested without config_path; ignoring")
            return
        self.reload_seq += 1
        seq = self.reload_seq
        t0 = time.monotonic()
        try:
            new_config = load_config(self.config_path)
            new_server_argv = self._build_server_argv(new_config)
        except (SystemExit, OSError, ValueError, KeyError, TypeError) as error:
            self.log(f"SIGHUP reload ignored due to invalid config "
                     f"{self.config_path}: {error}")
            self._record_reload(seq, "rejected", reason=str(error),
                                elapsed_ms=self._elapsed_ms(t0))
            return
        binary = new_config.get("binary", "")
        if not binary or not os.path.isfile(binary) or not os.access(binary, os.X_OK):
            reason = f"new server binary is missing or not executable: {binary!r}"
            self.log("hot-reload pre-flight failed: " + reason)
            self._record_reload(seq, "rejected", reason=reason,
                                elapsed_ms=self._elapsed_ms(t0))
            return

        drain_timeout = self._reload_timeout(
            drain_timeout_s if drain_timeout_s is not None
            else new_config.get("reload_drain_timeout_s"), 30.0)
        ready_timeout = self._reload_timeout(
            ready_timeout_s if ready_timeout_s is not None
            else new_config.get("reload_ready_timeout_s"), 30.0)

        # Phase 1: admission drain against the running old server. Only
        # 404/405/501 (or an unreachable socket) mean the server lacks the
        # drain endpoint; that falls back to the historical restart-only
        # behaviour. 401/403 and any other error fail closed: abort the
        # transaction and keep the old server serving instead of killing it
        # without a drain.
        drain_start = time.monotonic()
        drain_status, _ = self._http_json("POST", "/admin/drain")
        if drain_status in (401, 403):
            reason = (f"POST /admin/drain rejected with status {drain_status}; "
                      "check the api_key configuration")
            self.log("hot-reload aborted (drain auth): " + reason)
            self._record_reload(seq, "drain_auth_failed", reason=reason,
                                drain_ms=self._elapsed_ms(drain_start),
                                elapsed_ms=self._elapsed_ms(t0))
            return
        if drain_status not in (200, None, 404, 405, 501):
            reason = f"POST /admin/drain returned unexpected status {drain_status}"
            self.log("hot-reload aborted (drain error): " + reason)
            self._record_reload(seq, "drain_failed", reason=reason,
                                drain_ms=self._elapsed_ms(drain_start),
                                elapsed_ms=self._elapsed_ms(t0))
            return
        drain_supported = drain_status == 200
        if not drain_supported:
            self.log(f"POST /admin/drain status={drain_status}; server does "
                     "not support the drain endpoint, skipping drain wait")
        if drain_supported:
            drained, in_flight = self._wait_drain_settled(drain_timeout)
            if self.stop_requested:
                self.log("hot-reload stopped by supervisor shutdown during drain")
                return
            if not drained:
                # Drain timeout: release the gate and keep the old server.
                self._http_json("POST", "/admin/undrain")
                self.log(f"drain timeout after {drain_timeout:.1f}s with "
                         f"in_flight={in_flight}; undrained and keeping the "
                         "old server serving")
                self._record_reload(
                    seq, "drain_timeout_aborted",
                    reason="drain timeout with requests still in flight",
                    in_flight=in_flight, drain_ms=self._elapsed_ms(drain_start),
                    elapsed_ms=self._elapsed_ms(t0))
                return
        drain_ms = self._elapsed_ms(drain_start)

        # Phase 2+3: swap ONLY the server child, then verify and commit or
        # atomically roll back. The whole section is guarded so any unexpected
        # error restores the previous generation instead of stranding the
        # supervisor loop. Stage children are never signalled.
        old_config = self.config
        old_argv = server.argv
        old_log_cap = self.log_cap
        try:
            try:
                new_log_cap = int(new_config.get("log_cap_bytes", LOG_CAP))
            except (TypeError, ValueError):
                new_log_cap = old_log_cap
            swap_start = time.monotonic()
            self.log(f"SIGHUP reload applied from {self.config_path}; "
                     "draining complete; restarting server only while preserving stages")
            self.terminate(server)
            server.restarts += 1
            server.failures = 0
            server.next_start = 0.0
            self.config = new_config
            self.log_cap = new_log_cap
            server.argv = new_server_argv
            self.health_ok = None
            self.health_failures = 0
            self.ready_ok = None
            self.ready_failures = 0
            if not self.spawn(server):
                self._rollback_server(server, old_config, old_argv, old_log_cap,
                                      seq, t0, drain_ms,
                                      self._elapsed_ms(swap_start),
                                      reason="new server spawn failed")
                return
            # Persist the new candidate PID before the readiness wait so a
            # concurrent stop can clean it up.
            self.save_state()
            swap_ms = self._elapsed_ms(swap_start)

            ready, reason = self._wait_server_ready(server, ready_timeout)
            if self.stop_requested:
                self.log("hot-reload stopped by supervisor shutdown during ready wait")
                return
            if not ready:
                self.log(f"new server failed ready verification: {reason}; "
                         "starting atomic rollback")
                self.terminate(server)
                self._rollback_server(server, old_config, old_argv, old_log_cap,
                                      seq, t0, drain_ms, swap_ms, reason=reason)
                return

            self.incarnation += 1
            record = self._record_reload(
                seq, "committed", incarnation=self.incarnation,
                drain_ms=drain_ms, swap_ms=swap_ms,
                elapsed_ms=self._elapsed_ms(t0), ready_timeout_s=ready_timeout)
            self.log(f"hot-reload committed incarnation={self.incarnation} "
                     f"drain_ms={drain_ms} swap_ms={swap_ms} "
                     f"elapsed_ms={record['elapsed_ms']} stages_preserved=True")
            return record
        except Exception as error:  # noqa: BLE001 - transaction must self-heal
            self.log(f"hot-reload swap/verify raised {error!r}; rolling back")
            try:
                self.terminate(server)
            except Exception:
                pass
            self._rollback_server(
                server, old_config, old_argv, old_log_cap, seq, t0, drain_ms,
                0, reason=f"transaction error: {error!r}")
            return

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
                    try:
                        self._handle_reload(server)
                    except Exception as error:  # keep the supervisor loop alive
                        self.log(f"hot-reload transaction failed: {error!r}")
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
                        try:
                            self.spawn(child)
                        except Exception as error:  # never let one spawn kill the loop
                            child.failures += 1
                            child.next_start = time.monotonic() + self.backoff(child)
                            self.log(f"{child.name} spawn raised: {error!r}")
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
               "h3-image", "h3-video", "h3-unified",
               "video", "inkling2")

# Kinds that exist only as Python launcher stages: there is no
# umm-native-stage-<kind> binary for them. A stage of one of these kinds must
# name a launcher. ("video" is excluded because the native video stage exists;
# "inkling2" has a native umm-native-stage-inkling2 binary and only needs a
# launcher for the optional Python backend.)
LAUNCHER_ONLY_KINDS = ("flux2", "h3_image")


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
    if "name" not in stage:
        raise SystemExit(f"{where} is missing name")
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
    if kind == "h3-unified":
        validate_h3_unified_stage(stage, where, name)
    else:
        for key in ("model", "gpu"):
            if key not in stage:
                raise SystemExit(f"{where} is missing {key}")
        if not isinstance(stage["model"], str) or not stage["model"]:
            raise SystemExit(f"{where} {name} model must be a nonempty string")
        gpu = stage["gpu"]
        if not isinstance(gpu, int) or isinstance(gpu, bool) or gpu < 0:
            raise SystemExit(f"{where} {name} gpu must be a non-negative integer")
        if "dit_gpus" in stage:
            if kind not in ("h3-image", "h3-video"):
                raise SystemExit(
                    f"{where} {name} dit_gpus is only supported by "
                    "h3-image/h3-video native stages")
            _validate_optional_gpu_list(stage, "dit_gpus", where, name)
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


def _validate_nonneg_int(stage, key, where, name, optional=False):
    if key not in stage:
        if optional:
            return
        raise SystemExit(f"{where} {name} is missing {key}")
    value = stage[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise SystemExit(
            f"{where} {name} {key} must be a non-negative integer")


def validate_gpu_list(value, where, name, key):
    """Strict TP GPU list shape gate: nonempty list of unique non-negative
    ints (bool rejected), world size in {1, 2, 4}. Topology is checked by the
    native engine at startup."""
    if not isinstance(value, list) or not value:
        raise SystemExit(
            f"{where} {name} {key} must be a nonempty list of non-negative "
            "integers")
    if len(value) not in (1, 2, 4):
        raise SystemExit(
            f"{where} {name} {key} must contain 1, 2, or 4 GPUs")
    seen = set()
    for gpu in value:
        if not isinstance(gpu, int) or isinstance(gpu, bool) or gpu < 0:
            raise SystemExit(
                f"{where} {name} {key} entries must be non-negative integers")
        if gpu in seen:
            raise SystemExit(
                f"{where} {name} {key} contains duplicate GPU id {gpu}")
        seen.add(gpu)
    return value


def _validate_optional_gpu_list(stage, key, where, name):
    if key in stage:
        validate_gpu_list(stage[key], where, name, key)


def _gpu_list_csv(value):
    return ",".join(str(gpu) for gpu in value)


def _validate_leg_name(value, where, name, key):
    # Must mirror umm-native-stage-h3-unified's C++ validate_name exactly.
    if not isinstance(value, str) or not value:
        raise SystemExit(f"{where} {name} {key} must be a nonempty string")
    if "/" in value or " " in value:
        raise SystemExit(
            f"{where} {name} {key} must be a single path segment without "
            f"'/' or spaces: {value!r}")
    return value


def validate_h3_unified_stage(stage, where, name):
    """h3-unified owns one binary with two model dirs and three GPUs."""
    for key in ("image_model", "video_model"):
        value = stage.get(key)
        if not isinstance(value, str) or not value.strip():
            raise SystemExit(
                f"{where} {name} {key} must be a nonempty string")
    for key in ("text_gpu", "image_gpu", "video_gpu"):
        _validate_nonneg_int(stage, key, where, name)
    image_name = _validate_leg_name(
        stage.get("image_name", "image"), where, name, "image_name")
    video_name = _validate_leg_name(
        stage.get("video_name", "video"), where, name, "video_name")
    if image_name == video_name:
        raise SystemExit(
            f"{where} {name} image_name and video_name must differ")
    for key in ("image_dit_gpu2", "video_dit_gpu2"):
        _validate_nonneg_int(stage, key, where, name, optional=True)
    for key in ("image_dit_gpus", "video_dit_gpus"):
        _validate_optional_gpu_list(stage, key, where, name)
    # h3-unified has two independent DiT legs. A generic dit_gpus/dit_gpu2
    # would be silently absent from argv and make both legs fall back to a
    # single GPU, so reject it instead of ignoring the topology request.
    for key in ("dit_gpus", "dit_gpu2"):
        if key in stage:
            raise SystemExit(
                f"{where} {name} h3-unified requires image_{key} and/or "
                f"video_{key}; the generic {key} key is not emitted")
    # The generic single recv_endpoint cannot address two legs; require the
    # per-leg overrides instead so a cross-container config cannot split.
    if "recv_endpoint" in stage:
        raise SystemExit(
            f"{where} {name} h3-unified uses image_recv_endpoint and "
            "video_recv_endpoint, not a single recv_endpoint")
    for key in ("image_recv_endpoint", "video_recv_endpoint"):
        if key in stage:
            stage[key] = validate_zmp_endpoint(stage[key], f"{where} {name} {key}")
    # The unified binary is always native; a launcher/python key would be
    # silently ignored, so reject it at config load.
    for key in ("launcher", "python"):
        if key in stage:
            raise SystemExit(
                f"{where} {name} h3-unified is a native stage and cannot use "
                f"the {key} key")
    # Accept the generic model/gpu keys too when present for schema uniformity.
    if "model" in stage and (not isinstance(stage["model"], str)
                             or not stage["model"].strip()):
        raise SystemExit(f"{where} {name} model must be a nonempty string")
    if "gpu" in stage:
        _validate_nonneg_int(stage, "gpu", where, name)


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
                         "image_entry_endpoint", "video_entry_endpoint",
                         "vlm_entry_endpoint"):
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
    if not isinstance(config["model"], str) or not config["model"].strip():
        raise SystemExit("config model must be a nonempty string")
    env = config.get("env", {})
    if env is not None and (
            not isinstance(env, dict)
            or not all(isinstance(k, str) and isinstance(v, str)
                       for k, v in env.items())):
        raise SystemExit("config env must be an object of string key/value pairs")
    server_args = config.get("server_args", [])
    if not isinstance(server_args, list) or not all(
            isinstance(arg, str) for arg in server_args):
        raise SystemExit("config server_args must be an array of strings")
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

    # h3-unified exposes two implicit legs whose IPC endpoints are derived from
    # the leg names; enforce one instance and unique, non-colliding leg names.
    unified_stages = [s for s in config["native_stages"]
                      if s.get("kind", s["name"]) == "h3-unified"]
    if len(unified_stages) > 1:
        raise SystemExit("at most one h3-unified native stage is supported")
    leg_names = set()
    for stage in unified_stages:
        for key, default in (("image_name", "image"), ("video_name", "video")):
            leg = stage.get(key, default)
            if leg in leg_names:
                raise SystemExit(f"duplicate h3-unified leg name: {leg}")
            leg_names.add(leg)
            if leg in names and leg != stage["name"]:
                raise SystemExit(
                    f"h3-unified {key} '{leg}' collides with native stage "
                    f"name '{leg}'")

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
    # A reload in flight may have written a new server PID to state.json
    # after the snapshot above; re-read so the orphan cleanup reaches it.
    state = read_state(config) or state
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


def cmd_reload(config, args):
    """Signal the running supervisor to run the P1 reload transaction.

    Verifies the supervisor PID plus its kernel start-time identity (the same
    guard used by stop), sends SIGHUP, and waits for state.json's last_reload
    ledger entry to advance past the sequence observed before the signal.
    Prints the structured summary. Exit 0 only for a committed reload; 1 for
    rollback/drain-abort; 2 when the supervisor is absent or the transaction
    does not finish inside the CLI wait budget.
    """
    identity = supervisor_identity(config)
    if not identity:
        print(json.dumps({"error": "supervisor is not running",
                          "pidfile": str(Path(config["run_dir"])
                                          / "supervisor.pid")}))
        return 2
    state = read_state(config) or {}
    # Right after `start`, state.json can still hold the previous supervisor
    # generation's ledger until the new loop writes its first snapshot. Wait
    # for a snapshot carrying THIS supervisor pid before taking the seq base,
    # otherwise a restarted supervisor's seq=1 could never exceed a stale seq.
    fresh_deadline = time.monotonic() + 5.0
    while time.monotonic() < fresh_deadline:
        state = read_state(config) or {}
        if (state.get("supervisor") or {}).get("pid") == identity["pid"]:
            break
        time.sleep(0.05)
    before_seq = (state.get("last_reload") or {}).get("seq", 0) or 0
    try:
        os.kill(identity["pid"], signal.SIGHUP)
    except ProcessLookupError:
        print(json.dumps({"error": "supervisor pid vanished before SIGHUP",
                          "supervisor": identity}))
        return 2
    # The flags bound this CLI's observation wait. The supervisor's own phase
    # limits are reload_drain_timeout_s / reload_ready_timeout_s in the config;
    # floor the budget on the config-derived worst case (drain + candidate
    # ready + possible rollback ready) so a default invocation cannot time out
    # before a slow rollback finishes.
    try:
        cfg_drain = float(config.get("reload_drain_timeout_s", 30.0))
        cfg_ready = float(config.get("reload_ready_timeout_s", 30.0))
    except (TypeError, ValueError):
        cfg_drain = cfg_ready = 30.0
    wait_s = max(
        1.0,
        args.drain_timeout_s + args.ready_timeout_s + 20.0,
        cfg_drain + 2.0 * cfg_ready + 30.0)
    deadline = time.monotonic() + wait_s
    last_reload = None
    incarnation = state.get("incarnation")
    while time.monotonic() < deadline:
        state = read_state(config) or {}
        last_reload = state.get("last_reload")
        incarnation = state.get("incarnation", incarnation)
        if isinstance(last_reload, dict) and \
                (last_reload.get("seq", 0) or 0) > before_seq:
            break
        time.sleep(0.1)
    else:
        print(json.dumps({"error": "reload transaction did not finish in time",
                          "wait_s": wait_s, "supervisor": identity,
                          "last_reload": last_reload}))
        return 2
    print(json.dumps({"supervisor_pid": identity["pid"],
                      "incarnation": incarnation,
                      "reload": last_reload}, indent=2, sort_keys=True))
    return 0 if last_reload.get("status") == "committed" else 1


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
    reload_cmd = commands.add_parser(
        "reload", help="drain, hot-swap the server, verify and auto-rollback")
    reload_cmd.add_argument("--drain-timeout-s", type=float, default=30.0,
                            help="CLI observation budget for the drain phase")
    reload_cmd.add_argument("--ready-timeout-s", type=float, default=30.0,
                            help="CLI observation budget for ready verification")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.command == "start":
        return cmd_start(config, config_path=args.config)
    if args.command == "stop":
        return cmd_stop(config)
    if args.command == "status":
        return cmd_status(config)
    if args.command == "reload":
        return cmd_reload(config, args)
    return cmd_logs(config, args.name, args.bytes)


if __name__ == "__main__":
    sys.exit(main())
