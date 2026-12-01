#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Paired cold/warm NS-01 serial versus three-device resident topology capture.

One invocation owns one fresh language/topology stack and captures the exact same
frozen request twice. No inference warmup is discarded: cold-first and warm-second
are both retained. The candidate mapping is fixed by the preregistration and is
not a public runtime/device option.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "tests"))
import public_narrative_i2v_live as base  # noqa: E402
import ns01_streaming_opening_live as opening  # noqa: E402
from umminfer_rl_trajectory import TrajectoryRecorder  # noqa: E402

PREREG = ROOT / "benchmarks" / "ns01-three-gpu-parallel" / "preregistration.json"
GOLDEN = ROOT / "benchmarks" / "ns01-streaming-opening" / "preregistration.json"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, allow_nan=False) + "\n")


def copy_if(source, destination):
    if Path(source).exists():
        shutil.copyfile(source, destination)


def request_records(records, request_id):
    prefix = request_id + ":"
    return [dict(item) for item in records
            if item.get("request_id") in (request_id,) or
            str(item.get("request_id", "")).startswith(prefix)]


def completion_ms(record):
    completes = [event for event in record["events"] if event.get("type") == "complete"]
    if len(completes) != 1:
        return None
    tick = completes[0].get("source_event_tick")
    return None if tick is None else tick / 1e6


def stable_idle(nvidia_smi, gpu):
    return opening.stable_idle(nvidia_smi, gpu)


class Stack:
    def __init__(self, args):
        self.args = args
        self.out = args.out_dir.resolve()
        require(not self.out.exists(), f"evidence directory exists: {self.out}")
        self.out.mkdir(parents=True)
        (self.out / "run").mkdir()
        self.run = self.out / "run"
        self.topology = args.topology
        self.case = args.case
        self.arm_name = "before" if args.topology == "serial" else "after"
        self.mapping = ({"entry": 7, "vlm": 7, "image": 7, "tts": 7, "video": 7}
                        if args.topology == "serial" else
                        {"entry_asr": 0, "tts": 0, "vlm": 1, "image": 7, "video": 7})
        self.devices = [0, 1, 7]  # record idleness/cleanup on every authorized device
        self.used_devices = sorted(set(self.mapping.values()))
        self.port = args.port or opening.free_port()
        require(self.port != 43301, "resident service port is forbidden")
        names = ("completion", "abort", "entry-in", "vlm-tap-in", "vlm-in",
                 "image-tap-in", "image-in", "tts-tap-in", "tts-in",
                 "tts-output-in", "video-tap-in", "video-in")
        self.ep = {name: f"ipc://{self.run}/{name}" for name in names}
        self.env = dict(os.environ)
        self.env.pop("CUDA_VISIBLE_DEVICES", None)
        if args.library_path:
            self.env["LD_LIBRARY_PATH"] = str(args.library_path) + (
                ":" + self.env["LD_LIBRARY_PATH"] if self.env.get("LD_LIBRARY_PATH") else "")
        self.env["UMM_TRACE"] = "1"
        self.env["UMM_TRACE_FILE"] = str(self.out / "server.trace.jsonl")
        self.server = self.entry = self.vlm = self.flux = self.tts = self.wan = None
        self.taps = {}
        self.monitors = {}
        self.gpu = {str(gpu): {"before": base.require_gpu_idle(args.nvidia_smi, gpu)}
                    for gpu in self.devices}
        self.processes = []
        self.stage_events = []
        self.capture_contexts = []
        self.body = opening.request_body(args.golden_preregistration, self.case)
        self.models = json.loads(args.model_identity.read_text())
        self.provenance = self.make_provenance()

    def make_provenance(self):
        a = self.args
        execution = a.base_commit if self.topology == "serial" else a.execution_commit
        return {
            "base_commit": a.base_commit, "execution_commit": execution,
            "case": self.case, "arm": self.arm_name, "topology": self.topology,
            "topology_preregistration_sha256": base.sha256_file(a.preregistration)["sha256"],
            "golden_preregistration_sha256": base.sha256_file(a.golden_preregistration_path)["sha256"],
            "server_binary": {"path": str(a.server_binary), **base.sha256_file(a.server_binary)},
            "vlm_binary": {"path": str(a.vlm_binary), **base.sha256_file(a.vlm_binary)},
            "asr_binary": {"path": str(a.asr_binary), **base.sha256_file(a.asr_binary)},
            "tts_binary": {"path": str(a.tts_binary), **base.sha256_file(a.tts_binary)},
            "wan_binary": {"path": str(a.wan_binary), **base.sha256_file(a.wan_binary)},
            "flux_stage": {"path": str(a.flux_stage), **base.sha256_file(a.flux_stage)},
            "live_harness": {"path": str(Path(__file__).resolve()), **base.sha256_file(__file__)},
            "ffmpeg": base.sha256_file(shutil.which(a.ffmpeg)),
            "ffprobe": base.sha256_file(shutil.which(a.ffprobe)),
            "python_runtime": opening.runtime_identity(),
        }

    def process(self, name, command, log_name):
        generation = 1 + sum(1 for existing in self.processes if existing.name == name)
        log_path = Path(log_name)
        if generation > 1:
            log_path = log_path.with_name(f"{log_path.stem}-{generation}{log_path.suffix}")
        proc = base.ManagedProcess(name, command, self.out / log_path, env=self.env)
        self.processes.append(proc)
        self.stage_events.append({"event": "process_start", "stage": name,
                                  "physical_gpu": self.gpu_for(name),
                                  "monotonic_ns": proc.start_ns, "pid": proc.process.pid})
        return proc

    def gpu_for(self, name):
        if self.topology == "serial":
            return 7
        return {"entry": 0, "tts": 0, "vlm": 1, "image": 7, "video": 7}.get(name)

    def wait_ready(self, proc, needle):
        proc.wait_log(needle, self.args.timeout)
        self.stage_events.append({"event": "process_ready", "stage": proc.name,
                                  "physical_gpu": self.gpu_for(proc.name),
                                  "monotonic_ns": proc.ready_ns, "pid": proc.process.pid})

    def start_server(self):
        a = self.args
        entry_name = "entry" if self.topology == "serial" else "asr"
        self.server = self.process("server", [
            a.server_binary, "serve", "--host", "127.0.0.1", "--port", str(self.port),
            "--model", "qwen3-native", "--entry", entry_name,
            "--entry-endpoint", self.ep["entry-in"], "--vlm-entry", "vlm",
            "--vlm-entry-endpoint", self.ep["vlm-tap-in"],
            "--image-entry", "image", "--image-entry-endpoint", self.ep["image-tap-in"],
            "--tts-entry", "tts", "--tts-entry-endpoint", self.ep["tts-tap-in"],
            "--video-entry", "video", "--video-entry-endpoint", self.ep["video-tap-in"],
            "--completion", self.ep["completion"], "--abort", self.ep["abort"],
            "--max-in-flight", "1"], "server.log")

    def start_vlm(self):
        a = self.args
        self.vlm = self.process("vlm", [
            a.vlm_binary, "--kind", "qwen38", "--name", "vlm", "--model", a.vlm_model,
            "--gpu", str(self.mapping["vlm"]), "--batch-size", "1", "--max-new-tokens", "768",
            "--recv-endpoint", self.ep["vlm-in"], "--coordinator-endpoint", self.ep["completion"],
            "--abort-endpoint", self.ep["abort"]], "vlm.log")

    def start_entry(self):
        a = self.args
        if self.topology == "parallel":
            self.entry = self.process("entry", [
                a.asr_binary, "--kind", "asr", "--name", "asr", "--model", a.asr_model,
                "--gpu", "0", "--recv-endpoint", self.ep["entry-in"],
                "--coordinator-endpoint", self.ep["completion"],
                "--abort-endpoint", self.ep["abort"]], "asr.log")
        else:
            self.entry = self.process("entry", [
                a.server_binary, "stage", "--name", "entry", "--recv", self.ep["entry-in"],
                "--coordinator", self.ep["completion"], "--abort", self.ep["abort"]], "entry.log")

    def start_flux(self, wait=True):
        require(self.flux is None, "FLUX is already resident")
        a = self.args
        self.flux = self.process("image", [
            a.python, "-I", a.flux_stage, "--name", "image", "--backend", "diffusers",
            "--model", a.flux_model, "--model-id", "black-forest-labs/FLUX.2-klein-4B",
            "--revision", "UNKNOWN", "--gpu", str(self.mapping["image"]),
            "--default-size", "512x512", "--default-steps", "4",
            "--recv", self.ep["image-in"], "--coordinator", self.ep["completion"],
            "--abort", self.ep["abort"]], "image.log")
        if wait:
            self.wait_ready(self.flux, "ready kind=image name=image")

    def start_tts(self, wait=True):
        require(self.tts is None, "TTS is already resident")
        a = self.args
        self.tts = self.process("tts", [
            a.tts_binary, "--kind", "tts", "--name", "tts", "--model", a.tts_model,
            "--gpu", str(self.mapping["tts"]), "--recv-endpoint", self.ep["tts-in"],
            "--coordinator-endpoint", self.ep["tts-output-in"],
            "--abort-endpoint", self.ep["abort"]], "tts.log")
        if wait:
            self.wait_ready(self.tts, "native stage tts ready kind=tts")

    def start_wan(self, wait=True):
        require(self.wan is None, "Wan is already resident")
        a = self.args
        self.wan = self.process("video", [
            a.wan_binary, "--kind", "video", "--name", "video", "--video-backend", "cuda",
            "--model", a.wan_model, "--gpu", str(self.mapping["video"]), "--size", "704x480",
            "--steps", "20", "--fps", "16", "--recv-endpoint", self.ep["video-in"],
            "--coordinator-endpoint", self.ep["completion"],
            "--abort-endpoint", self.ep["abort"]], "video.log")
        if wait:
            self.wait_ready(self.wan, "native stage video ready kind=video")

    def start(self):
        for gpu in self.devices:
            self.monitors[gpu] = base.GpuMonitor(self.args.nvidia_smi, gpu)
        self.taps["vlm"] = base.TapProxy("vlm", self.ep["vlm-tap-in"], self.ep["vlm-in"], self.out)
        self.taps["image"] = base.TapProxy("image", self.ep["image-tap-in"], self.ep["image-in"], self.out)
        self.taps["tts"] = base.TapProxy("tts", self.ep["tts-tap-in"], self.ep["tts-in"], self.out)
        self.taps["tts_output"] = base.TapProxy(
            "tts-output", self.ep["tts-output-in"], self.ep["completion"], self.out)
        self.taps["video"] = base.TapProxy("video", self.ep["video-tap-in"], self.ep["video-in"], self.out)
        self.start_server()
        self.start_entry()
        self.start_vlm()
        if self.topology == "parallel":
            # All five model processes are launched before waiting for any one;
            # model loading is parallel and completes before the public clock.
            self.start_tts(wait=False)
            self.start_wan(wait=False)
            self.start_flux(wait=False)
            self.wait_ready(self.entry, "native stage asr ready kind=asr")
            self.wait_ready(self.vlm, "native stage vlm ready kind=qwen38")
            self.wait_ready(self.tts, "native stage tts ready kind=tts")
            self.wait_ready(self.wan, "native stage video ready kind=video")
            self.wait_ready(self.flux, "ready kind=image name=image")
        else:
            self.wait_ready(self.vlm, "native stage vlm ready kind=qwen38")
            self.start_flux()
        deadline = time.monotonic() + self.args.timeout
        while time.monotonic() < deadline:
            try:
                status, _ = opening.http_json(self.port, "GET", "/ready", timeout=5)
                if status == 200:
                    return
            except OSError:
                pass
            require(self.server.process.poll() is None, "gateway exited before ready")
            time.sleep(0.05)
        raise TimeoutError("gateway did not become ready")

    def switch(self, name, from_stage, to_stage, action):
        before = base.clock_ns()
        action()
        self.stage_events.append({"event": "stage_switch", "name": name,
                                  "from": from_stage, "to": to_stage,
                                  "start_monotonic_ns": before, "end_monotonic_ns": base.clock_ns()})

    def stop_process(self, proc, endpoint):
        if proc is not None and proc.stop_ns is None:
            proc.stop(endpoint)
            self.stage_events.append({"event": "process_stop", "stage": proc.name,
                                      "physical_gpu": self.gpu_for(proc.name),
                                      "monotonic_ns": proc.stop_ns, "pid": proc.process.pid,
                                      "returncode": proc.returncode})

    def serial_manager(self, request_id, source_ready, video_seen, capture_done, switches, errors,
                       tts_baseline=None):
        try:
            require(request_id[0] is not None or request_id, "request id holder missing")
            deadline = time.monotonic() + self.args.timeout
            while request_id[0] is None:
                require(time.monotonic() < deadline and not capture_done.is_set(),
                        "no public request id observed")
                time.sleep(0.005)
            while not source_ready.wait(0.05):
                require(not capture_done.is_set(), "stream ended before source image")
            def flux_to_tts():
                self.stop_process(self.flux, self.ep["image-in"])
                self.flux = None
                self.start_tts()
            self.switch("flux_to_tts", "image", "tts", flux_to_tts)
            switches.append("flux_to_tts")
            baseline = tts_baseline or {"submitted": 0, "settled": 0}
            outputs_started_seen = False
            deadline = time.monotonic() + self.args.timeout
            while time.monotonic() < deadline:
                traces = base.trace_records(self.out / "server.trace.jsonl")
                if any(row.get("event") == "legs_snapshot" and row.get("phase") == "outputs_started"
                       and row.get("request_id") == request_id[0] for row in traces):
                    outputs_started_seen = True
                try:
                    state = base.coordinator_stage_state(self.port, "tts")
                except AssertionError as error:
                    if "no tts in-flight metric" not in str(error):
                        raise
                    time.sleep(0.02)
                    continue
                settled = state["completed"] + state["failed"] + state["aborted"]
                if outputs_started_seen and state["submitted"] > baseline["submitted"] \
                        and settled == state["submitted"] and settled > baseline["settled"]:
                    break
                require(self.tts.process.poll() is None, "TTS exited before children settled")
                time.sleep(0.02)
            else:
                raise TimeoutError("TTS legs did not settle")
            self.stop_process(self.tts, self.ep["tts-in"])
            self.tts = None
            if video_seen.is_set():
                self.switch("tts_to_wan", "tts", "video", self.start_wan)
                switches.append("tts_to_wan")
        except Exception as error:
            errors.append(str(error))
            if request_id[0] is not None:
                try:
                    opening.http_json(self.port, "POST", "/abort", {
                        "request_id": request_id[0], "session_id": self.body["session_id"]}, timeout=30)
                except Exception:
                    pass
            source_ready.set()

    def tts_baseline_snapshot(self):
        try:
            state = base.coordinator_stage_state(self.port, "tts")
        except AssertionError as error:
            if "no tts in-flight metric" not in str(error):
                raise
            return {"submitted": 0, "settled": 0}
        return {"submitted": state["submitted"],
                "settled": state["completed"] + state["failed"] + state["aborted"]}

    def capture(self, repetition):
        a = self.args
        tts_baseline = self.tts_baseline_snapshot() if self.topology == "serial" else None
        arm_dir = self.out / f"{self.case}-r{repetition}-{self.arm_name}"
        arm_dir.mkdir()
        recorder = TrajectoryRecorder(arm_dir / "capture" / "trajectories.jsonl")
        source_ready = threading.Event()
        video_seen = threading.Event()
        capture_done = threading.Event()
        request_id = [None]
        request_ready = threading.Event()
        switches = []
        manager_errors = []
        manager = None
        if self.topology == "serial":
            manager = threading.Thread(target=self.serial_manager,
                                       args=(request_id, source_ready, video_seen, capture_done,
                                             switches, manager_errors, tts_baseline), daemon=True)
            manager.start()
        record = source = streams = timings = None
        capture_error = None
        try:
            record, source, streams, timings = opening.capture_public(
                self.port, self.body, recorder, source_ready, video_seen, request_ready, request_id)
        except Exception as error:
            capture_error = str(error)
            capture_done.set()
            source_ready.set()
        finally:
            capture_done.set()
        if manager is not None:
            manager.join(timeout=min(60.0, a.timeout))
            require(not manager.is_alive(), "serial output manager did not exit")
        health_status, health = opening.http_json(self.port, "GET", "/health", timeout=30)
        require(health_status == 200, f"health returned {health_status}")
        failures = list(manager_errors)
        if capture_error:
            failures.append(capture_error)
        if health.get("in_flight") != 0:
            failures.append(f"in_flight not zero: {health}")
        self.capture_contexts.append({
            "repetition": repetition, "dir": arm_dir, "recorder": recorder,
            "record": record, "source": source, "streams": streams, "timings": timings,
            "request_id": request_id[0], "switches": switches, "failures": failures,
            "health": health, "manager_errors": manager_errors,
        })
        # A serial Wan process, when needed, is retired only after the complete
        # public terminal. The next cold/warm request starts from the same FLUX
        # residency as the first; the parallel arm never reloads anything.
        if self.topology == "serial":
            if self.wan is not None:
                self.switch("wan_to_next_flux", "video", "image",
                            lambda: self.stop_process(self.wan, self.ep["video-in"]))
                self.wan = None
            if repetition == 1:
                self.switch("next_request_flux", "idle", "image", self.start_flux)
        require(record is not None, f"public capture failed; raw evidence retained: {failures}")

    def finish(self):
        try:
            for proc, endpoint in ((self.wan, self.ep["video-in"]),
                                   (self.tts, self.ep["tts-in"]),
                                   (self.flux, self.ep["image-in"]),
                                   (self.vlm, self.ep["vlm-in"]),
                                   (self.entry, self.ep["entry-in"])):
                self.stop_process(proc, endpoint)
            self.stop_process(self.server, None)
            endpoints = {"vlm": self.ep["vlm-in"], "image": self.ep["image-in"],
                         "tts": self.ep["tts-in"], "video": self.ep["video-in"],
                         "entry": self.ep["entry-in"]}
            for proc in self.processes:
                if proc.stop_ns is None:
                    self.stop_process(proc, endpoints.get(proc.name))
            for tap in self.taps.values():
                if tap.thread.is_alive():
                    tap.stop()
            for monitor in self.monitors.values():
                monitor.stop()
            for gpu in self.devices:
                self.gpu[str(gpu)]["after_cleanup_samples"] = stable_idle(self.args.nvidia_smi, gpu)
        finally:
            write_json(self.out / "processes.json", [proc.record() for proc in self.processes])
            write_json(self.out / "stage-events.json", self.stage_events)
            write_json(self.out / "gpu.json", self.gpu)
            for gpu, monitor in self.monitors.items():
                write_json(self.out / f"gpu{gpu}-monitor.json", monitor.samples)
        for context in self.capture_contexts:
            if context["record"] is None:
                write_json(context["dir"] / "arm.json", {
                    "format": "umminfer-ns01-three-gpu-parallel-negative-arm-v1",
                    "result": "CAPTURE_FAILED", "case": self.case, "topology": self.topology,
                    "repetition": context["repetition"], "failures": context["failures"]})
                continue
            self.finish_arm(context)

    def finish_arm(self, context):
        repetition = context["repetition"]
        arm_dir = context["dir"]
        record = context["record"]
        request_id = context["request_id"]
        taps = {name: request_records(tap.records, request_id) for name, tap in self.taps.items()}
        # Packed evidence lives at stack root; copy only frames owned by this arm.
        for rows in taps.values():
            for row in rows:
                packed = row.get("packed_file")
                if packed:
                    copy_if(self.out / packed, arm_dir / packed)
        for name in ("server.log", "vlm.log", "asr.log", "entry.log", "server.trace.jsonl"):
            copy_if(self.out / name, arm_dir / name)
        for stage, filename in (("image", "image.log"), ("tts", "tts.log"),
                                ("video", "video.log")):
            chunks = []
            for proc in self.processes:
                if proc.name == stage and proc.log_path.exists():
                    chunks.append(proc.log_path.read_bytes())
            if chunks:
                (arm_dir / filename).write_bytes(b"".join(chunks))
        write_json(arm_dir / "request.json", self.body)
        write_json(arm_dir / "preregistration.json", self.args.golden_preregistration_data)
        write_json(arm_dir / "topology-preregistration.json", self.args.preregistration_data)
        write_json(arm_dir / "model-identity.json", self.models)
        write_json(arm_dir / "provenance.json", self.provenance)
        write_json(arm_dir / "native-taps.json", taps)
        write_json(arm_dir / "processes.json", [proc.record() for proc in self.processes])
        write_json(arm_dir / "stage-events.json", self.stage_events)
        write_json(arm_dir / "gpu.json", self.gpu)
        timings = context["timings"]
        failures = list(context["failures"])
        public_audio = []
        for item in record["artifacts"]:
            if item["media_type"] == "audio":
                public_audio.append((item, (context["recorder"].artifact_dir / item["ref"]).read_bytes()))
        try:
            joins = base.join_tts_pcm(taps["tts"], taps["tts_output"], public_audio, arm_dir)
        except Exception as error:
            joins = []
            failures.append(f"PCM join: {error}")
        for name, tap in self.taps.items():
            if tap.error:
                failures.append(f"{name}: {tap.error}")
        first_tts = None if not taps["tts"] else (
            taps["tts"][0]["observed_monotonic_ns"] - timings["capture_origin_monotonic_ns"]) / 1e6
        native_pcm = [row for row in taps["tts_output"] if row.get("message_type") == "stream"]
        first_native_pcm = None if not native_pcm else (
            native_pcm[0]["observed_monotonic_ns"] - timings["capture_origin_monotonic_ns"]) / 1e6
        timings = dict(timings)
        timings["total_complete_ns"] = None if completion_ms(record) is None else completion_ms(record) * 1e6
        timings["first_native_pcm_ns"] = None if first_native_pcm is None else first_native_pcm * 1e6
        artifacts = record["artifacts"]
        images = [item for item in artifacts if item["media_type"] == "image"]
        videos = [item for item in artifacts if item["media_type"] == "video"]
        video_stream = None
        if videos:
            try:
                video_stream = base.probe_video(
                    self.args.ffprobe, context["recorder"].artifact_dir / videos[0]["ref"])
            except Exception as error:
                failures.append(f"video decode: {error}")
        arm = {
            "format": "umminfer-ns01-streaming-opening-arm-v1",
            "result": "CAPTURED_WITH_FAILURES" if failures else "CAPTURED",
            "case": self.case, "repetition": repetition, "arm": self.arm_name,
            "base_commit": self.args.base_commit, "execution_commit": self.provenance["execution_commit"],
            "request_sha256": hashlib.sha256(opening.canonical(self.body)).hexdigest(),
            "public_request_id": request_id, "terminal_state": record["terminal_state"],
            "terminal_error": record["error"], "failures": failures,
            "clean_text": record["clean_text"], "clean_text_sha256": record["clean_text_sha256"],
            "visual_slots": record["visual_slots"], "terminal_legs": record["terminal_legs"],
            "public_event_count": len(record["events"]), "public_artifact_count": len(artifacts),
            "source": images[0] if images else None, "video": videos[0] if videos else None,
            "audio_artifact_count": len(public_audio), "audio_stream_indices": context["streams"],
            "interactive_timings": timings, "first_tts_submit_ms": first_tts,
            "first_native_pcm_ms": first_native_pcm, "total_complete_ms": completion_ms(record),
            "source_final": context["source"], "video_stream": video_stream,
            "video_submits": taps["video"], "tts_submits": taps["tts"], "tts_legs": joins,
            "manager": {"switches": context["switches"], "errors": context["manager_errors"]},
            "stage_lifecycle": {"processes": [proc.record() for proc in self.processes],
                                "events": self.stage_events},
            "topology": self.topology, "physical_mapping": self.mapping,
            "request_temperature": "cold-first" if repetition == 1 else "warm-second",
            "stage_switch_count": len(context["switches"]), "gpu": self.gpu,
            "health_final": context["health"],
            "raw_sse": {key: record["sse_replay"][key] for key in
                        ("raw_ref", "raw_sha256", "raw_bytes", "event_count", "done_frame")},
            "provenance": "provenance.json", "models": "model-identity.json",
            "public_record": "public-record.json", "perceptual_quality": "NOT_RUN",
            "asr": "NOT_APPLICABLE_TEXT_INPUT",
        }
        write_json(arm_dir / "public-record.json", record)
        write_json(arm_dir / "arm.json", arm)
        files = {}
        for path in sorted(p for p in arm_dir.rglob("*") if p.is_file()
                           and p.name != "SHA256SUMS"):
            files[path.relative_to(arm_dir).as_posix()] = base.sha256_file(path)
        (arm_dir / "SHA256SUMS").write_text("".join(
            f"{item['sha256']}  {name}\n" for name, item in files.items()))
        print(json.dumps({"arm": arm_dir.name, "result": arm["result"],
                          "terminal": arm["terminal_state"], "ttfa_ms": timings["ttfa_ns"],
                          "first_image_ms": timings["first_image_ns"],
                          "total_complete_ms": arm["total_complete_ms"],
                          "switches": context["switches"], "failures": failures}, sort_keys=True))

    def execute(self):
        try:
            self.start()
            self.capture(1)
            self.capture(2)
        finally:
            self.finish()
        write_json(self.out / "stack.json", {
            "format": "umminfer-ns01-three-gpu-parallel-stack-v1", "result": "CAPTURED",
            "case": self.case, "topology": self.topology, "mapping": self.mapping,
            "processes": "processes.json", "stage_events": "stage-events.json",
            "resident_service": "NOT_CONTACTED"})


def self_check(args):
    prereg = json.loads(args.preregistration.read_text())
    require(prereg["official_base_commit"] == "24177a0f085a2200c329b0822a376d5974cc8220",
            "official base drift")
    require(prereg["topologies"]["parallel"]["mapping"] == {
        "entry_asr": 0, "tts": 0, "vlm": 1, "image": 7, "video": 7}, "candidate mapping drift")
    require(prereg["paired_execution"]["requests_per_stack"] == ["cold-first", "warm-second"],
            "cold/warm schedule drift")
    golden = args.golden_preregistration_data
    for case in ("chinese", "english"):
        body = opening.request_body(golden, case)
        require(body["max_tokens"] == 768 and body["seed"] == 42 and "[[" not in
                body["messages"][0]["content"], "frozen request drift")
    print("NS01_THREE_GPU_PARALLEL_PREREGISTRATION: PASS")
    print("REAL_GENERATION: NOT_RUN")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--preregistration", type=Path, default=PREREG)
    parser.add_argument("--golden-preregistration", type=Path, default=GOLDEN)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--case", choices=("chinese", "english"))
    parser.add_argument("--topology", choices=("serial", "parallel"))
    parser.add_argument("--server-binary", type=Path)
    parser.add_argument("--vlm-binary", type=Path)
    parser.add_argument("--asr-binary", type=Path)
    parser.add_argument("--tts-binary", type=Path)
    parser.add_argument("--wan-binary", type=Path)
    parser.add_argument("--flux-stage", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--vlm-model", type=Path)
    parser.add_argument("--asr-model", type=Path)
    parser.add_argument("--flux-model", type=Path)
    parser.add_argument("--tts-model", type=Path)
    parser.add_argument("--wan-model", type=Path)
    parser.add_argument("--model-identity", type=Path)
    parser.add_argument("--base-commit")
    parser.add_argument("--execution-commit")
    parser.add_argument("--port", type=int)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--nvidia-smi", default="nvidia-smi")
    parser.add_argument("--library-path", default="")
    args = parser.parse_args()
    args.preregistration_data = json.loads(args.preregistration.read_text())
    args.golden_preregistration_path = args.golden_preregistration.resolve()
    args.golden_preregistration_data = json.loads(args.golden_preregistration.read_text())
    args.golden_preregistration = args.golden_preregistration_data
    if args.self_check:
        self_check(args)
        return 0
    required = ("out_dir", "case", "topology", "server_binary", "vlm_binary", "asr_binary",
                "tts_binary", "wan_binary", "flux_stage", "vlm_model", "asr_model", "flux_model",
                "tts_model", "wan_model", "model_identity", "base_commit", "execution_commit")
    for name in required:
        if getattr(args, name) is None:
            parser.error(f"live mode requires --{name.replace('_', '-')}")
    require(os.environ.get("UMMINFER_LIVE_OPT_IN") == "1",
            "REAL_GENERATION: NOT_RUN (explicit UMMINFER_LIVE_OPT_IN=1 required)")
    require(len(args.base_commit) == 40 and len(args.execution_commit) == 40,
            "full base/execution commits required")
    require(args.preregistration_data["official_base_commit"] == args.base_commit,
            "base differs from preregistration")
    require(args.model_identity.is_file(), "model identity manifest missing")
    for name in ("server_binary", "vlm_binary", "asr_binary", "tts_binary", "wan_binary",
                 "flux_stage", "vlm_model", "asr_model", "flux_model", "tts_model", "wan_model",
                 "model_identity", "preregistration"):
        setattr(args, name, Path(getattr(args, name)).resolve())
    args.python = os.path.abspath(args.python)
    Stack(args).execute()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
