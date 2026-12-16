#!/usr/bin/env python3
"""Offline contract tests for web/live.html (Full-Duplex Live Voice Studio).

Pure standard library. Runs fast and fully offline:

    python3 -I -m unittest tests.web_live_ui_test
    python3 -m unittest tests.web_live_ui_test
    python3 -I tests/web_live_ui_test.py

Checks the static wire/audio contracts and runs ``node --check`` on the single
inline script when a Node binary is available.
"""

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
LIVE_PAGE = REPO_ROOT / "web" / "live.html"
INDEX_PAGE = REPO_ROOT / "web" / "index.html"


def extract_inline_script(html: str) -> str:
    blocks = re.findall(r"<script\b([^>]*)>(.*?)</script>", html, re.S | re.I)
    inline = [body for attrs, body in blocks if "src=" not in attrs.lower()]
    if not inline:
        raise AssertionError("live.html must contain an inline <script> block")
    return max(inline, key=len)


def input_tag(html: str, element_id: str) -> str:
    quoted = re.escape('"' + element_id + '"')
    match = re.search(rf"<input\b[^>]*\bid={quoted}[^>]*>", html, re.I | re.S)
    if match is None:
        quoted_single = re.escape("'" + element_id + "'")
        match = re.search(rf"<input\b[^>]*\bid={quoted_single}[^>]*>",
                          html, re.I | re.S)
    return match.group(0) if match else ""


class LiveStudioUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not LIVE_PAGE.is_file():
            raise AssertionError(f"missing {LIVE_PAGE}")
        cls.html = LIVE_PAGE.read_text(encoding="utf-8")
        cls.script = extract_inline_script(cls.html)
        cls.index_html = INDEX_PAGE.read_text(encoding="utf-8")

    # ---- file / dependency surface -------------------------------------
    def test_page_exists_and_self_contained(self) -> None:
        self.assertTrue(LIVE_PAGE.is_file())
        # No CDN or any external script/link resource.
        external = re.search(
            r"<(?:script|link)\b[^>]*?(?:src|href)\s*=\s*['\"]https?://",
            self.html, re.I)
        self.assertIsNone(external, f"external script/link ref forbidden: {external.group(0) if external else ''}")
        # No external CSS @import / url(http...).
        self.assertIsNone(re.search(r"@import\s+(?:url\()?\s*['\"]?https?://", self.html, re.I))
        self.assertIsNone(re.search(r"url\(\s*['\"]?https?://", self.html, re.I))

    def test_exactly_one_audio_context(self) -> None:
        self.assertEqual(
            self.script.count("new AudioContext"), 1,
            "capture and playback must share exactly one AudioContext")

    def test_capture_stack_worklet_blob_and_script_fallback(self) -> None:
        for marker in ("AudioWorklet", "Blob", "ScriptProcessor"):
            self.assertIn(marker, self.html, f"missing capture marker: {marker}")
        self.assertIn("audioWorklet.addModule", self.script)
        self.assertIn("createScriptProcessor", self.script)
        self.assertIn("URL.createObjectURL", self.script)

    def test_get_user_media_constraints_and_devices(self) -> None:
        self.assertIn("getUserMedia", self.script)
        self.assertIn("echoCancellation: true", self.script)
        self.assertIn("noiseSuppression: true", self.script)
        self.assertIn("autoGainControl: true", self.script)
        self.assertIn("enumerateDevices", self.script)
        self.assertIn("audioinput", self.script)
        self.assertIn("devicechange", self.script)
        self.assertIn("deviceId", self.script)

    # ---- pre-roll / gate / meter / canvas ------------------------------
    def test_preroll_ring_markers(self) -> None:
        self.assertRegex(self.script, r"[Pp]re[Rr]oll", "missing pre-roll ring")
        self.assertIn("300", self.html, "300 ms pre-roll marker missing")
        self.assertIn("4800", self.html, "4800-sample pre-roll marker missing")
        self.assertIn("PREROLL_SAMPLES", self.script)
        self.assertIn("drain", self.script)

    def test_noise_gate_slider(self) -> None:
        self.assertIn('id="noiseGateSlider"', self.html)
        self.assertIn('for="noiseGateSlider"', self.html)
        self.assertIn("Adaptive noise gate", self.html)
        # Adaptive ambient-floor estimator must modulate the threshold.
        self.assertIn("gateNoiseFloor", self.script)
        tag = input_tag(self.html, "noiseGateSlider")
        self.assertIn('type="range"', tag)
        self.assertIn('min="0"', tag)
        self.assertIn('max="100"', tag)
        self.assertIn('value="0"', tag, "gate default must be 0 (continuous clean ASR stream)")

    def test_device_select(self) -> None:
        self.assertIn('id="audioInputSelect"', self.html)

    def test_rms_meter_and_canvas(self) -> None:
        self.assertIn('id="rmsMeter"', self.html)
        self.assertIn('id="rmsMeterFill"', self.html)
        self.assertIn('id="waveCanvas"', self.html)
        self.assertIn("requestAnimationFrame", self.script)
        self.assertIn("computeRms", self.script)

    # ---- orb five states -----------------------------------------------
    def test_five_orb_states_data_state_and_class(self) -> None:
        for state in ("idle", "listening", "thinking", "speaking", "barge-in"):
            self.assertIn(state, self.script, f"orb state missing in JS: {state}")
            self.assertIn(f'.orb[data-state="{state}"]', self.html,
                          f"orb CSS state missing: {state}")
        # States are mirrored onto is-<state> classes at runtime.
        self.assertIn("classList.toggle(`is-${name}`", self.script)
        self.assertIn('class="orb is-idle"', self.html)
        for label in ("Idle", "Listening", "Thinking", "Speaking", "Barge-In"):
            self.assertIn(label, self.script, f"orb label missing: {label}")
        self.assertIn("dataset.state", self.script)

    # ---- exact wire strings --------------------------------------------
    def test_required_wire_strings(self) -> None:
        required = (
            "input_audio_buffer.enroll_speaker",
            "0.72",
            "speaker.enrolled",
            "speaker.enroll_failed",
            "speaker.cleared",
            "speaker.rejected",
            "output_audio_buffer.playback_ack",
            "input_audio_buffer.speech_started",
            "response.cancelled",
            "audio.done",
        )
        for literal in required:
            self.assertIn(literal, self.html, f"required wire literal missing: {literal}")

    def test_session_update_shape_and_ready_gate(self) -> None:
        self.assertIn("type: 'session.update'", self.script)
        self.assertIn("input_audio_format: 'pcm16'", self.script)
        self.assertIn("type: 'server_vad'", self.script)
        self.assertIn("playback_ack: true", self.script)
        self.assertIn("transcription_session.updated", self.script)
        self.assertIn("input_audio_buffer.append", self.script)
        self.assertIn("audio: encodeBase64(bytes)", self.script)
        # Default ON omits the key; OFF emits false.
        self.assertIn("if (settings.echoSuppression === false) turnDetection.echo_suppression = false;",
                      self.script)

    def test_playback_ack_cursor_player_wiring(self) -> None:
        self.assertIn("source.onended = () =>", self.script)
        self.assertIn("stop(0)", self.script, "active sources must stop immediately")
        self.assertIn("acknowledgeFinalIfDrained", self.script)
        self.assertIn("this.sources.size !== 0", self.script)
        self.assertIn("text_cursor: textCursor", self.script)
        self.assertIn("response_id: responseId", self.script)

    def test_barge_in_and_hud_ids(self) -> None:
        self.assertIn('id="hudTtfa"', self.html)
        self.assertIn('id="hudCancelMs"', self.html)
        self.assertIn('id="hudBargeCount"', self.html)
        self.assertIn("[已打断]", self.script)
        self.assertIn("performBargeInCut", self.script)
        self.assertIn("Date.now() - startWall", self.script)

    def test_barge_in_counts_only_from_authoritative_cancel(self) -> None:
        # speech_started carries no response_id unless a response is interrupted;
        # the optimistic cut must be gated on audible sources and must not count.
        self.assertIn("interrupted_response_id", self.script)
        self.assertIn("performOptimisticSpeechCut", self.script)
        self.assertRegex(self.script, r"performOptimisticSpeechCut[\s\S]{0,400}sourcesCount\(\) === 0")
        # The authoritative count/badge path stays on response.cancelled.
        self.assertIn("case 'response.cancelled'", self.script)

    def test_silence_change_deferred_during_active_response(self) -> None:
        # The server rejects changed silence_ms while a turn is active and closes
        # the socket; the client must negotiate, defer, and flush at idle.
        self.assertIn("negotiatedSilenceMs", self.script)
        self.assertIn("pendingSilenceMs", self.script)
        self.assertIn("flushPendingSilence", self.script)
        self.assertIn("isSessionBusy", self.script)
        # Echo-only active updates replay the server-confirmed silence.
        self.assertRegex(self.script,
                         r"sendEchoSuppressionUpdate[\s\S]{0,300}silence_ms:\s*session\.negotiatedSilenceMs")

    def test_capture_generation_guards_start_stop_race(self) -> None:
        self.assertIn("captureGen", self.script)
        self.assertIn("handleCaptureTrackEnded", self.script)
        # Stale gUM continuations must release their own stream, not publish.
        self.assertIn("return 'stale'", self.script)

    # ---- settings -------------------------------------------------------
    def test_silence_range_and_voices(self) -> None:
        tag = input_tag(self.html, "silenceMs")
        self.assertTrue(tag, "silenceMs input missing")
        self.assertIn('min="400"', tag)
        self.assertIn('max="2000"', tag)
        self.assertIn('value="900"', tag)
        self.assertIn('value="vivian"', self.html)
        self.assertIn('value="ryan"', self.html)
        for token in ('id="voiceCustomInput"', 'id="maxTokensSelect"',
                      'value="128"', 'value="256"', 'value="512"', 'value="1024"',
                      'id="echoSuppressionToggle"', "checked"):
            self.assertIn(token, self.html, f"settings token missing: {token}")

    def test_ws_auto_discovery_path(self) -> None:
        self.assertIn("/v1/realtime", self.script)
        self.assertIn("intent=transcription", self.script)
        self.assertIn("model=", self.script)
        self.assertIn("inkling2-native", self.html)
        self.assertIn('id="wsUrlOverride"', self.html)
        self.assertIn('id="modelInput"', self.html)

    # ---- dedicated enrollment socket -----------------------------------
    def test_enrollment_uses_dedicated_socket(self) -> None:
        # One main socket plus at least one short-lived enrollment socket.
        self.assertGreaterEqual(self.script.count("new WebSocket("), 2)
        self.assertIn("enroll.socket = sock", self.script)
        self.assertIn("ENROLL_TIMEOUT_MS = 8000", self.script)
        self.assertIn("Server does not support voiceprint enrollment yet", self.script)
        self.assertIn("threshold: ENROLL_THRESHOLD", self.script)
        self.assertIn("ENROLL_SAMPLES", self.script)
        self.assertIn("48000", self.script)

    # ---- cleanup --------------------------------------------------------
    def test_stop_cleanup_keeps_shared_context(self) -> None:
        self.assertIn("function stopSession()", self.script)
        self.assertIn("ws.close()", self.script)
        self.assertIn("stopCapture()", self.script)
        self.assertIn("track.stop()", self.script)
        self.assertIn("audioCtx.suspend()", self.script)
        # The shared context must not be closed by session Stop.
        self.assertNotIn("audioCtx.close()", self.script)

    # ---- node syntax ----------------------------------------------------
    def test_inline_script_node_check(self) -> None:
        node = shutil.which("node")
        if not node:
            self.skipTest("node not installed")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "live-studio.js"
            path.write_text(self.script, encoding="utf-8")
            result = subprocess.run([node, "--check", str(path)],
                                    capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0,
                         f"node --check failed:\n{result.stderr[:2000]}")

    # ---- index.html link addition --------------------------------------
    def test_index_has_live_studio_link_and_keeps_key_ids(self) -> None:
        anchor = re.search(r"<a\b[^>]*class=\"live-studio-link\"[^>]*>.*?</a>",
                           self.index_html, re.S)
        self.assertIsNotNone(anchor, "index.html must contain a.live-studio-link")
        self.assertIn('href="live.html"', anchor.group(0))
        self.assertIn("Live Voice Studio", anchor.group(0))
        # Existing contract anchors must remain untouched.
        for element_id in ("realtimeToggle", "realtimeEchoSuppression",
                           "prompt", "send", "transcript"):
            self.assertIn(f'id="{element_id}"', self.index_html,
                          f"index.html lost key id: {element_id}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
