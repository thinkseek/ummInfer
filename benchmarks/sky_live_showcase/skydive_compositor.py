#!/usr/bin/env python3
"""Skydive-grade 1x Real-Time Video + Audio Compositor for ummInfer Live Showcases.

Renders strictly 1.0x real-time 1280x720 @ 24fps MP4s from raw real-Chrome CDP
screencast frames + exact millisecond action/voice/latency logs:
  - Luminous cyan-to-indigo AI virtual cursor with fading 12-point comet trail
  - Dual expanding click ripples & precision corner-bracket target reticle
  - Translucent directional keycap flash badges for rapid keyboard control
  - Minimal frosted-glass top-right live pill (zero GPU/hardware clutter)
  - Frosted-glass bottom-center live voice capsule with real RMS waveform bars
  - Bit-exact synced audio mixing (real Chrome WebAudio + human voice prompts)
"""
import json
import math
import struct
import subprocess
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1280, 720
FPS = 24


def load_font(size: int, bold: bool = False):
    candidates = (
        [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/PingFang.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/PingFang.ttc",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_mono_font(size: int):
    for p in [
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Courier.ttc",
    ]:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return load_font(size, bold=True)


def synthesize_voice_wav(text: str, out_wav: Path, voice: str = "Samantha", rate: int = 192) -> float:
    """Synthesize a crisp, natural spoken voice prompt WAV (48kHz stereo) and return duration_s."""
    aiff = out_wav.with_suffix(".aiff")
    subprocess.run(
        ["say", "-v", voice, "-r", str(rate), "-o", str(aiff), text],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    # Warm subtle broadcast EQ + normalize to -14 LUFS feel
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(aiff),
            "-af",
            "highpass=f=85,lowpass=f=11000,volume=1.35,apad=pad_dur=0.05",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    aiff.unlink(missing_ok=True)
    with wave.open(str(out_wav), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def extract_wav_envelope(wav_path: Path, step_s: float = 1.0 / FPS):
    """Return normalized [0..1] RMS amplitude envelope sampled at video FPS."""
    if not wav_path.exists():
        return []
    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    samples = struct.unpack(f"<{nframes * nch}h", raw)
    mono = samples[0::nch]
    win = max(1, int(sr * step_s))
    env = []
    for i in range(0, len(mono), win):
        chunk = mono[i : i + win]
        if not chunk:
            break
        rms = math.sqrt(sum(s * s for s in chunk) / len(chunk)) / 32768.0
        env.append(min(1.0, rms * 5.2))
    return env


def generate_tactile_tick_wav(out_wav: Path, freq_hz: float = 1180.0, dur_ms: int = 24, gain: float = 0.14):
    """Generate a subtle crisp Apple-style tactile micro-click WAV (48kHz stereo)."""
    sr = 48000
    n = int(sr * dur_ms / 1000.0)
    frames = bytearray()
    for i in range(n):
        t = i / sr
        env = math.exp(-t * 175.0) * math.sin(math.pi * min(1.0, i / 12.0))
        val = int(max(-1.0, min(1.0, math.sin(2.0 * math.pi * freq_hz * t) * env * gain)) * 32767)
        frames += struct.pack("<hh", val, val)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))


def _ease_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 3


def sample_cursor_at(cursor_events, t: float):
    """Return interpolated (x, y) and recent trail list at wall-clock time t."""
    if not cursor_events:
        return None, []
    # Find last event <= t
    idx = -1
    for i, ev in enumerate(cursor_events):
        if ev["t"] <= t:
            idx = i
        else:
            break
    if idx < 0:
        return None, []

    cur = cursor_events[idx]
    # Fade cursor out only if idle > 4.5s
    if t - cur["t"] > 4.5 and (idx + 1 >= len(cursor_events) or cursor_events[idx + 1]["t"] - t > 0.25):
        return None, []

    def pos_at(ts: float):
        j = -1
        for k, e in enumerate(cursor_events):
            if e["t"] <= ts:
                j = k
            else:
                break
        if j < 0:
            return None
        e0 = cursor_events[j]
        if j + 1 < len(cursor_events):
            e1 = cursor_events[j + 1]
            dt = e1["t"] - e0["t"]
            # Smoothly glide during travel windows (up to 0.35s before next target)
            travel = min(0.28, max(0.05, dt))
            start_glide = e1["t"] - travel
            if ts >= start_glide and dt > 0.005:
                u = _ease_out_cubic((ts - start_glide) / travel)
                return (
                    e0["x"] + (e1["x"] - e0["x"]) * u,
                    e0["y"] + (e1["y"] - e0["y"]) * u,
                )
        return (e0["x"], e0["y"])

    p_now = pos_at(t)
    if p_now is None:
        return None, []
    trail = []
    for k in range(11, 0, -1):
        pt = pos_at(t - k * 0.016)
        if pt is not None:
            trail.append(pt)
    trail.append(p_now)
    return p_now, trail


def draw_skydive_cursor(overlay: Image.Image, pt, trail, clicking: bool = False):
    """Render luminous Skydive AI cursor + smooth fading comet trail onto RGBA overlay."""
    d = ImageDraw.Draw(overlay, "RGBA")
    if len(trail) >= 2:
        n = len(trail)
        for i in range(n - 1):
            frac = (i + 1) / float(n)
            x0, y0 = trail[i]
            x1, y1 = trail[i + 1]
            if math.hypot(x1 - x0, y1 - y0) > 420:
                continue
            w = max(2, int(2 + frac * 7))
            col = (56, 215, 250, int(14 + frac * 115))
            d.line([(x0, y0), (x1, y1)], fill=col, width=w)

    x, y = pt
    # Soft outer cyan-indigo aura
    r_glow = 24 if clicking else 18
    for r_step, alpha in [(r_glow, 38), (int(r_glow * 0.68), 75)]:
        d.ellipse(
            [(x - r_step, y - r_step), (x + r_step, y + r_step)],
            fill=(34, 211, 238, alpha),
        )
    # Crisp ring
    r_ring = 14 if clicking else 10
    d.ellipse(
        [(x - r_ring, y - r_ring), (x + r_ring, y + r_ring)],
        fill=(14, 165, 233, 72 if clicking else 44),
        outline=(56, 232, 255, 245),
        width=3 if clicking else 2,
    )
    # Hot white center dot
    d.ellipse([(x - 3.5, y - 3.5), (x + 3.5, y + 3.5)], fill=(255, 255, 255, 255))


def draw_click_ripple(overlay: Image.Image, x: float, y: float, age: float):
    """Render expanding cyan-to-rose click ripple + Skydive corner-bracket reticle."""
    if age < 0.0 or age > 0.38:
        return
    u = age / 0.38
    ease = _ease_out_cubic(u)
    alpha = int((1.0 - u) * 235)
    d = ImageDraw.Draw(overlay, "RGBA")
    r1 = 10 + ease * 26
    r2 = 6 + ease * 16
    d.ellipse([(x - r1, y - r1), (x + r1, y + r1)], outline=(56, 226, 255, alpha), width=3)
    d.ellipse([(x - r2, y - r2), (x + r2, y + r2)], outline=(244, 63, 94, int(alpha * 0.85)), width=2)
    # Precision corner brackets fading out
    if u < 0.72:
        ba = int((1.0 - u / 0.72) * 215)
        b = 14 + ease * 8
        bl = 6
        c = (56, 232, 255, ba)
        for sx, sy in [(-1, -1), (1, -1), (-1, 1), (1, 1)]:
            cx, cy = x + sx * b, y + sy * b
            d.line([(cx, cy), (cx - sx * bl, cy)], fill=c, width=2)
            d.line([(cx, cy), (cx, cy - sy * bl)], fill=c, width=2)


def draw_top_pill(
    overlay: Image.Image,
    model_label: str,
    step_ms: float | None,
    steer_age: float | None,
    score_badge: str | None = None,
    pill_anchor: str = "top-right",
):
    """Minimal frosted-glass floating pill (ZERO hardware/GPU specs, zero app overlap)."""
    d = ImageDraw.Draw(overlay, "RGBA")
    f_lbl = load_font(12, bold=True)
    f_mono = load_mono_font(11)

    is_steer = steer_age is not None and 0.0 <= steer_age <= 2.4
    parts = [("●", (52, 211, 153, 255) if not is_steer else (251, 191, 36, 255), f_lbl)]
    parts.append(("Sky · 1×", (248, 250, 252, 245), f_lbl))
    parts.append(("·", (148, 163, 184, 190), f_lbl))
    parts.append((model_label, (125, 211, 252, 245), f_mono))
    if step_ms is not None and step_ms > 0:
        parts.append(("·", (148, 163, 184, 190), f_lbl))
        ms_col = (52, 211, 153, 255) if step_ms <= 650 else (186, 230, 253, 245)
        parts.append((f"{int(round(step_ms))} ms", ms_col, f_mono))
    if score_badge:
        parts.append(("·", (148, 163, 184, 190), f_lbl))
        parts.append((score_badge, (253, 224, 71, 255), f_mono))
    if is_steer:
        parts.append(("LIVE STEER", (52, 211, 153, 255), f_mono))

    pad_x = 12
    gap = 6
    widths = [d.textbbox((0, 0), txt, font=fn)[2] for txt, _, fn in parts]
    total_w = pad_x * 2 + sum(widths) + gap * (len(parts) - 1)
    pill_h = 30
    if pill_anchor == "top-left-offset":
        x0 = 116
        y0 = 16
    elif pill_anchor == "top-left":
        x0 = 18
        y0 = 14
    elif pill_anchor == "bottom-left":
        x0 = 18
        y0 = H - 46
    else:
        x0 = W - 16 - total_w
        y0 = 14
    x1 = x0 + total_w
    y1 = y0 + pill_h

    border = (52, 211, 153, 225) if is_steer else (255, 255, 255, 52)
    d.rounded_rectangle([(x0, y0), (x1, y1)], radius=15, fill=(10, 14, 24, 216), outline=border, width=2 if is_steer else 1)

    cx = x0 + pad_x
    for (txt, col, fn), tw in zip(parts, widths):
        bb = d.textbbox((0, 0), txt, font=fn)
        th = bb[3] - bb[1]
        ty = y0 + (pill_h - th) // 2 - bb[1]
        d.text((cx, ty), txt, fill=col, font=fn)
        cx += tw + gap


def draw_voice_capsule(overlay: Image.Image, text: str, level: float, is_interrupt: bool, alpha_scale: float):
    """Sleek Apple/Skydive glassmorphic voice waveform + live caption capsule at bottom-center."""
    if alpha_scale <= 0.02 or not text:
        return
    d = ImageDraw.Draw(overlay, "RGBA")
    f_tag = load_mono_font(11)
    f_txt = load_font(15, bold=True)

    tag = "LIVE INTERRUPT" if is_interrupt else "VOICE"
    tag_col = (52, 211, 153, int(255 * alpha_scale)) if is_interrupt else (56, 215, 250, int(255 * alpha_scale))
    tag_w = d.textbbox((0, 0), tag, font=f_tag)[2]
    txt_bb = d.textbbox((0, 0), text, font=f_txt)
    txt_w = txt_bb[2] - txt_bb[0]
    txt_h = txt_bb[3] - txt_bb[1]

    bars_w = 34
    pad_x = 18
    pill_w = min(W - 80, pad_x * 2 + bars_w + 12 + tag_w + 12 + txt_w)
    pill_h = 46
    x0 = (W - pill_w) // 2
    y1 = H - 16
    y0 = y1 - pill_h

    bg_a = int(222 * alpha_scale)
    bd_col = (52, 211, 153, int(215 * alpha_scale)) if is_interrupt else (56, 215, 250, int(175 * alpha_scale))
    d.rounded_rectangle([(x0, y0), (x0 + pill_w, y1)], radius=23, fill=(9, 14, 24, bg_a), outline=bd_col, width=2)

    # 7 animated live voice waveform bars
    weights = [0.42, 0.78, 1.0, 0.86, 0.94, 0.65, 0.38]
    bx = x0 + pad_x
    cy = y0 + pill_h // 2
    eff = max(0.18, min(1.0, level))
    for i, wv in enumerate(weights):
        bh = int(5 + eff * wv * 20)
        d.rounded_rectangle(
            [(bx + i * 5, cy - bh // 2), (bx + i * 5 + 3, cy + bh // 2)],
            radius=2,
            fill=tag_col,
        )

    tx_tag = bx + bars_w + 10
    tb = d.textbbox((0, 0), tag, font=f_tag)
    d.text((tx_tag, y0 + (pill_h - (tb[3] - tb[1])) // 2 - tb[1]), tag, fill=tag_col, font=f_tag)

    tx_main = tx_tag + tag_w + 12
    d.text(
        (tx_main, y0 + (pill_h - txt_h) // 2 - txt_bb[1]),
        text,
        fill=(248, 250, 252, int(250 * alpha_scale)),
        font=f_txt,
    )


def draw_key_badge(overlay: Image.Image, key_label: str, age: float):
    """Crisp floating directional keycap flash in bottom-right for 2048/hotkey reflex demos."""
    if age < 0.0 or age > 0.42:
        return
    u = age / 0.42
    a = int((1.0 - u * u) * 235)
    d = ImageDraw.Draw(overlay, "RGBA")
    f_key = load_font(24, bold=True)
    x1, y1 = W - 26, H - 72
    x0, y0 = x1 - 54, y1 - 54
    d.rounded_rectangle([(x0, y0), (x1, y1)], radius=14, fill=(14, 20, 34, a), outline=(56, 226, 255, a), width=2)
    bb = d.textbbox((0, 0), key_label, font=f_key)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    d.text((x0 + (54 - tw) // 2 - bb[0], y0 + (54 - th) // 2 - bb[1]), key_label, fill=(255, 255, 255, a), font=f_key)


def composite_showcase(
    session_dir: Path,
    out_mp4: Path,
    model_label: str,
    chrome_audio_webm: Path | None = None,
    use_tactile_ticks: bool = False,
    pill_anchor: str = "top-right",
):
    """Render 1.0x real-time 24fps MP4 with Skydive HUD + synced real audio."""
    meta = json.loads((session_dir / "timeline.json").read_text(encoding="utf-8"))
    raw_frames = meta["frames"]  # list of {"t": float, "file": str}
    if not raw_frames:
        raise RuntimeError(f"No frames in {session_dir}")

    duration_s = float(meta["duration_s"])
    cursor_events = meta.get("cursor_events", [])
    click_events = meta.get("click_events", [])
    key_events = meta.get("key_events", [])
    voice_events = meta.get("voice_events", [])
    step_events = meta.get("step_events", [])
    score_events = meta.get("score_events", [])

    # Pre-load voice envelopes
    for ve in voice_events:
        wav_p = session_dir / ve["wav"]
        ve["_env"] = extract_wav_envelope(wav_p, 1.0 / FPS)

    n_out = max(1, int(math.ceil(duration_s * FPS)))
    frames_dir = session_dir / "frames"

    # Prepare audio track (real Chrome WebAudio + voice prompts + optional tactile clicks)
    audio_mix = session_dir / "mixed_audio.m4a"
    inputs = ["-f", "lavfi", "-t", f"{duration_s:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]
    filter_parts = []
    mix_labels = ["[0:a]"]
    inp_idx = 1

    if chrome_audio_webm and chrome_audio_webm.exists() and chrome_audio_webm.stat().st_size > 1000:
        inputs += ["-i", str(chrome_audio_webm)]
        audio_offset_ms = max(0, int(round(float(meta.get("chrome_audio_offset_s", 0.0)) * 1000.0)))
        filter_parts.append(
            f"[{inp_idx}:a]aresample=48000,aformat=channel_layouts=stereo,volume=1.45,adelay={audio_offset_ms}|{audio_offset_ms}[ca]"
        )
        mix_labels.append("[ca]")
        inp_idx += 1

    for vi, ve in enumerate(voice_events):
        wav_p = session_dir / ve["wav"]
        if wav_p.exists():
            delay_ms = max(0, int(round(float(ve["t"]) * 1000.0)))
            inputs += ["-i", str(wav_p)]
            filter_parts.append(f"[{inp_idx}:a]volume=1.18,adelay={delay_ms}|{delay_ms}[v{vi}]")
            mix_labels.append(f"[v{vi}]")
            inp_idx += 1

    if use_tactile_ticks and (key_events or click_events):
        tick_wav = session_dir / "_tick.wav"
        generate_tactile_tick_wav(tick_wav, freq_hz=1240.0, dur_ms=22, gain=0.12)
        ev_times = [e["t"] for e in (key_events or click_events)][:60]
        if ev_times:
            # Synthesize sparse tactile clicks track in Python (fast, clean, zero ffmpeg graph bloat)
            sr = 48000
            total_samps = int((duration_s + 0.2) * sr)
            with wave.open(str(tick_wav), "rb") as wf:
                t_raw = wf.readframes(wf.getnframes())
            t_samps = struct.unpack(f"<{len(t_raw)//2}h", t_raw)
            buf = [0] * (total_samps * 2)
            for et in ev_times:
                off = int(et * sr) * 2
                for k, v in enumerate(t_samps):
                    pos = off + k
                    if 0 <= pos < len(buf):
                        buf[pos] = max(-32767, min(32767, buf[pos] + v))
            ticks_full = session_dir / "_ticks_full.wav"
            with wave.open(str(ticks_full), "wb") as wf:
                wf.setnchannels(2)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(struct.pack(f"<{len(buf)}h", *buf))
            inputs += ["-i", str(ticks_full)]
            filter_parts.append(f"[{inp_idx}:a]volume=0.85[tk]")
            mix_labels.append("[tk]")
            inp_idx += 1

    amix_str = "".join(mix_labels) + f"amix=inputs={len(mix_labels)}:duration=first:dropout_transition=0:normalize=0,alimiter=limit=0.95[aout]"
    filter_complex = ";".join(filter_parts + [amix_str])
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            *inputs,
            "-filter_complex",
            filter_complex,
            "-map",
            "[aout]",
            "-t",
            f"{duration_s:.3f}",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            str(audio_mix),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Stream composited RGB frames directly into ffmpeg x264 + mux synced audio
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-i",
        str(audio_mix),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-shortest",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    f_idx = 0
    cached_idx = -1
    cached_img = None

    for fi in range(n_out):
        t = fi / float(FPS)
        while f_idx + 1 < len(raw_frames) and raw_frames[f_idx + 1]["t"] <= t:
            f_idx += 1
        if f_idx != cached_idx:
            im = Image.open(frames_dir / raw_frames[f_idx]["file"]).convert("RGB")
            if im.size != (W, H):
                im = im.resize((W, H), Image.Resampling.LANCZOS)
            cached_img = im
            cached_idx = f_idx

        base = cached_img.convert("RGBA")
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))

        # Active click ripples
        clicking_now = False
        for ce in click_events:
            age = t - ce["t"]
            if 0.0 <= age <= 0.38:
                draw_click_ripple(ov, ce["x"], ce["y"], age)
                if age <= 0.12:
                    clicking_now = True

        # Luminous AI cursor + comet trail
        pt, trail = sample_cursor_at(cursor_events, t)
        if pt is not None:
            draw_skydive_cursor(ov, pt, trail, clicking=clicking_now)

        # Latest key flash badge
        for ke in reversed(key_events):
            age = t - ke["t"]
            if 0.0 <= age <= 0.42:
                draw_key_badge(ov, ke["label"], age)
                break

        # Latest reflex latency & score badge
        cur_ms = None
        for se in step_events:
            if se["t"] <= t:
                cur_ms = se["step_ms"]
            else:
                break
        cur_score = None
        for sce in score_events:
            if sce["t"] <= t:
                cur_score = sce["text"]
            else:
                break

        # Active voice capsule & interrupt flash
        steer_age = None
        for ve in voice_events:
            t0 = float(ve["t"])
            dur = float(ve["dur"])
            if ve.get("interrupt") and t >= t0:
                steer_age = t - t0
            fade_end = t0 + dur + 1.1
            if t0 - 0.12 <= t <= fade_end:
                if t < t0:
                    a_s = (t - (t0 - 0.12)) / 0.12
                elif t <= t0 + dur + 0.55:
                    a_s = 1.0
                else:
                    a_s = max(0.0, 1.0 - (t - (t0 + dur + 0.55)) / 0.55)
                env = ve.get("_env", [])
                ei = int((t - t0) * FPS)
                lvl = env[ei] if 0 <= ei < len(env) else (0.15 if t < t0 + dur else 0.0)
                draw_voice_capsule(ov, ve["caption"], lvl, bool(ve.get("interrupt")), a_s)
                break

        draw_top_pill(ov, model_label=model_label, step_ms=cur_ms, steer_age=steer_age, score_badge=cur_score, pill_anchor=pill_anchor)

        comp = Image.alpha_composite(base, ov).convert("RGB")
        proc.stdin.write(comp.tobytes())

    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg exited with {ret}")
    return out_mp4
