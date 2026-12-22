#!/usr/bin/env python3
"""30 FPS Showcase Video, GIF & Poster Compositor for Live Plants vs. Zombies (Level 1-8).

Reads ONLY the archived real CDP screencast frames (cdp_frames.json) and real
live telemetry (pvz_report.json) — zero simulated data, explicit playback speed
badges (1.0x REAL-TIME on opening, Final Huge Wave + Cherry Bomb 4-kill, and
Repeater Victory Unlock; 6.0x FAST-FORWARD on mid-game build-up).
"""
import bisect
import json
import math
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent.parent
RES_DIR = ROOT / "benchmarks" / "sky_showcases" / "results" / "pvz_hard_level1_8"
MEDIA_DIR = ROOT / "docs" / "media"
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

OUT_MP4 = MEDIA_DIR / "showcase_pvz_hard_1_8.mp4"
OUT_GIF = MEDIA_DIR / "showcase_pvz_hard_1_8.gif"
OUT_POSTER = MEDIA_DIR / "showcase_pvz_hard_1_8_poster.png"

OUT_W, OUT_H = 1920, 1080
FPS = 30

# Exact 1.5x upscale of 900x600 -> 1350x900 (zero aspect distortion)
GAME_W, GAME_H = 1350, 900
GAME_X, GAME_Y = 48, 120
PANEL_X = GAME_X + GAME_W + 36  # 1434
PANEL_W = OUT_W - PANEL_X - 42  # 444


def load_font(size: int, bold: bool = False, mono: bool = False):
    candidates = []
    if mono:
        candidates += [
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/SFNSMono.ttf",
        ]
    elif bold:
        candidates += [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    else:
        candidates += [
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    for p in candidates:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


F_HEADER = load_font(30, bold=True)
F_SUB = load_font(19)
F_TITLE_BIG = load_font(62, bold=True)
F_TITLE_SUB = load_font(28)
F_LABEL = load_font(15, bold=True)
F_VAL = load_font(34, bold=True)
F_MED = load_font(20, bold=True)
F_MONO = load_font(15, mono=True)
F_BADGE = load_font(17, bold=True)


def build_time_segments(total_dur: float) -> list[tuple[float, float, float, str]]:
    """Return list of (src_start, src_end, speed, label) segments."""
    segs = [
        (0.0, 21.0, 1.0, "1.0x REAL-TIME · OPENING"),
        (21.0, 226.0, 6.0, "6.0x FAST-FORWARD · 5-LANE FORTRESS BUILD"),
        (226.0, 250.0, 1.0, "1.0x REAL-TIME · FINAL HUGE WAVE & CHERRY BOMB"),
        (250.0, 259.0, 2.0, "2.0x · CLEANUP"),
        (259.0, total_dur, 1.0, "1.0x REAL-TIME · REPEATER UNLOCK VICTORY"),
    ]
    return [(a, min(b, total_dur), spd, lbl) for a, b, spd, lbl in segs if a < total_dur]


def map_video_time_to_source(
    v_t: float, segs: list[tuple[float, float, float, str]]
) -> tuple[float, float, str]:
    acc = 0.0
    for s0, s1, spd, lbl in segs:
        seg_v = (s1 - s0) / spd
        if v_t <= acc + seg_v:
            return s0 + (v_t - acc) * spd, spd, lbl
        acc += seg_v
    s0, s1, spd, lbl = segs[-1]
    return s1, spd, lbl


def render_title_card(report: dict[str, Any]) -> Image.Image:
    im = Image.new("RGB", (OUT_W, OUT_H), (12, 16, 22))
    d = ImageDraw.Draw(im)
    # Subtle grid accent
    for gx in range(0, OUT_W, 80):
        d.line([(gx, 0), (gx, OUT_H)], fill=(20, 27, 36), width=1)
    for gy in range(0, OUT_H, 80):
        d.line([(0, gy), (OUT_W, gy)], fill=(20, 27, 36), width=1)

    d.rounded_rectangle([120, 180, OUT_W - 120, OUT_H - 180], radius=24, fill=(18, 25, 34), outline=(45, 212, 191), width=2)
    d.text((190, 260), "UMMINFER · PURE-PIXEL REAL-TIME GAMEPLAY SHOWCASE", fill=(45, 212, 191), font=F_MED)
    d.text((190, 325), "Plants vs. Zombies · Level 1-8", fill=(248, 250, 252), font=F_TITLE_BIG)
    d.text(
        (190, 420),
        "DeepSeek-V4.1-Flash-1214 (4xH20 Pure C++/CUDA) · 100% Live Pixels · Zero DOM Cheats",
        fill=(148, 163, 184),
        font=F_TITLE_SUB,
    )

    pills = [
        "10 WAVES + HUGE FLAG WAVE",
        "6 PLANT SPECIES DEPLOYED",
        "CONEHEAD & BUCKETHEAD ZOMBIES",
        "5/5 LAWNMOWERS INTACT",
        f"{report['p50_ms']:.0f} ms MEDIAN DECISION",
    ]
    px = 190
    py = 520
    for pill in pills:
        bw = int(d.textlength(pill, font=F_BADGE)) + 32
        if px + bw > OUT_W - 180:
            px = 190
            py += 54
        d.rounded_rectangle([px, py, px + bw, py + 40], radius=10, fill=(28, 41, 56), outline=(56, 189, 248), width=1)
        d.text((px + 16, py + 10), pill, fill=(224, 242, 254), font=F_BADGE)
        px += bw + 14

    d.text(
        (190, 740),
        "1.0x real-time simulation · Full 5x9 lawn · Real cooldowns · Manual sun collection · Live Cherry Bomb 4-kill",
        fill=(100, 116, 139),
        font=F_SUB,
    )
    return im


def render_end_card(report: dict[str, Any], victory_img: Image.Image) -> Image.Image:
    im = Image.new("RGB", (OUT_W, OUT_H), (12, 16, 22))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([90, 90, OUT_W - 90, OUT_H - 90], radius=24, fill=(18, 25, 34), outline=(34, 197, 94), width=2)

    d.text((150, 145), "LEVEL 1-8 COMPLETE · REPEATER UNLOCKED", fill=(74, 222, 128), font=F_MED)
    d.text((150, 195), "100% Pure-Pixel Victory", fill=(248, 250, 252), font=F_TITLE_BIG)

    stats = [
        ("OUTCOME", "VICTORY (10/10 Waves)"),
        ("LAWNMOWERS INTACT", f"{report['final_state']['mowers_intact']} / 5 (Zero Breaches)"),
        ("PEAK PLANTS", f"{report['max_plants']} Plants (6 Species)"),
        ("DECISION LATENCY", f"{report['p50_ms']:.1f} ms p50 ({report['turns']} Turns)"),
        ("TOTAL LIVE TIME", f"{report['wall_s']:.1f} s @ 1.0x Game Speed"),
        ("CHERRY BOMB MOMENT", "Wave 10 Horde: 7 -> 3 Zombies (4-Kill)"),
    ]
    sy = 310
    for k, v in stats:
        d.text((150, sy), k, fill=(148, 163, 184), font=F_LABEL)
        d.text((150, sy + 22), v, fill=(241, 245, 249), font=F_MED)
        sy += 82

    # Embed real captured victory unlock screen on right
    thumb = victory_img.resize((720, 480), Image.Resampling.LANCZOS)
    im.paste(thumb, (OUT_W - 150 - 720, 260))
    d.rectangle([OUT_W - 150 - 720, 260, OUT_W - 150, 260 + 480], outline=(74, 222, 128), width=3)
    d.text((OUT_W - 150 - 720, 758), "Archived live frame · Zero DOM shortcuts · github.com/thinkseek/ummInfer", fill=(148, 163, 184), font=F_SUB)
    return im


def render_game_frame(
    game_im: Image.Image,
    src_t: float,
    speed: float,
    seg_label: str,
    cur_event: dict[str, Any] | None,
    recent_events: list[dict[str, Any]],
) -> Image.Image:
    im = Image.new("RGB", (OUT_W, OUT_H), (13, 18, 24))
    d = ImageDraw.Draw(im)

    # Top header bar
    d.text((GAME_X, 32), "ummInfer · DeepSeek-V4.1-Flash-1214 (4xH20 Pure C++/CUDA)", fill=(241, 245, 249), font=F_HEADER)
    d.text((GAME_X, 72), "Plants vs. Zombies Level 1-8 · 100% Pure-Pixel Vision · Zero DOM State · Zero Auto-Sun", fill=(148, 163, 184), font=F_SUB)

    # Speed badge top-right
    badge_bg = (22, 101, 52) if speed <= 1.05 else (146, 64, 14)
    badge_fg = (187, 247, 208) if speed <= 1.05 else (254, 243, 199)
    bw = int(d.textlength(seg_label, font=F_BADGE)) + 36
    bx = OUT_W - 42 - bw
    d.rounded_rectangle([bx, 38, bx + bw, 76], radius=10, fill=badge_bg)
    d.text((bx + 18, 47), seg_label, fill=badge_fg, font=F_BADGE)

    # Main game viewport (exact 1.5x upscale -> 1350x900)
    upscaled = game_im.resize((GAME_W, GAME_H), Image.Resampling.LANCZOS)
    im.paste(upscaled, (GAME_X, GAME_Y))
    d.rectangle([GAME_X - 2, GAME_Y - 2, GAME_X + GAME_W + 2, GAME_Y + GAME_H + 2], outline=(51, 65, 85), width=2)

    # Highlight Cherry Bomb 4-kill banner on Wave 10
    if 240.0 <= src_t <= 245.0:
        callout = "CHERRY BOMB DEPLOYED ON WAVE 10 HORDE — 4 ZOMBIES VAPORIZED (7 -> 3)!"
        cw = int(d.textlength(callout, font=F_MED)) + 36
        cx = GAME_X + (GAME_W - cw) // 2
        d.rounded_rectangle([cx, GAME_Y + 20, cx + cw, GAME_Y + 66], radius=12, fill=(185, 28, 28), outline=(254, 202, 202), width=2)
        d.text((cx + 18, GAME_Y + 32), callout, fill=(255, 255, 255), font=F_MED)

    # Right telemetry sidebar
    d.rounded_rectangle([PANEL_X, GAME_Y, PANEL_X + PANEL_W, GAME_Y + GAME_H], radius=16, fill=(20, 27, 37), outline=(38, 50, 66), width=1)

    wave_cur = cur_event["wave"] if cur_event else 0
    sun_cur = cur_event["sun"] if cur_event else 50
    plants_cur = cur_event["plants"] if cur_event else 0
    mowers_cur = cur_event["mowers_intact"] if cur_event else 5
    z_cur = cur_event["zombies_alive"] if cur_event else 0
    turn_cur = cur_event["turn"] if cur_event else 0
    lat_cur = cur_event["latency_ms"] if cur_event else 0.0
    pb = cur_event.get("plant_breakdown", {}) if cur_event else {}

    y = GAME_Y + 24
    d.text((PANEL_X + 24, y), "LIVE MATCH TELEMETRY", fill=(45, 212, 191), font=F_LABEL)
    d.text((PANEL_X + PANEL_W - 115, y), f"T+{src_t:5.1f}s", fill=(148, 163, 184), font=F_MONO)
    y += 34

    # 2x2 KPI cards
    kpis = [
        ("WAVE", f"{wave_cur} / 10", (56, 189, 248)),
        ("PLANTS", f"{plants_cur}", (74, 222, 128)),
        ("SUN", f"{sun_cur}", (250, 204, 21)),
        ("MOWERS", f"{mowers_cur} / 5", (248, 113, 113) if mowers_cur < 5 else (74, 222, 128)),
    ]
    cw = (PANEL_W - 60) // 2
    for idx, (k, v, col) in enumerate(kpis):
        kx = PANEL_X + 24 + (idx % 2) * (cw + 12)
        ky = y + (idx // 2) * 86
        d.rounded_rectangle([kx, ky, kx + cw, ky + 74], radius=10, fill=(15, 21, 30), outline=(42, 54, 71), width=1)
        d.text((kx + 14, ky + 10), k, fill=(148, 163, 184), font=F_LABEL)
        d.text((kx + 14, ky + 32), v, fill=col, font=F_VAL)
    y += 186

    # Active species breakdown
    d.text((PANEL_X + 24, y), "ACTIVE PLANT ROSTER", fill=(148, 163, 184), font=F_LABEL)
    y += 26
    species_labels = [
        ("oSunFlower", "Sunflower", (250, 204, 21)),
        ("oPeashooter", "Peashooter", (74, 222, 128)),
        ("oSnowPea", "Snow Pea", (56, 189, 248)),
        ("oWallNut", "Wall-nut", (217, 119, 6)),
        ("oPotatoMine", "Potato Mine", (244, 114, 182)),
        ("oCherryBomb", "Cherry Bomb", (248, 113, 113)),
    ]
    for key, label, col in species_labels:
        cnt = pb.get(key, 0)
        d.text((PANEL_X + 24, y), f"{label:<12}", fill=(203, 213, 225) if cnt else (71, 85, 105), font=F_MONO)
        bar_w = min(180, cnt * 16)
        if bar_w > 0:
            d.rounded_rectangle([PANEL_X + 160, y + 3, PANEL_X + 160 + bar_w, y + 16], radius=4, fill=col)
        d.text((PANEL_X + 355, y), str(cnt), fill=col if cnt else (71, 85, 105), font=F_MONO)
        y += 24

    y += 14
    d.line([(PANEL_X + 24, y), (PANEL_X + PANEL_W - 24, y)], fill=(38, 50, 66), width=1)
    y += 18

    # Live model status
    d.text((PANEL_X + 24, y), f"TURN #{turn_cur} · {lat_cur:.0f} ms · ZOMBIES: {z_cur}", fill=(56, 189, 248), font=F_MONO)
    y += 30
    d.text((PANEL_X + 24, y), "REAL-TIME MODEL ACTION STREAM", fill=(148, 163, 184), font=F_LABEL)
    y += 26

    for ev in recent_events[-11:]:
        cmds_txt = ", ".join(ev["cmds"]) if ev["cmds"] else "wait"
        if len(cmds_txt) > 22:
            cmds_txt = cmds_txt[:21] + "…"
        line = f"#{ev['turn']:03d} {ev['latency_ms']:4.0f}ms  {cmds_txt}"
        is_latest = cur_event is not None and ev["turn"] == cur_event["turn"]
        if is_latest:
            d.rounded_rectangle([PANEL_X + 18, y - 3, PANEL_X + PANEL_W - 18, y + 21], radius=6, fill=(30, 41, 59))
        d.text((PANEL_X + 26, y), line, fill=(248, 250, 252) if is_latest else (148, 163, 184), font=F_MONO)
        y += 27

    return im


def synthesize_audio(wav_path: Path, total_v_s: float, title_s: float, end_s: float, click_v_times: list[float], cherry_v_t: float | None):
    sr = 24000
    n = int(total_v_s * sr)
    buf = [0.0] * n

    def add_blip(t_s: float, freq: float, dur: float, amp: float, decay: float = 18.0):
        i0 = int(t_s * sr)
        cnt = int(dur * sr)
        for k in range(cnt):
            idx = i0 + k
            if 0 <= idx < n:
                tt = k / sr
                buf[idx] += amp * math.exp(-decay * tt) * math.sin(2.0 * math.pi * freq * tt)

    # Subtle tactile click ticks on real model actions (throttled)
    last_t = -1.0
    for ct in click_v_times:
        if ct - last_t < 0.14:
            continue
        last_t = ct
        add_blip(ct, 740.0, 0.035, 0.09, 45.0)

    # Cherry bomb bass boom on Wave 10
    if cherry_v_t is not None:
        add_blip(cherry_v_t, 95.0, 0.45, 0.35, 6.0)
        add_blip(cherry_v_t + 0.05, 160.0, 0.35, 0.22, 8.0)

    # Victory chord on end card
    end_t = total_v_s - end_s
    for idx, f in enumerate((523.25, 659.25, 783.99, 1046.5)):
        add_blip(end_t + idx * 0.11, f, 0.8, 0.14, 3.2)

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for s in buf:
            v = max(-1.0, min(1.0, s))
            frames += struct.pack("<h", int(v * 32767))
        wf.writeframes(bytes(frames))


def main():
    report = json.loads((RES_DIR / "pvz_report.json").read_text())
    cdp = json.loads((RES_DIR / "cdp_frames.json").read_text())
    frames_dir = Path(cdp["frames_dir"])
    frames = cdp["frames"]
    frame_times = [f["t"] for f in frames]
    total_src = float(cdp["duration_s"])
    timeline = report["timeline"]
    ev_times = [e["t_s"] for e in timeline]

    segs = build_time_segments(total_src)
    game_v_s = sum((s1 - s0) / spd for s0, s1, spd, _ in segs)
    title_s = 2.5
    end_s = 4.0
    total_v_s = title_s + game_v_s + end_s
    total_frames = int(round(total_v_s * FPS))
    print(f"Composing {total_v_s:.1f}s ({total_frames} frames @ {FPS}fps) from {len(frames)} real CDP frames...")

    # Save crisp poster from Wave 10 24-plant fortress
    poster_src = Image.open(RES_DIR / "key_wave10.jpg").convert("RGB")
    w10_ev = next((e for e in timeline if e["wave"] == 10), timeline[-1])
    w10_recent = [e for e in timeline if e["turn"] <= w10_ev["turn"]]
    poster_im = render_game_frame(
        poster_src, w10_ev["t_s"], 1.0, "1.0x REAL-TIME · FINAL HUGE WAVE (24 PLANTS)", w10_ev, w10_recent
    )
    poster_im.save(OUT_POSTER, optimize=True)
    print(f"Saved poster -> {OUT_POSTER}")

    # Compute click & cherry bomb video timestamps for subtle audio sync
    def src_to_video_t(st: float) -> float:
        acc = title_s
        for s0, s1, spd, _ in segs:
            if st <= s1:
                return acc + max(0.0, st - s0) / spd
            acc += (s1 - s0) / spd
        return acc

    click_v_times = [src_to_video_t(e["t_s"]) for e in timeline if e["cmds"]]
    cherry_ev = next((e for e in timeline if "oCherryBomb" in e.get("plant_breakdown", {})), None)
    cherry_v_t = src_to_video_t(cherry_ev["t_s"]) if cherry_ev else None

    wav_path = RES_DIR / "showcase_audio.wav"
    synthesize_audio(wav_path, total_v_s, title_s, end_s, click_v_times, cherry_v_t)

    title_im = render_title_card(report)
    victory_raw = Image.open(RES_DIR / "key_victory.jpg").convert("RGB")
    end_im = render_end_card(report, victory_raw)

    # Stream raw RGB24 frames directly to ffmpeg -> crisp H.264 MP4
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{OUT_W}x{OUT_H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "21",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "128k", "-shortest",
        str(OUT_MP4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    title_bytes = title_im.tobytes()
    end_bytes = end_im.tobytes()
    cached_src_idx = -1
    cached_src_im: Image.Image | None = None

    title_frames = int(round(title_s * FPS))
    game_frames = int(round(game_v_s * FPS))
    end_frames = total_frames - title_frames - game_frames

    for _ in range(title_frames):
        proc.stdin.write(title_bytes)

    for gf in range(game_frames):
        vt = gf / FPS
        st, spd, lbl = map_video_time_to_source(vt, segs)
        fi = max(0, min(len(frames) - 1, bisect.bisect_right(frame_times, st) - 1))
        if fi != cached_src_idx:
            cached_src_im = Image.open(frames_dir / frames[fi]["file"]).convert("RGB")
            cached_src_idx = fi
        ei = bisect.bisect_right(ev_times, st) - 1
        cur_ev = timeline[ei] if ei >= 0 else None
        recent = timeline[max(0, ei - 10):ei + 1] if ei >= 0 else []
        frame_im = render_game_frame(cached_src_im, st, spd, lbl, cur_ev, recent)
        proc.stdin.write(frame_im.tobytes())

    for _ in range(end_frames):
        proc.stdin.write(end_bytes)

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg MP4 encode failed with rc={rc}")
    print(f"Saved MP4 -> {OUT_MP4} ({OUT_MP4.stat().st_size / 1e6:.2f} MB)")

    # Generate compact high-FPS preview GIF (highlights: Wave 10 fortress + Cherry Bomb + Victory)
    gif_cmd = [
        "ffmpeg", "-y",
        "-ss", str(round(title_s + (21.0 / 1.0) + (205.0 / 6.0) - 2.0, 1)),
        "-t", "22",
        "-i", str(OUT_MP4),
        "-vf", "fps=10,scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
        str(OUT_GIF),
    ]
    subprocess.run(gif_cmd, check=True, stderr=subprocess.DEVNULL)
    print(f"Saved GIF -> {OUT_GIF} ({OUT_GIF.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
