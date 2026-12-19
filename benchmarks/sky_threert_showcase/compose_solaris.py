#!/usr/bin/env python3
"""Borderless full-bleed 1080p cut of the live Solaris Run session.

Every frame is the renderer's own 1920x1080 frame. Overlays are kept small: a single stats line at the top left,
and a bottom-right stack of real events (the user's messages and the model's actual key presses with their
measured latency). No window chrome, no panels, nothing invented.
"""
import json
import math
import os
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
SRC = Path(os.environ.get(
    "SOLARIS_OUT",
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/solaris_live",
))
MEDIA = HERE.parent.parent / "docs/media"
W, H, FPS = 1920, 1080, 30
CREAM = (250, 243, 230)
INK = (34, 26, 20)
TERRACOTTA = (206, 92, 56)
BRASS = (226, 182, 96)


def font(names, size):
    for n in names:
        for d in ("/System/Library/Fonts/", "/System/Library/Fonts/Supplemental/", "/Library/Fonts/"):
            p = Path(d) / n
            if p.exists():
                try:
                    return ImageFont.truetype(str(p), size)
                except Exception:
                    pass
    return ImageFont.load_default()


SERIF_BIG = font(["Baskerville.ttc", "NewYork.ttf", "Georgia.ttf"], 76)
SERIF_MID = font(["Baskerville.ttc", "NewYork.ttf", "Georgia.ttf"], 34)
SANS = font(["Avenir Next.ttc", "Avenir.ttc", "HelveticaNeue.ttc"], 26)
SANS_SM = font(["Avenir Next.ttc", "Avenir.ttc", "HelveticaNeue.ttc"], 21)

ARROW = {"left": "\u2190  left", "right": "right  \u2192", "jump": "\u2191  jump", "escalate": "h  faster", "wait": "\u00b7 wait", "none": "\u00b7"}


def ease(u):
    u = max(0.0, min(1.0, u))
    return u * u * (3 - 2 * u)


def shadow_text(d, xy, text, f, fill, alpha=1.0, blur_layer=None):
    x, y = xy
    d.text((x + 2, y + 2), text, font=f, fill=(0, 0, 0, int(110 * alpha)))
    d.text((x, y), text, font=f, fill=fill + (int(255 * alpha),))


def bubble(d, right, bottom, label, text, accent, alpha):
    pad = 18
    lw = d.textlength(label, font=SANS_SM) if label else 0
    tw = d.textlength(text, font=SANS)
    w = int(pad * 2 + tw + (lw + 14 if label else 0))
    h = 52
    x0, y0 = right - w, bottom - h
    d.rounded_rectangle([x0, y0, right, bottom], radius=26, fill=INK + (int(168 * alpha),))
    x = x0 + pad
    if label:
        d.text((x, y0 + 15), label, font=SANS_SM, fill=accent + (int(255 * alpha),))
        x += lw + 14
    d.text((x, y0 + 11), text, font=SANS, fill=CREAM + (int(250 * alpha),))
    return h


def wrap(text, f, width, d):
    words, lines, cur = text.split(), [], ""
    for w_ in words:
        nxt = (cur + " " + w_).strip()
        if d.textlength(nxt, font=f) > width and cur:
            lines.append(cur)
            cur = w_
        else:
            cur = nxt
    if cur:
        lines.append(cur)
    return lines


def overlay(t, rep, st, items):
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov, "RGBA")

    # Opening title, bottom left
    if t < 4.0:
        a = ease(t / 0.6) * ease((4.0 - t) / 0.8)
        shadow_text(d, (90, H - 230), "Solaris Run", SERIF_BIG, CREAM, a)
        shadow_text(d, (94, H - 140), "played live by DeepSeek-V4.1  \u00b7  every frame path-traced in ThreeRT", SERIF_MID, CREAM, a)

    # Stats line, top left (no panel)
    if t >= 1.0:
        a = ease(t - 1.0)
        line = f"rings {st['rings']} / {rep['rings_total']}     rows {st['passed']} / 50     hits {st['hits']}"
        shadow_text(d, (64, 48), line, SANS, CREAM, a)
        shadow_text(d, (64, 84), f"DeepSeek-V4.1 on H20  \u00b7  {rep['latency_ms_p50'] / 1000:.2f} s per decision (median)", SANS_SM, CREAM, a * 0.85)

    # Bottom-right event stack (newest at the bottom)
    live = []
    for it in items:
        age = t - it["t"]
        if 0 <= age <= it["life"]:
            live.append((it, age))
    live = live[-5:]
    bottom = H - 56
    for it, age in reversed(live):
        a = ease(age / 0.18) * ease((it["life"] - age) / 0.5)
        if it["who"] == "you":
            lines = wrap(it["text"], SANS, 620, d)
            h = 30 + 36 * len(lines) + 14
            x0 = W - 64 - 700
            d.rounded_rectangle([x0, bottom - h, W - 64, bottom], radius=24, fill=INK + (int(176 * a),))
            d.text((x0 + 22, bottom - h + 14), "you", font=SANS_SM, fill=TERRACOTTA + (int(255 * a),))
            for i, ln in enumerate(lines):
                d.text((x0 + 22, bottom - h + 40 + i * 36), ln, font=SANS, fill=CREAM + (int(250 * a),))
        else:
            h = bubble(d, W - 64, bottom, "model", it["text"], BRASS, a)
        bottom -= h + 12
    return ov


def end_card(base, rep, a):
    img = base.filter(ImageFilter.GaussianBlur(10)).convert("RGBA")
    img = Image.alpha_composite(img, Image.new("RGBA", (W, H), (30, 22, 16, int(150 * a))))
    d = ImageDraw.Draw(img, "RGBA")
    lines = [
        (SERIF_BIG, "Solaris Run"),
        (SERIF_MID, f"{rep['rows_cleared']} of 50 rows clean  \u00b7  {rep['rings']} of {rep['rings_total']} rings  \u00b7  {rep['hits']} hits"),
        (SERIF_MID, f"{rep['turns']} live decisions in {rep['game_seconds']:.0f} s, the world never paused for the model"),
        (SANS, "ummInfer  \u00b7  DeepSeek-V4.1 on H20  \u00b7  ThreeRT path tracing  \u00b7  github.com/thinkseek/ummInfer"),
    ]
    y = 360
    for f, s in lines:
        w = d.textlength(s, font=f)
        d.text(((W - w) / 2, y), s, font=f, fill=CREAM + (int(255 * a),))
        y += 110 if f is SERIF_BIG else 70
    return img


def tone(sr, dur, f0, f1=None, decay=8.0, amp=0.3):
    n = int(sr * dur)
    t = np.arange(n) / sr
    f = f0 if f1 is None else f0 + (f1 - f0) * t / dur
    ph = 2 * np.pi * np.cumsum(np.full(n, f) if np.isscalar(f) else f) / sr
    return amp * np.sin(ph) * np.exp(-t * decay)


def audio(rep, total_s, path):
    sr = 48000
    mix = np.zeros(int(total_s * sr) + sr, dtype=np.float32)
    rng = np.random.default_rng(3)
    wind = rng.normal(0, 1, len(mix)).astype(np.float32)
    k = np.ones(400) / 400
    wind = np.convolve(wind, k, mode="same") * 0.6
    mix += wind * 0.05

    def add(ts, sig):
        i = int(ts * sr)
        if 0 <= i < len(mix):
            j = min(len(mix), i + len(sig))
            mix[i:j] += sig[: j - i]

    for ev in rep["game_events"]:
        ts = ev["frame"] / FPS
        e = ev.get("event")
        if e == "ring":
            add(ts, tone(sr, 0.35, 1318.5, decay=11, amp=0.12) + tone(sr, 0.35, 1975.5, decay=13, amp=0.06))
        elif e == "hit":
            add(ts, tone(sr, 0.4, 120, 55, decay=9, amp=0.5))
        elif e == "cmd" and ev.get("cmd") == "jump":
            add(ts, tone(sr, 0.25, 300, 700, decay=10, amp=0.10))
        elif e == "goal":
            for i, f in enumerate([523.25, 659.25, 783.99, 1046.5]):
                add(ts + i * 0.12, tone(sr, 1.2, f, decay=2.5, amp=0.12))
    mix = np.tanh(mix)
    pcm = (mix[: int(total_s * sr)] * 32767 * 0.9).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main():
    rep = json.loads((SRC / "solaris_timeline.json").read_text())
    frames = sorted((SRC / "frames").glob("f_*.png"))
    n_end = 4 * FPS
    total = len(frames) + n_end

    # Per-frame game state from the event log
    states, cur, evs, ei = [], {"rings": 0, "passed": 0, "hits": 0}, rep["game_events"], 0
    for i in range(len(frames)):
        while ei < len(evs) and evs[ei]["frame"] <= i:
            cur = {k: evs[ei].get(k, cur[k]) for k in cur}
            ei += 1
        states.append(dict(cur))

    items = [{"t": dlg["t"], "who": "you", "text": dlg["text"], "life": 7.0} for dlg in rep["dialogue"]]
    for tl in rep["turn_log"]:
        acts = [a for a in tl["actions"] if a not in ("none",)]
        if not acts:
            continue
        label = "  ".join(ARROW.get(a, a) for a in acts)
        items.append({"t": tl["t_act"], "who": "model", "text": f"{label}     {tl['latency_ms'] / 1000:.2f} s", "life": 2.6})
    items.sort(key=lambda x: x["t"])

    wav = SRC / "solaris_audio.wav"
    audio(rep, total / FPS, wav)
    out = MEDIA / "umminfer_realtime_demo.mp4"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
                           "-i", "-", "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
                           "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", str(out)],
                          stdin=subprocess.PIPE)
    poster_at = int(len(frames) * 0.55)
    for i, fp in enumerate(frames):
        img = Image.open(fp).convert("RGBA")
        img = Image.alpha_composite(img, overlay(i / FPS, rep, states[i], items))
        ff.stdin.write(img.convert("RGB").tobytes())
        if i == poster_at:
            img.convert("RGB").save(MEDIA / "umminfer_realtime_demo_poster.png", optimize=True)
    last = Image.open(frames[-1]).convert("RGB")
    for k in range(n_end):
        ff.stdin.write(end_card(last, rep, ease(k / 18)).convert("RGB").tobytes())
    ff.stdin.close()
    if ff.wait() != 0:
        raise SystemExit("ffmpeg failed")

    t0 = max(0.0, poster_at / FPS - 3.0)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0:.2f}", "-t", "6", "-i", str(out), "-vf",
                    "fps=12,scale=840:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer:bayer_scale=3",
                    str(MEDIA / "umminfer_realtime_demo.gif")], check=True)
    audit = SRC / "audit"
    audit.mkdir(exist_ok=True)
    for name, ts in [("01_title", 2.0), ("02_early", 20.0), ("03_mid", total / FPS * 0.5), ("04_late", total / FPS - 12), ("05_end", total / FPS - 1.5)]:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{ts:.2f}", "-i", str(out), "-frames:v", "1", str(audit / f"{name}.png")], check=True)
    print(f"{out} ({total / FPS:.1f}s)")


if __name__ == "__main__":
    main()
