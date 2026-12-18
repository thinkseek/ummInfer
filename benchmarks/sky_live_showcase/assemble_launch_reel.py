#!/usr/bin/env python3
"""Assemble the 100% 1x Real-Time Flagship Launch Reel, Standalone Clips, GIF & Hero Poster.

Zero hardware/GPU/SM specs anywhere. Strictly 1.0x real-time playback on all live actions.
"""
import subprocess
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path("/Users/bytedance/code/ummInfer")
MEDIA = REPO / "docs/media"
MEDIA.mkdir(parents=True, exist_ok=True)
SRC = Path(
    "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/sky_live_showcase"
)
WORK = SRC / "_reel_work"
WORK.mkdir(parents=True, exist_ok=True)

W, H, FPS = 1280, 720, 24


def load_font(size: int, bold: bool = False):
    cands = (
        ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]
        if bold
        else ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Supplemental/Arial.ttf"]
    )
    for p in cands:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def load_mono(size: int):
    for p in ["/System/Library/Fonts/SFNSMono.ttf", "/System/Library/Fonts/Menlo.ttc"]:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return load_font(size, bold=True)


def make_card_mp4(out_mp4: Path, eyebrow: str, title: str, subtitle: str, footer: str = "", dur_s: float = 1.6):
    """Generate a sleek Apple-Keynote dark transition/end card MP4 with silent 48kHz stereo audio."""
    img = Image.new("RGB", (W, H), (8, 12, 22))
    d = ImageDraw.Draw(img, "RGBA")

    # Smooth silky radial glow behind center (zero stepped banding)
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow, "RGBA")
    gd.ellipse([(W // 2 - 340, H // 2 - 260), (W // 2 + 340, H // 2 + 260)], fill=(34, 211, 238, 42))
    glow = glow.filter(ImageFilter.GaussianBlur(95))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    d = ImageDraw.Draw(img, "RGBA")

    f_eye = load_mono(17)
    f_title = load_font(48, bold=True)
    f_sub = load_font(22, bold=False)
    f_foot = load_mono(18)

    def center_text(y, txt, font, fill):
        bb = d.textbbox((0, 0), txt, font=font)
        tw = bb[2] - bb[0]
        d.text(((W - tw) // 2 - bb[0], y), txt, fill=fill, font=font)

    # Top accent pill for eyebrow
    if eyebrow:
        bb = d.textbbox((0, 0), eyebrow, font=f_eye)
        ew, eh = bb[2] - bb[0], bb[3] - bb[1]
        pw, ph = ew + 34, eh + 16
        px0, py0 = (W - pw) // 2, H // 2 - 118
        d.rounded_rectangle([(px0, py0), (px0 + pw, py0 + ph)], radius=ph // 2, fill=(14, 165, 233, 38), outline=(56, 226, 255, 160), width=1)
        d.text((px0 + 17 - bb[0], py0 + 8 - bb[1]), eyebrow, fill=(125, 211, 252, 255), font=f_eye)

    center_text(H // 2 - 54, title, f_title, (248, 250, 252, 255))
    if subtitle:
        center_text(H // 2 + 18, subtitle, f_sub, (148, 163, 184, 255))
    if footer:
        center_text(H // 2 + 88, footer, f_foot, (52, 211, 153, 255))

    png = out_mp4.with_suffix(".png")
    img.save(png)
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-loop", "1", "-t", f"{dur_s:.2f}", "-i", str(png),
            "-f", "lavfi", "-t", f"{dur_s:.2f}", "-i", "anullsrc=r=48000:cl=stereo",
            "-vf", f"fps={FPS},fade=t=in:st=0:d=0.22,fade=t=out:st={max(0.1, dur_s-0.25):.2f}:d=0.25",
            "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-shortest", str(out_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def cut_segment(src_mp4: Path, out_mp4: Path, start_s: float, end_s: float, fade_in: float = 0.0, fade_out: float = 0.0):
    dur = max(0.2, end_s - start_s)
    vf = [f"fps={FPS}", f"scale={W}:{H}"]
    af = ["aresample=48000", "aformat=channel_layouts=stereo"]
    if fade_in > 0:
        vf.append(f"fade=t=in:st=0:d={fade_in:.2f}")
        af.append(f"afade=t=in:st=0:d={fade_in:.2f}")
    if fade_out > 0:
        vf.append(f"fade=t=out:st={max(0.05, dur - fade_out):.2f}:d={fade_out:.2f}")
        af.append(f"afade=t=out:st={max(0.05, dur - fade_out):.2f}:d={fade_out:.2f}")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-ss", f"{start_s:.3f}", "-t", f"{dur:.3f}", "-i", str(src_mp4),
            "-vf", ",".join(vf),
            "-af", ",".join(af),
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def concat_mp4s(parts: list[Path], out_mp4: Path, crf: int = 21):
    # Re-encode smoothly via concat filter so audio & video timestamps are bit-exact with zero drift
    inputs = []
    streams = []
    for i, p in enumerate(parts):
        inputs += ["-i", str(p)]
        streams.append(f"[{i}:v][{i}:a]")
    fc = "".join(streams) + f"concat=n={len(parts)}:v=1:a=1[v][a]"
    subprocess.run(
        [
            "ffmpeg", "-y",
            *inputs,
            "-filter_complex", fc,
            "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-ac", "2",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def build_hero_poster(song_png: Path, g2048_png: Path, excal_png: Path, out_png: Path):
    """Build a crisp 1600x920 3-scene real-app flagship hero poster (ZERO GPU/SM clutter!)."""
    PW, PH = 1600, 920
    canvas = Image.new("RGB", (PW, PH), (9, 13, 23))
    d = ImageDraw.Draw(canvas, "RGBA")

    f_eyebrow = load_mono(15)
    f_h1 = load_font(38, bold=True)
    f_sub = load_font(18, bold=False)
    f_card_t = load_font(17, bold=True)
    f_card_s = load_mono(13)

    # Header block
    d.text((48, 28), "UMMINFER · OPEN-SOURCE REALTIME COMPUTER USE", fill=(56, 226, 255, 255), font=f_eyebrow)
    d.text((48, 54), "1× Real-Time. Pure Pixels. Mid-Action Voice Barge-In.", fill=(248, 250, 252, 255), font=f_h1)
    d.text(
        (48, 104),
        "Live public web apps with luminous cursor control & full-duplex voice steering — on DeepSeek-V4.1 & Inkling-2-Mini (plus 926-step / 1.79M-token endurance).",
        fill=(148, 163, 184, 255),
        font=f_sub,
    )

    # Clean non-overlapping card layout: caption strip sits BELOW each full uncropped 16:9 image!
    panels = [
        (
            song_png,
            (48, 148, 920, 638),  # 872x490 exact 16:9
            "Chrome Music Lab · Live Chrome Audio + Mid-Loop Voice Interrupt",
            "DeepSeek-V4.1 · 1× Real-Time · Tempo 120 → 183 BPM + High-Octave Harmony Live",
            (56, 226, 255, 235),
        ),
        (
            g2048_png,
            (952, 148, 1552, 485),  # 600x337 exact 16:9
            "2048.org · 266 ms/move + Mid-Game Pivot",
            "DeepSeek-V4.1 · 1× Real-Time · Bottom-Left → Top-Right",
            (52, 211, 153, 235),
        ),
        (
            excal_png,
            (952, 542, 1552, 879),  # 600x337 exact 16:9 (shifted to clean bottom alignment)
            "Excalidraw · Compact Model Voice Redesign",
            "Inkling-2-Mini · 1× Real-Time · Red Safety Guardrail Live",
            (167, 139, 250, 235),
        ),
    ]
    # Keep total poster height roomy so all captions sit cleanly below images with ZERO overlap
    PH = 980
    canvas = Image.new("RGB", (PW, PH), (9, 13, 23))
    d = ImageDraw.Draw(canvas, "RGBA")
    d.text((48, 24), "UMMINFER · OPEN-SOURCE REALTIME COMPUTER USE", fill=(56, 226, 255, 255), font=f_eyebrow)
    d.text((48, 50), "1× Real-Time. Pure Pixels. Mid-Action Voice Barge-In.", fill=(248, 250, 252, 255), font=f_h1)
    d.text(
        (48, 100),
        "Live public web apps with luminous cursor control & full-duplex voice steering — on DeepSeek-V4.1 & Inkling-2-Mini (plus 926-step / 1.79M-token endurance).",
        fill=(148, 163, 184, 255),
        font=f_sub,
    )

    cap_h = 52
    for img_p, (x0, y0, x1, y1), title, sub, accent in panels:
        pw, ph = x1 - x0, y1 - y0
        d.rounded_rectangle([(x0 - 2, y0 - 2), (x1 + 2, y1 + cap_h + 2)], radius=10, fill=(15, 22, 38, 255), outline=accent, width=2)
        im = Image.open(img_p).convert("RGB").resize((pw, ph), Image.Resampling.LANCZOS)
        canvas.paste(im, (x0, y0))
        d.rectangle([(x0, y1), (x1, y1 + cap_h)], fill=(12, 18, 32, 255))
        d.text((x0 + 14, y1 + 6), title, fill=(248, 250, 252, 255), font=f_card_t)
        d.text((x0 + 14, y1 + 29), sub, fill=accent, font=f_card_s)

    # Bottom-left clean 4-metric strip beneath Song Maker card (y=712..931)
    d.rounded_rectangle([(48, 714), (920, 931)], radius=14, fill=(15, 23, 42, 245), outline=(51, 65, 85, 210), width=1)
    metrics = [
        ("266 ms", "Reflex / Move", "1× real-time on 2048.org"),
        ("0.40 px", "Sub-1px MAE", "Pure pixels · zero DOM"),
        ("926 Steps", "1.79M Tokens", "10/10 unbroken Chrome run"),
        ("2 Models", "100% Open Source", "DeepSeek-V4.1 & Inkling-2-Mini"),
    ]
    col_w = (920 - 48) // 4
    f_big = load_font(34, bold=True)
    f_mlbl = load_font(15, bold=True)
    f_msub = load_font(12, bold=False)
    cols_accent = [(56, 226, 255, 255), (52, 211, 153, 255), (251, 191, 36, 255), (167, 139, 250, 255)]
    for i, (big, lbl, sub) in enumerate(metrics):
        cx = 48 + i * col_w + 22
        if i > 0:
            d.line([(48 + i * col_w, 748), (48 + i * col_w, 898)], fill=(51, 65, 85, 160), width=1)
        d.text((cx, 756), big, fill=cols_accent[i], font=f_big)
        d.text((cx, 808), lbl, fill=(248, 250, 252, 255), font=f_mlbl)
        d.text((cx, 834), sub, fill=(148, 163, 184, 255), font=f_msub)

    d.text(
        (48, 948),
        "github.com/thinkseek/ummInfer   ·   Pure C++/CUDA Streaming Visual-Memory Engine   ·   macOS Native Client + Overlay",
        fill=(100, 116, 139, 255),
        font=load_mono(14),
    )
    canvas.save(out_png)


def main():
    song_src = SRC / "song_maker_live/song_maker_1x_live.mp4"
    g2048_src = SRC / "game_2048_dsv41/game_2048_dsv41_1x_live.mp4"
    excal_src = SRC / "excalidraw_inkling2/excalidraw_inkling2_1x_live.mp4"

    # 1. Standalone pristine 1x clips saved to docs/media/
    print("1) Exporting standalone 1x public-app clips...", flush=True)
    cut_segment(song_src, MEDIA / "sky_live_song_maker_1x.mp4", 0.0, 42.3, fade_in=0.15, fade_out=0.35)
    cut_segment(g2048_src, MEDIA / "sky_live_2048_1x.mp4", 0.0, 25.8, fade_in=0.15, fade_out=0.35)
    # Tighten dead pre-draw pause on Excalidraw while keeping every action strictly 1.0x real-time
    ex_a = WORK / "ex_a.mp4"
    ex_b = WORK / "ex_b.mp4"
    ex_c = WORK / "ex_c.mp4"
    cut_segment(excal_src, ex_a, 0.0, 6.9, fade_in=0.15)
    cut_segment(excal_src, ex_b, 9.2, 27.2)
    cut_segment(excal_src, ex_c, 31.2, 54.0, fade_out=0.35)
    concat_mp4s([ex_a, ex_b, ex_c], MEDIA / "sky_live_excalidraw_inkling2_1x.mp4", crf=20)

    # 2. Flagship ~74s Master 1x X Launch Reel (starts at 0.0s straight into Song Maker!)
    print("2) Cutting tight 74s flagship 1x X launch reel...", flush=True)
    r_sm_a = WORK / "r_sm_a.mp4"
    r_sm_b = WORK / "r_sm_b.mp4"
    # Voice -> drums -> synth melody -> Play 120 BPM -> LIVE INTERRUPT 183 BPM + high-octave harmony -> finale
    cut_segment(song_src, r_sm_a, 0.1, 10.6, fade_in=0.12)
    cut_segment(song_src, r_sm_b, 16.8, 41.8, fade_out=0.25)

    card_2048 = WORK / "card_2048.mp4"
    make_card_mp4(
        card_2048,
        "1× REAL-TIME REFLEX · DEEPSEEK-V4.1",
        "266 ms/move on Live 2048.org",
        "Pure pixels · Mid-game voice strategy pivot (Bottom-Left → Top-Right)",
        dur_s=1.35,
    )
    r_2048_a = WORK / "r_2048_a.mp4"
    r_2048_b = WORK / "r_2048_b.mp4"
    cut_segment(g2048_src, r_2048_a, 0.1, 8.2, fade_in=0.12)
    cut_segment(g2048_src, r_2048_b, 14.5, 25.4, fade_out=0.25)

    card_excal = WORK / "card_excal.mp4"
    make_card_mp4(
        card_excal,
        "COMPACT SINGLE-DEVICE MODEL · INKLING-2-MINI",
        "Live Co-Design on Excalidraw",
        "Zero-overflow diagram + mid-drawing voice interrupt adding red Safety Guardrail",
        dur_s=1.35,
    )
    r_ex_a = WORK / "r_ex_a.mp4"
    r_ex_b = WORK / "r_ex_b.mp4"
    r_ex_c = WORK / "r_ex_c.mp4"
    cut_segment(excal_src, r_ex_a, 9.5, 16.2, fade_in=0.12)
    cut_segment(excal_src, r_ex_b, 31.3, 38.2)
    cut_segment(excal_src, r_ex_c, 45.8, 53.8, fade_out=0.25)

    card_end = WORK / "card_end.mp4"
    make_card_mp4(
        card_end,
        "100% OPEN SOURCE · PURE C++/CUDA",
        "ummInfer · Sky Realtime Agent",
        "DeepSeek-V4.1 & Inkling-2-Mini · 1× Real-Time · Also Proven to 926 Steps / 1.79M Tokens",
        footer="github.com/thinkseek/ummInfer",
        dur_s=3.2,
    )

    reel_mp4 = MEDIA / "umminfer_realtime_demo.mp4"
    concat_mp4s([r_sm_a, r_sm_b, card_2048, r_2048_a, r_2048_b, card_excal, r_ex_a, r_ex_b, r_ex_c, card_end], reel_mp4, crf=21)

    # 3. Crisp lightweight animated GIF preview (14s highlight across all 3 real public apps)
    print("3) Generating README animated preview GIF...", flush=True)
    g1 = WORK / "g1.mp4"
    g2 = WORK / "g2.mp4"
    g3 = WORK / "g3.mp4"
    cut_segment(song_src, g1, 28.5, 36.0)
    cut_segment(g2048_src, g2, 15.5, 21.5)
    cut_segment(excal_src, g3, 47.0, 53.0)
    gif_src = WORK / "gif_src.mp4"
    concat_mp4s([g1, g2, g3], gif_src, crf=22)
    pal = WORK / "palette.png"
    gif_out = MEDIA / "umminfer_realtime_demo.gif"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(gif_src), "-vf", "fps=10,scale=720:-1:flags=lanczos,palettegen=max_colors=128", str(pal)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(gif_src), "-i", str(pal),
            "-lavfi", "fps=10,scale=720:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
            str(gif_out),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    # 4. Build stunning 3-scene Hero Poster
    print("4) Building 3-scene flagship hero poster...", flush=True)
    p_sm = WORK / "poster_sm.png"
    p_2048 = WORK / "poster_2048.png"
    p_ex = WORK / "poster_ex.png"
    subprocess.run(["ffmpeg", "-y", "-ss", "34.2", "-i", str(song_src), "-vframes", "1", str(p_sm)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["ffmpeg", "-y", "-ss", "23.5", "-i", str(g2048_src), "-vframes", "1", str(p_2048)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["ffmpeg", "-y", "-ss", "52.5", "-i", str(excal_src), "-vframes", "1", str(p_ex)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    build_hero_poster(p_sm, p_2048, p_ex, MEDIA / "umminfer_realtime_poster.png")

    for p in [
        MEDIA / "umminfer_realtime_demo.mp4",
        MEDIA / "umminfer_realtime_demo.gif",
        MEDIA / "umminfer_realtime_poster.png",
        MEDIA / "sky_live_song_maker_1x.mp4",
        MEDIA / "sky_live_2048_1x.mp4",
        MEDIA / "sky_live_excalidraw_inkling2_1x.mp4",
    ]:
        mb = p.stat().st_size / (1024 * 1024)
        print(f"  OK {p.name:40s} {mb:5.2f} MB", flush=True)


if __name__ == "__main__":
    main()
