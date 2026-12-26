#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compose a crisp 1080p@30fps H.264 + AAC highlight reel from recorded ViZDoom episodes."""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def load_font(size: int) -> ImageFont.ImageFont:
    for path in (
        "/System/Library/Fonts/SFNSMono.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_clip(
    frames_npy: Path,
    audio_wav: Path,
    hud_json: Path,
    title: str,
    subtitle: str,
    out_mp4: Path,
    max_frames: int = 315,
) -> bool:
    if not frames_npy.exists():
        return False
    arr = np.load(frames_npy)
    if arr.ndim != 4 or arr.shape[0] < 10:
        return False
    hud: List[Dict[str, Any]] = json.loads(hud_json.read_text()) if hud_json.exists() else []
    n_use = min(arr.shape[0], max_frames)
    arr = arr[:n_use]

    font_title = load_font(32)
    font_sub = load_font(20)
    font_badge = load_font(19)

    W, H = 1920, 1080
    vp_h = 840
    vp_w = 1120
    vx = (W - vp_w) // 2
    vy = 148

    with tempfile.TemporaryDirectory() as td:
        raw_path = Path(td) / "video.rgb"
        with raw_path.open("wb") as fout:
            for idx in range(n_use):
                canvas = Image.new("RGB", (W, H), (14, 18, 26))
                draw = ImageDraw.Draw(canvas)
                draw.rectangle([0, 0, W, 116], fill=(22, 27, 38))
                draw.line([0, 116, W, 116], fill=(46, 124, 246), width=3)
                draw.text((64, 22), title, fill=(245, 247, 250), font=font_title)
                draw.text((64, 68), subtitle, fill=(168, 182, 204), font=font_sub)

                h_item = hud[idx] if idx < len(hud) else {}
                ep_num = h_item.get("epoch", 0)
                act_k = h_item.get("key", "-")
                hp_v = h_item.get("hp", 0)
                k_v = h_item.get("kills", 0)
                badge = (
                    f"35 Hz LIVE  |  EPOCH {ep_num:03d}  |  ACT {act_k:10s}  |  "
                    f"HP {hp_v:3d}  KILLS {k_v:2d}"
                )
                draw.text((W - 760, 44), badge, fill=(104, 178, 255), font=font_badge)

                frame_img = Image.fromarray(arr[idx]).resize(
                    (vp_w, vp_h), Image.Resampling.BILINEAR
                )
                draw.rectangle(
                    [vx - 3, vy - 3, vx + vp_w + 3, vy + vp_h + 3],
                    outline=(60, 74, 96),
                    width=3,
                )
                canvas.paste(frame_img, (vx, vy))

                draw.text(
                    (vx, vy + vp_h + 24),
                    f"ummInfer Embodied Control Plane  ·  Unmodified ViZDoom  ·  TIC {idx + 1:04d}/{arr.shape[0]:04d}",
                    fill=(140, 152, 172),
                    font=font_badge,
                )
                fout.write(canvas.tobytes())

        cmd: List[str] = [
            "ffmpeg",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{W}x{H}",
            "-r",
            "35",
            "-i",
            str(raw_path),
        ]
        if audio_wav.exists():
            cmd += ["-t", f"{n_use / 35.0:.3f}", "-i", str(audio_wav)]
        else:
            cmd += ["-f", "lavfi", "-t", f"{n_use / 35.0:.3f}", "-i", "anullsrc=r=44100:cl=stereo"]

        cmd += [
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-r",
            "30",
            "-crf",
            "21",
            "-preset",
            "medium",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rec-dir", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--out-mp4", required=True)
    ap.add_argument("--out-poster", required=True)
    ap.add_argument("--out-gif", required=True)
    args = ap.parse_args()

    rec_dir = Path(args.rec_dir)
    report = json.loads(Path(args.report).read_text())
    label = report.get("label", "ummInfer")

    ep_map = {}
    for ep in report.get("episodes", []):
        if ep["mode"] == "duplex" and ep["scenario"] not in ep_map:
            ep_map[ep["scenario"]] = ep

    order: List[Tuple[str, str]] = [
        ("basic", "ViZDoom: basic — Align & Eliminate Target"),
        ("defend_the_line", "ViZDoom: defend_the_line — Advancing Enemy Line"),
        ("defend_the_center", "ViZDoom: defend_the_center — 360° Arena Combat"),
        ("health_gathering", "ViZDoom: health_gathering — Acid-Floor Medkit Survival"),
        ("take_cover", "ViZDoom: take_cover — Fireball Dodging"),
        ("deadly_corridor", "ViZDoom: deadly_corridor — Corridor Assault"),
    ]

    with tempfile.TemporaryDirectory() as td:
        clips: List[Path] = []
        for idx, (sc, title) in enumerate(order):
            ep = ep_map.get(sc)
            if not ep:
                continue
            sub_dir = rec_dir / f"{sc}_duplex_s{ep['seed']}"
            clip_mp4 = Path(td) / f"clip_{idx:02d}_{sc}.mp4"
            subtitle = (
                f"{label}  ·  Full-Duplex 35 Hz  ·  "
                f"p50={ep['p50_latency_ms']:.1f} ms  ·  "
                f"preempt={ep['server_preemptions']}  inval={ep['invalidations']}  ·  "
                f"kills={ep['kills']}  rew={ep['reward']:.1f}"
            )
            if render_clip(
                sub_dir / "frames.npy",
                sub_dir / "audio.wav",
                sub_dir / "hud.json",
                title,
                subtitle,
                clip_mp4,
                max_frames=280,
            ):
                clips.append(clip_mp4)

        if not clips:
            raise SystemExit("No recorded clips found")

        concat_txt = Path(td) / "concat.txt"
        concat_txt.write_text("\n".join(f"file '{c.as_posix()}'" for c in clips) + "\n")
        out_mp4 = Path(args.out_mp4)
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_txt),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                "1.5",
                "-i",
                str(out_mp4),
                "-vframes",
                "1",
                str(args.out_poster),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-t",
                "12",
                "-i",
                str(out_mp4),
                "-vf",
                "fps=8,scale=640:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse",
                str(args.out_gif),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        print(f"Composed {len(clips)} clips -> {out_mp4}", flush=True)


if __name__ == "__main__":
    main()
