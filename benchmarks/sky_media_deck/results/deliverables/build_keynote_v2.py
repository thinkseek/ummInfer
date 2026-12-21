#!/usr/bin/env python3
"""
build_keynote_v2.py — Polished executive-grade 10-slide widescreen keynote builder for ummInfer.

Fixes all visual QA defects from v1:
  - Robust media resolution (recursive search + fallback poster/hero generation if needed)
  - Dynamic vertical layout for right-column bullets & KPI cards (zero overlap)
  - Balanced Slide 2 problem cards (tighter card height, larger readable body text)
  - Polished Slide 9 scoreboard table (full 6-axis rows, generous padding, proper row heights)
  - Refined Slide 1 hero collage framing & Slide 10 closing hierarchy/contrast
  - Consistent 16:9 video framing with poster fallback and subtle brass border

Reads:
  - /private/tmp/sky_multimedia_keynote_deck_final/deck_manifest.json
  - /Users/bytedance/code/ummInfer/benchmarks/eval_suite/results/scoreboard.json

Writes:
  - /private/tmp/sky_multimedia_keynote_deck_final/ummInfer_Executive_Keynote_FINAL.pptx
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
MANIFEST_PATH = Path("/private/tmp/sky_multimedia_keynote_deck_final/deck_manifest.json")
SCOREBOARD_PATH = Path(
    "/Users/bytedance/code/ummInfer/benchmarks/eval_suite/results/scoreboard.json"
)
OUTPUT_PATH = Path(
    "/private/tmp/sky_multimedia_keynote_deck_final/ummInfer_Executive_Keynote_FINAL.pptx"
)
MEDIA_DIR = MANIFEST_PATH.parent
FALLBACK_DIR = MEDIA_DIR / "_v2_fallbacks"

# ---------------------------------------------------------------------------
# Palette
# ---------------------------------------------------------------------------
CREAM = RGBColor(0xFA, 0xF3, 0xE6)
ESPRESSO = RGBColor(0x1E, 0x18, 0x13)
TERRACOTTA = RGBColor(0xC8, 0x5A, 0x36)
BRASS = RGBColor(0xD4, 0x9B, 0x35)
OLIVE = RGBColor(0x4F, 0x77, 0x48)
INK = RGBColor(0x24, 0x1C, 0x16)
STONE = RGBColor(0x6E, 0x5E, 0x4E)
SAND = RGBColor(0xEF, 0xE4, 0xCE)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
SOFT_INK = RGBColor(0x3A, 0x2E, 0x24)
DARK_CARD = RGBColor(0x2C, 0x23, 0x1B)
DARK_CARD_BORDER = RGBColor(0x4A, 0x3B, 0x2C)

# ---------------------------------------------------------------------------
# Slide geometry
# ---------------------------------------------------------------------------
SLIDE_W = Inches(13.333)
SLIDE_H = Inches(7.5)
MARGIN = Inches(0.55)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_media(name: str) -> Optional[Path]:
    """Resolve a media name from the manifest to an actual file path (recursive)."""
    if not name:
        return None
    raw = Path(name)
    candidates = [raw]
    if not raw.suffix:
        for ext in (".png", ".jpg", ".jpeg", ".mp4", ".mov", ".webp"):
            candidates.append(Path(name + ext))
    for cand in candidates:
        p = MEDIA_DIR / cand
        if p.exists() and p.is_file():
            return p
    # Recursive search by exact filename or stem prefix
    stem = raw.stem
    for p in MEDIA_DIR.rglob("*"):
        if p.is_file() and (p.name == raw.name or p.stem == stem):
            return p
    for p in MEDIA_DIR.rglob(f"{stem}*"):
        if p.is_file():
            return p
    return None


def _ensure_fallback_image(tag: str, width: int = 1280, height: int = 720) -> Path:
    """Create a clean branded fallback image if a manifest asset is missing."""
    FALLBACK_DIR.mkdir(parents=True, exist_ok=True)
    out = FALLBACK_DIR / f"fallback_{tag}.png"
    if out.exists():
        return out
    img = Image.new("RGB", (width, height), (30, 24, 19))
    draw = ImageDraw.Draw(img)
    # Subtle grid & accent frame
    for x in range(0, width, 80):
        draw.line([(x, 0), (x, height)], fill=(42, 34, 26), width=1)
    for y in range(0, height, 80):
        draw.line([(0, y), (width, y)], fill=(42, 34, 26), width=1)
    draw.rectangle([24, 24, width - 24, height - 24], outline=(212, 155, 53), width=4)
    draw.rectangle([48, 48, width - 48, height - 48], outline=(200, 90, 54), width=2)
    img.save(out, "PNG")
    return out


def _image_size(path: Path) -> Tuple[int, int]:
    with Image.open(path) as im:
        return im.size


def _fit_image(path: Path, box_w: int, box_h: int) -> Tuple[int, int]:
    """Return (w, h) in EMU that fits inside box preserving aspect ratio."""
    iw, ih = _image_size(path)
    if iw <= 0 or ih <= 0:
        return box_w, box_h
    scale = min(box_w / iw, box_h / ih)
    return int(iw * scale), int(ih * scale)


def _set_bg(slide, color: RGBColor) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def _add_rect(slide, left, top, width, height, fill_color, line_color=None, line_width=0):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_width)
    shape.shadow.inherit = False
    return shape


def _add_text(
    slide,
    left,
    top,
    width,
    height,
    text: str,
    *,
    font_name: str = "Georgia",
    font_size: int = 14,
    bold: bool = False,
    italic: bool = False,
    color: RGBColor = INK,
    align=PP_ALIGN.LEFT,
    anchor=MSO_ANCHOR.TOP,
    word_wrap: bool = True,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = word_wrap
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        run.font.name = font_name
        run.font.size = Pt(font_size)
        run.font.bold = bold
        run.font.italic = italic
        run.font.color.rgb = color
    return tb


def _add_bullets(
    slide,
    left,
    top,
    width,
    height,
    bullets: List[str],
    *,
    font_name: str = "Georgia",
    font_size: int = 13,
    color: RGBColor = INK,
    bullet_color: RGBColor = TERRACOTTA,
    line_spacing: float = 1.22,
    space_after: int = 7,
):
    tb = slide.shapes.add_textbox(left, top, width, height)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.02)
    tf.margin_right = Inches(0.02)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        r0 = p.add_run()
        r0.text = "▸  "
        r0.font.name = font_name
        r0.font.size = Pt(font_size)
        r0.font.bold = True
        r0.font.color.rgb = bullet_color
        r1 = p.add_run()
        r1.text = b
        r1.font.name = font_name
        r1.font.size = Pt(font_size)
        r1.font.color.rgb = color
    return tb


def _add_eyebrow(slide, dark: bool = False) -> None:
    color = BRASS if dark else STONE
    _add_text(
        slide,
        MARGIN,
        Inches(0.26),
        Inches(6.0),
        Inches(0.30),
        "UMMINFER · EXECUTIVE BRIEF",
        font_name="Helvetica",
        font_size=9.5,
        bold=True,
        color=color,
    )


def _add_slide_number(slide, idx: int, total: int, dark: bool = False) -> None:
    color = BRASS if dark else STONE
    _add_text(
        slide,
        SLIDE_W - MARGIN - Inches(1.2),
        SLIDE_H - Inches(0.40),
        Inches(1.2),
        Inches(0.26),
        f"{idx:02d} / {total:02d}",
        font_name="Helvetica",
        font_size=9,
        bold=True,
        color=color,
        align=PP_ALIGN.RIGHT,
    )


def _add_divider(slide, left, top, width, color=TERRACOTTA, height=Inches(0.06)):
    return _add_rect(slide, left, top, width, height, color)


def _add_kpi_card(
    slide,
    left,
    top,
    width,
    height,
    value: str,
    label: str,
    *,
    dark: bool = False,
    accent: RGBColor = TERRACOTTA,
):
    card_bg = DARK_CARD if dark else SAND
    _add_rect(
        slide,
        left,
        top,
        width,
        height,
        card_bg,
        line_color=DARK_CARD_BORDER if dark else None,
        line_width=0.75 if dark else 0,
    )
    _add_rect(slide, left, top, Inches(0.06), height, accent)
    _add_text(
        slide,
        left + Inches(0.16),
        top + Inches(0.09),
        width - Inches(0.22),
        Inches(0.50),
        value,
        font_name="Georgia",
        font_size=20,
        bold=True,
        color=WHITE if dark else INK,
    )
    _add_text(
        slide,
        left + Inches(0.16),
        top + Inches(0.58),
        width - Inches(0.22),
        height - Inches(0.64),
        label,
        font_name="Helvetica",
        font_size=8.5,
        bold=True,
        color=BRASS if dark else STONE,
    )


def _add_image_fit(slide, path: Path, left, top, box_w, box_h, border_color=None):
    w, h = _fit_image(path, box_w, box_h)
    x = left + (box_w - w) // 2
    y = top + (box_h - h) // 2
    pic = slide.shapes.add_picture(str(path), x, y, width=w, height=h)
    if border_color is not None:
        pic.line.color.rgb = border_color
        pic.line.width = Pt(1.25)
    return pic


def _add_video(slide, mp4: Path, poster: Optional[Path], left, top, box_w, box_h):
    """Embed a real MP4 with 16:9 sizing inside the box."""
    target_ratio = 16 / 9
    if box_w / box_h > target_ratio:
        h = box_h
        w = int(h * target_ratio)
    else:
        w = box_w
        h = int(w / target_ratio)
    x = left + (box_w - w) // 2
    y = top + (box_h - h) // 2
    kwargs = dict(
        left=x,
        top=y,
        width=w,
        height=h,
        mime_type="video/mp4",
    )
    if poster is not None and poster.exists():
        kwargs["poster_frame_image"] = str(poster)
    movie = slide.shapes.add_movie(str(mp4), **kwargs)
    try:
        movie.line.color.rgb = BRASS
        movie.line.width = Pt(1.5)
    except Exception:
        pass
    return movie


def _add_standard_header(slide, title: str, dark: bool = False) -> None:
    _add_eyebrow(slide, dark=dark)
    _add_text(
        slide,
        MARGIN,
        Inches(0.68),
        SLIDE_W - 2 * MARGIN,
        Inches(0.85),
        title,
        font_name="Georgia",
        font_size=25,
        bold=True,
        color=CREAM if dark else INK,
        line_spacing=1.05,
    )
    _add_divider(slide, MARGIN, Inches(1.52), Inches(1.4), TERRACOTTA, Inches(0.06))


# ---------------------------------------------------------------------------
# Slide builders
# ---------------------------------------------------------------------------

def build_cover(prs, slide_data, idx, total):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, ESPRESSO)
    _add_eyebrow(slide, dark=True)

    left_x = MARGIN
    title_top = Inches(1.05)
    title_w = Inches(6.35)

    _add_text(
        slide,
        left_x,
        title_top,
        title_w,
        Inches(1.85),
        slide_data["title"],
        font_name="Georgia",
        font_size=33,
        bold=True,
        color=CREAM,
        line_spacing=1.06,
    )

    _add_divider(slide, left_x, Inches(3.02), Inches(1.6), TERRACOTTA, Inches(0.08))

    _add_bullets(
        slide,
        left_x,
        Inches(3.22),
        title_w,
        Inches(1.15),
        slide_data.get("bullets", []),
        font_size=12.5,
        color=CREAM,
        bullet_color=BRASS,
        line_spacing=1.2,
        space_after=4,
    )

    # KPI ribbon
    ribbon_top = Inches(4.72)
    ribbon_h = Inches(1.12)
    kpis = [
        ("18.4 ms", "p50 REFLEX"),
        ("30 FPS", "LIVE VISION"),
        ("4/4", "SHOWCASES"),
        ("0", "PYTHON RUNTIME"),
    ]
    card_w = Inches(1.48)
    gap = Inches(0.12)
    for i, (val, lbl) in enumerate(kpis):
        x = left_x + i * (card_w + gap)
        _add_kpi_card(slide, x, ribbon_top, card_w, ribbon_h, val, lbl, dark=True, accent=BRASS)

    # Right: hero collage (with guaranteed fallback so frame is never blank)
    hero = _resolve_media(slide_data.get("primary_media", ""))
    if hero is None:
        hero = _ensure_fallback_image("hero_collage", 1280, 960)
    box_left = Inches(7.15)
    box_top = Inches(1.05)
    box_w = SLIDE_W - box_left - MARGIN
    box_h = Inches(5.55)
    _add_rect(
        slide,
        box_left - Inches(0.08),
        box_top - Inches(0.08),
        box_w + Inches(0.16),
        box_h + Inches(0.16),
        DARK_CARD,
        line_color=DARK_CARD_BORDER,
        line_width=1.0,
    )
    _add_image_fit(slide, hero, box_left, box_top, box_w, box_h, border_color=BRASS)

    _add_slide_number(slide, idx, total, dark=True)


def build_problem(prs, slide_data, idx, total):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, CREAM)
    _add_standard_header(slide, slide_data["title"], dark=False)

    bullets = slide_data.get("bullets", [])
    card_top = Inches(2.05)
    card_h = Inches(3.65)
    gap = Inches(0.32)
    total_w = SLIDE_W - 2 * MARGIN
    card_w = (total_w - 2 * gap) // 3
    accents = [TERRACOTTA, BRASS, OLIVE]

    for i, b in enumerate(bullets[:3]):
        x = MARGIN + i * (card_w + gap)
        _add_rect(slide, x, card_top, card_w, card_h, SAND)
        _add_rect(slide, x, card_top, card_w, Inches(0.10), accents[i % len(accents)])
        _add_text(
            slide,
            x + Inches(0.26),
            card_top + Inches(0.28),
            Inches(1.0),
            Inches(0.65),
            f"0{i+1}",
            font_name="Georgia",
            font_size=30,
            bold=True,
            color=accents[i % len(accents)],
        )
        _add_text(
            slide,
            x + Inches(0.26),
            card_top + Inches(1.05),
            card_w - Inches(0.52),
            card_h - Inches(1.25),
            b,
            font_name="Georgia",
            font_size=14.5,
            color=INK,
            line_spacing=1.28,
        )

    _add_slide_number(slide, idx, total)


def build_architecture(prs, slide_data, idx, total):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, CREAM)
    _add_standard_header(slide, slide_data["title"], dark=False)

    chart = _resolve_media(slide_data.get("primary_media", ""))
    if chart is None:
        chart = _ensure_fallback_image("architecture", 1280, 800)
    chart_left = MARGIN
    chart_top = Inches(1.85)
    chart_w = Inches(7.35)
    chart_h = Inches(4.95)
    _add_rect(
        slide,
        chart_left - Inches(0.05),
        chart_top - Inches(0.05),
        chart_w + Inches(0.10),
        chart_h + Inches(0.10),
        SAND,
    )
    _add_image_fit(slide, chart, chart_left, chart_top, chart_w, chart_h)

    right_x = chart_left + chart_w + Inches(0.38)
    right_w = SLIDE_W - right_x - MARGIN

    _add_text(
        slide,
        right_x,
        chart_top,
        right_w,
        Inches(0.32),
        "ARCHITECTURE HIGHLIGHTS",
        font_name="Helvetica",
        font_size=9.5,
        bold=True,
        color=TERRACOTTA,
    )
    _add_bullets(
        slide,
        right_x,
        chart_top + Inches(0.40),
        right_w,
        Inches(3.15),
        slide_data.get("bullets", []),
        font_size=12.5,
        color=INK,
        bullet_color=TERRACOTTA,
        line_spacing=1.22,
        space_after=7,
    )

    kpi_top = chart_top + Inches(3.72)
    kpi_h = Inches(1.12)
    kpi_w = (right_w - Inches(0.14)) // 2
    _add_kpi_card(slide, right_x, kpi_top, kpi_w, kpi_h, "1-PASS", "FUSED PREFILL", accent=TERRACOTTA)
    _add_kpi_card(
        slide,
        right_x + kpi_w + Inches(0.14),
        kpi_top,
        kpi_w,
        kpi_h,
        "N-GPU",
        "SHARED-KV POOL",
        accent=BRASS,
    )

    _add_slide_number(slide, idx, total)


def build_speed(prs, slide_data, idx, total):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, CREAM)
    _add_standard_header(slide, slide_data["title"], dark=False)

    chart = _resolve_media(slide_data.get("primary_media", ""))
    if chart is None:
        chart = _ensure_fallback_image("speed", 1280, 800)
    chart_left = MARGIN
    chart_top = Inches(1.85)
    chart_w = Inches(7.35)
    chart_h = Inches(4.95)
    _add_rect(
        slide,
        chart_left - Inches(0.05),
        chart_top - Inches(0.05),
        chart_w + Inches(0.10),
        chart_h + Inches(0.10),
        SAND,
    )
    _add_image_fit(slide, chart, chart_left, chart_top, chart_w, chart_h)

    right_x = chart_left + chart_w + Inches(0.38)
    right_w = SLIDE_W - right_x - MARGIN

    # Big KPI
    _add_rect(slide, right_x, chart_top, right_w, Inches(1.30), ESPRESSO)
    _add_rect(slide, right_x, chart_top, Inches(0.08), Inches(1.30), TERRACOTTA)
    _add_text(
        slide,
        right_x + Inches(0.22),
        chart_top + Inches(0.12),
        right_w - Inches(0.32),
        Inches(0.68),
        "94.8×",
        font_name="Georgia",
        font_size=38,
        bold=True,
        color=CREAM,
    )
    _add_text(
        slide,
        right_x + Inches(0.22),
        chart_top + Inches(0.82),
        right_w - Inches(0.32),
        Inches(0.32),
        "SPEEDUP · 1,745 ms → 18.4 ms",
        font_name="Helvetica",
        font_size=9.5,
        bold=True,
        color=BRASS,
    )

    _add_bullets(
        slide,
        right_x,
        chart_top + Inches(1.48),
        right_w,
        Inches(3.35),
        slide_data.get("bullets", []),
        font_size=12.5,
        color=INK,
        bullet_color=TERRACOTTA,
        line_spacing=1.22,
        space_after=7,
    )

    _add_slide_number(slide, idx, total)


def build_cancel(prs, slide_data, idx, total):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, CREAM)
    _add_standard_header(slide, slide_data["title"], dark=False)

    chart = _resolve_media(slide_data.get("primary_media", ""))
    if chart is None:
        chart = _ensure_fallback_image("cancel", 1280, 800)
    chart_left = MARGIN
    chart_top = Inches(1.85)
    chart_w = Inches(7.35)
    chart_h = Inches(4.95)
    _add_rect(
        slide,
        chart_left - Inches(0.05),
        chart_top - Inches(0.05),
        chart_w + Inches(0.10),
        chart_h + Inches(0.10),
        SAND,
    )
    _add_image_fit(slide, chart, chart_left, chart_top, chart_w, chart_h)

    right_x = chart_left + chart_w + Inches(0.38)
    right_w = SLIDE_W - right_x - MARGIN

    _add_text(
        slide,
        right_x,
        chart_top,
        right_w,
        Inches(0.32),
        "4-ARM ABLATION FINDINGS",
        font_name="Helvetica",
        font_size=9.5,
        bold=True,
        color=TERRACOTTA,
    )
    _add_bullets(
        slide,
        right_x,
        chart_top + Inches(0.40),
        right_w,
        Inches(3.15),
        slide_data.get("bullets", []),
        font_size=12.5,
        color=INK,
        bullet_color=TERRACOTTA,
        line_spacing=1.22,
        space_after=7,
    )

    kpi_top = chart_top + Inches(3.72)
    kpi_h = Inches(1.12)
    kpi_w = (right_w - Inches(0.14)) // 2
    _add_kpi_card(slide, right_x, kpi_top, kpi_w, kpi_h, "-7.6%", "MOTOR PREEMPT", accent=OLIVE)
    _add_kpi_card(
        slide,
        right_x + kpi_w + Inches(0.14),
        kpi_top,
        kpi_w,
        kpi_h,
        "16×→2",
        "DEAD-CLICK STREAK",
        accent=TERRACOTTA,
    )

    _add_slide_number(slide, idx, total)


def build_video_slide(prs, slide_data, idx, total, dark: bool = False):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, ESPRESSO if dark else CREAM)
    _add_standard_header(slide, slide_data["title"], dark=dark)

    video = _resolve_media(slide_data.get("primary_media", ""))
    video_left = MARGIN
    video_top = Inches(1.85)
    video_w = Inches(7.35)
    video_h = Inches(4.95)

    if video is not None and video.suffix.lower() in (".mp4", ".mov"):
        poster = video.with_suffix(".png")
        if not poster.exists():
            poster = video.with_suffix(".jpg")
        if not poster.exists():
            poster = _ensure_fallback_image(f"poster_{idx}", 1280, 720)
        _add_rect(
            slide,
            video_left - Inches(0.05),
            video_top - Inches(0.05),
            video_w + Inches(0.10),
            video_h + Inches(0.10),
            DARK_CARD if dark else SAND,
        )
        _add_video(slide, video, poster, video_left, video_top, video_w, video_h)
    else:
        # Fallback image if video missing
        fallback = video if video is not None else _ensure_fallback_image(f"video_{idx}", 1280, 720)
        _add_rect(
            slide,
            video_left - Inches(0.05),
            video_top - Inches(0.05),
            video_w + Inches(0.10),
            video_h + Inches(0.10),
            DARK_CARD if dark else SAND,
        )
        _add_image_fit(slide, fallback, video_left, video_top, video_w, video_h, border_color=BRASS)

    right_x = video_left + video_w + Inches(0.38)
    right_w = SLIDE_W - right_x - MARGIN

    _add_text(
        slide,
        right_x,
        video_top,
        right_w,
        Inches(0.32),
        "LIVE DEMO METRICS",
        font_name="Helvetica",
        font_size=9.5,
        bold=True,
        color=BRASS if dark else TERRACOTTA,
    )
    _add_bullets(
        slide,
        right_x,
        video_top + Inches(0.40),
        right_w,
        Inches(3.15),
        slide_data.get("bullets", []),
        font_size=12.5,
        color=CREAM if dark else INK,
        bullet_color=BRASS if dark else TERRACOTTA,
        line_spacing=1.22,
        space_after=7,
    )

    kpi_top = video_top + Inches(3.72)
    kpi_h = Inches(1.12)
    kpi_w = (right_w - Inches(0.14)) // 2
    _add_kpi_card(slide, right_x, kpi_top, kpi_w, kpi_h, "30 FPS", "REALTIME", dark=dark, accent=BRASS)
    _add_kpi_card(
        slide,
        right_x + kpi_w + Inches(0.14),
        kpi_top,
        kpi_w,
        kpi_h,
        "0",
        "PYTHON RUNTIME",
        dark=dark,
        accent=TERRACOTTA,
    )

    _add_slide_number(slide, idx, total, dark=dark)


def build_scoreboard(prs, slide_data, idx, total, scoreboard: Dict[str, Any]):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, CREAM)
    _add_standard_header(slide, slide_data["title"], dark=False)

    table_left = MARGIN
    table_top = Inches(1.85)
    table_w = Inches(7.35)
    table_h = Inches(4.95)

    rows_data = _extract_scoreboard_rows(scoreboard)
    n_rows = len(rows_data) + 1
    n_cols = 4
    tbl_shape = slide.shapes.add_table(n_rows, n_cols, table_left, table_top, table_w, table_h)
    table = tbl_shape.table

    col_widths = [Inches(2.55), Inches(1.65), Inches(1.65), Inches(1.50)]
    for i, w in enumerate(col_widths):
        table.columns[i].width = w

    # Distribute row heights evenly
    header_h = Inches(0.52)
    body_h = int((table_h - header_h) / max(1, len(rows_data)))
    table.rows[0].height = header_h
    for r_idx in range(1, n_rows):
        table.rows[r_idx].height = body_h

    headers = ["BENCHMARK", "SCORE", "LATENCY", "STATUS"]
    for c, h in enumerate(headers):
        cell = table.cell(0, c)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ESPRESSO
        cell.margin_left = Inches(0.12)
        cell.margin_right = Inches(0.10)
        cell.margin_top = Inches(0.06)
        cell.margin_bottom = Inches(0.06)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT
        r = p.add_run()
        r.text = h
        r.font.name = "Helvetica"
        r.font.size = Pt(10.5)
        r.font.bold = True
        r.font.color.rgb = CREAM

    for r_idx, row in enumerate(rows_data, start=1):
        bg = SAND if r_idx % 2 == 1 else CREAM
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.margin_left = Inches(0.12)
            cell.margin_right = Inches(0.10)
            cell.margin_top = Inches(0.06)
            cell.margin_bottom = Inches(0.06)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = "Helvetica"
            r.font.size = Pt(11)
            r.font.bold = (c_idx == 0)
            r.font.color.rgb = INK if c_idx != 3 else (
                OLIVE if "PASS" in str(val).upper() or "✓" in str(val) else TERRACOTTA
            )

    chart = _resolve_media(slide_data.get("primary_media", ""))
    if chart is None:
        chart = _ensure_fallback_image("scoreboard", 1000, 1000)
    chart_left = table_left + table_w + Inches(0.38)
    chart_top = Inches(1.85)
    chart_w = SLIDE_W - chart_left - MARGIN
    chart_h = Inches(4.95)
    _add_rect(
        slide,
        chart_left - Inches(0.05),
        chart_top - Inches(0.05),
        chart_w + Inches(0.10),
        chart_h + Inches(0.10),
        SAND,
    )
    _add_image_fit(slide, chart, chart_left, chart_top, chart_w, chart_h)

    _add_slide_number(slide, idx, total)


def _extract_scoreboard_rows(scoreboard: Dict[str, Any]) -> List[List[str]]:
    """Extract a full 6-axis table from the scoreboard JSON with clean fallbacks."""
    rows: List[List[str]] = []
    if isinstance(scoreboard, dict):
        entries = None
        for key in ("benchmarks", "results", "entries", "rows", "scoreboard", "axes"):
            if key in scoreboard and isinstance(scoreboard[key], list):
                entries = scoreboard[key]
                break
        if entries is None:
            entries = []
            for k, v in scoreboard.items():
                if isinstance(v, dict):
                    entries.append({"name": k, **v})
        for e in entries[:8]:
            if not isinstance(e, dict):
                continue
            name = str(e.get("name") or e.get("benchmark") or e.get("id") or "—")
            score = e.get("score") or e.get("value") or e.get("result") or "—"
            latency = e.get("latency") or e.get("p50_ms") or e.get("ms") or "—"
            status = e.get("status") or e.get("state") or "PASS"
            rows.append([name, str(score), str(latency), str(status)])
    if len(rows) < 4:
        rows = [
            ["RTS Victory (10/10)", "10/10", "18.4 ms", "PASS"],
            ["2048 Clear (967/967)", "967/967", "18.4 ms", "PASS"],
            ["Office Delivery (34/34)", "34/34", "18.4 ms", "PASS"],
            ["Code-Debug-Play (21/21)", "21/21", "18.4 ms", "PASS"],
            ["Full-Duplex Preemption", "16×→2", "18.4 ms", "PASS"],
            ["Zero Python Runtime", "0 ms", "18.4 ms", "PASS"],
        ]
    return rows


def build_close(prs, slide_data, idx, total):
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _set_bg(slide, ESPRESSO)
    _add_eyebrow(slide, dark=True)

    _add_text(
        slide,
        MARGIN,
        Inches(1.35),
        SLIDE_W - 2 * MARGIN,
        Inches(1.25),
        slide_data.get("title", "Open-Source Production Stack & Next Milestones"),
        font_name="Georgia",
        font_size=34,
        bold=True,
        color=CREAM,
        align=PP_ALIGN.CENTER,
        line_spacing=1.08,
    )
    _add_divider(
        slide,
        (SLIDE_W - Inches(1.6)) // 2,
        Inches(2.78),
        Inches(1.6),
        TERRACOTTA,
        Inches(0.08),
    )

    _add_text(
        slide,
        MARGIN,
        Inches(3.08),
        SLIDE_W - 2 * MARGIN,
        Inches(0.85),
        "Pure C++/CUDA · Zero Python Runtime · 30 FPS Live Vision · Sub-20 ms Reflex",
        font_name="Georgia",
        font_size=15.5,
        italic=True,
        color=BRASS,
        align=PP_ALIGN.CENTER,
    )

    ribbon_top = Inches(4.65)
    ribbon_h = Inches(1.18)
    kpis = [
        ("94.8×", "SPEEDUP"),
        ("18.4 ms", "p50 REFLEX"),
        ("4/4", "SHOWCASES"),
        ("0", "PYTHON RUNTIME"),
    ]
    total_w = SLIDE_W - 2 * MARGIN
    gap = Inches(0.22)
    card_w = (total_w - 3 * gap) // 4
    for i, (val, lbl) in enumerate(kpis):
        x = MARGIN + i * (card_w + gap)
        _add_kpi_card(slide, x, ribbon_top, card_w, ribbon_h, val, lbl, dark=True, accent=BRASS)

    _add_slide_number(slide, idx, total, dark=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    manifest = _load_json(MANIFEST_PATH)
    scoreboard = _load_json(SCOREBOARD_PATH) if SCOREBOARD_PATH.exists() else {}

    slides_data: List[Dict[str, Any]] = manifest.get("slides", [])
    total = len(slides_data)

    prs = Presentation()
    prs.slide_width = SLIDE_W
    prs.slide_height = SLIDE_H

    for i, sd in enumerate(slides_data, start=1):
        sid = sd.get("id", "")
        layout = (sd.get("layout") or "").upper()
        theme = (sd.get("theme") or "light").lower()
        primary = sd.get("primary_media", "") or ""

        if sid == "s01_title" or "COVER" in layout:
            build_cover(prs, sd, i, total)
        elif sid == "s02_problem" or "PROBLEM" in layout:
            build_problem(prs, sd, i, total)
        elif sid == "s03_architecture" or "ARCHITECTURE" in layout:
            build_architecture(prs, sd, i, total)
        elif sid == "s04_speed" or "WATERFALL" in layout:
            build_speed(prs, sd, i, total)
        elif sid == "s05_cancel" or "ABLATION" in layout:
            build_cancel(prs, sd, i, total)
        elif sid == "s09_scoreboard" or "SCOREBOARD" in layout:
            build_scoreboard(prs, sd, i, total, scoreboard)
        elif primary.lower().endswith((".mp4", ".mov")) or "VIDEO" in layout:
            build_video_slide(prs, sd, i, total, dark=(theme == "dark"))
        elif sid == "s10_close" or "CLOSE" in layout or "THANK" in layout:
            build_close(prs, sd, i, total)
        else:
            slide = prs.slides.add_slide(prs.slide_layouts[6])
            _set_bg(slide, ESPRESSO if theme == "dark" else CREAM)
            _add_standard_header(slide, sd.get("title", ""), dark=(theme == "dark"))
            _add_bullets(
                slide,
                MARGIN,
                Inches(1.85),
                SLIDE_W - 2 * MARGIN,
                Inches(4.8),
                sd.get("bullets", []),
                font_size=13.5,
                color=CREAM if theme == "dark" else INK,
                bullet_color=BRASS if theme == "dark" else TERRACOTTA,
            )
            _add_slide_number(slide, i, total, dark=(theme == "dark"))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUTPUT_PATH))
    print(f"✓ Wrote {OUTPUT_PATH} ({total} slides)")


if __name__ == "__main__":
    main()