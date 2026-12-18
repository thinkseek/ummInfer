#!/usr/bin/env python3
"""Sub-1px Coarse-to-Fine Foveated Vernier Zoom Renderer for ummInfer Sky.

Given a full-screen PIL Image (W x H) and a coarse center (cx, cy) + radius,
crops a tight local region at exact native pixel boundaries, magnifies it with
crisp nearest-neighbor scaling (8x for standard radius=84, up to 24x for
micro-zoom radius=28), and renders an exact full-screen vernier coordinate
reticle:
  - Major labeled cyan gridlines (every 10px at 8x, every 5px at 20x+)
  - Minor hairlines (every 5px at 8x, every 1px at 20x+)
  - 1px vernier tick marks along all 4 border rails and center crosshair
  - Interior (x,y) coordinate micro-pills so exact coordinates are legible anywhere
  - Open hollow coarse reticle at (cx, cy) leaving center pixels unobstructed
"""
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int):
    for p in [
        "/System/Library/Fonts/Menlo.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            pass
    return ImageFont.load_default()


_FONT_LBL = _load_font(15)
_FONT_TAG = _load_font(12)
_FONT_BANNER = _load_font(14)


def render_zoom_crop(
    full_img: Image.Image,
    cx: float,
    cy: float,
    radius: float = 84.0,
    out_w: int = 1344,
    out_h: int = 840,
):
    """Return (zoomed_rgb_img, meta_dict, output_summary_str)."""
    w, h = full_img.size
    r = max(18.0, min(260.0, float(radius)))
    half_w = max(18, int(round(r)))
    half_h = max(12, int(round(r * (out_h / float(out_w)))))

    cw = min(w, 2 * half_w)
    ch = min(h, 2 * half_h)
    x0 = max(0, min(w - cw, int(round(cx)) - cw // 2))
    y0 = max(0, min(h - ch, int(round(cy)) - ch // 2))
    x1 = x0 + cw
    y1 = y0 + ch

    crop = full_img.crop((x0, y0, x1, y1))
    # Nearest-neighbor keeps every single original screen pixel razor-sharp!
    zoomed = crop.resize((out_w, out_h), Image.Resampling.NEAREST).convert("RGBA")
    ov = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    sx = out_w / float(cw)
    sy = out_h / float(ch)
    mag = round((sx + sy) * 0.5, 1)

    def tx(px: float) -> float:
        # Pixel center of integer screen coordinate px maps to (px - x0 + 0.5) * sx
        return (px - x0 + 0.5) * sx

    def ty(py: float) -> float:
        return (py - y0 + 0.5) * sy

    # Choose crisp adaptive grid intervals by magnification
    if cw <= 70:
        major_step, minor_step, pill_step = 5, 1, 10
    elif cw <= 190:
        major_step, minor_step, pill_step = 10, 5, 20
    else:
        major_step, minor_step, pill_step = 20, 10, 40

    # 1) Fine 1px pixel-center hairlines at high zoom, or border 1px vernier ticks
    if minor_step == 1:
        for px in range(x0, x1):
            ix = tx(px)
            d.line([(ix, 0), (ix, out_h)], fill=(0, 210, 255, 34), width=1)
        for py in range(y0, y1):
            iy = ty(py)
            d.line([(0, iy), (out_w, iy)], fill=(0, 210, 255, 34), width=1)
    else:
        # 5px minor hairlines across interior
        start_x = ((x0 + minor_step - 1) // minor_step) * minor_step
        for px in range(start_x, x1, minor_step):
            if px % major_step == 0:
                continue
            ix = tx(px)
            d.line([(ix, 0), (ix, out_h)], fill=(0, 210, 255, 62), width=1)
        start_y = ((y0 + minor_step - 1) // minor_step) * minor_step
        for py in range(start_y, y1, minor_step):
            if py % major_step == 0:
                continue
            iy = ty(py)
            d.line([(0, iy), (out_w, iy)], fill=(0, 210, 255, 62), width=1)

    # 2) Crisp 1px vernier tick marks along ALL 4 edges (+ unit digits at high zoom!)
    for px in range(x0, x1):
        ix = tx(px)
        tlen = 14 if (px % major_step == 0) else (9 if (px % 5 == 0) else 5)
        col = (250, 204, 21, 235) if (px % major_step == 0) else (56, 189, 248, 210)
        d.line([(ix, 0), (ix, tlen)], fill=col, width=2 if px % 5 == 0 else 1)
        d.line([(ix, out_h - tlen), (ix, out_h)], fill=col, width=2 if px % 5 == 0 else 1)
        if sx >= 16.0 and (px % major_step != 0):
            u = str(px % 10)
            d.text((ix - 3, 6), u, fill=(186, 230, 253, 235), font=_FONT_TAG)
            d.text((ix - 3, out_h - 19), u, fill=(186, 230, 253, 235), font=_FONT_TAG)
    for py in range(y0, y1):
        iy = ty(py)
        tlen = 14 if (py % major_step == 0) else (9 if (py % 5 == 0) else 5)
        col = (250, 204, 21, 235) if (py % major_step == 0) else (56, 189, 248, 210)
        d.line([(0, iy), (tlen, iy)], fill=col, width=2 if py % 5 == 0 else 1)
        d.line([(out_w - tlen, iy), (out_w, iy)], fill=col, width=2 if py % 5 == 0 else 1)
        if sy >= 16.0 and (py % major_step != 0):
            u = str(py % 10)
            d.text((6, iy - 6), u, fill=(186, 230, 253, 235), font=_FONT_TAG)
            d.text((out_w - 14, iy - 6), u, fill=(186, 230, 253, 235), font=_FONT_TAG)

    # 3) Major labeled full-screen coordinate lines + border coordinate pills
    mx0 = ((x0 + major_step - 1) // major_step) * major_step
    for px in range(mx0, x1, major_step):
        ix = tx(px)
        d.line([(ix, 0), (ix, out_h)], fill=(56, 189, 248, 135), width=1)
        lbl = str(px)
        tw = len(lbl) * 9 + 10
        bx = max(2, min(out_w - tw - 2, int(ix - tw / 2)))
        d.rectangle([(bx, 15), (bx + tw, 35)], fill=(10, 18, 34, 215), outline=(56, 189, 248, 200))
        d.text((bx + 5, 17), lbl, fill=(250, 240, 130, 255), font=_FONT_LBL)
        d.rectangle([(bx, out_h - 35), (bx + tw, out_h - 15)], fill=(10, 18, 34, 215), outline=(56, 189, 248, 200))
        d.text((bx + 5, out_h - 33), lbl, fill=(250, 240, 130, 255), font=_FONT_LBL)

    my0 = ((y0 + major_step - 1) // major_step) * major_step
    for py in range(my0, y1, major_step):
        iy = ty(py)
        d.line([(0, iy), (out_w, iy)], fill=(56, 189, 248, 135), width=1)
        lbl = str(py)
        tw = len(lbl) * 9 + 10
        by = max(38, min(out_h - 58, int(iy - 10)))
        d.rectangle([(15, by), (15 + tw, by + 20)], fill=(10, 18, 34, 215), outline=(56, 189, 248, 200))
        d.text((20, by + 2), lbl, fill=(250, 240, 130, 255), font=_FONT_LBL)
        d.rectangle([(out_w - 15 - tw, by), (out_w - 15, by + 20)], fill=(10, 18, 34, 215), outline=(56, 189, 248, 200))
        d.text((out_w - 10 - tw, by + 2), lbl, fill=(250, 240, 130, 255), font=_FONT_LBL)

    # 4) Subtle interior (x,y) intersection pills so coordinates are readable right next to target
    px_pill_0 = ((x0 + pill_step - 1) // pill_step) * pill_step
    py_pill_0 = ((y0 + pill_step - 1) // pill_step) * pill_step
    for px in range(px_pill_0, x1, pill_step):
        ix = tx(px)
        if ix < 95 or ix > out_w - 115:
            continue
        for py in range(py_pill_0, y1, pill_step):
            iy = ty(py)
            if iy < 55 or iy > out_h - 65:
                continue
            tag = f"{px},{py}"
            tw = len(tag) * 7 + 8
            d.rectangle([(ix + 4, iy + 3), (ix + 4 + tw, iy + 18)], fill=(8, 15, 30, 165))
            d.text((ix + 8, iy + 4), tag, fill=(160, 235, 255, 225), font=_FONT_TAG)

    # 5) Hollow open coarse crosshair at (cx, cy) so target center stays 100% visible!
    icx, icy = tx(cx), ty(cy)
    gap = max(10, int(sx * 1.4))
    arm = max(24, int(sx * 4.5))
    d.line([(icx - arm, icy), (icx - gap, icy)], fill=(244, 63, 94, 230), width=2)
    d.line([(icx + gap, icy), (icx + arm, icy)], fill=(244, 63, 94, 230), width=2)
    d.line([(icx, icy - arm), (icx, icy - gap)], fill=(244, 63, 94, 230), width=2)
    d.line([(icx, icy + gap), (icx, icy + arm)], fill=(244, 63, 94, 230), width=2)
    d.ellipse([(icx - gap, icy - gap), (icx + gap, icy + gap)], outline=(244, 63, 94, 220), width=2)

    # 6) Compact bottom-left telemetry pill
    banner = f"ZOOM {mag}x | SCREEN X=[{x0}..{x1 - 1}] Y=[{y0}..{y1 - 1}] | COARSE=({int(round(cx))},{int(round(cy))}) | GRID={major_step}px/{minor_step}px"
    bb = d.textbbox((0, 0), banner, font=_FONT_BANNER)
    bw = (bb[2] - bb[0]) + 20
    d.rectangle([(70, out_h - 62), (70 + bw, out_h - 38)], fill=(15, 23, 42, 230), outline=(250, 204, 21, 225))
    d.text((80, out_h - 59), banner, fill=(255, 255, 255, 255), font=_FONT_BANNER)

    final_img = Image.alpha_composite(zoomed, ov).convert("RGB")
    meta = {
        "x0": x0, "y0": y0, "x1": x1, "y1": y1,
        "cw": cw, "ch": ch, "mag": mag,
        "coarse_x": round(cx, 1), "coarse_y": round(cy, 1),
        "major_step": major_step, "minor_step": minor_step,
    }
    summary = (
        f"ZOOM {mag}x crop of FULL-SCREEN X=[{x0}..{x1 - 1}], Y=[{y0}..{y1 - 1}] "
        f"(coarse center=({int(round(cx))},{int(round(cy))})). "
        f"Major labeled cyan lines every {major_step}px, minor lines every {minor_step}px, "
        f"edge ticks every 1px. Read exact full-screen integer (x,y) directly from the ruler ticks and act!"
    )
    return final_img, meta, summary
