#!/usr/bin/env python3
"""Live Excalidraw High-Precision UI + Fibonacci/Multi-Stroke Art Showcase.

Runs 3 live real-Chrome Excalidraw tasks to visually verify our Wave 150.8 upgrades:
  1) Zero-Overflow Taobao Homepage UI (native Rectangle + fill_fields(bind_box=true)
     centered bound text + soft pastel fills — ZERO text leaking outside borders!)
  2) Fibonacci Golden-Ratio Nautilus & Multi-Stroke Botanical Curves
     (draw_fourier mode="fibonacci_spiral" + golden-ratio scales=[1.0, 0.618, 0.382]
      + multi-pass layered depth)
  3) Upgraded Multi-Stroke Smooth Cat + Golden-Ratio Frame (zero head/body gap,
     Centripetal Catmull-Rom spline whiskers/tail + multi-pass layered strokes)
"""
import asyncio
import base64
import io
import json
import os
import sys
import time
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vernier_zoom import render_zoom_crop

WS_URL = os.environ.get(
    "SKY_WS_URL",
    "ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native",
)
W = int(os.environ.get("SKY_W", "1722"))
H = int(os.environ.get("SKY_H", "966"))
OUT_DIR = Path(
    os.environ.get(
        "SKY_DRAW_OUT",
        "/Users/bytedance/.gemini/antigravity-cli/brain/7854e4f3-8951-4e4b-a060-7f6772171196/scratch/showcase_drawing",
    )
)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_font(sz=13):
    for p in ["/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/Helvetica.ttc"]:
        try:
            return ImageFont.truetype(p, sz)
        except Exception:
            pass
    return ImageFont.load_default()


FONT_SM = load_font(13)
FONT_BADGE = load_font(12)


def draw_hud(img: Image.Image, ax_items, last_xy=None) -> Image.Image:
    out = img.copy().convert("RGBA")
    ov = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    for x in range(200, W, 200):
        d.line([(x, 0), (x, H)], fill=(0, 180, 220, 48), width=1)
        d.rectangle([(x - 18, 2), (x + 22, 18)], fill=(0, 0, 0, 140))
        d.text((x - 14, 2), str(x), fill=(120, 240, 255, 220), font=FONT_SM)
    for y in range(200, H, 200):
        d.line([(0, y), (W, y)], fill=(0, 180, 220, 48), width=1)
        d.rectangle([(2, y - 9), (38, y + 9)], fill=(0, 0, 0, 140))
        d.text((4, y - 8), str(y), fill=(120, 240, 255, 220), font=FONT_SM)
    for it in ax_items[:28]:
        bx, by = max(4, int(it["bx"])), max(4, int(it["by"]) - 14)
        tag = f"[{it['id']}]"
        tw = len(tag) * 7 + 6
        d.rectangle([(bx, by), (bx + tw, by + 15)], fill=(220, 38, 38, 210))
        d.text((bx + 3, by + 1), tag, fill=(255, 255, 255, 255), font=FONT_BADGE)
    if last_xy:
        lx, ly = int(last_xy[0]), int(last_xy[1])
        d.ellipse([(lx - 10, ly - 10), (lx + 10, ly + 10)], outline=(236, 72, 153, 220), width=2)
    return Image.alpha_composite(out, ov).convert("RGB")


def jpeg_url(img: Image.Image, q=82) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


async def extract_ax(page):
    try:
        items = await page.evaluate("""() => {
            const els = Array.from(document.querySelectorAll('button, input, [role="button"]'));
            const out = [];
            for (const el of els) {
                const st = window.getComputedStyle(el);
                if (st.display === 'none' || st.visibility === 'hidden' || parseFloat(st.opacity) < 0.1) continue;
                const r = el.getBoundingClientRect();
                if (r.width < 10 || r.height < 10 || r.bottom < 0 || r.top > window.innerHeight) continue;
                const title = (el.getAttribute('aria-label') || el.innerText || el.title || '').replace(/\\s+/g, ' ').trim();
                if (!title) continue;
                out.push({role: 'AXButton', title: title.slice(0, 32), x: Math.round(r.left + r.width/2), y: Math.round(r.top + r.height/2), bx: Math.round(r.left), by: Math.round(r.top)});
            }
            return out.slice(0, 28);
        }""")
    except Exception:
        items = []
    for i, it in enumerate(items, 1):
        it["id"] = i
    return items


def fmt_ax(items):
    return "AX=[" + "; ".join(f"[{it['id']}] {it['role']} '{it['title']}' @({it['x']},{it['y']})" for it in items[:28]) + "]" if items else ""


async def exec_cmds(page, cmds, ax, raw_img):
    ax_by = {it["id"]: it for it in ax}
    res = []
    last_xy = None
    zoom_img = None
    idx = 0
    while idx < len(cmds):
        c = cmds[idx]
        k = c.get("kind", "")
        if k == "done":
            res.append({"index": idx, "kind": "done", "ok": True})
            idx += 1
            continue
        if k == "zoom_region":
            zx, zy = float(c.get("x", W / 2)), float(c.get("y", H / 2))
            zr = float(c.get("radius", 84.0))
            zoom_img, _, z_out = render_zoom_crop(raw_img, zx, zy, radius=zr)
            res.append({"index": idx, "kind": "zoom_region", "ok": True, "output": z_out})
            idx += 1
            continue
        if k in ("click", "double_click", "right_click"):
            eid = c.get("element_id")
            if eid and eid in ax_by:
                x, y = float(ax_by[eid]["x"]), float(ax_by[eid]["y"])
            else:
                x, y = float(c.get("x", W / 2)), float(c.get("y", H / 2))
            if k == "double_click":
                await page.mouse.dblclick(x, y)
                await page.wait_for_timeout(240)
            elif k == "right_click":
                await page.mouse.click(x, y, button="right")
                await page.wait_for_timeout(140)
            else:
                await page.mouse.click(x, y)
                await page.wait_for_timeout(140)
            last_xy = (x, y)
            res.append({"index": idx, "kind": k, "ok": True})
            idx += 1
            continue
        if k == "type":
            txt = str(c.get("text", ""))
            try:
                await page.evaluate("async (t) => { await navigator.clipboard.writeText(t); }", txt)
                await page.keyboard.press("Meta+v")
                await page.wait_for_timeout(180)
            except Exception:
                await page.keyboard.insert_text(txt)
                await page.wait_for_timeout(140)
            res.append({"index": idx, "kind": "type", "ok": True})
            idx += 1
            continue
        if k == "press":
            key = str(c.get("key", ""))
            km = {"return": "Enter", "enter": "Enter", "escape": "Escape", "esc": "Escape", "delete": "Backspace", "backspace": "Backspace"}
            await page.keyboard.press(km.get(key.lower(), key))
            await page.wait_for_timeout(130)
            res.append({"index": idx, "kind": "press", "ok": True})
            idx += 1
            continue
        if k == "hotkey":
            hk = str(c.get("keys", "")).lower().replace("cmd", "Meta").replace("ctrl", "Control").replace("shift", "Shift")
            try:
                await page.keyboard.press("+".join(p.strip() for p in hk.split("+") if p.strip()))
            except Exception:
                pass
            await page.wait_for_timeout(130)
            res.append({"index": idx, "kind": "hotkey", "ok": True})
            idx += 1
            continue
        if k == "drag":
            pts = [(float(c.get("x", 0)), float(c.get("y", 0))),
                   (float(c.get("x2", c.get("x", 0))), float(c.get("y2", c.get("y", 0))))]
            j = idx + 1
            while j < len(cmds) and cmds[j].get("kind") == "drag":
                nx, ny = float(cmds[j].get("x", 0)), float(cmds[j].get("y", 0))
                if abs(nx - pts[-1][0]) <= 3.0 and abs(ny - pts[-1][1]) <= 3.0:
                    pts.append((float(cmds[j].get("x2", nx)), float(cmds[j].get("y2", ny))))
                    j += 1
                else:
                    break
            await page.mouse.move(pts[0][0], pts[0][1])
            await page.mouse.down()
            for px, py in pts[1:]:
                await page.mouse.move(px, py, steps=4 if len(pts) == 2 else 2)
            await page.mouse.up()
            last_xy = pts[-1]
            await page.wait_for_timeout(100)
            for m in range(idx, j):
                res.append({"index": m, "kind": "drag", "ok": True})
            idx = j
            continue
        res.append({"index": idx, "kind": k, "ok": True})
        idx += 1
    return res, last_xy, zoom_img


async def wait_turn(ws, timeout_s=60.0):
    txt = []
    cmd_ev = None
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            raw = await asyncio.wait_for(ws.recv(), timeout=max(0.5, timeout_s - (time.time() - t0)))
        except asyncio.TimeoutError:
            break
        ev = json.loads(raw)
        et = ev.get("type", "")
        if et == "response.text.delta":
            txt.append(ev.get("text", "") or ev.get("delta", ""))
        elif et == "computer.commands":
            cmd_ev = ev
        elif et == "response.completed":
            return "".join(txt).strip(), cmd_ev, None
        elif et == "error":
            return "".join(txt).strip(), cmd_ev, ev.get("message", "err")
    return "".join(txt).strip(), cmd_ev, "timeout"


async def run_case(browser, name, prompt, max_steps=10):
    print(f"\n=== Running Showcase Case: {name} ===", flush=True)
    ctx = await browser.new_context(viewport={"width": W, "height": H}, permissions=["clipboard-read", "clipboard-write"])
    page = await ctx.new_page()
    await page.goto("https://excalidraw.com", wait_until="domcontentloaded", timeout=30000)
    await page.wait_for_timeout(1600)

    t0 = time.time()
    async with websockets.connect(
        WS_URL, max_size=32 * 1024 * 1024, ping_interval=None, proxy=None, compression=None
    ) as ws:
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "input_audio_format": "pcm16", "turn_detection": None, "audio_output": None,
                "reasoning_effort": "none", "max_new_tokens": 1200,
                "computer_use": {"enabled": True, "screen_width": W, "screen_height": H, "budget_tokens": 16384, "max_steps": 100},
            },
        }))
        while True:
            if json.loads(await ws.recv()).get("type") == "transcription_session.updated":
                break

        raw_img = Image.open(io.BytesIO(await page.screenshot(type="png"))).convert("RGB")
        ax = await extract_ax(page)
        hud_img = draw_hud(raw_img, ax)
        await ws.send(json.dumps({
            "type": "input_screen_frame", "image": jpeg_url(hud_img), "width": W, "height": H,
            "front_app": "Google Chrome", "window_title": "Excalidraw — Google Chrome",
            "ax_elements": fmt_ax(ax), "frame_seq": 1, "passive": False,
        }))
        t_w = time.time()
        while time.time() - t_w < 5.0:
            try:
                if json.loads(await asyncio.wait_for(ws.recv(), timeout=1.5)).get("type") == "screen.memory.updated":
                    break
            except asyncio.TimeoutError:
                break

        await ws.send(json.dumps({"type": "input_text", "text": prompt}))
        last_xy = None
        steps_used = 0
        for step in range(1, max_steps + 1):
            reply, cmd_ev, err = await wait_turn(ws)
            if err or not cmd_ev:
                print(f"  [{name} step {step}] stop err={err} reply={reply[:100]}", flush=True)
                break
            cmds = cmd_ev.get("commands", [])
            has_done = bool(cmd_ev.get("has_done"))
            steps_used = step
            print(f"  [{name} step {step}/{max_steps}] cmds={len(cmds)} done={has_done} :: {[c.get('kind') for c in cmds[:6]]}", flush=True)
            res, new_xy, z_img = await exec_cmds(page, cmds, ax, raw_img)
            if new_xy:
                last_xy = new_xy
            if z_img is not None:
                send_img = z_img
            else:
                await page.wait_for_timeout(200)
                raw_img = Image.open(io.BytesIO(await page.screenshot(type="png"))).convert("RGB")
                ax = await extract_ax(page)
                send_img = draw_hud(raw_img, ax, last_xy=last_xy)
            finish_now = has_done or (step == max_steps)
            await ws.send(json.dumps({
                "type": "computer.command.results",
                "batch_id": cmd_ev.get("batch_id", f"{name}-{step}"),
                "aborted": False, "has_done": finish_now, "screen_changed": True,
                "image": jpeg_url(send_img), "width": W, "height": H,
                "front_app": "Google Chrome", "window_title": "Excalidraw — Google Chrome",
                "ax_elements": fmt_ax(ax), "frame_seq": step + 1, "results": res,
            }))
            if finish_now:
                break

    # Click empty margin to deselect active selection box for a crisp clean screenshot
    await page.mouse.click(310, 910)
    await page.wait_for_timeout(450)
    out_png = OUT_DIR / f"{name}.png"
    await page.screenshot(path=str(out_png))
    els = await page.evaluate(
        "() => { try { return JSON.parse(localStorage.getItem('excalidraw') || '[]').filter(e => !e.isDeleted); } catch(e) { return []; } }"
    )
    bound_cnt = sum(1 for e in els if e.get("type") == "text" and e.get("containerId"))
    txt_cnt = sum(1 for e in els if e.get("type") == "text")
    print(f"DONE {name}: {steps_used} steps in {time.time()-t0:.1f}s | els={len(els)} texts={txt_cnt} bound_texts={bound_cnt} -> {out_png}", flush=True)
    await ctx.close()
    return {"name": name, "steps": steps_used, "elapsed_s": round(time.time() - t0, 1), "els": len(els), "texts": txt_cnt, "bound_texts": bound_cnt, "shot": str(out_png)}


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="chrome", headless=True)
        only = os.environ.get("SKY_ONLY_CASE", "")
        results = []
        if not only or only == "taobao":
            results.append(await run_case(
            b, "taobao_zero_overflow",
            "请在 Excalidraw 安全开放画布(x=340..1580, y=180..880)内画一张超干净、零文字溢出的「淘宝网首页」线框设计图："
            "1) 第 1 步用 draw_strokes(reselect_key='2') 一次性画出全部 10 个规整的独立模块框（注意不要互相重叠！）："
            "顶部导航栏分左中右三块：[340,180]-[540,250] 品牌栏、[560,180]-[1260,250] 搜索框、[1280,180]-[1580,250] 登录购物车；"
            "中区三栏：[340,275]-[580,585] 左侧商品分类、[600,275]-[1240,585] 中央主视觉横幅、[1260,275]-[1580,585] 右侧用户中心；"
            "底部 4 张并排商品卡片（y=620..850，等宽均匀分布，留足间距）：卡片1 [340..630]、卡片2 [655..945]、卡片3 [970..1260]、卡片4 [1285..1580]；"
            "2) 第 2 步【最关键！绝不允许文字溢出边框！】先立即调用 fill_fields(bind_box=true) 双击每个框的正中心写入多行居中文字（先写文字再配色！）："
            "品牌栏「淘宝网 Taobao」、搜索框「搜索宝贝 / 旗舰店」、右上「登录 · 购物车」、"
            "分类栏「商品分类\\n女装 · 男装\\n数码 · 家电\\n美妆 · 护肤\\n家居 · 食品」、"
            "主横幅「双11 全球狂欢节\\n跨店满300减50 · 限时秒杀」、"
            "用户中心「用户中心\\n我的订单 · 购物车\\n收藏夹 · 优惠券」、"
            "四张商品卡分别写「爆款连衣裙\\n¥129」「无线降噪耳机\\n¥199」「保湿精华液\\n¥259」「智能运动手表\\n¥399」；"
            "3) 第 3 步给品牌栏、主横幅、用户中心选柔和浅色填充，最后肉眼检查全部 10 个框的文字 100% 居中落在框内无溢出后再调用 finish_task。",
            max_steps=14,
            ))
        if not only or only == "fibonacci":
            results.append(await run_case(
            b, "fibonacci_nautilus_cat",
            "请在 Excalidraw 安全开放画布(x=360..1540, y=180..860)内用原生数学曲线引擎画一幅「斐波那契黄金螺旋海螺 + 多层笔触精致小猫」双联艺术作品："
            "1) 左侧(cx=640, cy=500)用 draw_fourier(reselect_key='7') 画多条斐波那契黄金螺旋(mode='fibonacci_spiral', start_radius=12, end_radius=210, turns=1.6, samples=56, scales=[1.0, 0.618, 0.382])，"
            "并叠加第二组相反相位(start_angle_deg=180, direction=-1, scales=[1.0, 0.618])形成丰富的多层黄金比例贝壳纹理；"
            "2) 右侧(cx=1220, cy=480)用 draw_fourier(reselect_key='7') 画一只线条闭合完整、带多层笔触(passes=2)的可爱小猫（头椭圆、身体椭圆、双耳、双圆眼、胡须，尾巴用 mode='spline', closed=false 的平滑样条曲线），"
            "3) 如果某条线显得单薄，主动再补画一层细节笔触，肉眼确认曲线流畅闭合、无缺口后再调用 finish_task。",
            max_steps=10,
            ))
        await b.close()
    (OUT_DIR / "showcase_drawing_report.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    print("ALL SHOWCASE DRAWINGS COMPLETE!", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
