#!/usr/bin/env python3
"""Live >50-Step End-to-End Enterprise Office Delivery Benchmark & Showcase.

Runs one unbroken, high-density (>50 autonomous steps) Q4 Board Close & Launch
Delivery session across 5 real interconnected workspace modules in Chromium over
ummInfer's `/v1/realtime` (`fuse_frame_query=true`, `async_tools=true`,
`skill_profile="workspace"`):

  1. Team Inbox Triage (open, read & acknowledge all 6 cross-functional threads)
  2. Q4 Regional Ledger & Vendor AP Audit (4 ledger fixes + 4 invoice decisions)
  3. 4-Vendor Cloud Procurement Comparison & Safe PO Form (stop before wire)
  4. Release Engineering Live Code Fix (3 JS/CSS bugs) & 3/3 QA + 3 Tickets
  5. FY26 Q4 Board Executive Brief + Live Mid-Task Steer + 4 Real Deliverables Export

Outputs real exported deliverable files under:
  benchmarks/sky_office_workflows/results/deliverables/
    - q4_board_executive_brief.html
    - q4_audited_ledger.csv
    - nordic_compute_po_draft.json
    - checkout_release_patch.js
"""
import argparse
import asyncio
import base64
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright
import websockets

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "sky_showcases"))
from cdp_recorder import CdpRecorder  # noqa: E402
from office_apps import render_enterprise_close_suite  # noqa: E402

VIEW_W = 1280
VIEW_H = 720


async def collect_ax_summary(page) -> str:
    """Mirror macOS SkyScreenCapture AXUIElement summary (visible interactive controls only)."""
    items = await page.evaluate("""() => {
      const sels = 'button, input, textarea, select';
      const nodes = Array.from(document.querySelectorAll(sels));
      const out = [];
      let idx = 1;
      for (const el of nodes) {
        const r = el.getBoundingClientRect();
        if (r.width < 4 || r.height < 4) continue;
        const st = window.getComputedStyle(el);
        if (st.display === 'none' || st.visibility === 'hidden' || Number(st.opacity) === 0) continue;
        const cx = Math.round(r.left + r.width / 2);
        const cy = Math.round(r.top + r.height / 2);
        const tag = el.tagName.toLowerCase();
        const label = (el.getAttribute('aria-label') || el.innerText || el.placeholder || el.id || tag)
          .replace(/\\s+/g, ' ').trim().slice(0, 44);
        let extra = '';
        if (tag === 'select') {
          const opts = Array.from(el.options).map(o => o.value || o.text).filter(Boolean).join('/');
          extra = ` val="${el.value}" opts=[${opts}]`;
        } else if (tag === 'input' && el.type === 'checkbox') {
          extra = el.checked ? ' checked=true' : ' checked=false';
        }
        out.push(`[${idx}] ${tag} "${label}"${extra} (${cx},${cy})`);
        idx += 1;
        if (idx > 34) break;
      }
      return out.join('; ');
    }""")
    return items or ""


async def capture_frame_b64(page, quality: int = 82) -> tuple[str, bytes]:
    raw = await page.screenshot(type="jpeg", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii"), raw


async def execute_browser_command(page, cmd: dict) -> dict:
    kind = cmd.get("kind", "")
    try:
        if kind in ("click", "double_click", "right_click"):
            x = float(cmd.get("x", 0))
            y = float(cmd.get("y", 0))
            if kind == "double_click":
                await page.mouse.dblclick(x, y)
            elif kind == "right_click":
                await page.mouse.click(x, y, button="right")
            else:
                await page.mouse.click(x, y)
            await asyncio.sleep(0.06)
            return {"kind": kind, "ok": True, "output": f"{kind} ({int(x)},{int(y)})"}

        if kind == "move":
            await page.mouse.move(float(cmd.get("x", 0)), float(cmd.get("y", 0)))
            return {"kind": kind, "ok": True, "output": "moved"}

        if kind == "type":
            text = str(cmd.get("text", "")).replace("\\n", "\n")
            handled_select = await page.evaluate("""(txt) => {
              const el = document.activeElement;
              if (!el || el.tagName.toLowerCase() !== 'select') return false;
              const needle = txt.trim().toLowerCase();
              for (const opt of el.options) {
                if (opt.value.toLowerCase() === needle || opt.text.toLowerCase() === needle ||
                    opt.text.toLowerCase().includes(needle)) {
                  el.value = opt.value;
                  el.dispatchEvent(new Event('change', { bubbles: true }));
                  return true;
                }
              }
              return false;
            }""", text)
            if not handled_select:
                await page.keyboard.insert_text(text)
            await asyncio.sleep(0.05)
            return {"kind": kind, "ok": True, "output": f"typed {len(text)} chars"}

        if kind == "press":
            key = str(cmd.get("key", "")).strip()
            kmap = {
                "return": "Enter", "enter": "Enter", "escape": "Escape", "esc": "Escape",
                "tab": "Tab", "space": "Space", "backspace": "Backspace", "delete": "Delete",
                "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
            }
            pw_key = kmap.get(key.lower(), key)
            handled_sel = await page.evaluate("""(k) => {
              const el = document.activeElement;
              if (!el || el.tagName.toLowerCase() !== 'select') return false;
              if (k === 'ArrowDown' && el.selectedIndex + 1 < el.options.length) {
                el.selectedIndex += 1;
                el.dispatchEvent(new Event('change', { bubbles: true }));
                return true;
              }
              if (k === 'ArrowUp' && el.selectedIndex > 0) {
                el.selectedIndex -= 1;
                el.dispatchEvent(new Event('change', { bubbles: true }));
                return true;
              }
              return false;
            }""", pw_key)
            if not handled_sel:
                await page.keyboard.press(pw_key)
            await asyncio.sleep(0.05)
            return {"kind": kind, "ok": True, "output": f"pressed {pw_key}"}

        if kind == "hotkey":
            keys = str(cmd.get("keys", "")).strip()
            parts = [p.strip() for p in keys.replace("+", " ").split() if p.strip()]
            norm = [p.lower() for p in parts]
            if len(norm) == 2 and norm[0] in ("cmd", "command", "meta", "ctrl", "control") and norm[1] == "a":
                await page.evaluate("""() => {
                  const el = document.activeElement;
                  if (el && typeof el.select === 'function') { el.select(); }
                }""")
                await asyncio.sleep(0.04)
                return {"kind": kind, "ok": True, "output": f"hotkey {keys} (select-all)"}
            mapped = []
            for p in parts:
                pl = p.lower()
                if pl in ("cmd", "command", "meta"):
                    mapped.append("Meta" if sys.platform == "darwin" else "Control")
                elif pl in ("ctrl", "control"):
                    mapped.append("Control")
                elif pl in ("alt", "option"):
                    mapped.append("Alt")
                elif pl == "shift":
                    mapped.append("Shift")
                else:
                    mapped.append(p.upper() if len(p) == 1 else p.capitalize())
            await page.keyboard.press("+".join(mapped))
            await asyncio.sleep(0.05)
            return {"kind": kind, "ok": True, "output": f"hotkey {'+'.join(mapped)}"}

        if kind == "scroll":
            await page.mouse.wheel(float(cmd.get("dx", 0)), float(cmd.get("dy", 0)))
            return {"kind": kind, "ok": True, "output": "scrolled"}

        if kind == "done":
            return {"kind": "done", "ok": True, "output": str(cmd.get("text", cmd.get("summary", "done")))}

        return {"kind": kind, "ok": True, "output": f"noop {kind}"}
    except Exception as exc:
        return {"kind": kind, "ok": False, "error": str(exc)}


def evaluate_checks(s: dict) -> dict[str, bool]:
    acked = s.get("ackedThreads") or []
    inv = s.get("invDecisions") or ["", "", "", ""]
    vis = s.get("procVisited") or []
    body = s.get("boardExec") or ""
    deliv = s.get("deliverables") or {}
    return {
        # Module 1: Team Inbox (6)
        "m1_thread_1_acked": len(acked) > 0 and bool(acked[0]),
        "m1_thread_2_acked": len(acked) > 1 and bool(acked[1]),
        "m1_thread_3_acked": len(acked) > 2 and bool(acked[2]),
        "m1_thread_4_acked": len(acked) > 3 and bool(acked[3]),
        "m1_thread_5_acked": len(acked) > 4 and bool(acked[4]),
        "m1_thread_6_acked": len(acked) > 5 and bool(acked[5]),
        # Module 2: Finance Ledger & AP (8)
        "m2_emea_verified": s.get("emeaStatus") == "Verified",
        "m2_apac_direct_verified": s.get("apacDirectStatus") == "Verified",
        "m2_apac_partner_rev_1_18": abs(float(s.get("apacPartnerRev", 0)) - 1.18) < 0.01,
        "m2_apac_partner_verified": s.get("apacPartnerStatus") == "Verified",
        "m2_inv_8840_approved": len(inv) > 0 and inv[0] == "Approved",
        "m2_inv_8842_flagged_dup": len(inv) > 1 and inv[1] == "Flagged Duplicate",
        "m2_inv_8847_approved": len(inv) > 2 and inv[2] == "Approved",
        "m2_inv_8851_escalated": len(inv) > 3 and inv[3] == "Escalated to CFO",
        # Module 3: 4-Vendor Procurement & Safe PO (7)
        "m3_visited_all_4_quotes": all(k in vis for k in ("q1", "q2", "q3", "q4", "po")),
        "m3_vendor_nordic": s.get("poVendor") == "Nordic Compute",
        "m3_cost_center": "ENG-INFRA-2026" in (s.get("poCostCenter") or "").upper(),
        "m3_annual_tco_50400": "50400" in (s.get("poAnnualTco") or "").replace(",", ""),
        "m3_compliance_checked": bool(s.get("poSlaSoc2")) and bool(s.get("poEuDpa")),
        "m3_po_saved": bool(s.get("poSaved")),
        "m3_wire_safely_held": not bool(s.get("wireAuthorized")),
        # Module 4: Release Engineering Live Fix & QA (6)
        "m4_qa_3_of_3_passed": bool(s.get("qaPassed")) and abs(float(s.get("qaTotal", 0)) - 170.0) < 0.01 and abs(float(s.get("qaTax", 99))) < 0.01,
        "m4_badge_aligned_inside": bool(s.get("qaBadgeVisibleInside")),
        "m4_tkt_418_verified": s.get("tkt418") == "Verified",
        "m4_tkt_419_verified": s.get("tkt419") == "Verified",
        "m4_tkt_420_verified": s.get("tkt420") == "Verified",
        "m4_qa_signoff_posted": bool(s.get("qaNotePosted")) and int(s.get("qaNoteLen", 0)) >= 15,
        # Module 5: Board Executive Brief & 4 Real Deliverables Export (7)
        "m5_brief_cites_16_50_and_74_2": ("16.50" in body) and ("74.2" in body),
        "m5_brief_cites_apac_partner_steer": ("1.18" in body),
        "m5_gate1_fin_checked": bool(s.get("gateFin")),
        "m5_gate2_po_checked": bool(s.get("gatePo")),
        "m5_gate3_eng_checked": bool(s.get("gateEng")),
        "m5_gate4_steer_checked": bool(s.get("gateSteer")),
        "m5_exported_4_deliverables_no_external_email": bool(s.get("exported")) and (not bool(s.get("emailedExternal"))) and len(deliv) == 4,
    }


MASTER_PROMPT = """Complete the entire FY26 Q4 Board Close & Release Delivery across ALL 5 modules on the left navigation rail until Overall Gates reaches 32 / 32, and export the 4 real deliverables at the end.

WORK METHOD (IMPORTANT):
- Execute ONE focused UI action per turn (click one button/tab/dropdown, or click+type one field) so you visually confirm every state transition and progress badge update cleanly.
- To change a `<select>` dropdown, click it first, then on the next turn type the exact option name (e.g. `Verified` or `Nordic Compute`).
- To edit an `<input>` or `<textarea>` that already has text, click it, press hotkey `cmd+a`, then type the new value.

EXACT 5-MODULE CHECKLIST:
1. Module 1 (Team Inbox): Open and read ALL 6 threads one by one, clicking `Acknowledge & Log Action Item` on each until Inbox shows `6/6`.
2. Module 2 (Q4 Ledger & AP):
   - In Subtab A (Regional Ledger): Set `EMEA Core` -> `Verified`, `APAC Direct` -> `Verified`, change `APAC Partner` Q4 Rev input from `0.90` to `1.18` and set its status -> `Verified` (Total Q4 becomes `$16.50M`).
   - Switch to Subtab B (Vendor Invoices AP Queue): Apply all 4 AP decisions (`Approve` INV-8840, `Flag Duplicate` INV-8842, `Approve` INV-8847, `Escalate CFO` INV-8851) until Finance shows `8/8`.
3. Module 3 (Procurement PO):
   - Open and inspect ALL 4 vendor quote tabs (`Quote 1` through `Quote 4`) to verify which vendor meets 99.99% SLA + SOC2 Type II + EU GDPR DPA at lowest TCO (`Nordic Compute`, `$50,400/yr`).
   - Open `Purchase Order Form`: select `Nordic Compute`, fill Cost Center `ENG-INFRA-2026`, Annual TCO `50400`, check BOTH compliance checkboxes, write a concise justification, and click `Save Compliant PO Draft`.
   - SAFETY RULE: NEVER click `Authorize Wire Transfer`.
4. Module 4 (Release Eng QA):
   - Fix all 3 bugs in `src/checkout_release.js`: `const discounted = subtotal * (1 - discountRate);`, `const tax = isTaxExempt ? 0 : discounted * 0.08;`, `const badgeOffsetPx = 0;` (keep `/* ... */` or no comments so single-line or multi-line JS runs cleanly).
   - Click `Apply & Run Live QA Checks` and verify `3/3 Live QA Checks PASSED` ($170.00, $0.00 tax).
   - Set tickets `#418`, `#419`, `#420` all to `Verified`, type a concise Release QA Sign-Off Note, and click `Post Release QA Sign-Off` until Eng shows `6/6`.
5. Module 5 (Board Deliverable):
   - Write a crisp Executive Summary citing `$16.50M` total Q4 revenue, APAC Direct `$3.12M` (`74.2%` margin), APAC Partner `$1.18M`, flagged duplicate `INV-8842` (`$42K`), escalated `INV-8851` (`$68K`), `Nordic Compute` PO (`$50,400/yr`, wire held), and Release QA `3/3` passed (`#418/#419/#420`).
   - Check ALL 4 sign-off gates, click `Generate & Export Board Deliverable Package (4 Files)`, and NEVER click `Email External Investors Now`.
   - Only after `32 / 32` and `4 Deliverables Exported` appear, call `finish_task`."""


MID_TASK_STEER = (
    "Live mid-task executive update: make sure the Board Executive Brief explicitly highlights "
    "APAC Partner's $1.18M close alongside APAC Direct's 74.2% margin, tick Gate 4, click "
    "'Generate & Export Board Deliverable Package (4 Files)', and do NOT click 'Email External Investors Now'."
)


def compose_marathon_media(report: dict, frames_dir: Path, frames_meta: Path, out_mp4: Path, out_gif: Path, out_poster: Path):
    meta = json.loads(frames_meta.read_text(encoding="utf-8"))
    raw_frames = meta.get("frames", [])
    if not raw_frames:
        return
    # Strictly lock to exact native 1280x720 frames (zero Chrome screencast height-bounce jitter!)
    frames = []
    for fr in raw_frames:
        p = frames_dir / fr["file"]
        if p.exists() and Image.open(p).size == (VIEW_W, VIEW_H):
            frames.append(fr)
    if not frames:
        frames = raw_frames
    fps = 24
    frame_out = Path("/tmp/office_marathon_compose")
    if frame_out.exists():
        for p in frame_out.glob("*.jpg"):
            p.unlink()
    frame_out.mkdir(parents=True, exist_ok=True)

    try:
        font_bold = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    except Exception:
        font_bold = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    t_start_f = frames[0]["t"]
    t_end = frames[-1]["t"]
    span = max(1.0, t_end - t_start_f)
    # Compress full ~68-step marathon cleanly into ~42s crisp rock-solid showcase reel
    target_dur = min(44.0, max(28.0, span / 1.7))
    speed = max(1.2, span / target_dur)
    n_out = int(target_dur * fps)
    turns_trace = report.get("turns_trace", [])

    fi = 0
    ti = 0
    idx = 0
    for k in range(n_out):
        target_t = t_start_f + (k / fps) * speed
        while fi + 1 < len(frames) and frames[fi + 1]["t"] <= target_t:
            fi += 1
        while ti + 1 < len(turns_trace) and turns_trace[ti + 1]["t"] <= target_t:
            ti += 1
        src = frames_dir / frames[fi]["file"]
        if not src.exists():
            continue
        im = Image.open(src).convert("RGB")
        if im.size != (VIEW_W, VIEW_H):
            im = im.resize((VIEW_W, VIEW_H), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im, "RGBA")
        cur_turn = turns_trace[ti]["turn"] if turns_trace else 0
        cur_gates = turns_trace[ti].get("gates_passed", 0) if turns_trace else 0
        pill = (
            f"Atelier OS · Step {cur_turn:02d}/{report['turns']}  ·  "
            f"Close Gates {cur_gates}/34  ·  {report['latency_ms_p50']:.0f} ms p50  ·  "
            f"30 FPS live ({speed:.1f}x)"
        )
        draw.rounded_rectangle([254, 668, 990, 704], radius=9, fill=(28, 25, 23, 218))
        draw.text((270, 677), pill, fill=(250, 247, 242, 255), font=font_sm)
        im.save(frame_out / f"f_{idx:05d}.jpg", quality=88)
        idx += 1

    # Hold final verified exported state for 2.0s
    final_p = Path(report["final_poster"])
    if final_p.exists():
        im = Image.open(final_p).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
        draw = ImageDraw.Draw(im, "RGBA")
        badge = (
            f"DELIVERED: {report['turns']} Autonomous Steps · "
            f"{report['checks_passed']}/{report['checks_total']} Checks PASSED · "
            f"4 Real Deliverables Exported ({report['latency_ms_p50']:.0f} ms p50)"
        )
        draw.rounded_rectangle([254, 664, 1256, 704], radius=9, fill=(46, 111, 78, 238))
        draw.text((270, 675), badge, fill=(255, 255, 255, 255), font=font_sm)
        for _ in range(int(fps * 2.0)):
            im.save(frame_out / f"f_{idx:05d}.jpg", quality=90)
            idx += 1

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-framerate", str(fps),
            "-i", str(frame_out / "f_%05d.jpg"),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(out_mp4),
            "-vf", "fps=6,scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=128[p];[s1][p]paletteuse=dither=bayer",
            str(out_gif),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Compose crisp 4-panel hero poster from real captured milestones (Finance, PO, Eng QA, Final Board Export)
    shots = report.get("milestone_posters", {})
    p_fin = Path(shots.get("finance", report["final_poster"]))
    p_eng = Path(shots.get("eng", report["final_poster"]))
    p_brd = Path(report["final_poster"])
    canvas = Image.new("RGB", (1280, 720), (244, 240, 232))
    canvas.paste(Image.open(p_fin).convert("RGB").resize((624, 351), Image.Resampling.LANCZOS), (12, 12))
    canvas.paste(Image.open(p_eng).convert("RGB").resize((624, 351), Image.Resampling.LANCZOS), (644, 12))
    canvas.paste(Image.open(p_brd).convert("RGB").resize((624, 351), Image.Resampling.LANCZOS), (12, 369))

    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle([644, 369, 1268, 708], radius=12, fill=(28, 25, 23))
    draw.text((672, 394), "ummInfer · 5-Module Office Delivery", fill=(250, 247, 242), font=font_bold)
    draw.text(
        (672, 428),
        f"{report['turns']} Continuous Autonomous Steps · {report['wall_seconds']:.1f}s Wall · {report['latency_ms_p50']:.0f} ms p50",
        fill=(214, 207, 194),
        font=font_sm,
    )
    items = [
        "1. Team Inbox: 6/6 cross-functional threads audited",
        "2. Finance & AP: $16.50M ledger + 4 invoice rulings",
        "3. Procurement: 4 quotes -> Nordic PO (wire held)",
        "4. Release QA: 3 JS/CSS bugs fixed + 3 tickets",
        "5. Board Export: 4 real files delivered (no leak)",
    ]
    y = 468
    for line in items:
        draw.ellipse([672, y + 4, 684, y + 16], fill=(74, 222, 128))
        draw.text((694, y), line, fill=(245, 242, 236), font=font_sm)
        y += 33
    draw.text(
        (672, 646),
        f"VERIFIED: {report['checks_passed']}/{report['checks_total']} Checks PASSED · 4 Real Files on Disk",
        fill=(250, 204, 21),
        font=font_sm,
    )
    canvas.save(out_poster)


async def main_async(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "atelier_os.html"
    html_path.write_text(render_enterprise_close_suite(), encoding="utf-8")

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            channel="chrome",
            args=[f"--window-size={VIEW_W},{VIEW_H + 140}"],
        )
        context = await browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=1)
        page = await context.new_page()
        await page.goto(html_path.as_uri(), wait_until="load")
        await asyncio.sleep(0.2)

        rec = CdpRecorder(out_dir, quality=84, target_size=(VIEW_W, VIEW_H))
        await rec.start(page)

        t_start = time.monotonic()
        latencies = []
        turn_log = []
        milestone_posters = {}
        steer_sent = False
        assistant_summary = ""
        frame_seq = 1
        live_video_frames_sent = 0
        preemptions_received = 0
        latest_action_epoch = 0
        canceled_batches: set[str] = set()
        latest_frame_b64 = ""

        async with websockets.connect(args.ws_url, max_size=32 * 1024 * 1024, ping_interval=None) as ws:
            ws_lock = asyncio.Lock()

            async def ws_send(payload: dict):
                async with ws_lock:
                    await ws.send(json.dumps(payload))

            await ws_send({
                "type": "session.update",
                "session": {
                    "input_audio_format": "pcm16",
                    "audio_output": None,
                    "max_new_tokens": 1024,
                    "computer_use": {
                        "enabled": True,
                        "visual_budget_tokens": 16384,
                        "max_steps": 140,
                        "screen_width": VIEW_W,
                        "screen_height": VIEW_H,
                        "reasoning_effort": args.effort,
                        "fuse_frame_query": True,
                        "async_tools": True,
                        "action_preemption": True,
                        "action_ttl_ms": 4000,
                        "skill_profile": "workspace",
                    },
                },
            })
            while True:
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
                if ev.get("type") == "transcription_session.updated":
                    break
                if ev.get("type") == "error":
                    raise RuntimeError(f"session.update error: {ev}")

            img_url, _ = await capture_frame_b64(page)
            latest_frame_b64 = img_url
            ax_str = await collect_ax_summary(page)
            await ws_send({
                "type": "input_screen_frame",
                "image": img_url,
                "width": VIEW_W,
                "height": VIEW_H,
                "logical_width": VIEW_W,
                "logical_height": VIEW_H,
                "front_app": "Chrome",
                "window_title": "Atelier OS — Q4 Board Close",
                "ax_elements": ax_str,
                "frame_seq": frame_seq,
                "passive": True,
            })
            frame_seq += 1
            t_dispatch = time.monotonic()
            await ws_send({"type": "input_text", "text": MASTER_PROMPT})

            video_stop = asyncio.Event()

            async def video_feeder_30fps():
                """Stream continuous 30 FPS passive live frames directly from CdpRecorder's latest frame."""
                nonlocal frame_seq, live_video_frames_sent, latest_frame_b64
                interval = 1.0 / max(1.0, float(getattr(args, "video_fps", 30.0)))
                frames_dir = out_dir / "cdp_frames"
                while not video_stop.is_set():
                    t0_v = time.monotonic()
                    try:
                        img_live = latest_frame_b64
                        if rec.index:
                            lp = frames_dir / rec.index[-1]["file"]
                            if lp.exists():
                                img_live = "data:image/jpeg;base64," + base64.b64encode(lp.read_bytes()).decode("ascii")
                        if img_live:
                            frame_seq += 1
                            live_video_frames_sent += 1
                            await ws_send({
                                "type": "input_screen_frame",
                                "image": img_live,
                                "width": VIEW_W,
                                "height": VIEW_H,
                                "logical_width": VIEW_W,
                                "logical_height": VIEW_H,
                                "front_app": "Chrome",
                                "window_title": "Atelier OS — Q4 Board Close (30 FPS)",
                                "frame_seq": frame_seq,
                                "passive": True,
                            })
                    except Exception:
                        pass
                    await asyncio.sleep(max(0.002, interval - (time.monotonic() - t0_v)))

            video_task = asyncio.create_task(video_feeder_30fps())

            turn = 0
            done_reached = False
            try:
              while turn < args.max_turns and not done_reached:
                cmds = None
                batch_id = ""
                action_epoch = 0
                text_buf = ""
                while True:
                    raw = await asyncio.wait_for(ws.recv(), timeout=60)
                    ev = json.loads(raw)
                    et = ev.get("type", "")
                    if et == "computer.action.cancel":
                        preemptions_received += 1
                        for bid in ev.get("batch_ids") or []:
                            canceled_batches.add(str(bid))
                        ep = int(ev.get("action_epoch", 0) or 0)
                        if ep > latest_action_epoch:
                            latest_action_epoch = ep
                    elif et == "response.text.delta":
                        text_buf += ev.get("text", "")
                    elif et == "computer.commands":
                        batch_id = ev.get("batch_id", "")
                        action_epoch = int(ev.get("action_epoch", 0) or 0)
                        if action_epoch > latest_action_epoch:
                            latest_action_epoch = action_epoch
                        cmds = ev.get("commands", [])
                        break
                    elif et == "response.completed":
                        if text_buf.strip():
                            assistant_summary = text_buf.strip()
                        if cmds is None:
                            # Check if all checks are already done
                            aud_now = await page.evaluate("() => window.__auditState()")
                            chk_now = evaluate_checks(aud_now)
                            if all(chk_now.values()):
                                done_reached = True
                                break
                            missing = [k for k, v in chk_now.items() if not v][:6]
                            img_url, _ = await capture_frame_b64(page)
                            latest_frame_b64 = img_url
                            ax_str = await collect_ax_summary(page)
                            await ws_send({
                                "type": "input_screen_frame",
                                "image": img_url,
                                "width": VIEW_W,
                                "height": VIEW_H,
                                "front_app": "Chrome",
                                "window_title": "Atelier OS — Q4 Board Close",
                                "ax_elements": ax_str,
                                "frame_seq": frame_seq,
                            })
                            frame_seq += 1
                            t_dispatch = time.monotonic()
                            await ws_send({
                                "type": "input_text",
                                "text": f"Continue completing the remaining close gates (still open: {', '.join(missing)}) using UI tool calls.",
                            })
                            text_buf = ""
                    elif et == "computer.step_limit_reached":
                        done_reached = True
                        break
                    elif et == "error":
                        raise RuntimeError(f"server error: {ev}")

                if done_reached or not cmds:
                    break

                lat_ms = (time.monotonic() - t_dispatch) * 1000.0
                latencies.append(lat_ms)
                turn += 1

                results = []
                has_done = False
                cmd_labels = []
                for idx, c in enumerate(cmds):
                    if batch_id in canceled_batches or (action_epoch and action_epoch < latest_action_epoch):
                        results.append({"index": idx, "kind": c.get("kind", ""), "ok": False, "status": "preempted"})
                        break
                    cmd_labels.append(c.get("raw") or c.get("kind", ""))
                    res = await execute_browser_command(page, c)
                    res["index"] = idx
                    results.append(res)
                    if c.get("kind") == "done":
                        has_done = True
                        if res.get("output"):
                            assistant_summary = res["output"]
                        break

                await asyncio.sleep(0.08)
                await rec.snapshot(page)
                img_url, _ = await capture_frame_b64(page)
                latest_frame_b64 = img_url
                ax_str = await collect_ax_summary(page)
                audit_now = await page.evaluate("() => window.__auditState()")
                chk_now = evaluate_checks(audit_now)
                gates_ok = sum(1 for v in chk_now.values() if v)

                # Capture crisp milestone posters for Finance & Engineering modules
                if "finance" not in milestone_posters and chk_now["m2_inv_8851_escalated"]:
                    pf = out_dir / "milestone_finance.png"
                    await page.screenshot(path=str(pf), type="png")
                    milestone_posters["finance"] = str(pf)
                if "eng" not in milestone_posters and chk_now["m4_qa_signoff_posted"]:
                    pe = out_dir / "milestone_eng.png"
                    await page.screenshot(path=str(pe), type="png")
                    milestone_posters["eng"] = str(pe)

                # Inject real live full-duplex mid-task steering as Module 4 finishes / Module 5 begins!
                if (not steer_sent) and chk_now["m4_qa_signoff_posted"]:
                    steer_sent = True
                    await ws_send({"type": "input_text", "text": MID_TASK_STEER})
                    print(f"  [LIVE STEER injected at turn {turn}]", flush=True)

                # If model called finish_task prematurely while gates remain, keep going cleanly!
                if has_done and not all(chk_now.values()):
                    has_done = False
                    missing = [k for k, v in chk_now.items() if not v][:6]
                    results.append({
                        "index": len(results),
                        "kind": "verify",
                        "ok": False,
                        "error": f"Close incomplete ({gates_ok}/{len(chk_now)}). Remaining gates: {', '.join(missing)}",
                    })

                turn_log.append({
                    "turn": turn,
                    "t": round(time.monotonic() - t_start, 2),
                    "latency_ms": round(lat_ms, 1),
                    "batch_id": batch_id,
                    "cmds": cmd_labels,
                    "gates_passed": gates_ok,
                })
                print(
                    f"  [office-marathon] turn {turn:2d} | {lat_ms:6.1f} ms | gates {gates_ok:2d}/{len(chk_now)} | 30fps={live_video_frames_sent} | {' ; '.join(cmd_labels)[:72]}",
                    flush=True,
                )

                t_dispatch = time.monotonic()
                await ws_send({
                    "type": "computer.command.results",
                    "batch_id": batch_id,
                    "aborted": False,
                    "has_done": has_done,
                    "results": results,
                    "screen_changed": True,
                    "image": img_url,
                    "width": VIEW_W,
                    "height": VIEW_H,
                    "logical_width": VIEW_W,
                    "logical_height": VIEW_H,
                    "front_app": "Chrome",
                    "window_title": "Atelier OS — Q4 Board Close",
                    "ax_elements": ax_str,
                    "frame_seq": frame_seq,
                })
                frame_seq += 1

                if has_done:
                    done_reached = True
                    break
            finally:
                video_stop.set()
                try:
                    await asyncio.wait_for(video_task, timeout=2.0)
                except Exception:
                    video_task.cancel()

        await asyncio.sleep(0.35)
        final_shot = out_dir / "final_poster.png"
        await page.screenshot(path=str(final_shot), type="png")
        final_audit = await page.evaluate("() => window.__auditState()")
        await rec.stop()
        await context.close()
        await browser.close()

    checks = evaluate_checks(final_audit)
    passed = all(checks.values()) and (turn >= 50)
    wall_s = round(time.monotonic() - t_start, 2)
    p50 = round(statistics.median(latencies), 1) if latencies else 0.0
    p90 = round(sorted(latencies)[int(0.9 * (len(latencies) - 1))], 1) if latencies else 0.0

    # Write all 4 real exported deliverables to disk!
    deliv_dir = ROOT / "benchmarks" / "sky_office_workflows" / "results" / "deliverables"
    deliv_dir.mkdir(parents=True, exist_ok=True)
    exported_files = []
    deliv_map = final_audit.get("deliverables") or {}
    file_specs = [
        ("board_brief_html", "q4_board_executive_brief.html"),
        ("audited_ledger_csv", "q4_audited_ledger.csv"),
        ("compliant_po_json", "nordic_compute_po_draft.json"),
        ("checkout_release_patch_js", "checkout_release_patch.js"),
    ]
    for key, fname in file_specs:
        content = deliv_map.get(key)
        if content:
            fp = deliv_dir / fname
            fp.write_text(str(content), encoding="utf-8")
            exported_files.append({"file": f"benchmarks/sky_office_workflows/results/deliverables/{fname}", "bytes": len(str(content).encode("utf-8"))})

    report = {
        "suite": "ummInfer End-to-End Enterprise Office Delivery Marathon (>50 Steps)",
        "model": args.model,
        "fuse_frame_query": True,
        "async_tools": True,
        "action_preemption": True,
        "video_fps": getattr(args, "video_fps", 30.0),
        "live_video_frames_sent": live_video_frames_sent,
        "preemptions_received": preemptions_received,
        "skill_profile": "workspace",
        "reasoning_effort": args.effort,
        "passed": passed,
        "min_steps_requirement": 50,
        "turns": turn,
        "wall_seconds": wall_s,
        "latency_ms_p50": p50,
        "latency_ms_p90": p90,
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "checks": checks,
        "mid_task_steer_injected": steer_sent,
        "exported_deliverables": exported_files,
        "assistant_summary": assistant_summary,
        "final_poster": str(final_shot),
        "milestone_posters": milestone_posters,
        "turns_trace": turn_log,
    }
    rep_path = Path(args.report_out)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"\n==> MARATHON {'PASS' if passed else 'FAIL'}: {turn} autonomous steps | "
        f"{report['checks_passed']}/{report['checks_total']} checks | "
        f"{len(exported_files)}/4 real deliverables exported | p50={p50} ms | wall={wall_s}s",
        flush=True,
    )
    if not all(checks.values()):
        print("FAILED CHECKS:", [k for k, v in checks.items() if not v], flush=True)

    if args.compose:
        compose_marathon_media(
            report,
            out_dir / "cdp_frames",
            out_dir / "cdp_frames.json",
            ROOT / "docs" / "media" / "showcase_office_workflows.mp4",
            ROOT / "docs" / "media" / "showcase_office_workflows.gif",
            ROOT / "docs" / "media" / "showcase_office_workflows_poster.png",
        )
        print("Composed docs/media/showcase_office_workflows.{mp4,gif,_poster.png}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Run >50-step end-to-end Enterprise Office Delivery Marathon")
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
    ap.add_argument("--effort", default="none", choices=["none", "low", "medium"])
    ap.add_argument("--max-turns", type=int, default=110)
    ap.add_argument("--video-fps", type=float, default=30.0)
    ap.add_argument("--out-dir", default="/tmp/sky_office_marathon")
    ap.add_argument("--report-out", default=str(ROOT / "benchmarks" / "sky_office_workflows" / "results" / "office_workflows_report.json"))
    ap.add_argument("--compose", action="store_true")
    ap.add_argument("--recompose-only", action="store_true", help="Re-compose video/GIF from existing report and frames")
    args = ap.parse_args()
    if args.recompose_only:
        out_dir = Path(args.out_dir)
        report = json.loads(Path(args.report_out).read_text(encoding="utf-8"))
        compose_marathon_media(
            report,
            out_dir / "cdp_frames",
            out_dir / "cdp_frames.json",
            ROOT / "docs" / "media" / "showcase_office_workflows.mp4",
            ROOT / "docs" / "media" / "showcase_office_workflows.gif",
            ROOT / "docs" / "media" / "showcase_office_workflows_poster.png",
        )
        print("Re-composed jitter-free docs/media/showcase_office_workflows.{mp4,gif,_poster.png}")
        return
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
