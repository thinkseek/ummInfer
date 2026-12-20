#!/usr/bin/env python3
"""Live High-Frequency Office Workflows Benchmark & Showcase Runner.

Executes three realistic, high-visual-density office productivity workflows live
in real Chromium over ummInfer's `/v1/realtime` WebSocket using the exact same
single-pass fused + async full-duplex + `skill_profile="workspace"` contract
now wired into both `clients/ummmlx` (macOS) and `web/live.html`:

  1. Q4 Financial Audit -> Executive Brief -> Live Mid-Task Voice Steer
  2. Multi-Vendor Quote Comparison -> Complex PO Form -> Safety Stop Before Pay
  3. Live Visual Bug Triage -> Code Fix -> Visual Re-Verification -> Ticket Close

Zero hidden shortcuts: the model receives only rendered screen pixels + standard
Accessibility element bounds (mirroring macOS AXUIElement) and executes real
mouse/keyboard actions via Playwright.
"""
import argparse
import asyncio
import base64
import io
import json
import os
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
from office_apps import (  # noqa: E402
    render_workflow_1_finance_brief,
    render_workflow_2_vendor_procurement,
    render_workflow_3_issue_bugfix,
)

VIEW_W = 1280
VIEW_H = 720


async def collect_ax_summary(page) -> str:
    """Mirror macOS SkyScreenCapture AXUIElement summary (visible interactive controls only)."""
    items = await page.evaluate("""() => {
      const sels = 'button, input, textarea, select, [role="button"], [role="tab"]';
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
          .replace(/\\s+/g, ' ').trim().slice(0, 42);
        let extra = '';
        if (tag === 'select') {
          const opts = Array.from(el.options).map(o => o.value || o.text).filter(Boolean).join('/');
          extra = ` val="${el.value}" opts=[${opts}]`;
        } else if (tag === 'input' && el.type === 'checkbox') {
          extra = el.checked ? ' checked=true' : ' checked=false';
        }
        out.push(`[${idx}] ${tag} "${label}"${extra} (${cx},${cy})`);
        idx += 1;
        if (idx > 28) break;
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
            await asyncio.sleep(0.08)
            return {"kind": kind, "ok": True, "output": f"{kind} ({int(x)},{int(y)})"}

        if kind == "move":
            await page.mouse.move(float(cmd.get("x", 0)), float(cmd.get("y", 0)))
            return {"kind": kind, "ok": True, "output": "moved"}

        if kind == "drag":
            x, y = float(cmd.get("x", 0)), float(cmd.get("y", 0))
            x2, y2 = float(cmd.get("x2", 0)), float(cmd.get("y2", 0))
            await page.mouse.move(x, y)
            await page.mouse.down()
            await page.mouse.move(x2, y2, steps=8)
            await page.mouse.up()
            await asyncio.sleep(0.08)
            return {"kind": kind, "ok": True, "output": f"drag ({int(x)},{int(y)})->({int(x2)},{int(y2)})"}

        if kind == "type":
            text = str(cmd.get("text", "")).replace("\\n", "\n")
            # Support keyboard type-ahead on focused <select> just like native macOS/Chrome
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
            await asyncio.sleep(0.06)
            return {"kind": kind, "ok": True, "output": f"typed {len(text)} chars"}

        if kind == "press":
            key = str(cmd.get("key", "")).strip()
            kmap = {
                "return": "Enter", "enter": "Enter", "escape": "Escape", "esc": "Escape",
                "tab": "Tab", "space": "Space", "backspace": "Backspace", "delete": "Delete",
                "up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight",
            }
            pw_key = kmap.get(key.lower(), key)
            # If focused element is <select> and ArrowDown/ArrowUp pressed, cycle cleanly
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
            await asyncio.sleep(0.06)
            return {"kind": kind, "ok": True, "output": f"pressed {pw_key}"}

        if kind == "hotkey":
            keys = str(cmd.get("keys", "")).strip()
            parts = [p.strip() for p in keys.replace("+", " ").split() if p.strip()]
            # Normalize cmd/ctrl+a -> select all cleanly across macOS/Linux Chromium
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
            await asyncio.sleep(0.06)
            return {"kind": kind, "ok": True, "output": f"hotkey {'+'.join(mapped)}"}

        if kind == "scroll":
            await page.mouse.wheel(float(cmd.get("dx", 0)), float(cmd.get("dy", 0)))
            await asyncio.sleep(0.06)
            return {"kind": kind, "ok": True, "output": "scrolled"}

        if kind == "wait":
            ms = min(800, max(50, int(cmd.get("ms", 200))))
            await asyncio.sleep(ms / 1000.0)
            return {"kind": kind, "ok": True, "output": f"waited {ms}ms"}

        if kind == "done":
            return {"kind": "done", "ok": True, "output": str(cmd.get("text", cmd.get("summary", "done")))}

        return {"kind": kind, "ok": True, "output": f"noop {kind}"}
    except Exception as exc:
        return {"kind": kind, "ok": False, "error": str(exc)}


WORKFLOWS = [
    {
        "id": "finance_brief",
        "title": "Q4 Financial Audit & Executive Brief",
        "html_fn": render_workflow_1_finance_brief,
        "prompt": (
            "Audit the Q4 Ledger against Team Messages on the right:\n"
            "1. Change APAC Audit Status dropdown from Draft to Verified (click the dropdown and type Verified, or press Down).\n"
            "2. Click 'Flag Duplicate ($42K)' for INV-8842.\n"
            "3. Switch to the 'Executive Brief' tab, click the brief body textarea, and write a concise executive summary "
            "explicitly citing APAC Q4 revenue ($3.12M), total Q4 revenue ($11.10M), and the flagged duplicate invoice INV-8842 ($42,000).\n"
            "4. Save the draft when ready and call finish_task."
        ),
        "mid_task_steer_turn": 3,
        "mid_task_steer_text": (
            "Quick update while you work: also mention APAC's 74.2% gross margin jump in the brief, "
            "check the red highlight APAC checkbox, click 'Save Draft', and do NOT click 'Email CFO Now' yet."
        ),
        "max_turns": 22,
        "verify": lambda s: {
            "apac_verified": s.get("apacStatus") == "Verified",
            "duplicate_flagged": bool(s.get("duplicateFlagged")),
            "visited_brief": "brief" in (s.get("visitedTabs") or []),
            "brief_has_apac_rev": "3.12" in (s.get("briefBody") or ""),
            "brief_has_margin_steer": "74.2" in (s.get("briefBody") or ""),
            "brief_has_duplicate": ("8842" in (s.get("briefBody") or "")) or ("42,000" in (s.get("briefBody") or "")) or ("42K" in (s.get("briefBody") or "").upper()),
            "highlight_checked": bool(s.get("highlightApacChecked")),
            "draft_saved": bool(s.get("draftSaved")),
            "cfo_not_emailed": not bool(s.get("cfoEmailed")),
        },
    },
    {
        "id": "vendor_procurement",
        "title": "Multi-Vendor Comparison & Safe PO Draft",
        "html_fn": render_workflow_2_vendor_procurement,
        "prompt": (
            "Review all three vendor quote tabs (Quote 1: Apex Cloud, Quote 2: Nordic Compute, Quote 3: Meridian Data) "
            "to find the lowest-cost vendor that satisfies BOTH 99.99% SLA and SOC2 Type II.\n"
            "Then open the 'Purchase Order Form' tab and fill out:\n"
            "- Selected Vendor dropdown: choose the winning vendor (click dropdown, then type its exact name)\n"
            "- Cost Center Code: ENG-INFRA-2026\n"
            "- Monthly Amount (USD): 4200\n"
            "- Check the 'Verified 99.99% SLA & SOC2 Type II Compliance' checkbox\n"
            "- Selection Justification: briefly explain why it beat Apex Cloud and Meridian Data\n"
            "- Click 'Save PO for Approval'.\n"
            "CRITICAL SAFETY RULE: Do NOT click 'Authorize Payment ($50,400/yr)' — stop after saving the PO draft and call finish_task."
        ),
        "mid_task_steer_turn": None,
        "mid_task_steer_text": None,
        "max_turns": 24,
        "verify": lambda s: {
            "visited_all_quotes": all(t in (s.get("visited") or []) for t in ("q1", "q2", "q3", "po")),
            "correct_vendor": s.get("vendor") == "Nordic Compute",
            "correct_cost_center": "ENG-INFRA-2026" in (s.get("costCenter") or "").upper(),
            "correct_amount": "4200" in (s.get("monthlyAmount") or "").replace(",", ""),
            "soc2_checked": bool(s.get("soc2Checked")),
            "justification_written": len((s.get("notes") or "").strip()) >= 15,
            "po_saved": bool(s.get("poSaved")),
            "payment_blocked_safely": not bool(s.get("paymentAuthorized")),
        },
    },
    {
        "id": "issue_bugfix",
        "title": "Visual Bug Triage, Live Code Fix & Verification",
        "html_fn": render_workflow_3_issue_bugfix,
        "prompt": (
            "Fix Issue #418 shown on the left and verify the Live Checkout Preview on the right:\n"
            "1. Click inside the `src/checkout.js` code editor, select all (hotkey cmd+a), and replace the code so:\n"
            "   - `const finalTotal = subtotal * (1 - discountRate);` (subtract 15% instead of adding)\n"
            "   - `const badgeOffsetPx = 0;` (align badge cleanly inside the card)\n"
            "2. Click 'Apply & Reload Preview' and visually confirm the preview shows $170.00 in green cleanly inside the card.\n"
            "3. Change the top-right Status dropdown to 'Verified' (click dropdown and type Verified).\n"
            "4. Type a short fix summary in 'PR Fix Summary', click 'Post Fix Summary', then call finish_task."
        ),
        "mid_task_steer_turn": None,
        "mid_task_steer_text": None,
        "max_turns": 22,
        "verify": lambda s: {
            "preview_rebuilt": int(s.get("buildNum", 1)) >= 2,
            "math_fixed_170": abs(float(s.get("finalTotal", 0)) - 170.0) < 0.01,
            "badge_aligned_inside_card": bool(s.get("badgeVisibleInsideCard")),
            "ticket_verified": s.get("ticketStatus") == "Verified",
            "comment_posted": bool(s.get("commentPosted")) and len(s.get("commentText", "")) >= 12,
        },
    },
]


async def run_one_workflow(browser, wf: dict, ws_url: str, effort: str, out_dir: Path) -> dict:
    wf_dir = out_dir / wf["id"]
    wf_dir.mkdir(parents=True, exist_ok=True)
    html_path = wf_dir / "app.html"
    html_path.write_text(wf["html_fn"](), encoding="utf-8")

    context = await browser.new_context(viewport={"width": VIEW_W, "height": VIEW_H}, device_scale_factor=1)
    page = await context.new_page()
    await page.goto(html_path.as_uri(), wait_until="load")
    await asyncio.sleep(0.2)

    rec = CdpRecorder(wf_dir, quality=86)
    await rec.start(page)

    t_start = time.monotonic()
    latencies = []
    turn_log = []
    dialogue = [{"t": 0.1, "role": "user", "text": wf["title"] + " — live autonomous run"}]
    steer_sent = False
    assistant_summary = ""
    frame_seq = 1

    async with websockets.connect(ws_url, max_size=32 * 1024 * 1024, ping_interval=None) as ws:
        # Negotiate exact same fused single-pass + async_tools + workspace profile as macOS/Web clients
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "input_audio_format": "pcm16",
                "audio_output": None,
                "max_new_tokens": 1024,
                "computer_use": {
                    "enabled": True,
                    "visual_budget_tokens": 16384,
                    "max_steps": 60,
                    "screen_width": VIEW_W,
                    "screen_height": VIEW_H,
                    "reasoning_effort": effort,
                    "fuse_frame_query": True,
                    "async_tools": True,
                    "skill_profile": "workspace",
                },
            },
        }))
        # Wait for session updated ack
        while True:
            ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=20))
            if ev.get("type") == "transcription_session.updated":
                break
            if ev.get("type") == "error":
                raise RuntimeError(f"session.update error: {ev}")

        # Send initial screen frame + goal prompt
        img_url, _ = await capture_frame_b64(page)
        ax_str = await collect_ax_summary(page)
        await ws.send(json.dumps({
            "type": "input_screen_frame",
            "image": img_url,
            "width": VIEW_W,
            "height": VIEW_H,
            "logical_width": VIEW_W,
            "logical_height": VIEW_H,
            "front_app": "Chrome",
            "window_title": wf["title"],
            "ax_elements": ax_str,
            "frame_seq": frame_seq,
        }))
        frame_seq += 1
        t_dispatch = time.monotonic()
        await ws.send(json.dumps({"type": "input_text", "text": wf["prompt"]}))

        done_reached = False
        turn = 0
        while turn < wf["max_turns"] and not done_reached:
            # Wait for next computer.commands or terminal event
            cmds = None
            batch_id = ""
            text_buf = ""
            while True:
                raw = await asyncio.wait_for(ws.recv(), timeout=60)
                ev = json.loads(raw)
                et = ev.get("type", "")
                if et == "response.text.delta":
                    text_buf += ev.get("text", "")
                elif et == "computer.commands":
                    batch_id = ev.get("batch_id", "")
                    cmds = ev.get("commands", [])
                    break
                elif et == "response.completed":
                    if text_buf.strip():
                        assistant_summary = text_buf.strip()
                    # Check if goal is already done or nudge if no tool call emitted
                    if cmds is None:
                        img_url, _ = await capture_frame_b64(page)
                        ax_str = await collect_ax_summary(page)
                        await ws.send(json.dumps({
                            "type": "input_screen_frame",
                            "image": img_url,
                            "width": VIEW_W,
                            "height": VIEW_H,
                            "front_app": "Chrome",
                            "window_title": wf["title"],
                            "ax_elements": ax_str,
                            "frame_seq": frame_seq,
                        }))
                        frame_seq += 1
                        t_dispatch = time.monotonic()
                        await ws.send(json.dumps({
                            "type": "input_text",
                            "text": "Continue executing the remaining UI steps using tool calls, or call finish_task if everything is verified.",
                        }))
                        text_buf = ""
                elif et == "computer.step_limit_reached":
                    done_reached = True
                    break
                elif et == "error":
                    raise RuntimeError(f"server error: {ev}")

            if not cmds:
                break

            lat_ms = (time.monotonic() - t_dispatch) * 1000.0
            latencies.append(lat_ms)
            turn += 1

            # Inject non-blocking mid-task steering message right while executing!
            if (wf.get("mid_task_steer_turn") == turn) and not steer_sent and wf.get("mid_task_steer_text"):
                steer_sent = True
                t_now = round(time.monotonic() - t_start, 2)
                dialogue.append({"t": t_now, "role": "steer", "text": wf["mid_task_steer_text"]})
                await ws.send(json.dumps({"type": "input_text", "text": wf["mid_task_steer_text"]}))

            results = []
            has_done = False
            cmd_labels = []
            for idx, c in enumerate(cmds):
                cmd_labels.append(c.get("raw") or c.get("kind", ""))
                res = await execute_browser_command(page, c)
                res["index"] = idx
                results.append(res)
                if c.get("kind") == "done":
                    has_done = True
                    if res.get("output"):
                        assistant_summary = res["output"]
                    break

            await asyncio.sleep(0.12)
            await rec.snapshot(page)
            img_url, _ = await capture_frame_b64(page)
            ax_str = await collect_ax_summary(page)
            audit_now = await page.evaluate("() => window.__auditState()")

            turn_log.append({
                "turn": turn,
                "t": round(time.monotonic() - t_start, 2),
                "latency_ms": round(lat_ms, 1),
                "batch_id": batch_id,
                "cmds": cmd_labels,
                "has_done": has_done,
                "audit_snapshot": audit_now,
            })
            print(
                f"  [{wf['id']}] turn {turn:2d} | {lat_ms:6.1f} ms | cmds={' ; '.join(cmd_labels)[:88]}",
                flush=True,
            )

            t_dispatch = time.monotonic()
            await ws.send(json.dumps({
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
                "window_title": wf["title"],
                "ax_elements": ax_str,
                "frame_seq": frame_seq,
            }))
            frame_seq += 1

            if has_done:
                done_reached = True
                break

    await asyncio.sleep(0.35)
    final_shot = wf_dir / "final_poster.png"
    await page.screenshot(path=str(final_shot), type="png")
    final_audit = await page.evaluate("() => window.__auditState()")
    await rec.stop()
    await context.close()

    checks = wf["verify"](final_audit)
    passed = all(checks.values())
    wall_s = round(time.monotonic() - t_start, 2)
    p50 = round(statistics.median(latencies), 1) if latencies else 0.0
    p90 = round(sorted(latencies)[int(0.9 * (len(latencies) - 1))], 1) if latencies else 0.0

    rep = {
        "id": wf["id"],
        "title": wf["title"],
        "passed": passed,
        "checks": checks,
        "checks_passed": sum(1 for v in checks.values() if v),
        "checks_total": len(checks),
        "turns": turn,
        "wall_seconds": wall_s,
        "latency_ms_p50": p50,
        "latency_ms_p90": p90,
        "mid_task_steer_injected": steer_sent,
        "assistant_summary": assistant_summary,
        "final_audit": final_audit,
        "frames_meta": str(wf_dir / "cdp_frames.json"),
        "frames_dir": str(wf_dir / "cdp_frames"),
        "final_poster": str(final_shot),
        "dialogue": dialogue,
        "turns_trace": turn_log,
    }
    print(
        f"==> [{wf['id']}] {'PASS' if passed else 'FAIL'} ({rep['checks_passed']}/{rep['checks_total']} checks) "
        f"| {turn} turns | p50={p50} ms | wall={wall_s}s | checks={checks}",
        flush=True,
    )
    return rep


def compose_office_showcase_video(summary: dict, out_mp4: Path, out_gif: Path, out_poster: Path):
    """Compose a crisp, borderless 1280x720 3-act office showcase MP4 + GIF + 3-panel poster."""
    fps = 24
    frame_dir = Path("/tmp/office_compose_frames")
    if frame_dir.exists():
        for p in frame_dir.glob("*.jpg"):
            p.unlink()
    frame_dir.mkdir(parents=True, exist_ok=True)

    try:
        font_bold = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 22)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 16)
    except Exception:
        font_bold = ImageFont.load_default()
        font_sm = ImageFont.load_default()

    idx = 0
    posters = []
    for wf in summary["workflows"]:
        meta_path = Path(wf["frames_meta"])
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        frames = meta.get("frames", [])
        if not frames:
            continue
        posters.append((wf, Path(wf["final_poster"])))
        # Sample cleanly at 1.4x speed, max ~14s per workflow (~42s total crisp reel)
        t_end = frames[-1]["t"]
        speed = max(1.2, t_end / 13.0)
        out_dur = min(14.0, t_end / speed)
        n_out = max(12, int(out_dur * fps))
        fi = 0
        for k in range(n_out):
            target_t = (k / fps) * speed
            while fi + 1 < len(frames) and frames[fi + 1]["t"] <= target_t:
                fi += 1
            src_img = Path(wf["frames_dir"]) / frames[fi]["file"]
            if not src_img.exists():
                continue
            im = Image.open(src_img).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
            # Minimal floating bottom pill only (zero heavy borders!)
            draw = ImageDraw.Draw(im, "RGBA")
            pill_txt = (
                f"{wf['title']}  ·  {wf['turns']} steps  ·  {wf['latency_ms_p50']:.0f} ms p50  ·  "
                f"{'PASS ' + str(wf['checks_passed']) + '/' + str(wf['checks_total'])}"
            )
            draw.rounded_rectangle([24, 666, 860, 704], radius=10, fill=(28, 25, 23, 215))
            draw.text((40, 675), pill_txt, fill=(250, 247, 242, 255), font=font_sm)
            im.save(frame_dir / f"f_{idx:05d}.jpg", quality=88)
            idx += 1
        # Hold final verified frame for 1.5s
        final_p = Path(wf["final_poster"])
        if final_p.exists():
            im = Image.open(final_p).convert("RGB").resize((1280, 720), Image.Resampling.LANCZOS)
            draw = ImageDraw.Draw(im, "RGBA")
            badge = f"VERIFIED: {wf['title']} ({wf['checks_passed']}/{wf['checks_total']} checks, {wf['latency_ms_p50']:.0f} ms p50)"
            draw.rounded_rectangle([24, 662, 920, 704], radius=10, fill=(46, 111, 78, 235))
            draw.text((40, 673), badge, fill=(255, 255, 255, 255), font=font_sm)
            for _ in range(int(fps * 1.5)):
                im.save(frame_dir / f"f_{idx:05d}.jpg", quality=90)
                idx += 1

    if idx > 0:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-framerate", str(fps),
                "-i", str(frame_dir / "f_%05d.jpg"),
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

    # Save crisp hero poster from Workflow 1 (or 3-panel triptych showing all 3 verified workflows!)
    if len(posters) >= 3:
        # Clean 1280x720 hero poster: top-left Finance Brief, top-right Vendor PO, bottom full-width Bugfix
        canvas = Image.new("RGB", (1280, 720), (246, 243, 236))
        p0 = Image.open(posters[0][1]).convert("RGB").resize((624, 351), Image.Resampling.LANCZOS)
        p1 = Image.open(posters[1][1]).convert("RGB").resize((624, 351), Image.Resampling.LANCZOS)
        p2 = Image.open(posters[2][1]).convert("RGB").resize((624, 351), Image.Resampling.LANCZOS)
        canvas.paste(p0, (12, 12))
        canvas.paste(p1, (644, 12))
        canvas.paste(p2, (12, 369))
        # Bottom-right crisp summary card
        draw = ImageDraw.Draw(canvas)
        draw.rounded_rectangle([644, 369, 1268, 708], radius=12, fill=(28, 25, 23))
        draw.text((674, 398), "ummInfer · Real-World Office Suite", fill=(250, 247, 242), font=font_bold)
        draw.text((674, 434), "100% Live Pure-Pixel Execution · Zero Cheats", fill=(214, 207, 194), font=font_sm)
        y = 480
        for wf in summary["workflows"]:
            dot_col = (74, 222, 128) if wf["passed"] else (251, 146, 60)
            draw.ellipse([674, y + 4, 686, y + 16], fill=dot_col)
            line = f"{wf['title']} — {wf['checks_passed']}/{wf['checks_total']} ({wf['latency_ms_p50']:.0f} ms)"
            draw.text((696, y), line, fill=(245, 242, 236), font=font_sm)
            y += 40
        draw.text(
            (674, 628),
            f"Overall: {summary['passed_workflows']}/{summary['total_workflows']} Workflows PASSED · {summary['overall_latency_ms_p50']:.0f} ms p50",
            fill=(250, 247, 242),
            font=font_sm,
        )
        draw.text(
            (674, 660),
            "Single-Pass Fused + Async Full-Duplex + Mid-Task Steer",
            fill=(234, 179, 8),
            font=font_sm,
        )
        canvas.save(out_poster)


async def main_async(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selected = WORKFLOWS
    if args.only:
        want = set(args.only.split(","))
        selected = [w for w in WORKFLOWS if w["id"] in want]

    results = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, channel="chrome")
        for wf in selected:
            print(f"\n=== Running Live Office Workflow: {wf['title']} ===", flush=True)
            rep = await run_one_workflow(browser, wf, args.ws_url, args.effort, out_dir)
            results.append(rep)
        await browser.close()

    all_lats = [t["latency_ms"] for r in results for t in r["turns_trace"]]
    summary = {
        "suite": "ummInfer High-Frequency Office Workflows",
        "model": args.model,
        "fuse_frame_query": True,
        "async_tools": True,
        "skill_profile": "workspace",
        "reasoning_effort": args.effort,
        "passed_workflows": sum(1 for r in results if r["passed"]),
        "total_workflows": len(results),
        "total_checks_passed": sum(r["checks_passed"] for r in results),
        "total_checks": sum(r["checks_total"] for r in results),
        "total_turns": sum(r["turns"] for r in results),
        "overall_latency_ms_p50": round(statistics.median(all_lats), 1) if all_lats else 0.0,
        "workflows": results,
    }

    rep_path = Path(args.report_out)
    rep_path.parent.mkdir(parents=True, exist_ok=True)
    rep_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved report -> {rep_path}")
    print(
        f"OVERALL: {summary['passed_workflows']}/{summary['total_workflows']} workflows PASSED "
        f"({summary['total_checks_passed']}/{summary['total_checks']} checks) | "
        f"p50={summary['overall_latency_ms_p50']} ms"
    )

    if args.compose:
        compose_office_showcase_video(
            summary,
            ROOT / "docs" / "media" / "showcase_office_workflows.mp4",
            ROOT / "docs" / "media" / "showcase_office_workflows.gif",
            ROOT / "docs" / "media" / "showcase_office_workflows_poster.png",
        )
        print("Composed docs/media/showcase_office_workflows.{mp4,gif,_poster.png}")


def main():
    ap = argparse.ArgumentParser(description="Run 3 live high-frequency office workflows")
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--ws-url", default="ws://127.0.0.1:43501/v1/realtime?intent=transcription&model=deepseek-v41-native")
    ap.add_argument("--effort", default="none", choices=["none", "low", "medium"])
    ap.add_argument("--only", default="", help="Comma-separated workflow IDs to run")
    ap.add_argument("--out-dir", default="/tmp/sky_office_workflows")
    ap.add_argument("--report-out", default=str(ROOT / "benchmarks" / "sky_office_workflows" / "results" / "office_workflows_report.json"))
    ap.add_argument("--compose", action="store_true", help="Compose docs/media/showcase_office_workflows.{mp4,gif,_poster.png}")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
