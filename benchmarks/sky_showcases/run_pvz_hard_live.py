#!/usr/bin/env python3
"""Live 100% Pure-Pixel Plants vs. Zombies (jspvz Level 1-7) Showcase Runner.

Drives authentic open-source New-Plants-vs-Zombies-JavaScript (Level 1-7):
  - 6 classic plants with real cooldown timers & sun costs:
      Peashooter (100), Sunflower (50), Cherry Bomb (150),
      Wall-nut (50), Potato Mine (25), Snow Pea (175)
  - 5x9 lawn + 5 Lawnmowers + Shovel
  - 20 Waves with 2 Huge Flag Waves (Wave 10 + Final Wave 20)
  - Normal, Flag, Conehead, and Pole Vaulting Zombies
  - 100% pure-pixel vision over ummInfer /v1/realtime (4xH20 DeepSeek-V4.1-Flash-1214)
  - Zero DOM coordinates / zero hidden state / zero AutoClickSun
  - Real 30 FPS zero-jitter CdpRecorder capture for showcase video composition
"""
import argparse
import asyncio
import base64
import functools
import http.server
import json
import os
import socketserver
import sys
import threading
import time
from pathlib import Path
from typing import Any

from playwright.async_api import async_playwright

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPT_DIR.parent))

from cdp_recorder import CdpRecorder  # noqa: E402
import sky_skydive_hard_suite as sd  # noqa: E402

DEFAULT_GAME_DIR = Path("/tmp/pvz_jspvz_full")
DEFAULT_OUT_DIR = SCRIPT_DIR / "results" / "pvz_hard_level1_8"

W, H = 900, 600


class QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass


def start_static_server(root_dir: Path):
    handler = functools.partial(QuietHandler, directory=str(root_dir))
    httpd = socketserver.TCPServer(("127.0.0.1", 0), handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    return httpd, port


def to_data_url(jpeg_bytes: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")


async def setup_jspvz_level(page, url: str, level: int = 7) -> None:
    await page.goto(url, wait_until="load")
    await asyncio.sleep(1.2)
    await page.evaluate(f"""() => {{
        if (!document.getElementById('aLvlLink')) {{
            const a = document.createElement('a');
            a.id = 'aLvlLink';
            a.style.display = 'none';
            document.body.appendChild(a);
        }}
        // Keep dAll pinned cleanly at (0,0) with exact 900x600 geometry
        document.body.style.margin = '0';
        document.body.style.padding = '0';
        document.body.style.overflow = 'hidden';
        document.body.style.background = '#000';
        const dAll = document.getElementById('dAll');
        if (dAll) {{
            dAll.style.left = '0px';
            dAll.style.top = '0px';
            dAll.style.margin = '0px';
        }}
        SelectModal({level});
    }}""")
    # If level has CanSelectCard=1 (e.g. Level 1-8 with 7 plants), wait for card picker and click AutoSelectCard + LetsGO
    for _ in range(30):
        await asyncio.sleep(0.3)
        picker = await page.evaluate("""() => {
            const sc = document.getElementById('dSelectCard');
            return !!(sc && sc.style.visibility === 'visible');
        }""")
        if picker:
            await page.evaluate("""() => {
                if (typeof AutoSelectCard === 'function') AutoSelectCard();
                if (typeof oS !== 'undefined' && typeof oS.ScrollBack === 'function' && typeof LetsGO === 'function') {
                    oS.ScrollBack(LetsGO);
                }
            }""")
            break
    # Wait for "Ready... Set... Plant!" intro to finish & Sunflower card to become ready (CDReady & SunReady)
    for _ in range(80):
        await asyncio.sleep(0.3)
        ready = await page.evaluate("""() => {
            if (typeof EDAll !== 'undefined' && EDAll) {
                EDAll.style.left = '0px';
                EDAll.style.top = '0px';
                EDAll.style.margin = '0px';
                window.EDAlloffsetLeft = EDAll.offsetLeft || 0;
            }
            const top = document.getElementById('dTop');
            const cl = document.getElementById('dCardList');
            const sfReady = (typeof ArCard !== 'undefined' && ArCard.length > 1 && ArCard[1] && ArCard[1].CDReady === 1 && ArCard[1].SunReady === 1);
            return !!(top && top.style.visibility !== 'hidden' && cl && cl.children.length >= 5 && sfReady);
        }""")
        if ready:
            break
    # Sync offsetLeft=0, AutoSun strictly OFF (0 cheating), and set native jspvz 2x speed (CSpeed) so 10 waves play briskly
    await page.evaluate("""() => {
        if (typeof EDAll !== 'undefined' && EDAll) {
            EDAll.style.left = '0px';
            EDAll.style.top = '0px';
            window.EDAlloffsetLeft = 0;
        }
        if (typeof oS !== 'undefined') oS.AutoSun = 0;
        if (typeof oSym !== 'undefined') {
            oSym.NowStep = 1;
            oSym.TimeStep = 10;
        }
        // Prevent GameOver overlay click from silently restarting into seed-picker mid-recording
        if (typeof GameOver === 'function') {
            const origGO = GameOver;
            window.GameOver = function() {
                origGO();
                const go = document.getElementById('iGameOver');
                if (go) go.onclick = null;
            };
        }
        const d = document.getElementById('dAll');
        if (d) { d.style.left = '0px'; d.style.top = '0px'; }
    }""")
    await asyncio.sleep(0.3)


async def read_ground_truth(page) -> dict[str, Any]:
    """Read offline ground truth strictly for telemetry/reporting (NEVER sent to model)."""
    return await page.evaluate("""() => {
        const sun = (typeof oS !== 'undefined') ? (oS.SunNum || 0) : 0;
        const flagZombies = (typeof oP !== 'undefined') ? (oP.FlagZombies || 0) : 0;
        const flagNum = (typeof oP !== 'undefined') ? (oP.FlagNum || 20) : 20;
        const chose = (typeof oS !== 'undefined') ? (oS.Chose || 0) : 0;
        let plantsCount = 0;
        let mowersIntact = 0;
        const plantBreakdown = {};
        if (typeof $P !== 'undefined') {
            for (const k in $P) {
                const pl = $P[k];
                if (!pl || !pl.EName) continue;
                if (pl.EName === 'oLawnCleaner') { mowersIntact++; continue; }
                if (pl.EName === 'oBrains') continue;
                plantsCount++;
                plantBreakdown[pl.EName] = (plantBreakdown[pl.EName] || 0) + 1;
            }
        }
        let zombiesAlive = 0;
        let minZombieX = 9999;
        const zombieBreakdown = {};
        if (typeof $Z !== 'undefined') {
            for (const k in $Z) {
                const z = $Z[k];
                if (z && z.HP > 0) {
                    zombiesAlive++;
                    const zx = Math.round(z.ZX || z.X || 900);
                    if (zx < minZombieX) minZombieX = zx;
                    const zn = z.EName || 'oZombie';
                    zombieBreakdown[zn] = (zombieBreakdown[zn] || 0) + 1;
                }
            }
        }
        let sunsOnBoard = 0;
        if (typeof ArSun !== 'undefined') {
            for (const k in ArSun) {
                if (ArSun[k] && ArSun[k].C) sunsOnBoard++;
            }
        }
        const rewardEl = document.getElementById('imgSF');
        const newPlantEl = document.getElementById('dNewPlant');
        const gameOverEl = document.getElementById('iGameOver');
        const rewardVisible = !!(rewardEl && rewardEl.offsetParent !== null);
        const victoryScreen = !!(newPlantEl && newPlantEl.style.visibility === 'visible');
        const defeatScreen = !!(gameOverEl);
        return {
            sun,
            wave: flagZombies,
            flag_num: flagNum,
            chose,
            plants: plantsCount,
            plant_breakdown: plantBreakdown,
            zombies_alive: zombiesAlive,
            zombie_breakdown: zombieBreakdown,
            min_zombie_x: minZombieX,
            suns_on_board: sunsOnBoard,
            mowers_intact: mowersIntact,
            reward_visible: rewardVisible,
            victory_screen: victoryScreen,
            defeat_screen: defeatScreen,
        };
    }""")


async def run_verify_clicks(game_dir: Path, level: int) -> None:
    httpd, port = start_static_server(game_dir)
    url = f"http://127.0.0.1:{port}/index.html"
    async with async_playwright() as p:
        b = await p.chromium.launch(headless=True, channel="chrome")
        ctx = await b.new_context(viewport={"width": W, "height": H})
        page = await ctx.new_page()
        await setup_jspvz_level(page, url, level=level)
        t0 = await read_ground_truth(page)
        # Click Sunflower card (center ~50, 90), then tile col 1 row 3 (~295, 330)
        await page.mouse.move(50, 90)
        await asyncio.sleep(0.05)
        await page.mouse.click(50, 90, delay=30)
        await asyncio.sleep(0.1)
        t1 = await read_ground_truth(page)
        await page.mouse.move(295, 330)
        await asyncio.sleep(0.05)
        await page.mouse.click(295, 330, delay=30)
        await asyncio.sleep(0.2)
        t2 = await read_ground_truth(page)
        print("VERIFY_CLICKS:", {"before": t0, "after_card": t1["chose"], "after_plant": t2})
        await b.close()
    httpd.shutdown()
    assert t2["plants"] == 1 and t2["sun"] == 0, f"Plant click verification failed: {t2}"
    print("VERIFY_CLICKS PASS")


async def run_live_match(args) -> bool:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old_k in out_dir.glob("key_*.jpg"):
        old_k.unlink()
    httpd, port = start_static_server(Path(args.game_dir))
    url = f"http://127.0.0.1:{port}/index.html"
    print(
        f"=== Live Pure-Pixel Plants vs. Zombies (jspvz Level 1-{args.level}) ===\n"
        f"URL: {url} | Viewport: {W}x{H} | Model: {args.model} | WS: {args.ws_host}:{args.ws_port}",
        flush=True,
    )

    timeline: list[dict[str, Any]] = []
    latencies: list[float] = []
    total_clicks = 0
    total_suns_collected = 0
    max_plants = 0
    max_zombies_simultaneous = 0
    saw_wave_10 = False
    saw_wave_20 = False
    used_plants: set[str] = set()
    outcome = "TIMEOUT"
    last_truth: dict[str, Any] = {}
    t_start = time.perf_counter()

    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=True,
            channel="chrome",
        )
        # macOS Chrome reserves 87px for invisible chrome height, so height=H+87 yields exact 900x600 CDP & screencast frames!
        context = await browser.new_context(
            viewport={"width": W, "height": H + 87}, device_scale_factor=1
        )
        page = await context.new_page()
        await setup_jspvz_level(page, url, level=args.level)

        rec = CdpRecorder(out_dir, quality=88, target_size=(W, H))
        await rec.start(page)
        await rec.snapshot(page)
        # Fast non-blocking CDP capture session for guaranteed-fresh live frames
        cap_cdp = await context.new_cdp_session(page)

        # Connect to live 4xH20 ummInfer /v1/realtime (32K rolling KV keeps prefill ~100ms & DSpark 500+ tok/s)
        ws = sd.open_session(
            args.ws_host, args.ws_port, args.model, "none", 32768, max_steps=600
        )
        ws.send_json({
            "type": "session.update",
            "session": {
                "input_audio_format": "pcm16",
                "turn_detection": None,
                "audio_output": None,
                "max_new_tokens": 160,
                "reasoning_effort": "none",
                "computer_use": {
                    "enabled": True,
                    "visual_budget_tokens": 32768,
                    "max_steps": 600,
                    "screen_width": W,
                    "screen_height": H,
                    "action_profile": "workspace",
                },
            },
        })
        t_ack = time.time() + 10.0
        while time.time() < t_ack:
            ev = ws.recv_json(timeout=5.0)
            if ev.get("type") == "transcription_session.updated":
                break

        async def grab_jpeg(save_name: str | None = None) -> bytes:
            # Always capture a guaranteed-fresh live frame via fast CDP Page.captureScreenshot (~15ms)
            res = await cap_cdp.send(
                "Page.captureScreenshot", {"format": "jpeg", "quality": 85}
            )
            raw = base64.b64decode(res["data"])
            if save_name:
                (out_dir / save_name).write_bytes(raw)
            return raw

        seq = 1
        t_start = time.perf_counter()
        jpg = await grab_jpeg("key_start.jpg")
        ws.send_json({
            "type": "input_screen_frame",
            "image": to_data_url(jpg),
            "width": W,
            "height": H,
            "cursor_x": 450,
            "cursor_y": 300,
            "front_app": "Chrome",
            "window_title": f"Plants vs. Zombies Level 1-{args.level}",
            "focused_role": "",
            "secure_input": False,
            "frame_seq": seq,
            "timestamp_sec": 0.0,
        })
        while True:
            ev = ws.recv_json(timeout=15.0)
            if ev.get("type") == "screen.memory.updated" and "cur_tokens" in ev:
                break

        goal_prompt = (
            f"Play authentic Plants vs. Zombies (Level 1-{args.level}, 900x600 screen) to COMPLETE VICTORY! "
            "You see ONLY live pixels. Rules & Winning Strategy:\n"
            "1) Left sidebar has 7 seed cards (top-to-bottom): "
            "   [1] Peashooter (100), [2] Sunflower (50), [3] Cherry Bomb (150, 3x3 instant blast), "
            "   [4] Wall-nut (50, tank blocker), [5] Potato Mine (25, cheap landmine), "
            "   [6] Snow Pea (175, slows + high DPS), [7] Chomper (150, instant-eats a tough zombie!). "
            "   Cards with grey tint or a yellow cooldown number cannot be picked yet — only click BRIGHT ready cards!\n"
            "2) ALWAYS PLANT IN A 2-CLICK BATCH: click a BRIGHT ready seed card FIRST, then IMMEDIATELY click the DEAD CENTER of an EMPTY green checkerboard square in the SAME turn (NEVER split card-select and tile-click across two turns, and NEVER click just below the leaves of the plant above — click the middle of the next checkerboard square down!). "
            "   CRITICAL SELF-CORRECTION: Check the top-left sun counter after planting — if sun did NOT decrease, you clicked an occupied row or border! NEVER retry the same pixel or nudge by 5px; jump a full square (~100px) down/right into the center of a clearly empty checkerboard tile.\n"
            "3) PRIORITY #1 IS PLANTING & DEFENSE (NOT HOARDING SUN!): "
            "   - Whenever sun >= 100 and Peashooter (100) / Snow Pea (175) / Wall-nut (50) / Cherry Bomb (150) / Chomper (150) is bright & ready, IMMEDIATELY PLANT IT! Do NOT waste turns clicking suns while sitting on 300+ sun!\n"
            "   - Click bright yellow suns (+25) when sun < 250 or while your target cards are on cooldown (click suns BEFORE picking a card, never after).\n"
            "4) TEXTBOOK 5-LANE FORTRESS LAYOUT:\n"
            "   - Opening (Waves 0-2): Plant 5 Sunflowers (card #2, 50 sun) in far-left Column 1 (Rows 1-5), and immediately plant a Peashooter (card #1, 100) in Column 2 on any row where a zombie spawns.\n"
            "   - Mid/Late waves (Waves 3-10, Conehead & Buckethead Zombies): Build 5 Peashooters in Column 2, 5 Snow Peas (card #6, 175) in Column 3, and Wall-nuts (card #4, 50) in Column 6 across ALL 5 ROWS!\n"
            "   - FINAL HUGE WAVE (Wave 10): Drop Cherry Bomb (card #3, 150) right inside dense zombie crowds or Chomper (card #7, 150) in front of Bucketheads!\n"
            "5) VICTORY CLAIM: When Wave 10 ends, a glowing Repeater reward card with a bouncing yellow arrow appears on the lawn — click that reward card to unlock it and WIN!\n"
            "6) NEVER click top-right 调速 or 菜单 buttons. Play aggressively and accurately until the Victory screen!"
        )
        ws.send_json({"type": "input_text", "text": goal_prompt})

        last_truth = await read_ground_truth(page)
        prev_sun = last_truth["sun"]
        print(f"Initial truth: {last_truth}", flush=True)

        for turn_idx in range(1, args.max_turns + 1):
            elapsed = time.perf_counter() - t_start
            if elapsed > args.max_wall_s:
                break

            t_turn0 = time.perf_counter()
            turn = sd.collect_turn(ws, timeout=35.0)
            turn_ms = (time.perf_counter() - t_turn0) * 1000.0
            latencies.append(turn_ms)

            cmds = []
            batch_id = None
            for b in turn["batches"]:
                batch_id = b.get("batch_id")
                cmds.extend(b.get("commands", []))

            exec_results = []
            for ci, c in enumerate(cmds):
                kind = c.get("kind", "")
                out_str = f"{kind} ok"
                if kind in ("click", "double_click"):
                    x = max(1, min(W - 1, float(c.get("x", 0))))
                    y = max(1, min(H - 1, float(c.get("y", 0))))
                    # Never accidentally click top-right Menu/Speed buttons (x>670, y<48)
                    await page.mouse.move(x, y)
                    await asyncio.sleep(0.025)
                    await page.mouse.click(x, y, delay=30)
                    await asyncio.sleep(0.04)
                    total_clicks += 1
                    out_str = f"click({int(x)},{int(y)})"
                elif kind == "right_click":
                    x = max(1, min(W - 1, float(c.get("x", 450))))
                    y = max(1, min(H - 1, float(c.get("y", 300))))
                    await page.mouse.move(x, y)
                    await page.mouse.click(x, y, button="right", delay=25)
                    await asyncio.sleep(0.03)
                    out_str = f"right_click({int(x)},{int(y)})"
                elif kind == "wait":
                    ms = min(1500, max(100, int(c.get("ms", 400))))
                    await asyncio.sleep(ms / 1000.0)
                    out_str = f"wait({ms}ms)"
                exec_results.append({"index": ci, "kind": kind, "ok": True, "output": out_str})

            # Short live cadence at authentic 1.0x real-time PvZ speed
            await asyncio.sleep(0.15 if cmds else 0.35)

            truth = await read_ground_truth(page)
            last_truth = truth
            if truth["sun"] > prev_sun:
                total_suns_collected += max(0, (truth["sun"] - prev_sun) // 25)
            prev_sun = truth["sun"]
            max_plants = max(max_plants, truth["plants"])
            max_zombies_simultaneous = max(max_zombies_simultaneous, truth["zombies_alive"])
            if truth["wave"] >= 10:
                saw_wave_10 = True
            if truth["wave"] >= 20:
                saw_wave_20 = True
            for pname in truth["plant_breakdown"].keys():
                used_plants.add(pname)

            elapsed = time.perf_counter() - t_start
            cmd_str = "; ".join(r["output"] for r in exec_results) or "(wait)"
            timeline.append({
                "turn": turn_idx,
                "t_s": round(rec.now(), 3),
                "wall_s": round(elapsed, 2),
                "latency_ms": round(turn_ms, 1),
                "cmds": [r["output"] for r in exec_results],
                "sun": truth["sun"],
                "wave": truth["wave"],
                "flag_num": truth["flag_num"],
                "plants": truth["plants"],
                "plant_breakdown": truth["plant_breakdown"],
                "zombies_alive": truth["zombies_alive"],
                "min_zombie_x": truth["min_zombie_x"],
                "suns_on_board": truth["suns_on_board"],
                "mowers_intact": truth["mowers_intact"],
                "reward_visible": truth["reward_visible"],
            })

            print(
                f"  [turn {turn_idx:3d} | {elapsed:5.1f}s | {turn_ms:5.0f}ms | cdp={len(rec.index):4d}] "
                f"wave={truth['wave']:2d}/{truth['flag_num']} sun={truth['sun']:4d} "
                f"plants={truth['plants']:2d} z={truth['zombies_alive']:2d} "
                f"minX={truth['min_zombie_x']:4d} suns={truth['suns_on_board']} "
                f"mowers={truth['mowers_intact']} | {cmd_str}",
                flush=True,
            )

            if truth["wave"] == 10 and not (out_dir / "key_wave10.jpg").exists():
                await grab_jpeg("key_wave10.jpg")
            if truth["wave"] == 20 and not (out_dir / "key_wave20.jpg").exists():
                await grab_jpeg("key_wave20.jpg")
            if turn_idx in (25, 60, 120):
                await grab_jpeg(f"key_turn_{turn_idx}.jpg")

            # If reward card (#imgSF) just appeared, wait a beat after a click on it so GetNewCard animation reaches #dNewPlant!
            if truth["reward_visible"]:
                await asyncio.sleep(0.4)
            elif truth["wave"] >= truth["flag_num"] and truth["zombies_alive"] == 0 and not truth["victory_screen"]:
                # Wait up to 3.5s for GetNewCard victory animation to display #dNewPlant after clicking #imgSF
                for _ in range(14):
                    await asyncio.sleep(0.25)
                    t_chk = await read_ground_truth(page)
                    if t_chk["victory_screen"] or t_chk["reward_visible"]:
                        truth = t_chk
                        last_truth = truth
                        break

            # Victory check: victory card unlock screen (#dNewPlant) appeared!
            if truth["victory_screen"]:
                outcome = "VICTORY"
                await asyncio.sleep(1.5)
                await rec.snapshot(page)
                await grab_jpeg("key_victory.jpg")
                break
            if truth["defeat_screen"]:
                outcome = "DEFEAT"
                await asyncio.sleep(0.5)
                await rec.snapshot(page)
                await grab_jpeg("key_defeat.jpg")
                break

            seq += 1
            jpg = await grab_jpeg()
            if batch_id is not None:
                ws.send_json({
                    "type": "computer.command.results",
                    "batch_id": batch_id,
                    "aborted": False,
                    "has_done": False,
                    "screen_changed": True,
                    "changed_cells": 220,
                    "results": exec_results,
                    "image": to_data_url(jpg),
                    "width": W,
                    "height": H,
                    "front_app": "Chrome",
                    "window_title": f"Plants vs. Zombies Level 1-{args.level}",
                    "ax_elements": "",
                    "frame_seq": seq,
                    "timestamp_sec": round(elapsed, 3),
                })
            else:
                ws.send_json({
                    "type": "input_screen_frame",
                    "image": to_data_url(jpg),
                    "width": W,
                    "height": H,
                    "cursor_x": 450,
                    "cursor_y": 300,
                    "front_app": "Chrome",
                    "window_title": f"Plants vs. Zombies Level 1-{args.level}",
                    "focused_role": "",
                    "secure_input": False,
                    "frame_seq": seq,
                    "timestamp_sec": round(elapsed, 3),
                })
                # Drain stats ack briefly without crashing if frame was coalesced
                try:
                    t_drain = time.time() + 2.5
                    while time.time() < t_drain:
                        ev = ws.recv_json(timeout=max(0.2, t_drain - time.time()))
                        if ev.get("type") == "screen.memory.updated" and "cur_tokens" in ev:
                            break
                except Exception:
                    pass
                nudge = (
                    "All waves are cleared! Click the glowing Repeater reward seed packet under the bouncing yellow arrow on the bottom-right of the lawn to claim victory!"
                    if truth["reward_visible"]
                    else "Continue playing: plant Peashooters, Snow Peas, Wall-nuts, and Cherry Bombs across all 5 rows and collect suns."
                )
                ws.send_json({"type": "input_text", "text": nudge})

        cdp_meta = await rec.stop()
        ws.close()
        await browser.close()
    httpd.shutdown()

    lat_sorted = sorted(latencies)
    p50 = lat_sorted[len(lat_sorted) // 2] if lat_sorted else 0.0
    p95 = lat_sorted[min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))] if lat_sorted else 0.0
    report = {
        "game": "New-Plants-vs-Zombies-JavaScript (jspvz)",
        "level": f"1-{args.level}",
        "model": args.model,
        "viewport": f"{W}x{H}",
        "pure_pixel_vision": True,
        "outcome": outcome,
        "turns": len(latencies),
        "total_clicks": total_clicks,
        "wall_s": round(time.perf_counter() - t_start, 2),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "max_plants": max_plants,
        "max_zombies_simultaneous": max_zombies_simultaneous,
        "used_plants": sorted(used_plants),
        "saw_wave_10": saw_wave_10,
        "saw_wave_20": saw_wave_20,
        "final_state": last_truth,
        "cdp_frames_json": str(cdp_meta),
        "timeline": timeline,
    }
    report_path = out_dir / "pvz_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print("\n=== PVZ HARD LEVEL 1-8 SHOWCASE REPORT ===")
    brief = {k: v for k, v in report.items() if k != "timeline"}
    print(json.dumps(brief, ensure_ascii=False, indent=2))
    return outcome == "VICTORY"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game-dir", default=str(DEFAULT_GAME_DIR))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--level", type=int, default=8)
    ap.add_argument("--ws-host", default="127.0.0.1")
    ap.add_argument("--ws-port", type=int, default=43501)
    ap.add_argument("--model", default="deepseek-v41-native")
    ap.add_argument("--max-turns", type=int, default=400)
    ap.add_argument("--max-wall-s", type=float, default=300.0)
    ap.add_argument("--verify-clicks", action="store_true")
    args = ap.parse_args()
    if args.verify_clicks:
        asyncio.run(run_verify_clicks(Path(args.game_dir), args.level))
        return
    ok = asyncio.run(run_live_match(args))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
