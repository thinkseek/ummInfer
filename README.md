# ummInfer

**Your self-hosted, open-source realtime AI colleague — sees your screen at 60 FPS, acts in 7.5 ms, hears your voice mid-task (including spoken Guardian approvals), transfers live visual KV caches over 400G GPUDirect RDMA, and completes 67-to-967-step office & game tasks end-to-end.**

Most screen-controlling AI agents lock you into expensive cloud subscriptions, cap your weekly usage, send your private desktop to third-party servers, and freeze for seconds between clicks. `ummInfer` runs **100% locally in pure C++ and CUDA** — zero Python in the serving loop, zero usage caps, full OpenAI-compatible chat/coding/reasoning API alongside live full-duplex desktop & voice control — supporting both frontier models (`DeepSeek-V4.1`) and compact single-GPU models (`Inkling-2-Mini`) with streaming visual memory ([Rena Gao et al.](https://github.com/RenaGao/streaming_memory_training)).

---

## Headline Results (100% Live, Zero Cheats)

Every number below is measured end-to-end on real models and real applications, automatically compiled in our [Unified 6-Axis Hard Benchmark Suite](benchmarks/eval_suite/README.md):

| Benchmark Axis | Headline Measured Result | Video & Raw Logs |
| :--- | :--- | :--- |
| **1. Real-Time Reflex Speed (`60 FPS` Video)** | **Split-KV FA2 3×H20 (`112 px`)**: **`7.5 ms` p50 (`133.3 Action FPS`)**, **`10.6 ms` valid interval**, **`T→128` in `1.85 s`** (`81.4%` valid, **`232.7×`** vs live baseline) · **`336 px` HD**: **`18.1 ms` p50 (`55.2 FPS`)**, `T→128` in `2.74 s` (`84.8%` valid) · **`DeepSeek-V4.1` nvJPEG + FP8 ViT (`160 px`)**: **`58.2 ms` p50 (`2.20×`)**, `92.7%` valid · **`720p` Desktop Click**: **`173.3 ms` p50** (`0.0 px` exact error) | [6-Axis Scoreboard](benchmarks/eval_suite/README.md) · [2048 Speed Benchmark](benchmarks/bench_2048_time/README.md) |
| **2. Enterprise Office (`67` Steps) & Multi-Media Keynote (`10` Slides)** | **`67`-step Office Close (`34/34` PASSED, `4` files)** · **10-Slide Keynote Studio (`14/14` PASSED)**: terminal `ffmpeg` trims **3 MP4 clips**, `matplotlib` plots **4 charts**, live `30 FPS` Chrome **mouse drag-and-drop** binds media & reorders slides, builds **10-slide `.pptx` (`1.45 MB`, `6` images + `3` embedded MP4s)**, LibreOffice renders & visually QAs **`10/10` slides** | [Keynote Studio (MP4)](docs/media/showcase_multimedia_keynote.mp4) · [Final PPTX](benchmarks/sky_media_deck/results/deliverables/ummInfer_Executive_Keynote_FINAL.pptx) · [Office Reel (MP4)](docs/media/showcase_office_workflows.mp4) |
| **3. Pure-Vision `2048` Cleared (Pixels Only)** | **CLEARED Tile `2048`** (`score 20,328`, **`967/967` = `100.0%` exact visual OCR**, `100.0%` valid moves, **`210.3 s`**, zero hidden state) · Tier-1 direct vision: **Tile `512`** (`146.2 s`) | [2048 Solved (MP4)](docs/media/showcase_b_2048_fast.mp4) · [Raw Log](benchmarks/bench_2048_time/results/report_deepseek-v41-native_vision_agent_2048.json) |
| **4. Brutal `1×` Live RTS (`18/18` Nod) & Classic `1×` *Plants vs. Zombies* (`Level 1-8`)** | **C&C Brutal (`18/18` Nod → `0B/0T/0U`)** in `326` turns (`1,035.7 s`, `30 FPS`, `118` overlapping `io`+`motor` turns) · **Plants vs. Zombies Level 1-8 (`VICTORY`, Repeater unlocked)**: **`10/10` waves, `5/5` lawnmowers intact, `25` peak plants across `6` species** (incl. Wave 10 **Cherry Bomb 4-kill** `7 → 3`), `208` turns @ **`448.1 ms` p50**, `4,948` frames | [PvZ Victory (MP4)](docs/media/showcase_pvz_hard_1_8.mp4) · [Brutal RTS Victory (MP4)](docs/media/showcase_cnc_rts_async.mp4) · [PvZ Report](benchmarks/sky_showcases/results/pvz_hard_level1_8/pvz_report.json) |
| **5. Autonomous 3D WebGL Game (`V1→V2→V3`) → Boss Victory & 2D Clear** | **3D Action (*Solstice Vanguard 3D*)**: authors `854L` Three.js WebGL2 game → 3 live playtest & visual-debug rounds (`+192L`, `+168L`, `0` errors, `60 fps`) → **BOSS DEFEATED (`0` deaths, `9` kills, `427.5 ms` p50 @ `30 FPS`)** · **2D (*Terracotta Bastion*)**: Wave 1 **`21/21` CLEARED** (`241` turns, `336.4 ms` p50) | [3D Boss Victory (MP4)](docs/media/showcase_3d_action_dev_play.mp4) · [3D V1→V3 Diffs](benchmarks/sky_showcases/results/showcase_3d_action_artifacts/v1_to_v2.diff) · [2D Clear (MP4)](docs/media/showcase_c_code_debug_play.mp4) |
| **6. Million-Token Memory & Sub-Pixel Precision** | **`10/10` acts**, **`926` continuous steps** (`1.79M` logical tokens, `2,041` rolling compactions, `0` budget violations), **`0.40 → 0.94 px`** click accuracy | [Long-Horizon Benchmark](benchmarks/sky_longbench/README.md) |
| **7. SkyDive-Bench v3 (`T1–T16`, `96` Checks)** | **`16 / 16` tasks · `96 / 96` objective checks PASSED (`0.0%` freezes)**: Viral X (`T1–T6`), Hard (`T7–T12`), and Ultra (`T13–T16`, 3-file SQLite/HTTP/HTML patch in `5.5 s` @ **`480–572 tok/s`** Stochastic TP4 DSpark `k=5`, 48-step KV endurance `drift -26.2 ms`, 60 FPS voice steering, zero-trust phishing defense) | [SkyDive-Bench Suite](benchmarks/sky_viral_bench/README.md) · [Highlight Reel (MP4)](docs/media/showcase_skydive_viral_bench.mp4) · [Raw Log](benchmarks/sky_viral_bench/results/viral_bench_report.json) |
| **8. Cross-GPU 400G GPUDirect RDMA KV Pool** | **Pure C++/CUDA RoCEv2 (`774.4 Gbps` dual-rail / `391.2 Gbps` single-rail)** · Live `Inkling-2-Mini` `129.11 MiB` 720p visual KV transfer (`GPU 1 / mlx5_1` → `GPU 2 / mlx5_2`): **`2.775 ms` RDMA (`390.3 Gbps`, `97.6%` line rate)**, **`3.83 ms` total (`96.6×`** vs vision+prefill), **`nvidia_peermem refcnt 0→4→0`**, **100% bit-exact zero-pixel VQA parity** | [GPUDirect RDMA Report](docs/gdr-rdma.md) |

---

## Live Demos (100% Real Applications, Pixels Only)

Every recording below runs live against real models — no hidden game memory, no faked clips, and no pausing the clock while thinking. All showcase videos are `1080p` `H.264` (`yuv420p`, `30–60 FPS`, `+faststart`).

### 1. Live `60 FPS` Visual Reflex (`112 px` Sub-10 ms & `336 px` HD `55 FPS`)

[![Live 60 FPS Full-Duplex Visual Reflex on 3xH20 — 112px and 336px HD side by side](docs/media/showcase_60fps_reflex_poster.png)](docs/media/showcase_60fps_reflex.mp4)

Real `1.0×` live capture (followed by `0.25×` slow-motion inspection) on 3×H20 `Inkling-2-Mini` under continuous `60 FPS` video, pure pixels only:

- **`112 px` Fast Reflex**: Peak **`7.5 ms` p50 (`133.3 Action FPS`, `T→128 = 1.85 s`)**; live recorded run reaches **Tile `128` (`score 1,060`) in `2.30 s`** at `14.9 ms` p50 (`67 FPS`).
- **`336 px` HD Reflex (`9×` Pixels)**: Sustains **`18.1 ms` p50 (`55.2 Action FPS`)** with **`20.1–20.7 ms`** valid-action interval and up to **`84.8%`** valid move accuracy (`T→128 = 2.74 s`).
- Watch: [1080p@60fps Video (MP4)](docs/media/showcase_60fps_reflex.mp4) · [Preview (GIF)](docs/media/showcase_60fps_reflex.gif) · [112px Raw Log](benchmarks/bench_2048_time/results/report_inkling2-native_w172_splitkv_112px_60fps.json) · [336px HD Raw Log](benchmarks/bench_2048_time/results/report_inkling2-native_w172_splitkv_336px_60fps.json)

---

### 2. 10-Slide Multi-Media Keynote Production (Terminal Coding + FFmpeg + Charts + Live Drag-and-Drop + LibreOffice Visual QA)

[![10-Slide Multi-Media Executive Keynote built via Terminal FFmpeg, Matplotlib, Mouse Drag-and-Drop & LibreOffice Visual QA](docs/media/showcase_multimedia_keynote_poster.png)](docs/media/showcase_multimedia_keynote.mp4)

Pushing full-computer + visual control to the limit in one continuous autonomous pipeline (**`14/14` objective checks PASSED**, `DeepSeek-V4.1`):

- **Real Terminal Media & Chart Coding**: Writes & runs Python + `ffmpeg` scripts to trim **3 real H.264 highlight MP4 clips** + stitch a 2×2 hero collage, and plots **4 publication-grade warm-editorial `matplotlib` charts** straight from live benchmark JSONs.
- **Live `30 FPS` Video Scrubbing & Real Mouse Drag-and-Drop**: Inspects & scrubs real `<video>` playback in Chrome, then physically **drags and drops (`drag`)** charts, hero visuals, and MP4 video clips onto slide drop zones and **drags Slide 8 above Slide 7** to reorder the executive narrative.
- **Real 10-Slide `.pptx` + LibreOffice Visual QA Self-Fix (`V1 → V2 FINAL`)**: Compiles a **10-slide widescreen `.pptx` (`1.45 MB`, `6` embedded images, `3` real embedded MP4 videos, styled native table)**, renders all 10 slides via real LibreOffice (`soffice` + `pdftoppm`), visually inspects the rendered slides to catch & fix V1 defects (`build_v1_to_v2.diff`), rebuilds **`FINAL.pptx` + `FINAL.pdf`**, and visually approves **`10/10` slides**.
- Inspect: [Studio Video (MP4)](docs/media/showcase_multimedia_keynote.mp4) · [Final 10-Slide Deck (PPTX)](benchmarks/sky_media_deck/results/deliverables/ummInfer_Executive_Keynote_FINAL.pptx) · [Rendered PDF](benchmarks/sky_media_deck/results/deliverables/ummInfer_Executive_Keynote_FINAL.pdf) · [Suite Docs](benchmarks/sky_media_deck/README.md) · *(Also see our [67-Step Enterprise Office Close Marathon](benchmarks/sky_office_workflows/README.md): `34/34` checks PASSED, `4` real files exported, [MP4](docs/media/showcase_office_workflows.mp4)).*

---

### 3. Autonomous 3D WebGL Action Game (`V1 → V2 → V3` Multi-Round Visual Debug → Live `30 FPS` Boss Victory)

[![Solstice Vanguard 3D — 3-round model-authored Three.js WebGL2 action game debugged visually and cleared live to Boss Victory](docs/media/showcase_3d_action_dev_play_poster.png)](docs/media/showcase_3d_action_dev_play.mp4)

Zero hand-written game code — `DeepSeek-V4.1` builds, playtests, visually debugs across **3 full engineering rounds**, and beats its own 3D WebGL2 boss encounter live:

- **Round 1 (`V1`)**: Authors **`854` lines** of sunlit Three.js WebGL2 colosseum combat (`84.1 s`, **`0` console errors**, `60 fps`), then live-playtests V1 for `24` turns (`420.5 ms` p50).
- **Round 2 (`V1 → V2` Visual Critique & Fix)**: Inspects real V1 WebGL screenshots, diagnoses blown-out floor lighting, ships **`+192` diff lines** (`901` lines, `0` errors) adding deeper travertine shadows, floating 3D boss HP bars, and crimson ground shockwave rings, then playtests V2 through Wave 1 & Wave 2 into the Wave 3 Boss (`220 → 148 HP`).
- **Round 3 (`V2 → V3` Polish → Boss Victory)**: Ships **`+168` diff lines** (`838` lines, `0` errors) adding golden sunlight dust motes & refined boss telegraphs, then plays V3 live at **`30 FPS` (`427.5 ms` p50)** with **`0` deaths** to **`VICTORY — COLOSSUS DEFEATED`** (`9` kills, `28` hits landed, score `1,280`).
- Watch: [1.0× Real-Time Video (MP4)](docs/media/showcase_3d_action_dev_play.mp4) · [Preview (GIF)](docs/media/showcase_3d_action_dev_play.gif) · [V1→V2 Diff](benchmarks/sky_showcases/results/showcase_3d_action_artifacts/v1_to_v2.diff) · [V2→V3 Diff](benchmarks/sky_showcases/results/showcase_3d_action_artifacts/v2_to_v3.diff) · [Raw Report](benchmarks/sky_showcases/results/showcase_3d_action_report.json)

---

### 4. Winning Classic `1×` *Plants vs. Zombies* (`Level 1-8`, 10 Waves + Huge Flag Wave, Pure Pixels)

[![Plants vs. Zombies Level 1-8 played live at 1.0x real time from pure pixels to Repeater Unlock Victory with 25 plants and 5/5 lawnmowers intact](docs/media/showcase_pvz_hard_1_8_poster.png)](docs/media/showcase_pvz_hard_1_8.mp4)

Full open-source classic **Plants vs. Zombies Level 1-8** (`900×600` 5×9 lawn, 7 plants with real cooldown timers, Conehead + Buckethead + Flag zombies, 5 lawnmowers, manual sun clicking — **zero DOM coordinates, zero auto-sun, authentic `1.0×` speed**):

- **Flawless `5/5` Lawnmower Victory (`VICTORY` · Repeater Unlocked)**: Across **`208` live turns (`269.4 s` at `1.0×` speed, `448.1 ms` p50, `4,948` zero-jitter CDP frames)**, `DeepSeek-V4.1` organically deploys **`25` peak plants across `6` species** (`4` Sunflowers, `11` Peashooters, `4` Snow Peas, `4` Wall-nuts, `1` armed Potato Mine, and `1` tactical **Cherry Bomb**) while keeping **all `5/5` lawnmowers untouched**.
- **Wave 10 Cherry Bomb 4-Kill & Victory Claim**: When the final huge wave (`一大波僵尸即将来袭！`) surges, `DeepSeek-V4.1` selects **Cherry Bomb** on Turn 188, drops it straight into the horde on Turn 189 (**vaporizing 4 zombies `7 → 3` instantly**), clears the last survivor, and clicks the glowing bottom-right Repeater reward packet on Turn 205 to unlock **`双发射手`**.
- Watch: [1080p@30fps Showcase (MP4)](docs/media/showcase_pvz_hard_1_8.mp4) · [Wave 10 Highlight (GIF)](docs/media/showcase_pvz_hard_1_8.gif) · [Raw Report (JSON)](benchmarks/sky_showcases/results/pvz_hard_level1_8/pvz_report.json) · [Runner Script](benchmarks/sky_showcases/run_pvz_hard_live.py)

---

### 5. Winning Brutal `1×` Real-Time Strategy (`Command & Conquer` 18-Target Fortress Assault, `30 FPS`)

[![Command & Conquer Brutal 18-target fortress assault played live at 1x real time to MISSION ACCOMPLISHED](docs/media/showcase_cnc_rts_async_poster.png)](docs/media/showcase_cnc_rts_async.mp4)

A full **Brutal Fortress Assault** (`18` active enemy Nod targets: `4` buildings + `6` heavy gun turrets + `8` patrol/hunter-killer tanks) played unpaused at `1×` real time from pure screen pixels all the way to **`MISSION ACCOMPLISHED`**:

- **Full Brutal Match Victory (`18/18` Nod Eliminated → `0B / 0T / 0U`)**: Across **`326` unbroken live turns (`1,035.7 s` unpaused, `18,933` live frames @ `30 FPS`)**, `DeepSeek-V4.1` deploys its MCV, builds the full GDI tech tree (`Construction Yard`, `Power Plant`, `Refinery`, `Weapons Factory`), sustains active Harvester mining + tank production (`4B / 11U + $1,100` surviving at victory), and wipes out all **18** fortified Nod targets.
- **Full-duplex action cancellation & preemption**: Combines **Natural Channel Preemption** (`25` stale `motor` preemptions while preserving **`118` overlapping concurrent `io`+`motor` turns**, up to `3` in-flight simultaneously), **World-State Precondition Invalidation** (`32` `status="invalidated"` pivots — cutting max dead-click streaks from **`16× → 2–3`**), and **Model-Triggered `cancel_action`**.
- Watch: [Brutal Victory Video (MP4)](docs/media/showcase_cnc_rts_async.mp4) · [Preview (GIF)](docs/media/showcase_cnc_rts_async.gif) · [Brutal Report (JSON)](benchmarks/sky_showcases/results/showcase_cnc_rts_async_report.json) · [4-Arm Ablation (JSON)](benchmarks/sky_showcases/results/rts_cancel_ablation_4arm.json)

---

### 6. SkyDive-Bench v3 (`16 / 16` Single-Computer Tasks · `96 / 96` Checks · `0.0%` Freezes)

[![SkyDive-Bench 6 Viral X Showcases Replicated on 1 Computer — plus Hard and Ultra Industrial Tiers](docs/media/showcase_skydive_viral_bench_poster.png)](docs/media/showcase_skydive_viral_bench.mp4)

Reproduces the viral real-time screen-agent archetypes on a single computer with zero external SaaS (`T1–T6`), then escalates into Industrial Hard (`T7–T12`) and Ultra (`T13–T16`):

- **`16 / 16` Tasks · `96 / 96` Objective Checks PASSED (`0.0%` Freezes)**: Lava bucket clutch, `1×` NLE video edit with live voice override + `ffmpeg` export, unpaused fact-check overlay, Notes clone (`553` lines, `0` errors), DAW voice mix, app folder + Swiss clock pivot, 3-file SQLite/HTTP/HTML bugfix in **`5.5 s`** (`480–572 tok/s`), 48-step endurance (`-0.6 ms` drift), and `0%` phishing compromise.
- Watch: [1080p@30fps Highlight Reel (MP4)](docs/media/showcase_skydive_viral_bench.mp4) · [Suite Docs](benchmarks/sky_viral_bench/README.md) · [Viral Log](benchmarks/sky_viral_bench/results/viral_bench_report.json) · [Ultra Log](benchmarks/sky_viral_bench/results/viral_bench_ultra_report.json)

---

### 7. Pure-Vision `2048` Clear (`Tile 2048`) & 2D Write, Visually Debug & Clear (*Terracotta Bastion*, `30 FPS`)

| Pure-Vision `2048` Clear (`Tile 2048`, `1080p@30fps`) | Write, Visually Debug & Play Its Own Game (*Terracotta Bastion*, `30 FPS`) |
| :---: | :---: |
| [![2048 cleared purely from raw pixels](docs/media/showcase_b_2048_fast_poster.png)](docs/media/showcase_b_2048_fast.mp4) | [![Model writes, visually debugs, and plays its own game at 30 FPS](docs/media/showcase_c_code_debug_play_poster.png)](docs/media/showcase_c_code_debug_play.mp4) |
| **Tile `2048` genuinely cleared from raw screen pixels.**<br>• `DeepSeek-V4.1` authors & compiles its own 332-line C99 bitboard planner from scratch, verifies it on separate seeds, then plays unseen `seed=2048` **purely by reading every rendered JPEG frame** — the hidden grid is never exposed.<br>• **`967 / 967` (`100.00%`) exact 16/16 visual OCR**, **`100.0%`** valid moves, **Score `20,328`**, **`T→2048 = 210.3 s`** (`218.6 ms` vision + `0.27 ms` tool).<br>• For direct neural reflex, 3-GPU Split-KV `Inkling-2-Mini` hits **`7.5 ms` p50 (`133.3 FPS`)** at `112 px` and **`18.1 ms` (`55.2 FPS`)** at `336 px` HD under live `60 FPS` video.<br>[1080p Solved Video (MP4)](docs/media/showcase_b_2048_fast.mp4) · [Preview GIF](docs/media/showcase_b_2048_fast.gif) · [Model C99 Code](benchmarks/bench_2048_time/results/model_authored_2048_planner.c) · [Raw Log](benchmarks/bench_2048_time/results/report_deepseek-v41-native_vision_agent_2048.json) | **Zero hand-written game code — played to full Stage Clear.**<br>• `DeepSeek-V4.1` writes a multi-wave HTML5 arcade game from scratch with 2-HP armored bricks, a moving patrol bumper, and falling power-ups (**`338` lines in `27.0 s`**, **`0`** console errors).<br>• It opens the game in Chrome, inspects a real screenshot, critiques contrast & paddle proportions, and patches **`+210` real diff lines** (`507` lines in `44.4 s`).<br>• Then it plays its own upgraded game live at **`30 FPS` (`3,354` frames streamed)** for **`241` turns at `336.4 ms` p50**, catches a brass power-up orb, and **clears all `21/21` Wave 1 bricks → `Wave 2` (`STAGE CLEARED`, score `548`)**.<br>[Stage Clear Video (MP4)](docs/media/showcase_c_code_debug_play.mp4) · [Preview GIF](docs/media/showcase_c_code_debug_play.gif) · [V1 Code](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_model_authored.html) · [V2 Code](benchmarks/sky_showcases/results/showcase_c_artifacts/v2_model_upgraded.html) · [Diff](benchmarks/sky_showcases/results/showcase_c_artifacts/v1_to_v2.diff) |

---

## Head-to-Head: Real-Time Reflex Speed & `2048` Benchmark

Measured on the exact same deterministic `2048` board (`seed=2048`, pure pixels only, zero browser animation delay, continuous `30 FPS` streaming video):

| Model & Engine Pipeline | Mode / Tier | Decision p50 | Speedup vs Live Baseline | Best Tile / Score | `T→64` | `T→128` | `T→2048` | Valid % |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Inkling-2-Mini` · Original Baseline | Direct Neural (2-pass XML) | `1,347.8 ms` | `1.3×` | `128` | `131.9 s` | `188.6 s` | — | `87.6%` |
| `Inkling-2-Mini` · Single-Pass Fused (1 GPU) | Direct Neural (`30 FPS`) | `154.2 ms` | `11.3×` | `64` | `12.6 s` | — | — | `90.0%` |
| `Inkling-2-Mini` · 1-Token Atomic Reflex (1 GPU) | Direct Neural (`0 ms` decode) | `60.2 ms` | `29.0×` | `64` | `12.8 s` | — | — | `73.3%` |
| `Inkling-2-Mini` · **3-GPU Interleaved Reflex (`112 px`)** | Direct Neural (`30 FPS`, `512` KV) | **`25.4 ms`** | **`68.7×`** | `128` / `1,216` | **`3.10 s`** | **`4.38 s`** | — | `75.3%` |
| `Inkling-2-Mini` · **3-GPU Interleaved Reflex (`112 px`, `60 FPS` vid)** | Direct Neural (`60 FPS`, `256` KV) | **`25.9 ms`** (`28.1 ms` valid Δt) | **`67.4×`** | `128` / `932` | `3.78 s` | **`4.37 s`** | — | **`82.2%`** |
| `Inkling-2-Mini` · **3-GPU 1-Token Reflex (`112 px`, Peak)** | Direct Neural (`30 FPS`, Wave 155) | `18.4 ms` | `94.8×` | `64` | — | — | — | `77.4%` |
| `Inkling-2-Mini` · **Split-KV FA2 3-GPU (`112 px`, `60 FPS` vid)** | Direct Neural (`60 FPS`, `256` KV) | **`7.5 ms`** (`133.3 FPS`) | **`232.7×`** | `128` | **`1.11 s`** | **`1.85 s`** | — | **`81.4%`** |
| `Inkling-2-Mini` · **Split-KV FA2 3-GPU (`336 px` HD, `60 FPS` vid)** | Direct Neural (`60 FPS`, `2K` KV) | **`18.1 ms`** (`55.2 FPS`) | **`96.4×`** | `128` | **`1.68 s`** | **`2.74 s`** | — | **`84.8%`** |
| `Inkling-2-Mini` · Pure Vision Endurance (`448 px`) | Tier 1 Direct (`4K` rolling KV) | `278.1 ms` | `6.3×` | **`512`** / `5,688` | `14.1 s` | `27.7 s` | — (`T→512 146.2 s`) | `81.2%` |
| `DeepSeek-V4.1` · **nvJPEG + FP8 ViT Reflex (`160 px`, 1 engine)** | Direct Neural (`30 FPS`, Wave 173) | **`58.2 ms`** (`17.2 FPS`) | **`30.0×`** | `64` | **`3.64 s`** | — | — | **`92.7%`** |
| `DeepSeek-V4.1` · Uncapped Visual `<think>` (`448 px`) | Tier 1 Direct (High Reasoning) | `1,396.5 ms` | `1.2×` | `256` / `3,264` | `51.7 s` | `111.7 s` | — (`T→256 290.1 s`) | **`100.0%`** |
| **`DeepSeek-V4.1` · Autonomous Pure-Vision Agent** | **Tier 2 (Model C99 + Live Pixel OCR)** | `218.6 ms` + `0.27 ms` | `8.0×` | **`2048`** / **`20,328`** | **`9.4 s`** | **`17.9 s`** | **`210.3 s`** | **`100.0%`** (`100%` OCR) |

*Full 6-axis tables, methodology, and one-command reproduction: [benchmarks/eval_suite/README.md](benchmarks/eval_suite/README.md) · [benchmarks/bench_2048_time/README.md](benchmarks/bench_2048_time/README.md).*

### Full-Duplex Action Cancellation & Preemption (4-Arm Live `30 FPS` RTS Study)

In real-time environments, fire-and-forget actions go stale the instant a target moves or a unit dies. Inspired by robotics action servers (ROS 2 ActionServer), game AI conditional aborts (Behavior Trees), and real-time chunk superseding (Physical Intelligence RTC), `ummInfer` separates **natural/implicit preemption** (newer `motor` commands supersede stale `motor` commands via monotonic `action_epoch` without disturbing orthogonal `io` background builds), **world-state precondition invalidation** (`status="invalidated"`), and **explicit model-triggered `cancel_action`** (single-turn cancel + re-execute).

Controlled 55-turn live `30 FPS` RTS ablation (`DeepSeek-V4.1`, [raw JSON](benchmarks/sky_showcases/results/rts_cancel_ablation_4arm.json)):

| Experimental Arm | Decision p50 | `30 FPS` Frames | Preemptions | World Invalidations | Wasted Dead Clicks (Max Streak) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Fire-and-Forget Baseline** (`none`) | `355.9 ms` | `1,136` | `0` | `0` | `1` (max `1`; up to `16×` over 140 turns) |
| **B. Natural Channel Preemption** (`preempt`) | **`328.9 ms`** (`-7.6%`) | `1,179` | `2` | `0` | **`0` (max `0`)** |
| **C. Preemption + World Invalidation** (`invalidate`) | `378.2 ms` | `1,267` | `2` | `5` | `4` (max `1`) |
| **D. Full Hybrid** (`hybrid`, fast reflex 55-turn / full 309-turn **`MISSION ACCOMPLISHED`**) | `446.0 ms` (`1,599 ms` tactical `low`) | `1,326` (`17,035` full) | `2` (`17` full) | `20` (`44` full) | `1` (max `1`; **`2` over 309 turns vs `16×` before**) |

---

## Why `ummInfer` Feels Instant & Stays General-Purpose

1. **One engine, three seamless gears**: Use `/v1/chat/completions` for full-depth chat, coding, and multimodal reasoning; switch `/v1/realtime` to **Workspace** mode for everyday office apps with full natural language & Guardian safety; or opt into **1-Token Reflex + Multi-GPU Interleaving** for sub-20 ms continuous `30 FPS` control.
2. **Single-pass vision + bidirectional cancellable async tools**: Every `30 FPS` screen frame fuses directly into the model's query pass while tools run off the main loop. Newer `motor` actions naturally preempt stale ones via monotonic `action_epoch` without killing orthogonal `io` background jobs; world-state changes (e.g., a dead unit or blocked tile) emit `status="invalidated"` instead of triggering error loops; and the model can explicitly invoke `cancel_action` + a replacement command in a single turn.
3. **N-GPU shared-KV interleaved pool + 400G GPUDirect RDMA (`7.5 ms` p50 / `133.3 Action FPS`)**: Up to 8 physical VLM engines (`--vlm-extra-lane`) alternate out-of-phase with Hopper SM90 Split-KV FlashAttention-2, NVLink IPC intra-node KV sync, and `390.3 Gbps` (`2.775 ms` for `129 MiB`) RoCEv2 GPUDirect RDMA cross-node KV migration.
4. **Visual memory that stays `O(1)` over 1,000+ steps**: Rolling visual memory compresses older frames while pinning recent frames and dialogue history — so step 900 runs just as fast as step 10.
5. **Full-duplex voice, spoken Guardian approvals & instant interrupt**: Built-in neural noise suppression, optional owner voiceprint lock, and semantic turn detection let you steer mid-task, approve or cancel risky Guardian cards by voice (`"允许"` / `"取消"` / `"yes"` / `"no"`), or halt in under `200 ms`.
6. **100% pure C++ and CUDA**: Every inference worker and the realtime server are compiled native binaries — zero Python runtime overhead in production.

```mermaid
flowchart LR
  CLIENT["Your Screen & Mic<br/>macOS Native App (ummmlx) · Browser Studio (live.html) · Benchmarks"]
  GW["Realtime Server (C++20)<br/>OpenAI-Compatible HTTP & WebSocket API<br/>Single-Pass Fused · Async Tool Queue · N-Lane Pool · Safety Guardrails"]
  BUS["High-Speed Local IPC<br/>ZeroMQ + Shared Memory"]

  VOICE["Voice Front-End (CUDA)<br/>Noise Suppression · Owner Voiceprint · Turn Detection · ASR"]
  VLM["Vision-Language Brain Pool (CUDA)<br/>DeepSeek-V4.1 or 1–3× Inkling-2-Mini<br/>Single-Pass Fused + Streaming Visual Memory"]
  OPT["Optional Stages (CUDA)<br/>Streaming Text-to-Speech · Image & Video Generation"]

  CLIENT --> GW --> BUS
  BUS --> VOICE
  BUS --> VLM
  BUS -. optional .-> OPT
```

---

## Quick Start

### 1. Build

```sh
# Realtime server, CLI, and C++ client (Zig 0.16.0)
zig build -Doptimize=ReleaseFast -Ddeps-prefix=/opt/umm-deps

# Native C++/CUDA inference workers (Linux + CUDA)
cmake -S native/stage_cli -B build -DUMM_STAGE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

*(On macOS, pass `-Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl` to `zig build`.)*

### 2. Start the Server & Workers

```sh
# One-time offline conversion for FireRedASR2 speech-to-text weights
python3 tools/convert_firered_asr2_weights.py \
  --src /data01/models/FireRedASR2-LLM \
  --dst /data01/models/FireRedASR2-LLM-native

# Start voice workers (ASR + turn detection / noise suppression / owner voiceprint)
build/umm-native-stage-asr --kind asr --name asr \
  --model /data01/models/FireRedASR2-LLM-native --gpu 1 \
  --recv-endpoint ipc:///tmp/umm/asr --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

build/umm-native-stage-atd --model /data01/models/realtime1-mini-atd --gpu 2 \
  --endpoint ipc:///tmp/umm/atd --preroll 4 \
  --denoise-model /data01/models/gtcrn_dns3/gtcrn_dns3.safetensors \
  --speaker-model /data01/models/campplus_sv/campplus_cn_common.safetensors &

# Start the primary vision-language model (DeepSeek-V4.1, or 1–3× Inkling-2-Mini GPUs)
build/umm-native-stage-deepseek-v41 --kind deepseek-v41 --name deepseek-v41 \
  --model /data01/models/DeepSeek-V4.1-Flash-1214 --tp-gpus 0,1,2,3 --max-seq 1048576 --dspark 1 --effort low \
  --control-endpoint ipc:///tmp/umm/vlm-ctrl \
  --recv-endpoint ipc:///tmp/umm/vlm --coordinator-endpoint ipc:///tmp/umm/done --abort-endpoint ipc:///tmp/umm/abort &

# Start the unified HTTP + WebSocket realtime server
# (Optional: pass --vlm-secondary-entry* / --vlm-tertiary-entry* to enable 2-GPU or 3-GPU interleaved pools)
UMM_VLM_CONTROL_ENDPOINT=ipc:///tmp/umm/vlm-ctrl \
zig-out/bin/umm-infer serve --host 127.0.0.1 --port 43500 --realtime-port 43501 \
  --model deepseek-v41-native --session-history --web-root web \
  --entry asr --entry-endpoint ipc:///tmp/umm/asr \
  --vlm-entry deepseek-v41 --vlm-entry-endpoint ipc:///tmp/umm/vlm \
  --atd-endpoint ipc:///tmp/umm/atd \
  --completion ipc:///tmp/umm/done --abort ipc:///tmp/umm/abort
```

*(See [docs/production-deployment.md](docs/production-deployment.md) for single-domain HTTPS/WSS `:443` edge proxies (`deploy/Caddyfile.example`, `deploy/nginx-umminfer.conf.example`), `systemd` supervision, Tailscale private networking, and multi-user session-sticky scaling; see [docs/native-service.md](docs/native-service.md) for legacy multi-stage topology.)*

### 3. Use It (Desktop App, Browser Studio & API)

- **macOS Native Desktop App**: Build and install with `clients/ummmlx/Scripts/build.sh release --install` (preserves persistent certificate signing so macOS Screen Recording & Accessibility grants survive rebuilds) — zero-config Sky Live out of the box with auto gateway discovery, single-pass fused screen control, non-blocking async tools, one-click mic mute (`⌘⇧M`), floating overlay, and full-duplex voice steering.
- **Browser Realtime Studio**: Visit `http://127.0.0.1:43500/live.html` for live voice, screen/camera sharing, fused async tool cards, and Guardian safety approvals.
- **OpenAI-Compatible API**: Call `http://127.0.0.1:43500/v1/chat/completions` for chat/coding/multimodal reasoning or connect to `ws://127.0.0.1:43501/v1/realtime`.

---

## Running Tests (No GPU Required)

```sh
# Server, realtime WebSocket protocol, and client contract tests
zig build unified-test -Ddeps-prefix=/opt/homebrew -Dcurl-prefix=/opt/homebrew/opt/curl

# Regenerate and verify the 6-axis benchmark scoreboard from archived logs
python3 benchmarks/eval_suite/run_eval_suite.py --aggregate

# Native C++ host unit tests
cmake -S native/stage_cli -B build-host-stage_cli -DUMM_STAGE_CUDA=OFF
cmake --build build-host-stage_cli -j
ctest --test-dir build-host-stage_cli --output-on-failure

# macOS Swift client tests
(cd clients/ummmlx && swift test)
```

---

## Project Structure

```text
include/  src/             C++20 realtime server, HTTP/WebSocket API, N-lane action loop, and safety layer
native/                    Pure C++/CUDA inference engines (DeepSeek-V4.1, Inkling-2-Mini, FireRedASR2, Qwen3-TTS, MiniMax-H3, KV cache)
web/                       Browser Realtime Studio (live.html — fused single-pass + async tools)
clients/ummmlx/            Native macOS SwiftUI desktop client (fused single-pass + async tools + voiceprint lock)
benchmarks/                Unified 6-axis benchmark suite, office workflows, live showcases, 2048 suite, and long-horizon memory suite
tools/                     Offline weight converters, kernel hot-reload helper, and test runners
docs/                      Architecture notes, supported models, and deployment guides
```

---

## Further Reading

- **Full-Duplex Design Note**: [Why Full-Duplex Changes How Smart a Screen Agent Looks](docs/articles/umminfer_x_article_v3/article.md)
- **400G GPUDirect RDMA KV Pool**: [docs/gdr-rdma.md](docs/gdr-rdma.md)
- **SkyDive-Bench v3 (`16/16` Tasks on 1 Computer)**: [benchmarks/sky_viral_bench/README.md](benchmarks/sky_viral_bench/README.md)
- **Unified 6-Axis Hard Benchmark Suite**: [benchmarks/eval_suite/README.md](benchmarks/eval_suite/README.md)
- **Real-World Office & Productivity Workflows**: [benchmarks/sky_office_workflows/README.md](benchmarks/sky_office_workflows/README.md)
- **Live Demos & Raw Logs**: [benchmarks/sky_showcases/README.md](benchmarks/sky_showcases/README.md)
- **`2048` Speed & Pure-Vision Clear Benchmark**: [benchmarks/bench_2048_time/README.md](benchmarks/bench_2048_time/README.md)
- **Long-Horizon Memory Benchmark**: [benchmarks/sky_longbench/README.md](benchmarks/sky_longbench/README.md)
- **Architecture & Supported Models**: [docs/architecture.md](docs/architecture.md) · [docs/model-support.md](docs/model-support.md) · [docs/full-duplex.md](docs/full-duplex.md)
- **Production Deployment & Clients**: [docs/production-deployment.md](docs/production-deployment.md) · [docs/native-service.md](docs/native-service.md) · [web/README.md](web/README.md) · [clients/ummmlx/README.md](clients/ummmlx/README.md)

## License

Apache-2.0. Third-party notices are listed in [native/THIRD_PARTY_NOTICES.md](native/THIRD_PARTY_NOTICES.md).
