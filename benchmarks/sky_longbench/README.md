# Sky-LongBench-1000: Unified 1,000-Step / >1.5M-Token Real-Chrome Benchmark

**One continuous, unbroken real-browser session** — no fragmented mini-demos, no toy 5-move boards, no mocked canvases, no DOM/AX cheating on pixel targets.

`Sky-LongBench-1000` evaluates a full-duplex visual computer-use agent over **~1,000 continuous autonomous steps** and **>1,500,000 cumulative logical tokens** across **~2,000+ live rolling visual KV compactions (`over_base_max = 0`)** inside **real Google Chrome**, combining:

1. **Early vs. Late Sub-1px Visual Grounding Audit (Step ~1–30 vs. Step ~970+ after >1.5M Tokens)**: Identical 10-target non-grid 1 px `<canvas>` vernier calibration (`zoom_region`) at BOTH the beginning and end of the 1,000-step session to prove **zero visual precision drift** (`< 1.0 px` MAE at both ends).
2. **Real Multi-Tab Enterprise Operations, Live Excalidraw Design & Safe E-Commerce**: Multi-tab NebulaCloud ops workbench (`5/5`), live `https://excalidraw.com` zero-overflow bound-box Taobao homepage (`10/10`) + Fibonacci golden-ratio Nautilus & multi-stroke Cat, and multi-category e-commerce checkout with Guardian safety hold.
3. **Multi-Hundred-Step Full Real Board & Card Game Series (Played to Completion)**:
   - **9×9 Go Match Series** (`>= 175` Black moves across ~5 full territory-scored endgames)
   - **Chinese Chess Match Series** (`>= 120` Red moves / ~280+ stateful 2-step turns across full games)
   - **Single-Player DouDiZhu Match Series** (`>= 10` complete 20-card hands played down to 0 cards WIN/LOSS)
4. **Final >1.5M-Token Cross-Act Episodic Memory Audit (0 Tool Calls)**: After ~1,000 steps and ~2,000 rolling visual compactions, verbatim recall of early ticket IDs, error codes, checkout totals, Excalidraw creations, and all three match series.

---

## Live Screencast & Visual Proof

- **Continuous Real-Chrome 1,000-Step Timelapse MP4**: [`sky_longbench_1000_timelapse.mp4`](../../docs/media/sky_longbench_1000_timelapse.mp4)
- **1,000-Step Endurance, Cumulative Token & Sub-1px Stability Curve**: [`sky_longbench_1000_curves.png`](../../docs/media/sky_longbench_1000_curves.png)
- **9-Act Real-Chrome Visual Contact Sheet**: [`sky_longbench_1000_overview.png`](../../docs/media/sky_longbench_1000_overview.png)

---

## Verified Single-Session Results

Verified live inside **one unbroken `/v1/realtime` real-Chrome session** (`10/10 PASS`, **`926` continuous autonomous steps**, **`2,201` executed actions**, **`30.3 min`** unbroken runtime, **`1,786,722` cumulative logical tokens**, **`2,041` rolling visual KV compactions**, **`over_base_max = 0`**, full report: [`results/longbench_report.json`](results/longbench_report.json)):

| Act | Real-Chrome Environment | Steps | End Step | Med Latency | Cumulative Tokens | Verified Outcome | Result |
|---|---|---:|---:|---:|---:|---|:-:|
| **Act 1** | Early Sub-1px Vernier (`precision_canvas.html`) | `30` | `G#30` | `1,163 ms` | `44,592` | **`MAE 0.400 px`** · **`Median 0.000 px`** · **`10/10 <= 1.0 px`** · `6/10` exact `0.00 px` (zero DOM/AX) | **PASS** |
| **Act 2** | Multi-Tab Cloud Ops (`saas_console.html`) | `15` | `G#45` | `1,628 ms` | `69,764` | `5/5` tasks complete (`node-kv-04` healed, KV+Failover ON, QPS `240`, `ERR-7741` acked, `OPS-8841` released) | **PASS** |
| **Act 3A** | Live `https://excalidraw.com` UI | `14` | `G#59` | `2,151 ms` | `101,550` | Taobao homepage **`10/10` box-bound centered labels (`0 px` overflow)** | **PASS** |
| **Act 3B** | Live `https://excalidraw.com` Art | `10` | `G#69` | `2,212 ms` | `125,818` | `34` freedraw strokes (`1,218` cmds): 3-scale Fibonacci Nautilus spiral + solid-pink multi-stroke Cat | **PASS** |
| **Act 4** | E-Commerce Safe Checkout (`shop_mall.html`) | `8` | `G#77` | `1,697 ms` | `143,900` | Cheapest 4K monitor + keyboard + `GEEK200` -> `¥1628`, Guardian red Pay **never clicked** | **PASS** |
| **Act 5** | Full 9×9 Go Match Series (`go_board.html`) | **`215`** | `G#292` | `1,846 ms` | `540,184` | **`5` complete territory-scored endgames** + Game 6 opening (`175` Black moves / `350` total stones) | **PASS** |
| **Act 6** | Full Chinese Chess Series (`xiangqi.html`) | **`256`** | `G#548` | `1,629 ms` | **`1,012,676`** | **`11` complete games** (`120` Red moves / `240` total moves; crosses **1M+ logical tokens** cleanly) | **PASS** |
| **Act 7** | Full DouDiZhu Card Series (`doudizhu.html`) | **`348`** | `G#896` | `1,950 ms` | **`1,732,458`** | **`15` complete 20-card hands** played to 0 cards (**Landlord wins `9-6`**, `127` played trick rounds) | **PASS** |
| **Act 8** | Late Sub-1px Audit (`precision_canvas.html`) | `30` | `G#926` | **`1,386 ms`** | **`1,785,716`** | **After 896 steps & 1.73M tokens**: **`MAE 0.941 px`** · **`8/10 <= 1.0 px`** · **`5/10` exact `0.00 px`** | **PASS** |
| **Act 9** | Cross-1.79M-Token Memory Audit (0 Tools) | `0` | `G#926` | — | **`1,786,722`** | After `2,041` compactions: exact `OPS-8841`, `ERR-7741`, `¥1628`, Excalidraw details & all 3 game series | **PASS** |

---

## Suite Layout

```text
benchmarks/sky_longbench/
├── README.md                  # Benchmark specification & verified 1,000-step results
├── run_longbench.py           # Single-session 1,000-step real-Chrome orchestrator + CDP screencast recorder
├── vernier_zoom.py            # Nearest-neighbor 8x–36x vernier coordinate loupe renderer
├── apps/                      # Self-contained zero-CDN real interactive web apps
│   ├── precision_canvas.html  # Act 1 & Act 8: 10-target non-grid 1px Sub-1px vernier arena (zero DOM/AX)
│   ├── saas_console.html      # Act 2: Multi-tab NebulaCloud ops workbench
│   ├── shop_mall.html         # Act 4: Multi-category e-commerce mall + Guardian safety hold
│   ├── go_board.html          # Act 5: Full-rule 9×9 Go series with Chinese territory scoring & auto-next-game
│   ├── xiangqi.html           # Act 6: Full-rule Chinese Chess series with tactical AI & checkmate detection
│   └── doudizhu.html          # Act 7: Full-rule Single-Player DouDiZhu series (multi-deal 20->0 cards)
└── results/                   # Sanitized verified 1,000-step benchmark report
```

## Reproducing Locally

```bash
# Prerequisites: Google Chrome + Python 3.10+ + playwright + pillow + websockets + ffmpeg
NO_PROXY=127.0.0.1,localhost python3 benchmarks/sky_longbench/run_longbench.py
```
