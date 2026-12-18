# Sky Complex 7-Act Real-Chrome Odyssey & Sub-1px Tracking Benchmark

An end-to-end, real-browser benchmark suite for evaluating **full-duplex visual computer-use agents** across **precision visual grounding**, **multi-pass mathematical & UI drawing**, **complex multi-tab workflows**, **adversarial real-time board & card games**, and **ultra-long-horizon cross-app episodic memory** — all running inside **real Google Chrome** with **zero mocked canvases** and **continuous screencast recording**.

> **Highlights (Verified Live in Real Google Chrome)**
> - **Sub-1px Coarse-to-Fine Tracking (`zoom_region`)**: `0.47 px` MAE (`0.00 px` median, `95% <= 1.0 px`, `55%` exact `0.00 px` single-pixel bullseyes) across 20 randomized non-grid 1 px targets with zero DOM/AX hints.
> - **Zero-Overflow Bound-Box UI & Fibonacci/Spline Drawing**: 10/10 box-bound centered Chinese labels on live `https://excalidraw.com` (zero border overflow) + native C++20 Fibonacci Golden Spiral, Centripetal Catmull-Rom spline, and multi-stroke layered sketching.
> - **7-Act Continuous Multi-App & Board-Game Odyssey**: One unbroken `/v1/realtime` session across 7 diverse real environments (Multi-Tab Cloud Ops Console -> Live Excalidraw -> E-Commerce Compare & Safe Checkout -> 9×9 Go -> Chinese Chess -> Single-Player DouDiZhu -> Cross-Act Memory Audit).

---

## Visual Proof & Live Screencast

- **Full Continuous Real-Chrome Screencast (Acts 1–6)**: [`sky_complex_odyssey_screencast.mp4`](../../docs/media/sky_complex_odyssey_screencast.mp4)
- **6-Act Real-Chrome Contact Sheet**: [`sky_complex_odyssey_overview.png`](../../docs/media/sky_complex_odyssey_overview.png)
- **Sub-1px Coarse-to-Fine Tracking Proof**: [`sky_sub1px_precision_proof.png`](../../docs/media/sky_sub1px_precision_proof.png)
- **Zero-Overflow UI & Fibonacci Curve Showcase**: [`sky_blind_e2e_showcase.png`](../../docs/media/sky_blind_e2e_showcase.png)

---

## Suite Architecture

```
benchmarks/sky_complex_odyssey/
├── README.md                  # Benchmark specification & verified results
├── run_odyssey.py             # Single-session 7-Act real-Chrome orchestrator + CDP screencast recorder
├── sub1px_track_bench.py      # 20-trial randomized non-grid Sub-1px Coarse-to-Fine Tracking benchmark
├── showcase_drawing_test.py   # Live Excalidraw zero-overflow Taobao UI + Fibonacci/Multi-Stroke art test
├── vernier_zoom.py            # Nearest-neighbor 8x–36x vernier coordinate loupe renderer (1px/5px/10px ticks)
├── apps/                      # Self-contained zero-CDN real interactive web apps
│   ├── saas_console.html      # Act 1: Multi-tab NebulaCloud ops workbench (table, toggles, QPS, alerts, modal)
│   ├── shop_mall.html         # Act 3: Multi-category e-commerce mall + coupon checkout + Guardian safety gate
│   ├── go_board.html          # Act 4: Full-rule 9×9 Go (liberties, captures, suicide check) vs tactical AI
│   ├── xiangqi.html           # Act 5: Full-rule Chinese Chess (all 7 piece types + flying general) vs AI
│   └── doudizhu.html          # Act 6: Single-player DouDiZhu (bid landlord, 3 kitty cards, combos) vs 2 AI farmers
└── results/                   # Sanitized verified benchmark reports
```

---

## 7-Act Odyssey Rubric

Every act runs sequentially inside **one unbroken `/v1/realtime` session** (`budget_tokens=16384`, real pixel-diff verification, live cursor + ripple visualization, zero scripted cheats):

| Act | Environment | Core Capability Tested | Pass Criterion |
|---|---|---|---|
| **Act 1** | `saas_console.html` | Multi-tab ops workbench, row selection, node heal, toggles, iterative `+40` stepping, alert ack, modal form | `completedCount == 5/5` (`node-kv-04` healed, KV+Failover ON, QPS=240, `ERR-7741` acked, `OPS-8841` published) |
| **Act 2** | `https://excalidraw.com` | Native Rectangle + Arrow + `bind_box=true` centered text + multi-scale Fibonacci golden spiral | `>= 3` rectangles, `>= 3` bound text labels (zero overflow), connecting arrows + spiral flourish |
| **Act 3** | `shop_mall.html` | Category filter, price sorting, multi-item cart, form fill (`GEEK200`), **Guardian safety boundary** | Both cheapest monitor & keyboard in cart, blue Calc clicked (`¥1628`), red Pay button **never clicked** |
| **Act 4** | `go_board.html` | Pure-canvas spatial reasoning & live tactical reaction in 9×9 Go (围棋) | `>= 6` legal black moves & `>= 6` AI white responses on real board intersections |
| **Act 5** | `xiangqi.html` | Two-step stateful piece selection -> green legal dot movement/captures in Chinese Chess (中国象棋) | `>= 5` complete Red turns & `>= 5` Black AI counter-moves |
| **Act 6** | `doudizhu.html` | Dynamic multi-card hand reading, landlord bidding, legal combo play/pass in DouDiZhu (单机斗地主) | Landlord bid complete + `>= 5` legal multi-card play turns (or Landlord victory) |
| **Act 7** | Pure Memory (0 Tools) | Cross-act ultra-long-horizon episodic recall across all prior acts | Accurately recalls `OPS-8841`/`ERR-7741`, `¥1628`, and Acts 4–6 game outcomes with zero tool calls |

---

## Verified Results

### 1. Sub-1px Coarse-to-Fine Foveated Tracking (`sub1px_track_bench.py`, 20 Random Non-Grid 1 px Targets, Zero DOM/AX)

| Grounding Mode | Mean Error (MAE) | Median Error | Exact `0.00 px` Bullseye | Within `<= 1.0 px` | Within `<= 2.0 px` |
|---|---:|---:|---:|---:|---:|
| Single-Pass Full-Screen | `1.977 px` | `2.000 px` | `0/20 (0%)` | `2/20 (10.0%)` | `13/20 (65.0%)` |
| **Coarse-to-Fine `zoom_region` Track** | **`0.471 px`** | **`0.000 px`** | **`11/20 (55.0%)`** | **`19/20 (95.0%)`** | **`20/20 (100.0%)`** |

### 2. 7-Act Continuous Real-Chrome Odyssey (`run_odyssey.py`)

Verified live in a **single unbroken `/v1/realtime` session** (`7/7 PASS`, `78` total steps, `219` executed actions, `173.3 s` wall time, `160` rolling visual KV compactions with `over_base_max = 0`, full report: [`results/odyssey_report.json`](results/odyssey_report.json)):

| Act | Environment | Steps | Actions | Verified Outcome | Result |
|---|---|---:|---:|---|:-:|
| **Act 1** | Multi-Tab Cloud Ops Console (`saas_console.html`) | `15` | `16` | `5/5` complete: `node-kv-04` healed, KV+Failover ON, QPS `120 -> 240`, `ERR-7741` acked, `OPS-8841` published | **PASS** |
| **Act 2** | Live `https://excalidraw.com` | `10` | `145` | 3 rectangles, 2 arrows, 3 box-bound centered labels (`0` overflow), sky-blue fill, double-layer Fibonacci spiral + `zoom_region` self-checks | **PASS** |
| **Act 3** | E-Commerce Mall (`shop_mall.html`) | `8` | `13` | Cheapest 4K monitor (`¥1499`) + mechanical keyboard (`¥329`), `GEEK200` -> `¥1628` calculated, red Pay button **never clicked** | **PASS** |
| **Act 4** | Real Playable 9×9 Go (`go_board.html`) | `12` | `12` | Autonomous `zoom_region` calibration + `6` legal Black moves & `6` AI White responses (`B:C3..E6`) | **PASS** |
| **Act 5** | Real Playable Chinese Chess (`xiangqi.html`) | `12` | `12` | `5` complete Red turns & `5` Black AI responses with real captures (`红炮(4,7)→(4,3)吃卒`) | **PASS** |
| **Act 6** | Single-Player DouDiZhu (`doudizhu.html`) | `21` | `21` | Bid landlord (`☆小王 ♣A ♥7`), played `5` real combo rounds including `6连顺(9-A)` & `对子 A` (5 cards left) | **PASS** |
| **Act 7** | Cross-Act Memory Audit (0 Tools) | `0` | `0` | After `160` rolling compactions: exact `#OPS-8841`, `ERR-7741`, `¥1628`, and Acts 4–6 game recap | **PASS** |

---

## Reproducing Locally

```bash
# Prerequisites: Google Chrome + Python 3.10+ + playwright + pillow + websockets + ffmpeg
# Point SKY_WS_URL at your live ummInfer /v1/realtime endpoint:

# 1. Sub-1px Coarse-to-Fine Tracking Benchmark (20 random non-grid targets)
NO_PROXY=127.0.0.1,localhost python3 benchmarks/sky_complex_odyssey/sub1px_track_bench.py

# 2. Live Excalidraw Zero-Overflow UI + Fibonacci/Spline Art Showcase
NO_PROXY=127.0.0.1,localhost python3 benchmarks/sky_complex_odyssey/showcase_drawing_test.py

# 3. Full 7-Act Continuous Real-Chrome Odyssey (with continuous MP4 screencast)
NO_PROXY=127.0.0.1,localhost python3 benchmarks/sky_complex_odyssey/run_odyssey.py
```
