# Running a 30 FPS Local Screen Agent at 18 ms Without Cloud Lock-In

Local AI notes · code & raw logs: https://github.com/thinkseek/ummInfer

I wanted a computer-use agent that runs locally on my own GPUs, watches my screen at 30 FPS, listens while working, and acts fast enough to play real-time games or edit a video timeline without pausing. Most screen agents today take two to five seconds per click, slow down over long sessions, and lock you into cloud plans with weekly caps.

Building one in pure C++ and CUDA showed that **four bottlenecks explain almost all of that lag**: reading model weights three times per turn, executing clicks that cannot be cancelled when the screen changes, letting visual KV cache grow across frames, and blocking the cursor loop while slow tools run. Fixing all four cut single-stream decision latency from **1,745 ms down to 18.4 ms p50**, dropped dead-click streaks in live strategy matches from **16 down to 2**, and kept step 900 running at the same speed as step 10. Here is what failed first, why it failed, and what ended up working.

---

## Why naive screen agents stall at 1.5 seconds per click

My first working prototype looked clean on paper. A native macOS client streamed JPEG frames over WebSocket to a C++20 gateway, which forwarded each frame to a CUDA vision-language model and returned mouse coordinates.

In practice, it felt sluggish. Even with a compact single-GPU model like Inkling-2-Mini, median action cadence sat at **1,347.8 ms** locally and **1,745 ms** over live Chrome capture. Checking the CUDA profiler showed the cause immediately: every single turn read the full model weights from GPU HBM three separate times.

1. A frame-ingest pass wrote the new image into the KV cache.
2. A separate query pass read the text prompt and observation.
3. An autoregressive decode loop emitted 25 to 40 tokens of XML or JSON for one click.

At batch size 1, HBM bandwidth sets the floor. Reading all weights three times triples latency before the cursor moves.

---

## Pure C++ and CUDA removes the runtime gap, and single-pass fusion removes two weight reads

Before touching scheduling, we kept the entire serving stack native. Every inference stage runs as a compiled C++/CUDA binary connected to a C++20 realtime server over local ZeroMQ sockets and POSIX shared memory. Removing Python from the live loop eliminates GIL pauses, JSON re-serialization lag, and frame-buffer copies between processes.

![ummInfer Pure C++/CUDA Full-Duplex Serving Architecture](diagram_1_architecture.png)

With the serving path clean, the largest speedup came inside the CUDA forward pass. We fused the observation, the attached image, and the assistant prefix into **one single prefill pass**, and deferred Inkling-2-Mini's trailing end-of-sequence write into the start of the next turn. Single-GPU decision latency dropped from **1,347.8 ms to 154.2 ms**, an **11.3x speedup** on identical weights.

Next came the decode loop. For continuous reflex control like steering a game or tracking a moving object, generating 30 tokens of JSON syntax adds pure overhead. Constraining reflex turns to **one output token** per decision drops autoregressive decode time to **0 ms**, cutting single-GPU latency again from **154.2 ms to 60.2 ms**.

---

## Three GPUs out of phase divide single-stream latency by three

At 60.2 ms on one GPU, a single forward pass still sets a hard physical floor. To go lower without shrinking the model, we built an **N-lane interleaved VLM pool**.

Three independent Inkling-2-Mini workers run on separate GPUs, staggered out of phase. As new 30 FPS frames arrive, the gateway dispatches them round-robin to the next free lane. Each lane carries a compact delta summary of the previous committed action so its rolling KV state stays aligned, and a monotonic sequence counter drops any slower out-of-order response before it can move the cursor.

$$T_{\text{cadence}} \approx \frac{T_{\text{single\_lane}}}{N_{\text{lanes}}} + T_{\text{sync}}$$

Effective action interval scales inversely with the number of active lanes $N_{\text{lanes}}$, bounded only by frame arrival and the small delta-sync overhead $T_{\text{sync}}$.

![How Each Bottleneck Removal Cuts Action Cadence by 94.8x](diagram_2_latency_pipeline.png)

Measured on the exact same deterministic 2048 vision benchmark under continuous 30 FPS video with zero hidden game state:

| Pipeline Stage | Hardware | Decision p50 | Speedup vs Live Baseline | Valid Move Rate |
| :--- | :--- | :---: | :---: | :---: |
| Standard 2-pass XML loop | 1 GPU Inkling-2-Mini | 1,347.8 ms | 1.3x | 87.6% |
| Single-pass fused frame and query | 1 GPU Inkling-2-Mini | 154.2 ms | 11.3x | 90.0% |
| 1-token atomic reflex | 1 GPU Inkling-2-Mini | 60.2 ms | 29.0x | 73.3% |
| 3-GPU interleaved pool at 512 KV | 3 GPUs Inkling-2-Mini | 25.4 ms | 68.7x | 75.3% |
| 3-GPU interleaved peak reflex | 3 GPUs Inkling-2-Mini | **18.4 ms** | **94.8x** | 77.4% |

This setup leaves general capability intact. The same gateway exposes standard OpenAI `/v1/chat/completions` for full-depth coding and reasoning, switches to `workspace` mode with full tool calls for office software, and activates 1-token reflex only when a session explicitly requests continuous high-frequency control.

---

## Fast clicks still fail if stale actions cannot be cancelled

Speed alone fails in a live interface. In our first unpaused 1x Command & Conquer matches, the model saw an enemy tank, queued a click, and by the time the click arrived, the tank had moved or died. Background tasks like constructing units or running a search also blocked cursor control. Across 140 turns, the agent clicked dead coordinates up to **16 times in a row**.

To fix this, we separated actions into three orthogonal channels: `motor` for mouse and keyboard execution, `io` for background shell, search, and build jobs, and `control` for session state. Three cancellation layers sit on top of those channels:

1. **Implicit motor preemption.** Every new `motor` command increments a monotonic `action_epoch`. Any older in-flight `motor` batch is dropped cleanly without firing an error penalty, while orthogonal `io` jobs continue uninterrupted.
2. **World-state precondition invalidation.** Before executing a queued click, the client checks whether the target disappeared or selection dropped. If the precondition fails, it returns `status="invalidated"` with the exact cause so the model pivots immediately.
3. **Explicit model cancellation.** When the plan changes mid-execution, the model emits `cancel_action` and a replacement command inside the same turn.

![Bidirectional Action Cancellation and Orthogonal Channel Isolation](diagram_3_action_cancellation.png)

Controlled 55-turn live 30 FPS RTS ablation on DeepSeek-V4.1 showed each layer's isolated effect:

| Experimental Arm | Decision p50 | Preemptions | World Invalidations | Wasted Dead Clicks |
| :--- | :---: | :---: | :---: | :---: |
| Fire-and-forget baseline | 355.9 ms | 0 | 0 | Up to 16x streak over 140 turns |
| Natural motor preemption | **328.9 ms** | 2 | 0 | **0** |
| Preemption + invalidation | 378.2 ms | 2 | 5 | 4, max streak 1 |
| Full hybrid over 326-turn Brutal match | 446.0 ms reflex | 25 | 32 | **Max streak 2**, 118 overlapping io+motor turns |

With all three layers active, DeepSeek-V4.1 played a full unpaused **Brutal 18-target Fortress Assault** across **326 turns and 18,933 live frames** to **MISSION ACCOMPLISHED**, destroying all 4 enemy buildings, 6 heavy gun turrets, and 8 patrol tanks while running 118 overlapping `io` and `motor` turns.

---

## Rolling visual memory keeps step 900 as fast as step 10

Continuous 30 FPS video creates a second scaling problem. Keeping raw image tokens from every frame exhausts GPU memory in minutes and slows prefill quadratically as the session grows.

Inspired by streaming visual memory work from Rena Gao et al., ummInfer enforces a **bounded rolling visual KV budget** inside the CUDA KV cache. Recent frames stay lossless so fine UI text and cursor positions remain sharp, while older visual frames compact continuously under a strict token ceiling:

$$L_{\text{visual}}(t) \le B_{\text{budget}}, \quad \forall t \in [1, 1000+]$$

Active visual KV length $L_{\text{visual}}(t)$ stays strictly below the configured ceiling $B_{\text{budget}}$ at every step $t$, keeping attention cost $O(1)$ regardless of session length.

In our 10-act long-horizon stress test across **926 continuous steps** and **1.79 million logical tokens**, the engine performed **2,041 rolling compactions** with **0 budget violations**. Click precision remained between **0.40 px and 0.94 px** using 1:1 display-to-vision-grid mapping and local coarse-to-fine zoom crops.

---

## Voice input has to survive ambient noise and long silent holds

A real desktop assistant also has to listen while acting. Our CUDA voice front-end runs dedicated GPU workers for **FireRedASR2-LLM 8.3B** in W8A16 precision, delivering **52 to 89 ms** transcription with **0 ms** barge-in abort, paired with semantic turn detection and optional 8 ms CAM++ speaker verification.

Real daily use surfaced two subtle failure modes that synthetic tests missed:

- **Stale voiceprints silently chop the owner's speech.** Auto-enrolling an old voiceprint recorded on a different microphone caused CAM++ to reject roughly 65 percent of the user's own audio chunks, breaking words mid-syllable before ASR ever saw them. Making voiceprint lock strictly opt-in and adding a one-click top-bar mute shortcut solved both false rejections and room-noise triggers.
- **Unbounded ambient holds overflow positional tables.** During an hour-long open session with steady room chatter, a single uncommitted turn grew past 200 seconds. That length underflowed the Conformer relative positional table index in `engine.cu`, causing a sticky CUDA illegal memory access that locked the ASR process until restart. Capping final commits at 45 seconds in the gateway and bounding the CUDA engine to a 60-second trailing window with an explicit bounds check fixed the crash permanently, verified on a 220-second continuous audio stress test.

---

## Verifying everything on one computer without paid SaaS

After seeing the wave of viral Skydive demos on X, we wanted a clean way to measure real end-to-end computer use on **one single machine** with zero paid subscriptions, zero licensed creative apps, and zero external hardware.

We built **SkyDive-Bench**, a self-contained suite of six single-computer HTML5 and Chrome environments replicating the core skills behind those viral demos: emergency survival reflexes, 1x timeline video editing with mid-task voice overrides and real `ffmpeg` MP4 export, unpaused live broadcast fact-checking, inspecting a reference Notes app to write and test a standalone clone, zero-plugin 4-track DAW beat programming and voice mixing, and precision app-folder dragging paired with a live Swiss railway clock redesign.

![SkyDive-Bench 6/6 Viral X Showcases Replicated on 1 Computer](../../media/showcase_skydive_viral_bench_poster.png)

Across our full open evaluation suite on DeepSeek-V4.1, every task runs purely from rendered pixels with automated grading:

| Benchmark | Task Scope | Measured Live Result |
| :--- | :--- | :--- |
| **SkyDive-Bench** | 6 viral X showcase archetypes on 1 computer | **6/6 tasks · 30/30 checks PASS** in 128.99 s, 858 ms median |
| **3D Action Dev-Play** | Author 3D WebGL game from zero, debug V1→V3, beat Boss | **BOSS DEFEATED**, 0 deaths, 427.5 ms p50, 0 console errors |
| **10-Slide Keynote Studio** | Terminal `ffmpeg` + 4 charts + Chrome drag-and-drop + LibreOffice QA | **14/14 checks PASS**, 10/10 visual QA, 1.45 MB `.pptx` |
| **Brutal 1x Live RTS** | 18-target Command & Conquer fortress assault, unpaused | **MISSION ACCOMPLISHED**, 18/18 destroyed, 326 turns |
| **Pure-Vision 2048** | Pixels only, zero hidden grid exposure | **Tile 2048 cleared**, 967/967 = 100.0% exact visual OCR |
| **Enterprise Office Close** | 67 continuous steps across 5 apps + 4 exported files | **34/34 checks PASS**, 73.6 s, 759.3 ms p50 |

---

## What comes next

Right now, ummInfer runs both frontier 4-GPU DeepSeek-V4.1 and single-GPU or 3-GPU interleaved Inkling-2-Mini behind one unified C++20 gateway. It ships with a persistently signed native macOS desktop app, a zero-dependency Browser Studio, and ready-to-run Caddy, Nginx session-sticky, and systemd production configs.

The next step is uniting the 3-GPU reflex pool and multi-step workspace planning behind one automatic router, so simple UI actions run on the 18 ms single-GPU tier while heavy coding and visual QA escalate directly to the 4-GPU tier inside the same session. Everything — pure C++/CUDA engines, macOS app, production configs, benchmarks, and raw JSON logs — is open source under Apache-2.0:

https://github.com/thinkseek/ummInfer

Filed under: Local AI
