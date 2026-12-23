# What Changes When a Computer-Use Agent Becomes Truly Full-Duplex

Open-source code, videos, and raw benchmark logs: https://github.com/thinkseek/ummInfer

---

## Background

Our first working screen-controlling agent looked fine in a short demo, yet it felt frustrating to use on a real desktop. It paused for 1.5 seconds between clicks, kept clicking spots where game units had already died, ignored voice corrections until slow tools finished, and degraded after twenty steps.

Most people assume those failures mean the underlying model is not smart enough. In practice, **half-duplex turn-taking breaks control long before model intelligence hits its ceiling**.

When an agent stops watching while acting, cannot cancel stale clicks, and waits idly for slow tools, it is always reacting to a past version of the screen. Making `ummInfer` genuinely full-duplex changed not only how fast it clicks, but how accurately it controls live software and how reliably it finishes complex tasks end-to-end.

---

## Reaction and Precision

Faster reaction time matters because speed and control accuracy reinforce each other. When a turn drops from 1.7 seconds into the 7.5 to 173 millisecond range, the model acts on the live frame instead of chasing yesterday's pixels.

![How Full-Duplex Control Transforms Real Agent Behavior](diagram_1_before_after_effect.png)

Across our live benchmarks, reaction speed and decision accuracy improved together:

| Capability | Before | After | Shift |
| :--- | :---: | :---: | :---: |
| Fast reflex latency at 112px | 1,745 ms | **7.5 ms** | 232.7× faster |
| High-res reflex at 336px HD | 1,348 ms | **18.1 ms** | 74.5× faster |
| Frontier reflex latency at 160px | 127.9 ms | **58.2 ms** | 2.20× faster |
| Frontier reflex valid move rate | 86.6% | **92.7%** | +6.1 points |
| Full 720p desktop click latency | 237.9 ms | **173.3 ms** | 1.37× faster |
| Full 720p click targeting error | — | **0.0 px** | 10/10 exact |

On `2048` under continuous 60 FPS video with zero hidden game state, reaching Tile 128 dropped from **188.6 seconds** down to **1.85 seconds** at 112px and **2.74 seconds** at 336px HD. On our frontier desktop model, reaching Tile 64 dropped from **10.1 seconds** to **3.64 seconds** while valid move accuracy climbed from **86.6%** to **92.7%**.

---

## Why Full-Duplex Works

Speed alone does not win a real-time strategy game or finish a 67-step office workflow. Four full-duplex control mechanisms explain why overall behavior quality jumped so sharply.

![Four Concurrent Loops Behind Full-Duplex Control](diagram_2_duplex_control_loop.png)

1. **Acting on the present instead of the past.** Continuous 30–60 FPS video updates visual memory while actions and tools run. Adaptive post-action settle waits just long enough for menus and tabs to finish animating, eliminating half-rendered frames and lifting moving-target hit rate to **100%** on our 60 FPS radar gauntlet.
2. **Concurrent hands and background tools.** Splitting actions into separate `motor` and `io` channels lets mouse and keyboard control continue while terminal commands, builds, searches, or unit production finish asynchronously. In live unpaused *Command & Conquer*, **118 out of 326 turns** ran combat micro and base construction simultaneously, cutting >1.5 s freezes by **90.4%** from 47.8 s down to 4.6 s and raising distinct action diversity from **42 to 96**.
3. **Three layers of action cancellation.** Newer motor commands naturally preempt stale ones, world-state precondition checks automatically invalidate queued clicks when a target moves or dies, and the model can issue an explicit cancel and replacement inside the same turn. Dead-click streaks on already-destroyed units dropped from **16 in a row down to 0–2**.
4. **Live voice steering and hands-free safety.** Speaking mid-task redirects the agent without wiping its visual context and halts execution in under **150 ms**. When the Guardian safety gate holds a risky shortcut like `cmd+delete`, the user can approve or cancel by voice without touching a button or leaving confirmation cards stuck on screen.

Together, these four loops turn a hesitant click-and-wait script into an agent that tracks change continuously and recovers the instant reality diverges from its plan.

---

## Real-World Results

The real test of a control architecture is whether the model actually wins unpaused games and delivers finished work with zero cheats, zero hidden state, and zero clock pausing.

![What the Full-Duplex Agent Completes End-to-End](diagram_3_long_horizon_results.png)

**Unpaused real-time games won purely from pixels:**

- **Plants vs. Zombies Level 1-8:** Played live at 1× speed with manual sun clicking across **208 turns** at **448 ms p50**. The model planted **25 plants across 6 species**, cleared Wave 10 with a 4-kill Cherry Bomb, kept **5/5 lawnmowers intact**, and clicked the reward packet to unlock Repeater.
- **Command & Conquer Brutal 18-Target Fortress:** Played unpaused for **326 turns** over 17 minutes across 18,933 live frames. The model built the full tech tree, sustained harvester income, overlapped **118 concurrent** build-and-combat turns, and destroyed all **18/18** enemy structures, turrets, and tanks.
- **Autonomous 3D WebGL Game to Boss Victory:** Authored an **854-line** Three.js action arena from scratch, playtested and visually debugged its own screenshots across three engineering rounds with zero console errors, then beat its own 3D Boss live with **0 deaths**.
- **Pure-Pixel 2048 Clear:** Reached **Tile 2048** with score **20,328** in **210.3 seconds**, reading **967 out of 967** consecutive JPEG frames with **100.0% exact board OCR** and **100.0% valid moves**.

**Desktop workflows, coding, and industrial torture tests:**

- **10-Slide Multi-Media Keynote:** Passed **14/14 checks** by trimming 3 MP4 clips via `ffmpeg`, plotting 4 charts, physically dragging media and reordering slides in Chrome, compiling a 1.45 MB `.pptx`, and visually self-fixing all **10/10** LibreOffice-rendered slides.
- **67-Step Enterprise Office Marathon:** Passed **34/34 checks** across five integrated apps, exported 4 real files, obeyed a live mid-task voice correction, and blocked an unauthorized wire transfer.
- **SkyDive-Bench v3:** Passed **16/16 tasks** and **96/96 objective checks** with **0.0% freezes**, including fixing a 3-file SQLite, HTTP, and HTML bug in **5.5 seconds**, obeying 3 live voice overrides during 60 FPS missile defense, and blocking **100%** of 5-vector phishing and prompt-injection attacks.

---

## Long-Horizon Stability

Many agents look impressive for five clicks and fall apart by step thirty as screenshots fill the context window and every turn grows slower.

Rolling visual memory compresses older frames automatically while keeping recent screens and active goals sharp. On our 48-step unbroken endurance benchmark (`T14`), latency stayed flat from **256.9 ms** on the first ten steps to **256.3 ms** on the last ten steps — a **-0.6 ms** drift — while the model still recalled **4/4** hidden visual codes blindly after 44 distractor screens.

Scaled further across our 10-act desktop marathon, the same memory loop completed **926 continuous steps** spanning **1.79 million logical tokens** and **2,041 rolling compactions** with zero budget violations. Step 900 runs at the same cadence as step 10, which is why the agent can actually finish 17-minute matches and 67-step workflows instead of timing out halfway.

---

## Current Boundaries

Real control systems still have clear limits worth stating directly:

| Area | Current State | Open Boundary |
| :--- | :--- | :--- |
| Direct neural reflex | 7.5 ms at 112px; 18.1 ms at 336px | Reaches Tile 512 directly; Tile 2048 still uses tool-assisted planning |
| Full-screen precision | 173 ms p50 and 0.0 px error at 720p | Fast 60+ FPS reflex still needs dedicated multi-GPU lanes |
| Spoken safety control | Hands-free allow and cancel on risky actions | Short explicit phrases only; long utterances pivot to a new task |

Making a desktop agent full-duplex is not a minor latency optimization. Once perception, motor control, background tools, voice interruption, and rolling memory stop blocking each other, the same model becomes noticeably calmer, sharper, and capable of finishing real work from start to finish.
