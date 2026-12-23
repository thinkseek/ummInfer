# Why Full-Duplex Changes How Smart a Screen Agent Looks

Open-source code, videos, and raw logs: https://github.com/thinkseek/ummInfer

---

## Background

A few weeks ago, I watched our desktop agent play Command & Conquer at normal speed. One of our tanks got destroyed, and the agent kept clicking the empty patch of dirt where the tank used to be — sixteen times in a row.

My first reaction was that the model was not smart enough. I was wrong.

The model was fine. **A turn-based loop makes any capable model look clumsy in a live world.**

When an agent takes a screenshot, pauses for 1.5 seconds to think, fires a click it cannot take back, and freezes while a tool runs, it is never operating on the present. Making our local agent truly full-duplex changed not only how fast it clicks, but how sharp, calm, and reliable its decisions became.

---

## Latency and Control

Try editing a video timeline or playing an action game on a 1.5-second delay. Your own decisions would immediately look slow and erratic.

That is the hidden trap of slow screen agents: latency degrades intelligence before the cursor even moves. When the screen updates faster than the agent can react, every click lands on an outdated frame.

![Half-Duplex Stalls vs. Full-Duplex Concurrency](diagram_1_before_after_effect.png)

Once we compressed reaction time from **1.7 seconds down to 7.5 ms** on the fast reflex path, and to **173 ms with 0.0 px click error** on full 720p desktop screens, the same models began behaving differently without changing a single weight.

- On live 60 FPS `2048`, reaching Tile 128 fell from three minutes to **1.85 seconds**.
- On our frontier desktop model, cutting reflex latency in half also raised valid move accuracy from **86.6% to 92.7%**.

Speed did not just save wall-clock time. Seeing the present screen removed the visual lag that caused bad clicks in the first place.

---

## Concurrent Action and Cancellation

In a live interface, **canceling a stale action matters more than planning a perfect one**.

Half-duplex agents treat every click and shell command as a blocking transaction. If a build takes five seconds, the cursor freezes; if a target moves mid-flight, the stale click still executes blindly.

We separated control into independent channels — mouse and keyboard actions on one track, slow terminal or build tasks on another — and added three ways to cancel stale work before it causes harm:

1. **New intent overrides old clicks.** Issuing a fresh cursor action drops any older queued click cleanly while leaving background tools untouched.
2. **Reality invalidates stale targets.** If a unit dies or a button disappears before execution, the client cancels the click and reports why instead of dead-clicking.
3. **The model can self-correct mid-turn.** When the screen changes unexpectedly, the agent cancels its own pending action and issues a replacement immediately.

![Four Mechanisms That Lift Agent Quality](diagram_2_duplex_control_loop.png)

The behavioral shift was immediate. In live unpaused strategy matches, dead-click streaks fell from **16 in a row down to near zero**, long freezes dropped by **90%**, and the agent began overlapping base construction with live combat instead of stopping to watch progress bars.

---

## Live Voice and Safety

An agent you cannot interrupt mid-sentence feels stressful to use.

Earlier on, speaking while our agent worked forced an ugly choice: either it ignored you until the current turn ended, or it aborted the entire task and threw away its context. Even worse, when our safety gate paused on a destructive shortcut like `cmd+delete`, saying "allow" out loud triggered voice interruption and left the confirmation card frozen on screen.

Fixing that loop made daily use noticeably calmer:

- **Mid-task steering** lets you redirect the agent while it is still thinking without wiping visual memory.
- **Explicit voice stops** halt execution in under **150 ms**.
- **Spoken safety approval** lets you say "allow" or "cancel" out loud to release or block a held shortcut hands-free, while any unrelated sentence cleanly cancels the old card and starts the new request.

---

## Long-Horizon Rhythm

Most desktop agents look impressive for five clicks and quietly fall apart around step thirty.

The reason is rarely that the model forgets the goal. As screenshots accumulate, every turn gets slower and noisier until the agent loses its rhythm.

By compressing older frames automatically while keeping recent screens sharp, visual memory stays constant over time. Across our 48-step endurance run, latency did not drift upward at all, and across a **926-step** marathon, step 900 ran at the same pace as step 10.

---

## Real-World Outcomes

When reaction, cancellation, voice steering, and constant memory work together, the agent stops producing five-second demo clips and starts finishing real work at normal speed.

![What the Same Agent Finishes at 1x Real Time](diagram_3_long_horizon_results.png)

- **Real-time games at 1× speed:** Watching it play *Plants vs. Zombies* made the difference obvious — it clicked sun manually, balanced plants across lanes, saved a Cherry Bomb for the final wave, and won without losing a single lawnmower. Under the same pure-pixel rules, it won an unpaused 17-minute *Command & Conquer* match, cleared *2048* with exact frame-by-frame reading, and wrote, visually debugged, and beat its own 3D WebGL boss.
- **Real desktop work:** It built a 10-slide multimedia Keynote by trimming videos in the terminal, plotting charts, dragging media onto slides in Chrome, and visually inspecting its own rendered slides to fix layout flaws. It also completed a 67-step office close across five apps and passed all **16/16** tasks in our desktop stress suite with zero freezes and zero phishing compromises.

---

## Open Limits

Honest boundaries still remain:

| Area | Current State | Open Limit |
| :--- | :--- | :--- |
| Fast neural reflex | 7.5 ms at low res; 18.1 ms at 336px | Deep multi-step puzzles still benefit from tool-assisted planning |
| Hardware footprint | Runs 100% locally with zero cloud limits | Sustaining 60+ FPS still requires dedicated multi-GPU lanes |
| Spoken safety gate | Hands-free allow and cancel on risky commands | Works on short explicit phrases; longer replies pivot to a new task |

Most of the gap between a fragile demo and a usable desktop colleague is not waiting inside a larger checkpoint. It lives in whether the control loop lets the model see, act, cancel, and listen at the same time.
