# Engineering Field Notes & Launch Kit

Ready-to-publish community posts and field notes for `ummInfer` (`v0.10.0-embodied`), written around the real engineering audit rather than marketing claims.

Assets ready to attach:
- Live-HUD 1080p video reel: [showcase_vizdoom_bench.mp4](../media/showcase_vizdoom_bench.mp4)
- White-background architecture & results card: [duplex_control_diagram.png](duplex_control_diagram.png)
- Native X Article 5:2 cover graphic: [x_article_cover.png](x_article_cover.png) (source: [x_article_cover.html](x_article_cover.html))
- Release page: `https://github.com/thinkseek/ummInfer/releases/tag/v0.10.0-embodied`

Published live on X (`@kailunchen5`):
- Pinned 4-part thread (video + diagram + GitHub + Article card): `https://x.com/kailunchen5/status/2136847245366738947`
- Native X Article (*I Caught a Fake 3.46x Speedup in My Own VLM Benchmark*): `https://x.com/kailunchen5/status/2136869756053708868`

---

## X (Twitter) Thread

### Post 1 (Attach `showcase_vizdoom_bench.mp4`)

I audited my own real-time VLM benchmark this week and caught four embarrassing bugs:

1. My "blocking" baseline secretly got a 5,000-token desktop prompt, creating a fake 3.46x latency win.
2. My "full-duplex" client was actually synchronous (0 preemptions across 56 runs).
3. It listened for the wrong WebSocket cancel event name.
4. Running ViZDoom over SSH added 200-393 ms of network RTT on top of 50 ms GPU compute.

So we fixed the C++20 control plane, built a real concurrent 35 Hz harness, moved to 0.2 ms loopback, and re-ran 315 episodes across all 7 unmodified ViZDoom scenarios with No-Op, Random, and Naive baselines.

Here is what actually held up, and what surprised us.

### Post 2 (Attach `duplex_control_diagram.png`)

Once the prompt confounder was gone (exact same `skill_profile="embodied"` prompt and 99.8-100% parse rate across arms), real full-duplex concurrency still won cleanly:

- 4x H20 (DeepSeek-V4.1): Full-duplex (112 ms, 2,357 server preemptions, 330 world invalidations) beat turn-based blocking on 6/6 dynamic maps.
- Total kills across 35 episodes jumped from 86 to 129 (+50%, 2.3x Naive).
- `health_gathering` hit 5/5 perfect 1,050/1,050 survival (vs 731 blocking and 284 No-Op).
- 1x H20 (Inkling-2-Mini, 33.1 GiB) beat blocking on 5/6 dynamic maps (2.6x kills on `defend_the_center`).

### Post 3

The most interesting failure came from our fastest arm (`single_token_action=true`, 1 output token):

- Closed-loop latency dropped to 48-87 ms on 1x H20 and 61 ms on 4x H20.
- On `basic`, 4x H20 jumped from -35.8 to +56.2 (5/5 kills in 1.1 seconds).
- On `health_gathering`, it again hit 5/5 perfect 1,050/1,050 survival with 77-100 HP left.
- Yet on `take_cover` (dodging fireballs), 61 ms crashed from 426 tics down to 141 tics.

Why? Flipping left and right every 61 ms oscillates in place instead of physically clearing the fireball lane. Faster inference without actuator hysteresis actually makes dodging worse.

### Post 4

Honest open limits we did not hide:

- Zero-shot reactive VLMs still fail unseen 3D maze exploration (`my_way_home` matches walking straight forward).
- Single-GPU `take_cover` (173 tics) still trails periodic strafing (246 tics).
- We added `ActionDwellGuard`, pure-pixel stall invalidation, and a Gymnasium adapter to the SDK (`harness/umminfer_harness.py`), plus opt-in CORS and crash-safe JSONL session persistence.

Everything is Apache-2.0, pure C++/CUDA with zero Python in the serving loop, and every per-turn JSON trace is in the repo:

https://github.com/thinkseek/ummInfer

---

## Hacker News (`Show HN`)

**Title**:
`Show HN: ummInfer – Pure C++/CUDA full-duplex control-plane harness for embodied VLMs`

**Text**:
We built `ummInfer` to move the messy parts of real-time embodied and screen-agent loops out of Python glue code and into a pure C++20/CUDA control plane: O(1) rolling visual KV, single-pass frame+feedback fusion, orthogonal motor/io channels, monotonic `action_epoch` preemption (`computer.action.cancel`), and `status="invalidated"` world-state pivots.

To avoid grading ourselves on self-built sandboxes, we benchmarked 315 live episodes across all 7 unmodified ViZDoom scenarios (5 fixed seeds, real unpaused 35 Hz wall clock on 0.2 ms loopback), anchored against No-Op, Random, and Naive baselines and comparing single-GPU `Inkling-2-Mini` (33.1 GiB) against 4x H20 `DeepSeek-V4.1` (329 GiB).

While auditing our first run we caught four real flaws (a desktop prompt confounder in the blocking arm, a synchronous client loop with zero preemptions, a mismatched cancel event name, and 200+ ms SSH RTT) and re-ran everything cleanly from scratch.

Key findings after removing confounders:
- With identical prompts and 99.8-100% parse rates, full-duplex beats blocking on 6/6 dynamic maps on 4x H20 (129 vs 86 kills, 5/5 perfect 1,050/1,050 `health_gathering`, 425.8 vs 316.6 `take_cover` tics) and 5/6 dynamic maps on 1x H20.
- 1-token reflex (`61 ms` on 4x H20, `48-87 ms` on 1x H20) hits `+56.2` on `basic` (1.1 s average kill) and 5/5 `health_gathering`, but regresses `take_cover` to 141 tics because 61 ms left/right flips chatter in place without actuator dwell hysteresis.
- Zero-shot reactive VLMs still do not solve unseen 3D maze exploration (`my_way_home` ties the Naive baseline).

Repo, per-turn traces, and 5-minute ViZDoom/Gymnasium SDK: https://github.com/thinkseek/ummInfer

---

## Reddit (`r/LocalLLaMA` / `r/MachineLearning`)

**Title**:
`[P] We audited our real-time VLM agent benchmark, caught a fake 3.46x speedup, and re-ran 315 unpaused ViZDoom episodes on 1x H20 vs 4x H20 (pure C++/CUDA control plane)`

**Body**:
Most VLM agent loops pause the environment, wait for a blocking round-trip, and fire stale actions into a moved world. We are building `ummInfer` (Apache-2.0, pure C++/CUDA serving path, zero Python in the inference loop) as a full-duplex control-plane runtime for embodied and screen agents.

Earlier this week, an external critique forced us to stop showing self-built sandboxes and test on an unmodified public benchmark (all 7 official ViZDoom scenarios) with transparent single-GPU vs multi-GPU numbers.

When we inspected our first ViZDoom trajectories turn-by-turn, we caught four bugs in our own harness:
1. Turning off `async_tools` fell back to a 5,000-token desktop prompt + tool schemas, inflating the blocking baseline on 1x H20 from 317 ms to 1,421 ms.
2. The client loop was still synchronous (`preemptions=0`).
3. The SDK listened for `computer.action.cancelled` instead of `computer.action.cancel`.
4. Running ViZDoom over SSH added 200-393 ms RTT on top of 50 ms GPU compute.

After fixing the C++ gateway (`skill_profile="embodied"` + custom `computer_use.instructions`), rewriting `harness/umminfer_harness.py` into a real concurrent 35 Hz client, and running all 315 episodes locally at 0.2 ms loopback across 5 seeds with No-Op/Random/Naive baselines:

- **1x H20 Inkling-2-Mini (33.1 GiB)**: Full-duplex beats blocking on 5/6 dynamic maps (`defend_the_center` 2.6 vs 1.0 kills, `health_gathering` 558.8 vs 437.6, `basic` 60% vs 20% kills) with 694 real server preemptions and 166 invalidations. 1-token reflex reaches `48-87 ms` closed-loop.
- **4x H20 DeepSeek-V4.1 (329 GiB)**: Full-duplex beats blocking on 6/6 dynamic maps (`129` vs `86` total kills, `21.6` vs `13.0` on `defend_the_line`, `5/5` perfect `1,050/1,050` on `health_gathering`, `425.8` vs `316.6` on `take_cover`) with 2,357 preemptions and 330 invalidations. 1-token reflex hits `61 ms` closed-loop and `+56.2` on `basic` (1.1 s kill), while exposing a real control-theory failure: 61 ms direction reversals chatter in place on `take_cover` (141 tics) without minimum dwell hysteresis.
- **Open limits**: Every zero-shot arm still ties `Naive` on `my_way_home` (3D maze), and single-GPU `take_cover` still trails periodic strafing.

Code, control-plane spec, Gymnasium adapter, and every per-turn JSON trace: https://github.com/thinkseek/ummInfer

---

## 中文工程游记（知乎 / 小红书 / 公众号）

### 标题
**亲手拆穿自己 3.46× 假提速之后：315 局真机 ViZDoom 复盘，以及为什么 61ms 越快反而躲不开火球**

### 正文

做开源具身智能运行时 `ummInfer` 这几天，收到一份很尖锐的外部评审：说我们之前的演示全在自建沙盒里跑、缺乏公开第三方基准，单卡和四卡的真实边界没摊在台面上。

被骂醒之后，我们砍掉了仓库首页所有花哨的自建玩具场景，把整个项目收口到一件事：**纯 C++/CUDA 全双工实时控制面与具身 Harness**，然后直接拉出未修改的官方 `ViZDoom` 七个学术场景做真机实测。

第一轮跑完，纸面数据很好看：单卡全双工比阻塞快了 `3.46×`。但当我强迫自己一行行翻原始逐轮轨迹 JSON 时，冷汗下来了——亲手抓出自己实验里的四个硬伤：

1. **提示词混淆**：关闭 `async_tools` 时，C++ 网关悄悄回落到了 5,000 token 的 macOS 桌面提示词，把单卡阻塞延迟人为拉高到了 `1,421 ms`，所谓 `3.46×` 提速几乎全是假象。
2. **伪全双工**：客户端循环其实在同步 `await`，56 局下来服务端抢占次数全是 `0`，连取消事件名都写错了一个词尾。
3. **跨网 RTT 污染**：服务端 GPU 只要 `50 ms`，结果我们在 Mac 上隔着 `300 ms` 的 SSH 隧道跑仿真，模型大部分时间都在等网络包。
4. **没跑傻瓜基线**：补跑 `No-Op` 才发现，`health_gathering` 拿 `284` 分就是原地站着不动酸死的下界，`my_way_home` 种子 101 拿满分就是闭眼直走 6 步。

于是全部推倒重做：给 C++ 网关加上干净的 `skill_profile="embodied"`，把 SDK 重写成真正的 35 Hz 墙钟并发循环，把 ViZDoom 搬进 H20 容器做 `0.2 ms` 本机回环，加上 `No-Op` / `Random` / `Naive` 三条对照基线，5 个固定种子重跑了整整 **315 局**。

去掉一切水分后，真机数据反而讲出了更有意思的工程事实：

- **同提示词、零混淆下，全双工控制面依然完胜**：四卡 `DeepSeek-V4.1` 全双工（`112 ms`，触发 `2,357` 次真实抢占和 `330` 次掉血/击杀世界失效）在 `6/6` 个动态场景全部击败阻塞基线，总击杀从 `86` 升到 `129`（`+50%`），酸液寻药 `5/5` 全部拿满 `1,050` 满分，躲火球存活时间提升 `34.5%`；单卡 `Inkling-2-Mini`（`33.1 GiB`）同样在 `5/6` 个动态场景击败阻塞，360° 防守击杀翻了 `2.6` 倍。
- **反直觉的 61 ms 陷阱**：开启单 token 反射后，单卡闭环压到 `48–87 ms`，四卡压到 `61 ms`。在 `basic` 里四卡 `1.1 秒` 稳定秒杀（`+56.2` 分，碾压所有模式）；但在躲火球 `take_cover` 里，`61 ms` 反而从 `426` 帧暴跌到 `141` 帧。翻轨迹才明白：**每 61 毫秒左右切一次向，人物根本没走出火球轨道，只是在原地高频抖动。** 没有最小动作保持迟滞（Hysteresis），单纯卷推理速度反而会变差。
- **坦诚的短板**：零样本反应式模型在 3D 迷宫 `my_way_home` 上依然解不开（和直走基线打平），单卡躲火球也还没打过简单的定时左右横跳。

我们把最小动作保持滤波器、纯像素撞墙停滞检测、Gymnasium 适配器，以及这 315 局每一轮的原始 JSON 轨迹全部开源在仓库里。欢迎来挑刺、复现、提 PR：

`https://github.com/thinkseek/ummInfer`
