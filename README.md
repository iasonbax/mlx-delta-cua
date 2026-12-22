# mlx-delta-cua

**Pure harness engineering: local macOS computer use that streams only the changed screen regions as vision tokens into unmodified, off-the-shelf VLMs (MLX + ScreenCaptureKit). 2.6×–4.1× faster per step than a full-screenshot loop with the same prompt.**

| Speedup vs. same-prompt screenshot (`720p`) | vs. ReAct with thinking (`720p`) | vs. Full screenshot (`1440p`) | Model Changes | Vision Tokens / Step | Stack |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2.6× – 4.1×** | 6.2× – 10.7× | 11.9× – 18.7× | **None (stock VLM)** | **81 – 228** *(vs. 880 / 3,600)* | SwiftUI · ScreenCaptureKit · MLX |

*Single UI steps, `Qwen3.5-4B`, medians of 10 trials. The ReAct baseline also uses its own prompt and a thinking phase, so its larger factor is not due to the harness alone.*

> [!WARNING]
> **Research Prototype, Not a Production Desktop Agent:** `mlx-delta-cua` is an architectural experiment testing how far pure harness engineering can push **unmodified, off-the-shelf local VLMs** (`4B`/`9B`). While it is **2.6×–4.1× faster per step** than a full-screenshot loop with the same prompt on reactive UI events (popups, gliding dialogs, simple single-app flows), **it is not reliable for complex, real-world multi-step desktop tasks** (multi-page web forms like `check24.com`, chained multi-app workflows like *Calculator → Apple Notes*, or open-ended error recovery). Without dedicated streaming post-training, small stock VLMs frequently lose global context across cropped deltas and make planning mistakes. See [Limits](#limits-where-zero-shot-streaming-works-vs-where-post-training-is-required) below for measured failure cases.

---

## Abstract

Traditional computer-use agents run a slow screenshot-ReAct loop: capture the full screen, re-encode every pixel, reason in text, emit a tool call, and click. OpenAI's [Skydive](https://openai.com/index/meet-skydive/) (14 December 2026) moved away from that loop: it streams the desktop to the model as a live video feed and reports 17× (Default tier) to 26× (Fastest tier) faster response times than its previous computer use with the same model. That raises an obvious question: **how much of that speedup requires a custom-trained model, and how much is purely a harness problem?**

**`mlx-delta-cua`** tests that directly on Apple Silicon **without modifying or fine-tuning a single model weight**. Using an unmodified, off-the-shelf VLM (stock `Qwen3.5` checkpoints via MLX; measured with 4B and 9B), our harness diffs macOS `ScreenCaptureKit` frames against a cached Overview I-frame on the model's `32 × 32` token grid, encodes only localized delta crops on-device (native `1:1` for standalone UI regions, `1.5×` sub-token upscaled for compact windows), and injects the resulting vision tokens straight into `inputs_embeds` on top of a cached `sys_mark` hybrid `8× KVCache + 24× GatedDeltaNet` prefix (accelerated by lossless hybrid speculative decoding and native `bbox_2d`-first JSON grounding).

> **What needs a local open-weight model, and what does not:** The core idea, sending only the changed screen region instead of a full screenshot, also works through public vision APIs (OpenAI, Anthropic, Gemini), which price images by size; prompt caching keeps a system prompt warm there as well. What no public HTTP API exposes is **(1)** direct `vision_tower → inputs_embeds` injection with exact `3D mRoPE` coordinates, **(2)** ownership of the live `8× KVCache + 24× GatedDeltaNet` layer states (`checkpoint()` / `rewind()` to keep the system prompt hot and isolate each visual frame), and **(3)** `SpeculativeCacheTransaction` rollback across hybrid SSM layers. These hooks save latency and keep stale frames out of the context; they are not required for delta crops as such.

---

## Live Demo

Real-time **1080p 60 fps** recording on a live macOS desktop (**unmodified `Qwen3.5-9B-MLX-4bit`**, identical prompt, identical zero-think setting, deterministic `--seed 20261216`) cutting cleanly between **Delta Stream** and **Classic ReAct** across 17 gliding macOS security, privacy, and update dialogs (shuffled left/right buttons, dark-pattern blue traps, `7.0 s` expiry):

https://github.com/user-attachments/assets/6d776c2a-7d19-447c-8c79-dbe419ef626d

*(Video file: [assets/live_demo.mp4](assets/live_demo.mp4).)*


![Live 60s Gliding macOS Dialog Benchmark: Delta Stream vs. Classic ReAct](assets/dialog_benchmark_results.png)

| 60s Live Gliding Dialog Benchmark (`Qwen3.5-9B`, Seed `20261216`) | **Delta Stream** | **Classic ReAct** | Delta Advantage |
|---|---:|---:|---:|
| **Safe Dialogs Handled** *(out of 17)* | **15 / 17** *(88.2%)* | **1 / 17** *(5.9%)* | **15× more solved** |
| **Semantic Accuracy** *(vs. 50% coin flip)* | **15 / 16 (93.8%)** | 1 / 1 *(16 missed)* | one-sided binomial `p = 0.00026` |
| **Mean Step Time** *(35 vs. 12 steps in 60s)* | **1.50 s** *(ViT `147 ms`)* | **4.51 s** *(ViT `685 ms`)* | **3.0× faster** (`4.7×` ViT) |
| **Avg Vision Tokens / Step** | **139** | **576** | **4.1× fewer tokens** |

> [!NOTE]
> **How to read this run.** One 60 s run per arm, same seed and dialog schedule. The prompt names the safe button labels (*Block/Deny/Reject/Cancel/Go Back*, *Install/Enable/Confirm*), so the task tests reading and reacting before the `7.0 s` expiry rather than open-ended judgement; 15 of ReAct's 16 misses are expiries. The per-step comparison favours Delta in two ways: Classic ReAct re-prefills its system prompt every step (no prompt cache), and its clock includes resizing the `2560×1440` frame, while Delta's clock starts after the diff and crop. Without these two handicaps the gap per step would be smaller (estimated about 2.4× instead of 3.0×, and about 3.9× instead of 4.7× for the ViT).

> **Deep Technical Article:** How the harness gets its speed-ups on an **unmodified stock VLM**, covering the Vision Token Encoder (`O(N²)` ViT scaling), Full-Desktop `32×32` Token Rastering, Keyframe I-Frame/P-Frame Diffing, Direct `inputs_embeds` + 3D mRoPE, Hybrid `KVCache` + `GatedDeltaNet` State Management, Grounding Ablations, and the Live 60s Dialog Trajectory → **[ARCHITECTURE.md](ARCHITECTURE.md)**

---

## Results

Measured on **Apple M4 Pro (48 GB)**, `mlx-community/Qwen3.5-4B-MLX-4bit`, `2560 × 1440` display, median over 10 randomized trials per task.

![Latency Breakdown](assets/latency_breakdown.png)

> **How to read this chart:** Each bar splits total reaction latency into **Vision Encoding** (ViT), **LLM Prefill** (injecting image + prompt tokens into the 32-layer model), and **Decode** (generating the action). **A1** keeps an open persistent session (`overview` keyframe + localized delta crops), **A2** encodes the delta crop directly, while **B-Fast / B-ReAct / B-Full** re-send full screenshots every step.
>
> **Controlled vs. live end-to-end:** Single localized UI steps are **2.6×–4.1×** faster than `B-Fast` (same zero-think prompt, full `1280×704` screenshot) and 6.2×–10.7× faster than `B-ReAct`, which additionally thinks and uses its own prompt. In a live multi-step macOS workflow (launching Apple Notes and writing a multi-line list with `Qwen3.5-9B-MLX-4bit`), opening a new window requires an initial Overview keyframe before Delta turns kick in; that run took `14.0 s` versus `44.1 s` for ReAct with thinking (~3.2×).

### Benchmark Summary

| Agent | Mode | Dialog Close *(Blind 0/10)* | OK Button *(Blind 7/10)* | Tokens *(Vis / Out)* | Speedup vs. B-Fast | Speedup vs. ReAct |
|---|---|---:|---:|---:|---:|---:|
| **A1 Delta-Stream** | Open session (`overview` + native delta turns, `win=6`) | **9/10 · 955 ms** | **6/10 · 633 ms** | 81–228 / 16–19 | **2.6× – 3.9×** | 6.2× – 10.2× |
| **A2 Delta-Direct** | Native delta crop (zero cross-turn bias) | **10/10 · 860 ms** | **8/10 · 604 ms** | 81–228 / 16–19 | **2.9× – 4.1×** | 6.9× – 10.7× |
| **B-Fast** | Fresh `1280×704` screenshot, zero-think | 10/10 · 2,507 ms | 8/10 · 2,472 ms | 880 / 17–19 | 1.0× | 2.4× – 2.6× |
| **B-ReAct** | Fresh `1280×704` screenshot, own ReAct prompt, `<think>` + JSON* | 6/10 · 5,924 ms | 9/10 · 6,480 ms | 880 / 236–257 | 0.4× | 1.0× |
| **B-Full** | Fresh `2560×1440` screenshot, zero-think** | 10/10 · 11,344 ms | 10/10 · 11,293 ms | 3,600 / 19 | 0.2× | 0.5× |

*\*`B-ReAct` is capped at 320 output tokens (`236` / `257` median output tokens across dialog / button); 3 dialog trials and 1 button trial hit the cap.*
*\*\*`B-Full` was measured in a separate run; only its summary (hits, medians) was saved, not the per-trial data.*

*On the OK-button task the A1 open session (6/10) is below a blind click on the screen centre (7/10); only A2 (8/10) beats it.*

### Why It Scales

![Vision Tokens vs. Encoder Latency](assets/vision_tokens_scaling.png)

> **Why vision tokens matter:** Qwen3.5's Vision Tower maps each `32 × 32 px` region (`16 px` patches merged `2 × 2`) to **1 vision token**, and its attention cost grows faster than linearly with the token count. Cropping a changed UI region from a full `2560 × 1440` screenshot (`3,600` tokens) to a `288 × 288` delta (`81` tokens) cuts vision tokens by **44×** and encoder time by **64×** (`5,475 ms → 86 ms`, button task, 4B), while keeping native `1:1` pixel detail. Against the `1280 × 704` screenshot used by B-Fast (`880` tokens) the same crop saves **10.9×** tokens and **8.2×** encoder time (`702 ms → 86 ms`); in this range fixed overheads dominate. The encoder itself is unchanged; it simply receives a smaller image.

### Ablation: Making Token Streaming Accurate

![Ablation Study](assets/accuracy_ablation.png)

> **Why naive streaming fails:** Injecting raw cropped tiles into a single endless user turn breaks Qwen3.5's grounding pretraining (`0/10` on the dialog task). The design decisions below recover accuracy on that task (**`0/10 → 9/10`** in an open session, **`10/10`** direct):

| Design Decision | Failure Without It | Measured Impact (`dialog`) |
|---|---|---|
| **Native turn boundaries** (`<\|im_start\|>user\n<\|vision_start\|>`) | Multi-image endless user turn collapses Y coordinates | **0/10 → 4/10** (8/10 together with rewind) |
| **No prefix tags before `<\|vision_start\|>`** | `[t=… x=… y=…]` headers shift boxes by 50–150 units | Eliminates coordinate drift |
| **Overview-only keyframe (`576` vis tok)** | 144 static tiles (`~6,200` tokens) flood GatedDeltaNet layers | 11× smaller initial state |
| **Clean rewind + rolling window (`6` turns)** | 4B copies prior boxes (`4/10`); SSM state drifts after turn 8 | **4/10 → 9/10** |
| **Native `bbox_2d`-first JSON + `sys_mark` isolation + `1.5×` compact-window crop** | Stale Overview in KV cache pulls Delta clicks; a custom DSL output format drifts | Improves click precision (the pixel-error runs were not saved, so no figure is given) |
| **32×32 tile-cluster multi-delta capture** | Single-union box bloats 3.6% change to 45.5% (spinner/scrollbar) | Up to 3 parallel clusters in 1 GPU encode |

---

## Limits: Where Zero-Shot Streaming Works vs. Where Post-Training Is Required

Testing across four real workload tiers on **Apple M4 Pro (48 GB)** reveals a sharp empirical boundary for un-finetuned stock VLMs:

| Workload Tier | Multi-Delta Stream (Zero-Think) | Classic ReAct (`720p`) | Takeaway |
|---|---|---|---|
| **1. Reactive UI widget** *(Dialog / Button, `4B`)* | **Dialog 9–10/10, button 6–8/10 · 0.60–0.95 s** | 6–9/10 · 5.9–6.5 s *(`<think>`)* | **2.6×–4.1× faster** than the same-prompt screenshot loop (6.2×–10.7× vs. ReAct) |
| **2. Gliding semantic dialogs** *(60s live, `9B`)* | **15/17 Safe · 1.50 s/step** | 1/17 Safe · 4.51 s/step *(zero-think)* | **15× more solved** in one run per arm (one-sided `p = 0.00026`) |
| **3. Simple single-app flow** *(Notes list, `9B`)* | **5 steps · 14.0 s** *(zero-think)* | 6 steps · 44.1 s *(`<think>`)* | **3.15× faster**, but with thinking only on the ReAct side; final note contents not compared |
| **4. Chained multi-app / complex web** *(Calculator → Notes; `check24.com` ZIP `21033`, `9B`)* | **Fails / loops** *(39.1 s on `check24.com`, missed ZIP; earlier harness version)* | **Gets past the ZIP step on `check24.com`** *(15 steps, 2:52 min w/ `<think>`, no DONE logged)*; also struggles on Calculator → Notes | **Not usable for real complex tasks yet** *(needs streaming post-training & stronger models)* |

![Live Boundary Test: Multi-Delta Stream vs. Classic ReAct on check24.com](assets/check24_comparison.png)

> **Honest takeaway for real tasks:** Unmodified `4B`/`9B` VLMs are **not strong enough for practical end-to-end desktop automation**. On `check24.com`, our parallel `tile_delta_clusters` capture cleanly isolated **both** `#1` (the red *"Please enter ZIP code"* validation flash on the left) **and** `#2` (the clicked *"Vergleichen"* button on the right) in **207 vision tokens (`262 ms` encode)**. Yet stock `Qwen3.5-9B` without `<think>` failed to plan across fragmented multi-crop deltas, whereas Classic ReAct (matching single-image + `<think>` pretraining) typed the ZIP `21033` and continued through the form in 15 steps. Likewise, on chained two-app tasks (*compute `8 + 5` in Calculator and write the result into a new Apple Note*), both modes on `9B` frequently looped on buttons or failed the handoff into Notes. Turning raw harness speed into dependable real-world task execution requires **dedicated post-training / RL on streaming vision-token trajectories** (and larger reasoning backbones), not just capture engineering.

---

## Try It Yourself

**Requirements:** macOS on Apple Silicon, Xcode Command Line Tools (`swiftc`), Python environment in `env/` (`mlx`, `mlx-vlm`).

### 1. Native macOS App (`VisionHarness.app` + `VisionArena.app`)

```bash
app/build.sh
open app/VisionHarness.app
```

| Control / Safety | Behavior |
|---|---|
| **Permissions** | Grant *Screen Recording* and *Accessibility* once to `VisionHarness` (direct buttons in-app) |
| **Model Download** | Select a model and click **Download / Laden** directly in-app (saved in `~/.cache/huggingface/hub/`) |
| **Menu Bar Overlay** | Pure macOS Menu Bar utility (`eye.circle`): left-click toggles the floating Spotlight-style overlay (auto-hides during runs, excluded from `ScreenCaptureKit`), right-click to toggle the Arena, stop, or quit |
| **Native Semantic Dialog Arena** | Built natively into `VisionHarness.app` via `VisionArena.app` (click the shield icon in the overlay or right-click Menu Bar → *Dialog Arena*); it spawns gliding macOS security, privacy, and update dialogs with shuffled left/right buttons, dark-pattern blue traps, and a `7.0 s` countdown over your real desktop |
| **Local Control API** | Exposes a lightweight Unix-domain JSON-line API on `/tmp/vision-harness-api.sock` (`status`, `run`, `stop`, `arena`) so external scripts or benchmarks can drive the app's native engine directly |
| **Logs & Frames** | Saved per run under gitignored `logs/runs/<time>_<mode>/` with annotated Delta/Overview frames |
| **Kill-Switch** | Move mouse to top-left corner `(0, 0)` **or** press `Esc` twice **or** press `⌘.` / Menu Bar Stop |

### 2. Compatible Models (Checked Before Download)

Select any cached MLX model or enter a Hugging Face repo ID in-app (or via `--model`). [agent/model_compat.py](agent/model_compat.py) inspects `config.json` (~4 KB) upfront and blocks incompatible or oversized models.

| Model | Est. RAM (4-bit) | Status | Notes |
|---|---:|:---:|---|
| `mlx-community/Qwen3.5-4B-MLX-4bit` | ~3.1 GB | Supported | Fastest reaction loop (~600–950 ms) |
| `mlx-community/Qwen3.5-9B-MLX-4bit` | ~6.0 GB | Supported | Stronger multi-step planning |
| `mlx-community/Qwen3.5-27B-MLX-4bit` | ~16.0 GB | Allowed, untested | Passes the config check; not benchmarked |
| `Qwen4` / `Qwen4-MoE` (e.g. 32B 4-bit) | ~19.0 GB | Allowed, untested | Shares `Qwen3_5Model` vision + 3D mRoPE; not benchmarked |
| Text-only LLMs / DeepStack `Qwen3-VL` / Gemma / Pixtral | n/a | Blocked | Caught pre-download with clear diagnostic |

---

## Repository Structure

| Path | Description |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Technical deep-dive article (ViT `O(N²)`, `32×32` desktop raster, 3D mRoPE, hybrid caches, speculative decoding, Mermaid diagrams) |
| [app/](app/) | Modular macOS Menu Bar app (`Sources/Bridge/`, `Sources/UI/` + local control API, and `Sources/Arena/DialogArena.swift` + `VisionArena.swift`) |
| [agent/](agent/) | Modular MLX core (`session.py`, `speculative.py`, `screen_tokens.py`, `delta_tracker.py`, `frame_logger.py`, `model_compat.py`, `harness_worker.py`, `live_agent.py`) |
| [assets/](assets/) | `300 DPI` Matplotlib benchmark figures, real-desktop `32×32` token-grid captures, and the `1080p 60 fps` live demo video |
