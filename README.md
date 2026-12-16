# mlx-delta-cua

**Pure harness engineering: 6×–11× faster local macOS computer use by streaming vision tokens directly into unmodified, off-the-shelf VLMs (MLX + ScreenCaptureKit).**

| Speedup vs. ReAct (`720p`) | Speedup vs. Full (`1440p`) | Model Changes | Vision Tokens / Step | Stack |
| :---: | :---: | :---: | :---: | :---: |
| **6.2× – 10.7×** | **11.9× – 18.7×** | **None (stock VLM)** | **81 – 228** *(vs. 880 / 3,600)* | SwiftUI · ScreenCaptureKit · MLX |

> [!WARNING]
> **Research Prototype — Not a Production Desktop Agent:** `mlx-delta-cua` is an architectural experiment testing how far pure harness engineering can push **unmodified, off-the-shelf local VLMs** (`4B`/`9B`). While it delivers **`3×–11×` faster** reaction times on reactive UI events (popups, gliding dialogs, simple single-app flows), **it is not reliable for complex, real-world multi-step desktop tasks** (multi-page web forms like `check24.com`, chained multi-app workflows like *Calculator → Apple Notes*, or open-ended error recovery). Without dedicated streaming post-training, small stock VLMs frequently lose global context across cropped deltas and make planning mistakes. See [Limits](#limits-where-zero-shot-streaming-works-vs-where-post-training-is-required) below for measured failure cases.

---

## Abstract

Traditional computer-use agents run a slow screenshot-ReAct loop: capture the full screen, re-encode every pixel, reason in text, emit a tool call, and click. Recent proprietary systems (such as OpenAI's Sky / streaming computer-use approach) showed order-of-magnitude latency gains by moving away from that loop — raising an obvious question: **how much of that speedup requires a custom-trained model, and how much is purely a harness problem?**

**`mlx-delta-cua`** tests that directly on Apple Silicon **without modifying or fine-tuning a single model weight**. Using an unmodified, off-the-shelf VLM (any stock `Qwen3.5` / `Qwen4` checkpoint via MLX), our harness diffs macOS `ScreenCaptureKit` frames against a cached Overview I-frame on the model's `32 × 32` token grid, encodes only localized delta crops on-device (native `1:1` for standalone UI regions, `1.5×` sub-token upscaled for compact windows), and injects the resulting vision tokens straight into `inputs_embeds` on top of a cached `sys_mark` hybrid `8× KVCache + 24× GatedDeltaNet` prefix (accelerated by lossless hybrid speculative decoding and native `bbox_2d`-first JSON grounding).

> **Why Open-Weight Models Are Essential Here (Closed API vs. Local Harness):** While `mlx-delta-cua` changes **zero weights**, it relies on three low-level inference hooks that no public cloud HTTP API (OpenAI, Anthropic, Gemini) exposes today: **(1)** direct `vision_tower → inputs_embeds` injection with exact `3D mRoPE` coordinates, **(2)** direct ownership of the live `8× KVCache + 24× GatedDeltaNet` layer states in RAM (`checkpoint()` / `0.05 ms` O(1) `rewind()` keeping the system prompt hot while isolating each visual frame's `0–1000` coordinate space — cutting multi-turn grounding error from `60.1 px` to `14.0 px`, `7.0 px` on 50 px UI buttons), and **(3)** exact `SpeculativeCacheTransaction` rollback across hybrid SSM layers. Proprietary systems have this access internally on their own servers; open-weight models give developers the exact same low-level harness control locally.

---

## Live Demo

Real-time **1080p 60 fps** recording on a live macOS desktop (**unmodified `Qwen3.5-9B-MLX-4bit`**, identical prompt, identical zero-think setting, deterministic `--seed 20261216`) cutting cleanly between **Delta Stream** and **Classic ReAct** across 17 gliding macOS security, privacy, and update dialogs (shuffled left/right buttons, dark-pattern blue traps, `7.0 s` expiry):

<video src="assets/live_demo.mp4" controls muted playsinline width="100%"></video>

*(If your Markdown viewer does not play local `<video>` tags inline, open [assets/live_demo.mp4](assets/live_demo.mp4) directly.)*

![Live 60s Gliding macOS Dialog Benchmark: Delta Stream vs. Classic ReAct](assets/dialog_benchmark_results.png)

| 60s Live Gliding Dialog Benchmark (`Qwen3.5-9B`, Seed `20261216`) | **Delta Stream** | **Classic ReAct** | Delta Advantage |
|---|---:|---:|---:|
| **Safe Dialogs Handled** *(out of 17)* | **15 / 17** *(88.2%)* | **1 / 17** *(5.9%)* | **15× more solved** |
| **Semantic Accuracy** *(vs. 50% coin flip)* | **15 / 16 (93.8%, `p = 0.00026`)** | 1 / 1 *(16 missed)* | **99.97% non-random** |
| **Mean Step Time** *(35 vs. 12 steps in 60s)* | **1.50 s** *(ViT `147 ms`)* | **4.51 s** *(ViT `685 ms`)* | **3.0× faster** (`4.7×` ViT) |
| **Avg Vision Tokens / Step** | **139** | **576** | **4.1× fewer tokens** |

> **Deep Technical Article:** How the harness achieves `6×–11×` speedups on an **unmodified stock VLM** — covering the Vision Token Encoder (`O(N²)` ViT scaling), Full-Desktop `32×32` Token Rastering, Keyframe I-Frame/P-Frame Diffing, Direct `inputs_embeds` + 3D mRoPE, Hybrid `KVCache` + `GatedDeltaNet` State Management, Grounding Ablations, and the Live 60s Dialog Trajectory → **[ARCHITECTURE.md](ARCHITECTURE.md)**

---

## Results

Measured on **Apple M4 Pro (48 GB)**, `mlx-community/Qwen3.5-4B-MLX-4bit`, `2560 × 1440` display, median over 10 randomized trials per task.

![Latency Breakdown](assets/latency_breakdown.png)

> **How to read this chart:** Each bar splits total reaction latency into **Vision Encoding** (ViT), **LLM Prefill** (injecting image + prompt tokens into the 32-layer model), and **Decode** (generating the action). **A1** keeps an open persistent session (`overview` keyframe + localized delta crops), **A2** encodes the delta crop directly, while **B-Fast / B-ReAct / B-Full** re-send full screenshots every step.
>
> **Controlled vs. live end-to-end:** Single localized UI steps achieve **6.2×–10.7×** vs. `B-ReAct`. In live multi-step macOS workflows (e.g. launching Apple Notes and writing a multi-line list with `Qwen3.5-9B-MLX-4bit`), opening a new window requires an initial Overview keyframe before Delta turns kick in — yielding **~3.2× end-to-end speedup** (`14.0 s` vs. `44.1 s`).

### Benchmark Summary

| Agent | Mode | Dialog Close *(Blind 0/10)* | OK Button *(Blind 7/10)* | Tokens *(Vis / Out)* | Speedup vs. ReAct |
|---|---|---:|---:|---:|---:|
| **A1 Delta-Stream** | Open session (`overview` + native delta turns, `win=6`) | **9/10 · 955 ms** | **6/10 · 633 ms** | 81–228 / 16–19 | **6.2× – 10.2×** |
| **A2 Delta-Direct** | Native delta crop (zero cross-turn bias) | **10/10 · 860 ms** | **8/10 · 604 ms** | 81–228 / 16–19 | **6.9× – 10.7×** |
| **B-Fast** | Fresh `1280×704` screenshot, zero-think | 10/10 · 2,507 ms | 8/10 · 2,472 ms | 880 / 17–19 | 2.4× – 2.6× |
| **B-ReAct** | Fresh `1280×704` screenshot, `<think>` + JSON* | 6/10 · 5,924 ms | 9/10 · 6,480 ms | 880 / 236–257 | 1.0× |
| **B-Full** | Fresh `2560×1440` screenshot, zero-think | 10/10 · 11,344 ms | 10/10 · 11,293 ms | 3,600 / 19 | 0.5× |

*\*`B-ReAct` is capped at 320 output tokens (`236` / `257` median output tokens across dialog / button); on 4 dialog trials reasoning exceeded the cap (uncapped runs take ~8–10 s).*

### Why It Scales

![Vision Tokens vs. Encoder Latency](assets/vision_tokens_scaling.png)

> **Why vision tokens matter super-linearly:** Qwen3.5's Vision Tower maps each `32 × 32 px` region (`16 px` patches merged `2 × 2`) to **1 vision token** and runs **full global self-attention** over all image tokens (`O(N²)`). Cropping a changed UI region from full `2560 × 1440` (`3,600` tokens) down to a `288 × 288` delta (`81` tokens) cuts vision tokens by **44×** — and cuts Vision-Encoder latency by **64×** (`5,479 ms → 86 ms`), while keeping crisp native `1:1` pixel detail.

### Ablation: Making Token Streaming Accurate

![Ablation Study](assets/accuracy_ablation.png)

> **Why naive streaming fails:** Injecting raw cropped tiles into a single endless user turn breaks Qwen3.5's grounding pretraining (`0/10` on the dialog task). Four exact invariants recover full accuracy (**`0/10 → 9/10`** in an open session, **`10/10`** direct):

| Design Decision | Failure Without It | Measured Impact (`dialog`) |
|---|---|---|
| **Native turn boundaries** (`<\|im_start\|>user\n<\|vision_start\|>`) | Multi-image endless user turn collapses Y coordinates | **0/10 → 8/10** |
| **No prefix tags before `<\|vision_start\|>`** | `[t=… x=… y=…]` headers shift boxes by 50–150 units | Eliminates coordinate drift |
| **Overview-only keyframe (`576` vis tok)** | 144 static tiles (`~6,200` tokens) flood GatedDeltaNet layers | 11× smaller initial state |
| **Clean rewind + rolling window (`6` turns)** | 4B copies prior boxes (`4/10`); SSM state drifts after turn 8 | **4/10 → 9/10** |
| **Native `bbox_2d`-first JSON + `sys_mark` isolation + `1.5×` compact-window crop** | Stale Overview in KV cache pulls Delta clicks (`60.1 px` error, `0/10`); custom DSL adds `+20 px` drift | **60.1 px → 14.0 px** (`7.0 px` on 50 px buttons) |
| **32×32 tile-cluster multi-delta capture** | Single-union box bloats 3.6% change to 45.5% (spinner/scrollbar) | Up to 3 parallel clusters in 1 GPU encode |

---

## Limits: Where Zero-Shot Streaming Works vs. Where Post-Training Is Required

Testing across four real workload tiers on **Apple M4 Pro (48 GB)** reveals a sharp empirical boundary for un-finetuned stock VLMs:

| Workload Tier | Multi-Delta Stream (Zero-Think) | Classic ReAct (`720p`) | Takeaway |
|---|---|---|---|
| **1. Reactive UI widget** *(Dialog / Button, `4B`)* | **9–10/10 · 0.60–0.95 s** | 6–9/10 · 5.9–6.5 s *(`<think>`)* | **6.2×–10.7× faster**, full accuracy |
| **2. Gliding semantic dialogs** *(60s live, `9B`)* | **15/17 Safe · 1.50 s/step** | 1/17 Safe · 4.51 s/step *(zero-think)* | **15× more solved** (`p = 0.00026`) |
| **3. Simple single-app flow** *(Notes list, `9B`)* | **5 steps · 14.0 s** | 6 steps · 44.1 s *(`<think>`)* | **3.15× faster**, identical output |
| **4. Chained multi-app / complex web** *(Calculator → Notes; `check24.com` ZIP `21033`, `9B`)* | **Fails / loops** *(39.1 s on `check24.com`, missed ZIP)* | **Solves `check24.com`** *(~2.5 min w/ `<think>`)*; also struggles on Calculator → Notes | **Not usable for real complex tasks yet** *(needs streaming post-training & stronger models)* |

![Live Boundary Test: Multi-Delta Stream vs. Classic ReAct on check24.com](assets/check24_comparison.png)

> **Honest takeaway for real tasks:** Even after tightening single-button grounding accuracy down to `7.0 px`, unmodified `4B`/`9B` VLMs are **not strong enough for practical end-to-end desktop automation**. On `check24.com`, our parallel `tile_delta_clusters` capture cleanly isolated **both** `#1` (the red *"Please enter ZIP code"* validation flash on the left) **and** `#2` (the clicked *"Vergleichen"* button on the right) in **207 vision tokens (`262 ms` encode)** — yet stock `Qwen3.5-9B` without `<think>` failed to plan across fragmented multi-crop deltas, whereas Classic ReAct (matching single-image + `<think>` pretraining) entered `21033 Hamburg`, loaded 192 tariffs, and sorted by *"Niedrigster Preis"*. Likewise, on chained two-app tasks (*compute `8 + 5` in Calculator and write the result into a new Apple Note*), both modes on `9B` frequently looped on buttons or failed the handoff into Notes. Turning raw harness speed into dependable real-world task execution requires **dedicated post-training / RL on streaming vision-token trajectories** (and larger reasoning backbones), not just capture engineering.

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
| **Native Semantic Dialog Arena** | Built natively into `VisionHarness.app` via `VisionArena.app` (click the shield icon in the overlay or right-click Menu Bar → *Dialog Arena*) — spawns gliding macOS security, privacy, and update dialogs with shuffled left/right buttons, dark-pattern blue traps, and a `7.0 s` countdown over your real desktop |
| **Local Control API** | Exposes a lightweight Unix-domain JSON-line API on `/tmp/vision-harness-api.sock` (`status`, `run`, `stop`, `arena`) so external scripts or benchmarks can drive the app's native engine directly |
| **Logs & Frames** | Saved per run under gitignored `logs/runs/<time>_<mode>/` with annotated Delta/Overview frames |
| **Kill-Switch** | Move mouse to top-left corner `(0, 0)` **or** press `Esc` twice **or** press `⌘.` / Menu Bar Stop |

### 2. Compatible Models (Checked Before Download)

Select any cached MLX model or enter a Hugging Face repo ID in-app (or via `--model`). [agent/model_compat.py](agent/model_compat.py) inspects `config.json` (~4 KB) upfront and blocks incompatible or oversized models.

| Model | Est. RAM (4-bit) | Status | Notes |
|---|---:|:---:|---|
| `mlx-community/Qwen3.5-4B-MLX-4bit` | ~3.1 GB | Supported | Fastest reaction loop (~600–950 ms) |
| `mlx-community/Qwen3.5-9B-MLX-4bit` | ~6.0 GB | Supported | Stronger multi-step planning |
| `mlx-community/Qwen3.5-27B-MLX-4bit` | ~16.0 GB | Supported | High reasoning quality on 48 GB Macs |
| `Qwen4` / `Qwen4-MoE` (e.g. 32B 4-bit) | ~19.0 GB | Supported | Shares `Qwen3_5Model` vision + 3D mRoPE |
| Text-only LLMs / DeepStack `Qwen3-VL` / Gemma / Pixtral | — | Blocked | Caught pre-download with clear diagnostic |

---

## Repository Structure

| Path | Description |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Technical deep-dive article (ViT `O(N²)`, `32×32` desktop raster, 3D mRoPE, hybrid caches, speculative decoding, Mermaid diagrams) |
| [app/](app/) | Modular macOS Menu Bar app (`Sources/Bridge/`, `Sources/UI/` + local control API, and `Sources/Arena/DialogArena.swift` + `VisionArena.swift`) |
| [agent/](agent/) | Modular MLX core (`session.py`, `speculative.py`, `screen_tokens.py`, `delta_tracker.py`, `frame_logger.py`, `model_compat.py`, `harness_worker.py`, `live_agent.py`) |
| [assets/](assets/) | `300 DPI` Matplotlib benchmark figures, real-desktop `32×32` token-grid captures, and the `1080p 60 fps` live demo video |
