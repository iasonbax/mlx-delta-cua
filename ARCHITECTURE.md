# Streaming Vision Tokens Directly into an Unmodified Local VLM

Most computer-use agents still look at a desktop the way a batch script looks at a folder of images. Something happens on screen, the agent takes a full screenshot, downscales it, ships the entire image through a vision encoder, fills a fresh language-model context from scratch, writes a paragraph of chain-of-thought text, and finally emits a JSON click command. On an Apple M4 Pro running a 4-billion-parameter model locally, that loop takes roughly six seconds per step at 720p with a thinking phase, and over eleven seconds at native 1440p even without one.

Watching a single dialog appear on screen and waiting six seconds for the cursor to move feels broken. Worse, almost all of that compute is wasted: between two consecutive steps on a real desktop, usually less than five percent of the screen actually changed.

When OpenAI introduced [Skydive](https://openai.com/index/meet-skydive/) on 14 December 2026, it streamed the desktop to the model as a live video feed and reported 17× (Default tier) to 26× (Fastest tier) faster response times than its previous computer use. The natural assumption was that this kind of speed requires a bespoke, specially trained model. **`mlx-delta-cua`** started as an experiment to test the opposite hypothesis: **what happens if you leave the underlying Vision-Language Model completely untouched and solve the latency problem purely in the harness?**

Every result in this repository runs on a completely **stock, off-the-shelf VLM** straight from Hugging Face: no fine-tuning, no LoRA adapters, no weight or architecture patches. Against a full-screenshot loop with the same zero-think prompt, single UI steps on `4B` are **`2.6×` to `4.1×`** faster. Against a classic ReAct loop the factor is `6.2×` to `10.7×`, but that baseline also thinks and uses its own prompt, so the larger factor is not due to the harness alone. In the live 60-second A/B on `9B`, with the same prompt and no thinking on either side, a step takes `1.50 s` versus `4.51 s` (`3.0×`); part of that gap comes from two handicaps of the ReAct side described in the benchmark section. The speed-ups come from the **harness** wrapped around the model: how we capture frames, diff against a cached Overview I-frame, inject embeddings directly into `inputs_embeds`, manage the live hybrid cache, and run speculative decoding.

That distinction matters for **closed cloud APIs vs. local open-weight models**. The core idea, sending only the changed screen region instead of a full screenshot, also works through public vision APIs, which price images by size, and their prompt caching keeps a system prompt warm too. What a standard image-in / text-out API hides are three runtime boundaries this harness uses to save further latency: **(1)** bypassing image serialization to push native `32 × 32` `vision_tower` vectors directly into `inputs_embeds` with custom `3D mRoPE` positions, **(2)** direct ownership of the live `8× KVCache + 24× GatedDeltaNet` layer states in RAM (`checkpoint()` / O(1) `rewind()` across both full-attention and SSM layers so the cached system prompt stays warm at `0 ms` while isolating each visual frame's coordinate space), and **(3)** running transactional speculative verification (`SpeculativeCacheTransaction`) directly against those hybrid caches. Proprietary labs have this access internally on their own inference clusters; open-weight models (such as stock `Qwen3.5` on MLX, or any VLM exposing `vision_tower`, `inputs_embeds`, and cache state) give developers the same control locally.

This article walks through every layer of that harness on Apple Silicon using MLX and macOS `ScreenCaptureKit`, from raw pixels to Qwen3.5's hybrid attention and state-space caches, and closes with the honest empirical boundary where pure harness engineering ends and model post-training actually becomes necessary.

```mermaid
flowchart TB
    subgraph REACT["Classic ReAct (Stateless Loop, 3.9 to 4.6 s per step live on 9B)"]
        direction TB
        R1["Full Screen (1024x576 exact 16:9)"] --> R2["ViT Global Attention (576 tok, ~690 ms)"]
        R2 --> R3["Fresh LLM Context (No Cache Reuse)"]
        R3 --> R4["Text Reasoning (optional think block)"]
        R4 --> R5["bbox_2d JSON Action -> CGEvent"]
    end

    subgraph STREAM["Keyframe Multi-Delta Streaming (sys_mark Cache, 0.9 to 2.1 s per delta step live on 9B)"]
        direction TB
        S1["ScreenCaptureKit Frame"] --> S2["32x32 Keyframe Diff (t vs. overview_frame)"]
        S2 -->|"<= 34% tiles"| S3["Localized Delta Crops (64 to 320 tok)"]
        S2 -->|"> 34% scene cut"| S0["Overview I-Frame (1024x576, 576 tok)"]
        S3 --> S4["Batched GPU ViT Pass (~80 to 200 ms)"]
        S0 --> S4
        S4 --> S5["Direct inputs_embeds + 3D mRoPE (t, r, c)"]
        S5 --> S6["Cached sys_mark (8x KV + 24x GatedDeltaNet)"]
        S6 --> S7["Speculative bbox_2d JSON -> Async CGEvent || O(1) Rewind"]
    end
```

---

## What a Vision Token Actually Is (and Why `44×` Fewer Tokens Runs `64×` Faster)

Before looking at screen capture or caching, it helps to be precise about what the model's vision encoder does with pixels. A Vision-Language Model never reads RGB values inside its language backbone. First, a separate Vision Transformer (the ViT, or vision tower) slices the image into fixed spatial patches and turns them into continuous vectors that share the same embedding dimension as text tokens.

In Qwen3.5 (`patch_size = 16`, `spatial_merge_size = 2`, `temporal_patch_size = 2`), the image is normalized and cut into `16 × 16` pixel patches, projected linearly into embeddings, and run through the Vision Transformer. At the end of the tower, a `2 × 2` spatial patch merger collapses four neighboring patches into one output vector. The geometry works out cleanly: **one vision token represents exactly a `32 × 32` pixel tile**.

On a `2560 × 1440` display, a full-resolution frame produces `(2560 / 32) × (1440 / 32) = 80 × 45 = 3,600` vision tokens. Even downscaled to `1280 × 704`, a standard screenshot still costs `880` vision tokens every single step.

![Full Desktop Overlaid with Qwen's 32×32 Vision-Token Raster](assets/desktop_token_grid.png)
*A live `2560 × 1440` macOS desktop sliced directly into Qwen3.5's `32 × 32`-pixel vision-token grid. Each highlighted amber or blue-filled square marks the exact footprint of a single `32 × 32` vision token (one display digit, one button center, or one background patch). Instead of re-encoding all `3,600` dimmed cells every step, `mlx-delta-cua` streams only the highlighted `9 × 15 = 135` emerald cells (`3.75%` of the display) covering the active window.*

What makes cutting vision tokens disproportionately rewarding is the attention pattern inside Qwen3.5's Vision Tower. Rather than using local sliding windows, the ViT computes **global self-attention** across every patch in the image. The attention part of that work grows quadratically (`O(N²)`) with the number of tokens. For small crops, fixed overheads dominate instead, so the measured gain is smaller there.

![Vision Tokens vs. Encoder Latency](assets/vision_tokens_scaling.png)

Measured directly on an Apple M4 Pro with `Qwen3.5-4B-MLX-4bit` (button task), cropping a changed UI region down from full 1440p (`3,600` tokens, `5,475 ms`) to a localized `288 × 288` delta (`81` tokens, `86 ms`) cuts the token count by `44×` and the ViT wall-clock time by **`64×`**. Against the `1280 × 704` screenshot most loops would send (`880` tokens, `702 ms`) the same crop saves `10.9×` tokens and `8.2×` encoder time. The encoder itself is unchanged; it simply receives a smaller image. Even better, the cropped pixels are not blurry downscaled approximations of the screen. They are sent at native `1:1` display resolution, so small labels, icons, and button edges stay completely sharp.

---

## Why Keyframe-Anchored I-Frame / P-Frame Diffs Beat Naive `frame[t] - frame[t-1]`

Knowing that `32 × 32` pixels equals one token immediately suggests how screen capture should work. In `app/Sources/Bridge/FrameCapture.swift`, `VisionHarness.app` attaches a native macOS `ScreenCaptureKit` stream at logical display points (`2560 × 1440` at 1× scale, so one image pixel equals one macOS click point) and excludes its own process via `SCContentFilter(excludingApplications:)` so the control overlay never contaminates captured frames.

Getting delta extraction right on a live desktop took three iterations, because each naive shortcut broke in a different real-world way.

Our first attempt relied directly on `ScreenCaptureKit`'s compositor `dirtyRects` unioned into a single rectangle. On macOS, the window server routinely marks the menu-bar clock or entire Metal window layers dirty on a ten-character edit, inflating tiny updates to `2,200+` tokens. Switching to a fast NumPy pixel diff exposed a second trap: taking one global bounding box (`minX..maxX`, `minY..maxY`) fails whenever two distant elements twitch at the same time. In a browser, a `16 px` tab spinner plus a `2 px` scrollbar shift stretches a `3.6%` real change into a `45.5%` bounding box, over `90%` of which is untouched background.

Moving the diff onto Qwen's native **`32 × 32` token grid** (`tile_delta_clusters` in `agent/screen_tokens.py`, taking ~1.5 ms in NumPy while ignoring the top `38 px` menu bar) with connected-component clustering solved the union-box trap. A tile counts as dirty only if at least `4%` of its pixels shifted by more than `22` RGB levels, filtering out blinking text carets and subpixel anti-aliasing noise.

Then live testing against an earlier mixed static-and-moving benchmark (moving distractors alongside static targets over the live desktop) revealed a subtle third flaw: **diffing `frame[t]` against `frame[t-1]` fails whenever moving distractors coexist with static targets**.

![Real macOS Desktop Captures: Keyframe-Anchored 32×32 Delta Crops](assets/live_delta_capture.png)
*Live desktop captures from the same zero-think `Qwen3.5-9B` run. Left: `256 × 256` delta (`64` tokens, `1,017 ms`) isolating and clicking a static target. Right: `288 × 256` delta (`72` tokens, `557 ms`) where the model emits `skip` and absorbs the region into the I-frame baseline.*

When you diff `frame[t]` against `frame[t-1]`:

1. A moving object marks **both** its old spot at `t-1` and its new spot at `t` dirty, stretching a `64`-token target into a `154+`-token ghost trail.
2. A static target that landed two seconds earlier stops moving between `t-1` and `t`, so its diff drops to zero. Moving distractors then steal 100% of delta crops, forcing the model to reject them (`need_full_screen`) and fall back to slow `3.8 s` full-screen overviews.

The fix in `agent/delta_tracker.py` (`KeyframeDeltaTracker`) treats the stream like a video codec. Every Overview step stores `overview_frame` as the **I-frame baseline** matching `overview_mark` in the model's cache. Subsequent steps diff `frame[t]` directly against `overview_frame`. Moving objects now differ only at their exact current `32 × 32` tiles (tight `64`-token crops, zero ghost trails), while static changes stay visibly highlighted across turns until resolved. If the model semantically rejects a cluster with `skip` or `need_full_screen`, `KeyframeDeltaTracker` suppresses that cluster for a short 5-second TTL and routes immediately to the next active delta cluster on the following step (~`1.1 s`) instead of blowing up the cache with a full Overview. Only when more than `34%` of tiles change (a real scene cut like opening an app or navigating to a new page) does the loop reset `overview_frame` and emit a fresh `1024 × 576` I-frame (`576` tokens).

---

## Direct `inputs_embeds`, 3D mRoPE, and Hybrid 32-Layer Checkpointing

High-level VLM wrappers expect a list of chat messages and PIL images, which means re-tokenizing and re-encoding the conversation on every call. To keep a live session open, `agent/session.py` bypasses the high-level processor and talks directly to `model.language_model` using `inputs_embeds` and explicit `position_ids`.

Text tokens are looked up through `embed_tokens` as usual, while vision tokens coming out of `model.vision_tower` already have shape `[N_tok, D_model]` and are spliced straight into the embedding sequence between `<|vision_start|>` and `<|vision_end|>`.

Standard language models use 1D RoPE (Rotary Position Embedding), where every token gets a single scalar index `0, 1, 2, ...`. Flattening a 2D image into 1D breaks vertical spatial proximity. Qwen3.5 replaces 1D RoPE with **3D Multimodal RoPE (`position_ids` of shape `[3, 1, seq_len]`)**, assigning every token a three-axis coordinate `(t, row, col)`:

- A normal **text token** at cursor `pos` gets `(pos, pos, pos)` and advances the cursor by `1`.
- A **vision token** at grid cell `(r, c)` inside a `rows × cols` crop gets `(base, base + r, base + c)` and advances the cursor by `max(rows, cols)` once the image closes.

Inside `Session.image()`, building those coordinates is four lines of MLX matching `LanguageModel.get_rope_index` bit-for-bit:

```python
base = self.position
row = mx.repeat(mx.arange(rows), cols)
col = mx.tile(mx.arange(cols), rows)
positions = mx.stack([mx.full((rows * cols,), base), base + row, base + col])
```

![Real Desktop Pixels Mapped to 90 Vision Tokens and 3D mRoPE Coordinates](assets/live_token_grid.png)
*Left: captured `2560 × 1440` frame with the green `320 × 288` delta region and predicted click (`1,083 ms`, `88 ms` ViT). Right: the exact cropped pixels divided into `10 × 9 = 90` native `32 × 32` vision tokens fed directly into `inputs_embeds` with 3D mRoPE coordinates `(base, base + r, base + c)`.*

There is an equally important architectural detail inside Qwen3.5's 32-layer language backbone: **Qwen3.5 is not a pure Attention Transformer**. Only **8 layers are full-attention (`KVCache`)**, which store per-token key/value slices and roll back simply by trimming `c.offset`. The other **24 layers are `GatedDeltaNet` linear-attention / state-space layers (`ArraysCache`)**, which fold tokens sequentially into fixed-size recurrent state matrices in place and cannot be sliced backwards.

In `Session.checkpoint()`, we flush queued embeddings, record `c.offset` for the 8 attention layers, shallow-copy `list(c.cache)` for the 24 `GatedDeltaNet` layers, and explicitly call **`mx.eval(*arrays_to_eval)`** on those recurrent tensors. Because MLX constructs lazy computation graphs, skipping `mx.eval()` leaves checkpoints pointing to unevaluated graph nodes that drift or grow unbounded across turns.

```mermaid
sequenceDiagram
    participant SCK as ScreenCaptureKit (Swift)
    participant Diff as KeyframeDeltaTracker (32x32)
    participant ViT as Qwen Vision Tower (MLX)
    participant LLM as Qwen LM (8x KV + 24x GatedDeltaNet)
    participant OS as Async CGEvent Thread

    SCK->>Diff: Initial frame -> store overview_frame (I-frame)
    LLM->>LLM: Prefill static system prompt ONCE -> checkpoint(sys_mark)
    loop Every UI Step (Zero-Pollution Vision Slot)
        SCK->>Diff: Next frame -> 32x32 diff vs. overview_frame
        Diff->>ViT: Localized Delta crop (64-320 tok) or Overview (576 tok)
        ViT->>LLM: Native turn on top of sys_mark (inputs_embeds + 3D mRoPE)
        LLM->>LLM: Speculative decode {"bbox_2d": [...], "action": "..."}
        par Parallel OS Execution + O(1) Cache Rewind
            LLM-->>OS: Fire 166 Hz Bezier CGEvent click / type (worker thread)
            LLM->>LLM: rewind(sys_mark) in 0.05 ms (0 stale image tokens!)
        end
    end
```

---

## Grounding Invariants Discovered Through Ablation

Getting `inputs_embeds`, 3D mRoPE, and `GatedDeltaNet` checkpointing running without crashing was only half the work. Our first working persistent stream scored **`0/10`** on the simplest dialog-close benchmark, even though the exact same model scored `10/10` on fresh screenshots.

![Accuracy Ablation: 0/10 to 10/10](assets/accuracy_ablation.png)

Isolating variables one at a time exposed five design rules that follow from Qwen3.5's grounding pretraining. The chart above shows the reproducible part: hit rates on the synthetic dialog task with `4B` (`0/10 → 9/10` in an open session, `10/10` with a direct crop). Pixel-error measurements on real desktop targets with `9B` guided the later rules during development; those runs were not saved, so no pixel figures are reported here.

1. **Native turn boundaries are mandatory (`0/10 → 4/10`, `8/10` together with rewind).** Streaming multiple images inside one endless `<|im_start|>user` turn breaks Qwen3.5's pretraining distribution and collapses Y-coordinates. Every new crop must open cleanly with `<|im_start|>user\n<|vision_start|>...<|vision_end|>`.
2. **Never place text headers or screen coordinates before `<|vision_start|>` or inside history.** Putting `[t=1.2 x=400 y=200]` before `<|vision_start|>` shifted bounding boxes by `50–150` normalized units, and logging raw screen pixels like `click(2032, 616)` in history caused 9B to copy raw screen pixels into `0–1000` boxes. Keeping frame-to-screen rects strictly in Python and storing coordinate-free history entries (`1. click`, `2. type("...")`) eliminates all coordinate poisoning.
3. **Isolate the active vision slot via `sys_mark`.** Leaving a prior full-screen Overview image (`0–1000` = whole `2560 × 1440` display) inside the same KV cache when querying a zoomed Delta crop (`0–1000` = `256 × 256` crop) caused Qwen3.5's self-attention to pull coordinates straight off the stale Overview frame. Caching the static system prompt once at `sys_mark` and rewinding the active vision slot cleanly back to `sys_mark` after each decode (`0.05 ms`, parallel with OS execution) eliminates cross-frame coordinate pull completely while keeping VRAM O(1) and passing cross-step memory via compact `Completed:` + `Last note:` lines.
4. **Emit Qwen3.5's native `bbox_2d`-first JSON schema.** Qwen3.5-VL was post-trained specifically on `{"bbox_2d": [x1, y1, x2, y2]}`. Switching from a custom `click [x1, y1, x2, y2]` DSL to `{"bbox_2d": [x1, y1, x2, y2], "action": "click"}` (shared identically by Delta Stream and Classic ReAct) removed a systematic downward bias in our development runs and gives `SuffixDrafter` high speculative acceptance on the JSON boilerplate.
5. **`1.5×` sub-token upscaling for compact app windows + exact aspect-ratio Overview.** At native `1:1`, a `256 × 256` crop has only `8 × 8 = 64` vision tokens (`32 px/token`). When the delta is a single compact app window such as Calculator, `KeyframeDeltaTracker` upscales it `1.5×` (up to `320` tokens, `21.3 px/token`), which made small buttons easier to hit while staying smaller than an Overview; other single deltas stay at native `1:1`. Meanwhile, `snap_for_step()` searches nearby `32 px`-aligned widths to minimize aspect-ratio distortion, picking exact `16:9` **`1024 × 576`** (`0.00%` distortion, `576` tokens) instead of `1280 × 704` (`2.27%` vertical squash, `880` tokens).

---

## Async Pipelining, Execution, and Safety on Apple Silicon

Because MLX executes GPU work on a single unified-memory Metal command queue, running two LLM forward passes on separate CPU threads does not double GPU throughput. Where multithreading genuinely wins is **overlapping everything that is not Metal GPU math**:

- **Lossless speculative decoding across hybrid caches (`agent/speculative.py`):** Once vision encode and prefill are small, autoregressive decoding becomes a large share of step latency (about a third of a Delta step in the live `9B` run: `474` of `1,501 ms`) because each generated token streams all model weights from Unified Memory. `Session.answer()` automatically accelerates decoding with `mlx_vlm`'s exact `speculative_verify=True` path (`SpeculativeCacheTransaction` + fused quantized argmax): intermediate `GatedDeltaNet` recurrent states are recorded inside the Metal kernel so partial rejections roll back in O(1) with zero replay. Out of the box, a zero-RAM structural suffix drafter predicts recurring JSON schema syntax (`"bbox_2d": [`, `, "action": "click"}`) and `<think>` phrases (`< 0.05 ms`, skipping random coordinate digits), and for larger `27B+` targets (not benchmarked here), a cached `Qwen3.5-0.8B-MLX-4bit` (~0.5 GB) automatically mirrors the stream to draft up to 5 tokens per target verification pass (bit-for-bit identical to greedy decoding).
- **Parallel OS execution + O(1) `sys_mark` rewind (`agent/harness_worker.py`):** As soon as `session.answer()` decodes an action, `execute_action(bridge, act)` fires on a dedicated worker thread (`exec_pool`). While macOS animates the adaptive 166 Hz cubic Bezier cursor glide (`50–116 ms`) and settles the UI, the GPU thread rewinds the active vision slot cleanly back to `sys_mark` (`0.05 ms`) concurrently.
- **Zero-overhead background debug logging (`agent/frame_logger.py`):** Resizing a `2560 × 1440` RGB frame, drawing bounding boxes, and encoding a JPEG takes `~120–180 ms`. Offloading `AsyncFrameSaver` onto a background thread pool removes disk I/O completely from the critical click path.
- **Triple-redundant hardware kill-switch (`app/Sources/Bridge/InputExecutor.swift` & `FrameCapture.swift`):** macOS's `NSEvent.addGlobalMonitorForEvents(matching: .keyDown)` requires separate Input Monitoring permission and silently drops events when only Accessibility is granted. `VisionFailsafe` instead polls `CGEventSource.keyState(.combinedSessionState, key: 53)` at 30 Hz alongside local/global monitors (debounced at `80 ms`) plus the top-left `(0, 0)` mouse corner, so double-tapping `Escape` stops any run reliably across every macOS application.

![End-to-End Latency Breakdown](assets/latency_breakdown.png)

Putting all of this together brings localized UI steps on `Qwen3.5-4B` down to **`604–955 ms`**: `2.6×–4.1×` faster than `B-Fast` (same zero-think prompt, full `720p` screenshot), `6.2×–10.7×` faster than `B-ReAct` (own prompt, with thinking), and `11.9×–18.7×` faster than a native `1440p` screenshot.

---

## Live 60-Second Semantic Dialog Benchmark (`Delta Stream` vs. `Classic ReAct`)

Synthetic static button clicks are easy to dismiss: in principle, an agent could take one full-screen screenshot and click static targets sequentially. Similarly, swatting moving shapes on a wallpaper can look from the outside like a color or motion heuristic rather than real vision-language reasoning.

To test reading **and** real-time reaction speed under identical conditions, `VisionArena.app` (`app/Sources/Arena/DialogArena.swift`) spawns **17 native macOS glassmorphic security, privacy, and system update dialogs** over 60 seconds with deterministic seed `20261216`:

- **Varied dialogs:** Every dialog asks a distinct binary decision (*USB Disk Access*, *Third-Party Cookies*, *macOS Security Update*, *Suspicious Sign-In*, *Firewall Protection*, *Encrypted Backup*, *Screen Recording*, *Clipboard Access*, *Expired Certificate*). Button placement (**left vs. right**) is shuffled per trial, and 4 of the 10 scenarios include realistic **dark patterns** where the *risky* button (`Allow`, `Accept All`, `Approve`, `Continue`) is highlighted in macOS blue while the *safe* button (`Block`, `Reject`, `Deny`, `Go Back`) is neutral frosted glass.
- **Dynamic motion + `7.0 s` expiry:** Each `340 × 152 pt` card glides smoothly across the desktop (`16–20 px/s`) while a countdown bar drains to `0.0 s`. Slow full-screen loops both drift off the moving button and hit the 7-second timeout.
- **Same setup on both sides:** Both runs drive the same `VisionHarness.app` process, the same unmodified `Qwen3.5-9B-MLX-4bit` weights, the same `AGENT_SYSTEM` prompt, and **Zero-Think** on both sides. The prompt names the safe button labels (*Block/Deny/Reject/Cancel/Go Back* on threats, *Install/Enable/Confirm* on updates and backups), so the task tests reading the dialog and reacting in time rather than open-ended judgement.
- **One run per arm.** Both runs use the same seed and dialog schedule; the result is a demonstration, not a statistical comparison of the two loops.

![Live 60s Gliding macOS Dialog Benchmark: Delta Stream vs. Classic ReAct](assets/dialog_benchmark_results.png)

The recorded ground-truth telemetry makes the architectural gap unmistakable:

- **Delta Stream (`15 / 17` Safe, `1` Wrong, `1` Expired):** Completed **35 inference steps** in 60 seconds at an average of **`1.50 s/step`** (`147 ms` ViT + `880 ms` prefill + `474 ms` speculative decode) and **`139` vision tokens/step**. Across the 16 dialogs it clicked, it chose the safe button **`15 / 16` times (`93.8%`; one-sided exact binomial `p = 0.00026` against a 50% coin flip)**, with reaction times down to **`1.81 s`** (`3.00 s` median). Its one wrong click fell for a dark-pattern trap: the highlighted *Continue* on *Expired Certificate*.
- **Classic ReAct (`1 / 17` Safe, `0` Wrong, `16` Expired / Unresolved):** Re-encoding the full `1024 × 576` display (`576` vision tokens) on every step pushed mean step latency to **`4.51 s`** (`685 ms` ViT + `3,055 ms` prefill + `770 ms` decode), only **12 steps** in 60 seconds. It clicked 11 times, but by the time a click landed the gliding card had usually moved on or expired; only one click hit a button (`#15`, `5.98 s`).

Two details of this run favour the Delta side and should be read with the `3.0×` per-step figure. Classic ReAct re-prefills its system prompt on every step instead of reusing a prompt cache: it spends `3,055 ms` on prefill for `576` vision tokens, while Delta's own two Overview steps with the same `576` tokens took `2,038` and `2,193 ms`. And ReAct's clock includes resizing the `2560 × 1440` frame, while Delta's clock starts after the diff and crop (`685 ms` vs. `542` to `611 ms` encode for the same `576` tokens). Without these handicaps the per-step gap would be smaller, by our estimate about `2.4×` instead of `3.0×`, and about `3.9×` instead of `4.7×` for the ViT alone.

---

## Where Engineering Stops and Post-Training Has to Take Over

If you only benchmark on reactive dialogs, desktop arenas, and simple local apps (Apple Notes on `Qwen3.5-9B`: `14.0 s` vs. `44.1 s`, `3.15×` faster, though only the ReAct side used thinking), direct vision-token streaming looks like a clean sweep. Then we tested it on a genuinely messy multi-page website: finding the cheapest electricity tariff for ZIP code `21033` on `check24.com`.

![Live Boundary Test: Multi-Delta Stream vs. Classic ReAct on check24.com](assets/check24_comparison.png)

Our capture pipeline actually did its job. When the model clicked `"Vergleichen"` without entering a ZIP code first, `tile_delta_clusters()` cleanly isolated **both** simultaneous UI changes in a single `207`-token (`262 ms`) batched pass: cluster `#1` captured the red `"Geben Sie eine Postleitzahl ein."` validation banner on the left, and cluster `#2` captured the clicked button on the right.

And yet zero-shot `Qwen3.5-9B` without `<think>` still failed to recover and finish the multi-page form, while slow Classic ReAct (`720p` full screenshots + `<think>`) noticed the error, typed the ZIP `21033`, and kept working through the form (15 steps, 2:52 min; the log records no final DONE). The Delta run used an earlier harness version. Similarly, on chained multi-app workflows (computing `8 + 5` in macOS Calculator and writing the result into a new Apple Note), small stock `9B` models frequently looped or lost the handoff across windows, confirming that **this harness is currently a latency architecture prototype, not a dependable general-purpose desktop agent**.

That contrast separates the two halves of low-latency computer-use systems such as OpenAI's Skydive:

- **Pure harness engineering with zero model changes** (keyframe-anchored `32 × 32` clustering, direct `inputs_embeds`, 3D mRoPE, hybrid `GatedDeltaNet` checkpointing, and async OS/cache pipelining) is already enough for sub-second reactions on single UI steps with an off-the-shelf VLM, **`2.6×` to `4.1×` faster** than a full-screenshot loop with the same prompt.
- **Dedicated post-training and RL on streaming trajectories** is what closes the *final* gap we exposed on `check24.com`: maintaining complex multi-page web plans across fragmented delta crops without generating 250 tokens of `<think>` prose, and ideally consuming truly sparse, non-rectangular `32 × 32` patch updates placed at global `(t, row, col)` positions rather than padded rectangular crops.

In short, you do not need a proprietary model to get out of the six-second screenshot-ReAct trap: a clean harness already gets single UI steps under one second on a standard open-weight VLM, while post-training is what turns that speed into reliability on multi-page web tasks.
