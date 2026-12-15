# ComfyUI-Mie-Tela · DGX Spark

<img align="right" src="assets/icon.png" alt="ComfyUI-Mie-Tela icon" width="96">

[Tela upstream project](https://github.com/sfumato-ai/tela) · [Tela v0.5.21 release](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21)

**Feature snapshot** · 2026-12-15

[English](README.md) | [简体中文](README_CN.md)

## DGX Spark · Linux ARM64

This fork uses a local ARM64 build of [Tela v0.5.21](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21). The plugin never downloads x86 packages or compiles code on ARM64 startup. Existing workflows and node IDs are unchanged. The separate HTTP nodes from `tela-comfyui` can stay installed.

Clone this fork into ComfyUI's `custom_nodes` or link your existing checkout there. Run the following commands from the plugin directory in the ComfyUI Python environment.

### Use an existing build

The plugin checks `TELA_EXECUTABLE`, the selection saved by **Update Tela → Choose tela**, a shared runtime selected by `active.json` (including `TELA_HOME`), `~/.local/bin/tela`, `.runtime/tela/bin/tela` and finally `PATH`. The resolved executable determines the library and asset paths. On a headless server, set `TELA_EXECUTABLE` to the full executable path before starting ComfyUI.

Run **Tela Check Runtime** to see Linux aarch64, NVIDIA GB10, SM 12.1, unified memory, CUDA Toolkit, model residency and the CLI and library paths. The plugin checks the version and ABI pair, exported C API and structure sizes. Tela 0.5.21 also checks whether the GPU can run the compiled CUDA kernels. Tested with 0.5.18 (`libh3.so`) and 0.5.20 and 0.5.21 (`libtela.so`), all ABI 5.

### Build and switch versions

The [build script](scripts/build_dgx_spark.py) targets SM 12.1. The tested toolchain uses Git, CUDA Toolkit 13.0, CMake 3.28, Ninja and G++ 13. Keep FFmpeg and ffprobe on `PATH`.

```bash
conda activate comfyui
python scripts/build_dgx_spark.py
TELA_EXECUTABLE="$HOME/.local/opt/tela/v0.5.21/bin/tela" python /path/to/ComfyUI/main.py
```

The first build fetches the pinned tag, checks the commit and builds in `~/.cache/mie-tela/v0.5.21`. Use `--jobs 8` to reduce build parallelism. Re-running the script verifies an existing installation. After testing, stop the test instance and run the following to make this version the default for the CLI and ComfyUI.

```bash
python scripts/build_dgx_spark.py --activate
tela --version
```

Activation saves the previous entry as `~/.local/bin/tela.before-v0.5.21` and atomically switches `~/.local/bin/tela`. It preserves the older `tela.previous` backup and each version directory. If you had a working CLI before the switch, run `python scripts/build_dgx_spark.py --rollback` to restore it. Unset the test override, disconnect any manual selection and restart ComfyUI. Shared runtimes also take precedence over the user CLI.

On ARM64, **Update Tela** lets you choose a local executable via localhost on the server desktop. Installing, importing and rolling back prebuilt x86_64 packages are disabled.

### Test workflows and troubleshooting

- [H3 Image](example_workflows/DGX%20Spark%20H3%20Image.json) produces a 512 × 512 PNG using H3 Image Pruned BF16, Qwen3-VL INT8 and the FP16 Image VAE.
- [FL2VA with Pika](example_workflows/DGX%20Spark%20H3%20FL2VA.json) uses FL2VA Pruned INT8, the Pika FL2VA LoRA, INT8 video VAE, FP32 audio VAE and a BF16 H3 3D-Conv upscaler. **M+N** runs 4+2 steps for 640 × 384. **Off** keeps 320 × 192. Both outputs have 22 frames at 24 fps with AAC audio. Select the corresponding local files if names differ.
- On 0.5.21 we also tested Ref2VA with a reference image, worker reuse and release, and FL2VA audio and video continuation. A single native replay produced a 22-frame segment with five frames of history.
- GB10 shares system and GPU memory. Start with automatic budgets and default attention. If memory is tight, use **Release After Run** or reduce the frame count. The **spark** attention option controls Spark-H3 independently of hardware detection.
- If verification fails, run `tela doctor --json` and check the paths in **Tela Check Runtime**. Keep each version's `bin/`, `lib/`, `assets/` and `presets/` together. Check the tokenizer in `assets/qwen2-tokenizer/` and the activation scale files. Global changes to `LD_LIBRARY_PATH` are unnecessary.

## What this plugin implements

Generate MiniMax H3 images and video with audio in ComfyUI using the official Tela runtime. **New Windows x64 and Linux x86_64 installations default to Tela v0.5.21 (cu128), with cu134 also available.** Existing installs keep their selected version. Use **Update Tela** in **Tela Check Runtime** to upgrade. Saved workflows keep their wiring. [Runtime builds](runtime_release.json)

### Key Features

- **FL2VA** generates video with audio from text, a starting image or a pair of first and last frames.
- **Ref2VA** combines up to nine reference images, one guide video and three independent audio references.
- **Frame pins** guide specific moments in a Ref2VA clip with images placed at chosen frame numbers.
- **Acceleration LoRAs** support six-step Pika sampling. Stack multiple adapters in one **Tela Add LoRA** node with independent strengths and application modes.
- **Native and two-stage upscaling** let you upscale mid-sample or pass an upscaled AV Latent to a second model.
- **Long video generation** supports automatic or manual windows and audio-video continuation with a new prompt per segment.
- **Custom sampling** accepts ComfyUI samplers, schedulers and custom `SIGMAS` for supported Tela solvers.
- **Performance controls** include Spark-H3 attention, model residency and separate VRAM and system RAM budgets.
- **Live preview** shows one frame or a sequence of frames during first-pass sampling.
- **MiniMax H3 Image** generates images from text and edits existing images with instructions.

[Full capability matrix and runtime requirements](#capability-matrix)

### Changes in 0.19.3

- **DGX Spark** integrates [upstream 0.19.3](https://github.com/MieMieeeee/ComfyUI-Mie-Tela/commit/e3051617c2e2471ed42f04bfb26b91c91b4fe6cc) and pins the build to the [Tela v0.5.21 source](https://github.com/sfumato-ai/tela/commit/3509c75c85403cfd758709593e10f4d8c93d9992). The Windows x64 and Linux x86_64 manifest adds cu128 and cu134 for 0.5.21. Plugin upgrades preserve installed runtimes.
- The memory summary includes peak VRAM when Tela reports it.
- **Check Runtime** only shows diagnostic results. **Update Tela** explains when to use a regular update, import an official archive or select a local executable. All controls now use English.
- Review the current and target versions before installing, importing, activating a local build or rolling back. Cancelling or letting the three-minute prompt expire keeps the current runtime. Restart ComfyUI and refresh your browser after updating the plugin to load the confirmation panel.

### Changes in 0.19.2

- **Tela Check Runtime 🐑** can [import an official archive or select a trusted local executable](#use-a-local-runtime). The selection stays on the server and survives restarts.
- ARM64 users on Windows and Linux can select a self-built runtime with an approved version and ABI. Automatic installation remains x86_64 only.

### Changes in 0.19.1

- **Tela Check Runtime 🐑** now shows whether the environment supports model residency and explains one-shot fallback. The memory hook accepts additional optional ComfyUI parameters.
- Improved temporary file cleanup and progress updates on Windows. Native and CLI replay now share one set of options and preserve LoRA order.

### Changes in 0.19.0

- **Tela Add LoRA 🐑** adds a new row when you select a file. Each adapter has its own application mode and a strength from −10 to 10. Set the strength to `0` to mute a row or select `none` to remove it.
- [Ref2VA multimodal references V2](example_workflows/Tela%20Ref2VA%20Sampler%20V2.json) shows how to combine Pika and a character swap LoRA in one node. Existing workflows that chain nodes through `stack` still work.

### Changes in 0.18.2

- Video examples start at 0.5 MP and 5 seconds per segment. Set the ratio and duration on the left. H3 rounds 5 seconds up to 124 frames. For native upscaling, start with Pika 4+2.
- Audio latents now use the nearest 40 Hz tick, matching Tela and ComfyUI. A 124-frame clip reuses all 207 native audio steps without an extra Audio VAE encode. Continuation replay trims decoded audio that extends past the video.
- Tela still reads AV latents saved with the old rounding rule. External archive tools should accept both lengths, e.g. 206 steps for a legacy 124-frame take and 207 for a new one.

### New in 0.18.0

- **[Automatic LoRA mode](#connect-references-and-loras)** chooses `fold` or `branch` for each stage’s checkpoint. You can override each LoRA individually.
- **[Preload Codecs](#host-memory-and-performance-tips)** lets Tela keep its text encoder and VAEs in system RAM between renders.
- **[RAM Budget](#host-memory-and-performance-tips)** sets a system memory budget independently of **VRAM Budget**.
- **[Performance diagnostics](#host-memory-and-performance-tips)** show file-backed weights, encoder evictions and tuning suggestions in the ComfyUI log.
- **[Example workflows](#example-workflows)** now use `auto` on all LoRA nodes. Your saved workflows keep their selected modes.

[Windows results and recommendations](#windows-results-and-recommendations)

### Which workflow should I start with?

**Start with [FL2VA V2](example_workflows/Tela%20FL2VA%20Sampler%20V2.json) for a first test.** Select your models and the Pika FL2VA LoRA, then enter a prompt. The `pika_6` preset generates a 960 × 544 video with 124 frames and audio in six steps. No input media is required. For higher resolution, use the same LoRA with **Pika 4+2 native upscaling**.

**Video Settings** on the left controls aspect ratio, megapixels and duration per segment. Keep the multiple at 32. At **0.5 MP**, landscape starts at 960 × 544 and portrait at 544 × 960. **5 seconds** at 24 fps rounds up to 124 frames (about 5.17 s) on the H3 frame grid. If a core node such as `ResolutionSelector` is missing, update ComfyUI.

**Basic video generation**

| Goal | Workflow | How to use it |
| --- | --- | --- |
| Generate video from text | FL2VA [V2](example_workflows/Tela%20FL2VA%20Sampler%20V2.json) · [V1](example_workflows/Tela%20FL2VA%20Sampler.json) | Leave both frame inputs disconnected and enter a prompt. |
| Preview sampling and adjust VRAM usage | FL2VA preview [V2](example_workflows/Tela%20FL2VA%20Preview%20and%20VRAM%20Budget%20V2.json) | Keep the same six-step Pika settings and adjust the VRAM budget for your GPU. |
| Animate a still or set the first and last frames | [FL2VA V2](example_workflows/Tela%20FL2VA%20Sampler%20V2.json) | Use the same text-to-video workflow. Connect an image to **First Frame** on **Tela FL2VA References**. Connect a second image to **Last Frame** to specify the ending. |
| Generate video with multiple references | Ref2VA [V2](example_workflows/Tela%20Ref2VA%20Sampler%20V2.json) · [V1](example_workflows/Tela%20Ref2VA%20Sampler.json) | The example connects two images, a guide video and a soundtrack through **Keep Audio**. Replace the media, disconnect unused inputs and update the reference numbers in the prompt. |

**Upscaling a single clip**

Open [Tela Pika Native Upscale V2 (recommended 4+2)](example_workflows/Tela%20Pika%20Native%20Upscale%20V2.json) and switch between the first three modes below in **Tela Native Upscale Settings**. Leave the main sampler at `empty latent` and `denoise = 1`. Native upscaling requires Tela v0.5.20 or v0.5.21 and uses the same checkpoint and LoRAs for both stages.

**M+N requires a single pass.** Use `denoise` or `upscale_only` if the render needs multiple windows. To keep M+N, set **Window Frames** to 0 and reduce the frame count or resolution until the clip fits in one pass.

| Goal | Mode or workflow | Key settings |
| --- | --- | --- |
| Preview the clip at the original resolution | `off` | Run all six Pika steps at the base canvas size. |
| **Generate a high-resolution clip quickly** | **`M+N`, default 4+2** | Run four steps at low resolution, upscale the latent 2× with LMS, then run two more steps. You can also try 5+1. |
| Finish the first pass before upscaling and refining | `denoise` | Complete all six steps at low resolution. Adjust `refine_denoise` for the high-resolution pass, starting at `0.2`. |
| Use the Turbo LoRA | [Tela Native Upscale V2 (Turbo 3+1)](example_workflows/Tela%20Native%20Upscale%20V2.json) | The example pairs the Turbo 8-step LoRA with Euler and runs 3+1 for four steps in total. |
| Switch checkpoints or LoRAs, or reuse a first pass | [Separate refinement V2](example_workflows/Tela%20H3%20Two%20Stage%20V2.json) | Replace the reference image. Run Pika Ref2VA, upscale the AV latent, then refine with TaoMate FL2VA while keeping the first-pass audio. |

**Continuing across segments**

| Goal | Workflow | Key settings |
| --- | --- | --- |
| Change prompts while continuing motion or sound | [Three-segment continuation](example_workflows/Tela%20Segment%20Continuation.json) | Pika 6. The orange node controls both joins. By default, each join carries 39 frames of video and the corresponding audio. |
| Upscale several segments with a different model or LoRA | [Three segments with separate refinement](example_workflows/Tela%20Segment%20Two%20Stage.json) | Run six Pika steps, then three TaoMate steps. Keep the first-pass audio. |
| Guide a new segment with the last few frames of a clip | [Ref2VA frame pins](example_workflows/Tela%20Ref2VA%20Frame%20Pins%20V2.json) | Pin the last N images in a batch to the first N frames of the next clip. The reference video input stays available. |

Native upscale and both three-segment examples need no external media. **Windowing** divides one long generation into shorter windows. **Continuation** lets you change the prompt between segments. Each has its own overlap setting.

**Video post-processing and image generation**

| Goal | Workflow | How to use it |
| --- | --- | --- |
| Correct color drift or soften detail | [Color Match and H3 Soft](example_workflows/Tela%20Color%20Match%20and%20H3%20Soft.json) | Choose your video and use one or both filters. No Tela runtime or weights required. |
| Generate an image from text | [H3 Image](example_workflows/Tela%20H3%20Image.json) | Create a blue teapot with an H3 Image checkpoint and a 2D image VAE. Set `Steps = 0` for the native schedule. |
| Edit an image with instructions | [H3 Image Edit](example_workflows/Tela%20H3%20Image%20Edit.json) | Load the original as `<Picture 1>`. The example turns a blue teapot bright red. |

### Capability matrix

<!-- Update the snapshot date and capability table in both README files when runtime approvals or sampler support change. -->

| Plugin capability | Where it applies | Tela runtime requirement |
| --- | --- | --- |
| **MiniMax H3 Image** | Generate images from text or edit a reference by prompt. `Steps = 0` uses the checkpoint's native schedule. | Windows tests covered generation on v0.5.19 and editing on v0.5.20 |
| **FL2VA text-to-video and first/last-frame animation, Ref2VA multimodal references** | First pass. Ref2VA accepts reference images, one reference video or image sequence, and one standalone audio track with all approved runtimes. | All approved runtimes |
| **Ref2VA first- and last-frame locks** | First pass and refinement. Lock either end while keeping up to nine ordinary reference pictures. | First-pass locks require v0.5.1 or newer. Combining locks with ordinary references in the first pass requires v0.5.8 or newer. |
| **[Ref2VA frame pins](#ref2va-frame-pins)** | V2 first pass. Guide specific output frames alongside ordinary images and a reference video. | Tested on Windows with v0.5.19 |
| **Two or three standalone audio references** | First-pass Ref2VA. Disconnect Keep Audio to generate sound from multiple reference tracks. | v0.5.8 or newer approved runtime (ABI 5) |
| **Acceleration LoRAs and AV Latent upscaling** | Stack LoRAs with individual strengths. `auto` picks `fold` or `branch` per checkpoint. Use six-step Pika or refine an upscaled video latent with first-stage audio. | All approved runtimes |
| **[Host memory and performance tips](#host-memory-and-performance-tips)** | V2 supports codec preloading and a system RAM budget. Sampler logs explain mapped weights, text encoder evictions and LoRA performance. | Preloading works on approved runtimes. Custom RAM budgets require an approved release from v0.5.16 onward. |
| **Native upscale** | Start FL2VA or Ref2VA V2 from `empty latent`. H3 3D-Conv upscales the latent. Both stages share the model and LoRAs. | v0.5.20 or v0.5.21 |
| **[Segment Sampler audio and video continuation](SEGMENT_API.md)** | Connect the previous AV latent and select `audio_video` to continue both streams together. Dynamic masks and separate replay models still generate audio first. | One render on v0.5.20 or v0.5.21, two on v0.5.19 |
| **[Model residency](#model-residency)** | Reuse loaded model weights across video jobs and between the first pass and refinement when their model configurations match and VRAM allows. Tela releases VRAM when ComfyUI needs it. The policy is saved with the workflow. | v0.5.19 through v0.5.21 (ABI 5) and compatible ComfyUI memory management |
| **Sampler, scheduler, and custom `SIGMAS`** | Select `euler`, `lcm`, `piflow`, or the `pika_6` preset on V2. Connect `KSamplerSelect` for `res_multistep`. With multiple windows, use `pin` for this sampler. | `res_multistep` requires v0.5.8 or newer approved runtime (ABI 5) |
| **VRAM budget and Spark-H3 attention** | First pass and refinement. The default VRAM budget is `auto`. V2 accepts presets and custom values such as `7230mb`. | All approved runtimes |
| **Window settings and Force Single Pass** | First pass. V2 exposes length, overlap, blend, RoPE, warm-up and carry. | Warm-up and custom carry require v0.5.1 or newer approved runtime (ABI 4 or 5) |
| **Live Preview** | First pass. V2 exposes refresh interval, long edge, frame count, playback FPS and preview decoder. | v0.5.1 or newer approved runtime (ABI 4 or 5) |
| **INT8 TileShare** | First-pass native video decoding. | v0.4.8 only (ABI 2) |

V2 keeps options available regardless of the active Tela version. If a selected feature requires a newer runtime, the sampler reports the requirement when it runs. On x86_64, open **Tela Check Runtime 🐑** and click **Update Tela** to install an approved upgrade. On DGX Spark, use the build script above. If TileShare is unavailable, turn it off or restore v0.4.8 if it is the installed previous runtime.

[Windows install](#install-on-windows) · [Linux x86_64 install](#install-on-linux-x86_64) · [DGX Spark](#dgx-spark--linux-arm64) · [Example workflows](#example-workflows)

## V2 samplers and settings

Set the start mode, seed, steps, sampler, scheduler and denoise on **Tela FL2VA Sampler V2** or **Tela Ref2VA Sampler V2**. Video and audio shifts are advanced controls. Connect custom **SIGMAS** or **KSamplerSelect** directly to the sampler.

[![V2 workflow with chained settings, Ref2VA generation, AV Latent upscaling, FL2VA refinement and video saving](assets/tela-h3-two-stage-v2.png)](assets/tela-h3-two-stage-v2.png)

The example generates with **Pika Ref2VA**, upscales the **AV Latent**, and refines the picture with **TaoMate FL2VA** using `input latent`. **Create Video** combines the refined frames with the first-pass audio. Replace the example reference image with your own. [Open the V2 two-stage workflow](example_workflows/Tela%20H3%20Two%20Stage%20V2.json)

**Audio in AV Latent.** When Tela v0.5.20 or v0.5.21 generates audio, first-pass sampling and native upscaling reuse the audio latent directly. This avoids loading the Audio VAE again in ComfyUI to re-encode the track. Connecting AV Latent later can still reuse the cached result. Keep Audio, partial audio locks and runtimes without a valid audio latent use the final waveform for encoding. Keep the Audio VAE selected as usual.

### V1 and V2 at a glance

| | Original samplers (V1) | V2 samplers |
| --- | --- | --- |
| **Models and references** | Choose model files on the sampler and connect reference media directly. | Connect **Tela H3 Models** and, when needed, the matching **Tela FL2VA References** or **Tela Ref2VA References** node. |
| **Runtime settings** | VRAM, attention, Force Single Pass and preview controls are on the sampler. | Connect reusable **Runtime**, **Window** and **Preview** settings through **Options**. **Window Settings** also exposes window length, overlap and blending. |
| **Saved workflows** | Existing V1 workflows continue to use their saved nodes and connections. | Use the V2 example as a starting point for new workflows with reusable settings. |

In **Tela H3 Models**, choose the **Main Model (FL2VA / Ref2VA)** that matches the connected sampler, the **Text Encoder (Qwen3-VL 32B)**, the **Video VAE (H3)** for frames and the **Audio VAE (H3)** for sound. Connect a LoRA stack if needed. The sampler takes a string prompt and an H3 latent.

The screenshot shows **Runtime → Window → Preview → Options** on the first pass. You can connect any combination of these settings. Leave **Options** disconnected to use the defaults.

| Settings node | Controls |
| --- | --- |
| **Tela Runtime Settings** | VRAM budget, attention, INT8 TileShare, model residency, codec preloading and system RAM budget. |
| **Tela Native Upscale Settings** | Connect to the V2 sampler’s `options` input to set the upscale model, scale, steps before and after upscaling, or refinement denoise. Output dimensions are rounded to multiples of 32. |
| **Tela Window Settings** | First-pass window length, overlap, blend, RoPE, warm-up, carry and Force Single Pass. Length and overlap `0` let Tela choose. `warmup` and custom carry require Tela v0.5.1 or newer. Use `pin` with `res_multistep` when generating across multiple windows. |
| **Tela Preview Settings** | Enable the first-pass preview to reveal its refresh interval, size, animation and decoder controls. Defaults to off. |

## Color matching and detail softening

In the [post-processing example](example_workflows/Tela%20Color%20Match%20and%20H3%20Soft.json), replace `tela_input.mp4` with your video. The frames pass through **Tela Color Match 🐑** and **Tela H3 Soft 🐑**. Audio and FPS go straight to Create Video. Saving re-encodes the video. Both nodes accept ordinary `IMAGE` batches from any model.

For continuation, use **VAE Decode → Color Match → H3 Soft → Create Video** after joining the latents. Anchor adjusts latents during sampling. These filters work on decoded frames. Feed a complete shot in chronological order because separate batches restart the history. Processing uses chunks, but the full input and output still need memory.

- **Color Match** protects the opening 12 frames of each shot by default, capped at half the shot. It adjusts subsequent frames toward the opening RGB means and standard deviations. The smoothing radius is 12 frames on either side. Default strength is 0.5. Set it to 0 to bypass. An optional `reference` still or the first `reference_frames` frames of an external batch provide a fixed target across shots. Cut detection resets smoothing and automatic references. Flashes or rapid motion can trigger false cuts. Lower the strength for deliberate lighting or framing changes.
- **H3 Soft** follows the [OpenJutsu H3 soft preset](https://github.com/D3voz/openjutsu/blob/main/lib/color.ts). It reduces high-frequency contrast, then blends in a Reinhard tone curve. Both strengths default to 0.2. Set `detail_softening` to 0 to preserve detail or `tone_strength` to 0 to disable grading. Advanced exposure, contrast and saturation apply only to the tone layer. The effects follow [Image Detail Contrast](https://github.com/D3voz/comfyui-image-detail-contrast) and [Orion4D FXMax](https://github.com/orion4d/Orion4D_FXMax) without requiring either extension.

## Ref2VA frame pins

Connect **Tela Ref2VA Frame Pins** to **Frame Pins** on **Tela Ref2VA References** and use **Tela Ref2VA Sampler V2** with **Start From** set to `empty latent`. Enter one zero-based output frame index per image, in batch order. For example, `0,1,2` guides the first three frames of the next segment. Chain multiple Frame Pins nodes to combine individual images of different sizes. Each index must be within the output frame count and unique across Frame Pins, First Frame and Last Frame.

**Set `overlap_frames` once on Tela Ref2VA Tail Pins.** The default is 3. Try 1 or 5, or use 0 to compare a straight cut. With an overlap of N frames, the node takes the last N frames of the actual segment A and guides frames 0 through N−1 of B. Connect its **Overlap Frames** output to **Tela Join H3 Segments** to keep all of A and append B after the overlap, trimming audio on the same 24 fps timeline. N must fit within A and leave at least one frame of B. You can change the H3 segment length without recalculating the cuts.

Replace the example cat image with your own reference. The **Reference Video** input remains available for an environment or camera guide. Frame pins guide appearance and motion. The quality of the visual and audio join depends on the generated clips. [Open the configurable V2 segment continuation workflow](example_workflows/Tela%20Ref2VA%20Frame%20Pins%20V2.json)

## Continue from a sampled video latent

Connect the preceding shot's **Video Latent** or **AV Latent** to **Tela Prepare Continuation 🐑**. Choose the history length (5, 22, 39, … pixel frames) and the number of new frames (a positive multiple of 17). For example, 22 history frames plus 221 new frames makes a 243-frame shot. Connect **samples** to **Tela Ref2VA Sampler**, select `input latent`, and enter the next shot's prompt. Use denoise 1 to generate the new portion from noise. Connect **overlap_frames** to **Tela Join H3 Segments** to append only the 221 new frames. Feed each new shot's sampled latent into the following continuation.

The temporal mask protects existing video latents during sampling. The video VAE can decode identical overlap latents into slightly different pixels when each shot is decoded separately. For dialogue, connect an optional **target_av** containing the complete target shot's audio, with the same canvas and total frame count. Replay preserves that audio. A video-only continuation produces silence. If you have voice references, you can first generate an AV latent from the new shot's prompt and references, then use its audio for continuation. Existing unmasked refinement workflows retain their usual behavior.

For a segmented second pass, connect the preceding shot's **refined Video Latent** to **previous** and the current shot's **upscaled AV Latent** to **target_av**. Enable **keep_target_video** and feed the result to the FL2VA or Ref2VA sampler in `input latent` mode. The mask locks the overlap during refinement, while the remaining frames start from the upscaled first pass. Trim the duplicate history before decoding the joined video.

To give the video VAE temporal context on both sides of each join, concatenate the video latents before decoding. Keep all of shot A. Use **LatentCut** on the `t` axis to skip the overlapping prefix of shot B, then append its new portion with **LatentConcat** on `t`. Repeat for subsequent shots. For N history frames, skip `2 + 5 × ((N − 5) / 17)` latent time steps. A 22-frame overlap uses 7 steps. Run **VAE Decode** on the full timeline and use the audio output of **Tela Join H3 Segments**. With Tela v0.5.20 INT8 weights, use an INT8 ConvRot video VAE for native first-pass rendering. Continuation and final decoding can use a separate ComfyUI-compatible FP16 video VAE.

## When to use Tela Segment Sampler 🐑

For direct video output, choose **Tela FL2VA Sampler** or **Tela Ref2VA Sampler**. Both V1 and V2 decode `images` and return `audio`, `video_latent` and `av_latent`. Connect the frames and audio to **Create Video**.

**Tela Segment Sampler** lets you select FL2VA or Ref2VA with V2 model, reference and settings nodes. It skips final video decoding and returns `video_latent`, `audio`, `av_latent` and `render_calls`. For continuation, connect `previous` from the same sampling stage and set `history_frames`. The output includes the overlap for downstream trimming, decoding and assembly.

[Open the two-segment Rooftop Chase example](example_workflows/Tela%20Segment%20Sampler.json). Select your local FL2VA weights, 8-step LoRA and FP16 video VAE for decoding. No source footage is needed. Both segments run for 124 frames. A’s `av_latent` feeds B’s `previous`. One integer controls both the history in B and the trim in **Tela Join H3 Segments**. The default 22-frame overlap gives a 226-frame MP4 at 24 fps (9.42 seconds). Try 5 or 39 frames to compare.

**Continue motion with fresh audio.** B defaults to `video_only`. Connect A’s video or AV latent to B’s `previous`. With Tela v0.5.20 or v0.5.21, shared model settings, drift control set to `off` or `anchor`, and Keep Audio disconnected, B automatically generates picture and sound in one render. The Audio VAE encodes silence for the overlap. Trim the overlap when joining and plan dialogue for the remaining frames.

Existing workflows need no rewiring. Older runtimes, different continuation models and Keep Audio still use a fixed soundtrack before the masked picture pass. Dynamic masks still run step by step. The new sampling path can produce different results with the same seed.

**Continue picture and sound.** Connect A’s `av_latent` to B’s `previous`, select `audio_video` and try 39 frames (1.625 s). Tela v0.5.20 or v0.5.21 locks the overlapping video and audio latents and generates the rest in one render. Use `audio_only` for a new picture with continuing sound. Both require the previous AV latent. Leave Keep Audio disconnected. Listen for changes in dialogue and music even when the latent overlap is exact. Refinement keeps this segment’s first-pass audio.

**Ref2VA voice references.** With a picture or guide video, single-render continuation accepts up to three voice clips, including in `audio_only`. Keep the same model settings for `audio_video`. Changing just the video VAE in `continuation_model` switches to a separate pass. You can still choose a different VAE for final decoding. On v0.5.19, with a separate continuation model, or with dynamic masks, audio history uses a fixed track and cannot share that input with voice references.

To review a first pass and upscale later, use H3 Engine or a separate storage node to save the untrimmed AV latent and original audio. For refinement, connect the upscaled AV latent to `samples` and the original audio to `original_audio`, then select `input latent`. See the [segment interface and output order](SEGMENT_API.md).

**Experimental drift control.** For a continuous shot, try `drift_control = anchor` under advanced options on first-pass continuations. Connect the first segment’s video or AV latent to each `anchor_latent`. Keep `previous` wired to the immediate predecessor. This gradually adjusts latent statistics in newly generated frames without extra renders. High strength can darken faces or add texture artifacts. Existing workflows default to `off`.

`dynamic` varies the history mask at each Euler step. `dynamic_anchor` also matches the first segment’s statistics. Both can change background details and cost nine native calls for an eight-step continuation on either version. Leave the opening segment and refinement on `off`. See [segment settings and cost](SEGMENT_API.md#drift_control).

**Share settings across segments.** The three-segment examples connect the shared canvas to **Tela Continuation Settings 🐑**. This controls the continuation mode, overlap, drift correction and trims for B and C. Each `previous` receives the immediately preceding segment. Both `anchor_latent` inputs can stay wired to A. Apply drift correction only to the first pass of B and C. Separate refinement uses the same continuation mode and overlap. To share only drift mode and strength, use **Tela Drift Control 🐑**.

## Attention in two-stage workflows

The advanced **Attention** control is available on both Tela samplers, for generation and latent refinement. `default` leaves the choice to Tela. With an explicit checkpoint, Tela v0.5.1 uses dense attention by default. `dense` explicitly disables Spark-H3, and `spark` enables it where the runtime can use it. Short sequences can still run with dense attention. [Tela CLI reference](https://github.com/sfumato-ai/tela/blob/v0.5.1/docs/cli.md#L714-L715)

**Two-stage speed test.** Windows V9, RTX 5080, Tela v0.5.1 and an 8 GB Tela budget. The same Ref2VA workflow generated 107 frames at 24 fps, then upscaled the 864 × 480 latent to 1152 × 640. Stage 1 used Pika Ref2VA with `pika_6`. Stage 2 used TaoMate with Euler, 3 steps and 0.2 denoise. Both stages used the attention mode shown. The table averages two seed pairs, with the run order reversed for the second pair.

| Attention | Stage 1 DiT | Stage 2 DiT | Full workflow |
| --- | ---: | ---: | ---: |
| `dense` | 29.3 s | 28.0 s | 118.0 s |
| `spark` | 28.4 s | 23.1 s | 102.3 s |

Spark saved **15.7 seconds on average, about 13% end to end**. Stage 2 showed the larger DiT improvement. Stage 1 timings varied across the two pairs.

## Sampling settings

FL2VA and Ref2VA let you choose the sampler and scheduler independently for generation and latent refinement. Existing workflows keep their saved settings when the new controls are left at their defaults.

| Sampler | Good starting point | Trade-off |
| --- | --- | --- |
| `euler` | Base H3 generation or partial refinement. The TaoMate example uses 3 steps and 0.2 denoise in the second pass. | Most flexible starting point. Base generation generally takes more steps than a matching acceleration adapter. |
| `lcm` | An adapter that calls for LCM. | Use the step count and sigmas recommended for the adapter. |
| `pika_6` | The matching Pika FL2VA or Ref2VA LoRA. | Fixed LCM preset with 6 steps and 1.0 denoise. |
| `piflow` | Supported for pi-H3 adapters. | [Tela pi-H3 example](https://github.com/sfumato-ai/tela/blob/v0.5.1/docs/cli.md#L450-L465) |
| `res_multistep` | A matching adapter such as LightX2V Ref2V 4-step. | Select it through **KSamplerSelect** on a Tela ABI 5 runtime. |

### Custom scheduler and connections

- **Scheduler** is in the sampler’s advanced controls. Start with `default` for a matching acceleration adapter. Choose a ComfyUI scheduler such as `simple`, `karras`, or `exponential` to try another schedule without loading a second model.
- **Sigmas** accepts **Manual Sigmas** or any compatible ComfyUI `SIGMAS` output. The input overrides **Scheduler**, **Steps**, and **Denoise**. Use a strictly decreasing sequence in `[0, 1]` that ends at `0`.
- **Sampler Override** accepts **KSamplerSelect** set to `euler`, `lcm`, or `res_multistep`. Use `res_multistep` with a Tela ABI 5 runtime and a LoRA trained with that sampler. It supports single-pass and `pin` windowing. A long guided render may select `average` automatically. Use a shorter clip, a single pass that fits in VRAM, or a supported sampler such as Euler. Select `piflow` directly in the Tela node for pi-H3. [Tela sampler and windowing reference](https://github.com/sfumato-ai/tela/blob/v0.5.8/docs/cli.md#long-videos--context-windows)
- **Audio Shift** applies to generation and latent refinement. Its default is `3.0`, including when a saved workflow has no Audio Shift input.

### Live preview and VRAM

- **Live Preview** is off by default. Enable it in `empty latent` mode on Tela ABI 4 or 5 to show **Preview Refresh Interval** (default 1 s), **Preview Long Edge** (256 px), **Preview Frames** (1), and **Preview Decoder**. Set **Preview Frames** above 1 to play a silent animated preview and reveal **Preview Playback FPS** (12). Each update previews the current sampling window.
- **Latent2RGB** is the default preview decoder. For a short CPU-decoded preview with the Tiny VAE, place `taeh3.safetensors` in `models/vae_approx` and select it under **Preview Decoder**. The decoder falls back to Latent2RGB when the Tiny VAE is unavailable.
- **VRAM Budget** defaults to `auto` and offers `24gb` and `32gb`. **Custom VRAM Budget** accepts values such as `7230mb` and overrides the menu when filled in. Selected Windows jobs passed at `3gb` or `4gb`. Lower VRAM budgets can increase system RAM use. The `3gb` test on an RTX 3060 Linux instance with 24 GiB of system RAM ran out of system memory. ComfyUI's reference encoding and VAE decoding have their own memory use.

**System requirements.** DGX Spark (Linux ARM64), Windows x64 or Linux x86_64 with a CUDA-capable NVIDIA GPU and compatible driver. [Sfumato Tela project](https://github.com/sfumato-ai/tela)

### Model residency

Click **Check Runtime** and look for `Model residency`. `Available in Automatic mode` means the worker can reuse models between jobs. Whether a model is currently loaded depends on previous jobs and available memory. `One-shot` means each job starts a separate process. The reason appears in parentheses.

Before each render the plugin checks for loaded ComfyUI models and frees memory on the resident worker’s GPU. The sampler reuses VAEs within a segment, then releases its local references. The plugin does not keep a global copy of the text encoder.

For Tela v0.5.19 through v0.5.21 with a compatible ComfyUI memory manager, **Automatic** (default) keeps the video sampler’s worker and model between jobs when VRAM permits. **Release After Run** closes the worker after each sample. Older workflows using `Follow Server Default` now use Automatic. If you previously set `MIE_TELA_RESIDENCY=release`, select Release After Run in the workflow.

ComfyUI may reclaim VRAM to load the text encoder, upscaler or VAE. If Tela does not confirm release within 15 seconds, the plugin logs `Could not park Tela; closing worker` and shuts down the worker. The next sample reloads the model. Check the final job status if you see this warning. If each segment waits for memory reclamation, try **Release After Run**.

For V2, set **Model Residency** on **Tela Runtime Settings** and connect its **Options** output to both sampler stages. V1 exposes it under the sampler's advanced controls. The selection is saved with the workflow. Older runtimes and unsupported ComfyUI memory managers use one process per sample.

ComfyUI's **Unload Models and Execution Cache** also releases the plugin's worker, regardless of the open workflow. A running sample finishes and saves its output before the worker exits. Third-party nodes that allocate GPU memory outside ComfyUI may still report an out-of-memory error before Tela can release. You can queue the workflow again after the release.

### Host memory and performance tips

Expand the advanced controls on **Tela Runtime Settings**. Both stages can share the same `options` chain. When these inputs are absent, generation uses the runtime defaults and environment overrides.

| Option | When to use it |
|---|---|
| **Preload Codecs** | For generation and native upscaling, `default` respects Tela’s configuration, including `TELA_PRELOAD_CODECS`. Select `on` to ask Tela to retain its text encoder and VAEs in system RAM. Select `off` to disable preloading. ComfyUI manages its own encoders and VAEs separately. |
| **RAM Budget** | `auto` or an empty field respects Tela’s configuration, including `TELA_RAM_BUDGET`. Enter a value such as `48gb` or `49152mb` to set a system memory budget for Tela. Leave memory for ComfyUI and the OS. **VRAM Budget** controls GPU memory separately. |

**Independent refinement (`input latent`) and replay during continuation** rely on ComfyUI for text encoding and other operations. **RAM Budget** applies only to Tela. **Preload Codecs** cannot keep the text encoder or VAEs loaded by ComfyUI resident in system RAM.

Since 0.18.1, replay automatically disables Tela codec preloading even when the environment enables it. If you see [tokenizer not found](https://github.com/MieMieeeee/ComfyUI-Mie-Tela/issues/10) on 0.18.0, set Preload Codecs to `off` for refinement until you update.

**Reading the logs.** After sampling, check the ComfyUI console for `Memory summary`. It shows only the metrics Tela reported for that run.

- `file-backed weights` measures weights mapped from the model file. Actual disk reads depend on the OS cache. If disk activity stays high and you see `OFF(branch_lora)` on INT8, try `auto` in **Tela Add LoRA**. The bundled examples now use `auto`. Previously saved workflows retain their choices.
- `text encoder evictions` counts evictions from GPU memory. These can happen even when the encoder stays in host RAM. If you see `preload_codecs degraded to disk`, check available memory and RAM Budget. If you see `heap_host_pageable`, GPU transfers may slow down. Try disabling preloading and compare render times.

### Windows results and recommendations

**Start with LoRA `auto`, Preload Codecs `default` and RAM Budget `auto`.** If an older workflow saved `branch`, select `auto` in **Tela Add LoRA** to opt in. With stacked LoRAs, even one remaining `branch` adapter can keep the fused INT8 kernels disabled.

To investigate [Issue #9](https://github.com/MieMieeeee/ComfyUI-Mie-Tela/issues/9), we rendered a short ink-wash kitten clip on Windows V9 with an RTX 5080 16 GB and Tela v0.5.20 cu128. We used FL2VA Pruned INT8 ConvRot, Pika FL2VA at strength 1.0, `pika_6`, seed 77, 320 × 192, 22 frames and an `8gb` VRAM budget.

| Run | LoRA | Preload Codecs | RAM Budget | Node time | DiT time | Observations |
|---|---|---|---|---:|---:|---|
| 1 | `branch` | default | auto | 27.32 s | 17.8 s | Cold start, 11.85 GiB of file-backed weights |
| 2 | `auto → fold` | default | auto | 16.40 s | 4.3 s | Reconfigured in the same process, 0 GiB of file-backed weights |
| 3 | `auto → fold` | on | 56gb | 46.06 s | 14.9 s | Reconfigured, reported `heap_host_pageable` |
| 4 | `auto → fold` | on | 56gb | 12.79 s | 9.4 s | Changed prompt, reused engine, same warning |
| 5 | `auto → fold` | off | auto | 28.94 s | 4.4 s | Restored the original prompt and removed the custom RAM budget |
| 6 | `auto → fold` | default | auto | 7.73 s | 4.4 s | Restored defaults |

These runs were sequential. Loading, reconfiguration and cache hits affect node time. Run 2 also enabled `quant_norm` and `swiglu_quant`, so disk activity alone cannot explain the difference. Tela still controls file mapping on Windows. **Preloading can slow down a render.** Compare several prompts with each configuration and record startup and subsequent runs separately.

With the same seed, the kitten’s final pose differed slightly between `branch` and `fold`. In a separate comparison, `auto` and manual `fold` produced pixel-identical results across 22 frames. We also verified Ref2VA refinement with TaoMate and tested Pika + Character Swap together, FL2V Turbo and Ref2V Turbo. These results cover Windows only.

## Install on Windows

1. In the **Mie V9 launcher** or **ComfyUI Manager**, install from the Git URL [QingZHANG92/ComfyUI-Mie-Tela-Dgx-Spark](https://github.com/QingZHANG92/ComfyUI-Mie-Tela-Dgx-Spark.git). The manager runs the plugin’s install script. Depending on your Manager settings, it may run during the next ComfyUI startup.
2. The installer downloads and verifies the approved official Windows x64 package, currently **v0.5.21 (cu128)**. Installed runtimes are stored by version under `.runtime/`.
3. Start ComfyUI, add **Tela Check Runtime 🐑**, and click **Check Runtime**. The node checks the installed files and launches Tela to verify CUDA on the current ComfyUI server. If the runtime is missing, open **Update Tela** for download and installation options. When it reports **Runtime ready**, import an example workflow and select your models and references.

For a manual Git installation, clone the plugin into `ComfyUI/custom_nodes` and run `python install.py` from the plugin folder using ComfyUI’s Python. For a standard Windows portable layout, use the following command from the plugin folder.

```powershell
..\..\..\python_embeded\python.exe install.py
```

### If the automatic download is slow or fails

1. If Python reports a TLS error or the download stalls, end the current attempt and download `tela-windows-x86_64.zip` for a version supported by your installed plugin. The unsuffixed archive is the cu128 build. The Quark Drive mirror is updated with new Windows and Linux packages. [Tela v0.5.21 release](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21) · [Quark Drive offline packages](https://pan.quark.cn/s/bdd6b7526ce2)
2. Place the intact ZIP in the **plugin root**, next to `install.py`. Leave files from the failed attempt alone.
3. Restart ComfyUI. For a first offline installation, use **v0.5.21 cu128** with the exact filename above. Startup checks the archive against approved SHA-256 hashes and keeps an existing working managed installation. To upgrade or switch to cu134, use **Tela Check Runtime 🐑 → Update Tela**.

## Install on Linux x86_64

1. Install the plugin with **ComfyUI Manager** or clone it into `ComfyUI/custom_nodes`. For a manual installation, activate ComfyUI’s Python environment and run `python install.py` from the plugin directory.
2. A fresh installation downloads and verifies **Tela v0.5.21 (cu128)**. For offline installation, place the v0.5.21 `tela-linux-x86_64.tar.gz` archive intact next to `install.py` and restart ComfyUI. Use the same offline steps if your Python environment reports a TLS certificate error. [Tela v0.5.21 official release](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21) · [Quark Drive offline packages](https://pan.quark.cn/s/bdd6b7526ce2)
3. Add **Tela Check Runtime 🐑** and click **Check Runtime** to verify CUDA before running a workflow.

### Use a local runtime

**Check Runtime** only checks the current environment. Open **Update Tela** to choose an installation method. Review the current and target versions before confirming. Select **Cancel** or let the 3-minute prompt expire to keep the current runtime. Selections stay on the server and are not shared with workflows.

- **Install / update** downloads the latest approved version for your selected CUDA build. Use this for a first install or routine updates.

- **Import archive** uploads an official Windows x64 ZIP or Linux x86_64 TAR.GZ from your browser, including over LAN. Choose a [listed package](runtime_release.json) for the server OS. SHA-256 identifies the version and CUDA build. The plugin verifies the runtime before activating it. The original browser file is preserved. The startup installer still removes archives it consumes from the plugin folder after a successful install.
- **Choose tela.exe** on Windows or **Choose tela** on Linux uses an extracted or self-built runtime in place. Open ComfyUI via localhost on the server desktop. Choose a trusted `bin/tela.exe` or `bin/tela` and confirm. Keep the directory, libraries and assets in place. The plugin checks version, ABI, assets and CUDA. **Disconnect** restores automatic selection without deleting files.

For headless servers or Linux without Tk, set `TELA_EXECUTABLE` to the executable before starting ComfyUI. It takes precedence over the picker. Manage updates yourself while a manual runtime is selected.

**DGX Spark (Linux ARM64)** has passed local build and inference tests. See [Build and switch versions](#build-and-switch-versions). Other ARM64 hardware remains untested. The executable and libraries must match the server OS, architecture and supported ABI. The Windows builds of Tela 0.5.20 and 0.5.21 use `tela.dll` for the H3 engine.

## Update Tela on x86_64

The upstream runtime changed its license in Tela v0.5.2. See the terms for the version you run. [Tela v0.5.1 license](https://github.com/sfumato-ai/tela/blob/v0.5.1/LICENSE) · [Tela v0.5.8 BSL 1.1 license](https://github.com/sfumato-ai/tela/blob/v0.5.8/LICENSE)

On Windows x64 and Linux x86_64, **Update Tela** lets you select a CUDA build and defaults to the active one. New installations start with cu128. To select cu134, the NVIDIA driver must report CUDA 13.0 or later (R580+). The plugin checks the driver before downloading and verifies that the new runtime can initialize CUDA before activating it. For an offline cu134 update, place the matching archive in the plugin root (`tela-windows-x86_64-cu134.zip` or `tela-linux-x86_64-cu134.tar.gz`), select cu134 and click **Install / update**. [Official Tela archives and driver requirements](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21)

Click **Update Tela** in **Tela Check Runtime 🐑**, or run `python install.py --update` from the plugin directory, to install the newest release approved for your platform in the plugin manifest. New Tela versions become available once the plugin's manifest includes them. Routine ComfyUI Manager updates keep the selected runtime while it remains approved. Switching runtime versions causes workflows to rerun and can change the result for a fixed seed.

Click **Restore Previous Version** if a workflow stops working after an update. The selection persists after restart, and **Update Tela** can activate the newest compatible version again. ComfyUI continues an update if you close the browser. Reopen the page and click **Check Runtime** to see the progress or active version.

If you already have the newest approved archive, place it next to `install.py` and click **Update Tela**. The installer reuses the file when its SHA-256 matches the manifest. Archives outside the manifest stay in place. To manage Tela manually, extract an approved official package and set `TELA_EXECUTABLE` to its executable before starting ComfyUI.

### Which runtime does the sampler use?

**Check Runtime** shows the executable used for sampling. The plugin checks `TELA_EXECUTABLE` first, then the local picker selection. On x86_64 it next checks a shared installation, the managed `.runtime/` directory, the legacy local installation and finally `PATH`. Set `TELA_HOME` to a shared root or place `tela-runtime/` beside the model library. For example, an `active.json` containing `{"active":"v0.5.21"}` selects the `tela-v0.5.21/bin/` subdirectory.

Regular updates and rollback are unavailable for explicit and shared installations. Manage those versions at their source. The command-line installer only manages the plugin's own copy. Named Persona Packs are read from `TELA_MODELS/refmods/`, defaulting to `~/.tela/models/refmods/` when the variable is unset.

To reclaim disk space, close all ComfyUI instances using this plugin. In the plugin directory, run `python install.py --cleanup` to preview candidates. Review the list before running `python install.py --cleanup --apply`. Cleanup keeps the active and rollback versions and the newest installed version of each CUDA build. It removes only retired installations with matching records and extraction leftovers marked by the installer. Unrecognized folders stay in place.

### Windows validation

Windows V9 GPU tests on Tela v0.5.20 covered joint continuation and dynamic masks. With 39 history frames in a 141-frame canvas, joint continuation used one render and both latent prefixes matched the previous segment’s tails exactly.

Tela v0.5.19 passed Windows V9 GPU tests for FL2VA, Ref2VA, two-stage sampling, and first-stage live previews. Both Windows CUDA builds can be installed side by side and restored through **Restore Previous Version**.

On Linux x86_64, plugin v0.10.0 passed the AV Latent two-stage test on ComfyUI V9 with an RTX 3080 and Tela v0.5.8 (cu128). Ref2VA generated a 320 × 192 clip, and FL2VA refined the upscaled AV Latent at 480 × 288. Both clips had 22 frames at 24 fps, and their decoded 32 kHz PCM audio matched byte for byte.

**Check Runtime** reports the active executable, library, ABI, and CUDA status. Saved workflows keep their connections and values. On ABI 4, workflows with `vae_tileshare` enabled use standard INT8 decode.

The legacy **Tela Render 🐑** node needs `ffmpeg` and `ffprobe` on ComfyUI’s PATH.

### Linux GPU tests · RTX 3060 12 GB

Tested **Tela v0.5.20 cu128, H3 ABI 5** on native Linux x86_64 with ComfyUI V9 (0.44.2) and 24 GiB of system RAM. We selected local model paths and checked the exported MP4s for frame count, video and audio. The table lists the actual test sizes. Both Linux builds passed checksum, extraction, ABI and CLI checks under WSL2. The GPU results below cover cu128 only.

| Workflow | Settings | Output |
| --- | --- | --- |
| Three segments with audio and video continuation | Pika 6, three 90-frame segments, 39-frame overlap at each join | 384 × 224, 192 frames, 8 s |
| Audio-only and video-only continuation (separate runs) | Pika 6, three 56-frame segments, 22-frame overlap, Release After Run | 320 × 192, 124 frames, 5.167 s video and 5.142 s audio |
| Three segments with separate refinement | Same lengths and overlaps, `anchor` enabled, three TaoMate steps | 768 × 448, 192 frames, 8 s |
| Turbo native upscale | `3+1` starting at 384 × 224 | 768 × 448, 39 frames, 1.625 s |
| Turbo native upscale, larger canvas | `3+1` starting at 960 × 544 | 1920 × 1088, 141 frames, 5.875 s |
| Ref2VA frame pins | Two 39-frame segments with a three-frame overlap | 480 × 288, 75 frames, 3.125 s |

ComfyUI ran the **Turbo 3+1** example starting at 960 × 544 in about **7 min 15 s**. The highest reading for total GPU memory use was **11,399 MiB**, sampled every two seconds. These are results from one run. Speed and memory use vary by system.

Audio and video continuation took one render per first-pass segment. We exported the first pass from the same `anchor` cache used for refinement. The two soundtracks matched byte for byte after decoding to 32 kHz PCM. Both three-segment workflows used one INT8 ConvRot Video VAE file. Their default canvases are larger. To reproduce the smaller test, set the shared canvas to 384 × 224 and 90 frames. For separate refinement, also set all three upscale nodes to 768 × 448.

**Audio duration in short segments.** H3 uses 40 audio latent steps per second. At 24 fps, 56 frames span 93⅓ steps. Using 93 steps shortens the audio by about 8.3 ms per segment. Both 56-frame tests produced a soundtrack about 25 ms shorter than the video. For precise timing, choose segment lengths such as 39, 90 or 141 frames that fit both the H3 video grid and the 40 Hz audio grid. Try a 39-frame overlap when the segment is longer than 39 frames.

The test machine stored weights on local disk and used `H3_HOST_RAM_MB=18432` and `H3_HOST_PIN_LIMIT_MB=8192`. Tela may stream some weights from disk when system memory is tight. See [Model residency](#model-residency) if VRAM release repeatedly times out.

## Nodes

| Node | Use |
| --- | --- |
| **Tela Check Runtime 🐑** | Click **Check Runtime** to check the installed files, launch Tela, and verify CUDA. |
| **Tela Image 🐑** | Generate a still with MiniMax H3 Image. Select a 2D Image VAE and connect the `IMAGE` output to **Save Image**. |
| **Tela FL2VA Sampler 🐑** | Text-to-video and keyframe generation. Connect an optional `First Frame` or `Last Frame`. |
| **Tela Ref2VA Sampler 🐑** | Multimodal reference-to-video. Connect ordered reference images, a guide video, and reference audio. |
| **Tela Segment Sampler 🐑** | Returns video latent, audio, AV latent and the render call count. The output retains the overlap for trimming and decoding after assembly. |
| **Tela Continuation Settings 🐑** | Calculates both trims from the shared canvas. Controls continuation mode, history length and drift correction across segments. |
| **Tela Add LoRA 🐑** | Selecting a file adds another row. Each row has its own strength (−10 to 10, default 1) and application mode. |

Both samplers support `empty latent` for generation and `input latent` for refinement. Connect the decoded `IMAGE` frames and `AUDIO` to **Create Video** at 24 fps, then connect it to **Save Video**. With VideoHelperSuite, set **Video Combine** to 24 fps and enable `save_output` to save to ComfyUI’s output folder. Use `video_latent` for upscaling or another sampling stage.

Select a model, a **Text Encoder**, a **Video VAE**, and an **Audio VAE**. For `input latent`, select a Video VAE that ComfyUI can load. The default VRAM budget is `auto`.

**INT8 TileShare** is available in `empty latent` mode on Tela v0.4.8 (ABI 2). It defaults to off. Enabling it changes how Tela processes neighboring tiles and may make tile boundaries visible. With an ABI 4 or 5 runtime, V2 reports the unsupported selection at sampling time. The original samplers use the standard INT8 decoder in this case.

**Force Single Pass** defaults to off. Enable it in `empty latent` mode to sample the entire clip in one window at the selected VRAM budget. If the render runs out of VRAM, raise the budget, reduce the resolution or frame count, or turn this option off to allow automatic windowing. The console logs report when Tela switches to windows and whether it used separate prompts.

## Connect references and LoRAs

- **LoRA**. Connect **Tela Add LoRA 🐑** to **Tela H3 Models** (V2) or the V1 sampler. Select another file in the last empty row to add it. Choose `none` to remove a row or set its strength to `0` to mute it without losing its settings. Existing chains still work. The node appends its rows in order after the incoming `stack`. Leave `lora_stack` empty to skip LoRAs. For `pika_6`, select the matching Pika FL2VA or Ref2VA adapter. This preset fixes the step count at 6 and denoise at 1.0.
- **LoRA application mode**. New nodes default to `auto`. For each stage, the plugin reads the base checkpoint’s Safetensors header and selects `fold` for recognized INT8 or BF16 models and `branch` for prequantized INT4, NVFP4 or unknown formats. It logs each automatic choice. This works for generation, refinement and still images. Saved manual choices stay unchanged. Select `ref` explicitly for reference-only adapters.
  - `fold` merges weights at load time. It can increase startup time but keeps [Tela’s fused INT8 kernels](https://github.com/sfumato-ai/tela/blob/v0.5.20/docs/cli.md#L592-L610) available. `branch` computes the LoRA separately during inference. The two modes can produce different results, so keep the original mode when reproducing a previous render.
- **Images**. FL2VA uses **First Frame** and **Last Frame** for the opening and closing frames. In Ref2VA, connect **Add Reference Picture** to reveal the next socket, up to **nine** images. Connected images are numbered from `<Picture 1>` onward.
- **Video and audio**. **Reference Video (Ref2VA)** takes one guide, referenced as `<Video 1>`. The sampler reads the frame rate from a `VIDEO` input and converts the guide to 24 fps. For VideoHelperSuite `IMAGE` batches, set **force_rate** to 24 when loading footage at another frame rate. **Reference Audio (Ref2VA)** requires a picture or guide video. With a Tela ABI 5 runtime in `empty latent` mode, connect the first clip to reveal sockets for up to three standalone references. With images alone, they map to `<Audio 1>` through `<Audio 3>` in socket order. One external clip replaces the guide video's soundtrack. With multiple external clips, a retained guide soundtrack can take the first audio number.
- **Ref2VA frame locks**. Connect **First Frame (Ref2VA)** or **Last Frame (Ref2VA)** on the original sampler, or **First Frame** and **Last Frame** on **Tela Ref2VA References** for V2. In `empty latent` mode, Tela pins the supplied endpoints after the ordinary reference pictures. The nine-picture limit applies to ordinary references, and their `<Picture 1>` onward numbering stays the same. You can also connect a guide video or select an existing **Persona Pack** by name or path. First-pass frame locks require Tela v0.5.1 or newer. Use v0.5.8 or newer to combine them with ordinary reference pictures in the first pass. In `input latent` mode, ComfyUI adds the endpoints as H3 guides alongside the ordinary references. **Persona Pack** applies only to first-pass generation with frame locks.
- **Keep Audio**. In `empty latent` mode, both FL2VA and Ref2VA use this socket for a fixed soundtrack. Disconnect it to generate audio from multiple standalone references. In `input latent` mode, both samplers ignore this socket.

The plugin accepts one guide video. Tela v0.4.8 and v0.5.1 support one standalone reference clip through the plugin.

## Model files

The nodes use ComfyUI’s model folders and any extra folders defined in `extra_model_paths.yaml`.

Both samplers let you select registered weights under **Text Encoder**, **Video VAE**, and **Audio VAE** using the recommended filenames below. In `input latent` mode, ComfyUI encodes references and decodes output frames. The two-stage example uses the same INT8 ConvRot Video VAE for both passes. If ComfyUI fails to load it during refinement, select `minimax_h3_video_vae_fp16.safetensors` in the second sampler. A separate **VAE Decode** node uses the VAE connected to it.

| ComfyUI folder | File |
| --- | --- |
| `diffusion_models` | A Tela-compatible H3 FL2VA or Ref2VA video checkpoint. The examples use Pruned INT8. |
| `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors` and `minimax_h3_audio_vae_fp32.safetensors`. |
| `loras` | Match Pika to FL2VA or Ref2VA. The three-segment examples use Pika FL2VA, with TaoMate for separate refinement. For native upscaling, start with Pika FL2VA (4+2). The Turbo 3+1 example uses FL2VA Turbo 8. |
| `latent_upscale_models` | `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors` for the two-stage workflow. |

### Choosing weight formats

These choices apply to **Tela v0.5.20**. The smallest option minimizes download size. The recommended option uses weights tested with this plugin. Sizes are approximate decimal GB per file.

| Component | Smallest option | Recommended | Other formats and limits |
| --- | --- | --- | --- |
| FL2VA / Ref2VA checkpoint | Sfumato INT4, ~11.8 | Pruned INT8 ConvRot, 20.97 | Compatible H3 BF16 and Blackwell NVFP4 (~12.83) are also supported. |
| H3 Image checkpoint | Sfumato INT4, ~11.79 | Pruned INT8 ConvRot, 20.98 | Use image-specific weights. BF16 and Blackwell NVFP4 (~12.84) are also available. |
| H3 Qwen3-VL 32B text encoder | INT4/W4A8, 14.73 | INT8 ConvRot, 27.14 | Compatible BF16 and NVFP4/AWQ (15.69) are supported. Prefer Blackwell for NVFP4. |
| Video VAE | Full INT8 ConvRot, 2.81 / 3.17 | Same | FP16 (5.21) is an alternative. Decoder-only files cannot encode references. |
| Audio VAE | Official FP32, 0.61 | Same | No verified 8-bit or 4-bit replacement. |
| 2D image VAE | FP16, ~1.17 | MiniMax H3 Image FP16 | Tela also supports [Ostris FP16](https://huggingface.co/ostris/ostris_h3_image_vae). |

**One video checkpoint, text encoder and both VAEs** take about 30.3 GB with both large models in INT4, 32.3 GB with both in NVFP4 on Blackwell, 42.7 GB with an INT4 checkpoint and INT8 text encoder, or 51.9 GB with both in INT8. These are disk estimates excluding LoRAs. VRAM requirements vary by workflow.

- For 4-bit models, choose complete Tela-compatible [Sfumato INT4](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) or [NVFP4](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4) checkpoints. Tela detects the format automatically. INT4 defaults to W4A8. NVFP4 checkpoints require sm_120 / sm_121. Use `branch` LoRAs on prequantized checkpoints. Neither `fold` nor pi-H3 DWD overlays work on them. A matching bit depth alone does not establish compatibility.
- **For independent refinement or segment continuation**, keep the INT8 ConvRot text encoder. On Windows V9 with an RTX 5080, Sfumato INT4 checkpoints with this encoder passed Pika 6 generation, 39-frame audio/video continuation and TaoMate refinement for both FL2VA and Ref2VA.
- **An INT4 checkpoint and INT4 encoder** worked together for both first passes, FL2VA native 3+1 upscale and H3 image editing. ComfyUI loads the encoder for independent refinement and replay-based continuation. Our V9 build misidentified the Sfumato INT4 encoder as Mistral. If you see `json.loads(None)`, switch the encoder to INT8 and keep the INT4 checkpoint.
- **Check the 4-bit layout.** Tela rejected the ComfyUI Pruned NVFP4 and W4A8 Mixed video checkpoints we tested. On the RTX 5080, the [Comfy-Org NVFP4 AWQ text encoder](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/text_encoders) with Sfumato INT4 checkpoints passed both video first passes, audio/video continuation, independent refinement and image editing.
- On the RTX 5080, the [Sfumato FL2VA NVFP4 checkpoint](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4) and NVFP4 AWQ encoder also passed Pika 6 generation, audio/video continuation and independent refinement. We did not test NVFP4 Ref2VA or Image checkpoints.
- The 2.81 GB and 3.17 GB full INT8 video VAEs share a filename. Choose one. Both passed image editing, native upscale, Ref2VA continuation and independent refinement. Size estimates above use the 3.17 GB file. The upstream video VAE `int4` setting controls decoder computation. This plugin does not expose it and requires no separate INT4 VAE. See the [Tela weight guide](https://github.com/sfumato-ai/tela/blob/v0.5.20/README.md) and [CLI options](https://github.com/sfumato-ai/tela/blob/v0.5.20/docs/cli.md).

## Example workflows

Start with the V2 examples. One V1 starter workflow remains for each of FL2VA and Ref2VA. Saved V1 workflows still work. All **Tela Add LoRA** nodes in the examples use `auto`. To reproduce an earlier example, set **Apply Mode** back to `branch` on the corresponding LoRAs.

### Tela v0.5.20 · Bakery courier

Both three-segment examples use one **H3 INT8 ConvRot Video VAE** file. The model settings pass its path to Tela. On the right, `VAELoader` opens the same file for ComfyUI to decode the joined video latent. If you change the filename, update both passes and the loader. Older ComfyUI builds that cannot read the quantized VAE can use FP16 for decoding. The 3D-Conv upscaler is a separate model.

Both three-segment examples pair the Pika FL2VA LoRA with `pika_6` for the first pass (six steps, denoise 1). Use `off` or `anchor` for drift control. To try `dynamic` or `dynamic_anchor`, select an Euler-compatible LoRA and switch all three first-pass samplers to Euler.

Each 124-frame segment spans 37 video latent time steps. B and C each skip 12 steps for the 39-frame overlap and append the remaining 25 steps (85 frames). At 24 fps, each audio trim skips 1.625 seconds and keeps about 3.542 seconds. The settings node on the left calculates both trims.

- [Three-segment continuation](example_workflows/Tela%20Segment%20Continuation.json) defaults to `audio_video`. Change **Tela Continuation Settings** once for both B and C. Use `video_only` to continue motion or `audio_only` to continue sound with fresh pictures and no drift controls. Three 124-frame segments with 39-frame overlaps yield 294 frames (12.25 s). Video and audio trims follow the overlap.
- [Three segments with separate refinement](example_workflows/Tela%20Segment%20Two%20Stage.json) starts with `anchor`. The three-step TaoMate pass keeps each segment’s original audio. All three upscale nodes automatically double the width and height selected in **Video Settings**.
- [Pika 4+2 native upscaling](example_workflows/Tela%20Pika%20Native%20Upscale%20V2.json) connects **Tela Native Upscale Settings** to the V2 sampler’s `options`. Select `M+N` to set the step counts before and after upscaling. Mode `denoise` completes the sampler’s full schedule before refining at `refine_denoise`. Set `off` to render at the original size. Use `empty latent` and leave the sampler’s denoise at 1. Both stages share the model and LoRAs.

Both upscale examples need H3 3D-Conv weights under `models/latent_upscale_models`. Use separate refinement to reuse a saved AV latent or switch models between passes.

**What controls the native step count?** The [Pika native upscale workflow](example_workflows/Tela%20Pika%20Native%20Upscale%20V2.json) uses [LMS FP16](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/blob/main/docs/latent-upscaler.md). Put the weights in `models/latent_upscale_models` or select another compatible H3 3D-Conv upscaler. Connect a separate acceleration LoRA matching the FL2VA or Ref2VA checkpoint.

- `M+N` splits one schedule. Run `low_res_steps`, upscale the latent, then run `high_res_steps`. Both counts must be positive integers. Their sum replaces the sampler's steps, up to 100. For older workflows using the removed `2+1` or `3+1` presets, select `M+N` and enter 2 and 1 or 3 and 1 respectively.
- For `pika_6`, keep the default scheduler and choose six steps in total, such as 4+2 or 5+1. For a custom `SIGMAS` input with Euler or another compatible sampler, provide M+N+1 values ending at zero.
- The advanced `split_sigma` setting defaults to 0, preserving the schedule. A manual value changes the transition and rebuilds the remaining schedule. Leave it at 0 for Pika or custom sigmas.
- `upscale_only` finishes sampling and upscales without further sampling. `denoise` adds refinement after the full schedule and upscale. `off` disables upscaling.

**Images.** Choose the H3 Image diffusion model, the Qwen3-VL text encoder and the H3 2D Image VAE. The example uses `minimax_h3_image_pruned_int8_convrot.safetensors`, `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` and `minimax_h3_image_vae_fp16.safetensors`. It renders at 2048 × 2048 with an `8gb` VRAM budget and Auto steps. [Tela H3 Image workflow](example_workflows/Tela%20H3%20Image.json)

**[Image editing workflow](example_workflows/Tela%20H3%20Image%20Edit.json)** also needs a full H3 video VAE to encode references. In **Tela Image**, set **Video VAE** directly below **Image VAE** to INT8 ConvRot or FP16. Keep the 2D **Image VAE** for decoding. Text-only generation ignores Video VAE. Older workflows default to `auto`, which uses Tela's own model lookup. Select the file explicitly for custom folders or renamed files.

In **Load Image** on the left, upload the blue teapot saved by the previous example or choose your own photo. Match its aspect ratio using multiples of 32 for both dimensions. The example uses 2048 × 2048 and a fixed seed of 314159.

> In `<Picture 1>`, change the teapot from blue to bright red. Keep everything else unchanged.

For your own image, describe the object, the change and what to preserve. The node numbers up to nine pictures in connected socket order. It regenerates the entire image using the reference, so details outside the requested edit can also change.

[![The loaded blue teapot, Tela Image edit prompt and red teapot result in ComfyUI](assets/tela-h3-image-edit.png)](assets/tela-h3-image-edit.png)

### Video sampling examples

| Workflow | What it demonstrates |
| --- | --- |
| [FL2VA generation V2](example_workflows/Tela%20FL2VA%20Sampler%20V2.json) | Generate and save a clip from text. Connect a first or last frame if needed. |
| [FL2VA live preview and VRAM budget V2](example_workflows/Tela%20FL2VA%20Preview%20and%20VRAM%20Budget%20V2.json) | Try the `7230mb` custom budget. Set **Preview Frames** above 1 for an animated preview. |
| [Ref2VA multimodal references V2](example_workflows/Tela%20Ref2VA%20Sampler%20V2.json) | Stack Pika and a character swap LoRA in one node. Connect two images, a guide video and a soundtrack through **Keep Audio**. |
| [Ref2VA with three audio references V2](example_workflows/Tela%20Ref2VA%20Three%20Audio%20References%20and%20Sampler%20Override%20V2.json) | Use `res_multistep`, custom SIGMAS and the matching Ref2V four-step LoRA. |
| [H3 two-stage upscaling V2](example_workflows/Tela%20H3%20Two%20Stage%20V2.json) | Run Pika Ref2VA, upscale the AV Latent with the H3 3D upscaler and refine with TaoMate FL2VA. The final video keeps the first-pass audio. |
| [Ref2VA first and last frames with two-stage upscaling V2](example_workflows/Tela%20Ref2VA%20First%20and%20Last%20Frames%20Two%20Stage%20V2.json) | Use two picture references in both passes and lock the first and last frames in Stage 1. The first and last frame crops follow the canvas. Upscale the AV Latent from 544 × 960 to 1088 × 1920 before refinement, keeping the first-pass audio. Requires Tela v0.5.8 or newer. |

After importing, select the model files and reference media available on your machine. For a new video size, use dimensions divisible by 32 and a frame count of `17 × n + 5`.

### Two-stage wiring

1. **Stage 1.** Connect **Empty MiniMax H3 AV Latent** to **Tela Ref2VA Sampler V2 🐑** and select `empty latent`. The example uses `pika_6`, denoise 1.0, and an external Pika LoRA.
2. **Stage 2.** Connect the first sampler's **AV Latent** through **MiniMax H3 Latent Upscale With Model** to **Tela FL2VA Sampler V2 🐑** with `input latent`. The upscaler carries the audio latent through, and Stage 2 keeps it fixed while refining the picture. The example uses Euler with 3 steps, denoise 0.2, and an external TaoMate LoRA. In **Create Video**, connect the Stage 2 images and the first sampler's original **AUDIO** output.

The first-and-last-frame example uses **Ref2VA** for both passes. Replace the two endpoint images and the two reference pictures. Leave the first and last frame inputs disconnected in Stage 2 for a smoother transition between the endpoints and adjacent frames. In V2, use a separate **Tela Ref2VA References** node for each pass.

## Development checks

Run `python -m unittest discover -s tests -v` from the plugin root.
Run `node tests/test_workflows.mjs` to check example links, V1 widget migration and image model paths.
