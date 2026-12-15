# ComfyUI-Mie-Tela · DGX Spark

<img align="right" src="assets/icon.png" alt="ComfyUI-Mie-Tela 图标" width="96">

[Tela 官方项目](https://github.com/sfumato-ai/tela) · [Tela v0.5.21 发布页](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21)

**功能快照** · 2026-12-15

[English](README.md) | [简体中文](README_CN.md)

## DGX Spark · Linux ARM64

本 fork 使用本地编译的 [Tela v0.5.21](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21)。ARM64 启动时不会下载 x86 安装包或自动编译。保留原节点 ID 和接线方式，可与上游的 HTTP 节点 `tela-comfyui` 并存。

将本 fork 克隆到 ComfyUI 的 `custom_nodes`，或在该目录创建指向现有仓库的符号链接。下文命令均在插件根目录执行，使用 ComfyUI 的 Python 环境。

### 使用已经编译的 Tela

插件依次检查 `TELA_EXECUTABLE`、**Update Tela → Choose tela** 保存的本机程序、通过 `active.json` 选择的共享运行时（含 `TELA_HOME`）、`~/.local/bin/tela`、`.runtime/tela/bin/tela` 和系统 `PATH`。程序路径会跟随符号链接解析，库和资源从实际安装目录读取。无桌面环境时，启动 ComfyUI 前将 `TELA_EXECUTABLE` 设为可执行文件的完整路径。

运行 **Tela Check Runtime**，查看 Linux aarch64、GB10、SM 12.1、统一内存、CUDA Toolkit、常驻能力及程序和库路径。插件校验版本与 ABI 组合、C 接口和结构体大小。0.5.21 还会检测 GPU 能否执行该构建的 CUDA 内核。已验证 0.5.18（`libh3.so`）和 0.5.20、0.5.21（`libtela.so`），均为 ABI 5。

### 编译与切换版本

[构建脚本](scripts/build_dgx_spark.py) 针对 SM 12.1 编译。本机工具链为 Git、CUDA Toolkit 13.0、CMake 3.28、Ninja 和 G++ 13。确保可以在命令行运行 FFmpeg 和 ffprobe。

```bash
conda activate comfyui
python scripts/build_dgx_spark.py
TELA_EXECUTABLE="$HOME/.local/opt/tela/v0.5.21/bin/tela" python /path/to/ComfyUI/main.py
```

将 `/path/to/ComfyUI` 换为实际目录。首次构建会拉取固定标签、核对提交，在 `~/.cache/mie-tela/v0.5.21` 下编译。可加 `--jobs 8` 降低并行度。重复运行会校验已安装的版本。测试通过后，关闭测试实例，执行以下命令让本机命令行和插件默认使用新版。

```bash
python scripts/build_dgx_spark.py --activate
tela --version
```

脚本把切换前的入口保存在 `~/.local/bin/tela.before-v0.5.21`，再原子切换 `~/.local/bin/tela`。旧的 `tela.previous` 和各版本目录保持不变。若升级前已有可用入口，可运行 `python scripts/build_dgx_spark.py --rollback` 回到上一版。清除测试用的 `TELA_EXECUTABLE`，如有手动选择，点 **Disconnect**，再重启 ComfyUI。共享运行时也优先于用户入口。

ARM64 的 **Update Tela** 保留本机程序选择功能。请在服务器桌面通过 localhost 打开 ComfyUI。安装、导入和回滚 x86_64 预编译包的功能在 ARM64 上不可用。

### 实测工作流与排查

- [H3 图像](example_workflows/DGX%20Spark%20H3%20Image.json) 使用 H3 Image Pruned BF16、Qwen3-VL INT8 和 FP16 Image VAE，输出 512 × 512 PNG。
- [FL2VA 有声视频](example_workflows/DGX%20Spark%20H3%20FL2VA.json) 使用 FL2VA Pruned INT8、Pika FL2VA LoRA、INT8 视频 VAE、FP32 音频 VAE 和 BF16 H3 3D-Conv 放大模型。**M+N** 用 4+2 步输出 640 × 384，切到 **off** 保持 320 × 192。两种模式均为 22 帧、24 fps，带 AAC 音轨。模型文件名不同时，请在节点中重新选择。
- 0.5.21 实测还覆盖 Ref2VA 参考图、常驻进程复用和释放，以及 5 帧历史的 FL2VA 音画续接。续接段通过一次原生回放生成 22 帧。
- GB10 的 CPU 与 GPU 共享物理内存，建议从自动预算和默认注意力开始。内存不足时可选 **Release After Run** 或减少帧数。`spark` 选项仅控制 Spark-H3 注意力算法，硬件识别无需开启它。
- 检查失败时执行 `tela doctor --json`，对照 **Tela Check Runtime** 中的实际路径。每个版本保留各自的 `bin/`、`lib/`、`assets/` 和 `presets/`，检查 `assets/qwen2-tokenizer/` 和激活缩放文件。无需全局改动 `LD_LIBRARY_PATH`。

## 插件实现了什么

把 Tela 官方运行时接入 ComfyUI，用 MiniMax H3 Image 生成图片，用 MiniMax H3 生成有声视频。**Windows x64 和 Linux x86_64 新安装默认使用 Tela v0.5.21（cu128），也可选 cu134。** 已安装的版本保留。可在 **Tela Check Runtime** 中选择 **Update Tela**，旧工作流无需重新接线。[运行时清单](runtime_release.json)

### 核心功能

- **FL2VA 有声视频生成** 支持文生视频、图生视频和首尾帧控制。
- **Ref2VA 全能参考** 最多可接 9 张参考图、1 路引导视频和 3 路独立参考音频。
- **多帧钉帧** 可在 Ref2VA 中指定帧号，用参考图控制关键时刻的画面。
- **加速 LoRA** 支持 Pika 六步采样。一个 **Tela Add LoRA** 节点就能叠加多个 LoRA，分别设置权重和应用方式。
- **原生放大与二采放大** 可在采样中途放大，也可放大 AV Latent 后换模型二采。
- **长视频生成** 支持自动或手动分窗，也可逐段更换提示词，续接上一段的画面和声音。
- **自定义采样** 可为 Tela 支持的采样算法接入 ComfyUI 采样器、调度器和自定义 `SIGMAS`。
- **性能调优** 支持 Spark-H3 注意力优化、模型常驻，以及独立的显存和系统内存预算。
- **实时预览** 可在一采过程中查看单帧画面或连续多帧动作。
- **MiniMax H3 Image** 支持文生图和按指令编辑已有图片。

[查看完整功能与运行时版本要求](#功能与版本支持)

### 0.19.3 更新

- **DGX Spark** 对齐[上游 0.19.3](https://github.com/MieMieeeee/ComfyUI-Mie-Tela/commit/e3051617c2e2471ed42f04bfb26b91c91b4fe6cc)，构建脚本锁定 [Tela v0.5.21 源码](https://github.com/sfumato-ai/tela/commit/3509c75c85403cfd758709593e10f4d8c93d9992)。Windows x64 和 Linux x86_64 清单新增 0.5.21 的 cu128 和 cu134 包。升级插件时保留已安装的运行时。
- Tela 报告峰值显存时，插件会在内存摘要中显示该值。
- **Check Runtime** 只显示检测结果。**Update Tela** 集中提供普通升级、导入官方压缩包和选择本机程序三种方式，面板统一使用英文并说明各自的适用场景。
- 安装、导入、启用本机程序或回滚前，先核对当前版本和目标版本。点击 **Cancel** 或 3 分钟内未确认，原运行时保持不变。升级插件后请重启 ComfyUI 并刷新浏览器，加载新版确认面板。

### 0.19.2 更新

- **Tela Check Runtime 🐑** 支持[导入官方压缩包或选择本机程序](#使用本地运行时)。选择保存在服务器上，重启后仍然生效。
- Windows 和 Linux ARM64 支持手动选择已认可版本和 ABI 的自编译程序。自动安装仅限 x86_64。

### 0.19.1 更新

- **Tela Check Runtime 🐑** 会显示当前环境是否支持模型常驻，退回单次进程时也会说明原因。ComfyUI 显存管理接口新增可选参数时仍可使用常驻。
- 改进 Windows 临时文件释放和采样进度更新。独立二采的命令行和原生接口共用同一套参数，保留 LoRA 顺序。

### 0.19.0 更新

- **Tela Add LoRA 🐑** 选完文件后自动增加下一行。每个 LoRA 可单独选择应用模式，权重范围扩大到 −10 至 10。设为 `0` 可暂时停用，选 `none` 可删除该行。
- [Ref2VA 全能参考 V2](example_workflows/Tela%20Ref2VA%20Sampler%20V2.json) 演示如何在一个节点中叠加 Pika 和角色替换 LoRA。旧工作流的 `stack` 串联方式仍然可用。

### 0.18.2 更新

- 视频示例默认 0.5 MP、每段 5 秒。可在左侧改比例和秒数。按 H3 规则，5 秒生成 124 帧。推荐用 Pika 4+2 原生放大。
- 音频 latent 步数与 Tela 和 ComfyUI 一致，按最接近的 40 Hz 时间步计算。124 帧可直接复用 207 步原生音频，避免多余的 Audio VAE 编码。续接回放解码后会裁去超出画面时长的音频。
- Tela 可读取旧版向下取整的 AV 存档。外部存档工具需要兼容两种步数，例如 124 帧的旧存档为 206 步，新结果为 207 步。

### 0.18.0 新功能

- **[LoRA 自动选择](#连接多个-lora-和参考素材)** 根据每一阶段的主模型选择 `fold` 或 `branch`，也可为每个 LoRA 单独指定模式。
- **[Preload Codecs](#主机内存与性能提示)** 可让 Tela 把文本编码器和 VAE 保留在系统内存中，方便连续生成。
- **[RAM Budget](#主机内存与性能提示)** 可单独设置系统内存预算，与显存预算 **VRAM Budget** 搭配使用。
- **[性能诊断](#主机内存与性能提示)** 在 ComfyUI 日志中显示文件映射量、编码器换出次数和调优建议。
- **[示例工作流](#示例工作流)** 中的 LoRA 节点均已改用 `auto`，你保存过的工作流仍沿用原设置。

[查看 Windows 实测与设置建议](#windows-实测与设置建议)

### 从哪份工作流开始？

**第一次试跑，建议用 [FL2VA V2](example_workflows/Tela%20FL2VA%20Sampler%20V2.json)。** 选好本机模型和 Pika FL2VA LoRA，输入提示词即可用 `pika_6` 六步生成 960 × 544、124 帧的有声视频，无需外部素材。想提高分辨率，推荐用同一份 LoRA 跑 **Pika 4+2 原生放大**。

在左侧 **视频规格** 里设置画面比例、百万像素和每段时长。宽高对齐倍数保持 32。默认 **0.5 MP**，横版一采为 960 × 544，竖版为 544 × 960。输入 **5 秒**，按 24 fps 和 H3 帧数规则向上对齐到 124 帧（约 5.17 秒）。如果缺少 `ResolutionSelector` 等原生节点，请更新 ComfyUI。

**基础视频生成**

| 目标 | 工作流 | 怎么用 |
| --- | --- | --- |
| 文生视频 | FL2VA [V2](example_workflows/Tela%20FL2VA%20Sampler%20V2.json) · [V1](example_workflows/Tela%20FL2VA%20Sampler.json) | 留空首尾帧，直接输入提示词。 |
| 查看采样预览、调整显存预算 | FL2VA 预览 [V2](example_workflows/Tela%20FL2VA%20Preview%20and%20VRAM%20Budget%20V2.json) | 沿用基础示例的 Pika 六步设置，按显卡容量调整显存预算。 |
| 图生视频、首尾帧生视频 | [FL2VA V2](example_workflows/Tela%20FL2VA%20Sampler%20V2.json) | 沿用文生视频工作流。将加载的图片接到 **Tela FL2VA References** 的 **First Frame**，需要指定结尾时再接 **Last Frame**。 |
| 全能参考生视频 | Ref2VA [V2](example_workflows/Tela%20Ref2VA%20Sampler%20V2.json) · [V1](example_workflows/Tela%20Ref2VA%20Sampler.json) | 示例接了两张图、一个引导视频和一条 **Keep Audio** 音轨。换成自己的素材，断开不用的输入，并同步修改提示词中的参考编号。 |

**单段视频放大**

打开 [Tela Pika Native Upscale V2（推荐 4+2）](example_workflows/Tela%20Pika%20Native%20Upscale%20V2.json)，在 **Tela Native Upscale Settings** 切换下表前三种模式即可。主采样器保持 `empty latent` 和 `denoise = 1`。原生放大需要 Tela v0.5.20 或 v0.5.21，两个阶段共用主模型和 LoRA。

**M+N 需要单窗采样。** 实际需要多个窗口时，可选 `denoise` 或 `upscale_only`。若要保留 M+N，将 **Window Frames** 设为 0，并适当减少帧数或降低分辨率，确保单窗能放进可用内存。

| 目标 | 模式或工作流 | 关键设置 |
| --- | --- | --- |
| 日常生成，先看原尺寸效果 | `off` | 用 Pika 跑完六步，按基础画布尺寸输出。 |
| **快速生成高分辨率视频** | **`M+N`，默认 4+2** | 低分辨率采样 4 步，LMS 潜空间放大 2 倍，再采样 2 步。也可试 5+1。 |
| 完整一采后再放大精修 | `denoise` | 先跑完低分辨率六步，放大后用 `refine_denoise` 控制精修强度，建议从 `0.2` 开始。 |
| 使用 Turbo 加速 LoRA | [Tela Native Upscale V2（Turbo 3+1）](example_workflows/Tela%20Native%20Upscale%20V2.json) | Turbo 8 步 LoRA 搭配 Euler，示例用 3+1，实际采样 4 步。 |
| 换模型或 LoRA，或复用已有的一采结果 | [独立二采 V2](example_workflows/Tela%20H3%20Two%20Stage%20V2.json) | 替换参考图。Pika Ref2VA 一采后放大 AV Latent，再用 TaoMate FL2VA 二采，保留一采音轨。 |

**多段续接**

| 目标 | 工作流 | 关键设置 |
| --- | --- | --- |
| 换提示词，延续上一段的动作或声音 | [三段续接](example_workflows/Tela%20Segment%20Continuation.json) | Pika 6 步。左侧橙色节点同时控制两处接缝。默认音画一起续接，重叠 39 帧。 |
| 放大多段视频，独立选择二采模型和 LoRA | [三段续接与独立二采](example_workflows/Tela%20Segment%20Two%20Stage.json) | Pika 6 步一采，TaoMate 3 步二采，保留一采原音。 |
| 用上一段末尾的几张图约束下一段 | [Ref2VA 多帧钉帧](example_workflows/Tela%20Ref2VA%20Frame%20Pins%20V2.json) | 从图片批次尾部取 N 帧，约束下一段开头的 N 帧。参考视频接口仍可另接素材。 |

单段原生放大和两份三段续接示例都无需外部素材。**分窗**处理同一次生成里的长视频，**续接**让你按段换提示词。两种方式的重叠参数分别设置。

**视频后处理与图片生成**

| 目标 | 工作流 | 怎么用 |
| --- | --- | --- |
| 缓解颜色漂移、柔化过锐纹理 | [Color Match 与 H3 Soft](example_workflows/Tela%20Color%20Match%20and%20H3%20Soft.json) | 加载自己的视频，两个节点可以单独使用。无需 Tela 运行时或模型。 |
| 文生图 | [H3 Image](example_workflows/Tela%20H3%20Image.json) | 生成蓝色茶壶。选择 H3 Image 主模型和 2D 图像 VAE，`Steps = 0` 使用模型内置调度。 |
| 按指令编辑图片 | [H3 Image Edit](example_workflows/Tela%20H3%20Image%20Edit.json) | 加载原图，用 `<Picture 1>` 指代它。示例把蓝色茶壶改成亮红色。 |

### 功能与版本支持

<!-- 更新运行时验收范围或采样功能时，同步更新两份 README 的快照日期和能力表。 -->

| 插件功能 | 适用流程 | Tela 运行时要求 |
| --- | --- | --- |
| **MiniMax H3 Image 图片生成与编辑** | 支持文生图和参考图指令编辑。`Steps = 0` 使用模型内置调度。 | Windows 实测文生图 v0.5.19、编辑 v0.5.20 |
| **FL2VA 文生视频和首尾帧生视频，Ref2VA 全能参考** | 一采。Ref2VA 可接参考图、一路参考视频或图片序列，以及一路独立参考音频。 | 所有已验收版本 |
| **Ref2VA 首尾帧锁定** | 一采和二采均可锁定任一端，并保留最多 9 张普通参考图。 | 一采单独锁帧需要 v0.5.1 或更新版本。与普通参考图混用需要 v0.5.8 或更新版本。 |
| **[Ref2VA 多帧钉帧](#ref2va-多帧钉帧)** | V2 一采。指定参考图约束哪些成片帧，可同时接普通参考图和参考视频。 | 已用 v0.5.19 在 Windows 实测 |
| **两至三路独立参考音频** | Ref2VA 一采。断开 Keep Audio 后，Tela 可以根据多段参考生成音轨。 | v0.5.8 或更新的已验收版本（ABI 5） |
| **加速 LoRA 与 AV Latent 二阶段放大** | 支持 Pika 六步和多 LoRA 独立调权重。`auto` 按主模型选择 `fold` 或 `branch`。放大一采视频 latent，同时把一采音频带入二采。 | 所有已验收版本 |
| **[主机内存与性能提示](#主机内存与性能提示)** | V2 可预加载文本编码器和 VAE、设置系统内存预算。采样日志提示权重映射、文本编码器换出和 LoRA 性能。 | 预加载支持所有已验收版本。自定义 RAM 预算需要 v0.5.16 或更新的已适配版本。 |
| **原生放大** | FL2VA / Ref2VA V2 从 `empty latent` 起步。使用 H3 3D-Conv 放大，前后共用模型和 LoRA。 | v0.5.20 或 v0.5.21 |
| **[Segment Sampler 音画续接](SEGMENT_API.md)** | 连接上一段 AV Latent，选择 `audio_video`，一次渲染续接画面与声音。动态遮罩或独立的续接模型仍先生成音轨。 | v0.5.20 或 v0.5.21 单次渲染，v0.5.19 分两次渲染 |
| **[模型常驻](#模型驻留)** | 模型配置相同且显存充足时，连续出片或从一采切到二采都能复用已加载的权重。ComfyUI 需要显存时，Tela 会让出空间。驻留策略随工作流保存。 | v0.5.19 至 v0.5.21（ABI 5）及兼容的 ComfyUI 显存管理 |
| **采样器、调度器与自定义 `SIGMAS`** | V2 可直接选 `euler`、`lcm`、`piflow` 或 `pika_6` 预设。`res_multistep` 通过 `KSamplerSelect` 接入，多窗运行时选 `pin`。 | `res_multistep` 需要 v0.5.8 或更新的已验收版本（ABI 5） |
| **显存预算与 Spark-H3 注意力优化** | 用于一采和二采。显存预算默认 `auto`，V2 可选档位，也可输入 `7230mb` 等自定义值。 | 所有已验收版本 |
| **分窗设置与强制单窗** | 用于一采。V2 可设窗口长度、重叠、混合模式、RoPE、Warm-up 和 Carry。 | Warm-up 和自定义 Carry 需要 v0.5.1 或更新的已验收版本（ABI 4 或 5） |
| **实时预览** | 用于一采。V2 可设刷新间隔、长边、帧数、播放帧率和预览解码器。 | v0.5.1 或更新的已验收版本（ABI 4 或 5） |
| **INT8 TileShare** | 用于一采的 Tela 原生视频解码。 | 仅 v0.4.8（ABI 2） |

V2 的选项始终可见。所选功能需要更新的运行时，执行采样时会提示所需版本。在 x86_64 上打开 **Tela Check Runtime 🐑**，点击 **Update Tela** 即可升级。DGX Spark 请使用上方的构建脚本。当前运行时不支持 TileShare 时，可以关闭它。如果上一版是已安装的 v0.4.8，也可以通过运行时检查节点回退。

[Windows 安装](#windows-安装) · [Linux x86_64 安装](#linux-x86_64-安装) · [DGX Spark](#dgx-spark--linux-arm64) · [示例工作流](#示例工作流)

## V2 采样节点和设置

**Tela FL2VA Sampler V2** 和 **Tela Ref2VA Sampler V2** 把采样起点、种子、步数、采样器、调度器和降噪留在采样节点上。音视频 Shift 在高级设置里，自定义 **SIGMAS** 和 **KSamplerSelect** 可以直接接入。

[![V2 两阶段工作流，包含一采设置链、Ref2VA 一采、AV Latent 放大、FL2VA 二采和视频保存](assets/tela-h3-two-stage-v2.png)](assets/tela-h3-two-stage-v2.png)

图中先用 **Pika Ref2VA** 一采，再放大 **AV Latent**，最后用 **TaoMate FL2VA** 从 `input latent` 开始二采。**Create Video** 将二采画面和一采音轨合成视频。导入后可替换成自己的参考图。 [打开 V2 两阶段示例](example_workflows/Tela%20H3%20Two%20Stage%20V2.json)

**AV Latent 音轨**　使用 Tela v0.5.20 或 v0.5.21 自动生成音轨时，一采和原生放大会优先复用 Tela 返回的音频 latent，省去 ComfyUI 再加载 Audio VAE 编码音轨的步骤。即使稍后补接 AV Latent，也可以复用已缓存的采样结果。Keep Audio、局部音轨锁定或运行时未返回有效音频 latent 时，插件仍会编码最终音轨。请照常选择 Audio VAE。

### V1 与 V2 的区别

| | 原版采样节点（V1） | V2 采样节点 |
| --- | --- | --- |
| **模型与参考素材** | 在采样节点选择模型文件，参考素材直接接入。 | 接入 **Tela H3 Models**，按需再接 **Tela FL2VA References** 或 **Tela Ref2VA References**。 |
| **运行设置** | 显存预算、注意力模式、强制单窗和预览都在采样节点里。 | 通过 **Options** 接入可复用的运行、分窗和预览设置。**Tela Window Settings** 还能调整窗口长度、重叠帧数和混合模式。 |
| **工作流怎么选** | 已保存的 V1 工作流可以继续使用原来的节点和连线。 | 新建工作流时，如果要复用模型、素材或设置，可以从 V2 示例开始。 |

在 **Tela H3 Models** 里选择与采样节点匹配的 **主模型（FL2VA / Ref2VA）**、**文本编码器（Qwen3-VL 32B）**、处理画面帧的 **视频 VAE（H3）** 和处理音轨的 **音频 VAE（H3）**，按需接入 LoRA 链。采样节点接入 H3 latent 和字符串提示词。

截图中，一采按 **Runtime → Window → Preview → Options** 串联。可以按需接入其中任意几组设置。**Options** 留空时沿用默认值。

| 设置节点 | 参数 |
| --- | --- |
| **Tela Runtime Settings** | 显存预算、注意力模式、INT8 TileShare、模型驻留、编解码器预加载和系统内存预算。 |
| **Tela Native Upscale Settings** | 接到 V2 采样器的 `options`。控制放大模型、倍率、放大前后步数或细化降噪。输出尺寸对齐到 32 的倍数。 |
| **Tela Window Settings** | 一采的窗口长度、重叠帧数、混合模式、RoPE、预热步数、继承帧数和强制单窗。长度和重叠量填 `0` 时由 Tela 决定。`warmup` 和自定义继承帧数需要 Tela v0.5.1 或更新版本。`res_multistep` 分窗时请选择 `pin`。 |
| **Tela Preview Settings** | 默认关闭。开启一采预览后可设置间隔、尺寸、动画和解码器。 |

## 成片调色与柔化

[后处理示例](example_workflows/Tela%20Color%20Match%20and%20H3%20Soft.json) 中请把 `tela_input.mp4` 换成自己的视频。画面依次经过 **Tela Color Match 🐑** 和 **Tela H3 Soft 🐑**，帧率和音轨直接传给 Create Video。保存会重新编码。两个节点只处理 `IMAGE`，也能用于其他模型生成的画面。

已有续接流程可以在 **统一 VAE Decode → Color Match → H3 Soft → Create Video** 中使用它们。Anchor 在采样时约束 latent，两个新节点只调整解码后的画面。尽量一次送入按时间排列的完整镜头，拆成多批会重置历史。处理时分块计算，但长视频的完整输入和输出仍会占用内存。

- **Color Match** 默认参考每个镜头的前 12 帧，最多保留镜头前半段不变。根据前后各 12 帧（`smoothing`）的 RGB 均值和标准差缓慢修正后续画面。默认强度 0.5，设为 0 关闭。外接 `reference` 时，取参考批次开头的 `reference_frames` 帧作为所有镜头的共同目标，单张图也可以。自动切镜检测会在画面突变时重置平滑和自动参考，可能误判闪光或剧烈运动。刻意变光或构图变化大时可降低强度。
- **H3 Soft** 参考 [OpenJutsu](https://github.com/D3voz/openjutsu/blob/main/lib/color.ts) 的 H3 soft 预设。先降低高频细节对比度，再混合 Reinhard 色调映射。效果参考 [Image Detail Contrast](https://github.com/D3voz/comfyui-image-detail-contrast) 和 [Orion4D FXMax](https://github.com/orion4d/Orion4D_FXMax)，无需另装这两个插件。两个强度默认均为 0.2。`detail_softening` 设为 0 保留原有细节，`tone_strength` 设为 0 关闭调色层。高级设置中的曝光、对比度和饱和度只影响调色层。

## Ref2VA 多帧钉帧

把 **Tela Ref2VA Frame Pins** 接到 **Tela Ref2VA References** 的 **Frame Pins** 插口，并将 **Tela Ref2VA Sampler V2** 的 **Start From** 设为 `empty latent`。按图片批次顺序填写从 0 开始的帧号，每张图对应一个帧号。例如 `0,1,2` 用来引导下一段的前 3 帧。不同来源、尺寸各异的单图可以通过串联多个 Frame Pins 节点接入。所有帧号必须在成片范围内，且不能与其他钉帧或首尾帧重复。

**分段续接只需在 Tela Ref2VA Tail Pins 上设置一次 `overlap_frames`（重叠帧数 N）。** 默认 3，可改为 1、5 等，设为 0 可对比直接拼接。节点按 A 段的实际长度取最后 N 帧，引导 B 段的第 0 至 N−1 帧。把同一节点的 **Overlap Frames** 输出接到 **Tela Join H3 Segments**，它会保留 A 的全部画面，再接上 B 去掉重叠后的画面，音频按 24 fps 同步裁切。N 最多等于 A 的帧数，并且要给 B 至少留一帧。更改 H3 段长后无需重算裁切位置。

将示例中的猫图换成自己的参考图，也可以在 **Reference Video** 插口额外接入环境或运镜参考。钉帧提供画面和运动线索，接缝的视觉效果和音轨是否顺畅取决于两段的实际输出。[打开可配置的 V2 分段续接工作流](example_workflows/Tela%20Ref2VA%20Frame%20Pins%20V2.json)

## 从上一段的视频 latent 续写

将上一段采样器的 **Video Latent** 或 **AV Latent** 接到 **Tela Prepare Continuation 🐑**。选择要保留的历史帧数（5、22、39……）和要新增的帧数（17 的正整数倍）。例如，22 帧历史加 221 帧新内容，会生成 243 帧的目标段。把 **samples** 接到 **Tela Ref2VA Sampler** 的 `input latent`，使用新段提示词，新增画面从噪声生成时将降噪设为 1。把 **overlap_frames** 接到 **Tela Join H3 Segments**，最终只追加新增的 221 帧。下一段始终从本条链刚采样出的 latent 取历史。

时间遮罩在采样时保护已有的视频 latent。独立解码两个段时，即使重叠 latent 相同，像素也可能因视频 VAE 的时间上下文发生变化。若需要本段对白，将同画幅、同总帧数、含该段声音的 **AV Latent** 接到可选的 **target_av**。续写会保留其中的音频；不接时输出静音。仅有角色参考音频时，可先用该段提示词和参考素材生成带声的 AV Latent，再把它用于续写。原有普通 latent 的二采保持原用法。

分段二采时，把上一段**二采完成的 Video Latent** 接到 **previous**，把当前段**一采放大后的 AV Latent** 接到 **target_av**。打开 **keep_target_video**，将输出接入 FL2VA 或 Ref2VA 采样器，选择 `input latent`。二采会锁住重叠部分，其余帧从一采放大的画面继续细化。拼接时裁掉重复的历史，再统一解码。

要让视频 VAE 在接点两侧都看到前后画面，可以先拼视频 latent 再统一解码。保留 A 段全部 latent，用 **LatentCut** 沿 `t` 轴去掉 B 段已重叠的开头，用 **LatentConcat** 沿 `t` 轴追加新部分，后面的段按同样方式追加。历史为 N 个像素帧时，跳过 `2 + 5 × ((N − 5) / 17)` 个 latent 时间步。例如 22 帧对应 7 步。最后用 **VAE Decode** 解码整条时间轴，配上 **Tela Join H3 Segments** 拼好的音轨。使用 Tela v0.5.20 的 INT8 权重时，原生一采可选 INT8 ConvRot 视频 VAE，续写和最终解码可单独选择 ComfyUI 支持的 FP16 视频 VAE。

## 什么时候用 Tela Segment Sampler 🐑

直接生成视频时，使用 **Tela FL2VA Sampler** 或 **Tela Ref2VA Sampler**。V1 和 V2 都会解码出 `images`，同时返回 `audio`、`video_latent` 和 `av_latent`。画面帧和音轨可以直接接 **Create Video**。

**Tela Segment Sampler** 在同一个节点内选择 FL2VA 或 Ref2VA，使用 V2 的模型、参考和设置节点。它跳过成片画面解码，输出 `video_latent`、`audio`、`av_latent` 和 `render_calls`。需要分段续接时，接入同阶段上一段的 `previous` 并设置 `history_frames`。输出保留重叠区，由后续节点统一裁切、解码和组装。

[打开两段续接示例「屋顶追蝶」](example_workflows/Tela%20Segment%20Sampler.json)。无需外部素材。选好本机模型和 8 步 LoRA，使用 FP16 视频 VAE 解码。两个 FL2VA 采样器各生成 124 帧，A 的 `av_latent` 接到 B 的 `previous`。左侧的整数同时控制 B 继承的帧数和 **Tela Join H3 Segments** 裁掉的帧数。默认 22 帧，输出 226 帧、24 fps 的 MP4，约 9.42 秒。可改为 5、39 等有效值。

**只续画面。** B 段默认使用 `video_only`。把 A 的视频或 AV latent 接到 B 的 `previous`。使用 Tela v0.5.20 或 v0.5.21、共用模型、漂移控制为 `off` 或 `anchor` 且不接 Keep Audio 时，B 自动用一次渲染续画面并生成新声音。重叠区使用 Audio VAE 编码的静音，拼接时仍需裁掉。对白按新增帧数安排。

旧工作流无需改线。旧运行时、不同的续接模型或 Keep Audio 仍会先准备固定音轨再续画面，动态遮罩仍逐步回放。普通续接的生成方式已改变，即使种子相同，重新生成的音画也可能与旧版不同。

**音画续接**。把 A 的 `av_latent` 接到 B 的 `previous`，选择 `audio_video`，建议先试 39 帧（1.625 秒）。Tela v0.5.20 或 v0.5.21 在一次渲染中保留重叠区的音视频 latent，并一起生成后续音画。`audio_only` 仅继承声音。两者都需要 A 的 AV，不接 Keep Audio。重叠区 latent 一致仍可能听到接缝，建议回听对白和音乐。二采沿用本段一采音轨。

**Ref2VA 角色音色。** 有参考图片或视频时，单次续接最多可接 3 段声样，`audio_only` 也支持。音画续接建议共用一套模型配置。即使 `continuation_model` 只更换视频 VAE，也会触发分开采样。成片解码仍可单独选 VAE。v0.5.19、独立续接模型或动态遮罩使用固定音轨继承声音，这时不能再接独立声样。

如果要先审一采、稍后再放大，使用 H3 Engine 或自己的保存节点存下未裁切的 AV Latent 和原始音轨。二采时将放大后的 AV Latent 接到 `samples`，将原始音轨接到 `original_audio`，选择 `input latent`。详见[单段接口与输出顺序](SEGMENT_API.md)。

**长镜头的明暗和纹理漂移（实验）**。在一采续接段的高级选项中选择 `drift_control`。默认 `off` 沿用旧工作流。先试 `anchor`，将第一段的 `video_latent` 或 `av_latent` 接到后面各段的 `anchor_latent`，`previous` 仍接各自的上一段。它逐渐调整新增画面的 latent 统计量，不增加渲染次数。强度过高可能变暗或出现颗粒。

`dynamic` 按 Euler 的每一步调整历史遮罩，`dynamic_anchor` 再叠加上述约束。两者均可能改变背景内容，8 步续接在两个版本均需 9 次原生调用。首段和二采保持 `off`。详见[适用范围与代价](SEGMENT_API.md#drift_control)。

**多段共用设置**。三段示例使用 **Tela Continuation Settings 🐑**，接入共用画布后同时控制 B、C 两段的模式、重叠帧数、漂移校正和裁切。各段的 `previous` 接紧邻的上一段，`anchor_latent` 可一直连接 A 段。一采漂移校正只接 B、C。独立二采沿用相同的续接模式和重叠帧数。只需要共享漂移模式和强度时，也可以使用 **Tela Drift Control 🐑**。

## 两阶段采样的注意力对比

两个 Tela 采样节点的一采、二采都可以在高级选项中设置 **Attention**。`default` 沿用运行时选择。Tela v0.5.1 在明确指定 checkpoint 时默认使用密集注意力。`dense` 明确关闭 Spark-H3，`spark` 在运行时满足条件时启用 Spark-H3。短序列仍可能走密集注意力。 [Tela 参数说明](https://github.com/sfumato-ai/tela/blob/v0.5.1/docs/cli.md#L714-L715)

**两阶段速度实测。** Windows V9、RTX 5080、Tela v0.5.1，Tela 显存预算为 8 GB。同一条 Ref2VA 工作流生成 107 帧、24 fps，先以 864 × 480 一采，再把 latent 放大到 1152 × 640 后二采。一采用 Pika Ref2VA 搭配 `pika_6`，二采用 TaoMate 搭配 Euler 3 步、降噪 0.2。两个采样节点都选表中的 Attention 档位。用两组种子配对测试，第二组互换运行顺序，表中是两组平均值。

| 注意力 | 一采 DiT | 二采 DiT | 整条工作流 |
| --- | ---: | ---: | ---: |
| `dense` | 29.3 秒 | 28.0 秒 | 118.0 秒 |
| `spark` | 28.4 秒 | 23.1 秒 | 102.3 秒 |

开启 Spark 后，**整条工作流平均省 15.7 秒，约 13%**。DiT 的提速在二采更明显，一采耗时在两组里有波动。

## 采样设置

FL2VA 和 Ref2VA 的一采、二采都可以独立选择采样器和调度器。新选项保持默认值时，已保存的工作流沿用原有设置。

| 采样器 | 推荐起点 | 取舍 |
| --- | --- | --- |
| `euler` | 基础 H3 生成，或对已有 latent 做低降噪二采。TaoMate 示例用 3 步、降噪 0.2。 | 适合作为通用起点。基础模型生成通常比搭配加速 LoRA 要多跑几步。 |
| `lcm` | 明确推荐 LCM 的加速 LoRA。 | 步数和日程按对应 LoRA 的建议设置。 |
| `pika_6` | 对应的 Pika FL2VA 或 Ref2VA LoRA。 | 固定的 LCM 六步预设，降噪 1.0。 |
| `piflow` | 支持 pi-H3 适配器。 | [Tela 的 pi-H3 示例](https://github.com/sfumato-ai/tela/blob/v0.5.1/docs/cli.md#L450-L465) |
| `res_multistep` | 匹配的加速 LoRA，例如 LightX2V Ref2V 四步版。 | 使用 Tela ABI 5 运行时，通过 **KSamplerSelect** 接入。 |

### 自定义调度和接线

- **Scheduler** 在采样节点的高级选项里。用匹配的加速 LoRA 时，建议先用 `default`。想换日程，可选 `simple`、`karras`、`exponential` 等 ComfyUI 调度器，无需再加载一份模型。
- **Sigmas** 可接 **Manual Sigmas（自定义 Sigmas）** 或其他兼容的 ComfyUI `SIGMAS` 输出。接线后，序列优先于 **Scheduler**、**Steps** 和 **Denoise**。序列应在 `[0, 1]` 内严格递减，并以 `0` 结束。
- **Sampler Override** 可接设为 `euler`、`lcm` 或 `res_multistep` 的 **KSamplerSelect**。使用 Tela ABI 5 运行时时，可以用 `res_multistep` 搭配为它训练的 LoRA。它支持单窗和 `pin` 分窗，带参考视频的长片可能自动选到 `average`。遇到冲突时可以缩短片长、在显存足够时强制单窗，或切换至 Euler 等支持该模式的采样器。pi-H3 使用的 `piflow` 直接在 Tela 节点里选。[Tela 分窗和采样器说明](https://github.com/sfumato-ai/tela/blob/v0.5.8/docs/cli.md#long-videos--context-windows)
- **Audio Shift** 同时作用于一采和二采，默认值是 `3.0`。旧工作流缺少该字段时也使用 `3.0`。

### 实时预览和显存预算

- **Live Preview** 默认关闭。使用 Tela ABI 4 或 5 从 `empty latent` 开始采样时，打开它可显示**刷新间隔**（默认 1 秒）、**预览长边**（256 px）、**预览帧数**（1）和**预览解码器**。帧数大于 1 时会播放无声动画，并显示**播放帧率**（12 fps）。每次更新预览当前采样窗口。
- **Latent2RGB** 是默认预览解码器。把 `taeh3.safetensors` 放进 `models/vae_approx`，再从 **Preview Decoder** 选择它，即可在 CPU 上用 Tiny VAE 解码一小段预览。Tiny VAE 不可用时回退到 Latent2RGB。
- **VRAM Budget** 默认是 `auto`，也可选 `24gb` 和 `32gb`。**Custom VRAM Budget** 可填写 `7230mb` 等数值，填写后覆盖下拉值。Windows 上有工作流通过了 `3gb` 和 `4gb` 实测。低显存预算可能增加主机内存用量，本次 Linux RTX 3060 实例有 24 GiB 主机内存，`3gb` 测试时因主机内存不足中止。ComfyUI 的条件编码和 VAE 解码另有显存开销。

**安装要求**。DGX Spark（Linux ARM64）、Windows x64 或 Linux x86_64，需要支持 CUDA 的 NVIDIA 显卡和兼容驱动。 [Sfumato Tela 项目](https://github.com/sfumato-ai/tela)

### 模型驻留

点击 **Check Runtime** 查看 `Model residency`。`Available in Automatic mode` 表示允许跨任务复用模型，当前是否已有模型加载取决于任务和显存情况。`One-shot` 表示每次任务单独启动进程，括号内会说明原因。

每次渲染前，插件会检查 ComfyUI 已加载的模型，仅在常驻进程所在的 GPU 上腾出显存。采样器在同一段内复用 VAE，结束后释放本段持有的引用。插件不额外全局缓存文本编码器。

使用 Tela v0.5.19 至 v0.5.21，且启用兼容的 ComfyUI 显存管理时，默认选项 **Automatic（自动）** 会在显存允许时保留视频采样进程和模型。**Release After Run（运行后释放）** 在每次采样结束时关闭进程。旧工作流中的 `Follow Server Default` 现在按 Automatic 执行。以前设置了 `MIE_TELA_RESIDENCY=release` 的用户，请在工作流中选择 Release After Run。

ComfyUI 加载文本编码器、放大模型或 VAE 时可能需要回收显存。如果 Tela 在 15 秒内没有确认释放，插件会记录 `Could not park Tela; closing worker` 并关闭该进程。下次采样会重新加载模型。看到这条警告时，先看任务最终是否成功。若每段都在等回收，可试用 **Release After Run**。

V2 在 **Tela Runtime Settings** 里设置 **Model Residency**，将 **Options** 输出同时接给一采、二采。V1 在采样节点的高级选项内设置。选项随工作流保存。较旧的 Tela 或不兼容的 ComfyUI 显存管理沿用每次采样独立启动进程的方式。

ComfyUI 的「卸载所有模型和缓存」也会释放 Tela，当前工作流里没有 Tela 节点时同样生效。正在采样的任务会先完成并写出结果。直接申请 GPU 显存的第三方节点仍可能先遇到显存不足。Tela 释放后可重新排队。

### 主机内存与性能提示

在 **Tela Runtime Settings** 展开高级选项。一采、二采可共用同一条 `options`。旧工作流缺少这两个参数时，一采沿用 Tela 默认值和环境变量。

| 选项 | 使用建议 |
|---|---|
| **Preload Codecs** | 一采和原生放大时，`default` 沿用 Tela 配置（含 `TELA_PRELOAD_CODECS`），`on` 请求 Tela 将自己的文本编码器和 VAE 留在系统内存，`off` 关闭预加载。这个开关不控制 ComfyUI 单独加载的编码器和 VAE。 |
| **RAM Budget** | `auto` 或留空沿用 Tela 配置（含 `TELA_RAM_BUDGET`）。也可填写 `48gb` 或 `49152mb`，为 Tela 提供系统内存预算。显存仍由 **VRAM Budget** 控制。请为 ComfyUI 和系统留出内存。 |

**独立二采（`input latent`）和续接中的采样回放（Replay）** 由 ComfyUI 负责文本编码等操作。Tela 的 **RAM Budget** 只对 Tela 自身生效，**Preload Codecs** 也无法让 ComfyUI 加载的文本编码器和 VAE 常驻内存。

从 0.18.1 起，采样回放会自动关闭 Tela 的预加载，即使环境变量已开启该选项。若仍使用 0.18.0 并遇到 [tokenizer not found](https://github.com/MieMieeeee/ComfyUI-Mie-Tela/issues/10)，可暂时把二采的 Preload Codecs 设为 `off`。

**阅读日志**　采样结束后查看 ComfyUI 控制台的 `Memory summary`。只显示该次运行中 Tela 实际报告的指标。

- `file-backed weights` 是映射到模型文件的权重量，实际读盘量取决于系统缓存。若模型盘持续繁忙且出现 `OFF(branch_lora)`，INT8 模型可将 **Tela Add LoRA** 设为 `auto` 再比较。新的示例已用 `auto`，旧工作流仍保留保存的模式。
- `text encoder evictions` 是文本编码器从显存换出的次数。预加载到系统内存后仍可能发生换出。若看到 `preload_codecs degraded to disk`，检查可用内存和预算。若看到 `heap_host_pageable`，主机到显卡的传输可能变慢，可关闭预加载再对照。

### Windows 实测与设置建议

**建议先用 LoRA `auto`、Preload Codecs `default`、RAM Budget `auto`。** 旧工作流如果保存了 `branch`，升级后要在 **Tela Add LoRA** 里手动改为 `auto` 才会启用自动选择。叠加多个 LoRA 时，任一保留的 `branch` 都可能让 INT8 融合优化保持关闭。

针对 [Issue #9](https://github.com/MieMieeeee/ComfyUI-Mie-Tela/issues/9)，我们在 Windows V9、RTX 5080 16 GB、Tela v0.5.20 cu128 上测试了水墨猫短片。使用 FL2VA Pruned INT8 ConvRot、Pika FL2VA（强度 1.0）、`pika_6`、种子 77、320 × 192、22 帧，显存预算为 `8gb`。

| 顺序 | LoRA | Preload Codecs | RAM Budget | 节点用时 | DiT 用时 | 运行情况 |
|---|---|---|---|---:|---:|---|
| 1 | `branch` | default | auto | 27.32 秒 | 17.8 秒 | 冷启动，映射权重 11.85 GiB |
| 2 | `auto → fold` | default | auto | 16.40 秒 | 4.3 秒 | 同一进程重新配置，映射权重 0 GiB |
| 3 | `auto → fold` | on | 56gb | 46.06 秒 | 14.9 秒 | 重新配置，出现 `heap_host_pageable` |
| 4 | `auto → fold` | on | 56gb | 12.79 秒 | 9.4 秒 | 更换提示词，复用引擎，仍出现该提示 |
| 5 | `auto → fold` | off | auto | 28.94 秒 | 4.4 秒 | 恢复原提示词，取消自定义内存预算 |
| 6 | `auto → fold` | default | auto | 7.73 秒 | 4.4 秒 | 恢复默认值 |

依次运行时，首次加载、引擎重配和缓存命中都会影响节点用时。第 2 次启用了 `quant_norm` 和 `swiglu_quant`，所以无法把时间差全部归因于磁盘。Windows 文件映射策略仍由 Tela 决定。**开启预加载不保证提速**，建议在同一设置下连续换提示词测试，并分别记录首次和后续用时。

同一种子下，`branch` 和 `fold` 的猫在片尾姿态略有不同。另一次对照中，`auto` 与手动 `fold` 生成的 22 帧逐像素一致。还用 TaoMate 验证了 Ref2VA 二采，并抽测了 Pika + Character Swap 双 LoRA、FL2V Turbo 和 Ref2V Turbo。这组数据仅覆盖 Windows。

## Windows 安装

1. 在 **Mie V9 启动器**或 **ComfyUI Manager** 里通过 Git URL 安装 [QingZHANG92/ComfyUI-Mie-Tela-Dgx-Spark](https://github.com/QingZHANG92/ComfyUI-Mie-Tela-Dgx-Spark.git)。管理器会执行插件的安装脚本。部分 Manager 设置会等到下次启动 ComfyUI 时执行。
2. 安装器会下载并校验已验收的 Windows x64 官方包，目前为 **v0.5.21（cu128）**。运行时按版本保存在插件内的 `.runtime/`。
3. 启动 ComfyUI，添加 **Tela Check Runtime 🐑**，点击 **Check Runtime**。节点在当前 ComfyUI 服务器上检查运行时文件，并试启动 Tela 验证 CUDA。缺少运行时时，打开 **Update Tela** 查看下载链接和安装指引。显示 **Runtime ready** 后，导入示例工作流并选择模型和参考素材。

手工安装时，把仓库克隆到 `ComfyUI/custom_nodes`，再用 ComfyUI 自带的 Python 在插件目录执行 `python install.py`。以下命令适用于标准 Windows 便携版，请在插件目录执行。

```powershell
..\..\..\python_embeded\python.exe install.py
```

### 自动下载太慢或失败

1. 如果 Python 提示 TLS 证书错误或下载卡住，结束当前安装任务，下载当前插件支持的 `tela-windows-x86_64.zip`。文件名无 CUDA 后缀的归档就是 cu128 版。夸克网盘会持续更新 Windows 和 Linux 的离线包。 [Tela v0.5.21 官方发布页](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21) · [夸克网盘离线包](https://pan.quark.cn/s/bdd6b7526ce2)
2. 保持 ZIP 原样，放到**插件根目录**，和 `install.py` 同级。之前的下载半成品无需手动清理。
3. 重启 ComfyUI。首次离线安装推荐用 **v0.5.21 cu128** 和上面的原始文件名。启动时按 SHA-256 识别清单中的包，已有可用的托管版本时会保留当前版本。已有安装要升级或切换到 cu134，请用 **Tela Check Runtime 🐑 → Update Tela**。

## Linux x86_64 安装

1. 通过 **ComfyUI Manager** 安装插件，或将仓库克隆到 `ComfyUI/custom_nodes`。手动安装时，激活 ComfyUI 使用的 Python 环境，再在插件目录执行 `python install.py`。
2. 首次安装会下载并校验 **Tela v0.5.21（cu128）**。离线安装时，将 v0.5.21 的 `tela-linux-x86_64.tar.gz` 完整归档放到 `install.py` 同级目录，然后重启 ComfyUI。若 Python 环境下载时报 TLS 证书错误，也可按这个步骤离线安装。 [Tela v0.5.21 官方发布页](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21) · [夸克网盘离线包](https://pan.quark.cn/s/bdd6b7526ce2)
3. 添加 **Tela Check Runtime 🐑**，点击 **Check Runtime**。确认 CUDA 初始化成功后，再运行工作流。

### 使用本地运行时

**Check Runtime** 只检查当前环境。点击 **Update Tela**，按下面的说明选择安装方式。节点会显示当前版本和目标版本，确认后才会安装或切换。点击 **Cancel** 或 3 分钟内未确认，当前版本保持不变。选择保存在服务器上，不随工作流分享。

- **Install / update（普通升级）** 适合首次安装或日常升级。选择 CUDA 构建后，插件会自动下载并安装清单内最新的兼容版本。

- **Import archive（导入压缩包）** 适用于 Windows x64 的 ZIP 和 Linux x86_64 的 TAR.GZ。可从局域网浏览器上传，选择与服务器系统匹配的[清单内官方包](runtime_release.json)。插件根据 SHA-256 识别版本和 CUDA 构建，验证通过后启用。浏览器选择的原文件保留。放在插件根目录供启动脚本使用的归档仍会在成功安装后清理。
- **Choose tela.exe / Choose tela（选择本机程序）** 适用于已经解压或自行编译的运行时。在服务器桌面通过 localhost 打开 ComfyUI，选取可信目录中的 `bin/tela.exe` 或 `bin/tela` 并确认。请保留原目录、动态库和 assets。插件会检查版本、ABI、资源和 CUDA。在 **Update Tela** 中点 **Disconnect（取消指定）** 可恢复自动选择，不删除本地文件。

无桌面环境或 Linux 缺少 Tk 时，在启动 ComfyUI 前设置 `TELA_EXECUTABLE` 指向可执行文件。这个环境变量优先于按钮选择。手动指定期间请自行更新运行时。

**DGX Spark（Linux ARM64）** 已通过本机构建和推理测试，详见[构建与切换说明](#编译与切换版本)。其他 ARM64 设备未经实机验证。自编译程序及其动态库必须与服务器的系统、架构和 ABI 匹配。Windows 版 0.5.20 和 0.5.21 使用 `tela.dll` 作为 H3 引擎库。

## x86_64 更新 Tela

Tela 从 v0.5.2 起更换了上游运行时许可，使用时请查看对应版本的条款。[Tela v0.5.1 许可](https://github.com/sfumato-ai/tela/blob/v0.5.1/LICENSE) · [Tela v0.5.8 BSL 1.1 许可](https://github.com/sfumato-ai/tela/blob/v0.5.8/LICENSE)

Windows x64 和 Linux x86_64 都可以通过 **Update Tela** 选择 CUDA 构建，默认沿用当前构建。首次安装使用 cu128。选择 cu134 需要 NVIDIA 驱动支持 CUDA 13.0 或以上（R580+）。插件会在下载前检测驱动，并在启用新运行时前验证 CUDA 能否初始化。离线更新 cu134 时，把对应平台的归档（`tela-windows-x86_64-cu134.zip` 或 `tela-linux-x86_64-cu134.tar.gz`）放到插件根目录，选择 cu134 后点 **Install / update**。 [官方安装包和驱动要求](https://github.com/sfumato-ai/tela/releases/tag/v0.5.21)

在 **Tela Check Runtime 🐑** 节点点 **Update Tela**，或在插件目录运行 `python install.py --update`，即可安装当前插件清单里对应平台和 CUDA 构建的最新版本。ComfyUI Manager 日常更新插件时沿用当前仍在清单里的 Tela。切换运行时后，同一工作流会重新采样，固定种子的生成结果也可能变化。

如果新版跑某个工作流有问题，点 **Restore Previous Version** 恢复已安装的上一版本。这个选择会在重启后保留，下一次点 **Update Tela** 可以重新启用最新版。更新过程中即使关掉浏览器，ComfyUI 服务器仍会继续处理。重新打开页面后点 **Check Runtime** 可查看进度或当前启用的版本。

如果已经下载了清单内的最新归档，可以放到插件根目录并点 **Update Tela**。文件的 SHA-256 和清单匹配后即可安装。清单外的归档原样保留。手动管理也可以解压清单内的官方包，并在启动 ComfyUI 前把 `TELA_EXECUTABLE` 指向其中的可执行文件。

### 确认采样实际使用的运行时

**Check Runtime** 显示采样使用的可执行文件路径。优先使用 `TELA_EXECUTABLE`，其次是按钮指定的本机程序。x86_64 上还会依次查找共享运行时、插件托管的 `.runtime/`、旧版本地目录和系统 `PATH`。共享目录可通过 `TELA_HOME` 指定，也可放在模型库旁的 `tela-runtime/`。例如，根目录的 `active.json` 写入 `{"active":"v0.5.21"}` 时，对应子目录为 `tela-v0.5.21/bin/`。

使用外部指定或共享运行时时，普通升级和回滚不可用。请在对应目录管理版本。命令行安装器只管理插件自己的副本。按名称查找 Persona Pack 时，插件读取 `TELA_MODELS/refmods/`，未设置该环境变量时读取 `~/.tela/models/refmods/`。

需要释放磁盘空间时，先关闭使用本插件的 ComfyUI 实例，在插件目录运行 `python install.py --cleanup` 查看候选目录。确认后运行 `python install.py --cleanup --apply`。清理会保留当前版本、回滚版本和每种 CUDA 构建已安装的最新版。仅清理有安装记录的旧版和安装器明确标记的解压残留，无法确认来源的目录会保留。

### Windows 验证

Tela v0.5.20 已在 Windows V9 上验证普通音画续接与动态遮罩。141 帧画布继承 39 帧时，普通音画续接只调用一次渲染，保留区内的视频和音频 latent 与前一段末尾逐值相同。

Tela v0.5.19 已在 Windows V9 通过 FL2VA、Ref2VA、两阶段采样和一采实时预览的 GPU 实测。Windows 的两个 CUDA 构建可以并存安装，通过 **Restore Previous Version** 切回之前的构建。

插件 v0.10.0 已在 Linux x86_64 的 ComfyUI V9 上通过 AV Latent 两阶段实测，使用 RTX 3080 和 Tela v0.5.8（cu128）。Ref2VA 一采输出 320 × 192，将 AV Latent 放大后由 FL2VA 二采输出 480 × 288。两个视频均为 22 帧、24 fps，解码后的 32 kHz PCM 音轨逐字节一致。

**Check Runtime** 会显示实际使用的可执行文件、共享库、ABI 和 CUDA 状态。旧工作流可以继续使用原来的接线和保存值。在 ABI 4 下，原先开启 `vae_tileshare` 的工作流使用标准 INT8 解码。

旧版 **Tela Render 🐑** 节点需要 ComfyUI 进程的 PATH 能找到 `ffmpeg` 和 `ffprobe`。

### Linux 实测 · RTX 3060 12 GB

在原生 Linux x86_64、ComfyUI V9（0.44.2）、24 GiB 系统内存上使用 **Tela v0.5.20 cu128，H3 ABI 5**。以实际导出的 MP4 核对帧数、画面和音轨。测试使用本机的模型路径，表中列出实际运行尺寸。两种 Linux 构建均在 WSL2 通过了校验和、解包、ABI 和 CLI 检查。以下 GPU 结果仅适用于 cu128。

| 工作流 | 采样设置 | 成片 |
| --- | --- | --- |
| 三段音画续接 | Pika 6，3 × 90 帧，每个接缝重叠 39 帧 | 384 × 224，192 帧，8 秒 |
| 只续声音、只续画面（分别测试） | Pika 6，3 × 56 帧，重叠 22 帧，运行后释放 | 320 × 192，124 帧，视频 5.167 秒，音频 5.142 秒 |
| 三段独立二采 | 同样的段长和重叠量，开启 `anchor`，TaoMate 3 步 | 768 × 448，192 帧，8 秒 |
| Turbo 原生放大 | `3+1`，384 × 224 起步 | 768 × 448，39 帧，1.625 秒 |
| Turbo 原生放大，大画幅 | `3+1`，960 × 544 起步 | 1920 × 1088，141 帧，5.875 秒 |
| Ref2VA 多帧钉帧 | 两段各 39 帧，重叠 3 帧 | 480 × 288，75 帧，3.125 秒 |

上表中 960 × 544 起步的 **Turbo 3+1** 示例在 ComfyUI 中的执行时间约 **7 分 15 秒**。每 2 秒采样一次，整卡显存最高读数为 **11,399 MiB**。这是单次实测，其他机器的速度和显存占用可能不同。

音画续接时每段一采只调用一次渲染。独立二采与对应的 `anchor` 一采使用同一份缓存，导出后解码为 32 kHz PCM，音轨逐字节一致。三段工作流使用同一份 INT8 ConvRot 视频 VAE。三段示例的默认尺寸更大，首次试跑可以先将共用画布设为 384 × 224、90 帧，独立二采时将三处放大节点都设为 768 × 448。

**短段的音频时长。** H3 音频 latent 每秒 40 步。24 fps 下的 56 帧落在 93⅓ 步，按 93 步生成时每段约少 8.3 毫秒。两项 56 帧测试的成片音轨都比画面短约 25 毫秒。需要严格对齐时，优先选 39、90、141 等同时满足 H3 帧数规则和 40 Hz 音频时间网格的段长。重叠量可从 39 帧开始试，需小于段长。

这台机器将模型放在本地磁盘，设置了 `H3_HOST_RAM_MB=18432` 和 `H3_HOST_PIN_LIMIT_MB=8192`。它们是本次云机的内存设置。系统内存紧张时，Tela 会从磁盘读取部分权重。若显存回收反复超时，请参阅[模型驻留](#模型驻留)。

## 节点

| 节点 | 用途 |
| --- | --- |
| **Tela Check Runtime 🐑** | 点击 **Check Runtime** 检查运行时文件、Tela 启动和 CUDA 初始化。 |
| **Tela Image 🐑** | 使用 MiniMax H3 Image 生成单张图片。选择 2D 图像 VAE 后，将 `IMAGE` 输出接入 **保存图像**。 |
| **Tela FL2VA Sampler 🐑** | 文生视频及首尾帧生成。可按需接 `First Frame` 和 `Last Frame`。 |
| **Tela Ref2VA Sampler 🐑** | 全能参考。接入有序参考图、参考视频和参考音频。 |
| **Tela Segment Sampler 🐑** | 逐段采样，返回视频 latent、音频、AV latent 和渲染调用次数。保留重叠区，方便统一裁切和解码。 |
| **Tela Continuation Settings 🐑** | 从共用画布计算画面和音频裁切值，同时控制各段的续接模式、历史帧数和画面漂移校正。 |
| **Tela Add LoRA 🐑** | 选中一个文件后自动出现下一行。每行可独立设置权重（−10 至 10，默认 1）和应用方式。 |

两个采样器都支持 `empty latent` 一采和 `input latent` 二采。将解码后的 `IMAGE` 帧批次和 `AUDIO` 接入 **创建视频**，帧率设为 24，再接 **保存视频**。使用 VideoHelperSuite 时，把 **Video Combine** 的帧率设为 24，并打开 `save_output` 将成片保存到 ComfyUI 的输出目录。`video_latent` 可以接放大或下一阶段采样。

请分别选择模型、**Text Encoder**、**Video VAE** 和 **Audio VAE**。使用 `input latent` 时，Video VAE 需要能被 ComfyUI 加载。显存预算默认是 `auto`。

**INT8 TileShare** 可在 Tela v0.4.8（ABI 2）的 `empty latent` 模式下开启，默认关闭。开启后会改变相邻图块的处理方式，画面中可能出现块间接缝。使用 ABI 4 或 5 时，V2 会在提交采样时提示当前运行时不支持这个选项。原采样节点在这种情况下走标准 INT8 解码。

**Force Single Pass（强制不分段）** 默认关闭。在 `empty latent` 模式下开启后，Tela 会沿用所选显存预算，在一个窗口内采样整段视频。如果遇到显存不足，可以提高预算、降低分辨率或帧数，或者关闭此选项恢复自动分窗。控制台会显示分窗原因、窗口配置和逐窗提示词编码情况。

## 连接多个 LoRA 和参考素材

- **LoRA**。把 **Tela Add LoRA 🐑** 的输出接到 **Tela H3 Models**（V2）或 V1 采样器。在末尾空行继续选文件即可叠加，选 `none` 删除该行，权重设为 `0` 可暂停使用并保留设置。旧工作流仍可通过 `stack` 串联，先应用上游列表，再按本节点从上到下的顺序追加。不用 LoRA 时可留空 `lora_stack`。用 `pika_6` 时选择对应的 Pika FL2VA 或 Ref2VA LoRA。该预设固定为 6 步、降噪 1.0。
- **LoRA 应用方式**。新建节点默认用 `auto`。插件按每个阶段实际使用的主模型读取 Safetensors 文件头。识别到 INT8 或 BF16 时选 `fold`，预量化 INT4、NVFP4 或无法识别时选 `branch`。日志会显示每个自动选择的结果。一采、二采和图像生成都支持。已有工作流里手动选择的模式保持不变，参考专用 LoRA 请手动选 `ref`。
  - `fold` 在加载时合并权重，首次加载可能更慢，但能保留 [Tela 的 INT8 融合计算优化](https://github.com/sfumato-ai/tela/blob/v0.5.20/docs/cli.md#L592-L610)。`branch` 在推理时单独计算 LoRA。两种方式的输出可能有差异，复现旧结果时请保留原选项。
- **图片**。FL2VA 的 **First Frame** 和 **Last Frame** 分别指定片段的首帧和尾帧。Ref2VA 的 **Add Reference Picture** 每接一张就显示下一个插口，最多接 **9 张**。已接图片依次对应 `<Picture 1>`、`<Picture 2>` 等。
- **参考视频和音频**。**Reference Video (Ref2VA)** 接收一段引导视频，提示词用 `<Video 1>` 指代。接 `VIDEO` 时读取帧率并转为 24 fps。用 VideoHelperSuite 将其他帧率的素材载入为 `IMAGE` 时，请把 **force_rate** 设为 24。**Reference Audio (Ref2VA)** 需搭配参考图或引导视频。使用 Tela ABI 5 运行时，从 `empty latent` 开始采样可接最多三路独立参考音频。仅搭配参考图时，按接线顺序用 `<Audio 1>` 到 `<Audio 3>` 指代。只接一路独立参考音频时，它会替代引导视频伴音。接多路时，保留的视频伴音可能占用第一个音频编号。
- **Ref2VA 锁定首尾帧**。原版采样节点可接 **First Frame (Ref2VA)** 或 **Last Frame (Ref2VA)**，V2 在 **Tela Ref2VA References** 里接 **First Frame** 和 **Last Frame**。`empty latent` 模式下，Tela 把首尾帧追加在普通参考图之后并钉在指定帧上。普通参考图最多 9 张，仍从 `<Picture 1>` 开始编号。可以继续接入引导视频，也可在 **Persona Pack** 填已有 RefMod 的名称或路径。一采单独锁帧需要 Tela v0.5.1 或更新版本，与普通参考图混用需要 v0.5.8 或更新版本。`input latent` 模式下，ComfyUI 把首尾帧作为 H3 引导帧加进参考条件。**Persona Pack** 仅用于带锁帧的一采。
- **Keep Audio**。FL2VA 和 Ref2VA 在 `empty latent` 模式下会使用这条固定音轨。使用多路独立参考来生成新音频时，请断开此插口。选用 `input latent` 时，两个采样节点都会忽略此插口。

插件支持一段引导视频。使用 Tela v0.4.8 或 v0.5.1 时，插件支持一段独立参考音频。

## 模型文件

节点会读取 ComfyUI 的模型目录，以及 `extra_model_paths.yaml` 里配置的外置模型目录。

FL2VA 和 Ref2VA 节点都需在 **Text Encoder**、**Video VAE** 和 **Audio VAE** 下拉框中选择已登记的权重文件（推荐文件名见下表）。二采（`input latent`）由 ComfyUI 编码参考素材和解码输出帧。两阶段示例的一采和二采共用一份 INT8 ConvRot Video VAE。如果 ComfyUI 在二采时加载失败，在二采节点里换成 `minimax_h3_video_vae_fp16.safetensors`。工作流里单独的 **VAE Decode** 使用它连接的 VAE。

| ComfyUI 目录 | 文件 |
| --- | --- |
| `diffusion_models` | Tela 兼容的 H3 FL2VA 或 Ref2VA 视频 checkpoint。示例使用 Pruned INT8。 |
| `text_encoders` | `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` |
| `vae` | `minimax_h3_video_vae_int8_convrot.safetensors`、`minimax_h3_audio_vae_fp32.safetensors`。 |
| `loras` | Pika 要与 FL2VA 或 Ref2VA 匹配。三段示例用 Pika FL2VA，独立二采另用 TaoMate。原生放大首选 Pika FL2VA（4+2），Turbo 3+1 示例使用 FL2VA Turbo 8。 |
| `latent_upscale_models` | 两阶段工作流使用 `minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors`。 |

### 量化格式怎么选

以下按 **Tela v0.5.20** 区分可下载的权重和运行时精度。最小版按文件大小选择，推荐版采用本插件测试过的组合。体积按单个模型估算，单位为十进制 GB。

| 模型 | 最小版 | 推荐版 | 其他格式及限制 |
| --- | --- | --- | --- |
| FL2VA / Ref2VA 主模型 | Sfumato INT4，约 11.8 | Pruned INT8 ConvRot，20.97 | 支持匹配的 H3 BF16 和 Blackwell 专用 NVFP4（约 12.83）。 |
| H3 Image 主模型 | Sfumato INT4，约 11.79 | Pruned INT8 ConvRot，20.98 | 使用图片专用权重。另有 BF16 和 Blackwell NVFP4（约 12.84）。 |
| H3 专用 Qwen3-VL 32B 文本编码器 | INT4/W4A8，14.73 | INT8 ConvRot，27.14 | 支持匹配的 BF16 和 NVFP4/AWQ（15.69）。NVFP4 优先用于 Blackwell。 |
| 视频 VAE | 完整 INT8 ConvRot，2.81 / 3.17 | 同左 | 另有 FP16（5.21）。参考图需要编码器，纯解码权重不适用。 |
| 音频 VAE | 官方 FP32，0.61 | 同左 | 未确认可直接替换的 8 位或 4 位音频 VAE。 |
| 2D 图片 VAE | FP16，约 1.17 | MiniMax H3 Image FP16 | 上游还支持 [Ostris FP16](https://huggingface.co/ostris/ostris_h3_image_vae)。 |

**单个视频主模型 + 文本编码器 + 视频和音频 VAE** 约需 30.3 GB（双 INT4）、32.3 GB（双 NVFP4，Blackwell）、42.7 GB（INT4 主模型搭配 INT8 文本编码器）或 51.9 GB（双 INT8）。这些数字只算权重文件，不含 LoRA，也不能用来推算显存下限。

- 4 位权重请选择 Tela 兼容的完整 [Sfumato INT4](https://huggingface.co/sfumato-ai/MiniMax-H3-INT4) 或 [NVFP4](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4) 文件。主模型自动识别，INT4 默认走 W4A8，NVFP4 主模型限 sm_120 / sm_121。预量化主模型的 LoRA 用 `branch`，不能用 `fold` 或 pi-H3 DWD 叠加。不能仅凭量化名称判断其他来源的文件兼容。
- **独立二采或分段续接**建议保留 INT8 ConvRot 文本编码器。Windows V9、RTX 5080 上，Sfumato INT4 主模型搭配 INT8 编码器通过了 FL2VA 和 Ref2VA 的 Pika 6 一采、39 帧音画续接和 TaoMate 二采。
- **双 INT4** 可用于上述两种一采、FL2VA 原生 3+1 放大、H3 图片编辑。独立二采和回放续接要由 ComfyUI 加载文本编码器。本次 V9 把 Sfumato INT4 编码器识别成了 Mistral，遇到分词器报错 `json.loads(None)` 可换回 INT8 编码器，主模型可继续用 INT4。
- **四位模型不可随意混用。** Tela 拒绝了实测的 ComfyUI Pruned NVFP4 和 W4A8 Mixed 视频主模型。在 RTX 5080 上，Comfy-Org 的 [NVFP4 AWQ 文本编码器](https://huggingface.co/Comfy-Org/MiniMax-H3/tree/main/text_encoders) 搭配 Sfumato INT4 主模型通过了两种视频一采、音画续接、独立二采和图片编辑。
- RTX 5080 上，[Sfumato FL2VA NVFP4](https://huggingface.co/sfumato-ai/MiniMax-H3-NVFP4) 配 NVFP4 AWQ 编码器也通过了 Pika 6 一采、音画续接和独立二采。Ref2VA 和 Image 的 NVFP4 主模型未在本轮实测。
- 完整 INT8 视频 VAE 有同名的 2.81 GB 和 3.17 GB 两版，任选一份。上方容量按 3.17 GB 计算。两版均通过图片编辑、原生放大、Ref2VA 续接和独立二采。视频 VAE 的 `int4` 是上游解码计算选项，本插件不提供该开关，也无需下载 INT4 视频 VAE。详见 [Tela 模型说明](https://github.com/sfumato-ai/tela/blob/v0.5.20/README.md)和 [CLI 参数](https://github.com/sfumato-ai/tela/blob/v0.5.20/docs/cli.md)。

## 示例工作流

建议从 V2 示例开始。FL2VA 和 Ref2VA 各保留一份 V1 基础示例，已保存的 V1 工作流仍可使用。示例中的 **Tela Add LoRA** 默认使用 `auto`。需要复现旧示例时，将对应 LoRA 的 **Apply Mode** 改回 `branch`。

### Tela v0.5.20 · 面包店快递员

两份三段示例默认只需要一份 **H3 INT8 ConvRot 视频 VAE**。左侧模型配置传递文件路径，右侧 `VAELoader` 用同一文件创建 ComfyUI 的 VAE 对象，在拼接后统一解码。如果更换文件，请同步修改一采、二采和右侧加载器。旧版 ComfyUI 若无法读取量化权重，可将解码器换为 FP16。二采的 3D-Conv 放大模型是另一种模型。

两份三段示例的一采都用 Pika FL2VA LoRA 和 `pika_6`（固定 6 步，降噪 1）。画面漂移控制可选 `off` 或 `anchor`。若要试用 `dynamic` 或 `dynamic_anchor`，请先换用适配 Euler 的 LoRA，并将 A、B、C 的一采一起切换到 Euler。

默认每段 124 帧对应 37 个视频 latent 时间步。B、C 分别跳过前 39 帧对应的 12 个时间步，只追加 25 个时间步（85 帧）。音频按 24 fps 换算，跳过 1.625 秒，保留约 3.542 秒。左侧控制节点会自动计算这些值。

- [三段续接](example_workflows/Tela%20Segment%20Continuation.json)默认使用 `audio_video`。在 **Tela Continuation Settings** 里改一次，B、C 两段一起切换。`video_only` 只续画面，`audio_only` 只续声音并忽略画面漂移控制。每段默认 124 帧，重叠 39 帧，成片 294 帧（12.25 秒）。改变重叠量时，视频和音频裁切跟随调整。
- [三段续接与独立二采](example_workflows/Tela%20Segment%20Two%20Stage.json)默认开启 `anchor`。二采使用 TaoMate 3 步，保留本段一采原音。三个放大节点都按左侧 **视频规格** 中的画布宽高自动放大两倍。
- [Pika 4+2 原生放大](example_workflows/Tela%20Pika%20Native%20Upscale%20V2.json)通过 **Tela Native Upscale Settings** 接到 V2 采样器的 `options`。选择 `M+N`，分别设置放大前后的步数。选择 `denoise` 时先按采样器设定完成一采，再用 `refine_denoise` 细化。`off` 按原尺寸生成。主采样器使用 `empty latent`，denoise 保持 1。两阶段共用主模型和 LoRA。

两种放大示例都需要在 `models/latent_upscale_models` 中选择 H3 3D-Conv 放大权重。已有 AV Latent 或需要更换二采模型时，使用独立二采流程。

**如何设置原生放大的步数？** [Pika 原生放大示例](example_workflows/Tela%20Pika%20Native%20Upscale%20V2.json) 默认使用 [LMS FP16](https://huggingface.co/Alissonerdx/Minimax-H3-ComfyUI/blob/main/docs/latent-upscaler.md)。把放大模型放到 `models/latent_upscale_models`，也可选择已有的 H3 3D-Conv 模型。加速 LoRA 仍需单独接入，与 FL2VA 或 Ref2VA 主模型匹配。

- `M+N` 用同一条时间表。先跑 `low_res_steps` 步，放大 latent，再跑 `high_res_steps` 步。两项均为正整数，合计替代采样器的 steps，最多 100 步。旧工作流的 `2+1`、`3+1` 已移除，请改选 `M+N`，分别填入 2 和 1 或 3 和 1。
- `pika_6` 选择默认调度器，总步数必须为 6，例如 4+2 或 5+1。用 Euler 等采样器外接 `SIGMAS` 时，需提供 M+N+1 个值，最后一个为 0。
- 高级参数 `split_sigma` 默认为 0，沿用原时间表。手动指定切换噪声会改写分界点并重新计算后半段，建议 Pika 和自定义时间表保留 0。
- `upscale_only` 完成原采样后只放大，不做高分辨率采样。`denoise` 完成原采样后放大并细化。`off` 关闭放大。

**图片生成。** 在 **Tela Image 🐑** 中选择 H3 Image 主模型、Qwen3-VL 文本编码器和 H3 2D 图像 VAE。示例使用 `minimax_h3_image_pruned_int8_convrot.safetensors`、`qwen3vl_32b_minimax_h3_int8_convrot.safetensors` 和 `minimax_h3_image_vae_fp16.safetensors`，输出 2048 × 2048，显存预算为 `8gb`，步数为 Auto。 [Tela H3 Image 工作流](example_workflows/Tela%20H3%20Image.json)

**[图像编辑工作流](example_workflows/Tela%20H3%20Image%20Edit.json)** 在文生图的三份模型之外，还需要完整的 H3 视频 VAE 编码参考图。请在 **Tela Image** 的 **Image VAE** 下方，用 **Video VAE** 选择 INT8 ConvRot 或 FP16 文件，保留 **Image VAE** 的 2D 图片模型用于解码。纯文生图忽略 Video VAE。旧工作流缺少此选项时沿用 `auto`，由 Tela 在自己的模型目录查找。外置目录、子目录或改过文件名时建议手动选择。

在左侧 **加载图像** 中上传上个示例保存的蓝茶壶，或换成自己的图片。按原图比例设置宽高，两个数都取 32 的倍数。示例使用 2048 × 2048，固定种子 314159。

> In `<Picture 1>`, change the teapot from blue to bright red. Keep everything else unchanged.

换图时，写清要改哪个对象、改成什么，以及需要保留什么。参考图按已连接的端口顺序编号，最多 9 张。节点会参考原图重新生成整张图片，没有使用遮罩，未指定的细节也可能变化。

[![ComfyUI 实测，左侧蓝茶壶原图、中间编辑指令、右侧红茶壶结果](assets/tela-h3-image-edit.png)](assets/tela-h3-image-edit.png)

### 视频采样示例

| 工作流 | 示例用途 |
| --- | --- |
| [FL2VA 生成 V2](example_workflows/Tela%20FL2VA%20Sampler%20V2.json) | 输入提示词生成并保存视频，可按需接入首帧或尾帧。 |
| [FL2VA 实时预览和显存预算 V2](example_workflows/Tela%20FL2VA%20Preview%20and%20VRAM%20Budget%20V2.json) | 自定义预算为 `7230mb`，把 **Preview Frames** 设为大于 1 可预览动作。 |
| [Ref2VA 全能参考 V2](example_workflows/Tela%20Ref2VA%20Sampler%20V2.json) | 在一个节点中叠加 Pika 和角色替换 LoRA，接入双图、引导视频，并通过 **Keep Audio** 保留独立音轨。 |
| [Ref2VA 三路参考音频 V2](example_workflows/Tela%20Ref2VA%20Three%20Audio%20References%20and%20Sampler%20Override%20V2.json) | 使用 `res_multistep`、自定义 SIGMAS 和匹配的 Ref2V 四步 LoRA。 |
| [H3 两阶段放大 V2](example_workflows/Tela%20H3%20Two%20Stage%20V2.json) | Pika Ref2VA 一采，用 H3 3D 放大模型放大 AV Latent，再用 TaoMate FL2VA 二采。成片保留一采音轨。 |
| [Ref2VA 首尾帧两阶段放大 V2](example_workflows/Tela%20Ref2VA%20First%20and%20Last%20Frames%20Two%20Stage%20V2.json) | 两次采样都接两张参考图，首尾帧只在一采锁定。首尾帧自动按画布尺寸裁切。默认把 AV Latent 从 544 × 960 等比放大到 1088 × 1920 后二采，成片保留一采音轨。需要 Tela v0.5.8 或更新版本。 |

导入后请按本机环境选择模型文件和参考素材。修改输出规格时，宽高取 32 的倍数，帧数取 `17 × n + 5`。

### 两阶段接线

1. **一采**。把 **Empty MiniMax H3 AV Latent** 接入 **Tela Ref2VA Sampler V2 🐑**，将起点设为 `empty latent`。示例用 `pika_6`、降噪 1.0，并用 **Tela Add LoRA 🐑** 接入 Pika。
2. **二采**。把一采节点的 **AV Latent** 经 **MiniMax H3 Latent Upscale With Model** 接入 **Tela FL2VA Sampler V2 🐑**，将起点设为 `input latent`。放大节点会保留音频 latent，二采会固定这段音频来细化画面。示例用 Euler 3 步、降噪 0.2，并接入 TaoMate。将二采图像和一采原始的 **AUDIO** 接入 **Create Video** 合成。

首尾帧示例的两次采样都用 **Ref2VA**。导入后替换首帧、尾帧和两张参考图。二采的首尾帧插口留空，让片头、片尾与相邻帧的过渡更自然。V2 为两次采样各接一个 **Tela Ref2VA References** 节点。

## 开发验证

在插件目录运行 `python -m unittest discover -s tests -v`。
运行 `node tests/test_workflows.mjs` 可检查示例连线、V1 控件顺序迁移和图片节点的模型路径。
