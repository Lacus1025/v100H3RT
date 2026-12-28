```text
  ▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 █                █          ▄▄    ▄▄▄▄   ▄▄▄▄  ▄▄  ▄▄ ▄▄▄▄▄  ▄▄▄▄▄▄ ▄▄▄▄▄▄
 █  █▄       ▄    █        ▄███   ██  ██ ██  ██ ██  ██     ██ ██  ██   ██
 █  ███▄   ▄ █ ▄  █  ██  ██  ██   ██  ██ ██  ██ ██████  ▄██▀  █████▀   ██
 █  ██▀    █ █ █  █  ██  ██  ██   ██  ██ ██  ██ ██  ██     ██ ██ ▀█▄   ██
 █  ▀        ▀    █   ▀██▀ ▄▄██▄▄  ▀██▀   ▀██▀  ██  ██ ▀███▀  ██  ██   ██
  ▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
```

# v100H3RT

在 **4 张 V100 SXM2 16 GiB** 上运行 MiniMax H3 Ref2VA。输入提示词和参考图、视频或音频，生成带声音的 MP4。

- **FP16 推理**。权重加载时转换为 FP16，主激活和卡间通信使用 FP16，矩阵乘法使用 FP32 累加。
- **注意力模式**。默认整段执行 DiT，使用稠密全局注意力。可通过 `H3RT_SOL_TAU=1` 启用 Sol-Attn 块稀疏注意力。
- **四卡并行**。DiT、Qwen 和视频 VAE 通过 NVLink 做四卡张量并行（TP4）。Turbo LoRA 在加载时合并到权重分片中。

## 性能

4×V100 SXM2 16 GiB，单卡功耗上限 **300 W**，核心锁频目标 **1400 MHz**。驱动使用 1402 MHz 档位，高负载下实测 SM 频率会低于该值。使用同一份 SM70 构建和预打包权重，FP16、单张参考图、Ref8 v1.1 Turbo LoRA、8 步、种子 42，输出 24 fps 静音 MP4。每个组合实测一次，相邻测试之间冷却 2 分钟。

**Sol 关**使用默认稠密全局注意力。**Sol 开**设置 `H3RT_SOL_TAU=1`，仅改变 DiT 主干注意力。相同种子下，画面细节和构图也可能变化。

### 1.0 MP（1344×768）· 5 秒各阶段耗时

端到端取 `generate` 进程启动至退出的墙钟时间，包含权重加载和 MP4 封装。各阶段耗时受页缓存和系统负载影响。

| 阶段 | Sol 关 | Sol 开 |
| --- | ---: | ---: |
| 初始化 | 17.068 s | 15.768 s |
| 提示词编码（含 Qwen 加载） | 39.982 s | 37.071 s |
| 参考图编码 | 4.877 s | 4.961 s |
| 采样（含 DiT 加载和 refiner） | 145.563 s | 87.938 s |
| 视频解码（含 VAE 上传） | 25.020 s | 24.140 s |
| MP4 封装 | 3.019 s | 3.255 s |
| 启动、退出等其余开销 | 1.722 s | 1.483 s |
| **端到端** | **237.251 s** | **174.616 s** |

### 各分辨率和时长的采样耗时

下表使用日志中的 `Sample` 阶段计时，包含 DiT 加载、refiner 和 8 步采样。提示词和参考图编码、视频解码及封装另计。耗时减少比例按未取整数据计算。

| 像素档位 | 分辨率 | 请求时长 | Sol 关 | Sol 开 | 耗时减少 |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.7 MP | 1120×640 | 2 秒 | 48.667 s | 39.444 s | 19.0% |
| 0.7 MP | 1120×640 | 5 秒 | 91.855 s | 65.362 s | 28.8% |
| 0.7 MP | 1120×640 | 10 秒 | 226.210 s | 122.494 s | 45.8% |
| 1.0 MP | 1344×768 | 2 秒 | 62.330 s | 48.451 s | 22.3% |
| 1.0 MP | 1344×768 | 5 秒 | 145.563 s | 87.938 s | 39.6% |
| 1.0 MP | 1344×768 | 10 秒 | 403.726 s | 191.019 s | 52.7% |
| 1.5 MP | 1632×928 | 2 秒 | 94.478 s | 71.291 s | 24.5% |
| 1.5 MP | 1632×928 | 5 秒 | 251.413 s | 142.024 s | 43.5% |
| 1.5 MP | 1632×928 | 10 秒 | 805.022 s | 324.464 s | 59.7% |

分辨率按宽高为 32 的倍数选取。2、5、10 秒分别请求 48、120、240 帧，模型按时间网格补齐至 56、124、243 帧。测试保留原始输出，未裁切。

## 模型下载

将文件按原名保存到 `$MODEL_DIR` 下的对应目录。快速开始需要前四项，生成带声音的 MP4 时再下载音频 VAE。

| 文件          | 下载                                                                                                                                               | 保存目录              |
| ------------- | -------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------- |
| Ref2VA 主模型 | [DiT · BF16](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors)                  | `diffusion_models/` |
| 文本编码器    | [Qwen3-VL 32B · INT4 ConvRot](https://huggingface.co/Merserk/MiniMax-H3-INT4-ConvRot/resolve/main/qwen3vl_32b_minimax_h3_int4_convrot.safetensors) | `text_encoders/`    |
| 视频 VAE      | [Video VAE · FP16](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors)                             | `vae/`              |
| Turbo LoRA    | [Ref2V · 8 步 v1.1](https://huggingface.co/lightx2v/Minimax-h3-Turbo/resolve/main/minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors) | `loras/`            |
| 音频 VAE      | [Audio VAE · FP32](https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_audio_vae_fp32.safetensors)                             | `vae/`              |

## 预编译包

[下载 Linux x86_64 · SM70 预编译包](https://github.com/Lacus1025/v100H3RT/releases/download/v0.0.3/v100h3rt-0.0.3-linux-x86_64-sm70.tar.gz) · [SHA-256 校验文件](https://github.com/Lacus1025/v100H3RT/releases/download/v0.0.3/SHA256SUMS)

预编译包适用于 glibc 2.43 及以上的 Linux 系统，需安装 NVIDIA 驱动、CUDA 12 运行库、cuBLAS、cuBLASLt、FFmpeg 和 FFprobe。解压后进入包目录，按[模型下载](#模型下载)准备权重，即可运行[快速开始](#快速开始)中的命令。请将 `libh3rt_sm70.so` 与可执行文件放在同一目录。

## 环境与构建

- Linux，4 张 V100 SXM2 16 GiB，建议四卡两两通过 NVLink 直连。
- NVIDIA 驱动、CUDA Toolkit、cuBLAS 和 cuBLASLt，NCCL 可选。
- 支持 Edition 2024 的 Rust 和 Cargo。
- FFmpeg（启用 `libx264`）和 FFprobe。运行参考素材回归脚本还需要 Python 3。

在仓库根目录构建 V100 后端。

```sh
cargo build --release --features sm70
```

## 快速开始

准备一张参考图 `cat.png`，将 `MODEL_DIR` 改为本地模型目录。下面的命令会生成一段低分辨率的静音视频，适合先检查模型加载和输出。

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MODEL_DIR=/path/to/models

target/release/v100h3rt generate \
  --model-dir "$MODEL_DIR" --backend-config examples/h3-text.json \
  --reference-image cat.png --prompt '图中的猫缓慢转头看向窗外，镜头保持固定。' \
  --width 320 --height 192 --frames 39 --steps 8 --seed 42 \
  --budget 16000000000 --video-only --output cat.mp4
```

8 步采样默认加载 Ref8 v1.1，强度为 1.0。去掉 `--video-only` 即可输出带音轨的 MP4。加上 `--save-wav` 可单独保存音轨，`--save-latent latent.safetensors` 可保存双路 latent。

### V100 上启用 Sol-Attn（实验性）

使用 v0.0.3 或更新版本，在 `generate` 命令前加 `H3RT_SOL_TAU=1` 即可启用。未设置或设为零时使用原有注意力路径。阈值须为有限非负数。

```sh
H3RT_SOL_TAU=1 target/release/v100h3rt generate \
  --model-dir "$MODEL_DIR" --backend-config examples/h3-text.json \
  --reference-image "$MODEL_DIR/../input/ref_env.png" \
  --prompt '傍晚，镜头缓慢向前移动，风吹动树叶。' \
  --width 1280 --height 736 --frames 120 --steps 8 --seed 42 \
  --budget 16000000000 --video-only --output sol-raw.mp4
ffmpeg -i sol-raw.mp4 -vf crop=1280:720:0:8 -frames:v 120 -an -c:v libx264 -crf 15 -pix_fmt yuv420p sol.mp4
```

仅作用于 SM70 整段 TP4 的 DiT 主干，每步每层按头重新选块。64 个 token 为一块，条件前缀所在的行和列、对角及相邻块始终保留。其余块按中心化池化分数和阈值 $\tau$ 选取。增大正阈值通常会减少精确计算量，也可能改变画面。未选块按实际长度和块内 V 之和参与 softmax 补偿。

不能与 `H3RT_TEMPORAL_RADIUS`、CUDA Graph、Ring KV 或分段归约同时使用。每头最多 8192 个块。实现与数值对照见 [CUDA 路由](native/sm70/sol.cuh)、[CPU 参考](src/ops/sparse/sol.rs) 和 [算子测试](tests/ops.rs)。

## 多素材参考

用 `--reference-image`、`--video` 和 `--audio` 传入参考素材，最多支持 9 张图片、3 段视频和 3 条独立音频。

要指定素材顺序或为某段视频绑定音轨，可按 [reference8.json](examples/reference8.json) 填写请求。先将 `references` 中的示例路径换成自己的素材路径，再运行以下命令。

```sh
target/release/v100h3rt generate --catalog-root "$MODEL_DIR" \
  --backend-config examples/h3-text.json --request examples/reference8.json \
  --budget 16000000000
```

### encode-prompt：提示词编码与保存

`encode-prompt` 只运行提示词编码链路（素材解复用与展示预处理、视觉塔、BPE、MRoPE、Qwen prefill），把未归一化 context 与逐 token 模态标签保存为 safetensors。它**不加载** DiT 权重、视频/音频 VAE 与采样器，不进入 Sample/Decode/Mux，不生成视频；只读 DiT 权重头部核对 `text_dim`。

两种输入形式（与 `generate` 相同、互斥）：

- 请求形式：`--request <request.json> --catalog-root <models>`；
- 直接参数形式：`--model-dir <models> --prompt <文本>`，可选 `--width 832` / `--height 480` / `--frames 81` 与 `--reference-image` / `--image` / `--video` / `--audio`。

`--backend-config`（声明 Qwen/视觉塔结构的 `text` 段）与 `--output`（提示词文件路径，与请求 JSON 里的视频 output 无关）必填。

```sh
# 请求形式（sm70 构建，GPU 提示词链路；调用方设置 CUDA_VISIBLE_DEVICES 四卡）
target/release/v100h3rt encode-prompt \
  --catalog-root "$MODEL_DIR" --backend-config examples/h3-text.json \
  --request examples/reference.json --output reference-prompt.safetensors

# 直接参数形式（默认构建的 --host-reference 调试路径；
# backend-config 的 text.dtype 只允许 bf16/fp16）
target/debug/v100h3rt encode-prompt \
  --model-dir "$MODEL_DIR" --backend-config <backend-config.json> \
  --prompt '图中的猫缓慢转头看向窗外，镜头保持固定。' \
  --reference-image cat.png \
  --output cat-prompt.safetensors --host-reference
```

保存文件为标准 4 字节头长 safetensors：

| 键                      | dtype | 形状      | 内容                                            |
| ----------------------- | ----- | --------- | ----------------------------------------------- |
| `prompt.context`        | F32   | `[1, L, E]` | Qwen 输出的未归一化 context（行主序 `[L, E]`） |
| `prompt.tags`           | U8    | `[L]`     | 逐 token 模态标签：0=Vision，1=Text，2=Audio    |
| `__metadata__.format`   | 字符串 | —         | `v100h3rt-prompt-v2`                            |
| `__metadata__.token_count` / `hidden` / `input_fingerprint` | 字符串 | — | L、E（十进制）与输入指纹（u64 十进制）     |
| `__metadata__.prompt_text` / `text_model` | 字符串 | — | 提示词原文与文本模型相对路径（与请求 JSON 一致） |
| `__metadata__.ref_digest` | 字符串 | — | 参考素材部分指纹（u64 十进制；含素材种类/顺序/内容） |

`input_fingerprint` 覆盖提示词文本、文本模型/配置/模板版本与参考素材种类/顺序/内容及实际视觉预处理输入（`ref_digest` 是其参考素材部分）；**不含** seed/steps/output/overwrite 等采样参数，可据此判断提示词文件是否与当前请求和配置匹配。

写入为原子写（同目录临时文件 + rename），输出已存在时默认拒绝，须 `--overwrite` 才替换。退出码：0 = 成功，1 = 参数/请求/校验失败，2 = 编码（执行）阶段失败。默认构建仅允许 `--host-reference` 调试路径；sm70 构建走 GPU 提示词链路，需 `--backend-config` 并由调用方设置 `CUDA_VISIBLE_DEVICES`（四张互联卡）。

### generate --saved-prompt：复用保存的提示词

`encode-prompt` 之后，用 `generate --saved-prompt <prompt.safetensors>` 完成后续采样、解码与封装：完全跳过 Prompt 阶段——不加载 Qwen、视觉塔或词嵌入，不实例化提示词编码器。请求仍负责参考素材、几何、seed、steps、output 与模型路径；纯文本请求直接进入 Sample，带参考素材时仍按需经 VAE 编码条件 latent（EncodeVideo/EncodeAudio），因为 DiT 采样需要条件 latent。

```sh
# 第一步：编码并保存提示词（默认构建 --host-reference 调试路径；
# sm70 构建走 GPU 提示词链路，调用方设置 CUDA_VISIBLE_DEVICES 四卡）
target/debug/v100h3rt encode-prompt \
  --catalog-root "$MODEL_DIR" --backend-config <backend-config.json> \
  --request examples/reference.json --output reference-prompt.safetensors \
  --host-reference

# 第二步：复用保存的提示词生成（请求形式；默认构建 --host-reference
# 仍须 --backend-config 声明 VAE 结构，sm70 下则无需）
target/debug/v100h3rt generate \
  --request examples/reference.json --catalog-root "$MODEL_DIR" \
  --saved-prompt reference-prompt.safetensors \
  --budget 16000000000 --host-reference

# 直接参数形式（sm70 构建）
target/release/v100h3rt generate \
  --model-dir "$MODEL_DIR" \
  --reference-image cat.png --prompt '图中的猫缓慢转头看向窗外，镜头保持固定。' \
  --width 320 --height 192 --frames 39 --steps 8 --seed 42 \
  --saved-prompt cat-prompt.safetensors \
  --budget 16000000000 --video-only --output cat.mp4
```

生成前在任何 GPU/VAE 资源初始化之前读取并校验提示词文件：文件可读、`format` 版本正确、`context` 为 F32 `[1, L, E]`、`tags` 为 U8 `[L]`、数值有限、`L>0`、`E` 等于当前 DiT 的 `text_dim`；含视觉参考时 tags 不能全为 Text。随后按当前请求重核 `input_fingerprint`：

- 提示词文本、文本模型（`models.text`）或参考素材种类/顺序/内容（实际视觉预处理输入）变化时拒绝复用，报错带提示词文件路径与变化分量；
- seed、steps、output、`--overwrite`、`--video-only`、`--save-wav`、`--save-latent`、`--budget`、`--window` 等不影响已编码提示词的参数可自由改变；
- 附带 `--backend-config` 时再核 `input_fingerprint` 全值（文本配置段）。

退出码与 `generate` 一致：0 = 成功，1 = 参数/请求/校验失败（含提示词文件复用拒绝），2 = 执行阶段失败。

### encode-prompts / generate-batch：批量编码与批量生成

批量流程把提示词编码和视频生成分成两个目录级步骤。

1. 把一组请求 JSON 放进同一目录（只扫描该目录直接子项中的 `*.json`，文件名去扩展名即任务 `id`，按文件名排序）；
2. `encode-prompts` 只装载一次文本编码后端，逐条编码并写出自包含的提示词目录；
3. `generate-batch` 读取该目录中的 `batch.json`、请求快照和全部 `*.safetensors`，先整批校验提示词与输入素材，再**只装载一次 DiT/VAE/采样器**，逐条切换 context、seed 与输出路径完成采样、VAE 解码和封装。

```sh
# 目录内每个任务对应一个现有请求 JSON，例如 requests/cat.json、requests/dog.json
target/release/v100h3rt encode-prompts \
  --requests-dir requests --output-dir prompt-bank \
  --catalog-root "$MODEL_DIR" --backend-config examples/h3-text.json

# 默认输出到 prompt-bank/outputs/<id>.mp4；也可用 --output-dir 指定成品目录
target/release/v100h3rt generate-batch \
  --prompt-dir prompt-bank --output-dir videos \
  --catalog-root "$MODEL_DIR" --budget 16000000000
```

提示词目录布局固定且由命令管理：

| 路径 | 内容 |
| ---- | ---- |
| `batch.json` | 批量清单，记录 `format: v100h3rt-batch-v1` 与 `id → prompt/request` 映射 |
| `prompts/<id>.safetensors` | 该任务的 `v100h3rt-prompt-v2` 提示词文件 |
| `requests/<id>.json` | 规范化请求快照；参考素材路径已转为绝对路径，`seed`、`steps`、几何等采样参数保留 |
| `outputs/<id>.mp4` | `generate-batch` 默认成品位置（可用 `--output-dir` 覆盖） |

配套约束与行为：

- 同一批任务的 `models`、`turbo` 和 `steps` 必须一致；几何、提示词、seed、参考素材可以逐条不同。模型路径只装载一次，切换到下一条时只重建 Prefix/refiner 与当前请求工作区。每条请求采样结束后先释放其 DiT 请求工作区（四卡已融合权重常驻），GPU VAE 编解码器逐条按需上传、编码阶段结束/解码后释放，不跨请求缓存——VAE 权重与解码工作区不能叠加在常驻 DiT 权重与请求工作区之上（显存 OOM），代价是每条约几秒的 VAE 重新上传。
- `encode-prompts` 显式开启 GPU 缓存复用并共用同一个 `PromptHost`，不会每条重新装载 Qwen/视觉塔/词嵌入；整批提示词编码并落盘后会立即释放 Qwen/视觉塔 GPU 缓存，再发布批量目录。单条 `encode-prompt` 在单次 `forward` 返回后释放；单条 `generate` 在 Prompt 完成后、进入 Sample 装载 DiT 前释放，避免纯文本模式下约 9 GB 文本编码器显存与 DiT 权重叠加。编码失败会清理暂存目录，不留下半成品提示词目录。
- 批量提示词输出目录非空时默认拒绝；`--overwrite` 仅替换带有效 `batch.json` 的已有批量目录，不覆盖普通目录。
- `generate-batch` 在执行前逐条校验提示词文件、输入指纹、素材文件与输出冲突；`--save-wav`、`--video-only`、`--budget`、`--window`、`--lora-catalog` 与 `--ffmpeg/--ffprobe` 的语义沿用单条命令。`--host-reference` 仍需 `--backend-config`；sm70 的保存提示词路径继续跳过 Qwen/词嵌入。
- 批量命令不暴露 `--seed`/`--steps` 覆盖：每条采样参数保存在对应请求快照里。

## 分辨率、帧数与显存

- 宽高均取 32 的倍数。24 fps 下，请求 24、72、120、240 帧时，模型分别生成 39、73、124、243 帧。
- `--budget` 指定每张卡的显存预算，单位为字节。
- 长视频显存不足时，可加上 `--window 17:7`。每个窗口包含 17 个视频 latent 帧，相邻窗口重叠 7 帧。工作区按最大窗口分配，完整 latent 和解码输出仍随片长增长。

## 缓存与环境变量

| 变量                     | 作用                            |
| ------------------------ | ------------------------------- |
| `CUDA_VISIBLE_DEVICES` | 选择四张互联 GPU                |
| `CUDA_DEVICE_ORDER`    | 建议设为 `PCI_BUS_ID`         |
| `H3RT_PACK_DIR`        | 保存 `.h3p` 分卡 FP16 权重包  |
| `H3RT_PACK_MODELS`     | 限制打包模型，例如 `qwen,vae` |
| `H3RT_TEXT_CACHE_DIR`  | 复用文本编码缓存                |
| `H3RT_VAE_BLEND4`      | 启用空间块边界的四块融合        |
| `H3RT_TEMPORAL_RADIUS` | 可选滑动注意力半径（latent 帧） |

## 仓库结构

```text
src/          Rust 控制层、模型、分片、调度、缓存和主机参考实现
native/       项目内自包含 C ABI、最小运行时与 SM70 CUDA 内核
catalog/      模型结构与 LoRA 登记表
examples/     请求样例、回放与基准脚本
benches/      主机侧性能基准
tests/        单元、集成与固定样例测试
```

## 测试

```sh
cargo check --all-targets
cargo test
```

在四张 V100 上运行 SM70 测试。

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
cargo test --release --features sm70 -- --test-threads=1
```
