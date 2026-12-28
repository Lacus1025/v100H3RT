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
- **无稀疏、无分块、无分窗**。默认整段执行 DiT，使用稠密全局注意力，不对序列或 FFN 分块。每一帧都能关注整段视频、音频和文本。
- **四卡并行**。DiT、Qwen 和视频 VAE 通过 NVLink 做四卡张量并行（TP4）。Turbo LoRA 在加载时合并到权重分片中。

## 性能

**4×V100 SXM2 16 GiB，FP16 全局注意力，无稀疏、无分块、无分窗。** 使用单张参考图、Ref8 v1.1 Turbo LoRA、8 步、固定种子 42，生成 24 fps 静音 MP4。

下表为每卡功耗上限 200 W、核心频率上限 1297 MHz 的实测结果。

| 分辨率 |  时长 | 端到端耗时 | 采样峰值 / 卡 | 全程峰值 / 卡 |
| ------ | ----: | ---------: | ------------: | ------------: |
| 480p   |  2 秒 |    107.4 s |     10.38 GiB |     11.97 GiB |
| 480p   |  5 秒 |    135.7 s |     10.75 GiB |     11.97 GiB |
| 480p   | 10 秒 |    204.3 s |     11.39 GiB |     11.97 GiB |
| 720p   |  2 秒 |    121.0 s |     10.77 GiB |     11.97 GiB |
| 720p   |  5 秒 |    214.5 s |     11.59 GiB |     11.97 GiB |
| 720p   | 10 秒 |    480.1 s |     13.03 GiB |     13.03 GiB |
| 900p   |  2 秒 |    159.8 s |     11.17 GiB |     11.97 GiB |
| 900p   |  5 秒 |    361.0 s |     12.46 GiB |     12.46 GiB |
| 900p   | 10 秒 |    958.2 s |     14.71 GiB |     14.71 GiB |
| 1080p  |  2 秒 |    220.6 s |     11.61 GiB |     11.97 GiB |
| 1080p  |  5 秒 |    577.9 s |     13.42 GiB |     13.42 GiB |
| 1080p  | 10 秒 |   显存不足 |            — |            — |

1080p 生成 10 秒时，仅 DiT 权重和工作区每卡就需要 **16.02 GiB**，工作区分配失败。较短视频的显存峰值主要来自 Qwen 文本编码。

### 720p · 5 秒各阶段耗时（200 W）

| 阶段                                     |                耗时 |
| ---------------------------------------- | ------------------: |
| 初始化                                   |            12.873 s |
| 提示词编码（含 Qwen 加载）               |            30.417 s |
| 参考图编码                               |             4.370 s |
| 采样（含 DiT 加载和 refiner）            |           142.810 s |
| 视频解码（含 VAE 上传）                  |            19.832 s |
| MP4 封装                                 |             2.664 s |
| 进程启动、退出等未单独计时的开销（差额） |             1.564 s |
| **端到端合计**                     | **214.530 s** |

### 720p · 5 秒各阶段耗时（300 W，锁频 1400 MHz）

保持同一张参考图、提示词、种子、几何和预打包权重，将每卡功耗上限提高到 300 W，并把核心频率锁定在 1400 MHz（`nvidia-smi` 实际档位为 1402 MHz）复测。采样阶段 8 步每步前向从约 15.4 s 降到约 12.9 s；端到端从 214.530 s 降到 194.536 s，耗时减少 19.994 s（−9.32%，等效吞吐约 +10.3%）。

| 阶段                                     | 200 W / 1297 MHz | 300 W / 1400 MHz |          变化 |
| ---------------------------------------- | ---------------: | ---------------: | ------------: |
| 初始化                                   |          12.873 s |          14.125 s |       +1.252 s |
| 提示词编码（含 Qwen 加载）               |          30.417 s |          31.019 s |       +0.602 s |
| 参考图编码                               |           4.370 s |           4.320 s |       −0.050 s |
| 采样（含 DiT 加载和 refiner）            |         142.810 s |         121.452 s |      −21.358 s |
| 视频解码（含 VAE 上传）                  |          19.832 s |          19.475 s |       −0.357 s |
| MP4 封装                                 |           2.664 s |           2.588 s |       −0.076 s |
| 进程启动、退出等未单独计时的开销（差额） |           1.564 s |           1.557 s |       −0.007 s |
| **端到端合计**                     |     **214.530 s** |     **194.536 s** | **−19.994 s** |

采样阶段耗时减少 14.96%（等效吞吐约 +17.6%）。采样 8 步期间，每卡实测平均功耗约 273–289 W，平均 SM 频率约 1.38 GHz；其余阶段的波动主要来自页缓存和系统负载。200 W 与 300 W 两次运行生成的未裁切 `720p5s` 原始 MP4 逐字节一致（SHA-256 `8b26a335...f36274`），裁切后为 1280×720、24 fps、120 帧、5.000 s。

### 固定输入、换种子生成一条新视频的耗时估算

下表按 200 W 配置估算：假设复用模型权重、提示词和参考图的编码结果，以及 refiner 输出，**720p 生成 5 秒视频约需 144.8 秒**。

| 分辨率 |  时长 |  8 步采样 | 视频解码 | MP4 封装 |                合计 |
| ------ | ----: | --------: | -------: | -------: | ------------------: |
| 480p   |  2 秒 |  17.060 s |  4.567 s |  0.965 s |  **22.592 s** |
| 480p   |  5 秒 |  40.133 s |  9.037 s |  1.603 s |  **50.773 s** |
| 480p   | 10 秒 | 101.968 s | 16.076 s |  2.608 s | **120.652 s** |
| 720p   |  2 秒 |  41.246 s |  7.247 s |  1.845 s |  **50.338 s** |
| 720p   |  5 秒 | 126.066 s | 16.107 s |  2.664 s | **144.837 s** |
| 720p   | 10 秒 | 372.640 s | 32.142 s |  4.084 s | **408.866 s** |
| 900p   |  2 秒 |  76.361 s | 12.910 s |  2.476 s |  **91.747 s** |
| 900p   |  5 秒 | 257.484 s | 29.449 s |  3.930 s | **290.863 s** |
| 900p   | 10 秒 | 823.823 s | 58.070 s |  5.341 s | **887.234 s** |
| 1080p  |  2 秒 | 128.575 s | 18.322 s |  2.692 s | **149.589 s** |
| 1080p  |  5 秒 | 461.184 s | 41.603 s |  4.415 s | **507.202 s** |

采样列扣除了日志中合并计时的 DiT 加载和 refiner，解码列扣除了 VAE 上传。更换提示词或参考素材时，需另计相关编码和 refiner 耗时。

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

[下载 Linux x86_64 · SM70 预编译包](https://github.com/Lacus1025/v100H3RT/releases/download/v0.0.2/v100h3rt-0.0.2-linux-x86_64-sm70.tar.gz) · [SHA-256 校验文件](https://github.com/Lacus1025/v100H3RT/releases/download/v0.0.2/SHA256SUMS)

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
