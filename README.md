# v100H3RT

面向 **4×V100 SXM2 16 GiB** 的 H3 音视频生成运行时。

> **原版 FP16 模型路径**：使用原始 DiT、Qwen、VAE 结构与检查点，加载期统一转换为受检 FP16；默认整段稠密全局注意力，无稀疏近似、无序列切分、无 FFN 分块、无推理低比特量化，保留完整跨帧可见性和原始采样语义。

## 性能

### 端到端生成

测试配置：Ref2VA 原版 FP16 + Ref8 v1.1，720p / 5 s / 8 步，请求 120 帧，生成 124 帧后封装为 1280×720、24 fps、5 s MP4；4×V100 SXM2 16 GiB，NVLink TP4，200 W 自动时钟，seed 42，命中分卡权重包。

| 阶段 | 上一版 | 当前版本 | 变化 |
|---|---:|---:|---:|
| 初始化 | 17.417 s | **12.732 s** | -4.685 s |
| Prompt | 33.891 s | **24.525 s** | -9.366 s |
| Sample（含 DiT 加载与 refiner） | 154.511 s | **138.599 s** | -15.912 s |
| DecodeVideo | 28.264 s | **19.486 s** | -8.778 s |
| Mux | 2.770 s | **2.589 s** | -0.181 s |
| **端到端总耗时** | **236.853 s** | **197.932 s** | **-38.921 s（-16.43%）** |

当前版本中，DiT 加载与 refiner 为 **17.652 s**；8 次 DiT 前向合计 **118.764 s**，单次均值 **14.846 s**，相比上一版的平均 15.926 s 降低 6.79%。

### 单步生成 Profile

720p / 5 s 形状，$T=34486$，完整分段 CUDA event 累计。随后合入的 D128 SDPA 优化将端到端中的平均单次 DiT 前向进一步降至 **14.846 s**：

| 项目 | 耗时 | 占单步 |
|---|---:|---:|
| 单步总耗时 | **15.7067 s** | 100% |
| 全局注意力 SDPA 区段（含 prepare_qkv） | 10.3086 s | 65.63% |
| QKV 投影 | 1.5007 s | 9.55% |
| FFN | 2.5757 s | 16.40% |
| 输出投影 | 0.4206 s | 2.68% |
| 注意力通信 | 0.3173 s | 2.02% |
| FFN 通信 | 0.1607 s | 1.02% |
| 采样更新 | 0.1053 s | 0.67% |
| 其他 | 0.3178 s | 2.02% |

### GPU 显存

| 项目 | 占用 |
|---|---:|
| DiT 常驻权重 | 10,165,446,448 B / 卡（9.47 GiB） |
| DiT 单步峰值 | 11,820 MiB / 卡 |
| Prompt 峰值 | 12,226 MiB / 卡 |

### 核心优势

- **原版 FP16 质量路径**：权重、主激活和通信载荷为 FP16，矩阵乘、归约和统计使用 FP32 累加。
- **完整全局注意力**：默认整段生成，文本、音频与视频 token 完整互相可见，不启用稀疏跳块或局部窗口近似。
- **无分块退化**：默认不切分序列、不切分 FFN、不降低分辨率；长视频可按需显式开启 `--window` 滑窗。
- **四卡 TP4 / NVLink**：DiT、Qwen 与视频 VAE 均按四卡分片，常驻权重在多次前向间复用。
- **Turbo LoRA**：装载期融合进 FP16 分片，支持分代缓存与源分片恢复，采样步内无额外 LoRA 开销。

## 功能

- 文生音视频、FL2VA 首帧/尾帧、Ref2VA 多图/视频/音频参考。
- 4–8 步 Turbo LoRA、长视频显式分窗、流式视频/音频 VAE 解码。
- MP4（H.264）与 WAV（32 kHz 双声道）封装，支持保存双路 latent。
- 可选 `.h3p` 分卡权重包、文本编码缓存与多批次权重复用。

## 环境

- Linux，4×NVIDIA V100 SXM2 16 GiB，建议所选四卡两两 NVLink/NV2 直连。
- CUDA Toolkit、驱动、cuBLAS、cuBLASLt；NCCL 为可选组件。
- Rust（支持 edition 2024）与 Cargo。
- FFmpeg、FFprobe（含 `libx264`）。
- 可选 Python 3，用于参考素材回归脚本。

模型权重不随仓库分发，通过 `MODEL_DIR` 指向本地模型目录：

```text
$MODEL_DIR/
├── diffusion_models/
│   ├── minimax_h3_ref2va_pruned_bf16.safetensors
│   └── minimax_h3_fl2va_pruned_int8_convrot.safetensors
├── text_encoders/
│   └── qwen3vl_32b_minimax_h3_int4_convrot.safetensors
├── vae/
│   ├── minimax_h3_video_vae_fp16.safetensors
│   └── minimax_h3_audio_vae_fp32.safetensors
└── loras/
    └── minimax_h3_*.safetensors
```

## 构建

主机侧工具与测试：

```sh
cargo check --all-targets
cargo build --release
cargo test
```

V100 生产后端：

```sh
cargo build --release --features sm70
```

## 快速开始

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MODEL_DIR=/path/to/models

target/release/v100h3rt generate \
  --video-only --model-dir "$MODEL_DIR" --backend-config examples/h3-text.json \
  --prompt '一只橘猫坐在窗台上，缓慢转头看向窗外。固定镜头，写实摄影。' \
  --width 320 --height 192 --frames 39 --steps 12 --seed 42 \
  --budget 16000000000 --output cat.mp4
```

`CUDA_VISIBLE_DEVICES` 选择四张互联 GPU，CUDA 在可见集合内编号为逻辑 rank 0–3。`--video-only` 输出静音 MP4，但完整保留联合采样所需的音频 latent。

## 参考输入

单图参考：

```sh
target/release/v100h3rt generate --video-only --model-dir "$MODEL_DIR" \
  --backend-config examples/h3-text.json --budget 16000000000 \
  --reference-image cat.png --prompt '图中的猫缓慢转头，固定镜头。' \
  --width 320 --height 192 --frames 39 --steps 8 --seed 42 --output single.mp4
```

- `--image`：FL2VA 首帧。
- `--first-frame` / `--last-frame`：首尾帧条件。
- `--reference-image`、`--video`、`--audio`：Ref2VA 参考条件，最多 9 张图、3 段视频、3 条独立音频。

需要指定素材顺序或将音轨绑定到视频对象时，使用请求 JSON：

```sh
target/release/v100h3rt generate --video-only --catalog-root "$MODEL_DIR" \
  --backend-config examples/h3-text.json --request examples/reference8.json \
  --budget 16000000000
```

参考 [`examples/reference8.json`](examples/reference8.json) 和 [`examples/first-last.json`](examples/first-last.json)。

## Turbo LoRA 与长视频

```sh
target/release/v100h3rt generate --video-only \
  --model-dir "$MODEL_DIR" --backend-config examples/h3-text.json \
  --prompt '海边日落，镜头缓慢推进。' \
  --width 1280 --height 736 --frames 124 --steps 8 --seed 42 \
  --lora minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors \
  --lora-strength 1.0 --budget 16000000000 --output ref8.mp4
```

Ref2VA 8 步请求在未显式指定 `turbo` 时默认使用已登记的 Ref8 v1.1 适配器（强度 1.0、uniform Euler、视频/音频 shift 12/3）。

长视频显存不足时可显式分窗：

```sh
target/release/v100h3rt generate --video-only --model-dir "$MODEL_DIR" \
  --backend-config examples/h3-text.json --prompt '海边日落。' \
  --width 1280 --height 736 --frames 124 --steps 8 --seed 42 \
  --window 17:7 --budget 16000000000 --output windowed.mp4
```

`--window 窗长:重叠` 使用视频 latent 帧计。DiT 权重常驻，工作区按最大子窗规划，完整 latent 与解码输出随片长增长。

## 输入输出

- 宽高为 32 的倍数。
- 24 fps 下请求 24、72、120、240 帧会生成 39、73、124、243 帧。
- `--save-latent` 保存双路 latent，`--save-wav` 保存音轨；默认生成 MP4。
- `--budget` 指定单卡显存预算，单位为字节。

## 缓存与环境变量

| 变量 | 作用 |
|---|---|
| `CUDA_VISIBLE_DEVICES` | 选择四张互联 GPU |
| `CUDA_DEVICE_ORDER` | 建议设为 `PCI_BUS_ID` |
| `H3RT_PACK_DIR` | 保存 `.h3p` 分卡 FP16 权重包 |
| `H3RT_PACK_MODELS` | 限制打包模型，例如 `qwen,vae` |
| `H3RT_TEXT_CACHE_DIR` | 复用文本编码缓存 |
| `H3RT_VAE_BLEND4` | 启用空间块边界的四块融合 |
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
cargo test
```

SM70 测试：

```sh
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0,1,2,3
cargo test --release --features sm70 -- --test-threads=1
```
