#!/usr/bin/env bash
# Ref2VA 单图和混合参考基准。项目根目录执行，所有素材由调用方传入。
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?请指定四张 NVLink 卡}" "${MODEL_DIR:?请指定模型目录}"
if (( $ # < 2 )); then
  echo '用法：examples/bench_reference.sh 新目录 图片 [--image 另一张图片] [--video 视频] [--audio 音频]' >&2
  exit 2
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
out=$1
picture=$2
shift 2
mkdir -- "$out"
target/release/v100h3rt generate --video-only --model-dir "$MODEL_DIR" \
  --backend-config examples/h3-text.json --budget 16000000000 \
  --reference-image "$picture" "$@" --prompt '主体缓慢转头，固定镜头，写实摄影。' \
  --width 320 --height 192 --frames 39 --steps 8 --seed 42 \
  --output "$out/video.mp4" --save-latent "$out/latent.safetensors" 2>&1 | tee "$out/generate.log"
ffprobe -v error -count_frames -select_streams v:0 \
  -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_frames \
  "$out/video.mp4" | tee "$out/probe.txt"
for field in codec_name=h264 width=320 height=192 r_frame_rate=24/1 nb_read_frames=39; do
  grep -Fxq "$field" "$out/probe.txt"
done
