#!/usr/bin/env bash
# 720p 5 秒 Ref2VA 单图基准。由调用方指定物理卡、模型路径、参考图及全新输出目录；
# 不使用提示词结果缓存。
# 从项目根目录执行；需预先用 sm70 构建 release，PATH 中有 FFmpeg/FFprobe。
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?请指定四张 NVLink 卡}" "${MODEL_DIR:?请指定模型目录}"
: "${REFERENCE_IMAGE:?请指定参考图路径}"
: "${1:?用法：examples/bench_720p5.sh 新输出目录}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
unset H3RT_TEXT_CACHE_DIR
out=$1
mkdir -- "$out"
{
  printf '物理卡 %s，时间半径 %s，四角融合 %s，权重包 %s，打包范围 %s\n' \
    "$CUDA_VISIBLE_DEVICES" "${H3RT_TEMPORAL_RADIUS-全局}" "${H3RT_VAE_BLEND4-0}" \
    "${H3RT_PACK_DIR-关闭}" "${H3RT_PACK_MODELS-qwen,dit,vae}"
  target/release/v100h3rt generate --video-only --model-dir "$MODEL_DIR" \
    --backend-config examples/h3-text.json --budget 16000000000 \
    --reference-image "$REFERENCE_IMAGE" \
    --prompt '一只橘猫坐在窗台上，缓慢转头看向窗外。阳光透过绿叶洒在猫的毛发上，固定镜头，写实摄影。' \
    --width 1280 --height 736 --frames 120 --steps 8 --seed 42 \
    --output "$out/raw.mp4" --save-latent "$out/latent.safetensors"
} 2>&1 | tee "$out/generate.log"
ffmpeg -nostdin -v error -n -i "$out/raw.mp4" -vf crop=1280:720:0:8 -an -frames:v 120 \
  -c:v libx264 -crf 15 -pix_fmt yuv420p -movflags +faststart "$out/video.mp4"
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration \
  "$out/video.mp4" | tee "$out/probe.txt"
for field in width=1280 height=720 r_frame_rate=24/1 duration=5.000000 nb_read_frames=120; do
  grep -Fxq "$field" "$out/probe.txt"
done
