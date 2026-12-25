"""从 reference8 格式的请求派生 Ref2VA 测试。项目根目录执行，输出目录必须是新目录。"""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

CASES = [
    ("single", 320, 192, 24),
    ("mixed", 320, 192, 24),
    ("single", 640, 384, 72),
    ("mixed", 640, 384, 72),
    ("pair", 384, 640, 120),
    ("mixed", 1280, 736, 240),
]


def verify(path, width, height, frames):
    """完整解码静音 MP4 并核对视频流、帧率与实际帧数，异常表示验收失败。"""
    result = subprocess.run([
        "ffprobe", "-v", "error", "-count_frames", "-show_entries",
        "stream=codec_name,width,height,r_frame_rate,nb_read_frames",
        "-of", "json", str(path),
    ], check=True, capture_output=True, text=True)
    actual = json.loads(result.stdout)["streams"]
    count = 5 + 17 * ((max(0, frames - 5) + 16) // 17)
    expected = dict(codec_name="h264", width=width, height=height,
                    r_frame_rate="24/1", nb_read_frames=str(count))
    if result.stderr or actual != [expected]:
        raise ValueError(f"{path}: {result.stderr} {actual}，期望 {[expected]}")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("template", type=Path, help="含两张图和视频的 8 步请求")
    parser.add_argument("out", type=Path)
    parser.add_argument("--verify-only", action="store_true", help="只复核已有目录中的成片")
    args = parser.parse_args()
    out = args.out
    if not shutil.which("ffprobe"):
        parser.error("PATH 中缺少 ffprobe")
    if not args.verify_only:
        if not shutil.which("ffmpeg") or not Path("catalog/v100.json").is_file():
            parser.error("请在项目根目录运行并检查 ffmpeg")
        if not os.getenv("MODEL_DIR") or not os.getenv("CUDA_VISIBLE_DEVICES"):
            parser.error("请设置 MODEL_DIR 和 CUDA_VISIBLE_DEVICES")
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        base = json.loads(args.template.read_text(encoding="utf-8"))
        refs = base["references"]
        photos = [r for r in refs if "picture" in r]
        if (base["family"] != "ref2va" or base["steps"] != 8
                or len(photos) < 2 or not any("video" in r for r in refs)):
            parser.error("需要 Ref2VA 8 步、至少两张图和一段视频")
        for ref in refs:
            for key, name in ref.items():
                source = args.template.parent / name
                if not source.is_file():
                    parser.error(f"素材不存在 {source}")
                ref[key] = os.path.relpath(source, out)
        groups = {"single": photos[:1], "pair": photos[:2], "mixed": refs}
        out.mkdir(parents=True, exist_ok=False)

    failures = 0
    for mode, w, h, frames in CASES:
        name = f"{mode}_{w}_{h}_{frames}"
        folder = out / name
        try:
            if not args.verify_only:
                folder.mkdir()
                request = dict(base, width=w, height=h, frames=frames,
                               references=groups[mode], output=f"{name}/video.mp4")
                path = out / f"{name}.json"
                path.write_text(json.dumps(request, ensure_ascii=False, indent=2), encoding="utf-8")
                with (folder / "log").open("x") as log:
                    subprocess.run([
                        "target/release/v100h3rt", "generate", "--video-only",
                        "--catalog-root", os.environ["MODEL_DIR"],
                        "--backend-config", "examples/h3-text.json",
                        "--request", str(path), "--budget", "16000000000",
                    ], check=True, stdout=log, stderr=subprocess.STDOUT)
            count = verify(folder / "video.mp4", w, h, frames)
            print(f"{name} OK {count} 帧 {count / 24:.3f} s", flush=True)
        except (subprocess.CalledProcessError, ValueError, OSError) as error:
            failures += 1
            print(f"{name} FAIL {error}，详见 {folder / 'log'}", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
