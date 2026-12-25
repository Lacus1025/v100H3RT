# 固定小模型

dit_tiny.safetensors 来自 mmh3-org/mmh3 的 tests/fixtures，版本 63594b5070ac7a83403418362c759aab006e207f。保留上游 LICENSE 和 NOTICE。原始 SHA-256 为 `1ebb0a960cfaa2c195e22ab6bdeb4af1ab89e3e4a483e2ce87b34fcbbc75f293`。

读取 weight. 开头的键并剥离前缀。input.context [1,7,64]、input.audio [1,32,2,9]、input.video [1,24,7,4,6]。跳过 reference 分支。input.timestep 的第一个值除以 1000 得到视频 sigma，shift_video 与 shift_audio 读取元数据。应得到文本 7 行、音频 18 行、视频 42 行，共 67 行。

期望隐藏宽度 192、2 头、2 层主干和 1 层 refiner。比较 intermediate.text_states、intermediate.block.0、intermediate.block.1、output.video、output.audio。该样例只能用于单设备或主机参考验证。正式 TP4 分片器应报告头数不可整除。
