# 词表数据资产

`merges.txt` 是 Qwen3-VL tokenizer 的 merges（151387 行，逐行「左 右」按 rank
升序），自 mmh3 仓库（`crates/mmh3-core/src/tokenizer/merges.txt`）逐字节复制，
版本 63594b5070ac7a83403418362c759aab006e207f。属于小型文本数据资产，随仓库
提交（非权重、非构建产物）。

出处与许可：

- mmh3 本体（`mod.rs`、`pretokenize.rs`、`unicode.rs`、`unicode_tables.rs`
  的移植来源）：MIT License, Copyright (c) 2026 Yoshimasa Niwa。
- `merges.txt` 数据：Qwen3-VL tokenizer（Qwen team, Alibaba Cloud），
  Apache License 2.0（见 mmh3 `NOTICE` 1.3 节）。
- `unicode_tables.rs`：由 Unicode 15.0.0 字符数据库生成，Unicode License V3
  （见 mmh3 `NOTICE` 1.2 节）。

运行时加载入口为 `Tokenizer::h3_file(路径)`；`Tokenizer::h3()` 用内置
`include_str!` 副本，两者读同一数据。
