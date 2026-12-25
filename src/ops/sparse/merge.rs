//! 视频 token 相似度合并与还原。
//!
/// 只对目标视频段内局部相邻行合并（同帧、相邻块行/列；块网格
/// `block` 给定）；音频、文本和参考段不处理（恒单行）。
///
/// 规则：
/// - 相似度按 `MergeConfig::metric`：隐藏态行嵌入余弦（`Cosine`）或
///   Q/K 逐头余弦均值（`Qk`）；两 token 相似度 ≥ `threshold` 且互为
///   局部相邻（同帧、块行差 ≤ 1、块列差 ≤ 1）才入同一合并组
///   （并查式闭包）。
/// - 合并行值 = 成员行值的 f32 均值；原始残差（合并前行值）单独保存
///   （`originals`），位置映射：合并行 → 原行集合（`members`）、原行
///   → 合并行（`origin`）；聚合质量：合并组成员两两相似度均值
///   （`quality`，单行组 = 1）。
/// - 合并率为零走恒等路径：`apply`/`restore` 输出与输入逐位一致。
/// - 还原：注意力输出按位置映射展开回原行数，每原行 = 其合并行的
///   注意力输出 + (原行值 − 合并行均值)（残差回补，一次 f32 舍入；
///   恒等算子下近似恢复原值）。`restore_broadcast` 提供纯位置展开。
///
/// 确定性：合并组按成员最小行号升序排列；成员行号升序。
///
/// 错误条件：grid 乘积 ≠ 视频段长；hidden 长度 ≠ tokens·dim；
/// Qk 时 q/k 长度 ≠ tokens·heads·dim。
use crate::dit::layout::{PackedLayout, SegmentKind};
use crate::error::{Error, Result};

/// 相似度度量。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MergeMetric {
    /// 隐藏态行嵌入余弦相似度。
    Cosine,
    /// Q/K 逐头余弦相似度均值（每头 cos(q_h, k_h) 的平均）。
    Qk,
}

/// 合并配置。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MergeConfig {
    pub metric: MergeMetric,
    /// 相似度 ≥ 阈值才合并（余弦 ∈ [−1, 1]；阈值 > 1 永不合并）。
    pub threshold: f32,
    /// 块网格 (latent 帧, patch 行, patch 列)：邻接 = 同帧、
    /// 块行差 ≤ 1、块列差 ≤ 1。
    pub block: [usize; 3],
    /// 每合并组成员数上限（0 = 不限；超限时保留行序前 N 个成员）。
    pub max_members: usize,
}

impl Default for MergeConfig {
    /// 文档化默认值（未标定）：余弦阈值 0.98，块 1×4×4，组上限 4。
    fn default() -> Self {
        Self {
            metric: MergeMetric::Cosine,
            threshold: 0.98,
            block: [1, 4, 4],
            max_members: 4,
        }
    }
}

/// 合并计划：位置映射 + 原始残差 + 聚合质量。
#[derive(Clone, Debug)]
pub struct MergePlan {
    /// 合并行 → 原行集合（升序）。
    pub members: Vec<Vec<usize>>,
    /// 原行 → 合并行号。
    pub origin: Vec<usize>,
    /// 合并行数。
    pub merged_tokens: usize,
    /// 原始行数。
    pub original_tokens: usize,
    /// 每合并行：成员两两相似度均值（聚合质量；单行组 = 1.0）。
    pub quality: Vec<f32>,
    /// 每合并行：合并行值（成员 f32 均值）。
    pub centers: Vec<Vec<f32>>,
    /// 每合并行：每个成员的合并前行值（原始残差保存）。
    pub originals: Vec<Vec<Vec<f32>>>,
    width: usize,
}

impl MergePlan {
    /// 恒等计划（合并率为零）：每原行独立。
    pub fn identity(tokens: usize, width: usize) -> Self {
        let members = (0..tokens).map(|row| vec![row]).collect();
        Self {
            origin: (0..tokens).collect(),
            merged_tokens: tokens,
            original_tokens: tokens,
            quality: vec![1.0; tokens],
            centers: Vec::new(),
            originals: Vec::new(),
            members,
            width,
        }
    }

    /// 合并率：1 − 合并行数 / 原始行数（恒等 = 0）。
    pub fn merge_rate(&self) -> f64 {
        1.0 - self.merged_tokens.min(self.original_tokens) as f64
            / self.original_tokens.max(1) as f64
    }

    /// 是否恒等路径（合并率为零）。
    pub fn is_identity(&self) -> bool {
        self.merged_tokens == self.original_tokens
    }

    /// 应用合并：原行 → 合并行序列（前缀/单行原样，组合并为均值）。
    ///
    /// 形状：`rows` 为 `[original_tokens, width]` 行主序；返回
    /// `[merged_tokens, width]`。恒等路径返回逐位一致的副本。
    /// 错误条件：`rows.len() ≠ original_tokens·width`。
    pub fn apply(&self, rows: &[f32], width: usize) -> Result<Vec<f32>> {
        self.check_width(width)?;
        if rows.len() != self.original_tokens * width {
            return Err(Error::shape(format!(
                "合并输入 {} 行 ≠ 原行数 {}",
                rows.len() / width.max(1),
                self.original_tokens
            )));
        }
        if self.is_identity() {
            return Ok(rows.to_vec());
        }
        let mut out = Vec::with_capacity(self.merged_tokens * width);
        for (m, members) in self.members.iter().enumerate() {
            if members.len() == 1 {
                let row = members[0];
                out.extend_from_slice(&rows[row * width..(row + 1) * width]);
            } else {
                let center = &self.centers[m];
                out.extend_from_slice(center);
            }
        }
        Ok(out)
    }

    /// 按本计划的成员映射合并任意行宽的数据（如 Q/K/V 的 `heads·dim` 列）。
    ///
    /// 分组来自构造计划时的 hidden 相似度；输出合并行值 = 成员行在 `width`
    /// 上的算术平均。恒等路径返回逐位一致副本。
    /// 错误条件：`rows.len() ≠ original_tokens·width` 或 `width = 0`。
    pub fn apply_with_width(&self, rows: &[f32], width: usize) -> Result<Vec<f32>> {
        if width == 0 {
            return Err(Error::shape("合并行宽必须为正"));
        }
        if rows.len() != self.original_tokens * width {
            return Err(Error::shape(format!(
                "合并输入 {} 行 ≠ 原行数 {}（行宽 {width}）",
                rows.len() / width.max(1),
                self.original_tokens
            )));
        }
        if self.is_identity() {
            return Ok(rows.to_vec());
        }
        let mut out = vec![0.0f32; self.merged_tokens * width];
        for (m, members) in self.members.iter().enumerate() {
            for &row in members {
                for d in 0..width {
                    out[m * width + d] += rows[row * width + d];
                }
            }
            let count = members.len() as f32;
            for d in 0..width {
                out[m * width + d] /= count;
            }
        }
        Ok(out)
    }

    /// 还原：合并行注意力输出 → 原行数（位置映射展开 + 残差回补）。
    ///
    /// 每原行 = 其合并行的输出 + (原行值 − 合并行均值)（f32，一次
    /// 舍入）。恒等路径返回逐位一致的副本。
    /// 错误条件：`rows.len() ≠ merged_tokens·width`。
    pub fn restore(&self, rows: &[f32], width: usize) -> Result<Vec<f32>> {
        self.check_width(width)?;
        if rows.len() != self.merged_tokens * width {
            return Err(Error::shape(format!(
                "还原输入 {} 行 ≠ 合并行数 {}",
                rows.len() / width.max(1),
                self.merged_tokens
            )));
        }
        if self.is_identity() {
            return Ok(rows.to_vec());
        }
        let mut out = vec![0.0f32; self.original_tokens * width];
        for (m, members) in self.members.iter().enumerate() {
            if members.len() == 1 {
                let row = members[0];
                out[row * width..(row + 1) * width]
                    .copy_from_slice(&rows[m * width..(m + 1) * width]);
            } else {
                let center = &self.centers[m];
                for (i, &row) in members.iter().enumerate() {
                    let original = &self.originals[m][i];
                    for d in 0..width {
                        let residual = original[d] - center[d];
                        out[row * width + d] = rows[m * width + d] + residual;
                    }
                }
            }
        }
        Ok(out)
    }

    /// 纯位置展开（不做残差回补）：每原行 = 其合并行的输出。
    pub fn restore_broadcast(&self, rows: &[f32], width: usize) -> Result<Vec<f32>> {
        self.check_width(width)?;
        if rows.len() != self.merged_tokens * width {
            return Err(Error::shape(format!(
                "还原输入 {} 行 ≠ 合并行数 {}",
                rows.len() / width.max(1),
                self.merged_tokens
            )));
        }
        if self.is_identity() {
            return Ok(rows.to_vec());
        }
        let mut out = vec![0.0f32; self.original_tokens * width];
        for (m, members) in self.members.iter().enumerate() {
            for &row in members {
                out[row * width..(row + 1) * width]
                    .copy_from_slice(&rows[m * width..(m + 1) * width]);
            }
        }
        Ok(out)
    }

    /// 按位置映射把合并行展开回原行数，行宽可与 hidden 不同（如 Q/K/V 输出）。
    ///
    /// 不添加 hidden 残差；残差流由调用方在注意力输出之外保留。恒等路径返回
    /// 逐位一致副本。
    /// 错误条件：`rows.len() ≠ merged_tokens·width` 或 `width = 0`。
    pub fn restore_broadcast_with_width(&self, rows: &[f32], width: usize) -> Result<Vec<f32>> {
        if width == 0 {
            return Err(Error::shape("还原行宽必须为正"));
        }
        if rows.len() != self.merged_tokens * width {
            return Err(Error::shape(format!(
                "还原输入 {} 行 ≠ 合并行数 {}（行宽 {width}）",
                rows.len() / width.max(1),
                self.merged_tokens
            )));
        }
        if self.is_identity() {
            return Ok(rows.to_vec());
        }
        let mut out = vec![0.0f32; self.original_tokens * width];
        for (m, members) in self.members.iter().enumerate() {
            for &row in members {
                out[row * width..(row + 1) * width]
                    .copy_from_slice(&rows[m * width..(m + 1) * width]);
            }
        }
        Ok(out)
    }

    fn check_width(&self, width: usize) -> Result<()> {
        if width != self.width {
            return Err(Error::shape(format!(
                "行宽 {width} ≠ 计划行宽 {}",
                self.width
            )));
        }
        Ok(())
    }
}

/// 构造合并计划。
///
/// 参数：`grid = [latent 帧, patch 行, patch 列]`；`hidden` 为
/// `[tokens, dim]` 行主序 f32 隐藏态行（合并对象）；`qk` 为
/// `(q, k)` `[tokens, heads, dim]` 行主序（`Qk` 度量必需）。
pub fn build_plan(
    config: &MergeConfig,
    layout: &PackedLayout,
    grid: [usize; 3],
    hidden: &[f32],
    qk: Option<(&[f32], &[f32])>,
) -> Result<MergePlan> {
    if grid.iter().any(|&d| d == 0) || config.block.iter().any(|&d| d == 0) {
        return Err(Error::shape(format!(
            "网格或块尺寸含零维（grid={grid:?}, block={:?}）",
            config.block
        )));
    }
    let video = layout.segment(SegmentKind::Video);
    if grid.iter().product::<usize>() != video.len() {
        return Err(Error::shape(format!(
            "视频网格乘积 {} ≠ 视频段长 {}",
            grid.iter().product::<usize>(),
            video.len()
        ))
        .with_shape(grid.to_vec()));
    }
    let tokens = layout.len();
    let dim = hidden.len() / tokens.max(1);
    if dim == 0 || hidden.len() != tokens * dim {
        return Err(Error::shape(format!(
            "hidden 长度 {} ≠ tokens·dim（tokens={tokens}）",
            hidden.len()
        )));
    }
    let [_frames, rows, cols] = grid;
    let [bf, br, bc] = config.block;
    let threshold = config.threshold as f64;

    // Qk 度量：校验并提取 q/k（闭包内不再用 `?`）。
    let (q, k): (&[f32], &[f32]) = match (config.metric, qk) {
        (MergeMetric::Qk, Some((q, k))) => {
            let per_head = q.len() / tokens.max(1);
            if per_head == 0 || per_head % dim != 0 || q.len() != k.len() {
                return Err(Error::shape(format!(
                    "Qk 度量 q/k 长度 {} 不符（tokens={tokens}, dim={dim}）",
                    q.len()
                )));
            }
            (q, k)
        }
        (MergeMetric::Qk, None) => {
            return Err(Error::spec(
                "Qk 相似度度量需要 q/k（build_plan 的 qk 参数）",
            ));
        }
        _ => (&[], &[]),
    };
    let heads = (q.len() / tokens.max(1)) / dim;

    // 相似度（f64 计算）：token 对 → [−1, 1]。
    let similarity = |i: usize, j: usize| -> f64 {
        match config.metric {
            MergeMetric::Cosine => {
                let (dot, ni, nj) = norm_pair(hidden, i, j, tokens, dim);
                let (a, b) = (ni.sqrt(), nj.sqrt());
                if a == 0.0 || b == 0.0 {
                    0.0
                } else {
                    dot / (a * b)
                }
            }
            MergeMetric::Qk => {
                let mut sum = 0.0f64;
                for head in 0..heads {
                    let (dot, ni, nj) = norm_pair_headed(q, k, i, j, tokens, heads, dim, head);
                    let (a, b) = (ni.sqrt(), nj.sqrt());
                    sum += if a == 0.0 || b == 0.0 {
                        0.0
                    } else {
                        dot / (a * b)
                    };
                }
                sum / heads as f64
            }
        }
    };

    // 视频 token → 块坐标 (帧块, 行块, 列块)。
    let block_coords = |token: usize| -> [usize; 3] {
        let index = token - video.start;
        let col = index % cols;
        let row = (index / cols) % rows;
        let frame = index / (cols * rows);
        [frame / bf, row / br, col / bc]
    };

    // 并查集（仅视频 token，段内索引）。
    let mut parent: Vec<usize> = (0..video.len()).map(|i| i).collect();
    for i in 0..video.len() {
        let token_i = video.start + i;
        let bi = block_coords(token_i);
        for j in (i + 1)..video.len() {
            let token_j = video.start + j;
            let bj = block_coords(token_j);
            // 局部相邻：同帧、块行差 ≤ 1、块列差 ≤ 1（帧块差 = 0）。
            if bi[0] != bj[0] || bi[1].abs_diff(bj[1]) > 1 || bi[2].abs_diff(bj[2]) > 1 {
                continue;
            }
            let sim = similarity(token_i, token_j);
            if sim >= threshold {
                let (ri, rj) = (find_root(&mut parent, i), find_root(&mut parent, j));
                if ri != rj {
                    parent[rj] = ri;
                }
            }
        }
    }

    // 分组：连通分量按成员最小行号升序；组内行号升序；
    // 组数上限截断（保留行序前 N 个成员，其余退回单行）。
    let mut components: Vec<Vec<usize>> = Vec::new();
    for i in 0..video.len() {
        if parent[i] != i {
            continue;
        }
        let mut members: Vec<usize> = (0..video.len())
            .filter(|&x| find_root(&mut parent, x) == i)
            .collect();
        members.sort_unstable();
        components.push(members);
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut capped = Vec::new();
    for members in components {
        if members.len() > config.max_members && config.max_members > 0 {
            groups.push(members[..config.max_members].to_vec());
            capped.extend(members[config.max_members..].into_iter());
        } else {
            groups.push(members);
        }
    }
    let mut singleton_set = capped;
    singleton_set.sort_unstable();
    for x in singleton_set {
        groups.push(vec![x]);
    }
    groups.sort_by_key(|g| g[0]);

    // 组装计划：前缀 token 单行，视频 token 按组。
    let mut members: Vec<Vec<usize>> = Vec::with_capacity(tokens);
    let mut origin = vec![0usize; tokens];
    let mut quality: Vec<f32> = Vec::new();
    let mut centers: Vec<Vec<f32>> = Vec::new();
    let mut originals: Vec<Vec<Vec<f32>>> = Vec::new();
    for token in 0..video.start {
        origin[token] = members.len();
        members.push(vec![token]);
        quality.push(1.0);
        centers.push(Vec::new());
        originals.push(Vec::new());
    }
    for group in &groups {
        let merged = members.len();
        let mut sims: Vec<f64> = Vec::new();
        for a in group {
            for b in group {
                if *a < *b {
                    sims.push(similarity(video.start + *a, video.start + *b));
                }
            }
        }
        if group.len() == 1 {
            let token = video.start + group[0];
            origin[token] = merged;
            members.push(vec![token]);
            quality.push(1.0);
            centers.push(Vec::new());
            originals.push(Vec::new());
        } else {
            // 聚合质量：两两相似度均值。
            let quality_value = sims.iter().sum::<f64>() / sims.len() as f64;
            let mut center = vec![0.0f32; dim];
            let mut original_rows: Vec<Vec<f32>> = Vec::new();
            for &x in group {
                let token = video.start + x;
                origin[token] = merged;
                let row = &hidden[token * dim..(token + 1) * dim];
                original_rows.push(row.to_vec());
                for d in 0..dim {
                    center[d] += row[d];
                }
            }
            for d in 0..dim {
                center[d] /= group.len() as f32;
            }
            members.push(group.iter().map(|&x| video.start + x).collect());
            quality.push(quality_value as f32);
            centers.push(center);
            originals.push(original_rows);
        }
    }
    // 视频后的段（若有）单行。
    for token in (video.end)..tokens {
        origin[token] = members.len();
        members.push(vec![token]);
        quality.push(1.0);
        centers.push(Vec::new());
        originals.push(Vec::new());
    }
    Ok(MergePlan {
        merged_tokens: members.len(),
        original_tokens: tokens,
        members,
        origin,
        quality,
        centers,
        originals,
        width: dim,
    })
}

/// 并查集：路径压缩求根。
fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    let mut root = x;
    while parent[root] != root {
        root = parent[root];
    }
    while parent[x] != root {
        let next = parent[x];
        parent[x] = root;
        x = next;
    }
    root
}

/// 行内积与范数平方（f64）。
fn norm_pair(hidden: &[f32], i: usize, j: usize, tokens: usize, dim: usize) -> (f64, f64, f64) {
    let a = &hidden[i * dim..(i + 1) * dim];
    let b = &hidden[j * dim..(j + 1) * dim];
    let mut dot = 0.0f64;
    let mut ni = 0.0f64;
    let mut nj = 0.0f64;
    for d in 0..dim {
        let x = a[d] as f64;
        let y = b[d] as f64;
        dot += x * y;
        ni += x * x;
        nj += y * y;
    }
    let _ = tokens;
    (dot, ni, nj)
}

/// 头内积与范数平方（q 头 i 行 × k 头 j 行，f64）。
fn norm_pair_headed(
    q: &[f32],
    k: &[f32],
    i: usize,
    j: usize,
    tokens: usize,
    heads: usize,
    dim: usize,
    head: usize,
) -> (f64, f64, f64) {
    let a = &q[(i * heads + head) * dim..(i * heads + head + 1) * dim];
    let b = &k[(j * heads + head) * dim..(j * heads + head + 1) * dim];
    let mut dot = 0.0f64;
    let mut ni = 0.0f64;
    let mut nj = 0.0f64;
    for d in 0..dim {
        let x = a[d] as f64;
        let y = b[d] as f64;
        dot += x * y;
        ni += x * x;
        nj += y * y;
    }
    let _ = tokens;
    (dot, ni, nj)
}
