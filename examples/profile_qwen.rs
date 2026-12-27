//! 只测 Qwen 文本后端装载与 prefill（不加载 DiT/VAE，不采样）。
#[cfg(not(feature = "sm70"))]
fn main() {
    panic!("需要 --features sm70");
}

#[cfg(feature = "sm70")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::PathBuf;
    use v100h3rt::pipeline::prompt::{PreparedPrompt, PromptHost};
    use v100h3rt::text::Tag;
    use v100h3rt::text::qwen::QwenConfig;
    use v100h3rt::text::weights::WeightSource;

    let path = std::env::args()
        .nth(1)
        .ok_or("需要 Qwen INT4 ConvRot 权重路径")?;
    let tokens: usize = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "32".to_owned())
        .parse()?;
    let host = PromptHost::text_gpu(
        QwenConfig::catalog(),
        WeightSource::Int4ConvRot(PathBuf::from(path)),
    )?;
    let ids: Vec<u32> = (0..tokens).map(|i| 1000 + i as u32).collect();
    let prepared = PreparedPrompt {
        deepstack: vec![],
        ids: ids.clone(),
        tags: vec![Tag::Text; tokens],
        positions: vec![[0, 0, 0]; tokens],
        block_times: Vec::new(),
        vision: Vec::new(),
        digests: Vec::new(),
        token_count: tokens,
    };
    let start = std::time::Instant::now();
    let out = host.forward(&prepared)?;
    println!(
        "QWEN_TOTAL_MS {:.3} tokens={} context_values={}",
        start.elapsed().as_secs_f64() * 1e3,
        tokens,
        out.context.len()
    );
    Ok(())
}
