//! 统一错误。
//!
//! `Error` 携带文件、键名、形状、rank、层号与底层状态，错误路径可据此通知其余 rank。
//! `Result<T>` 是项目内所有 fallible 接口的统一返回类型。

use std::fmt;

pub type Result<T> = std::result::Result<T, Error>;

/// 错误类别。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Kind {
    /// 文件或 I/O 失败。
    Io,
    /// 文件布局或头部损坏。
    Header,
    /// 单个张量条目不合法。
    Tensor,
    /// 模型规格与契约不符。
    Spec,
    /// 规格需要的键缺失。
    MissingKey,
    /// 形状或维度不匹配。
    Shape,
    /// 设备、显存或通信失败。
    Device,
    /// 其他运行时错误。
    Other,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Io => "io",
            Kind::Header => "header",
            Kind::Tensor => "tensor",
            Kind::Spec => "spec",
            Kind::MissingKey => "missing_key",
            Kind::Shape => "shape",
            Kind::Device => "device",
            Kind::Other => "other",
        }
    }
}

/// 带上下文的错误。字段可选，按发生地填充。
#[derive(Clone, PartialEq)]
pub struct Error {
    kind: Kind,
    detail: String,
    path: Option<String>,
    key: Option<String>,
    shape: Option<Vec<usize>>,
    rank: Option<usize>,
    layer: Option<usize>,
}

impl Error {
    fn new(kind: Kind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
            path: None,
            key: None,
            shape: None,
            rank: None,
            layer: None,
        }
    }

    /// 文件或 I/O 失败。
    pub fn io(detail: impl Into<String>) -> Self {
        Self::new(Kind::Io, detail)
    }

    /// 文件布局或头部损坏。
    pub fn header(detail: impl Into<String>) -> Self {
        Self::new(Kind::Header, detail)
    }

    /// 单个张量条目不合法。
    pub fn tensor(key: impl Into<String>, detail: impl Into<String>) -> Self {
        Self::new(Kind::Tensor, detail).with_key(key)
    }

    /// 模型规格与契约不符。
    pub fn spec(detail: impl Into<String>) -> Self {
        Self::new(Kind::Spec, detail)
    }

    /// 规格需要的键缺失。
    pub fn missing_key(key: impl Into<String>) -> Self {
        let key = key.into();
        Self::new(Kind::MissingKey, format!("缺少权重 {key}")).with_key(key)
    }

    /// 形状或维度不匹配。
    pub fn shape(detail: impl Into<String>) -> Self {
        Self::new(Kind::Shape, detail)
    }

    /// 设备、显存或通信失败。
    pub fn device(detail: impl Into<String>) -> Self {
        Self::new(Kind::Device, detail)
    }

    /// 其他错误。
    pub fn other(detail: impl Into<String>) -> Self {
        Self::new(Kind::Other, detail)
    }

    /// 附带权重文件名。
    pub fn with_path(mut self, path: impl Into<String>) -> Self {
        self.path = Some(path.into());
        self
    }

    /// 附带张量键。
    pub fn with_key(mut self, key: impl Into<String>) -> Self {
        self.key = Some(key.into());
        self
    }

    /// 附带相关形状。
    pub fn with_shape(mut self, shape: Vec<usize>) -> Self {
        self.shape = Some(shape);
        self
    }

    /// 附带逻辑 rank。
    pub fn with_rank(mut self, rank: usize) -> Self {
        self.rank = Some(rank);
        self
    }

    /// 附带层号。
    pub fn with_layer(mut self, layer: usize) -> Self {
        self.layer = Some(layer);
        self
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    pub fn detail(&self) -> &str {
        &self.detail
    }

    pub fn path(&self) -> Option<&str> {
        self.path.as_deref()
    }

    pub fn key(&self) -> Option<&str> {
        self.key.as_deref()
    }

    pub fn shape_of(&self) -> Option<&[usize]> {
        self.shape.as_deref()
    }

    pub fn rank(&self) -> Option<usize> {
        self.rank
    }

    pub fn layer(&self) -> Option<usize> {
        self.layer
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "[{}] {}", self.kind.name(), self.detail)?;
        let mut separated = false;
        let mut field = |label: &str, value: String| {
            if separated {
                write!(formatter, ", ")?;
            } else {
                separated = true;
            }
            write!(formatter, "{label}={value}")
        };
        if let Some(path) = &self.path {
            field("file", path.clone())?;
        }
        if let Some(key) = &self.key {
            field("key", key.clone())?;
        }
        if let Some(shape) = &self.shape {
            let text = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join("x");
            field("shape", text)?;
        }
        if let Some(rank) = self.rank {
            field("rank", rank.to_string())?;
        }
        if let Some(layer) = self.layer {
            field("layer", layer.to_string())?;
        }
        Ok(())
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Error")
            .field("kind", &self.kind)
            .field("detail", &self.detail)
            .field("path", &self.path)
            .field("key", &self.key)
            .field("shape", &self.shape)
            .field("rank", &self.rank)
            .field("layer", &self.layer)
            .finish()
    }
}

impl std::error::Error for Error {}
