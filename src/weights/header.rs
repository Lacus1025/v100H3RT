//! 权重索引。
//!
//! `Index::open` 只读头部，不读数据区。校验头长、重复键、偏移、重叠、
//! 乘法溢出及文件范围。
//!
//! 布局：8 字节小端头长 + 头长字节的 JSON + 数据区（mmh3 布局，样例文件用此）；
//! 兼容 4 字节小端头长的标准 safetensors 布局。两种布局都要求 JSON 以 `{` 开头。

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::{Path, PathBuf};

use crate::error::{Error, Result};
use crate::json;

/// 存储精度。字节数按 IEEE 定长；F8 仅登记，本项目不做其计算路径。
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    F16,
    BF16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
    F8E4M3,
    F8E5M2,
}

impl DType {
    pub fn from_name(name: &str) -> Option<DType> {
        Some(match name {
            "BOOL" => DType::Bool,
            "U8" => DType::U8,
            "I8" => DType::I8,
            "U16" => DType::U16,
            "I16" => DType::I16,
            "F16" => DType::F16,
            "BF16" => DType::BF16,
            "U32" => DType::U32,
            "I32" => DType::I32,
            "F32" => DType::F32,
            "U64" => DType::U64,
            "I64" => DType::I64,
            "F64" => DType::F64,
            "F8_E4M3" => DType::F8E4M3,
            "F8_E5M2" => DType::F8E5M2,
            _ => return None,
        })
    }

    /// 单元素字节数。
    pub fn size_in_bytes(self) -> usize {
        match self {
            DType::Bool | DType::U8 | DType::I8 | DType::F8E4M3 | DType::F8E5M2 => 1,
            DType::U16 | DType::I16 | DType::F16 | DType::BF16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            DType::U64 | DType::I64 | DType::F64 => 8,
        }
    }
}

/// 一张量在头部中的登记。形状为行主序维度，元素数是其积。
#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    /// 相对数据区起点的字节区间 [start, end)。
    pub data_range: Range<usize>,
}

impl TensorInfo {
    /// 元素数，即形状各维之积。
    pub fn element_count(&self) -> usize {
        self.shape.iter().product()
    }

    /// 数据区内的字节数。
    pub fn byte_count(&self) -> usize {
        self.data_range.len()
    }
}

/// 已校验的权重文件头部。数据区未被读取。
#[derive(Debug)]
pub struct Index {
    path: PathBuf,
    tensors: Vec<TensorInfo>,
    by_name: HashMap<String, usize>,
    metadata: Vec<(String, String)>,
    /// 数据区起点，绝对文件偏移。
    data_offset: usize,
    /// 数据区字节数。
    data_length: usize,
}

impl Index {
    /// 打开权重文件并只读头部。
    ///
    /// 错误条件：文件小于 8 字节；两种布局的头长都越界；头部不是 UTF-8 JSON
    /// 对象；张量条目缺字段、未知 dtype、负或非整数维度、偏移越界或重叠；
    /// 形状字节数与区间不符；重复键。
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)
            .map_err(|error| Error::io(error.to_string()).with_path(path.display().to_string()))?;
        let size = file
            .metadata()
            .map_err(|error| Error::io(error.to_string()))?
            .len()
            .try_into()
            .map_err(|_| Error::io("文件大小超出地址空间"))?;
        if size < 8 {
            return Err(Error::header("文件不足 8 字节，缺少头长字段")
                .with_path(path.display().to_string()));
        }

        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix)
            .map_err(|error| Error::io(error.to_string()))?;
        // 先试 8 字节布局（样例），再试标准 4 字节布局；两种都要求
        // 头长越界内、UTF-8、且为 JSON 对象。
        let long = u64::from_le_bytes(prefix);
        let short = u64::from(u32::from_le_bytes(prefix[..4].try_into().unwrap()));

        let mut failures = Vec::new();
        let mut found = None;
        for (label, length, base) in [("8 字节布局", long, 8usize), ("4 字节布局", short, 4)]
        {
            match Self::read_header(&mut file, size, length, base)
                .map(|bytes| (bytes, base + length as usize))
            {
                None => failures.push(format!("{label}头长越界")),
                Some((bytes, offset)) => match String::from_utf8(bytes) {
                    Err(_) => failures.push(format!("{label}不是 UTF-8")),
                    Ok(text) => match json::parse(&text) {
                        Ok(value) if value.as_object().is_some() => {
                            found = Some((text, offset));
                            break;
                        }
                        Ok(_) => failures.push(format!("{label}头部不是 JSON 对象")),
                        Err(error) => failures.push(format!("{label}JSON 损坏: {error}")),
                    },
                },
            }
        }
        let (header_text, data_offset) = match found {
            Some((text, offset)) => (text, offset),
            None => {
                return Err(
                    Error::header(format!("头部无法解析：{}", failures.join("；")))
                        .with_path(path.display().to_string()),
                );
            }
        };
        let value = json::parse(&header_text).unwrap();
        let members = value.as_object().unwrap();

        let data_length = size - data_offset;
        let mut metadata = Vec::new();
        let mut tensors = Vec::new();
        for (name, entry) in members {
            if name == "__metadata__" {
                let object = entry
                    .as_object()
                    .ok_or_else(|| Error::header("__metadata__ 不是对象"))?;
                for (key, item) in object {
                    let text = item
                        .as_str()
                        .ok_or_else(|| Error::header(format!("元数据 {key} 的值不是字符串")))?;
                    metadata.push((key.clone(), text.to_owned()));
                }
            } else {
                tensors.push(Self::parse_tensor(path, name, entry, data_length)?);
            }
        }

        let mut by_name = HashMap::with_capacity(tensors.len());
        for tensor in &tensors {
            if by_name.insert(tensor.name.clone(), 0).is_some() {
                return Err(
                    Error::tensor(&tensor.name, "重复键").with_path(path.display().to_string())
                );
            }
        }
        for (position, tensor) in tensors.iter().enumerate() {
            by_name.insert(tensor.name.clone(), position);
        }

        // 按数据区偏移排序后检查重叠；相邻与零长区间允许。
        tensors.sort_by_key(|tensor| tensor.data_range.start);
        for window in tensors.windows(2) {
            let (previous, current) = (&window[0], &window[1]);
            if previous.data_range.len() > 0 && current.data_range.start < previous.data_range.end {
                return Err(Error::tensor(
                    &current.name,
                    format!("数据区间与 {} 重叠", previous.name),
                )
                .with_path(path.display().to_string()));
            }
        }

        Ok(Self {
            path: path.to_owned(),
            tensors,
            by_name,
            metadata,
            data_offset,
            data_length,
        })
    }

    fn read_header(file: &mut File, size: usize, length: u64, base: usize) -> Option<Vec<u8>> {
        let end: usize = (base as u64).checked_add(length)?.try_into().ok()?;
        if end > size {
            return None;
        }
        file.seek(SeekFrom::Start(base as u64)).ok()?;
        let mut bytes = vec![0u8; length as usize];
        file.read_exact(&mut bytes).map(|()| bytes).ok()
    }

    fn parse_tensor(
        path: &Path,
        name: &str,
        entry: &json::Value,
        data_length: usize,
    ) -> Result<TensorInfo> {
        let invalid =
            |detail: String| Error::tensor(name, detail).with_path(path.display().to_string());

        let dtype_name = entry
            .get("dtype")
            .and_then(json::Value::as_str)
            .ok_or_else(|| invalid("缺少 dtype".to_owned()))?;
        let dtype = DType::from_name(dtype_name)
            .ok_or_else(|| invalid(format!("未知 dtype {dtype_name}")))?;

        let shape = entry
            .get("shape")
            .and_then(json::Value::as_array)
            .ok_or_else(|| invalid("缺少 shape".to_owned()))?
            .iter()
            .map(|item| {
                item.as_u64()
                    .and_then(|value| usize::try_from(value).ok())
                    .ok_or_else(|| invalid("shape 维度必须是非负整数".to_owned()))
            })
            .collect::<Result<Vec<_>>>()?;
        let element_count = shape
            .iter()
            .try_fold(1usize, |total, &dimension| total.checked_mul(dimension))
            .ok_or_else(|| invalid("shape 维度之积溢出".to_owned()))?;
        let expected_bytes = element_count
            .checked_mul(dtype.size_in_bytes())
            .ok_or_else(|| invalid("shape 字节数溢出".to_owned()))?;

        let offsets = entry
            .get("data_offsets")
            .and_then(json::Value::as_array)
            .filter(|items| items.len() == 2)
            .ok_or_else(|| invalid("缺少 data_offsets".to_owned()))?;
        let start = offsets[0]
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| invalid("data_offsets 必须是非负整数".to_owned()))?;
        let end = offsets[1]
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or_else(|| invalid("data_offsets 必须是非负整数".to_owned()))?;
        if start > end {
            return Err(invalid("data_offsets 起点大于终点".to_owned()));
        }
        if end > data_length {
            return Err(invalid(format!(
                "data_offsets 终点 {end} 超出数据区（{data_length} 字节）"
            )));
        }
        if expected_bytes != end - start {
            return Err(invalid(format!(
                "shape 需要 {expected_bytes} 字节，数据区间为 {} 字节",
                end - start
            )));
        }

        Ok(TensorInfo {
            name: name.to_owned(),
            dtype,
            shape,
            data_range: start..end,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// 张量按数据区偏移升序。
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn get(&self, name: &str) -> Option<&TensorInfo> {
        self.by_name
            .get(name)
            .map(|&position| &self.tensors[position])
    }

    /// 头部元数据，按文档顺序。
    pub fn metadata(&self) -> &[(String, String)] {
        &self.metadata
    }

    /// 数据区起点，绝对文件偏移。
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    /// 数据区字节数。
    pub fn data_length(&self) -> usize {
        self.data_length
    }

    /// 张量首字节在文件中的绝对偏移。
    pub fn file_offset(&self, tensor: &TensorInfo) -> usize {
        self.data_offset + tensor.data_range.start
    }
}
