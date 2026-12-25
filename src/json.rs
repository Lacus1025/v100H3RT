//! 极简 JSON 解析，只覆盖 safetensors 头部和模型元数据。
//!
//! 对象成员按文档顺序保存；重复键直接判为损坏。不解析 NaN/Infinity。

use std::fmt;

const MAX_DEPTH: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<Value>),
    /// 成员按文档顺序。
    Object(Vec<(String, Value)>),
}

impl Value {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.as_object()?
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(value) => Some(*value),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Number(value) => Some(*value),
            _ => None,
        }
    }

    /// 非负整数且 f64 能精确表示时返回。
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Value::Number(value)
                if *value >= 0.0 && value.fract() == 0.0 && *value <= 9_007_199_254_740_992.0 =>
            {
                Some(*value as u64)
            }
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(value) => Some(value),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(values) => Some(values),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&[(String, Value)]> {
        match self {
            Value::Object(members) => Some(members),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParseError {
    pub offset: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}（第 {} 字节）", self.message, self.offset)
    }
}

impl std::error::Error for ParseError {}

struct Parser<'a> {
    bytes: &'a [u8],
    position: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn error(&self, message: impl Into<String>) -> ParseError {
        ParseError {
            offset: self.position,
            message: message.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.position += 1;
        Some(byte)
    }

    fn skip_whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.position += 1;
        }
    }

    fn parse_value(&mut self) -> Result<Value, ParseError> {
        if self.depth > MAX_DEPTH {
            return Err(self.error("嵌套过深"));
        }
        self.skip_whitespace();
        let value = match self.peek() {
            Some(b'{') => self.parse_object()?,
            Some(b'[') => self.parse_array()?,
            Some(b'"') => Value::String(self.parse_string()?),
            Some(b't') => self.parse_keyword("true", Value::Bool(true))?,
            Some(b'f') => self.parse_keyword("false", Value::Bool(false))?,
            Some(b'n') => self.parse_keyword("null", Value::Null)?,
            Some(byte) if byte == b'-' || byte.is_ascii_digit() => {
                Value::Number(self.parse_number()?)
            }
            Some(_) => return Err(self.error("无法解析的值")),
            None => return Err(self.error("输入结束")),
        };
        Ok(value)
    }

    fn parse_keyword(&mut self, keyword: &str, value: Value) -> Result<Value, ParseError> {
        if self.bytes.get(self.position..self.position + keyword.len()) == Some(keyword.as_bytes())
        {
            self.position += keyword.len();
            Ok(value)
        } else {
            Err(self.error("非法关键字"))
        }
    }

    fn parse_number(&mut self) -> Result<f64, ParseError> {
        let start = self.position;
        if self.peek() == Some(b'-') {
            self.position += 1;
        }
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.position += 1;
        }
        if self.peek() == Some(b'.') {
            self.position += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.position += 1;
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.position += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.position += 1;
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.position += 1;
            }
        }
        let text = std::str::from_utf8(&self.bytes[start..self.position]).unwrap();
        text.parse::<f64>().map_err(|_| self.error("非法数字"))
    }

    fn parse_string(&mut self) -> Result<String, ParseError> {
        debug_assert_eq!(self.peek(), Some(b'"'));
        self.position += 1;
        let mut text = String::new();
        loop {
            let byte = self.bump().ok_or_else(|| self.error("字符串未闭合"))?;
            match byte {
                b'"' => return Ok(text),
                b'\\' => {
                    let escape = self.bump().ok_or_else(|| self.error("转义未闭合"))?;
                    match escape {
                        b'"' => text.push('"'),
                        b'\\' => text.push('\\'),
                        b'/' => text.push('/'),
                        b'b' => text.push('\u{0008}'),
                        b'f' => text.push('\u{000C}'),
                        b'n' => text.push('\n'),
                        b'r' => text.push('\r'),
                        b't' => text.push('\t'),
                        b'u' => {
                            let first = self.parse_hex4()?;
                            let code = if (0xD800..0xDC00).contains(&first) {
                                if self.bump() != Some(b'\\') || self.bump() != Some(b'u') {
                                    return Err(self.error("非法代理对"));
                                }
                                let second = self.parse_hex4()?;
                                if !(0xDC00..0xE000).contains(&second) {
                                    return Err(self.error("非法代理对"));
                                }
                                0x10000 + ((first - 0xD800) << 10) + (second - 0xDC00)
                            } else {
                                first
                            };
                            text.push(
                                char::from_u32(code as u32)
                                    .ok_or_else(|| self.error("非法 Unicode 标量"))?,
                            );
                        }
                        _ => return Err(self.error("非法转义")),
                    }
                }
                _ if byte < 0x20 => return Err(self.error("字符串含控制字符")),
                _ => {
                    // 头部整体以 UTF-8 校验过，这里只在多字节序列上补齐。
                    let mut sequence = vec![byte];
                    for _ in 1..utf8_length(byte).unwrap_or(1) {
                        let next = self.bump().ok_or_else(|| self.error("非法 UTF-8"))?;
                        sequence.push(next);
                    }
                    text.push(
                        std::str::from_utf8(&sequence)
                            .ok()
                            .and_then(|text| text.chars().next())
                            .ok_or_else(|| self.error("非法 UTF-8"))?,
                    );
                }
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, ParseError> {
        let mut value = 0u32;
        for _ in 0..4 {
            let digit = self.bump().ok_or_else(|| self.error("转义未闭合"))?;
            let digit = (digit as char)
                .to_digit(16)
                .ok_or_else(|| self.error("非法 Unicode 转义"))?;
            value = value * 16 + digit;
        }
        Ok(value)
    }

    fn parse_object(&mut self) -> Result<Value, ParseError> {
        self.depth += 1;
        self.bump();
        self.skip_whitespace();
        let mut members = Vec::new();
        if self.peek() == Some(b'}') {
            self.bump();
            self.depth -= 1;
            return Ok(Value::Object(members));
        }
        loop {
            self.skip_whitespace();
            if self.peek() != Some(b'"') {
                return Err(self.error("对象键必须是字符串"));
            }
            let name = self.parse_string()?;
            self.skip_whitespace();
            if self.bump() != Some(b':') {
                return Err(self.error("缺少冒号"));
            }
            if members.iter().any(|(existing, _)| *existing == name) {
                return Err(self.error(format!("重复键 {name}")));
            }
            let value = self.parse_value()?;
            members.push((name, value));
            self.skip_whitespace();
            match self.bump() {
                Some(b',') => {}
                Some(b'}') => break,
                _ => return Err(self.error("对象缺少逗号或右括号")),
            }
        }
        self.depth -= 1;
        Ok(Value::Object(members))
    }

    fn parse_array(&mut self) -> Result<Value, ParseError> {
        self.depth += 1;
        self.bump();
        self.skip_whitespace();
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.bump();
            self.depth -= 1;
            return Ok(Value::Array(items));
        }
        loop {
            let value = self.parse_value()?;
            items.push(value);
            self.skip_whitespace();
            match self.bump() {
                Some(b',') => {}
                Some(b']') => break,
                _ => return Err(self.error("数组缺少逗号或右括号")),
            }
        }
        self.depth -= 1;
        Ok(Value::Array(items))
    }
}

fn utf8_length(first: u8) -> Option<usize> {
    if first < 0x80 {
        Some(1)
    } else if first & 0xE0 == 0xC0 {
        Some(2)
    } else if first & 0xF0 == 0xE0 {
        Some(3)
    } else if first & 0xF8 == 0xF0 {
        Some(4)
    } else {
        None
    }
}

pub fn parse(text: &str) -> Result<Value, ParseError> {
    let mut parser = Parser {
        bytes: text.as_bytes(),
        position: 0,
        depth: 0,
    };
    parser.skip_whitespace();
    let value = parser.parse_value()?;
    parser.skip_whitespace();
    if parser.position != parser.bytes.len() {
        return Err(parser.error("尾部有多余字符"));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_header_shaped_values() {
        let value = parse(
            r#"{"a":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},"m":{"k":"中文\"值"}}"#,
        )
        .unwrap();
        let object = value.as_object().unwrap();
        assert_eq!(object.len(), 2);
        let entry = &value.get("a").unwrap().get("shape").unwrap();
        assert_eq!(
            entry
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item.as_u64().unwrap())
                .collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(
            value.get("m").unwrap().get("k").unwrap().as_str(),
            Some("中文\"值")
        );
    }

    #[test]
    fn rejects_duplicate_keys_and_trailing_data() {
        assert!(parse(r#"{"a":1,"a":2}"#).is_err());
        assert!(parse(r#"{"a":1} x"#).is_err());
        assert!(parse(r#"{"a":1,}"#).is_err());
        assert!(parse(r#"[1, 2"#).is_err());
    }
}
