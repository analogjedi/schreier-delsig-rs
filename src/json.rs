// SPDX-License-Identifier: MPL-2.0
//! Strict, bounded, zero-dependency RFC 8259 JSON parser, exact round-trip `f64`
//! serializer, and typed accessors for the Agent-first CLI and MCP layer.
//!
//! Hardening guarantees:
//! - Lossless IEEE-754 `f64` serialization (never truncates `1e-16` to `0`)
//! - Separate `Json::Int(i64)` variant for exact integer IDs, dimensions, and seeds
//! - Bounded nesting depth (`MAX_JSON_DEPTH = 128`) and input byte cap (`MAX_JSON_BYTES = 32 MiB`)
//! - Strict RFC 8259 number grammar (rejects `01`, `1.`, `+1`, `1e999` overflow)
//! - O(N) string parsing with full UTF-16 surrogate pair decoding and control-char rejection
//! - Duplicate object key rejection

use crate::lti::Zpk;
use crate::math::{C64, CMatrix, Matrix};
use std::collections::BTreeMap;

pub const MAX_JSON_DEPTH: usize = 128;
pub const MAX_JSON_BYTES: usize = 32 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}

impl Json {
    pub fn obj() -> BTreeMap<String, Json> {
        BTreeMap::new()
    }

    pub fn from_i64(v: i64) -> Self {
        Json::Int(v)
    }

    pub fn from_usize(v: usize) -> Self {
        Json::Int(v as i64)
    }

    pub fn from_f64(v: f64) -> Self {
        if v.is_finite() {
            Json::Num(v)
        } else {
            Json::Null
        }
    }

    /// Strict finite `f64` converter that fails on NaN/Inf instead of silently emitting `null`.
    pub fn try_from_f64(v: f64, label: &str) -> Result<Self, String> {
        if v.is_finite() {
            Ok(Json::Num(v))
        } else {
            Err(format!("Non-finite numerical value in '{}': {}", label, v))
        }
    }

    pub fn try_from_f64_vec(v: &[f64], label: &str) -> Result<Self, String> {
        let mut out = Vec::with_capacity(v.len());
        for (i, &x) in v.iter().enumerate() {
            if !x.is_finite() {
                return Err(format!("Non-finite numerical value at '{}[{}]': {}", label, i, x));
            }
            out.push(Json::Num(x));
        }
        Ok(Json::Arr(out))
    }

    pub fn try_from_c64(z: C64, label: &str) -> Result<Self, String> {
        if !z.is_finite() {
            return Err(format!("Non-finite complex value in '{}': {:?}", label, z));
        }
        let mut m = BTreeMap::new();
        m.insert("re".to_string(), Json::Num(z.re));
        m.insert("im".to_string(), Json::Num(z.im));
        Ok(Json::Obj(m))
    }

    pub fn try_from_c64_vec(v: &[C64], label: &str) -> Result<Self, String> {
        let mut out = Vec::with_capacity(v.len());
        for (i, &z) in v.iter().enumerate() {
            if !z.is_finite() {
                return Err(format!("Non-finite complex value at '{}[{}]': {:?}", label, i, z));
            }
            let mut m = BTreeMap::new();
            m.insert("re".to_string(), Json::Num(z.re));
            m.insert("im".to_string(), Json::Num(z.im));
            out.push(Json::Obj(m));
        }
        Ok(Json::Arr(out))
    }

    pub fn try_from_matrix(mat: &Matrix, label: &str) -> Result<Self, String> {
        if !mat.is_finite() {
            return Err(format!("Non-finite matrix entries in '{}'", label));
        }
        Ok(Json::from_matrix(mat))
    }

    pub fn try_from_cmatrix(mat: &CMatrix, label: &str) -> Result<Self, String> {
        if !mat.is_finite() {
            return Err(format!("Non-finite complex matrix entries in '{}'", label));
        }
        Ok(Json::from_cmatrix(mat))
    }

    pub fn try_from_zpk(zpk: &Zpk, label: &str) -> Result<Self, String> {
        if !zpk.k.is_finite()
            || !zpk.ts.is_finite()
            || zpk.zeros.iter().any(|z| !z.is_finite())
            || zpk.poles.iter().any(|p| !p.is_finite())
        {
            return Err(format!("Non-finite pole/zero/gain in '{}'", label));
        }
        Ok(Json::from_zpk(zpk))
    }

    pub fn from_f64_vec(v: &[f64]) -> Self {
        Json::Arr(v.iter().map(|&x| Json::from_f64(x)).collect())
    }

    pub fn from_i32_vec(v: &[i32]) -> Self {
        Json::Arr(v.iter().map(|&x| Json::Int(x as i64)).collect())
    }

    pub fn from_c64(z: C64) -> Self {
        let mut m = BTreeMap::new();
        m.insert("re".to_string(), Json::from_f64(z.re));
        m.insert("im".to_string(), Json::from_f64(z.im));
        Json::Obj(m)
    }

    pub fn from_c64_vec(v: &[C64]) -> Self {
        Json::Arr(v.iter().map(|&z| Json::from_c64(z)).collect())
    }

    pub fn from_matrix(mat: &Matrix) -> Self {
        Json::Arr(
            (0..mat.rows)
                .map(|r| Json::from_f64_vec(mat.row(r)))
                .collect(),
        )
    }

    pub fn from_cmatrix(mat: &CMatrix) -> Self {
        Json::Arr(
            (0..mat.rows)
                .map(|r| {
                    Json::Arr((0..mat.cols).map(|c| Json::from_c64(mat[(r, c)])).collect())
                })
                .collect(),
        )
    }

    pub fn from_zpk(zpk: &Zpk) -> Self {
        let mut m = BTreeMap::new();
        m.insert("zeros".to_string(), Json::from_c64_vec(&zpk.zeros));
        m.insert("poles".to_string(), Json::from_c64_vec(&zpk.poles));
        if zpk.k.im.abs() == 0.0 {
            m.insert("k".to_string(), Json::from_f64(zpk.k.re));
        } else {
            m.insert("k".to_string(), Json::from_c64(zpk.k));
        }
        m.insert("ts".to_string(), Json::from_f64(zpk.ts));
        m.insert("order".to_string(), Json::Int(zpk.order() as i64));
        m.insert("stable".to_string(), Json::Bool(zpk.is_stable()));
        Json::Obj(m)
    }

    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(key),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(v) if v.is_finite() => Some(*v),
            Json::Int(v) => Some(*v as f64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Int(v) => Some(*v),
            Json::Num(v) if v.is_finite() && v.fract() == 0.0 && *v >= (i64::MIN as f64) && *v <= 9007199254740991.0 => {
                Some(*v as i64)
            }
            _ => None,
        }
    }

    /// Strict exact non-negative integer conversion (rejects fractions, negatives, and overflow).
    pub fn as_usize(&self) -> Option<usize> {
        self.as_i64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_f64_vec(&self) -> Result<Vec<f64>, String> {
        let arr = self
            .as_arr()
            .ok_or_else(|| "Expected JSON array of finite numbers".to_string())?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let v = item
                .as_f64()
                .ok_or_else(|| format!("Expected finite number at index {}", i))?;
            out.push(v);
        }
        Ok(out)
    }

    pub fn as_i32_vec(&self) -> Result<Vec<i32>, String> {
        let arr = self
            .as_arr()
            .ok_or_else(|| "Expected JSON array of exact integers".to_string())?;
        let mut out = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let v = item
                .as_i64()
                .and_then(|x| i32::try_from(x).ok())
                .ok_or_else(|| format!("Expected exact 32-bit integer at index {}", i))?;
            out.push(v);
        }
        Ok(out)
    }

    /// Strict complex number decoder: rejects malformed objects lacking valid numeric fields or containing unknown keys.
    pub fn as_c64(&self) -> Result<C64, String> {
        match self {
            Json::Int(re) => Ok(C64::from_real(*re as f64)),
            Json::Num(re) if re.is_finite() => Ok(C64::from_real(*re)),
            Json::Arr(a) if a.len() == 2 => {
                let re = a[0].as_f64().ok_or("Expected finite real part number")?;
                let im = a[1].as_f64().ok_or("Expected finite imag part number")?;
                Ok(C64::new(re, im))
            }
            Json::Obj(m) => {
                if m.is_empty() || m.keys().any(|k| k != "re" && k != "im") {
                    return Err("Complex object must contain only 're' and/or 'im' keys".to_string());
                }
                let re = match m.get("re") {
                    Some(v) => v.as_f64().ok_or("Complex 're' must be a finite number")?,
                    None => 0.0,
                };
                let im = match m.get("im") {
                    Some(v) => v.as_f64().ok_or("Complex 'im' must be a finite number")?,
                    None => 0.0,
                };
                Ok(C64::new(re, im))
            }
            _ => Err("Expected complex number as number, [re, im], or {\"re\":..,\"im\":..}".to_string()),
        }
    }

    pub fn as_c64_vec(&self) -> Result<Vec<C64>, String> {
        let arr = self.as_arr().ok_or("Expected array of complex numbers")?;
        arr.iter().map(|v| v.as_c64()).collect()
    }

    pub fn as_matrix(&self) -> Result<Matrix, String> {
        let rows = self.as_arr().ok_or("Expected 2D array for matrix")?;
        if rows.is_empty() {
            return Ok(Matrix::zeros(0, 0));
        }
        let mut data = Vec::with_capacity(rows.len());
        let mut ncols = None;
        for (r_idx, row_j) in rows.iter().enumerate() {
            let row = row_j.as_f64_vec()?;
            match ncols {
                None => ncols = Some(row.len()),
                Some(c) if c != row.len() => {
                    return Err(format!(
                        "Inconsistent matrix row length at row {}: {} vs {}",
                        r_idx,
                        row.len(),
                        c
                    ));
                }
                _ => {}
            }
            data.push(row);
        }
        Ok(Matrix::from_rows(&data))
    }

    pub fn as_cmatrix(&self) -> Result<CMatrix, String> {
        let rows = self.as_arr().ok_or("Expected 2D array for complex matrix")?;
        if rows.is_empty() {
            return Ok(CMatrix::zeros(0, 0));
        }
        let mut flat = Vec::new();
        let mut ncols = None;
        for (r_idx, row_j) in rows.iter().enumerate() {
            let row = row_j.as_c64_vec()?;
            match ncols {
                None => ncols = Some(row.len()),
                Some(c) if c != row.len() => {
                    return Err(format!(
                        "Inconsistent complex matrix row length at row {}: {} vs {}",
                        r_idx,
                        row.len(),
                        c
                    ));
                }
                _ => {}
            }
            flat.extend(row);
        }
        Ok(CMatrix::from_vec(rows.len(), ncols.unwrap_or(0), flat))
    }

    pub fn as_zpk(&self) -> Result<Zpk, String> {
        if !matches!(self, Json::Obj(_)) {
            return Err("ZPK must be a JSON object".to_string());
        }
        let zeros = self
            .get("zeros")
            .ok_or("ZPK missing 'zeros'")?
            .as_c64_vec()?;
        let poles = self
            .get("poles")
            .ok_or("ZPK missing 'poles'")?
            .as_c64_vec()?;
        let k = match self.get("k") {
            Some(kv) => kv.as_c64()?,
            None => C64::ONE,
        };
        let ts = match self.get("ts") {
            Some(tv) => tv.as_f64().ok_or("ZPK 'ts' must be a finite number")?,
            None => 1.0,
        };
        if ts < 0.0 {
            return Err(format!("ZPK 'ts' must be >= 0, got {}", ts));
        }
        Ok(Zpk::new_complex(zeros, poles, k, ts))
    }

    /// Serialize to compact JSON string.
    pub fn to_string_compact(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out, None, 0);
        out
    }

    /// Serialize to human-readable indented JSON string.
    pub fn to_string_pretty(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out, Some(2), 0);
        out
    }

    /// Stream compact JSON directly to any `std::io::Write` without allocating an entire output `String`.
    pub fn write_compact_io<W: std::io::Write>(&self, out: &mut W) -> std::io::Result<()> {
        self.write_io(out, None, 0)
    }

    /// Stream human-readable indented JSON directly to any `std::io::Write`.
    pub fn write_pretty_io<W: std::io::Write>(&self, out: &mut W) -> std::io::Result<()> {
        self.write_io(out, Some(2), 0)
    }

    fn write_io<W: std::io::Write>(&self, out: &mut W, indent: Option<usize>, depth: usize) -> std::io::Result<()> {
        match self {
            Json::Null => out.write_all(b"null"),
            Json::Bool(b) => out.write_all(if *b { b"true" } else { b"false" }),
            Json::Int(v) => write!(out, "{}", v),
            Json::Num(v) => {
                if !v.is_finite() {
                    out.write_all(b"null")
                } else if *v == 0.0 {
                    out.write_all(b"0")
                } else if v.fract() == 0.0 && v.abs() < 1e15 {
                    write!(out, "{:.0}", v)
                } else if v.abs() < 1e-6 || v.abs() >= 1e15 {
                    write!(out, "{:e}", v)
                } else {
                    write!(out, "{}", v)
                }
            }
            Json::Str(s) => write_escaped_str_io(out, s),
            Json::Arr(items) => {
                if items.is_empty() {
                    return out.write_all(b"[]");
                }
                let all_scalar = items
                    .iter()
                    .all(|it| matches!(it, Json::Num(_) | Json::Int(_) | Json::Bool(_) | Json::Null));
                if all_scalar && items.len() <= 16 {
                    out.write_all(b"[")?;
                    for (i, it) in items.iter().enumerate() {
                        if i > 0 {
                            out.write_all(b", ")?;
                        }
                        it.write_io(out, None, 0)?;
                    }
                    return out.write_all(b"]");
                }
                out.write_all(b"[")?;
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        out.write_all(b",")?;
                    }
                    if let Some(ind) = indent {
                        out.write_all(b"\n")?;
                        for _ in 0..((depth + 1) * ind) {
                            out.write_all(b" ")?;
                        }
                    }
                    it.write_io(out, indent, depth + 1)?;
                }
                if let Some(ind) = indent {
                    out.write_all(b"\n")?;
                    for _ in 0..(depth * ind) {
                        out.write_all(b" ")?;
                    }
                }
                out.write_all(b"]")
            }
            Json::Obj(map) => {
                if map.is_empty() {
                    return out.write_all(b"{}");
                }
                out.write_all(b"{")?;
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.write_all(b",")?;
                    }
                    if let Some(ind) = indent {
                        out.write_all(b"\n")?;
                        for _ in 0..((depth + 1) * ind) {
                            out.write_all(b" ")?;
                        }
                    }
                    write_escaped_str_io(out, k)?;
                    if indent.is_some() {
                        out.write_all(b": ")?;
                    } else {
                        out.write_all(b":")?;
                    }
                    v.write_io(out, indent, depth + 1)?;
                }
                if let Some(ind) = indent {
                    out.write_all(b"\n")?;
                    for _ in 0..(depth * ind) {
                        out.write_all(b" ")?;
                    }
                }
                out.write_all(b"}")
            }
        }
    }

    fn write_to(&self, out: &mut String, indent: Option<usize>, depth: usize) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Json::Int(v) => out.push_str(&v.to_string()),
            Json::Num(v) => {
                if !v.is_finite() {
                    out.push_str("null");
                } else if *v == 0.0 {
                    out.push('0');
                } else if v.fract() == 0.0 && v.abs() < 1e15 {
                    out.push_str(&format!("{:.0}", v));
                } else if v.abs() < 1e-6 || v.abs() >= 1e15 {
                    // Lossless shortest IEEE-754 scientific representation (Rust Dragonbox/Grisu)
                    out.push_str(&format!("{:e}", v));
                } else {
                    // Lossless shortest IEEE-754 decimal representation
                    out.push_str(&format!("{}", v));
                }
            }
            Json::Str(s) => write_escaped_str(out, s),
            Json::Arr(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                let all_scalar = items
                    .iter()
                    .all(|it| matches!(it, Json::Num(_) | Json::Int(_) | Json::Bool(_) | Json::Null));
                if all_scalar && items.len() <= 16 {
                    out.push('[');
                    for (i, it) in items.iter().enumerate() {
                        if i > 0 {
                            out.push_str(", ");
                        }
                        it.write_to(out, None, 0);
                    }
                    out.push(']');
                    return;
                }
                out.push('[');
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * ind) {
                            out.push(' ');
                        }
                    }
                    it.write_to(out, indent, depth + 1);
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..(depth * ind) {
                        out.push(' ');
                    }
                }
                out.push(']');
            }
            Json::Obj(map) => {
                if map.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = indent {
                        out.push('\n');
                        for _ in 0..((depth + 1) * ind) {
                            out.push(' ');
                        }
                    }
                    write_escaped_str(out, k);
                    if indent.is_some() {
                        out.push_str(": ");
                    } else {
                        out.push(':');
                    }
                    v.write_to(out, indent, depth + 1);
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..(depth * ind) {
                        out.push(' ');
                    }
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_str_io<W: std::io::Write>(out: &mut W, s: &str) -> std::io::Result<()> {
    out.write_all(b"\"")?;
    for ch in s.chars() {
        match ch {
            '"' => out.write_all(b"\\\"")?,
            '\\' => out.write_all(b"\\\\")?,
            '\n' => out.write_all(b"\\n")?,
            '\r' => out.write_all(b"\\r")?,
            '\t' => out.write_all(b"\\t")?,
            c if (c as u32) < 0x20 => write!(out, "\\u{:04x}", c as u32)?,
            c => {
                let mut buf = [0u8; 4];
                out.write_all(c.encode_utf8(&mut buf).as_bytes())?;
            }
        }
    }
    out.write_all(b"\"")
}

fn write_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Strict, bounded RFC 8259 JSON parser (O(N), depth-limited, rejects duplicate keys & invalid numbers).
pub fn parse_json(input: &str) -> Result<Json, String> {
    if input.len() > MAX_JSON_BYTES {
        return Err(format!(
            "JSON input size {} exceeds limit of {} bytes",
            input.len(),
            MAX_JSON_BYTES
        ));
    }
    let mut p = Parser {
        src: input,
        bytes: input.as_bytes(),
        pos: 0,
        depth: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("Trailing characters in JSON at byte {}", p.pos));
    }
    Ok(val)
}

struct Parser<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> Parser<'a> {
    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\n' | b'\r') {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<Json, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_lit("null", Json::Null),
            Some(b't') => self.parse_lit("true", Json::Bool(true)),
            Some(b'f') => self.parse_lit("false", Json::Bool(false)),
            Some(b'"') => self.parse_string().map(Json::Str),
            Some(b'[') => self.parse_array(),
            Some(b'{') => self.parse_object(),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(c) => Err(format!(
                "Unexpected character '{}' at byte {}",
                c as char, self.pos
            )),
            None => Err("Unexpected end of JSON input".to_string()),
        }
    }

    fn parse_lit(&mut self, lit: &str, val: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(lit.as_bytes()) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("Expected '{}' at byte {}", lit, self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("Incomplete \\u escape in JSON string".to_string());
        }
        // Validate all 4 bytes directly as ASCII hex BEFORE any UTF-8 string slicing (resolving F03!)
        let mut code: u16 = 0;
        for k in 0..4 {
            let b = self.bytes[self.pos + k];
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as u16,
                b'a'..=b'f' => (b - b'a' + 10) as u16,
                b'A'..=b'F' => (b - b'A' + 10) as u16,
                _ => {
                    return Err(format!(
                        "Invalid hex byte 0x{:02x} in \\u escape at byte {}",
                        b,
                        self.pos + k
                    ));
                }
            };
            code = (code << 4) | digit;
        }
        self.pos += 4;
        Ok(code)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        if self.peek() != Some(b'"') {
            return Err(format!("Expected '\"' at byte {}", self.pos));
        }
        self.pos += 1;
        let mut s = String::new();
        let mut chunk_start = self.pos;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                s.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                return Ok(s);
            }
            if b < 0x20 {
                return Err(format!(
                    "Unescaped control character 0x{:02x} in JSON string at byte {}",
                    b, self.pos
                ));
            }
            if b == b'\\' {
                s.push_str(&self.src[chunk_start..self.pos]);
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("Unterminated escape in JSON string".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'/' => s.push('/'),
                    b'b' => s.push('\x08'),
                    b'f' => s.push('\x0c'),
                    b'n' => s.push('\n'),
                    b'r' => s.push('\r'),
                    b't' => s.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            // High surrogate: must be followed by \uXXXX low surrogate
                            if self.pos + 2 > self.bytes.len()
                                || self.bytes[self.pos] != b'\\'
                                || self.bytes[self.pos + 1] != b'u'
                            {
                                return Err("Unpaired high surrogate in JSON string".to_string());
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("Invalid low surrogate in JSON string".to_string());
                            }
                            let cp = 0x10000
                                + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or("Invalid Unicode scalar from surrogate pair")?;
                            s.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err("Unpaired low surrogate in JSON string".to_string());
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or("Invalid Unicode scalar in \\u escape")?;
                            s.push(ch);
                        }
                    }
                    other => return Err(format!("Invalid escape '\\{}'", other as char)),
                }
                chunk_start = self.pos;
            } else {
                // O(1) per byte because self.src is already guaranteed valid UTF-8
                self.pos += 1;
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    /// Strict RFC 8259 number parser:
    ///   number = [ minus ] int [ frac ] [ exp ]
    ///   int = zero / ( digit1-9 *DIGIT )
    ///   frac = decimal-point 1*DIGIT
    ///   exp = e [ minus / plus ] 1*DIGIT
    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(format!("Leading zero in JSON number at byte {}", start));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("Invalid JSON number at byte {}", start)),
        }

        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!("Missing fractional digits after '.' at byte {}", start));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("Missing exponent digits at byte {}", start));
            }
        }

        let s = &self.src[start..self.pos];
        if !is_float {
            if let Ok(iv) = s.parse::<i64>() {
                return Ok(Json::Int(iv));
            }
        }
        let val: f64 = s
            .parse()
            .map_err(|_| format!("Invalid JSON number '{}'", s))?;
        if !val.is_finite() {
            return Err(format!("JSON number overflowed IEEE-754 f64: '{}'", s));
        }
        Ok(Json::Num(val))
    }

    fn parse_array(&mut self) -> Result<Json, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!(
                "JSON nesting depth exceeded maximum of {}",
                MAX_JSON_DEPTH
            ));
        }
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err(format!("Expected ',' or ']' in array at byte {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<Json, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(format!(
                "JSON nesting depth exceeded maximum of {}",
                MAX_JSON_DEPTH
            ));
        }
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(Json::Obj(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(format!("Expected ':' after key '{}' at byte {}", key, self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            if map.insert(key.clone(), val).is_some() {
                return Err(format!("Duplicate JSON object key '{}'", key));
            }
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(Json::Obj(map));
                }
                _ => return Err(format!("Expected ',' or '}}' in object at byte {}", self.pos)),
            }
        }
    }
}
