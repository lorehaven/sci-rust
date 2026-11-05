//! More of `scipy.io` on text and bytes: `mminfo`, `hb_read` (Harwell-Boeing), `loadarff` (ARFF with numeric, nominal and date
//! attributes) and `FortranFile` (unformatted sequential records).

use crate::sparse::CscMatrix;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The header of a Matrix Market file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MmInfo {
    /// Rows.
    pub rows: usize,
    /// Columns.
    pub cols: usize,
    /// Stored entries: the count of the size line for `coordinate`, `rows * cols` for `array`.
    pub entries: usize,
    /// `coordinate` or `array`.
    pub format: String,
    /// `real`, `complex`, `pattern` or `integer`.
    pub field: String,
    /// `general`, `symmetric`, `skew-symmetric` or `hermitian`.
    pub symmetry: String,
}

/// `scipy.io.mminfo(source)` of Matrix Market text.
///
/// # Errors
/// `ValueError` for a bad header or size line.
pub fn mminfo(text: &str) -> Result<MmInfo> {
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| value_error("source is not in Matrix Market format"))?;
    let h: Vec<String> = header.split_whitespace().map(str::to_lowercase).collect();
    if h.len() != 5 || h[0] != "%%matrixmarket" || h[1] != "matrix" {
        return Err(value_error("source is not in Matrix Market format"));
    }
    let size: Vec<usize> = lines
        .find(|l| !l.trim_start().starts_with('%') && !l.trim().is_empty())
        .ok_or_else(|| value_error("missing size line"))?
        .split_whitespace()
        .map(|t| t.parse().map_err(|_| value_error("bad size line")))
        .collect::<Result<_>>()?;
    let (rows, cols, entries) = match (h[2].as_str(), size.as_slice()) {
        ("coordinate", [r, c, n]) => (*r, *c, *n),
        ("array", [r, c]) => (*r, *c, r * c),
        _ => return Err(value_error("unknown format or malformed size line")),
    };
    Ok(MmInfo {
        rows,
        cols,
        entries,
        format: h[2].clone(),
        field: h[3].clone(),
        symmetry: h[4].clone(),
    })
}

/// `scipy.io.hb_read(source)`: a real Harwell-Boeing matrix as a compressed-column matrix.
///
/// # Errors
/// `ValueError` for a header or body that is not Harwell-Boeing.
pub fn hb_read(text: &str) -> Result<CscMatrix> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 4 || lines[0].len() <= 72 {
        return Err(value_error(
            "Expected at least 72 characters for first line",
        ));
    }
    let int_at = |line: &str, k: usize| -> Result<usize> {
        line.get(14 * k..14 * (k + 1))
            .ok_or_else(|| value_error("short header line"))?
            .trim()
            .parse()
            .map_err(|_| value_error("Expected an int in the header"))
    };
    let (ptrcrd, indcrd, valcrd) = (
        int_at(lines[1], 1)?,
        int_at(lines[1], 2)?,
        int_at(lines[1], 3)?,
    );
    let mxtype = lines[2].get(..3).unwrap_or("").to_uppercase();
    if !mxtype.starts_with('R') {
        return Err(value_error("only real matrices are supported"));
    }
    if !mxtype.ends_with('A') {
        return Err(value_error("only assembled matrices are supported"));
    }
    let fields: Vec<usize> = lines[2][3..]
        .split_whitespace()
        .map(|t| {
            t.parse()
                .map_err(|_| value_error("Expected an int in the header"))
        })
        .collect::<Result<_>>()?;
    if fields.len() < 3 {
        return Err(value_error("the third header line is too short"));
    }
    let (nrows, ncols, nnz) = (fields[0], fields[1], fields[2]);
    let take = |from: usize, count: usize| -> Vec<&str> {
        lines[from..from + count]
            .iter()
            .flat_map(|l| l.split_whitespace())
            .collect()
    };
    let body = 4;
    let ptr: Vec<usize> = take(body, ptrcrd)
        .iter()
        .map(|t| {
            t.parse::<usize>()
                .map(|v| v - 1)
                .map_err(|_| value_error("bad pointer"))
        })
        .collect::<Result<_>>()?;
    let ind: Vec<usize> = take(body + ptrcrd, indcrd)
        .iter()
        .map(|t| {
            t.parse::<usize>()
                .map(|v| v - 1)
                .map_err(|_| value_error("bad index"))
        })
        .collect::<Result<_>>()?;
    let val: Vec<f64> = take(body + ptrcrd + indcrd, valcrd)
        .iter()
        .map(|t| {
            t.replace(['D', 'd'], "E")
                .parse::<f64>()
                .map_err(|_| value_error("bad value"))
        })
        .collect::<Result<_>>()?;
    if ptr.len() != ncols + 1 || ind.len() != nnz || val.len() != nnz {
        return Err(value_error("the body does not match the header"));
    }
    Ok(CscMatrix {
        nrows,
        ncols,
        indptr: ptr,
        indices: ind,
        data: val,
    })
}

/// A value of an ARFF data row.
#[derive(Clone, Debug, PartialEq)]
pub enum ArffValue {
    /// A numeric value (NaN when missing).
    Num(f64),
    /// A nominal value, or a date as written.
    Text(String),
}

/// The type of an ARFF attribute.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArffType {
    /// `numeric`, `real` or `integer`.
    Numeric,
    /// A nominal attribute with its values.
    Nominal(Vec<String>),
    /// A date attribute.
    Date,
}

/// The metadata of an ARFF file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArffMeta {
    /// The relation name.
    pub name: String,
    /// The attributes with their types, in order.
    pub attributes: Vec<(String, ArffType)>,
}

fn arff_tokens(line: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    for ch in line.chars() {
        match quote {
            Some(q) if ch == q => quote = None,
            Some(_) => cur.push(ch),
            None if ch == '\'' || ch == '"' => quote = Some(ch),
            None if ch == ',' => out.push(std::mem::take(&mut cur).trim().to_string()),
            None => cur.push(ch),
        }
    }
    out.push(cur.trim().to_string());
    out
}

/// `scipy.io.arff.loadarff(f)` of ARFF text with numeric, nominal and date attributes.
///
/// # Errors
/// `ValueError` for an unsupported attribute type, a malformed declaration, or a row of the wrong width.
pub fn loadarff(text: &str) -> Result<(Vec<Vec<ArffValue>>, ArffMeta)> {
    let mut name = String::new();
    let mut attributes: Vec<(String, ArffType)> = Vec::new();
    let mut rows = Vec::new();
    let mut in_data = false;
    for raw in text.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('%') {
            continue;
        }
        if !in_data {
            let lower = line.to_lowercase();
            if lower.starts_with("@relation") {
                name = line[9..]
                    .trim()
                    .trim_matches(|c| c == '\'' || c == '"')
                    .to_string();
            } else if lower.starts_with("@attribute") {
                let rest = line[10..].trim();
                let (attr, ty) = match rest.find(char::is_whitespace) {
                    Some(i) => (
                        rest[..i].trim_matches(|c| c == '\'' || c == '"'),
                        rest[i..].trim(),
                    ),
                    None => return Err(value_error("malformed @attribute")),
                };
                let tl = ty.to_lowercase();
                let kind = if ty.starts_with('{') {
                    let inner = ty.trim_start_matches('{').trim_end_matches('}');
                    ArffType::Nominal(arff_tokens(inner))
                } else if matches!(tl.as_str(), "numeric" | "real" | "integer") {
                    ArffType::Numeric
                } else if tl.starts_with("date") {
                    ArffType::Date
                } else {
                    return Err(value_error(format!("unsupported attribute type {ty}")));
                };
                attributes.push((attr.to_string(), kind));
            } else if lower.starts_with("@data") {
                in_data = true;
            }
        } else {
            let tokens = arff_tokens(line);
            if tokens.len() != attributes.len() {
                return Err(value_error("data row does not match the attributes"));
            }
            let mut row = Vec::with_capacity(tokens.len());
            for (tok, (_, ty)) in tokens.iter().zip(&attributes) {
                row.push(match ty {
                    ArffType::Numeric => ArffValue::Num(if tok == "?" {
                        f64::NAN
                    } else {
                        tok.parse().map_err(|_| value_error("bad number"))?
                    }),
                    ArffType::Nominal(values) => {
                        if tok != "?" && !values.contains(tok) {
                            return Err(value_error(format!(
                                "{tok} is not a declared nominal value"
                            )));
                        }
                        ArffValue::Text(tok.clone())
                    }
                    ArffType::Date => ArffValue::Text(tok.clone()),
                });
            }
            rows.push(row);
        }
    }
    Ok((rows, ArffMeta { name, attributes }))
}

/// `scipy.io.FortranFile`: Fortran unformatted sequential records (each framed by a 4-byte length) held in memory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FortranFile {
    bytes: Vec<u8>,
    pos: usize,
}

impl FortranFile {
    /// An empty file for writing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A file for reading the given bytes.
    #[must_use]
    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        Self { bytes, pos: 0 }
    }

    /// The bytes written so far.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Appends one record made of the given byte parts.
    ///
    /// # Errors
    /// `ValueError` for a record of 2 GiB or more.
    pub fn write_record(&mut self, parts: &[&[u8]]) -> Result<()> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let marker = u32::try_from(total)
            .map_err(|_| value_error("record too large"))?
            .to_le_bytes();
        self.bytes.extend_from_slice(&marker);
        for p in parts {
            self.bytes.extend_from_slice(p);
        }
        self.bytes.extend_from_slice(&marker);
        Ok(())
    }

    /// Appends one record of `f64` values.
    ///
    /// # Errors
    /// As [`FortranFile::write_record`].
    pub fn write_reals(&mut self, values: &[f64]) -> Result<()> {
        let b: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.write_record(&[&b])
    }

    /// Appends one record of `i32` values.
    ///
    /// # Errors
    /// As [`FortranFile::write_record`].
    pub fn write_ints(&mut self, values: &[i32]) -> Result<()> {
        let b: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.write_record(&[&b])
    }

    /// Reads the next record as raw bytes.
    ///
    /// # Errors
    /// `ValueError` at the end of the file or when the record markers disagree.
    pub fn read_bytes(&mut self) -> Result<Vec<u8>> {
        let marker = |at: usize| -> Result<usize> {
            self.bytes
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
                .ok_or_else(|| value_error("End of file in the middle of a record"))
        };
        let n = marker(self.pos)?;
        let start = self.pos + 4;
        let data = self
            .bytes
            .get(start..start + n)
            .ok_or_else(|| value_error("End of file in the middle of a record"))?
            .to_vec();
        if marker(start + n)? != n {
            return Err(value_error(
                "Sizes do not agree in the header and footer for this record - check header dtype",
            ));
        }
        self.pos = start + n + 4;
        Ok(data)
    }

    /// Reads the next record as `f64` values.
    ///
    /// # Errors
    /// As [`FortranFile::read_bytes`]; `ValueError` if the length is not a multiple of 8.
    pub fn read_reals(&mut self) -> Result<Vec<f64>> {
        let b = self.read_bytes()?;
        let (chunks, rest) = b.as_chunks::<8>();
        if !rest.is_empty() {
            return Err(value_error("Size obtained does not match the dtype"));
        }
        Ok(chunks.iter().map(|c| f64::from_le_bytes(*c)).collect())
    }

    /// Reads the next record as `i32` values.
    ///
    /// # Errors
    /// As [`FortranFile::read_bytes`]; `ValueError` if the length is not a multiple of 4.
    pub fn read_ints(&mut self) -> Result<Vec<i32>> {
        let b = self.read_bytes()?;
        let (chunks, rest) = b.as_chunks::<4>();
        if !rest.is_empty() {
            return Err(value_error("Size obtained does not match the dtype"));
        }
        Ok(chunks.iter().map(|c| i32::from_le_bytes(*c)).collect())
    }
}

/// `printf("%.16E")`: Rust's exponent without sign padding is rewritten to `E+00` form.
fn exp16(v: f64) -> String {
    let s = format!("{v:.16E}");
    match s.split_once('E') {
        Some((m, e)) => {
            let (sign, digits) = e.strip_prefix('-').map_or(("+", e), |d| ("-", d));
            format!("{m}E{sign}{digits:0>2}")
        }
        None => s,
    }
}

/// `scipy.io.hb_write(path, m)`: a real unsymmetric (`RUA`) Harwell-Boeing text with SciPy's default title and key.
#[must_use]
pub fn hb_write(m: &CscMatrix) -> String {
    let nnz = m.data.len();
    let ptr_w = (nnz + 1).to_string().len() + 1;
    let idx_w = m.nrows.to_string().len() + 1;
    let (ptr_per, idx_per, val_per) = (80 / ptr_w, 80 / idx_w, 3);
    let ptrcrd = (m.ncols + 1).div_ceil(ptr_per);
    let indcrd = nnz.div_ceil(idx_per);
    let valcrd = nnz.div_ceil(val_per);
    let mut out = format!("{:<72}{:<8}\n", "Default title", "0");
    out.push_str(&format!(
        "{:14}{ptrcrd:14}{indcrd:14}{valcrd:14}\n",
        ptrcrd + indcrd + valcrd
    ));
    out.push_str(&format!(
        "{:<14}{:14}{:14}{nnz:14}{:14}\n",
        "RUA", m.nrows, m.ncols, 0
    ));
    out.push_str(&format!(
        "{:<16}{:<16}{:<20}\n",
        format!("({ptr_per}I{ptr_w})"),
        format!("({idx_per}I{idx_w})"),
        "(3E25.16)"
    ));
    let ints = |values: Vec<usize>, w: usize, per: usize, out: &mut String| {
        for chunk in values.chunks(per) {
            for v in chunk {
                out.push_str(&format!("{v:w$}"));
            }
            out.push('\n');
        }
    };
    ints(
        m.indptr.iter().map(|&p| p + 1).collect(),
        ptr_w,
        ptr_per,
        &mut out,
    );
    ints(
        m.indices.iter().map(|&i| i + 1).collect(),
        idx_w,
        idx_per,
        &mut out,
    );
    for chunk in m.data.chunks(val_per) {
        for v in chunk {
            out.push_str(&format!("{:>24}", exp16(*v)));
        }
        out.push('\n');
    }
    out
}
