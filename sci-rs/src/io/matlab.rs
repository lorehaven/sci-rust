//! `scipy.io.matlab`: MATLAB level-5 MAT files held in memory (`loadmat`, `savemat`, `whosmat`, `matfile_version`,
//! `varmats_from_mat`) with the value types `MatStruct` (`mat_struct`), `MatlabObject`, `MatlabFunction` and `MatlabOpaque`.
//!
//! Numeric arrays are held as `f64` (64-bit integers above 2^53 lose precision), column-major as in MATLAB. Sparse matrices and
//! version 7.3 (HDF5) files are not supported; version 4 files are only recognised by `matfile_version`.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use num_rs::deflate::{deflate, inflate};

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The element class of a numeric MATLAB array.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MatClass {
    /// `double`.
    Double,
    /// `single`.
    Single,
    /// `int8`.
    Int8,
    /// `uint8`.
    UInt8,
    /// `int16`.
    Int16,
    /// `uint16`.
    UInt16,
    /// `int32`.
    Int32,
    /// `uint32`.
    UInt32,
    /// `int64`.
    Int64,
    /// `uint64`.
    UInt64,
    /// `logical`.
    Logical,
}

impl MatClass {
    /// MATLAB's name of the class.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Double => "double",
            Self::Single => "single",
            Self::Int8 => "int8",
            Self::UInt8 => "uint8",
            Self::Int16 => "int16",
            Self::UInt16 => "uint16",
            Self::Int32 => "int32",
            Self::UInt32 => "uint32",
            Self::Int64 => "int64",
            Self::UInt64 => "uint64",
            Self::Logical => "logical",
        }
    }

    /// The array-class code of the file format.
    fn code(self) -> u8 {
        match self {
            Self::Double => 6,
            Self::Single => 7,
            Self::Int8 => 8,
            Self::UInt8 | Self::Logical => 9,
            Self::Int16 => 10,
            Self::UInt16 => 11,
            Self::Int32 => 12,
            Self::UInt32 => 13,
            Self::Int64 => 14,
            Self::UInt64 => 15,
        }
    }

    /// The data-type code the values are stored with.
    fn dtype(self) -> u32 {
        match self {
            Self::Double => 9,
            Self::Single => 7,
            Self::Int8 => 1,
            Self::UInt8 | Self::Logical => 2,
            Self::Int16 => 3,
            Self::UInt16 => 4,
            Self::Int32 => 5,
            Self::UInt32 => 6,
            Self::Int64 => 12,
            Self::UInt64 => 13,
        }
    }

    fn from_code(code: u8) -> Option<Self> {
        Some(match code {
            6 => Self::Double,
            7 => Self::Single,
            8 => Self::Int8,
            9 => Self::UInt8,
            10 => Self::Int16,
            11 => Self::UInt16,
            12 => Self::Int32,
            13 => Self::UInt32,
            14 => Self::Int64,
            15 => Self::UInt64,
            _ => return None,
        })
    }
}

/// A numeric MATLAB array (column-major).
#[derive(Clone, Debug, PartialEq)]
pub struct MatNumeric {
    /// The element class.
    pub class: MatClass,
    /// The dimensions.
    pub shape: Vec<usize>,
    /// The (real parts of the) values.
    pub real: Vec<f64>,
    /// The imaginary parts of a complex array.
    pub imag: Option<Vec<f64>>,
}

/// A MATLAB structure array (`scipy.io.matlab.mat_struct` for the 1x1 case).
#[derive(Clone, Debug, PartialEq)]
pub struct MatStruct {
    /// The dimensions (`[1, 1]` for a scalar structure).
    pub shape: Vec<usize>,
    /// The field names.
    pub fields: Vec<String>,
    /// `elements[k][f]` is field `f` of element `k` (column-major).
    pub elements: Vec<Vec<MatValue>>,
}

impl MatStruct {
    /// The field `name` of the first element.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&MatValue> {
        let f = self.fields.iter().position(|n| n == name)?;
        self.elements.first().map(|e| &e[f])
    }
}

/// A MATLAB object (`scipy.io.matlab.MatlabObject`): a structure tagged with its class name.
#[derive(Clone, Debug, PartialEq)]
pub struct MatlabObject {
    /// The name of the class.
    pub classname: String,
    /// The properties.
    pub fields: MatStruct,
}

/// A MATLAB function handle (`scipy.io.matlab.MatlabFunction`), kept as its raw payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatlabFunction {
    /// The raw element data.
    pub data: Vec<u8>,
}

/// An opaque MATLAB object (`scipy.io.matlab.MatlabOpaque`), kept as its raw payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MatlabOpaque {
    /// The raw element data.
    pub data: Vec<u8>,
}

/// A value stored in a MAT file.
#[derive(Clone, Debug, PartialEq)]
pub enum MatValue {
    /// A numeric or logical array.
    Numeric(MatNumeric),
    /// A character array: the characters in column-major order.
    Char {
        /// The dimensions.
        shape: Vec<usize>,
        /// The characters.
        text: String,
    },
    /// A cell array (column-major).
    Cell {
        /// The dimensions.
        shape: Vec<usize>,
        /// The cells.
        items: Vec<MatValue>,
    },
    /// A structure array.
    Struct(MatStruct),
    /// An object.
    Object(Box<MatlabObject>),
    /// A function handle.
    Function(MatlabFunction),
    /// An opaque object.
    Opaque(MatlabOpaque),
}

impl MatValue {
    /// A real `double` matrix from rows.
    ///
    /// # Errors
    /// `ValueError` for ragged rows.
    pub fn matrix(rows: &[Vec<f64>]) -> Result<Self> {
        let nc = rows.first().map_or(0, Vec::len);
        if rows.iter().any(|r| r.len() != nc) {
            return Err(value_error("ragged rows"));
        }
        let mut real = Vec::with_capacity(rows.len() * nc);
        for j in 0..nc {
            for r in rows {
                real.push(r[j]);
            }
        }
        Ok(Self::Numeric(MatNumeric {
            class: MatClass::Double,
            shape: vec![rows.len(), nc],
            real,
            imag: None,
        }))
    }

    /// A character row vector.
    #[must_use]
    pub fn string(text: &str) -> Self {
        Self::Char {
            shape: vec![usize::from(!text.is_empty()), text.chars().count()],
            text: text.to_string(),
        }
    }

    /// The dimensions.
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        match self {
            Self::Numeric(n) => n.shape.clone(),
            Self::Char { shape, .. } | Self::Cell { shape, .. } => shape.clone(),
            Self::Struct(s) => s.shape.clone(),
            Self::Object(_) | Self::Function(_) | Self::Opaque(_) => vec![1, 1],
        }
    }

    /// MATLAB's class name.
    #[must_use]
    pub fn class_name(&self) -> &'static str {
        match self {
            Self::Numeric(n) => n.class.name(),
            Self::Char { .. } => "char",
            Self::Cell { .. } => "cell",
            Self::Struct(_) => "struct",
            Self::Object(_) => "object",
            Self::Function(_) => "function",
            Self::Opaque(_) => "opaque",
        }
    }

    /// All the numbers in the value in file order: real parts then imaginary parts of numeric arrays, character codes, and the
    /// contents of cells and fields in turn.
    #[must_use]
    pub fn flatten(&self) -> Vec<f64> {
        let mut out = Vec::new();
        self.flatten_into(&mut out);
        out
    }

    fn flatten_into(&self, out: &mut Vec<f64>) {
        match self {
            Self::Numeric(n) => {
                out.extend(&n.real);
                if let Some(i) = &n.imag {
                    out.extend(i);
                }
            }
            Self::Char { text, .. } => out.extend(text.chars().map(|c| f64::from(u32::from(c)))),
            Self::Cell { items, .. } => items.iter().for_each(|v| v.flatten_into(out)),
            Self::Struct(s) => s
                .elements
                .iter()
                .flatten()
                .for_each(|v| v.flatten_into(out)),
            Self::Object(o) => o
                .fields
                .elements
                .iter()
                .flatten()
                .for_each(|v| v.flatten_into(out)),
            Self::Function(_) | Self::Opaque(_) => {}
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// reading

const MI_INT8: u32 = 1;
const MI_INT32: u32 = 5;
const MI_MATRIX: u32 = 14;
const MI_COMPRESSED: u32 = 15;

struct Tag {
    dtype: u32,
    len: usize,
    start: usize,
    next: usize,
}

struct Reader {
    le: bool,
}

impl Reader {
    fn u32_at(&self, b: &[u8], pos: usize) -> Result<u32> {
        let s: [u8; 4] = b
            .get(pos..pos + 4)
            .ok_or_else(|| value_error("unexpected end of MAT data"))?
            .try_into()
            .map_err(|_| value_error("unexpected end of MAT data"))?;
        Ok(if self.le {
            u32::from_le_bytes(s)
        } else {
            u32::from_be_bytes(s)
        })
    }

    fn tag(&self, b: &[u8], pos: usize) -> Result<Tag> {
        let w = self.u32_at(b, pos)?;
        let (dtype, len, start, next) = if w >> 16 != 0 {
            let len = (w >> 16) as usize;
            (w & 0xffff, len, pos + 4, pos + 8)
        } else {
            let len = self.u32_at(b, pos + 4)? as usize;
            let pad = if w == MI_COMPRESSED {
                0
            } else {
                (8 - len % 8) % 8
            };
            (w, len, pos + 8, pos + 8 + len + pad)
        };
        if start + len > b.len() {
            return Err(value_error("MAT element extends past the end of the data"));
        }
        Ok(Tag {
            dtype,
            len,
            start,
            next,
        })
    }

    fn numbers(&self, dtype: u32, raw: &[u8]) -> Result<Vec<f64>> {
        macro_rules! conv {
            ($t:ty, $n:expr) => {
                raw.chunks_exact($n)
                    .map(|c| {
                        let a: [u8; $n] = c.try_into().unwrap_or([0; $n]);
                        (if self.le {
                            <$t>::from_le_bytes(a)
                        } else {
                            <$t>::from_be_bytes(a)
                        }) as f64
                    })
                    .collect()
            };
        }
        Ok(match dtype {
            1 => conv!(i8, 1),
            2 => conv!(u8, 1),
            3 => conv!(i16, 2),
            4 => conv!(u16, 2),
            5 => conv!(i32, 4),
            6 => conv!(u32, 4),
            7 => conv!(f32, 4),
            9 => conv!(f64, 8),
            12 => conv!(i64, 8),
            13 => conv!(u64, 8),
            _ => return Err(value_error(format!("unsupported MAT data type {dtype}"))),
        })
    }

    fn element_numbers(&self, b: &[u8], pos: usize) -> Result<(Vec<f64>, usize)> {
        let t = self.tag(b, pos)?;
        Ok((self.numbers(t.dtype, &b[t.start..t.start + t.len])?, t.next))
    }

    fn text(&self, dtype: u32, raw: &[u8]) -> Result<String> {
        Ok(match dtype {
            1 | 2 | 16 => raw.iter().map(|&c| char::from(c)).collect::<String>(),
            4 | 17 => {
                let units: Vec<u16> = raw
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&a| {
                        if self.le {
                            u16::from_le_bytes(a)
                        } else {
                            u16::from_be_bytes(a)
                        }
                    })
                    .collect();
                String::from_utf16_lossy(&units)
            }
            _ => {
                return Err(value_error(format!(
                    "unsupported character data type {dtype}"
                )));
            }
        })
    }

    fn dims(&self, b: &[u8], pos: usize) -> Result<(Vec<usize>, usize)> {
        let (d, next) = self.element_numbers(b, pos)?;
        Ok((d.iter().map(|&v| v as usize).collect(), next))
    }

    /// Reads a matrix body (the bytes inside an `miMATRIX` element): returns the name and the value.
    fn matrix(&self, b: &[u8]) -> Result<(String, MatValue)> {
        let ft = self.tag(b, 0)?;
        let flags_word = self.u32_at(b, ft.start)?;
        let class = (flags_word & 0xff) as u8;
        let flags = (flags_word >> 8) & 0xff;
        let complex = flags & 0x08 != 0;
        let logical = flags & 0x02 != 0;
        let (shape, pos) = self.dims(b, ft.next)?;
        let nt = self.tag(b, pos)?;
        let name = if nt.dtype == MI_INT8 {
            b[nt.start..nt.start + nt.len]
                .iter()
                .map(|&c| char::from(c))
                .collect()
        } else {
            String::new()
        };
        let pos = nt.next;
        let count: usize = shape.iter().product();
        let value = match class {
            1 => {
                let mut items = Vec::with_capacity(count);
                let mut p = pos;
                for _ in 0..count {
                    let t = self.tag(b, p)?;
                    if t.dtype != MI_MATRIX {
                        return Err(value_error("cell content is not a matrix"));
                    }
                    items.push(self.matrix(&b[t.start..t.start + t.len])?.1);
                    p = t.next;
                }
                MatValue::Cell { shape, items }
            }
            2 | 3 => {
                let mut p = pos;
                let mut classname = String::new();
                if class == 3 {
                    let t = self.tag(b, p)?;
                    classname = b[t.start..t.start + t.len]
                        .iter()
                        .map(|&c| char::from(c))
                        .collect();
                    p = t.next;
                }
                let st = self.struct_body(b, p, shape, count)?;
                if class == 3 {
                    MatValue::Object(Box::new(MatlabObject {
                        classname,
                        fields: st,
                    }))
                } else {
                    MatValue::Struct(st)
                }
            }
            4 => {
                let t = self.tag(b, pos)?;
                MatValue::Char {
                    shape,
                    text: self.text(t.dtype, &b[t.start..t.start + t.len])?,
                }
            }
            5 => return Err(value_error("sparse MAT arrays are not supported")),
            16 => MatValue::Function(MatlabFunction {
                data: b[pos..].to_vec(),
            }),
            17 => MatValue::Opaque(MatlabOpaque {
                data: b[pos..].to_vec(),
            }),
            c => {
                let mut cls = MatClass::from_code(c)
                    .ok_or_else(|| value_error(format!("unsupported MAT array class {c}")))?;
                if logical {
                    cls = MatClass::Logical;
                }
                let (real, p) = self.element_numbers(b, pos)?;
                let imag = if complex {
                    Some(self.element_numbers(b, p)?.0)
                } else {
                    None
                };
                MatValue::Numeric(MatNumeric {
                    class: cls,
                    shape,
                    real,
                    imag,
                })
            }
        };
        Ok((name, value))
    }

    fn struct_body(
        &self,
        b: &[u8],
        pos: usize,
        shape: Vec<usize>,
        count: usize,
    ) -> Result<MatStruct> {
        let lt = self.tag(b, pos)?;
        let (lens, _) = self.element_numbers(b, pos)?;
        let width = lens.first().copied().unwrap_or(0.0) as usize;
        let nt = self.tag(b, lt.next)?;
        let raw = &b[nt.start..nt.start + nt.len];
        let fields: Vec<String> = if width == 0 {
            Vec::new()
        } else {
            raw.chunks_exact(width)
                .map(|c| {
                    c.iter()
                        .take_while(|&&x| x != 0)
                        .map(|&x| char::from(x))
                        .collect()
                })
                .collect()
        };
        let mut p = nt.next;
        let mut elements = Vec::with_capacity(count);
        for _ in 0..count {
            let mut row = Vec::with_capacity(fields.len());
            for _ in &fields {
                let t = self.tag(b, p)?;
                if t.dtype != MI_MATRIX {
                    return Err(value_error("structure field is not a matrix"));
                }
                row.push(self.matrix(&b[t.start..t.start + t.len])?.1);
                p = t.next;
            }
            elements.push(row);
        }
        Ok(MatStruct {
            shape,
            fields,
            elements,
        })
    }
}

/// Removes a zlib wrapper and inflates.
fn zlib_decompress(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 6 {
        return Err(value_error("compressed MAT element is too short"));
    }
    inflate(&data[2..])
}

fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x9c];
    out.extend(deflate(data));
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + u32::from(x)) % 65521;
        b = (b + a) % 65521;
    }
    out.extend(((b << 16) | a).to_be_bytes());
    out
}

fn header_reader(bytes: &[u8]) -> Result<Reader> {
    if bytes.len() < 128 {
        return Err(value_error("not a MAT-file: header too short"));
    }
    let le = match &bytes[126..128] {
        b"IM" => true,
        b"MI" => false,
        _ => return Err(value_error("not a level-5 MAT-file")),
    };
    Ok(Reader { le })
}

/// One top-level variable: its name, the raw bytes of its element in the file and the (decompressed) matrix body.
struct RawVar {
    name: String,
    raw: std::ops::Range<usize>,
    body: Vec<u8>,
}

fn raw_variables(bytes: &[u8]) -> Result<(Reader, Vec<RawVar>)> {
    let rd = header_reader(bytes)?;
    let mut pos = 128;
    let mut vars = Vec::new();
    while pos + 8 <= bytes.len() {
        let t = rd.tag(bytes, pos)?;
        let body = match t.dtype {
            MI_MATRIX => bytes[t.start..t.start + t.len].to_vec(),
            MI_COMPRESSED => {
                let inner = zlib_decompress(&bytes[t.start..t.start + t.len])?;
                let it = rd.tag(&inner, 0)?;
                if it.dtype != MI_MATRIX {
                    return Err(value_error("compressed element is not a matrix"));
                }
                inner[it.start..it.start + it.len].to_vec()
            }
            d => {
                return Err(value_error(format!(
                    "unexpected top-level element type {d}"
                )));
            }
        };
        // the name is the third sub-element
        let ft = rd.tag(&body, 0)?;
        let (_, p) = rd.dims(&body, ft.next)?;
        let nt = rd.tag(&body, p)?;
        let name = body[nt.start..nt.start + nt.len]
            .iter()
            .map(|&c| char::from(c))
            .collect();
        vars.push(RawVar {
            name,
            raw: pos..t.next,
            body,
        });
        pos = t.next;
    }
    Ok((rd, vars))
}

/// `scipy.io.loadmat(file_name, variable_names=...)` for level-5 files given as bytes (compressed variables are inflated).
/// Returns the variables in file order.
///
/// # Errors
/// `ValueError` for data that is not a level-5 MAT-file or holds unsupported arrays (sparse).
pub fn loadmat(bytes: &[u8], variable_names: Option<&[&str]>) -> Result<Vec<(String, MatValue)>> {
    let (rd, vars) = raw_variables(bytes)?;
    let mut out = Vec::new();
    for v in vars {
        if variable_names.is_some_and(|names| !names.contains(&v.name.as_str())) {
            continue;
        }
        let (name, value) = rd.matrix(&v.body)?;
        out.push((name, value));
    }
    Ok(out)
}

/// `scipy.io.whosmat(file_name)`: `(name, shape, class)` of every variable without reading its data. As in SciPy, the shape of
/// a character array drops its last dimension.
///
/// # Errors
/// As for [`loadmat`].
pub fn whosmat(bytes: &[u8]) -> Result<Vec<(String, Vec<usize>, String)>> {
    let (rd, vars) = raw_variables(bytes)?;
    vars.into_iter()
        .map(|v| {
            let ft = rd.tag(&v.body, 0)?;
            let class = (rd.u32_at(&v.body, ft.start)? & 0xff) as u8;
            let flags = (rd.u32_at(&v.body, ft.start)? >> 8) & 0xff;
            let (mut shape, _) = rd.dims(&v.body, ft.next)?;
            let name = match class {
                1 => "cell",
                2 => "struct",
                3 => "object",
                4 => {
                    shape.pop();
                    "char"
                }
                5 => "sparse",
                16 => "function",
                17 => "opaque",
                c if flags & 0x02 != 0 && c == 9 => "logical",
                c => MatClass::from_code(c).map_or("unknown", MatClass::name),
            };
            Ok((v.name, shape, name.to_string()))
        })
        .collect()
}

/// `scipy.io.matlab.matfile_version(file)`: `(major, minor)` as `(0, 0)` for version 4, `(1, 0)` for version 5 and `(2, 0)` for
/// version 7.3 (HDF5) files.
///
/// # Errors
/// `ValueError` for an empty input.
pub fn matfile_version(bytes: &[u8]) -> Result<(u32, u32)> {
    if bytes.is_empty() {
        return Err(value_error("mat file appears to be empty"));
    }
    if bytes.starts_with(b"\x89HDF\r\n\x1a\n")
        || (bytes.len() >= 520 && &bytes[512..520] == b"\x89HDF\r\n\x1a\n")
    {
        return Ok((2, 0));
    }
    if bytes.len() >= 128 {
        let le = &bytes[126..128] == b"IM";
        if le || &bytes[126..128] == b"MI" {
            let v = if le {
                u16::from_le_bytes([bytes[124], bytes[125]])
            } else {
                u16::from_be_bytes([bytes[124], bytes[125]])
            };
            if v == 0x0100 {
                return Ok((1, 0));
            }
        }
    }
    Ok((0, 0))
}

/// `scipy.io.matlab.varmats_from_mat(file)`: every variable as a stand-alone MAT-file image `(name, bytes)` (the original header
/// followed by the unread variable element).
///
/// # Errors
/// As for [`loadmat`].
pub fn varmats_from_mat(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>> {
    let (_, vars) = raw_variables(bytes)?;
    Ok(vars
        .into_iter()
        .map(|v| {
            let mut out = bytes[..128].to_vec();
            out.extend(&bytes[v.raw]);
            (v.name, out)
        })
        .collect())
}

// ---------------------------------------------------------------------------------------------------------------------
// writing

/// Writes one data element in the little-endian layout (small form for 1 to 4 bytes).
fn put_element(out: &mut Vec<u8>, dtype: u32, payload: &[u8]) {
    if (1..=4).contains(&payload.len()) {
        out.extend((dtype | ((payload.len() as u32) << 16)).to_le_bytes());
        out.extend(payload);
        out.extend(std::iter::repeat_n(0u8, 4 - payload.len()));
    } else {
        out.extend(dtype.to_le_bytes());
        out.extend((payload.len() as u32).to_le_bytes());
        out.extend(payload);
        out.extend(std::iter::repeat_n(0u8, (8 - payload.len() % 8) % 8));
    }
}

fn encode(class: MatClass, values: &[f64]) -> Vec<u8> {
    let mut out = Vec::new();
    for &v in values {
        match class {
            MatClass::Double => out.extend(v.to_le_bytes()),
            MatClass::Single => out.extend((v as f32).to_le_bytes()),
            MatClass::Int8 => out.extend((v as i8).to_le_bytes()),
            MatClass::UInt8 | MatClass::Logical => out.extend((v as u8).to_le_bytes()),
            MatClass::Int16 => out.extend((v as i16).to_le_bytes()),
            MatClass::UInt16 => out.extend((v as u16).to_le_bytes()),
            MatClass::Int32 => out.extend((v as i32).to_le_bytes()),
            MatClass::UInt32 => out.extend((v as u32).to_le_bytes()),
            MatClass::Int64 => out.extend((v as i64).to_le_bytes()),
            MatClass::UInt64 => out.extend((v as u64).to_le_bytes()),
        }
    }
    out
}

fn array_header(out: &mut Vec<u8>, class: u8, flags: u8, shape: &[usize], name: &str) {
    let mut f = Vec::new();
    f.extend((u32::from(class) | (u32::from(flags) << 8)).to_le_bytes());
    f.extend(0u32.to_le_bytes());
    out.extend(MI_MATRIX_FLAGS.to_le_bytes());
    out.extend(8u32.to_le_bytes());
    out.extend(f);
    let dims: Vec<u8> = shape
        .iter()
        .flat_map(|&d| (d as i32).to_le_bytes())
        .collect();
    put_element(out, MI_INT32, &dims);
    put_element(out, MI_INT8, name.as_bytes());
}

const MI_MATRIX_FLAGS: u32 = 6;

/// The body of a matrix element (without its outer tag).
fn matrix_body(name: &str, v: &MatValue) -> Result<Vec<u8>> {
    let mut b = Vec::new();
    match v {
        MatValue::Numeric(n) => {
            let count: usize = n.shape.iter().product();
            if n.real.len() != count || n.imag.as_ref().is_some_and(|i| i.len() != count) {
                return Err(value_error("array data does not match its shape"));
            }
            let mut flags = 0u8;
            if n.imag.is_some() {
                flags |= 0x08;
            }
            if n.class == MatClass::Logical {
                flags |= 0x02;
            }
            array_header(&mut b, n.class.code(), flags, &n.shape, name);
            put_element(&mut b, n.class.dtype(), &encode(n.class, &n.real));
            if let Some(i) = &n.imag {
                put_element(&mut b, n.class.dtype(), &encode(n.class, i));
            }
        }
        MatValue::Char { shape, text } => {
            array_header(&mut b, 4, 0, shape, name);
            put_element(&mut b, 16, text.as_bytes());
        }
        MatValue::Cell { shape, items } => {
            if items.len() != shape.iter().product::<usize>() {
                return Err(value_error("cell contents do not match the shape"));
            }
            array_header(&mut b, 1, 0, shape, name);
            for it in items {
                b.extend(matrix_element("", it)?);
            }
        }
        MatValue::Struct(s) => {
            array_header(&mut b, 2, 0, &s.shape, name);
            struct_body(&mut b, s)?;
        }
        MatValue::Object(o) => {
            array_header(&mut b, 3, 0, &o.fields.shape, name);
            put_element(&mut b, MI_INT8, o.classname.as_bytes());
            struct_body(&mut b, &o.fields)?;
        }
        MatValue::Function(_) | MatValue::Opaque(_) => {
            return Err(value_error(
                "function handles and opaque objects cannot be written",
            ));
        }
    }
    Ok(b)
}

fn struct_body(b: &mut Vec<u8>, s: &MatStruct) -> Result<()> {
    if s.elements.len() != s.shape.iter().product::<usize>()
        || s.elements.iter().any(|e| e.len() != s.fields.len())
    {
        return Err(value_error("structure contents do not match its shape"));
    }
    let width = s.fields.iter().map(String::len).max().unwrap_or(0) + 1;
    put_element(b, MI_INT32, &(width as i32).to_le_bytes());
    let mut names = Vec::new();
    for f in &s.fields {
        let mut raw = f.as_bytes().to_vec();
        raw.resize(width, 0);
        names.extend(raw);
    }
    put_element(b, MI_INT8, &names);
    for e in &s.elements {
        for v in e {
            b.extend(matrix_element("", v)?);
        }
    }
    Ok(())
}

fn matrix_element(name: &str, v: &MatValue) -> Result<Vec<u8>> {
    let body = matrix_body(name, v)?;
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend(MI_MATRIX.to_le_bytes());
    out.extend((body.len() as u32).to_le_bytes());
    out.extend(body);
    Ok(out)
}

/// `scipy.io.savemat(file_name, mdict, do_compression=...)`: the bytes of a little-endian level-5 MAT-file holding `vars`.
///
/// # Errors
/// `ValueError` for inconsistent shapes or values that cannot be written (function handles, opaque objects).
pub fn savemat(vars: &[(&str, &MatValue)], do_compression: bool) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let text = b"MATLAB 5.0 MAT-file, written by sci-rs";
    out.extend(text);
    out.resize(116, b' ');
    out.extend([0u8; 8]);
    out.extend(0x0100u16.to_le_bytes());
    out.extend(b"IM");
    for (name, v) in vars {
        let el = matrix_element(name, v)?;
        if do_compression {
            let z = zlib_compress(&el);
            out.extend(MI_COMPRESSED.to_le_bytes());
            out.extend((z.len() as u32).to_le_bytes());
            out.extend(z);
        } else {
            out.extend(el);
        }
    }
    Ok(out)
}
