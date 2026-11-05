//! `scipy.io.netcdf_file` and `netcdf_variable`: NetCDF classic (versions 1 and 2) files held in memory.
//!
//! Values are held as `f64` whatever their NetCDF type; character data is held as byte codes.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The element types of NetCDF classic files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcType {
    /// `'b'`: 8-bit integers.
    Byte,
    /// `'c'`: characters.
    Char,
    /// `'h'`: 16-bit integers.
    Short,
    /// `'i'`: 32-bit integers.
    Int,
    /// `'f'`: 32-bit floats.
    Float,
    /// `'d'`: 64-bit floats.
    Double,
}

impl NcType {
    fn code(self) -> u32 {
        match self {
            Self::Byte => 1,
            Self::Char => 2,
            Self::Short => 3,
            Self::Int => 4,
            Self::Float => 5,
            Self::Double => 6,
        }
    }

    fn from_code(code: u32) -> Result<Self> {
        Ok(match code {
            1 => Self::Byte,
            2 => Self::Char,
            3 => Self::Short,
            4 => Self::Int,
            5 => Self::Float,
            6 => Self::Double,
            _ => return Err(value_error(format!("unknown NetCDF type {code}"))),
        })
    }

    /// The size of one element in bytes.
    #[must_use]
    pub fn size(self) -> usize {
        match self {
            Self::Byte | Self::Char => 1,
            Self::Short => 2,
            Self::Int | Self::Float => 4,
            Self::Double => 8,
        }
    }

    /// The typecode SciPy reports (`'b'`, `'c'`, `'h'`, `'i'`, `'f'`, `'d'`).
    #[must_use]
    pub fn typecode(self) -> char {
        match self {
            Self::Byte => 'b',
            Self::Char => 'c',
            Self::Short => 'h',
            Self::Int => 'i',
            Self::Float => 'f',
            Self::Double => 'd',
        }
    }

    /// The default fill value, encoded; SciPy pads variables with it.
    fn fill(self) -> Vec<u8> {
        match self {
            Self::Byte => vec![0x81],
            Self::Char => vec![0x00],
            Self::Short => vec![0x80, 0x01],
            Self::Int => vec![0x80, 0x00, 0x00, 0x01],
            Self::Float => vec![0x7c, 0xf0, 0x00, 0x00],
            Self::Double => vec![0x47, 0x9e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00],
        }
    }

    /// `pad` bytes of padding: as many whole fill values as fit.
    fn padding(self, pad: usize) -> Vec<u8> {
        let f = self.fill();
        f.repeat(pad / f.len())
    }

    fn encode(self, values: &[f64]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * self.size());
        for &v in values {
            match self {
                Self::Byte => out.extend((v as i8).to_be_bytes()),
                Self::Char => out.push(v as u8),
                Self::Short => out.extend((v as i16).to_be_bytes()),
                Self::Int => out.extend((v as i32).to_be_bytes()),
                Self::Float => out.extend((v as f32).to_be_bytes()),
                Self::Double => out.extend(v.to_be_bytes()),
            }
        }
        out
    }

    fn decode(self, raw: &[u8]) -> Vec<f64> {
        raw.chunks_exact(self.size())
            .map(|c| match self {
                Self::Byte => f64::from(i8::from_be_bytes([c[0]])),
                Self::Char => f64::from(c[0]),
                Self::Short => f64::from(i16::from_be_bytes([c[0], c[1]])),
                Self::Int => f64::from(i32::from_be_bytes([c[0], c[1], c[2], c[3]])),
                Self::Float => f64::from(f32::from_be_bytes([c[0], c[1], c[2], c[3]])),
                Self::Double => {
                    f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                }
            })
            .collect()
    }
}

/// An attribute value: text, or numbers of a given type.
#[derive(Clone, Debug, PartialEq)]
pub enum NcAttr {
    /// A character string.
    Text(String),
    /// Numbers of the given type.
    Numbers(NcType, Vec<f64>),
}

/// `scipy.io.netcdf_variable`: a variable of a NetCDF file.
#[derive(Clone, Debug, PartialEq)]
pub struct NetcdfVariable {
    /// The name.
    pub name: String,
    /// The element type.
    pub typ: NcType,
    /// The names of the dimensions.
    pub dimensions: Vec<String>,
    /// The shape (the number of records for the unlimited dimension).
    pub shape: Vec<usize>,
    /// The values, row by row.
    pub data: Vec<f64>,
    /// The attributes.
    pub attributes: Vec<(String, NcAttr)>,
    /// Whether the first dimension is the unlimited one.
    pub isrec: bool,
}

/// `scipy.io.netcdf_file`: a NetCDF classic file in memory.
#[derive(Clone, Debug, PartialEq)]
pub struct NetcdfFile {
    /// The dimensions in order; `None` is the unlimited (record) dimension.
    pub dimensions: Vec<(String, Option<usize>)>,
    /// The global attributes.
    pub attributes: Vec<(String, NcAttr)>,
    /// The variables in creation order.
    pub variables: Vec<NetcdfVariable>,
    /// The format version (1, or 2 for 64-bit offsets).
    pub version: u8,
}

fn pad4(n: usize) -> usize {
    (4 - n % 4) % 4
}

fn put_i32(out: &mut Vec<u8>, v: i32) {
    out.extend(v.to_be_bytes());
}

fn put_string(out: &mut Vec<u8>, s: &str) {
    put_i32(out, i32::try_from(s.len()).unwrap_or(i32::MAX));
    out.extend(s.as_bytes());
    out.extend(std::iter::repeat_n(0u8, pad4(s.len())));
}

fn put_attrs(out: &mut Vec<u8>, attrs: &[(String, NcAttr)]) {
    if attrs.is_empty() {
        out.extend([0u8; 8]);
        return;
    }
    put_i32(out, 12);
    put_i32(out, attrs.len() as i32);
    for (name, value) in attrs {
        put_string(out, name);
        let (typ, raw, count) = match value {
            NcAttr::Text(t) => (NcType::Char, t.as_bytes().to_vec(), t.len()),
            NcAttr::Numbers(t, v) => (*t, t.encode(v), v.len()),
        };
        put_i32(out, typ.code() as i32);
        put_i32(out, count as i32);
        out.extend(&raw);
        out.extend(std::iter::repeat_n(0u8, pad4(raw.len())));
    }
}

impl NetcdfFile {
    /// An empty file of format `version` (1 or 2).
    ///
    /// # Errors
    /// `ValueError` for another version.
    pub fn new(version: u8) -> Result<Self> {
        if version != 1 && version != 2 {
            return Err(value_error("version must be 1 or 2"));
        }
        Ok(Self {
            dimensions: Vec::new(),
            attributes: Vec::new(),
            variables: Vec::new(),
            version,
        })
    }

    /// `createDimension(name, length)`; `None` makes the unlimited dimension (only one, and it must be created first among the
    /// dimensions a record variable uses).
    ///
    /// # Errors
    /// `ValueError` for a second unlimited dimension.
    pub fn create_dimension(&mut self, name: &str, length: Option<usize>) -> Result<()> {
        if length.is_none() && self.dimensions.iter().any(|d| d.1.is_none()) {
            return Err(value_error(
                "netcdf_file does not support multiple unlimited dimensions",
            ));
        }
        self.dimensions.push((name.to_string(), length));
        Ok(())
    }

    /// `createVariable(name, type, dimensions)` followed by assigning `data` (row by row).
    ///
    /// # Errors
    /// `ValueError` for unknown dimensions, an unlimited dimension that is not first, or data of the wrong size.
    pub fn create_variable(
        &mut self,
        name: &str,
        typ: NcType,
        dimensions: &[&str],
        data: Vec<f64>,
    ) -> Result<()> {
        let mut shape = Vec::new();
        let mut isrec = false;
        for (k, d) in dimensions.iter().enumerate() {
            let Some((_, len)) = self.dimensions.iter().find(|(n, _)| n == d) else {
                return Err(value_error(format!("unknown dimension {d}")));
            };
            match len {
                Some(l) => shape.push(*l),
                None => {
                    if k != 0 {
                        return Err(value_error("Only first dimension may be unlimited!"));
                    }
                    isrec = true;
                    shape.push(0);
                }
            }
        }
        if isrec {
            let inner: usize = shape[1..].iter().product::<usize>().max(1);
            if !data.len().is_multiple_of(inner) {
                return Err(value_error("data does not fill whole records"));
            }
            shape[0] = data.len() / inner;
        } else if data.len() != shape.iter().product::<usize>() {
            return Err(value_error("data does not match the shape"));
        }
        self.variables.push(NetcdfVariable {
            name: name.to_string(),
            typ,
            dimensions: dimensions.iter().map(|s| (*s).to_string()).collect(),
            shape,
            data,
            attributes: Vec::new(),
            isrec,
        });
        Ok(())
    }

    /// The number of records: the largest first dimension of a record variable.
    fn numrecs(&self) -> usize {
        self.variables
            .iter()
            .filter(|v| v.isrec)
            .map(|v| v.shape[0])
            .max()
            .unwrap_or(0)
    }

    /// The file as bytes (what `flush` leaves in the stream).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        let recs = self.numrecs();
        let mut out = b"CDF".to_vec();
        out.push(self.version);
        put_i32(&mut out, recs as i32);
        if self.dimensions.is_empty() {
            out.extend([0u8; 8]);
        } else {
            put_i32(&mut out, 10);
            put_i32(&mut out, self.dimensions.len() as i32);
            for (n, l) in &self.dimensions {
                put_string(&mut out, n);
                put_i32(&mut out, l.unwrap_or(0) as i32);
            }
        }
        put_attrs(&mut out, &self.attributes);
        if self.variables.is_empty() {
            out.extend([0u8; 8]);
            return out;
        }
        put_i32(&mut out, 11);
        put_i32(&mut out, self.variables.len() as i32);
        // non-record variables first, by decreasing shape; record variables last
        let mut order: Vec<usize> = (0..self.variables.len()).collect();
        let key = |v: &NetcdfVariable| -> (bool, Vec<usize>) {
            (!v.isrec, if v.isrec { Vec::new() } else { v.shape.clone() })
        };
        order.sort_by(|&a, &b| key(&self.variables[b]).cmp(&key(&self.variables[a])));
        let rec_vars = self.variables.iter().filter(|v| v.isrec).count();
        let mut vsizes = vec![0usize; self.variables.len()];
        let mut begin_slots = vec![0usize; self.variables.len()];
        for &i in &order {
            let v = &self.variables[i];
            put_string(&mut out, &v.name);
            put_i32(&mut out, v.dimensions.len() as i32);
            for d in &v.dimensions {
                let id = self
                    .dimensions
                    .iter()
                    .position(|(n, _)| n == d)
                    .unwrap_or(0);
                put_i32(&mut out, id as i32);
            }
            put_attrs(&mut out, &v.attributes);
            put_i32(&mut out, v.typ.code() as i32);
            let vsize = if v.isrec {
                let per_rec: usize = v.shape[1..].iter().product::<usize>().max(1);
                let mut s = if v.shape[0] == 0 {
                    0
                } else {
                    per_rec * v.typ.size()
                };
                if rec_vars > 1 {
                    s += pad4(s);
                }
                s
            } else {
                let s = v.data.len() * v.typ.size();
                s + pad4(s)
            };
            vsizes[i] = vsize;
            put_i32(&mut out, vsize as i32);
            begin_slots[i] = out.len();
            out.extend(std::iter::repeat_n(
                0u8,
                if self.version == 1 { 4 } else { 8 },
            ));
        }
        let recsize: usize = self
            .variables
            .iter()
            .enumerate()
            .filter(|(_, v)| v.isrec)
            .map(|(i, _)| vsizes[i])
            .sum();
        let mut rec_base = 0usize;
        let mut rec_offset = 0usize;
        let mut first_rec = true;
        for &i in &order {
            let v = &self.variables[i];
            let begin = if v.isrec {
                if first_rec {
                    first_rec = false;
                    rec_base = out.len();
                }
                rec_base + rec_offset
            } else {
                out.len()
            };
            let slot = begin_slots[i];
            if self.version == 1 {
                out[slot..slot + 4].copy_from_slice(&(begin as i32).to_be_bytes());
            } else {
                out[slot..slot + 8].copy_from_slice(&(begin as i64).to_be_bytes());
            }
            let raw = v.typ.encode(&v.data);
            if !v.isrec {
                out.extend(&raw);
                out.extend(v.typ.padding(vsizes[i] - raw.len()));
            } else {
                let per_rec = raw.len() / v.shape[0].max(1);
                for r in 0..v.shape[0] {
                    let at = begin + r * recsize;
                    let end = at + vsizes[i];
                    if out.len() < end {
                        out.resize(end, 0);
                    }
                    out[at..at + per_rec].copy_from_slice(&raw[r * per_rec..(r + 1) * per_rec]);
                    let pad = v.typ.padding(vsizes[i] - per_rec);
                    out[at + per_rec..at + per_rec + pad.len()].copy_from_slice(&pad);
                }
                rec_offset += vsizes[i];
            }
        }
        out
    }

    /// `netcdf_file(file, 'r')`: parses a NetCDF classic file.
    ///
    /// # Errors
    /// `TypeError`-style `ValueError` if the data is not a NetCDF 3 file, or is truncated or malformed.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut p = Parser { b: bytes, pos: 0 };
        if p.take(3)? != b"CDF" {
            return Err(value_error("not a valid NetCDF 3 file"));
        }
        let version = p.take(1)?[0];
        if version != 1 && version != 2 {
            return Err(value_error("unsupported NetCDF version"));
        }
        let recs = p.int()? as usize;
        let mut f = Self::new(version)?;
        let header = p.int()?;
        let count = p.int()?;
        if header != 0 && header != 10 {
            return Err(value_error("Unexpected header."));
        }
        for _ in 0..count {
            let name = p.string()?;
            let len = p.int()? as usize;
            f.dimensions
                .push((name, if len == 0 { None } else { Some(len) }));
        }
        f.attributes = p.attrs()?;
        let header = p.int()?;
        let count = p.int()?;
        if header != 0 && header != 11 {
            return Err(value_error("Unexpected header."));
        }
        struct Meta {
            begin: usize,
            vsize: usize,
        }
        let mut metas = Vec::new();
        for _ in 0..count {
            let name = p.string()?;
            let ndims = p.int()? as usize;
            let mut dimensions = Vec::new();
            let mut shape = Vec::new();
            let mut isrec = false;
            for k in 0..ndims {
                let id = p.int()? as usize;
                let (dn, dl) = f
                    .dimensions
                    .get(id)
                    .ok_or_else(|| value_error("bad dimension id"))?;
                dimensions.push(dn.clone());
                match dl {
                    Some(l) => shape.push(*l),
                    None => {
                        isrec = k == 0;
                        shape.push(recs);
                    }
                }
            }
            let attributes = p.attrs()?;
            let typ = NcType::from_code(p.int()? as u32)?;
            let vsize = p.int()? as u32 as usize;
            let begin = if version == 1 {
                p.int()? as u32 as usize
            } else {
                p.int64()? as usize
            };
            f.variables.push(NetcdfVariable {
                name,
                typ,
                dimensions,
                shape,
                data: Vec::new(),
                attributes,
                isrec,
            });
            metas.push(Meta { begin, vsize });
        }
        let recsize: usize = f
            .variables
            .iter()
            .zip(&metas)
            .filter(|(v, _)| v.isrec)
            .map(|(_, m)| m.vsize)
            .sum();
        for (v, m) in f.variables.iter_mut().zip(&metas) {
            if !v.isrec {
                let n: usize = v.shape.iter().product();
                let raw = bytes
                    .get(m.begin..m.begin + n * v.typ.size())
                    .ok_or_else(|| value_error("truncated data"))?;
                v.data = v.typ.decode(raw);
            } else {
                let per_rec: usize = v.shape[1..].iter().product::<usize>().max(1) * v.typ.size();
                let mut raw = Vec::new();
                for r in 0..recs {
                    let at = m.begin + r * recsize;
                    raw.extend(
                        bytes
                            .get(at..at + per_rec)
                            .ok_or_else(|| value_error("truncated data"))?,
                    );
                }
                v.data = v.typ.decode(&raw);
            }
        }
        Ok(f)
    }
}

struct Parser<'a> {
    b: &'a [u8],
    pos: usize,
}

impl Parser<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        let s = self
            .b
            .get(self.pos..self.pos + n)
            .ok_or_else(|| value_error("unexpected end of NetCDF data"))?;
        self.pos += n;
        Ok(s)
    }

    fn int(&mut self) -> Result<i32> {
        let s = self.take(4)?;
        Ok(i32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn int64(&mut self) -> Result<i64> {
        let s = self.take(8)?;
        Ok(i64::from_be_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.int()? as usize;
        let s: String = self.take(n)?.iter().map(|&c| char::from(c)).collect();
        self.take(pad4(n))?;
        Ok(s)
    }

    fn attrs(&mut self) -> Result<Vec<(String, NcAttr)>> {
        let header = self.int()?;
        let count = self.int()?;
        if header != 0 && header != 12 {
            return Err(value_error("Unexpected header."));
        }
        let mut out = Vec::new();
        for _ in 0..count {
            let name = self.string()?;
            let typ = NcType::from_code(self.int()? as u32)?;
            let n = self.int()? as usize;
            let raw = self.take(n * typ.size())?.to_vec();
            self.take(pad4(raw.len()))?;
            let value = if typ == NcType::Char {
                let mut t: Vec<u8> = raw;
                while t.last() == Some(&0) {
                    t.pop();
                }
                NcAttr::Text(t.iter().map(|&c| char::from(c)).collect())
            } else {
                NcAttr::Numbers(typ, typ.decode(&raw))
            };
            out.push((name, value));
        }
        Ok(out)
    }
}
