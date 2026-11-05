//! `scipy.io.readsav`: IDL `.sav` files, following `scipy/io/_idl.py` record by record.

use std::collections::HashMap;
use std::rc::Rc;

use num_rs::deflate::inflate;

use crate::{ErrorKind, NumError, Result};

fn err(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A value read from an IDL save file.
#[derive(Clone, Debug, PartialEq)]
pub enum IdlValue {
    /// A NULL pointer or an unresolved heap reference.
    Null,
    /// `BYTE`.
    Byte(u8),
    /// `INT`.
    Int16(i16),
    /// `LONG`.
    Int32(i32),
    /// `LONG64`.
    Int64(i64),
    /// `UINT`.
    UInt16(u16),
    /// `ULONG`.
    UInt32(u32),
    /// `ULONG64`.
    UInt64(u64),
    /// `FLOAT`.
    Float32(f32),
    /// `DOUBLE`.
    Float64(f64),
    /// `COMPLEX`.
    Complex64(f32, f32),
    /// `DCOMPLEX`.
    Complex128(f64, f64),
    /// An empty `STRING` (SciPy returns a Python `str`).
    EmptyString,
    /// A non-empty `STRING` (SciPy returns `bytes`).
    Bytes(Vec<u8>),
    /// A pointer (`object` pointers included) that was not resolved, as `index`.
    Pointer(i32),
    /// An array, in NumPy (C) order.
    Array {
        /// The shape.
        shape: Vec<usize>,
        /// The elements, row-major.
        data: Vec<IdlValue>,
    },
    /// An array of structures (`numpy.recarray`).
    Struct {
        /// The shape of the array of records.
        shape: Vec<usize>,
        /// The tag names as stored.
        names: Vec<String>,
        /// The records, row-major, each holding one value per tag.
        records: Vec<Vec<IdlValue>>,
    },
}

#[derive(Clone, Debug, Default)]
struct ArrayDesc {
    nbytes: usize,
    nelements: usize,
    ndims: usize,
    dims: Vec<usize>,
}

#[derive(Clone, Debug)]
struct Tag {
    typecode: i32,
    array: bool,
    structure: bool,
    name: String,
}

#[derive(Clone, Debug, Default)]
struct StructDesc {
    tagtable: Vec<Tag>,
    arrtable: HashMap<String, ArrayDesc>,
    structtable: HashMap<String, Rc<StructDesc>>,
}

struct Reader {
    buf: Vec<u8>,
    pos: usize,
    structs: HashMap<String, Rc<StructDesc>>,
}

impl Reader {
    fn take(&mut self, n: usize) -> Result<&[u8]> {
        if self.pos + n > self.buf.len() {
            return Err(err("unexpected end of file"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn skip(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.buf.len());
    }

    fn align(&mut self) {
        if !self.pos.is_multiple_of(4) {
            self.pos += 4 - self.pos % 4;
        }
    }

    fn long(&mut self) -> Result<i32> {
        let b = self.take(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u32(&mut self) -> Result<u32> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self) -> Result<String> {
        let len = self.long()?;
        if len > 0 {
            let bytes = self
                .take(len as usize)?
                .iter()
                .map(|&b| b as char)
                .collect();
            self.align();
            Ok(bytes)
        } else {
            Ok(String::new())
        }
    }

    fn string_data(&mut self) -> Result<IdlValue> {
        let len = self.long()?;
        if len > 0 {
            let len = self.long()?;
            let bytes = self.take(len.max(0) as usize)?.to_vec();
            self.align();
            Ok(IdlValue::Bytes(bytes))
        } else {
            Ok(IdlValue::EmptyString)
        }
    }

    fn data(&mut self, typecode: i32) -> Result<IdlValue> {
        Ok(match typecode {
            1 => {
                if self.long()? != 1 {
                    return Err(err("Error occurred while reading byte variable"));
                }
                IdlValue::Byte(self.take(4)?[0])
            }
            2 => {
                let b = self.take(4)?;
                IdlValue::Int16(i16::from_be_bytes([b[2], b[3]]))
            }
            3 => IdlValue::Int32(self.long()?),
            4 => IdlValue::Float32(f32::from_bits(self.u32()?)),
            5 => IdlValue::Float64(self.f64()?),
            6 => {
                let (re, im) = (f32::from_bits(self.u32()?), f32::from_bits(self.u32()?));
                IdlValue::Complex64(re, im)
            }
            7 => self.string_data()?,
            8 => return Err(err("Should not be here - please report this")),
            9 => {
                let (re, im) = (self.f64()?, self.f64()?);
                IdlValue::Complex128(re, im)
            }
            10 | 11 => IdlValue::Pointer(self.long()?),
            12 => {
                let b = self.take(4)?;
                IdlValue::UInt16(u16::from_be_bytes([b[2], b[3]]))
            }
            13 => IdlValue::UInt32(self.u32()?),
            14 => IdlValue::Int64(self.i64()?),
            15 => IdlValue::UInt64(self.i64()? as u64),
            _ => {
                return Err(err(format!(
                    "Unknown IDL type: {typecode} - please report this"
                )));
            }
        })
    }

    fn i64(&mut self) -> Result<i64> {
        let b = self.take(8)?;
        Ok(i64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.i64()? as u64))
    }

    fn arraydesc(&mut self) -> Result<ArrayDesc> {
        let start = self.long()?;
        let mut d = ArrayDesc::default();
        match start {
            8 => {
                self.skip(4);
                d.nbytes = self.long()?.max(0) as usize;
                d.nelements = self.long()?.max(0) as usize;
                d.ndims = self.long()?.max(0) as usize;
                self.skip(8);
                let nmax = self.long()?.max(0) as usize;
                for _ in 0..nmax {
                    d.dims.push(self.long()?.max(0) as usize);
                }
            }
            18 => {
                self.skip(8);
                d.nbytes = self.i64()? as usize;
                d.nelements = self.i64()? as usize;
                d.ndims = self.long()?.max(0) as usize;
                self.skip(8);
                for _ in 0..8 {
                    if self.long()? != 0 {
                        return Err(err("Expected a zero in ARRAY_DESC"));
                    }
                    d.dims.push(self.long()?.max(0) as usize);
                }
            }
            other => return Err(err(format!("Unknown ARRSTART: {other}"))),
        }
        Ok(d)
    }

    fn tagdesc(&mut self) -> Result<Tag> {
        let offset = self.long()?;
        if offset == -1 {
            self.skip(8);
        }
        let typecode = self.long()?;
        let flags = self.long()?;
        Ok(Tag {
            typecode,
            array: flags & 4 == 4,
            structure: flags & 32 == 32,
            name: String::new(),
        })
    }

    fn structdesc(&mut self) -> Result<Rc<StructDesc>> {
        if self.long()? != 9 {
            return Err(err("STRUCTSTART should be 9"));
        }
        let name = self.string()?;
        let predef = self.long()?;
        let ntags = self.long()?.max(0) as usize;
        let _nbytes = self.long()?;
        if predef & 1 == 0 {
            let mut tagtable = Vec::with_capacity(ntags);
            for _ in 0..ntags {
                tagtable.push(self.tagdesc()?);
            }
            for tag in &mut tagtable {
                tag.name = self.string()?;
            }
            let mut desc = StructDesc::default();
            for tag in &tagtable {
                if tag.array {
                    desc.arrtable.insert(tag.name.clone(), self.arraydesc()?);
                }
            }
            for tag in &tagtable {
                if tag.structure {
                    desc.structtable
                        .insert(tag.name.clone(), self.structdesc()?);
                }
            }
            if predef & 6 != 0 {
                let _classname = self.string()?;
                let nsup = self.long()?.max(0) as usize;
                for _ in 0..nsup {
                    self.string()?;
                }
                for _ in 0..nsup {
                    self.structdesc()?;
                }
            }
            desc.tagtable = tagtable;
            let rc = Rc::new(desc);
            self.structs.insert(name, Rc::clone(&rc));
            Ok(rc)
        } else {
            self.structs
                .get(&name)
                .cloned()
                .ok_or_else(|| err("PREDEF=1 but can't find definition"))
        }
    }

    fn reshape(shape_desc: &ArrayDesc) -> Vec<usize> {
        if shape_desc.ndims > 1 {
            let mut dims: Vec<usize> =
                shape_desc.dims[..shape_desc.ndims.min(shape_desc.dims.len())].to_vec();
            dims.reverse();
            dims
        } else {
            vec![shape_desc.nelements]
        }
    }

    fn array(&mut self, typecode: i32, desc: &ArrayDesc) -> Result<IdlValue> {
        let mut data = Vec::with_capacity(desc.nelements);
        match typecode {
            1 | 3 | 4 | 5 | 6 | 9 | 13 | 14 | 15 => {
                if typecode == 1 {
                    let _nbytes = self.long()?;
                }
                let raw = self.take(desc.nbytes)?.to_vec();
                let size = match typecode {
                    1 => 1,
                    3 | 4 | 13 => 4,
                    5 | 6 | 14 | 15 => 8,
                    _ => 16,
                };
                for chunk in raw.chunks_exact(size) {
                    data.push(match typecode {
                        1 => IdlValue::Byte(chunk[0]),
                        3 => IdlValue::Int32(i32::from_be_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3],
                        ])),
                        4 => IdlValue::Float32(f32::from_be_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3],
                        ])),
                        5 => IdlValue::Float64(f64::from_be_bytes(
                            chunk.try_into().map_err(|_| err("bad chunk"))?,
                        )),
                        6 => IdlValue::Complex64(
                            f32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
                            f32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
                        ),
                        9 => IdlValue::Complex128(
                            f64::from_be_bytes(
                                chunk[..8].try_into().map_err(|_| err("bad chunk"))?,
                            ),
                            f64::from_be_bytes(
                                chunk[8..].try_into().map_err(|_| err("bad chunk"))?,
                            ),
                        ),
                        13 => IdlValue::UInt32(u32::from_be_bytes([
                            chunk[0], chunk[1], chunk[2], chunk[3],
                        ])),
                        14 => IdlValue::Int64(i64::from_be_bytes(
                            chunk.try_into().map_err(|_| err("bad chunk"))?,
                        )),
                        _ => IdlValue::UInt64(u64::from_be_bytes(
                            chunk.try_into().map_err(|_| err("bad chunk"))?,
                        )),
                    });
                }
            }
            2 | 12 => {
                let raw = self.take(desc.nbytes * 2)?.to_vec();
                for chunk in raw.as_chunks::<4>().0 {
                    let v = [chunk[2], chunk[3]];
                    data.push(if typecode == 2 {
                        IdlValue::Int16(i16::from_be_bytes(v))
                    } else {
                        IdlValue::UInt16(u16::from_be_bytes(v))
                    });
                }
            }
            _ => {
                for _ in 0..desc.nelements {
                    data.push(self.data(typecode)?);
                }
            }
        }
        self.align();
        Ok(IdlValue::Array {
            shape: Self::reshape(desc),
            data,
        })
    }

    fn structure(&mut self, adesc: &ArrayDesc, sdesc: &StructDesc) -> Result<IdlValue> {
        for col in &sdesc.tagtable {
            if !(col.structure || col.array || (1..=15).contains(&col.typecode)) {
                return Err(err(format!(
                    "Variable type {} not implemented",
                    col.typecode
                )));
            }
        }
        let mut records = Vec::with_capacity(adesc.nelements);
        for _ in 0..adesc.nelements {
            let mut rec = Vec::with_capacity(sdesc.tagtable.len());
            for col in &sdesc.tagtable {
                rec.push(if col.structure {
                    let a = sdesc
                        .arrtable
                        .get(&col.name)
                        .ok_or_else(|| err("missing array descriptor"))?;
                    let s = sdesc
                        .structtable
                        .get(&col.name)
                        .ok_or_else(|| err("missing structure descriptor"))?;
                    self.structure(a, s)?
                } else if col.array {
                    let a = sdesc
                        .arrtable
                        .get(&col.name)
                        .ok_or_else(|| err("missing array descriptor"))?;
                    self.array(col.typecode, a)?
                } else {
                    self.data(col.typecode)?
                });
            }
            records.push(rec);
        }
        Ok(IdlValue::Struct {
            shape: Self::reshape(adesc),
            names: sdesc.tagtable.iter().map(|t| t.name.clone()).collect(),
            records,
        })
    }
}

enum Record {
    Variable(String, IdlValue),
    Heap(i32, IdlValue),
    Other,
    End,
}

fn read_record(f: &mut Reader) -> Result<Record> {
    let rectype = f.long()?;
    let nextrec = u64::from(f.u32()?) + (u64::from(f.u32()?) << 32);
    f.skip(4);
    let out = match rectype {
        2 | 16 => {
            let (name, heap_index) = if rectype == 2 {
                (f.string()?, 0)
            } else {
                let idx = f.long()?;
                f.skip(4);
                (String::new(), idx)
            };
            let typecode = f.long()?;
            let flags = f.long()?;
            if flags & 2 == 2 {
                return Err(err("System variables not implemented"));
            }
            let (array, structure) = (flags & 4 == 4, flags & 32 == 32);
            let (mut adesc, mut sdesc) = (None, None);
            if structure {
                adesc = Some(f.arraydesc()?);
                sdesc = Some(f.structdesc()?);
            } else if array {
                adesc = Some(f.arraydesc()?);
            }
            let data = if typecode == 0 {
                if nextrec as usize == f.pos {
                    IdlValue::Null
                } else {
                    return Err(err("Unexpected type code: 0"));
                }
            } else {
                if f.long()? != 7 {
                    return Err(err("VARSTART is not 7"));
                }
                if let (true, Some(a), Some(s)) = (structure, adesc.as_ref(), sdesc.as_ref()) {
                    f.structure(a, s)?
                } else if let (true, Some(a)) = (array, adesc.as_ref()) {
                    f.array(typecode, a)?
                } else {
                    f.data(typecode)?
                }
            };
            if rectype == 2 {
                Record::Variable(name, data)
            } else {
                Record::Heap(heap_index, data)
            }
        }
        0 | 1 | 12 | 17 => {
            return Err(err(format!("record['rectype']={rectype} not implemented")));
        }
        10 | 14 | 13 | 19 | 20 | 15 | 3 => Record::Other,
        6 => Record::End,
        other => return Err(err(format!("Unknown RECTYPE: {other}"))),
    };
    f.pos = nextrec as usize;
    Ok(out)
}

fn zlib_inflate(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() < 6 {
        return Err(err("compressed record is too short"));
    }
    inflate(&data[2..])
}

fn decompress(bytes: &[u8]) -> Result<Vec<u8>> {
    let mut out = b"SR\x00\x04".to_vec();
    let mut pos = 4;
    let rd = |p: usize, n: usize| -> Result<&[u8]> {
        bytes
            .get(p..p + n)
            .ok_or_else(|| err("unexpected end of file"))
    };
    loop {
        let rectype = rd(pos, 4)?.to_vec();
        out.extend(&rectype);
        let nextrec = u64::from(u32::from_be_bytes(
            rd(pos + 4, 4)?.try_into().map_err(|_| err("bad"))?,
        )) + (u64::from(u32::from_be_bytes(
            rd(pos + 8, 4)?.try_into().map_err(|_| err("bad"))?,
        )) << 32);
        let unknown = rd(pos + 12, 4)?.to_vec();
        pos += 16;
        if i32::from_be_bytes(rectype.clone().try_into().map_err(|_| err("bad"))?) == 6 {
            out.extend((nextrec as u32).to_be_bytes());
            out.extend(((nextrec >> 32) as u32).to_be_bytes());
            out.extend(&unknown);
            break;
        }
        let len = (nextrec as usize)
            .checked_sub(pos)
            .ok_or_else(|| err("bad record length"))?;
        let rec = zlib_inflate(rd(pos, len)?)?;
        pos += len;
        let new_next = (out.len() + rec.len() + 12) as u64;
        out.extend((new_next as u32).to_be_bytes());
        out.extend(((new_next >> 32) as u32).to_be_bytes());
        out.extend(&unknown);
        out.extend(rec);
    }
    Ok(out)
}

fn replace_heap(value: &mut IdlValue, heap: &HashMap<i32, IdlValue>) {
    let mut guard = 0;
    while let IdlValue::Pointer(index) = *value {
        *value = if index == 0 {
            IdlValue::Null
        } else {
            heap.get(&index).cloned().unwrap_or(IdlValue::Null)
        };
        guard += 1;
        if guard > 1000 {
            *value = IdlValue::Null;
        }
    }
    match value {
        IdlValue::Array { data, .. } => data.iter_mut().for_each(|v| replace_heap(v, heap)),
        IdlValue::Struct { records, .. } => records
            .iter_mut()
            .flatten()
            .for_each(|v| replace_heap(v, heap)),
        _ => {}
    }
}

/// `scipy.io.readsav(file)`: the variables of an IDL save file (compressed ones included), with the names in
/// lower case, in file order. Pointers are replaced by the heap values they refer to, as SciPy does.
///
/// # Errors
/// `ValueError` for a file that is not an IDL save file, or for records SciPy does not support.
pub fn readsav(bytes: &[u8]) -> Result<Vec<(String, IdlValue)>> {
    if bytes.len() < 4 || &bytes[..2] != b"SR" {
        return Err(err("Invalid SIGNATURE"));
    }
    let buf = match &bytes[2..4] {
        [0, 4] => bytes.to_vec(),
        [0, 6] => decompress(bytes)?,
        _ => return Err(err("Invalid RECFMT")),
    };
    let mut f = Reader {
        buf,
        pos: 4,
        structs: HashMap::new(),
    };
    let mut records = Vec::new();
    loop {
        let r = read_record(&mut f)?;
        let end = matches!(r, Record::End);
        records.push(r);
        if end {
            break;
        }
    }
    let mut heap = HashMap::new();
    for r in &records {
        if let Record::Heap(i, v) = r {
            heap.insert(*i, v.clone());
        }
    }
    let mut variables: Vec<(String, IdlValue)> = Vec::new();
    for r in records {
        if let Record::Variable(name, mut value) = r {
            replace_heap(&mut value, &heap);
            let key = name.to_lowercase();
            if let Some(slot) = variables.iter_mut().find(|(k, _)| *k == key) {
                slot.1 = value;
            } else {
                variables.push((key, value));
            }
        }
    }
    Ok(variables)
}
