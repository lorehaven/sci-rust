//! The `.npy` and `.npz` file formats: `save`, `load`, `savez`, and the byte forms of both.
//!
//! A `.npy` file holds one array: a magic string, a header with the dtype, the order and the shape, and the raw elements.
//! A `.npz` file is a ZIP archive (stored, not compressed) of `.npy` files, one per name. The files are the ones NumPy
//! writes (the stored ones byte for byte), and it reads both the stored and the DEFLATE-compressed members.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::dtype::{Bytes, HasDType};
use crate::error::{ErrorKind, NumError, Result};
use crate::ndarray::NdArray;

const MAGIC: &[u8] = b"\x93NUMPY";
const ALIGN: usize = 64;

fn os_error(e: &std::io::Error) -> NumError {
    NumError::new(ErrorKind::Os, e.to_string())
}

fn shape_text(shape: &[usize]) -> String {
    match shape {
        [one] => format!("({one},)"),
        many => format!(
            "({})",
            many.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The `.npy` file of an array, as bytes (`numpy.save` to a `BytesIO`).
#[must_use]
pub fn save_bytes<T: Bytes + HasDType + Clone>(a: &NdArray<T>) -> Vec<u8> {
    let descr = T::dtype().str();
    let fortran = a.is_f_contiguous() && !a.is_c_contiguous();
    let order = if fortran { "True" } else { "False" };
    let header = format!(
        "{{'descr': '{descr}', 'fortran_order': {order}, 'shape': {}, }}",
        shape_text(a.shape())
    );
    let (version, length_bytes) = if MAGIC.len() + 2 + 2 + header.len() + 1 > 65_535 + 10 {
        ((2_u8, 0_u8), 4)
    } else {
        ((1, 0), 2)
    };
    let total = MAGIC.len() + 2 + length_bytes + header.len() + 1;
    let pad = ALIGN - total % ALIGN;
    let hlen = header.len() + pad + 1;
    let mut out = Vec::with_capacity(total + pad + a.nbytes());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&[version.0, version.1]);
    if length_bytes == 2 {
        out.extend_from_slice(&u16::try_from(hlen).unwrap_or(u16::MAX).to_le_bytes());
    } else {
        out.extend_from_slice(&u32::try_from(hlen).unwrap_or(u32::MAX).to_le_bytes());
    }
    out.extend_from_slice(header.as_bytes());
    out.extend(std::iter::repeat_n(b' ', pad));
    out.push(b'\n');
    let items = if fortran {
        a.to_vec_memory_order()
    } else {
        a.to_vec()
    };
    for x in &items {
        x.write_bytes(&mut out);
    }
    out
}

/// `numpy.save(file, arr)`: writes the `.npy` file (a `.npy` extension is added when the name has none).
///
/// # Errors
/// `OSError` if the file cannot be written.
pub fn save<T: Bytes + HasDType + Clone>(file: impl AsRef<Path>, a: &NdArray<T>) -> Result<()> {
    let mut path = file.as_ref().to_path_buf();
    if path.extension().is_none_or(|e| e != "npy") {
        path.as_mut_os_string().push(".npy");
    }
    fs::write(path, save_bytes(a)).map_err(|e| os_error(&e))
}

struct Header {
    descr: String,
    fortran: bool,
    shape: Vec<usize>,
    data: usize,
}

fn parse_header(bytes: &[u8]) -> Result<Header> {
    let bad = |what: &str| NumError::value(what.to_string());
    if bytes.len() < 10 || &bytes[..6] != MAGIC {
        return Err(bad(
            "the file is not a NumPy .npy file (the magic string is missing)",
        ));
    }
    let (hlen, start) = match bytes[6] {
        1 => (usize::from(u16::from_le_bytes([bytes[8], bytes[9]])), 10),
        2 | 3 if bytes.len() >= 12 => (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        ),
        v => {
            return Err(bad(&format!(
                "we only support format version (1,0), (2,0) and (3,0), not ({v},{}).",
                bytes[7]
            )));
        }
    };
    let text = bytes
        .get(start..start + hlen)
        .ok_or_else(|| bad("EOF at 0 before reading the header"))?;
    let text: String = text.iter().map(|&c| char::from(c)).collect();
    let value_of = |key: &str| -> Result<&str> {
        let at = text
            .find(&format!("'{key}':"))
            .ok_or_else(|| bad(&format!("Header does not contain the key '{key}'")))?;
        Ok(text[at + key.len() + 3..].trim_start())
    };
    let descr = {
        let rest = value_of("descr")?;
        let quote = rest
            .chars()
            .next()
            .filter(|c| *c == '\'' || *c == '"')
            .ok_or_else(|| bad("descr is not a string"))?;
        let end = rest[1..]
            .find(quote)
            .ok_or_else(|| bad("descr is not terminated"))?;
        rest[1..=end].to_string()
    };
    let fortran = value_of("fortran_order")?.starts_with("True");
    let shape = {
        let rest = value_of("shape")?;
        let end = rest.find(')').ok_or_else(|| bad("shape is not a tuple"))?;
        let inner = rest
            .get(1..end)
            .ok_or_else(|| bad("shape is not a tuple"))?;
        inner
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.trim_end_matches('L')
                    .parse::<usize>()
                    .map_err(|_| bad("shape is not made of integers"))
            })
            .collect::<Result<Vec<_>>>()?
    };
    Ok(Header {
        descr,
        fortran,
        shape,
        data: start + hlen,
    })
}

/// The array in the bytes of a `.npy` file (`numpy.load` of a `BytesIO`).
///
/// # Errors
/// `ValueError` if the bytes are not a `.npy` file, hold another dtype than `T`, or are too short.
pub fn load_bytes<T: Bytes + HasDType + Clone>(bytes: &[u8]) -> Result<NdArray<T>> {
    let header = parse_header(bytes)?;
    let native = T::dtype().str();
    let swapped = header.descr != native;
    if swapped {
        let other = header
            .descr
            .strip_prefix(['<', '>'])
            .unwrap_or(&header.descr);
        let ours = native.strip_prefix(['<', '>', '|']).unwrap_or(&native);
        let order_differs = header.descr.starts_with(['<', '>'])
            && !header
                .descr
                .starts_with(native.chars().next().unwrap_or('<'));
        if other != ours || !order_differs {
            return Err(NumError::value(format!(
                "the file holds dtype '{}', not '{native}'",
                header.descr
            )));
        }
    }
    let size: usize = header.shape.iter().product();
    let data = bytes
        .get(header.data..header.data + size * T::SIZE)
        .ok_or_else(|| {
            NumError::value(format!(
                "cannot read {} bytes of array data: the file is too short",
                size * T::SIZE
            ))
        })?;
    let items: Vec<T> = data
        .chunks_exact(T::SIZE.max(1))
        .map(|chunk| {
            if swapped {
                let mut swapped = chunk.to_vec();
                for part in swapped.chunks_mut(T::PART) {
                    part.reverse();
                }
                T::read_bytes(&swapped)
            } else {
                T::read_bytes(chunk)
            }
        })
        .collect();
    let items = if T::SIZE == 0 { Vec::new() } else { items };
    if header.fortran {
        let reversed: Vec<usize> = header.shape.iter().rev().copied().collect();
        Ok(NdArray::from_vec(items, &reversed)?.transpose(None)?.copy())
    } else {
        NdArray::from_vec(items, &header.shape)
    }
}

/// `numpy.load(file)` of a `.npy` file.
///
/// # Errors
/// `OSError` if the file cannot be read, `ValueError` as for [`load_bytes`].
pub fn load<T: Bytes + HasDType + Clone>(file: impl AsRef<Path>) -> Result<NdArray<T>> {
    load_bytes(&fs::read(file).map_err(|e| os_error(&e))?)
}

// ---------------------------------------------------------------------------------------------------------------------
// .npz
// ---------------------------------------------------------------------------------------------------------------------

fn crc32(data: &[u8]) -> u32 {
    let mut table = [0_u32; 256];
    for (n, slot) in table.iter_mut().enumerate() {
        let mut c = n as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *slot = c;
    }
    !data.iter().fold(!0_u32, |crc, &b| {
        table[((crc ^ u32::from(b)) & 0xFF) as usize] ^ (crc >> 8)
    })
}

/// The arrays of a `.npz` file being put together (`numpy.savez(file, *args, **kwds)`).
#[derive(Debug, Default)]
pub struct Npz {
    files: Vec<(String, Vec<u8>)>,
    unnamed: usize,
}

impl Npz {
    /// An empty archive.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds an array under a name (`savez(file, name=array)`); a name used before is replaced.
    pub fn add<T: Bytes + HasDType + Clone>(&mut self, name: &str, a: &NdArray<T>) -> &mut Self {
        let file = format!("{name}.npy");
        let bytes = save_bytes(a);
        match self.files.iter_mut().find(|(n, _)| *n == file) {
            Some(slot) => slot.1 = bytes,
            None => self.files.push((file, bytes)),
        }
        self
    }

    /// Adds a member that is already a `.npy` file (for dtypes the typed API does not cover); a name used before is replaced.
    pub fn add_raw(&mut self, name: &str, npy: Vec<u8>) -> &mut Self {
        let file = format!("{name}.npy");
        match self.files.iter_mut().find(|(n, _)| *n == file) {
            Some(slot) => slot.1 = npy,
            None => self.files.push((file, npy)),
        }
        self
    }

    /// Adds an array under the next `arr_N` name (`savez(file, array)`).
    pub fn push<T: Bytes + HasDType + Clone>(&mut self, a: &NdArray<T>) -> &mut Self {
        let name = format!("arr_{}", self.unnamed);
        self.unnamed += 1;
        self.add(&name, a)
    }

    /// The archive as bytes, the members stored (`numpy.savez`).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.archive(false)
    }

    /// The archive as bytes, the members compressed with DEFLATE (`numpy.savez_compressed`).
    #[must_use]
    pub fn to_compressed_bytes(&self) -> Vec<u8> {
        self.archive(true)
    }

    fn archive(&self, compress: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, raw) in &self.files {
            let offset = u32::try_from(out.len()).unwrap_or(u32::MAX);
            let crc = crc32(raw);
            let packed = if compress {
                crate::deflate::deflate(raw)
            } else {
                Vec::new()
            };
            let (data, method) = if compress {
                (&packed, 8_u8)
            } else {
                (raw, 0_u8)
            };
            let uncompressed = u32::try_from(raw.len()).unwrap_or(u32::MAX);
            let size = u32::try_from(data.len()).unwrap_or(u32::MAX);
            let name_len = u16::try_from(name.len()).unwrap_or(u16::MAX);
            // local file header: version 2.0, flags 0, method 0 (stored), DOS time and date of 1980-01-01
            out.extend_from_slice(&0x0403_4B50_u32.to_le_bytes());
            out.extend_from_slice(&20_u16.to_le_bytes());
            out.extend_from_slice(&[0, 0, method, 0, 0, 0, 0x21, 0]);
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&size.to_le_bytes());
            out.extend_from_slice(&uncompressed.to_le_bytes());
            out.extend_from_slice(&name_len.to_le_bytes());
            out.extend_from_slice(&0_u16.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(data);
            central.extend_from_slice(&0x0201_4B50_u32.to_le_bytes());
            central.extend_from_slice(&20_u16.to_le_bytes());
            central.extend_from_slice(&20_u16.to_le_bytes());
            central.extend_from_slice(&[0, 0, method, 0, 0, 0, 0x21, 0]);
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&size.to_le_bytes());
            central.extend_from_slice(&uncompressed.to_le_bytes());
            central.extend_from_slice(&name_len.to_le_bytes());
            central.extend_from_slice(&[0; 12]);
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let central_at = u32::try_from(out.len()).unwrap_or(u32::MAX);
        let count = u16::try_from(self.files.len()).unwrap_or(u16::MAX);
        out.extend_from_slice(&central);
        out.extend_from_slice(&0x0605_4B50_u32.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(
            &u32::try_from(central.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes(),
        );
        out.extend_from_slice(&central_at.to_le_bytes());
        out.extend_from_slice(&0_u16.to_le_bytes());
        out
    }

    /// Writes the archive (a `.npz` extension is added when the name has none).
    ///
    /// # Errors
    /// `OSError` if the file cannot be written.
    pub fn save(&self, file: impl AsRef<Path>) -> Result<()> {
        let mut path = file.as_ref().to_path_buf();
        if path.extension().is_none_or(|e| e != "npz") {
            path.as_mut_os_string().push(".npz");
        }
        fs::write(path, self.to_bytes()).map_err(|e| os_error(&e))
    }

    /// Writes the archive with its members compressed (`numpy.savez_compressed`).
    ///
    /// # Errors
    /// `OSError` if the file cannot be written.
    pub fn save_compressed(&self, file: impl AsRef<Path>) -> Result<()> {
        let mut path = file.as_ref().to_path_buf();
        if path.extension().is_none_or(|e| e != "npz") {
            path.as_mut_os_string().push(".npz");
        }
        fs::write(path, self.to_compressed_bytes()).map_err(|e| os_error(&e))
    }
}

/// `numpy.savez(file, *args, **kwds)` for arrays of one type: the unnamed arrays become `arr_0`, `arr_1`, ... and the named
/// ones keep their names.
///
/// # Errors
/// `OSError` if the file cannot be written.
pub fn savez<T: Bytes + HasDType + Clone>(
    file: impl AsRef<Path>,
    args: &[&NdArray<T>],
    kwds: &[(&str, &NdArray<T>)],
) -> Result<()> {
    let mut z = Npz::new();
    for a in args {
        z.push(a);
    }
    for (name, a) in kwds {
        z.add(name, a);
    }
    z.save(file)
}

/// `numpy.savez_compressed(file, *args, **kwds)`: like [`savez`], the members compressed.
///
/// # Errors
/// `OSError` if the file cannot be written.
pub fn savez_compressed<T: Bytes + HasDType + Clone>(
    file: impl AsRef<Path>,
    args: &[&NdArray<T>],
    kwds: &[(&str, &NdArray<T>)],
) -> Result<()> {
    let mut z = Npz::new();
    for a in args {
        z.push(a);
    }
    for (name, a) in kwds {
        z.add(name, a);
    }
    z.save_compressed(file)
}

/// A `.npz` file that was read (`numpy.load` of an archive): the `.npy` files by name.
#[derive(Debug)]
pub struct NpzFile {
    files: BTreeMap<String, Vec<u8>>,
}

impl NpzFile {
    /// Reads an archive from bytes (stored members only; compressed ones are a `ValueError`).
    ///
    /// # Errors
    /// `ValueError` if the bytes are not a ZIP archive of stored members.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let bad = |what: &str| NumError::value(format!("File is not a zip file: {what}"));
        let u16_at = |at: usize| {
            bytes
                .get(at..at + 2)
                .map(|b| usize::from(u16::from_le_bytes([b[0], b[1]])))
        };
        let u32_at = |at: usize| {
            bytes
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        };
        let end = (0..=bytes.len().saturating_sub(22))
            .rev()
            .find(|&i| bytes.get(i..i + 4) == Some(&[0x50, 0x4B, 0x05, 0x06]))
            .ok_or_else(|| bad("no end of central directory"))?;
        let count = u16_at(end + 10).ok_or_else(|| bad("truncated"))?;
        let mut at = u32_at(end + 16).ok_or_else(|| bad("truncated"))?;
        let mut files = BTreeMap::new();
        for _ in 0..count {
            if bytes.get(at..at + 4) != Some(&[0x50, 0x4B, 0x01, 0x02]) {
                return Err(bad("bad central directory"));
            }
            let method = u16_at(at + 10).ok_or_else(|| bad("truncated"))?;
            let size = u32_at(at + 20).ok_or_else(|| bad("truncated"))?;
            let name_len = u16_at(at + 28).ok_or_else(|| bad("truncated"))?;
            let extra = u16_at(at + 30).ok_or_else(|| bad("truncated"))?;
            let comment = u16_at(at + 32).ok_or_else(|| bad("truncated"))?;
            let local = u32_at(at + 42).ok_or_else(|| bad("truncated"))?;
            let name = String::from_utf8_lossy(
                bytes
                    .get(at + 46..at + 46 + name_len)
                    .ok_or_else(|| bad("truncated"))?,
            )
            .into_owned();
            if method != 0 && method != 8 {
                return Err(NumError::value(format!(
                    "unsupported compression method {method} in the .npz file"
                )));
            }
            let local_name = u16_at(local + 26).ok_or_else(|| bad("truncated"))?;
            let local_extra = u16_at(local + 28).ok_or_else(|| bad("truncated"))?;
            let start = local + 30 + local_name + local_extra;
            let data = bytes
                .get(start..start + size)
                .ok_or_else(|| bad("truncated"))?;
            let data = if method == 8 {
                crate::deflate::inflate(data)?
            } else {
                data.to_vec()
            };
            files.insert(name, data);
            at += 46 + name_len + extra + comment;
        }
        Ok(Self { files })
    }

    /// Reads an archive from a file.
    ///
    /// # Errors
    /// `OSError` if the file cannot be read, `ValueError` as for [`NpzFile::from_bytes`].
    pub fn open(file: impl AsRef<Path>) -> Result<Self> {
        Self::from_bytes(&fs::read(file).map_err(|e| os_error(&e))?)
    }

    /// `npz.files`: the names of the arrays (without `.npy`).
    #[must_use]
    pub fn files(&self) -> Vec<String> {
        self.files
            .keys()
            .map(|n| n.strip_suffix(".npy").unwrap_or(n).to_string())
            .collect()
    }

    /// The bytes of the member `name` as stored (its `.npy` file).
    #[must_use]
    pub fn raw(&self, name: &str) -> Option<&[u8]> {
        self.files
            .get(&format!("{name}.npy"))
            .or_else(|| self.files.get(name))
            .map(Vec::as_slice)
    }

    /// `npz[name]`.
    ///
    /// # Errors
    /// `KeyError` if there is no such array, `ValueError` as for [`load_bytes`].
    pub fn get<T: Bytes + HasDType + Clone>(&self, name: &str) -> Result<NdArray<T>> {
        let bytes = self
            .files
            .get(&format!("{name}.npy"))
            .or_else(|| self.files.get(name))
            .ok_or_else(|| {
                NumError::new(
                    ErrorKind::Key,
                    format!("{name} is not a file in the archive"),
                )
            })?;
        load_bytes(bytes)
    }
}
