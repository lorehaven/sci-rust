//! Input and output: `frombuffer`, `fromstring`, `fromfile`, `loadtxt`, and `tobytes`/`tofile` of the array.
//!
//! Bytes are in the machine's byte order (NumPy's native order). Text is parsed with Rust's `FromStr`.

use std::fs;
use std::path::Path;
use std::str::FromStr;

use crate::dtype::Bytes;
use crate::error::{ErrorKind, NumError, Result};
use crate::ndarray::NdArray;

fn os_error(e: &std::io::Error) -> NumError {
    NumError::new(ErrorKind::Os, e.to_string())
}

/// `numpy.frombuffer(buffer, count, offset)`: the bytes read as elements.
///
/// # Errors
/// `ValueError` if the offset is past the end, the rest is not a whole number of elements, or `count` asks for more than
/// there is.
pub fn frombuffer<T: Bytes>(
    buffer: &[u8],
    count: Option<usize>,
    offset: usize,
) -> Result<NdArray<T>> {
    if offset > buffer.len() {
        return Err(NumError::value(format!(
            "offset must be non-negative and no greater than buffer length ({})",
            buffer.len()
        )));
    }
    let rest = &buffer[offset..];
    let n = match count {
        None => {
            if !rest.len().is_multiple_of(T::SIZE) {
                return Err(NumError::value(
                    "buffer size must be a multiple of element size",
                ));
            }
            rest.len() / T::SIZE
        }
        Some(n) => {
            if n * T::SIZE > rest.len() {
                return Err(NumError::value("buffer is smaller than requested size"));
            }
            n
        }
    };
    Ok(NdArray::from_values(
        (0..n)
            .map(|i| T::read_bytes(&rest[i * T::SIZE..]))
            .collect(),
    ))
}

/// `numpy.fromstring(string, sep, count)`: numbers separated by `sep` (any white space for `" "`).
///
/// # Errors
/// `ValueError` for an empty separator (the binary mode is gone from NumPy; use [`frombuffer`]) or text that does not parse.
pub fn fromstring<T: FromStr>(string: &str, sep: &str, count: Option<usize>) -> Result<NdArray<T>> {
    if sep.is_empty() {
        return Err(NumError::value(
            "The binary mode of fromstring is removed, use frombuffer instead",
        ));
    }
    let tokens: Vec<&str> = if sep.trim().is_empty() {
        string.split_whitespace().collect()
    } else if string.trim().is_empty() {
        Vec::new()
    } else {
        string.split(sep).map(str::trim).collect()
    };
    let take = count.map_or(tokens.len(), |c| c.min(tokens.len()));
    let data = tokens[..take]
        .iter()
        .map(|t| {
            t.parse::<T>().map_err(|_| {
                NumError::value("string or file could not be read to its end due to unmatched data")
            })
        })
        .collect::<Result<Vec<T>>>()?;
    if count.is_some_and(|c| data.len() < c) {
        return Err(NumError::value(
            "string size must be a multiple of element size",
        ));
    }
    Ok(NdArray::from_values(data))
}

/// `numpy.fromfile(file, count, sep, offset)`: binary elements for an empty `sep`, else numbers in text.
///
/// # Errors
/// `OSError` if the file cannot be read; otherwise the errors of [`frombuffer`] or [`fromstring`].
pub fn fromfile<T: Bytes + FromStr>(
    file: impl AsRef<Path>,
    count: Option<usize>,
    sep: &str,
    offset: usize,
) -> Result<NdArray<T>> {
    if sep.is_empty() {
        let bytes = fs::read(file).map_err(|e| os_error(&e))?;
        frombuffer(&bytes, count, offset)
    } else {
        let text = fs::read_to_string(file).map_err(|e| os_error(&e))?;
        fromstring(&text, sep, count)
    }
}

/// What [`loadtxt`] and [`loadtxt_str`] do with the text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadTxt {
    /// The field separator; `None` is any white space.
    pub delimiter: Option<char>,
    /// The text that starts a comment, to the end of the line.
    pub comments: String,
    /// Lines to skip first.
    pub skiprows: usize,
    /// The columns to read (all if `None`).
    pub usecols: Option<Vec<usize>>,
    /// Transpose, so that each column is one array.
    pub unpack: bool,
    /// At least this many dimensions (0, 1 or 2) in the result.
    pub ndmin: usize,
    /// At most this many rows.
    pub max_rows: Option<usize>,
}

impl Default for LoadTxt {
    fn default() -> Self {
        Self {
            delimiter: None,
            comments: "#".to_string(),
            skiprows: 0,
            usecols: None,
            unpack: false,
            ndmin: 0,
            max_rows: None,
        }
    }
}

/// `numpy.loadtxt(text)` for text already in memory (what a `StringIO` would hold).
///
/// # Errors
/// `ValueError` for a field that does not parse, rows of different lengths, or a column that is not there.
pub fn loadtxt_str<T: FromStr + Clone>(text: &str, options: &LoadTxt) -> Result<NdArray<T>> {
    let mut rows: Vec<Vec<T>> = Vec::new();
    for (number, line) in text.lines().enumerate().skip(options.skiprows) {
        let line = if options.comments.is_empty() {
            line
        } else {
            line.split(options.comments.as_str()).next().unwrap_or("")
        };
        if line.trim().is_empty() {
            continue;
        }
        if options.max_rows.is_some_and(|m| rows.len() >= m) {
            break;
        }
        let fields: Vec<&str> = match options.delimiter {
            None => line.split_whitespace().collect(),
            Some(d) => line.split(d).map(str::trim).collect(),
        };
        let chosen: Vec<&str> = match &options.usecols {
            None => fields,
            Some(cols) => cols
                .iter()
                .map(|&c| {
                    fields.get(c).copied().ok_or_else(|| {
                        NumError::index(format!(
                            "invalid column index {c} at row {} with {} columns",
                            rows.len() + 1,
                            fields.len()
                        ))
                    })
                })
                .collect::<Result<_>>()?,
        };
        let row = chosen
            .iter()
            .map(|f| {
                f.parse::<T>().map_err(|_| {
                    NumError::value(format!(
                        "could not convert string '{f}' to the element type at row {}, column",
                        number + 1
                    ))
                })
            })
            .collect::<Result<Vec<T>>>()?;
        if let Some(first) = rows.first()
            && first.len() != row.len()
        {
            return Err(NumError::value(format!(
                "the number of columns changed from {} to {} at row {}; use `usecols` to select a subset and avoid this error",
                first.len(),
                row.len(),
                rows.len() + 1
            )));
        }
        rows.push(row);
    }
    let (r, c) = (rows.len(), rows.first().map_or(0, Vec::len));
    let table = NdArray::from_vec(rows.into_iter().flatten().collect(), &[r, c])?;
    let table = if options.unpack {
        table.t().copy()
    } else {
        table
    };
    if options.ndmin >= 2 {
        return Ok(table);
    }
    let kept: Vec<isize> = table
        .shape()
        .iter()
        .filter(|&&n| n != 1)
        .map(|&n| isize::try_from(n).unwrap_or(0))
        .collect();
    let squeezed = if r == 0 {
        table.reshape(&[0])?
    } else {
        table.reshape(&kept)?
    };
    if options.ndmin == 1 && squeezed.ndim() == 0 {
        squeezed.reshape(&[1])
    } else {
        Ok(squeezed)
    }
}

/// `numpy.loadtxt(fname)`: numbers from a text file.
///
/// # Errors
/// `OSError` if the file cannot be read; otherwise the errors of [`loadtxt_str`].
pub fn loadtxt<T: FromStr + Clone>(
    fname: impl AsRef<Path>,
    options: &LoadTxt,
) -> Result<NdArray<T>> {
    let text = fs::read_to_string(fname).map_err(|e| os_error(&e))?;
    loadtxt_str(&text, options)
}

impl<T: Bytes + Clone> NdArray<T> {
    /// `a.tobytes()`: the elements in C order as bytes.
    #[must_use]
    pub fn tobytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.nbytes());
        for x in self.to_vec() {
            x.write_bytes(&mut out);
        }
        out
    }

    /// `a.tofile(file, sep)`: binary for an empty `sep`, else the elements as text separated by `sep`.
    ///
    /// # Errors
    /// `OSError` if the file cannot be written.
    pub fn tofile(&self, file: impl AsRef<Path>, sep: &str) -> Result<()>
    where
        T: std::fmt::Display,
    {
        let bytes = if sep.is_empty() {
            self.tobytes()
        } else {
            self.to_vec()
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(sep)
                .into_bytes()
        };
        fs::write(file, bytes).map_err(|e| os_error(&e))
    }

    /// `a.byteswap(inplace)`: each element's bytes reversed. `inplace` changes this array (and its views) and gives a view
    /// of it; otherwise a swapped copy.
    ///
    /// # Errors
    /// `ValueError` if `inplace` and the array is read-only.
    pub fn byteswap(&self, inplace: bool) -> Result<Self> {
        let mut swapped = Vec::with_capacity(self.size());
        for x in self.to_vec() {
            let mut bytes = Vec::with_capacity(T::SIZE);
            x.write_bytes(&mut bytes);
            for part in bytes.chunks_mut(T::PART) {
                part.reverse();
            }
            swapped.push(T::read_bytes(&bytes));
        }
        let result = Self::from_vec(swapped, self.shape())?;
        if inplace {
            self.assign(&result)?;
            Ok(self.view())
        } else {
            Ok(result)
        }
    }
}

impl<T: Bytes + Clone> NdArray<T> {
    /// `a.getfield(dtype, offset)`: the bytes `offset..offset + U::SIZE` of every element read as a `U` (a copy; NumPy gives
    /// a view onto the same memory).
    ///
    /// # Errors
    /// `ValueError` if a `U` at `offset` does not fit in an element.
    pub fn getfield<U: Bytes>(&self, offset: usize) -> Result<NdArray<U>> {
        if offset + U::SIZE > T::SIZE {
            return Err(NumError::value(format!(
                "Need 0 <= offset <= {} for requested type but received offset = {offset}",
                T::SIZE.saturating_sub(U::SIZE)
            )));
        }
        let data = self
            .to_vec()
            .iter()
            .map(|x| {
                let mut bytes = Vec::with_capacity(T::SIZE);
                x.write_bytes(&mut bytes);
                U::read_bytes(&bytes[offset..])
            })
            .collect();
        NdArray::from_vec(data, self.shape())
    }
}

/// `numpy.fromregex(file, regexp, dtype)` for a single group: the text of every match of the group, parsed as numbers.
///
/// # Errors
/// `ValueError` for a pattern with other than one group, a bad pattern, or a match that does not parse.
pub fn fromregex_str<T: FromStr>(content: &str, regexp: &str) -> Result<NdArray<T>> {
    let re = crate::regex::Regex::new(regexp)?;
    if re.groups() != 1 {
        return Err(NumError::value(
            "fromregex with one dtype needs a pattern with exactly one group",
        ));
    }
    let values = re
        .find_all(content)
        .iter()
        .map(|m| {
            let text = m.groups[0].clone().unwrap_or_default();
            text.trim().parse::<T>().map_err(|_| {
                NumError::value(format!(
                    "could not convert string '{text}' to the element type"
                ))
            })
        })
        .collect::<Result<Vec<T>>>()?;
    Ok(NdArray::from_values(values))
}

/// `numpy.fromregex(file, regexp, dtype)` with several groups of one type: a matrix with a row per match and a column per group.
///
/// # Errors
/// `ValueError` for a bad pattern or a group that does not parse (or did not take part in a match).
pub fn fromregex_columns<T: FromStr + Clone>(content: &str, regexp: &str) -> Result<NdArray<T>> {
    let re = crate::regex::Regex::new(regexp)?;
    let matches = re.find_all(content);
    let cols = re.groups();
    let mut data = Vec::with_capacity(matches.len() * cols);
    for m in &matches {
        for g in &m.groups {
            let text = g.clone().unwrap_or_default();
            data.push(text.trim().parse::<T>().map_err(|_| {
                NumError::value(format!(
                    "could not convert string '{text}' to the element type"
                ))
            })?);
        }
    }
    NdArray::from_vec(data, &[matches.len(), cols])
}

/// `numpy.fromregex(file, regexp, dtype)` from a file, with one group.
///
/// # Errors
/// `OSError` if the file cannot be read; otherwise the errors of [`fromregex_str`].
pub fn fromregex<T: FromStr>(file: impl AsRef<Path>, regexp: &str) -> Result<NdArray<T>> {
    let text = fs::read_to_string(file).map_err(|e| os_error(&e))?;
    fromregex_str(&text, regexp)
}
