//! `scipy.io`: the Matrix Market format (`mmread`, `mmwrite`) for real and integer matrices, dense (`array`) or sparse
//! (`coordinate`), with the `general`, `symmetric` and `skew-symmetric` symmetries. Pattern and complex fields, files and MATLAB or
//! WAV formats are not ported.

#![allow(clippy::needless_range_loop)]

mod formats;
pub mod idl;
pub mod matlab;
pub mod netcdf;
pub mod wavfile;

pub use formats::{
    ArffMeta, ArffType, ArffValue, FortranFile, MmInfo, hb_read, hb_write, loadarff, mminfo,
};
pub use idl::{IdlValue, readsav};
pub use matlab::{loadmat, savemat, whosmat};

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A matrix read from Matrix Market text.
#[derive(Clone, Debug, PartialEq)]
pub struct MmMatrix {
    /// Rows.
    pub nrows: usize,
    /// Columns.
    pub ncols: usize,
    /// `true` for the `array` (dense) format, `false` for `coordinate`.
    pub is_array: bool,
    /// The dense matrix, row by row (symmetries expanded).
    pub dense: Vec<Vec<f64>>,
    /// The stored entries as `(row, col, value)` with symmetries expanded (coordinate format; for `array`, the non-zeros).
    pub entries: Vec<(usize, usize, f64)>,
}

/// `scipy.io.mmread` of Matrix Market text.
///
/// # Errors
/// `ValueError` for a bad header, an unsupported field, or malformed entries.
pub fn mmread(text: &str) -> Result<MmMatrix> {
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| value_error("source is not in Matrix Market format"))?;
    let h: Vec<String> = header.split_whitespace().map(str::to_lowercase).collect();
    if h.len() != 5 || h[0] != "%%matrixmarket" || h[1] != "matrix" {
        return Err(value_error("source is not in Matrix Market format"));
    }
    let (format, field, symmetry) = (h[2].as_str(), h[3].as_str(), h[4].as_str());
    if !matches!(format, "coordinate" | "array") {
        return Err(value_error(format!("unknown format {format}")));
    }
    if !matches!(field, "real" | "integer") {
        return Err(value_error(format!("unsupported field {field}")));
    }
    if !matches!(symmetry, "general" | "symmetric" | "skew-symmetric") {
        return Err(value_error(format!("unsupported symmetry {symmetry}")));
    }
    let mut body = lines.filter(|l| !l.trim_start().starts_with('%') && !l.trim().is_empty());
    let size: Vec<usize> = body
        .next()
        .ok_or_else(|| value_error("missing size line"))?
        .split_whitespace()
        .map(|t| t.parse().map_err(|_| value_error("bad size line")))
        .collect::<Result<_>>()?;
    let num = |t: &str| -> Result<f64> { t.parse().map_err(|_| value_error("bad value")) };
    let is_array = format == "array";
    let sign = if symmetry == "skew-symmetric" {
        -1.0
    } else {
        1.0
    };
    let mirrored = symmetry != "general";
    if is_array {
        let [nrows, ncols] = size[..] else {
            return Err(value_error("bad size line"));
        };
        let mut dense = vec![vec![0.0; ncols]; nrows];
        let mut vals = body.map(|l| num(l.trim()));
        for j in 0..ncols {
            let start = if mirrored {
                if symmetry == "skew-symmetric" {
                    j + 1
                } else {
                    j
                }
            } else {
                0
            };
            for i in start..nrows {
                let v = vals
                    .next()
                    .ok_or_else(|| value_error("not enough entries"))??;
                dense[i][j] = v;
                if mirrored && i != j {
                    dense[j][i] = sign * v;
                }
            }
        }
        let entries = collect(&dense);
        return Ok(MmMatrix {
            nrows,
            ncols,
            is_array,
            dense,
            entries,
        });
    }
    let [nrows, ncols, nnz] = size[..] else {
        return Err(value_error("bad size line"));
    };
    let mut dense = vec![vec![0.0; ncols]; nrows];
    let mut entries = Vec::new();
    for _ in 0..nnz {
        let line = body
            .next()
            .ok_or_else(|| value_error("not enough entries"))?;
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.len() != 3 {
            return Err(value_error("bad entry"));
        }
        let (i, j): (usize, usize) = (
            t[0].parse().map_err(|_| value_error("bad index"))?,
            t[1].parse().map_err(|_| value_error("bad index"))?,
        );
        if i == 0 || j == 0 || i > nrows || j > ncols {
            return Err(value_error("index out of range"));
        }
        let v = num(t[2])?;
        dense[i - 1][j - 1] += v;
        entries.push((i - 1, j - 1, v));
        if mirrored && i != j {
            dense[j - 1][i - 1] += sign * v;
            entries.push((j - 1, i - 1, sign * v));
        }
    }
    Ok(MmMatrix {
        nrows,
        ncols,
        is_array,
        dense,
        entries,
    })
}

fn collect(dense: &[Vec<f64>]) -> Vec<(usize, usize, f64)> {
    dense
        .iter()
        .enumerate()
        .flat_map(|(i, r)| {
            r.iter()
                .enumerate()
                .filter(|(_, v)| **v != 0.0)
                .map(move |(j, v)| (i, j, *v))
        })
        .collect()
}

/// `scipy.io.mmwrite` of a dense matrix to text: `sparse` chooses `coordinate` over `array`; `field` is `real` or `integer`;
/// `symmetry` is `auto` (detect it, as SciPy does by default), `general`, `symmetric` or `skew-symmetric` (the matrix must have it).
///
/// # Errors
/// `ValueError` for ragged rows, an unsupported field or symmetry, or a matrix that lacks the symmetry.
pub fn mmwrite(
    a: &[Vec<f64>],
    sparse: bool,
    field: &str,
    symmetry: &str,
    comment: &str,
) -> Result<String> {
    let (m, n) = (a.len(), a.first().map_or(0, Vec::len));
    if a.iter().any(|r| r.len() != n) {
        return Err(value_error("ragged matrix"));
    }
    if !matches!(field, "real" | "integer") {
        return Err(value_error(format!("unsupported field {field}")));
    }
    let symmetry = if symmetry == "auto" {
        let square = m == n;
        let has = |sign: f64| square && (0..n).all(|i| (0..i).all(|j| a[i][j] == sign * a[j][i]));
        if has(1.0) {
            "symmetric"
        } else if has(-1.0) && (0..n).all(|i| a[i][i] == 0.0) {
            "skew-symmetric"
        } else {
            "general"
        }
    } else {
        symmetry
    };
    if !matches!(symmetry, "general" | "symmetric" | "skew-symmetric") {
        return Err(value_error(format!("unsupported symmetry {symmetry}")));
    }
    let sign = if symmetry == "skew-symmetric" {
        -1.0
    } else {
        1.0
    };
    if symmetry != "general" {
        if m != n {
            return Err(value_error("symmetry needs a square matrix"));
        }
        for i in 0..n {
            for j in 0..i {
                if a[i][j] != sign * a[j][i] {
                    return Err(value_error("matrix does not have the stated symmetry"));
                }
            }
        }
    }
    let fmt = |v: f64| -> String {
        if field == "integer" {
            format!("{}", v as i64)
        } else {
            format!("{v}")
        }
    };
    let mut out = format!(
        "%%MatrixMarket matrix {} {field} {symmetry}\n",
        if sparse { "coordinate" } else { "array" }
    );
    if comment.is_empty() {
        out.push_str("%\n");
    } else {
        for l in comment.lines() {
            out.push_str(&format!("%{l}\n"));
        }
    }
    // the stored part: all, the lower triangle, or the strict lower triangle
    let keep = |i: usize, j: usize| match symmetry {
        "symmetric" => i >= j,
        "skew-symmetric" => i > j,
        _ => true,
    };
    if sparse {
        let mut lines = Vec::new();
        for i in 0..m {
            for j in 0..n {
                if keep(i, j) && a[i][j] != 0.0 {
                    lines.push(format!("{} {} {}\n", i + 1, j + 1, fmt(a[i][j])));
                }
            }
        }
        out.push_str(&format!("{m} {n} {}\n", lines.len()));
        lines.iter().for_each(|l| out.push_str(l));
    } else {
        out.push_str(&format!("{m} {n}\n"));
        for j in 0..n {
            for i in 0..m {
                if keep(i, j) {
                    out.push_str(&format!("{}\n", fmt(a[i][j])));
                }
            }
        }
    }
    Ok(out)
}
