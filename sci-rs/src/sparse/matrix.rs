//! The sparse matrix types.

// The index loops mirror the compressed-storage formulas.
#![allow(clippy::needless_range_loop)]

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// A sparse matrix in coordinate format: triplets `(row, col, value)`, duplicates allowed (they are summed on conversion).
#[derive(Clone, Debug, PartialEq)]
pub struct CooMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Row indices.
    pub row: Vec<usize>,
    /// Column indices.
    pub col: Vec<usize>,
    /// Values.
    pub data: Vec<f64>,
}

/// A sparse matrix in compressed sparse row format.
#[derive(Clone, Debug, PartialEq)]
pub struct CsrMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Row pointers (`nrows + 1`).
    pub indptr: Vec<usize>,
    /// Column indices, sorted within each row.
    pub indices: Vec<usize>,
    /// Values.
    pub data: Vec<f64>,
}

/// A sparse matrix in compressed sparse column format.
#[derive(Clone, Debug, PartialEq)]
pub struct CscMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// Column pointers (`ncols + 1`).
    pub indptr: Vec<usize>,
    /// Row indices, sorted within each column.
    pub indices: Vec<usize>,
    /// Values.
    pub data: Vec<f64>,
}

impl CooMatrix {
    /// `coo_matrix((data, (row, col)), shape)`.
    ///
    /// # Errors
    /// `ValueError` for mismatched lengths or indices outside the shape.
    pub fn new(
        shape: (usize, usize),
        row: Vec<usize>,
        col: Vec<usize>,
        data: Vec<f64>,
    ) -> Result<Self> {
        if row.len() != data.len() || col.len() != data.len() {
            return Err(value_error(
                "row, column, and data array must all be the same length",
            ));
        }
        if row.iter().any(|&r| r >= shape.0) || col.iter().any(|&c| c >= shape.1) {
            return Err(value_error("index exceeds matrix dimensions"));
        }
        Ok(Self {
            nrows: shape.0,
            ncols: shape.1,
            row,
            col,
            data,
        })
    }

    /// The matrix from a dense row-major array (zeros are dropped).
    #[must_use]
    pub fn from_dense(dense: &[Vec<f64>]) -> Self {
        let nrows = dense.len();
        let ncols = dense.first().map_or(0, Vec::len);
        let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
        for (i, r) in dense.iter().enumerate() {
            for (j, &v) in r.iter().enumerate() {
                if v != 0.0 {
                    row.push(i);
                    col.push(j);
                    data.push(v);
                }
            }
        }
        Self {
            nrows,
            ncols,
            row,
            col,
            data,
        }
    }

    /// `tocsr()`: duplicates summed, explicit zeros kept.
    #[must_use]
    pub fn tocsr(&self) -> CsrMatrix {
        // a stable counting sort by row, then a stable sort by column inside the rows that need one: the entries of one position
        // keep their order, so the duplicates are summed in the order they were given
        let nnz = self.data.len();
        let mut start = vec![0usize; self.nrows + 1];
        for &r in &self.row {
            start[r + 1] += 1;
        }
        for i in 0..self.nrows {
            start[i + 1] += start[i];
        }
        let mut next = start.clone();
        let mut order = vec![0usize; nnz];
        for (k, &r) in self.row.iter().enumerate() {
            order[next[r]] = k;
            next[r] += 1;
        }
        let mut indptr = vec![0usize; self.nrows + 1];
        let (mut indices, mut data): (Vec<usize>, Vec<f64>) =
            (Vec::with_capacity(nnz), Vec::with_capacity(nnz));
        for i in 0..self.nrows {
            let seg = &mut order[start[i]..start[i + 1]];
            if seg.windows(2).any(|w| self.col[w[0]] > self.col[w[1]]) {
                seg.sort_by_key(|&k| self.col[k]);
            }
            let first = indices.len();
            for &k in seg.iter() {
                if indices.len() > first && indices.last() == Some(&self.col[k]) {
                    if let Some(v) = data.last_mut() {
                        *v += self.data[k];
                    }
                } else {
                    indices.push(self.col[k]);
                    data.push(self.data[k]);
                }
            }
            indptr[i + 1] = indices.len();
        }
        CsrMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr,
            indices,
            data,
        }
    }

    /// `tocsc()`.
    #[must_use]
    pub fn tocsc(&self) -> CscMatrix {
        self.tocsr().tocsc()
    }

    /// `toarray()`.
    #[must_use]
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        self.tocsr().to_dense()
    }
}

impl CsrMatrix {
    /// `csr_matrix(dense)`.
    #[must_use]
    pub fn from_dense(dense: &[Vec<f64>]) -> Self {
        CooMatrix::from_dense(dense).tocsr()
    }

    /// The shape.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        (self.nrows, self.ncols)
    }

    /// The number of stored values.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// `toarray()`.
    #[must_use]
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; self.ncols]; self.nrows];
        for i in 0..self.nrows {
            for k in self.indptr[i]..self.indptr[i + 1] {
                out[i][self.indices[k]] += self.data[k];
            }
        }
        out
    }

    /// `tocoo()`.
    #[must_use]
    pub fn tocoo(&self) -> CooMatrix {
        let mut row = Vec::with_capacity(self.nnz());
        for i in 0..self.nrows {
            row.extend(std::iter::repeat_n(i, self.indptr[i + 1] - self.indptr[i]));
        }
        CooMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            row,
            col: self.indices.clone(),
            data: self.data.clone(),
        }
    }

    /// `tocsc()`.
    #[must_use]
    pub fn tocsc(&self) -> CscMatrix {
        let t = self.transpose();
        CscMatrix {
            nrows: self.nrows,
            ncols: self.ncols,
            indptr: t.indptr,
            indices: t.indices,
            data: t.data,
        }
    }

    /// `transpose()`.
    #[must_use]
    pub fn transpose(&self) -> CsrMatrix {
        // a counting sort of the entries by column; running through the rows in order leaves each row of the transpose sorted, and
        // duplicates (the same row and column twice) next to each other, where they are summed as `tocsr` of a COO matrix does
        let nnz = self.indices.len();
        let mut indptr = vec![0usize; self.ncols + 1];
        for &j in &self.indices {
            indptr[j + 1] += 1;
        }
        for j in 0..self.ncols {
            indptr[j + 1] += indptr[j];
        }
        let mut next = indptr.clone();
        let mut indices = vec![0usize; nnz];
        let mut data = vec![0.0; nnz];
        let mut duplicates = false;
        for i in 0..self.nrows {
            for k in self.indptr[i]..self.indptr[i + 1] {
                let j = self.indices[k];
                let slot = &mut next[j];
                duplicates |= *slot > indptr[j] && indices[*slot - 1] == i;
                indices[*slot] = i;
                data[*slot] = self.data[k];
                *slot += 1;
            }
        }
        if duplicates {
            let (mut out_indices, mut out_data) =
                (Vec::with_capacity(nnz), Vec::with_capacity(nnz));
            let mut out_ptr = vec![0usize; self.ncols + 1];
            for j in 0..self.ncols {
                let start = out_indices.len();
                for k in indptr[j]..indptr[j + 1] {
                    if out_indices.len() > start && out_indices.last() == Some(&indices[k]) {
                        if let Some(v) = out_data.last_mut() {
                            *v += data[k];
                        }
                    } else {
                        out_indices.push(indices[k]);
                        out_data.push(data[k]);
                    }
                }
                out_ptr[j + 1] = out_indices.len();
            }
            return CsrMatrix {
                nrows: self.ncols,
                ncols: self.nrows,
                indptr: out_ptr,
                indices: out_indices,
                data: out_data,
            };
        }
        CsrMatrix {
            nrows: self.ncols,
            ncols: self.nrows,
            indptr,
            indices,
            data,
        }
    }

    /// `A @ x` for a dense vector.
    ///
    /// # Errors
    /// `ValueError` for a vector of the wrong length.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.ncols {
            return Err(value_error("dimension mismatch"));
        }
        Ok((0..self.nrows)
            .map(|i| {
                let span = self.indptr[i]..self.indptr[i + 1];
                self.data[span.clone()]
                    .iter()
                    .zip(&self.indices[span])
                    .map(|(v, &j)| v * x[j])
                    .sum()
            })
            .collect())
    }

    /// `A @ B` for a dense matrix (rows of `b`).
    ///
    /// # Errors
    /// `ValueError` for a shape mismatch.
    pub fn matmul_dense(&self, b: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        if b.len() != self.ncols {
            return Err(value_error("dimension mismatch"));
        }
        let cols = b.first().map_or(0, Vec::len);
        Ok((0..self.nrows)
            .map(|i| {
                let mut row = vec![0.0; cols];
                for k in self.indptr[i]..self.indptr[i + 1] {
                    for (r, bv) in row.iter_mut().zip(&b[self.indices[k]]) {
                        *r += self.data[k] * bv;
                    }
                }
                row
            })
            .collect())
    }

    /// `A @ B` for a sparse matrix.
    ///
    /// # Errors
    /// `ValueError` for a shape mismatch.
    pub fn matmul(&self, b: &CsrMatrix) -> Result<CsrMatrix> {
        if b.nrows != self.ncols {
            return Err(value_error("dimension mismatch"));
        }
        // Gustavson's algorithm: a dense accumulator over the columns, the columns a row touches listed once and sorted; each entry
        // adds its terms in the order they are met
        const UNSEEN: usize = usize::MAX;
        let mut acc = vec![0.0; b.ncols];
        let mut stamp = vec![UNSEEN; b.ncols];
        let mut touched: Vec<usize> = Vec::new();
        let mut indptr = Vec::with_capacity(self.nrows + 1);
        indptr.push(0);
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for i in 0..self.nrows {
            touched.clear();
            for k in self.indptr[i]..self.indptr[i + 1] {
                let (j, a) = (self.indices[k], self.data[k]);
                for m in b.indptr[j]..b.indptr[j + 1] {
                    let c = b.indices[m];
                    if stamp[c] != i {
                        stamp[c] = i;
                        acc[c] = 0.0;
                        touched.push(c);
                    }
                    acc[c] += a * b.data[m];
                }
            }
            touched.sort_unstable();
            for &c in &touched {
                indices.push(c);
                data.push(acc[c]);
            }
            indptr.push(indices.len());
        }
        Ok(CsrMatrix {
            nrows: self.nrows,
            ncols: b.ncols,
            indptr,
            indices,
            data,
        })
    }

    /// Elementwise `self + alpha * other`.
    ///
    /// # Errors
    /// `ValueError` for different shapes.
    pub fn add_scaled(&self, other: &CsrMatrix, alpha: f64) -> Result<CsrMatrix> {
        if self.shape() != other.shape() {
            return Err(value_error("inconsistent shapes"));
        }
        let mut coo = self.tocoo();
        let o = other.tocoo();
        coo.row.extend(o.row);
        coo.col.extend(o.col);
        coo.data.extend(o.data.iter().map(|v| v * alpha));
        Ok(coo.tocsr())
    }

    /// Elementwise product (`multiply`).
    ///
    /// # Errors
    /// `ValueError` for different shapes.
    pub fn multiply(&self, other: &CsrMatrix) -> Result<CsrMatrix> {
        if self.shape() != other.shape() {
            return Err(value_error("inconsistent shapes"));
        }
        let d = other.to_dense();
        let mut coo = self.tocoo();
        for k in 0..coo.data.len() {
            coo.data[k] *= d[coo.row[k]][coo.col[k]];
        }
        Ok(coo.tocsr())
    }

    /// `A * alpha`.
    #[must_use]
    pub fn scale(&self, alpha: f64) -> CsrMatrix {
        CsrMatrix {
            data: self.data.iter().map(|v| v * alpha).collect(),
            ..self.clone()
        }
    }

    /// `diagonal(k)`.
    #[must_use]
    pub fn diagonal(&self, k: isize) -> Vec<f64> {
        let d = self.to_dense();
        let (r0, c0) = if k >= 0 {
            (0usize, k as usize)
        } else {
            ((-k) as usize, 0usize)
        };
        (0..)
            .map(|t| (r0 + t, c0 + t))
            .take_while(|&(r, c)| r < self.nrows && c < self.ncols)
            .map(|(r, c)| d[r][c])
            .collect()
    }

    /// `sum(axis)`: `None` for the total (one element), `Some(0)` column sums, `Some(1)` row sums.
    #[must_use]
    pub fn sum(&self, axis: Option<usize>) -> Vec<f64> {
        match axis {
            None => vec![self.data.iter().sum()],
            Some(0) => {
                let mut s = vec![0.0; self.ncols];
                for k in 0..self.nnz() {
                    s[self.indices[k]] += self.data[k];
                }
                s
            }
            _ => (0..self.nrows)
                .map(|i| self.data[self.indptr[i]..self.indptr[i + 1]].iter().sum())
                .collect(),
        }
    }

    /// `A.T @ x`.
    ///
    /// # Errors
    /// `ValueError` for a vector of the wrong length.
    pub fn rmatvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        self.transpose().matvec(x)
    }
}

impl CscMatrix {
    /// `csc_matrix(dense)`.
    #[must_use]
    pub fn from_dense(dense: &[Vec<f64>]) -> Self {
        CsrMatrix::from_dense(dense).tocsc()
    }

    /// The number of stored values.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.data.len()
    }

    /// `tocsr()`.
    #[must_use]
    pub fn tocsr(&self) -> CsrMatrix {
        // the CSC arrays of A are the CSR arrays of A^T
        CsrMatrix {
            nrows: self.ncols,
            ncols: self.nrows,
            indptr: self.indptr.clone(),
            indices: self.indices.clone(),
            data: self.data.clone(),
        }
        .transpose()
    }

    /// `toarray()`.
    #[must_use]
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        self.tocsr().to_dense()
    }
}

/// `scipy.sparse.eye(m, n, k)`.
#[must_use]
pub fn eye(m: usize, n: usize, k: isize) -> CsrMatrix {
    let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..m {
        let j = i as isize + k;
        if j >= 0 && (j as usize) < n {
            row.push(i);
            col.push(j as usize);
            data.push(1.0);
        }
    }
    CooMatrix {
        nrows: m,
        ncols: n,
        row,
        col,
        data,
    }
    .tocsr()
}

/// `scipy.sparse.diags(diagonals, offsets, shape)`.
///
/// # Errors
/// `ValueError` for diagonals that do not fit.
pub fn diags(
    diagonals: &[Vec<f64>],
    offsets: &[isize],
    shape: (usize, usize),
) -> Result<CsrMatrix> {
    if diagonals.len() != offsets.len() {
        return Err(value_error("Different number of diagonals and offsets."));
    }
    if offsets.windows(2).all(|w| w[0] < w[1]) {
        // increasing offsets give the columns of each row in increasing order, so the CSR arrays can be written row by row
        let mut lens = Vec::with_capacity(offsets.len());
        for (d, &k) in diagonals.iter().zip(offsets) {
            let (r0, c0) = if k >= 0 {
                (0usize, k as usize)
            } else {
                ((-k) as usize, 0usize)
            };
            let len = shape.0.saturating_sub(r0).min(shape.1.saturating_sub(c0));
            if d.len() != len && d.len() != 1 {
                return Err(value_error(format!(
                    "Diagonal length (index {}: {} at offset {k}) does not agree with matrix size ({},{}).",
                    0,
                    d.len(),
                    shape.0,
                    shape.1
                )));
            }
            lens.push((r0, c0, len));
        }
        let total: usize = lens.iter().map(|l| l.2).sum();
        let (mut indptr, mut indices, mut data) = (
            Vec::with_capacity(shape.0 + 1),
            Vec::with_capacity(total),
            Vec::with_capacity(total),
        );
        indptr.push(0);
        for i in 0..shape.0 {
            for (di, &(r0, c0, len)) in lens.iter().enumerate() {
                if i >= r0 && i - r0 < len {
                    let t = i - r0;
                    indices.push(c0 + t);
                    data.push(if diagonals[di].len() == 1 {
                        diagonals[di][0]
                    } else {
                        diagonals[di][t]
                    });
                }
            }
            indptr.push(indices.len());
        }
        return Ok(CsrMatrix {
            nrows: shape.0,
            ncols: shape.1,
            indptr,
            indices,
            data,
        });
    }
    let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
    for (d, &k) in diagonals.iter().zip(offsets) {
        let (r0, c0) = if k >= 0 {
            (0usize, k as usize)
        } else {
            ((-k) as usize, 0usize)
        };
        let len = shape.0.saturating_sub(r0).min(shape.1.saturating_sub(c0));
        if d.len() != len && d.len() != 1 {
            return Err(value_error(format!(
                "Diagonal length (index {}: {} at offset {k}) does not agree with matrix size ({},{}).",
                0,
                d.len(),
                shape.0,
                shape.1
            )));
        }
        for t in 0..len {
            row.push(r0 + t);
            col.push(c0 + t);
            data.push(if d.len() == 1 { d[0] } else { d[t] });
        }
    }
    Ok(CooMatrix {
        nrows: shape.0,
        ncols: shape.1,
        row,
        col,
        data,
    }
    .tocsr())
}

/// `scipy.sparse.kron(a, b)`.
#[must_use]
pub fn kron(a: &CsrMatrix, b: &CsrMatrix) -> CsrMatrix {
    let (ca, cb) = (a.tocoo(), b.tocoo());
    let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..ca.data.len() {
        for j in 0..cb.data.len() {
            row.push(ca.row[i] * b.nrows + cb.row[j]);
            col.push(ca.col[i] * b.ncols + cb.col[j]);
            data.push(ca.data[i] * cb.data[j]);
        }
    }
    CooMatrix {
        nrows: a.nrows * b.nrows,
        ncols: a.ncols * b.ncols,
        row,
        col,
        data,
    }
    .tocsr()
}

/// `scipy.sparse.hstack(blocks)`.
///
/// # Errors
/// `ValueError` for blocks with different numbers of rows.
pub fn hstack(blocks: &[CsrMatrix]) -> Result<CsrMatrix> {
    let nrows = blocks.first().map_or(0, |b| b.nrows);
    if blocks.iter().any(|b| b.nrows != nrows) {
        return Err(value_error("blocks[:,0] has incompatible row dimensions"));
    }
    let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
    let mut offset = 0;
    for b in blocks {
        let c = b.tocoo();
        row.extend(c.row);
        col.extend(c.col.iter().map(|j| j + offset));
        data.extend(c.data);
        offset += b.ncols;
    }
    Ok(CooMatrix {
        nrows,
        ncols: offset,
        row,
        col,
        data,
    }
    .tocsr())
}

/// `scipy.sparse.vstack(blocks)`.
///
/// # Errors
/// `ValueError` for blocks with different numbers of columns.
pub fn vstack(blocks: &[CsrMatrix]) -> Result<CsrMatrix> {
    let ncols = blocks.first().map_or(0, |b| b.ncols);
    if blocks.iter().any(|b| b.ncols != ncols) {
        return Err(value_error(
            "blocks[0,:] has incompatible column dimensions",
        ));
    }
    let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
    let mut offset = 0;
    for b in blocks {
        let c = b.tocoo();
        row.extend(c.row.iter().map(|i| i + offset));
        col.extend(c.col);
        data.extend(c.data);
        offset += b.nrows;
    }
    Ok(CooMatrix {
        nrows: offset,
        ncols,
        row,
        col,
        data,
    }
    .tocsr())
}

/// `scipy.sparse.tril(A, k)`.
#[must_use]
pub fn tril(a: &CsrMatrix, k: isize) -> CsrMatrix {
    let c = a.tocoo();
    let keep: Vec<usize> = (0..c.data.len())
        .filter(|&t| c.col[t] as isize - c.row[t] as isize <= k)
        .collect();
    CooMatrix {
        nrows: a.nrows,
        ncols: a.ncols,
        row: keep.iter().map(|&t| c.row[t]).collect(),
        col: keep.iter().map(|&t| c.col[t]).collect(),
        data: keep.iter().map(|&t| c.data[t]).collect(),
    }
    .tocsr()
}

/// `scipy.sparse.triu(A, k)`.
#[must_use]
pub fn triu(a: &CsrMatrix, k: isize) -> CsrMatrix {
    let c = a.tocoo();
    let keep: Vec<usize> = (0..c.data.len())
        .filter(|&t| c.col[t] as isize - c.row[t] as isize >= k)
        .collect();
    CooMatrix {
        nrows: a.nrows,
        ncols: a.ncols,
        row: keep.iter().map(|&t| c.row[t]).collect(),
        col: keep.iter().map(|&t| c.col[t]).collect(),
        data: keep.iter().map(|&t| c.data[t]).collect(),
    }
    .tocsr()
}
