//! The remaining sparse formats of `scipy.sparse`: diagonal (`DiaMatrix`), row-based linked lists (`LilMatrix`), dictionary of keys
//! (`DokMatrix`) and block sparse row (`BsrMatrix`), with conversions to and from the formats of [`super::matrix`].

#![allow(clippy::needless_range_loop)]

use std::collections::BTreeMap;

use super::matrix::{CooMatrix, CsrMatrix};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.sparse.dia_matrix`: the diagonals `offsets` (ascending), `data[k][j]` holding the element of column `j` on diagonal
/// `offsets[k]` (that is `A[j - offsets[k], j]`).
#[derive(Clone, Debug, PartialEq)]
pub struct DiaMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// The stored diagonals (`column - row`), ascending.
    pub offsets: Vec<isize>,
    /// One row of values per diagonal, indexed by column.
    pub data: Vec<Vec<f64>>,
}

impl DiaMatrix {
    /// The diagonal form of a dense matrix, as `dia_matrix(dense)` gives it: the diagonals with a non-zero element, and as many
    /// columns as the last non-zero column needs.
    #[must_use]
    pub fn from_dense(dense: &[Vec<f64>]) -> Self {
        let (nrows, ncols) = (dense.len(), dense.first().map_or(0, Vec::len));
        let mut entries = Vec::new();
        for (i, row) in dense.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                if *v != 0.0 {
                    entries.push((j as isize - i as isize, j, *v));
                }
            }
        }
        let mut offsets: Vec<isize> = entries.iter().map(|e| e.0).collect();
        offsets.sort_unstable();
        offsets.dedup();
        let width = entries.iter().map(|e| e.1 + 1).max().unwrap_or(0);
        let mut data = vec![vec![0.0; width]; offsets.len()];
        for (k, j, v) in entries {
            let d = offsets.binary_search(&k).unwrap_or(0);
            data[d][j] = v;
        }
        Self {
            nrows,
            ncols,
            offsets,
            data,
        }
    }

    /// The number of stored elements: every in-bounds position of every stored diagonal, zeros included (as SciPy counts).
    #[must_use]
    pub fn nnz(&self) -> usize {
        let (m, n) = (self.nrows as isize, self.ncols as isize);
        self.offsets
            .iter()
            .map(|&k| if k > 0 { m.min(n - k) } else { (m + k).min(n) }.max(0) as usize)
            .sum()
    }

    /// The dense matrix.
    #[must_use]
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; self.ncols]; self.nrows];
        for (k, &off) in self.offsets.iter().enumerate() {
            for (j, v) in self.data[k].iter().enumerate() {
                let i = j as isize - off;
                if j < self.ncols && i >= 0 && (i as usize) < self.nrows {
                    out[i as usize][j] += v;
                }
            }
        }
        out
    }

    /// `A.tocsr()`.
    #[must_use]
    pub fn tocsr(&self) -> CsrMatrix {
        CsrMatrix::from_dense(&self.to_dense())
    }

    /// `A.tocoo()` in row-major order.
    #[must_use]
    pub fn tocoo(&self) -> CooMatrix {
        self.tocsr().tocoo()
    }
}

/// `scipy.sparse.lil_matrix`: for each row the sorted column indices and the values.
#[derive(Clone, Debug, PartialEq)]
pub struct LilMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// The column indices of each row, ascending.
    pub rows: Vec<Vec<usize>>,
    /// The values of each row.
    pub data: Vec<Vec<f64>>,
}

impl LilMatrix {
    /// The list-of-lists form of a dense matrix.
    #[must_use]
    pub fn from_dense(dense: &[Vec<f64>]) -> Self {
        let (nrows, ncols) = (dense.len(), dense.first().map_or(0, Vec::len));
        let mut rows = vec![Vec::new(); nrows];
        let mut data = vec![Vec::new(); nrows];
        for (i, row) in dense.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                if *v != 0.0 {
                    rows[i].push(j);
                    data[i].push(*v);
                }
            }
        }
        Self {
            nrows,
            ncols,
            rows,
            data,
        }
    }

    /// The number of stored elements.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.rows.iter().map(Vec::len).sum()
    }

    /// The element `(i, j)`.
    ///
    /// # Errors
    /// `IndexError`-like `ValueError` outside the matrix.
    pub fn get(&self, i: usize, j: usize) -> Result<f64> {
        if i >= self.nrows || j >= self.ncols {
            return Err(value_error("index out of bounds"));
        }
        Ok(self.rows[i]
            .binary_search(&j)
            .map_or(0.0, |k| self.data[i][k]))
    }

    /// Sets the element `(i, j)`; a zero removes it.
    ///
    /// # Errors
    /// `ValueError` outside the matrix.
    pub fn set(&mut self, i: usize, j: usize, value: f64) -> Result<()> {
        if i >= self.nrows || j >= self.ncols {
            return Err(value_error("index out of bounds"));
        }
        match self.rows[i].binary_search(&j) {
            Ok(k) if value == 0.0 => {
                self.rows[i].remove(k);
                self.data[i].remove(k);
            }
            Ok(k) => self.data[i][k] = value,
            Err(k) if value != 0.0 => {
                self.rows[i].insert(k, j);
                self.data[i].insert(k, value);
            }
            Err(_) => {}
        }
        Ok(())
    }

    /// The dense matrix.
    #[must_use]
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; self.ncols]; self.nrows];
        for i in 0..self.nrows {
            for (j, v) in self.rows[i].iter().zip(&self.data[i]) {
                out[i][*j] = *v;
            }
        }
        out
    }

    /// `A.tocsr()`.
    #[must_use]
    pub fn tocsr(&self) -> CsrMatrix {
        CsrMatrix::from_dense(&self.to_dense())
    }
}

/// `scipy.sparse.dok_matrix`: a dictionary from `(row, column)` to value.
#[derive(Clone, Debug, PartialEq)]
pub struct DokMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// The stored elements, ordered by row then column.
    pub items: BTreeMap<(usize, usize), f64>,
}

impl DokMatrix {
    /// An empty matrix.
    #[must_use]
    pub fn new(nrows: usize, ncols: usize) -> Self {
        Self {
            nrows,
            ncols,
            items: BTreeMap::new(),
        }
    }

    /// The dictionary form of a dense matrix.
    #[must_use]
    pub fn from_dense(dense: &[Vec<f64>]) -> Self {
        let mut m = Self::new(dense.len(), dense.first().map_or(0, Vec::len));
        for (i, row) in dense.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                if *v != 0.0 {
                    m.items.insert((i, j), *v);
                }
            }
        }
        m
    }

    /// The number of stored elements.
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.items.len()
    }

    /// The element `(i, j)`.
    ///
    /// # Errors
    /// `ValueError` outside the matrix.
    pub fn get(&self, i: usize, j: usize) -> Result<f64> {
        if i >= self.nrows || j >= self.ncols {
            return Err(value_error("index out of bounds"));
        }
        Ok(self.items.get(&(i, j)).copied().unwrap_or(0.0))
    }

    /// Sets the element `(i, j)`; a zero removes it.
    ///
    /// # Errors
    /// `ValueError` outside the matrix.
    pub fn set(&mut self, i: usize, j: usize, value: f64) -> Result<()> {
        if i >= self.nrows || j >= self.ncols {
            return Err(value_error("index out of bounds"));
        }
        if value == 0.0 {
            self.items.remove(&(i, j));
        } else {
            self.items.insert((i, j), value);
        }
        Ok(())
    }

    /// The dense matrix.
    #[must_use]
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        let mut out = vec![vec![0.0; self.ncols]; self.nrows];
        for (&(i, j), v) in &self.items {
            out[i][j] = *v;
        }
        out
    }

    /// `A.tocsr()`.
    #[must_use]
    pub fn tocsr(&self) -> CsrMatrix {
        CsrMatrix::from_dense(&self.to_dense())
    }
}

/// `scipy.sparse.bsr_matrix`: dense blocks of `blocksize = (R, C)` at the block coordinates of a CSR pattern.
#[derive(Clone, Debug, PartialEq)]
pub struct BsrMatrix {
    /// Number of rows.
    pub nrows: usize,
    /// Number of columns.
    pub ncols: usize,
    /// The block size.
    pub blocksize: (usize, usize),
    /// Block-row pointers.
    pub indptr: Vec<usize>,
    /// Block-column indices, ascending within a block row.
    pub indices: Vec<usize>,
    /// The blocks, row-major within each block.
    pub data: Vec<Vec<Vec<f64>>>,
}

impl BsrMatrix {
    /// The block form of a dense matrix; a block is stored when any of its elements is non-zero.
    ///
    /// # Errors
    /// `ValueError` unless the block size divides the shape.
    pub fn from_dense(dense: &[Vec<f64>], blocksize: (usize, usize)) -> Result<Self> {
        let (nrows, ncols) = (dense.len(), dense.first().map_or(0, Vec::len));
        let (r, c) = blocksize;
        if r == 0 || c == 0 || !nrows.is_multiple_of(r) || !ncols.is_multiple_of(c) {
            return Err(value_error(
                "invalid blocksize: it must divide the shape of the matrix",
            ));
        }
        let mut indptr = vec![0];
        let (mut indices, mut data) = (Vec::new(), Vec::new());
        for bi in 0..nrows / r {
            for bj in 0..ncols / c {
                let block: Vec<Vec<f64>> = (0..r)
                    .map(|i| (0..c).map(|j| dense[bi * r + i][bj * c + j]).collect())
                    .collect();
                if block.iter().flatten().any(|v| *v != 0.0) {
                    indices.push(bj);
                    data.push(block);
                }
            }
            indptr.push(indices.len());
        }
        Ok(Self {
            nrows,
            ncols,
            blocksize,
            indptr,
            indices,
            data,
        })
    }

    /// The number of stored elements: every element of every stored block, zeros included (as SciPy counts).
    #[must_use]
    pub fn nnz(&self) -> usize {
        self.indices.len() * self.blocksize.0 * self.blocksize.1
    }

    /// The dense matrix.
    #[must_use]
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        let (r, c) = self.blocksize;
        let mut out = vec![vec![0.0; self.ncols]; self.nrows];
        for bi in 0..self.indptr.len() - 1 {
            for k in self.indptr[bi]..self.indptr[bi + 1] {
                for i in 0..r {
                    for j in 0..c {
                        out[bi * r + i][self.indices[k] * c + j] += self.data[k][i][j];
                    }
                }
            }
        }
        out
    }

    /// `A.tocsr()`.
    #[must_use]
    pub fn tocsr(&self) -> CsrMatrix {
        CsrMatrix::from_dense(&self.to_dense())
    }
}
