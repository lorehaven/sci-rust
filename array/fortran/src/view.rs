//! Borrowed matrix views: a sub-matrix of a [`FortranArray`] (or of any slice)
//! addressed with the same 1-based `(row, column)` indexing, without copying.
//!
//! Fortran hands a callee `A(i, j)` as a bare pointer and a leading dimension.
//! A view is the safe equivalent: a slice that starts at the sub-matrix's
//! `(1, 1)` and runs to the end of its storage, plus the leading dimension.
//! Indexing is `data[(i - 1) + (j - 1) * ld]`, so a view costs nothing to make
//! and nothing to pass down a recursion.
//!
//! Two sub-matrices of one array can be borrowed mutably together when they
//! occupy disjoint *columns*: [`MatMut::split_cols_at_mut`] returns both halves
//! of a column split. Blocks that share columns interleave in memory, so no
//! pair of slices can describe them; those need a copy of the smaller block.

use base_array::prelude::*;

use crate::array::FortranArray;

/// A shared view of a `rows × cols` matrix with leading dimension `ld`.
#[derive(Clone, Copy, Debug)]
pub struct MatRef<'a, N> {
    data: &'a [N],
    ld: usize,
    rows: usize,
    cols: usize,
}

/// A mutable view of a `rows × cols` matrix with leading dimension `ld`.
#[derive(Debug)]
pub struct MatMut<'a, N> {
    data: &'a mut [N],
    ld: usize,
    rows: usize,
    cols: usize,
}

impl<'a, N: Number> MatRef<'a, N> {
    /// A view over `data`, whose first element is `A(1, 1)`.
    #[must_use]
    pub const fn new(data: &'a [N], ld: usize, rows: usize, cols: usize) -> Self {
        Self {
            data,
            ld,
            rows,
            cols,
        }
    }

    /// The storage from `A(1, 1)` to the end.
    #[inline]
    #[must_use]
    pub const fn get_data(&self) -> &'a [N] {
        self.data
    }

    /// The number of elements from `A(1, 1)` to the end of the storage.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the storage from `A(1, 1)` on is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The leading dimension.
    #[inline]
    #[must_use]
    pub const fn ld(&self) -> usize {
        self.ld
    }

    /// The number of rows.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The number of columns.
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// The `rows × cols` sub-matrix whose `(1, 1)` is this view's `(i, j)`.
    ///
    /// # Panics
    /// If `(i, j)` lies beyond the storage.
    #[must_use]
    pub fn sub(&self, i: usize, j: usize, rows: usize, cols: usize) -> Self {
        Self {
            data: &self.data[(i - 1) + (j - 1) * self.ld..],
            ld: self.ld,
            rows,
            cols,
        }
    }

    /// A compact copy.
    #[must_use]
    pub fn to_array(&self) -> FortranArray<N> {
        let mut v = Vec::with_capacity(self.rows * self.cols);
        for j in 0..self.cols {
            v.extend_from_slice(&self.data[j * self.ld..j * self.ld + self.rows]);
        }
        if v.is_empty() {
            return FortranArray::new(&[N::zero()], &[1, 1]);
        }
        FortranArray::from_vec(v, &[self.rows, self.cols])
    }
}

impl<'a, N: Number> MatMut<'a, N> {
    /// A mutable view over `data`, whose first element is `A(1, 1)`.
    #[must_use]
    pub const fn new(data: &'a mut [N], ld: usize, rows: usize, cols: usize) -> Self {
        Self {
            data,
            ld,
            rows,
            cols,
        }
    }

    /// The storage from `A(1, 1)` to the end.
    #[inline]
    #[must_use]
    pub const fn get_data(&self) -> &[N] {
        self.data
    }

    /// The storage from `A(1, 1)` to the end, mutably.
    #[inline]
    pub const fn get_data_mut(&mut self) -> &mut [N] {
        self.data
    }

    /// The number of elements from `A(1, 1)` to the end of the storage.
    #[inline]
    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    /// Whether the storage from `A(1, 1)` on is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The leading dimension.
    #[inline]
    #[must_use]
    pub const fn ld(&self) -> usize {
        self.ld
    }

    /// The number of rows.
    #[inline]
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// The number of columns.
    #[inline]
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// A shared view of the same elements.
    #[inline]
    #[must_use]
    pub const fn as_ref(&self) -> MatRef<'_, N> {
        MatRef {
            data: self.data,
            ld: self.ld,
            rows: self.rows,
            cols: self.cols,
        }
    }

    /// A shorter-lived mutable view, to pass on without giving this one up.
    #[inline]
    pub const fn rb_mut(&mut self) -> MatMut<'_, N> {
        MatMut {
            data: self.data,
            ld: self.ld,
            rows: self.rows,
            cols: self.cols,
        }
    }

    /// The `rows × cols` sub-matrix whose `(1, 1)` is this view's `(i, j)`.
    ///
    /// # Panics
    /// If `(i, j)` lies beyond the storage.
    pub fn sub_mut(&mut self, i: usize, j: usize, rows: usize, cols: usize) -> MatMut<'_, N> {
        MatMut {
            data: &mut self.data[(i - 1) + (j - 1) * self.ld..],
            ld: self.ld,
            rows,
            cols,
        }
    }

    /// Splits into columns `1..=k` and the rest: two disjoint mutable views.
    ///
    /// # Panics
    /// If `k` exceeds the number of columns.
    pub fn split_cols_at_mut(&mut self, k: usize) -> (MatMut<'_, N>, MatMut<'_, N>) {
        assert!(k <= self.cols, "column split {k} beyond {}", self.cols);
        let at = (k * self.ld).min(self.data.len());
        let (head, tail) = self.data.split_at_mut(at);
        (
            MatMut {
                data: head,
                ld: self.ld,
                rows: self.rows,
                cols: k,
            },
            MatMut {
                data: tail,
                ld: self.ld,
                rows: self.rows,
                cols: self.cols - k,
            },
        )
    }
}

macro_rules! impl_view_index {
    ($t:ty) => {
        // a single index addresses the storage as a vector, 1-based
        impl<N: Number> std::ops::Index<$t> for MatRef<'_, N> {
            type Output = N;
            #[inline]
            #[allow(clippy::cast_sign_loss)]
            fn index(&self, i: $t) -> &N {
                &self.data[(i as usize).wrapping_sub(1)]
            }
        }
        impl<N: Number> std::ops::Index<$t> for MatMut<'_, N> {
            type Output = N;
            #[inline]
            #[allow(clippy::cast_sign_loss)]
            fn index(&self, i: $t) -> &N {
                &self.data[(i as usize).wrapping_sub(1)]
            }
        }
        impl<N: Number> std::ops::IndexMut<$t> for MatMut<'_, N> {
            #[inline]
            #[allow(clippy::cast_sign_loss)]
            fn index_mut(&mut self, i: $t) -> &mut N {
                &mut self.data[(i as usize).wrapping_sub(1)]
            }
        }
        impl<N: Number> std::ops::Index<($t, $t)> for MatRef<'_, N> {
            type Output = N;
            #[inline]
            #[allow(clippy::cast_sign_loss)]
            fn index(&self, (i, j): ($t, $t)) -> &N {
                &self.data[(i as usize)
                    .wrapping_sub(1)
                    .wrapping_add((j as usize).wrapping_sub(1).wrapping_mul(self.ld))]
            }
        }
        impl<N: Number> std::ops::Index<($t, $t)> for MatMut<'_, N> {
            type Output = N;
            #[inline]
            #[allow(clippy::cast_sign_loss)]
            fn index(&self, (i, j): ($t, $t)) -> &N {
                &self.data[(i as usize)
                    .wrapping_sub(1)
                    .wrapping_add((j as usize).wrapping_sub(1).wrapping_mul(self.ld))]
            }
        }
        impl<N: Number> std::ops::IndexMut<($t, $t)> for MatMut<'_, N> {
            #[inline]
            #[allow(clippy::cast_sign_loss)]
            fn index_mut(&mut self, (i, j): ($t, $t)) -> &mut N {
                &mut self.data[(i as usize)
                    .wrapping_sub(1)
                    .wrapping_add((j as usize).wrapping_sub(1).wrapping_mul(self.ld))]
            }
        }
    };
}

impl_view_index!(i32);
impl_view_index!(usize);

impl<N: Number> FortranArray<N> {
    /// The whole array as a matrix view, with the array's first dimension as
    /// leading dimension (a vector is a single column; the leading dimension is
    /// at least 1, as `LDA` must be, even for an empty array). The view is
    /// 1-based whatever lower bounds the array declares.
    #[must_use]
    pub fn as_mat(&self) -> MatRef<'_, N> {
        let (rows, cols) = self.mat_dims();
        MatRef::new(self.get_data(), rows.max(1), rows, cols)
    }

    /// The whole array as a mutable matrix view.
    pub fn as_mat_mut(&mut self) -> MatMut<'_, N> {
        let (rows, cols) = self.mat_dims();
        MatMut::new(self.get_data_mut(), rows.max(1), rows, cols)
    }

    fn mat_dims(&self) -> (usize, usize) {
        let shape = self.get_shape();
        let ld = shape.first().copied().unwrap_or(1);
        let cols = shape.get(1).copied().unwrap_or(1);
        (ld, cols)
    }
}

/// Anything that can be read as a matrix: an array or a view.
///
/// Kernels take `&impl AsMat<N>` so one body serves callers holding a whole
/// [`FortranArray`] and callers holding a sub-matrix view.
pub trait AsMat<N: Number> {
    /// The matrix view.
    fn as_mat(&self) -> MatRef<'_, N>;
}

/// Anything that can be written as a matrix: an array or a mutable view.
pub trait AsMatMut<N: Number> {
    /// The mutable matrix view.
    fn as_mat_mut(&mut self) -> MatMut<'_, N>;
}

impl<N: Number> AsMat<N> for FortranArray<N> {
    fn as_mat(&self) -> MatRef<'_, N> {
        Self::as_mat(self)
    }
}

impl<N: Number> AsMat<N> for MatRef<'_, N> {
    fn as_mat(&self) -> MatRef<'_, N> {
        *self
    }
}

impl<N: Number> AsMat<N> for MatMut<'_, N> {
    fn as_mat(&self) -> MatRef<'_, N> {
        self.as_ref()
    }
}

impl<N: Number> AsMatMut<N> for FortranArray<N> {
    fn as_mat_mut(&mut self) -> MatMut<'_, N> {
        Self::as_mat_mut(self)
    }
}

impl<N: Number> AsMatMut<N> for MatMut<'_, N> {
    fn as_mat_mut(&mut self) -> MatMut<'_, N> {
        self.rb_mut()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use super::*;

    fn a() -> FortranArray<f64> {
        // 3 x 3, A(i, j) = 10 i + j
        let mut v = vec![];
        for j in 1..=3 {
            for i in 1..=3 {
                v.push(f64::from(10 * i + j));
            }
        }
        FortranArray::from_vec(v, &[3, 3])
    }

    #[test]
    fn indexing_is_one_based_and_column_major() {
        let a = a();
        let m = a.as_mat();
        assert_eq!(m[(2, 3)], 23.0);
        assert_eq!(m[(3_usize, 1_usize)], 31.0);
    }

    #[test]
    fn a_sub_view_shifts_the_origin() {
        let a = a();
        let s = a.as_mat().sub(2, 2, 2, 2);
        assert_eq!(s[(1, 1)], 22.0);
        assert_eq!(s[(2, 2)], 33.0);
        assert_eq!(s.to_array().get_data(), &[22.0, 32.0, 23.0, 33.0]);
    }

    #[test]
    fn column_split_borrows_disjoint_halves() {
        let mut a = a();
        let mut m = a.as_mat_mut();
        let (mut left, mut right) = m.split_cols_at_mut(1);
        left[(1, 1)] = -1.0;
        right[(3, 2)] = -2.0;
        assert_eq!(a[(1, 1)], -1.0);
        assert_eq!(a[(3, 3)], -2.0);
    }
}
