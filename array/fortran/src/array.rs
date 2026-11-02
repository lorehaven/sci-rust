use base_array::prelude::*;

/// A Fortran array: elements in column-major *array element order*, one to four dimensions, each
/// with its own lower bound and extent.
///
/// # Fortran semantics
///
/// * **Subscripts** run from the declared lower bound (`A(1:N)` by default, `A(0:N)` through
///   [`with_bounds`](Self::with_bounds)) and `A(I, J)` is element `(I - lb1) + (J - lb2) * extent1`
///   of the storage. A subscript is checked against its lower bound and the resulting position
///   against the storage, not against its own extent: reading `A(extent1 + 1, 1)` reaches the
///   first element of the next column, which is how a leading dimension larger than the row count
///   (`A(LDA, *)`) works.
/// * **Sequence association**: a single subscript on an array of any rank counts elements in array
///   element order, starting at 1. A rank-1 array uses its own lower bound instead.
/// * **Zero-size arrays** are allowed: an extent of 0 (an upper bound below the lower bound) holds
///   no elements.
/// * **Dummy arguments** do not take the actual array's shape. A routine that declares `A(LDA, *)`
///   addresses the storage with its own leading dimension, which is what [`MatRef`] and
///   [`MatMut`](crate::view::MatMut) are: views with an explicit leading dimension, always
///   1-based.
///
/// [`MatRef`]: crate::view::MatRef
///
/// # Fields
/// * `data` - Vector storing the array elements in column-major (Fortran) order
/// * `shape` - The extent of each dimension (1 to 4 of them)
/// * `lower` - The lower bound of each dimension
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FortranArray<N: Number> {
    data: Vec<N>,
    /// Extents, stored inline: arrays here have one or two (tests use up to three), so there is no
    /// second allocation per array.
    shape: [usize; 4],
    /// Lower bounds, all 1 unless declared otherwise.
    lower: [isize; 4],
    ndim: usize,
}

/// Packs `shape` (one or two extents) into the inline form.
fn pack_shape(shape: &[usize]) -> ([usize; 4], usize) {
    assert!(
        shape.len() <= 4,
        "a FortranArray has at most four dimensions, got {}",
        shape.len()
    );
    let mut s = [0usize; 4];
    s[..shape.len()].copy_from_slice(shape);
    (s, shape.len())
}

impl<N: Number> FortranArray<N> {
    /// Builds an array that takes ownership of `data` (column-major), without
    /// the copy [`BaseArray::new`] makes.
    ///
    /// `data.len()` must equal the product of `shape`.
    #[must_use]
    pub fn from_vec(data: Vec<N>, shape: &[usize]) -> Self {
        let (shape, ndim) = pack_shape(shape);
        Self {
            data,
            shape,
            lower: [1; 4],
            ndim,
        }
    }

    /// Builds an array from declared bounds, `(lower, upper)` per dimension as in
    /// `DIMENSION A(0:N, -1:M)`. An upper bound below the lower bound gives an extent of 0.
    ///
    /// # Panics
    ///
    /// Panics if there are more than four dimensions or `data.len()` is not the product of the
    /// extents.
    #[must_use]
    pub fn with_bounds(data: Vec<N>, bounds: &[(isize, isize)]) -> Self {
        let extents: Vec<usize> = bounds
            .iter()
            .map(|&(lo, hi)| (hi - lo + 1).max(0).unsigned_abs())
            .collect();
        assert_eq!(
            data.len(),
            extents.iter().product::<usize>(),
            "data length must equal the product of the extents"
        );
        let mut array = Self::from_vec(data, &extents);
        for (slot, &(lo, _)) in array.lower.iter_mut().zip(bounds) {
            *slot = lo;
        }
        array
    }

    /// The lower bound of each dimension.
    #[must_use]
    pub fn lower_bounds(&self) -> &[isize] {
        &self.lower[..self.ndim]
    }

    /// The upper bound of each dimension (`lower + extent - 1`).
    ///
    /// # Panics
    ///
    /// Panics if an extent does not fit `isize`.
    #[must_use]
    pub fn upper_bounds(&self) -> Vec<isize> {
        self.lower_bounds()
            .iter()
            .zip(self.get_shape())
            .map(|(&lo, &n)| lo + isize::try_from(n).expect("extent fits isize") - 1)
            .collect()
    }

    /// Re-declares the lower bounds, keeping extents and storage.
    ///
    /// # Panics
    ///
    /// Panics if `lower` does not give one bound per dimension.
    pub fn set_lower_bounds(&mut self, lower: &[isize]) {
        assert_eq!(lower.len(), self.ndim, "one lower bound per dimension");
        self.lower[..self.ndim].copy_from_slice(lower);
    }

    /// Flat position for one subscript (sequence association; a rank-1 array uses its own lower
    /// bound).
    #[inline]
    pub(crate) fn position1(&self, i: isize) -> usize {
        let first = if self.ndim == 1 { self.lower[0] } else { 1 };
        checked(i, first, 0)
    }

    /// Flat position for the two subscripts of a rank-2 array.
    #[inline]
    pub(crate) fn position2(&self, i: isize, j: isize) -> usize {
        checked(i, self.lower[0], 0) + checked(j, self.lower[1], 1) * self.shape[0]
    }

    /// Flat position of the element with subscripts `idx`: one subscript per dimension, or a
    /// single one (sequence association).
    ///
    /// # Panics
    ///
    /// Panics if the number of subscripts is neither 1 nor the rank, or a subscript is below its
    /// lower bound.
    #[inline]
    #[must_use]
    pub fn position(&self, idx: &[isize]) -> usize {
        if let [i] = *idx {
            return self.position1(i);
        }
        if idx.len() != self.ndim {
            wrong_rank(idx.len());
        }
        let mut stride = 1usize;
        let mut at = 0usize;
        for (d, &i) in idx.iter().enumerate() {
            at += checked(i, self.lower[d], d) * stride;
            stride *= self.shape[d];
        }
        at
    }
}

/// `i - lower` as a position.
///
/// A subscript below its lower bound is reported in debug builds; in release builds it wraps to
/// a huge position that the bounds check on the storage rejects (for one subscript and for the
/// last dimension), as a reference BLAS has no such check at all.
#[inline]
fn checked(i: isize, lower: isize, dim: usize) -> usize {
    if cfg!(debug_assertions) && i < lower {
        below_lower_bound(i, lower, dim);
    }
    i.wrapping_sub(lower).cast_unsigned()
}

/// The failure path of [`checked`], kept out of line so the check inlines small.
#[cold]
#[inline(never)]
fn below_lower_bound(i: isize, lower: isize, dim: usize) -> ! {
    panic!("Index at dimension {dim} must be at least {lower}, got {i}")
}

/// Panics unless the array has `rank` dimensions (out of line, like [`below_lower_bound`]).
#[cold]
#[inline(never)]
pub(crate) fn wrong_rank(rank: usize) -> ! {
    panic!("{}", rank_message(rank))
}

/// The panic text for a subscript list whose length is not the rank.
pub(crate) fn rank_message(n: usize) -> String {
    match n {
        2 => "(Indexable, Indexable) index can only be used on 2D arrays".to_string(),
        _ => format!("{n}-D index can only be used on {n}-D arrays"),
    }
}

impl<N: Number> BaseArray<N> for FortranArray<N> {
    fn new(data: &[N], shape: &[usize]) -> Self {
        let (shape, ndim) = pack_shape(shape);
        Self {
            data: data.to_vec(),
            shape,
            lower: [1; 4],
            ndim,
        }
    }

    fn empty() -> Self {
        Self {
            data: vec![],
            shape: [0; 4],
            lower: [1; 4],
            ndim: 1,
        }
    }

    #[inline]
    fn get_data(&self) -> &[N] {
        &self.data
    }

    #[inline]
    fn get_data_mut(&mut self) -> &mut [N] {
        &mut self.data
    }

    #[inline]
    fn get_shape(&self) -> &[usize] {
        &self.shape[..self.ndim]
    }

    fn get_start_index(&self) -> impl Indexable {
        1
    }

    fn lower_bound(&self, dim: usize) -> isize {
        self.lower[dim]
    }

    fn offset_of(&self, idx: &[isize]) -> usize {
        self.position(idx)
    }

    fn get_row_col_order(&self) -> RowColOrder {
        RowColOrder::Col
    }
}
