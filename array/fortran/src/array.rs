use base_array::prelude::*;

/// A representation of a 1D or 2D Fortran-style array.
///
/// # Fields
/// * `data` - Vector storing the array elements in column-major (Fortran) order
/// * `shape` - Vector containing the dimensions of the array (1 or 2 elements)
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FortranArray<N: Number> {
    data: Vec<N>,
    /// Extents, stored inline: arrays here have one or two (tests use up to three), so there is no
    /// second allocation per array.
    shape: [usize; 4],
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
        Self { data, shape, ndim }
    }
}

impl<N: Number> BaseArray<N> for FortranArray<N> {
    fn new(data: &[N], shape: &[usize]) -> Self {
        let (shape, ndim) = pack_shape(shape);
        Self {
            data: data.to_vec(),
            shape,
            ndim,
        }
    }

    fn empty() -> Self {
        Self {
            data: vec![],
            shape: [0; 4],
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

    fn get_row_col_order(&self) -> RowColOrder {
        RowColOrder::Col
    }
}
