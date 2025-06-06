use base_array::prelude::*;

/// A representation of a 1D or 2D Fortran-style array.
///
/// # Fields
/// * `data` - Vector storing the array elements in column-major (Fortran) order
/// * `shape` - Vector containing the dimensions of the array (1 or 2 elements)
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FortranArray<N: Number> {
    data: Vec<N>,
    shape: Vec<usize>,
}

impl <N: Number> BaseArray<N> for FortranArray<N> {

    fn new(data: &[N], shape: &[usize]) -> Self {
        Self {
            data: data.to_vec(),
            shape: shape.to_vec(),
        }
    }

    fn empty() -> Self {
        Self {
            data: vec![],
            shape: vec![0],
        }
    }

    fn get_data(&self) -> &[N] {
        &self.data
    }

    fn get_data_mut(&mut self) -> &mut [N] {
        &mut self.data
    }

    fn get_shape(&self) -> &[usize] {
        &self.shape
    }

    fn get_start_index(&self) -> impl Indexable {
        1
    }

    fn get_row_col_order(&self) -> RowColOrder {
        RowColOrder::Col
    }
}
