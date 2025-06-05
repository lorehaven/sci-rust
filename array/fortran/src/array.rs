use base_array::prelude::*;

/// A representation of a 1D or 2D array with Fortran-style memory layout.
///
/// The struct stores array data as a contiguous vector of f64 values and maintains
/// shape information for multidimensional indexing. Supports arrays of up to 2 dimensions.
///
/// # Fields
/// * `data` - Vector storing the array elements in column-major (Fortran) order
/// * `shape` - Vector containing the dimensions of the array (1 or 2 elements)
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct FortranArray<T: Number> {
    data: Vec<T>,
    shape: Vec<usize>,
}

impl <T: Number> BaseArray<T> for FortranArray<T> {

    fn new(data: &[T], shape: &[usize]) -> Self {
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

    fn get_data(&self) -> &[T] {
        &self.data
    }

    fn get_data_mut(&mut self) -> &mut [T] {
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
