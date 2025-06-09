use base_array::prelude::*;

/// A representation of a Python-style array.
///
/// # Fields
/// * `data` - Vector storing the array elements in row-major order
/// * `shape` - Vector containing the dimensions of the array
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PythonArray<E: Element> {
    pub(crate) data: Vec<E>,
    pub(crate) shape: Vec<usize>,
}

/// Base Python-style array trait.
pub trait BasePythonArray<E: Element>: BaseArray<E> {}

impl <E: Element> BasePythonArray<E> for PythonArray<E> {}

impl <E: Element> BaseArray<E> for PythonArray<E> {

    fn new(data: &[E], shape: &[usize]) -> Self {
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

    fn get_data(&self) -> &[E] {
        &self.data
    }

    fn get_data_mut(&mut self) -> &mut [E] {
        &mut self.data
    }

    fn get_shape(&self) -> &[usize] {
        &self.shape
    }

    fn get_start_index(&self) -> impl Indexable {
        0
    }

    fn get_row_col_order(&self) -> RowColOrder {
        RowColOrder::Row
    }
}
