use crate::element::{Element, Indexable};

/// Specifies the order of iteration or storage in array operations
///
/// This enum determines whether operations should be performed in row-major
/// or column-major order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowColOrder {
    /// Column-major order
    Col,
    /// Row-major order
    Row,
}

/// A trait representing a base array
///
/// # Fields
/// * `data` - Vector storing the array elements
/// * `shape` - Vector containing the dimensions of the array
pub trait BaseArray<E: Element>:
    Clone
    + std::fmt::Debug
    + std::fmt::Display
    + std::ops::Index<usize, Output = E>
    + std::ops::Index<(usize, usize), Output = E>
    + std::ops::IndexMut<usize, Output = E>
    + std::ops::IndexMut<(usize, usize), Output = E>
{
    /// create a new array
    fn new(data: &[E], shape: &[usize]) -> Self;

    /// create a new empty array
    fn empty() -> Self;

    /// get `data` vector
    fn get_data(&self) -> &[E];

    /// get mutable `data` vector
    fn get_data_mut(&mut self) -> &mut [E];

    /// get `shape` vector
    fn get_shape(&self) -> &[usize];

    /// get `start_index` value
    fn get_start_index(&self) -> impl Indexable;

    /// get `row_col_order` value
    fn get_row_col_order(&self) -> RowColOrder;

    /// get array length value
    fn len(&self) -> usize {
        self.get_data().len()
    }

    /// get array dimension
    fn ndim(&self) -> usize {
        self.get_shape().len()
    }

    /// check if an array is empty
    fn is_empty(&self) -> bool {
        self.get_data().is_empty()
    }

    /// get array length value
    #[must_use]
    fn flatten(&self) -> Self {
        Self::new(self.get_data(), &[self.len()])
    }
}
