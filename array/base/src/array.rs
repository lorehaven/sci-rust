use crate::{indexing, masking, number, slicing};
use crate::number::Indexable;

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
pub trait BaseArray<T: number::Number>: Clone
+ std::fmt::Debug + std::fmt::Display
+ indexing::Indexing<T> + masking::Masking<T> + slicing::Slicing<T>
+ std::ops::Index<usize, Output = T>
+ std::ops::Index<(usize, usize), Output = T>
+ std::ops::IndexMut<usize, Output = T>
+ std::ops::IndexMut<(usize, usize), Output = T> {

    /// create a new array
    fn new(data: &[T], shape: &[usize]) -> Self;

    /// create a new empty array
    fn empty() -> Self;

    /// get `data` vector
    fn get_data(&self) -> &[T];

    /// get mutable `data` vector
    fn get_data_mut(&mut self) -> &mut [T];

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

    /// get `is_empty` value
    fn is_empty(&self) -> bool {
        self.get_data().is_empty()
    }

    /// get array length value
    #[must_use]
    fn flatten(&self) -> Self {
        Self::new(self.get_data(), &[self.len()])
    }
}
