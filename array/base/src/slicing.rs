use crate::array::BaseArray;
use crate::number::{Indexable, Number};
use crate::slice::{SliceIndex, Slice};

/// Slicing train for `BaseArray`
pub trait Slicing <T: Number> {

    /// Returns a new array containing elements specified by the given indices
    ///
    /// # Arguments
    ///
    /// * `indices` - A slice of `SliceIndex` values specifying which elements to extract
    ///
    /// # Returns
    ///
    /// A new `FortranArray` containing the selected elements
    ///
    /// # Panics
    ///
    /// Panics if:
    /// * The length of `indices` does not match the array shape length
    /// * The slice dimensions are not supported (must be 1D or 2D)
    #[must_use]
    fn get_slice<I: Indexable>(&self, indices: &[SliceIndex<I>]) -> Self
    where
        Self: Sized;

    /// Updates elements in the array at specified indices with given values
    ///
    /// # Arguments
    ///
    /// * `indices` - A slice of `SliceIndex` values specifying which elements to update
    /// * `values` - A slice of values to assign to the specified indices
    ///
    /// # Panics
    ///
    /// Panics if:
    /// * The length of `indices` does not match the array shape length
    /// * The number of values does not match the number of indices to be updated
    /// * The slice dimensions are not supported (must be 1D or 2D)
    fn update_slice<I: Indexable>(&mut self, indices: &[SliceIndex<I>], values: &[T]);
}

impl <T, A> Slicing<T> for A
where
    T: Number,
    A: BaseArray<T>,
{

    fn get_slice<I: Indexable>(&self, indices: &[SliceIndex<I>]) -> Self {
        assert_eq!(self.get_shape().len(), indices.len(), "Indices length must match array shape length");
        let start_index = self.get_start_index().to_usize();

        match indices {
            [SliceIndex::Slice(slice)] => {
                let data = slice.indices().iter().map(|&i|
                    self[i.to_usize()]
                ).collect::<Vec<_>>();
                Self::new(&data, &[data.len()])
            }
            [SliceIndex::Whole] => {
                self.get_slice(&[SliceIndex::Slice(Slice::new(1, self.get_shape()[0]))])
            }
            [SliceIndex::Single(i), SliceIndex::Slice(slice)] => {
                let data = slice.indices().iter().map(|&j| {
                    let (i, j) = (i.to_usize().unwrap_or(start_index), j.to_usize());
                    self[(i, j)]
                }).collect::<Vec<_>>();
                Self::new(&data, &[data.len()])
            }
            [SliceIndex::Slice(slice1), SliceIndex::Single(j)] => {
                let data = slice1.indices().iter().map(|&i| {
                    let (i, j) = (i.to_usize(), j.to_usize().unwrap_or(start_index));
                    self[(i, j)]
                }).collect::<Vec<_>>();
                Self::new(&data, &[data.len()])
            }
            [SliceIndex::Slice(slice1), SliceIndex::Slice(slice2)] => {
                let mut data = Vec::new();
                for j in slice2.indices() {
                    for i in slice1.indices() {
                        let (i, j) = (i.to_usize(), j.to_usize());
                        data.push(self[(i, j)]);
                    }
                }
                Self::new(&data, &[slice1.indices().len(), slice2.indices().len()])
            }
            [SliceIndex::Single(i), SliceIndex::Whole] => {
                self.get_slice(&[
                    SliceIndex::Single(*i),
                    SliceIndex::Slice(Slice::new(I::one(), I::from(self.get_shape()[1]).expect("Failed to convert index"))),
                ])
            }
            [SliceIndex::Whole, SliceIndex::Single(j)] => {
                self.get_slice(&[
                    SliceIndex::Slice(Slice::new(I::one(), I::from(self.get_shape()[0]).expect("Failed to convert index"))),
                    SliceIndex::Single(*j),
                ])
            }
            [SliceIndex::Whole, SliceIndex::Whole] => {
                Self::new(self.get_data(), self.get_shape())
            }
            _ => panic!("Unsupported slice dimensions: {indices:?}"),
        }
    }

    fn update_slice<I: Indexable>(&mut self, indices: &[SliceIndex<I>], values: &[T]) {
        assert_eq!(self.get_shape().len(), indices.len(), "Indices length must match array shape length");
        let start_index = self.get_start_index().to_usize();

        match indices.len() {
            1 => {
                let indices_vec = match &indices[0] {
                    SliceIndex::Single(s) => vec![*s],
                    SliceIndex::Slice(s) => s.indices(),
                    SliceIndex::Whole => (1..=self.get_data().len())
                        .map(|i| I::from(i).expect("Failed to convert index"))
                        .collect(),
                };

                assert_eq!(indices_vec.len(), values.len(), "Mismatch between number of indices and values");
                for (i, &val) in indices_vec.iter().zip(values.iter()) {
                    let i = i.to_usize().unwrap_or(start_index);
                    self[i] = val;
                }
            }
            2 => {
                let row_indices = match &indices[0] {
                    SliceIndex::Single(r) => vec![*r],
                    SliceIndex::Slice(s) => s.indices(),
                    SliceIndex::Whole => (1..=self.get_shape()[0])
                        .map(|i| I::from(i).expect("Failed to convert index"))
                        .collect(),
                };
                let col_indices = match &indices[1] {
                    SliceIndex::Single(c) => vec![*c],
                    SliceIndex::Slice(s) => s.indices(),
                    SliceIndex::Whole => (1..=self.get_shape()[1])
                        .map(|i| I::from(i).expect("Failed to convert index"))
                        .collect(),
                };

                let total_indices = row_indices.len() * col_indices.len();
                assert_eq!(total_indices, values.len(), "Mismatch between number of indices and values");

                for ((&row, col), &val) in row_indices
                    .iter()
                    .cycle()
                    .zip(col_indices.iter().flat_map(|&c| std::iter::repeat_n(c, row_indices.len())))
                    .zip(values.iter())
                {
                    let (row, col) = (row.to_usize(), col.to_usize());
                    self[(row, col)] = val;
                }
            }
            _ => panic!("Unsupported slice dimensions: {indices:?}"),
        }
    }
}
