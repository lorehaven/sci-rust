use crate::FortranArray;
use crate::number::{Indexable, Number};

#[derive(Debug, Clone, Copy)]
/// Represents a slice with start, end, and step values for array indexing
pub struct Slice<I: Indexable> {
    /// Starting index of the slice (inclusive)
    pub start: I,
    /// Ending index of the slice (inclusive)
    pub end: I,
    /// Step size between elements in the slice
    pub step: I,
}

impl <I: Indexable> Slice<I> {
    #[must_use]
    /// Creates a new `Slice` with the given start and end indices, using a default step size of 1
    pub fn new(start: I, end: I) -> Self {
        Self { start, end, step: I::one() }
    }

    #[must_use]
    /// Creates a new `Slice` with the given start and end indices, and a specified step size
    pub const fn with_step(start: I, end: I, step: I) -> Self {
        Self { start, end, step }
    }

    #[must_use]
    /// Returns a vector containing all indices in the slice based on start, end, and step values
    pub fn indices(&self) -> Vec<I> {
        let mut result = Vec::new();
        let mut current = self.start;
        while current <= self.end {
            result.push(current);
            current = current + self.step;
        }
        result
    }
}

#[derive(Debug)]
/// Represents different types of indices that can be used to access elements in a Fortran array
pub enum FortranIndex<I: Indexable> {
    /// A single index value
    Single(I),
    /// A slice of indices with start, end, and step values
    Slice(Slice<I>),
    /// Represents the entire dimension of an array
    Whole,
}

impl <T: Number> FortranArray<T> {
    #[must_use]
    /// Returns a new array containing elements specified by the given indices
    /// 
    /// # Arguments
    /// 
    /// * `indices` - A slice of `FortranIndex` values specifying which elements to extract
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
    pub fn get_slice<I: Indexable>(&self, indices: &[FortranIndex<I>]) -> Self {
        assert_eq!(self.shape.len(), indices.len(), "Indices length must match array shape length");

        match indices {
            [FortranIndex::Slice(slice)] => {
                let data = slice.indices().iter().map(|&i| self[i]).collect::<Vec<_>>();
                Self::new(&data, &[data.len()])
            }
            [FortranIndex::Whole] => {
                self.get_slice(&[FortranIndex::Slice(Slice::new(1, self.shape[0]))])
            }
            [FortranIndex::Single(i), FortranIndex::Slice(slice)] => {
                let data = slice.indices().iter().map(|&j| self[(*i, j)]).collect::<Vec<_>>();
                Self::new(&data, &[data.len()])
            }
            [FortranIndex::Slice(slice1), FortranIndex::Single(j)] => {
                let data = slice1.indices().iter().map(|&i| self[(i, *j)]).collect::<Vec<_>>();
                Self::new(&data, &[data.len()])
            }
            [FortranIndex::Slice(slice1), FortranIndex::Slice(slice2)] => {
                let mut data = Vec::new();
                for j in slice2.indices() {
                    for i in slice1.indices() {
                        data.push(self[(i, j)]);
                    }
                }
                Self::new(&data, &[slice1.indices().len(), slice2.indices().len()])
            }
            [FortranIndex::Single(i), FortranIndex::Whole] => {
                self.get_slice(&[FortranIndex::Single(*i), FortranIndex::Slice(Slice::new(I::one(), I::from(self.shape[1]).expect("Failed to convert index")))])
            }
            [FortranIndex::Whole, FortranIndex::Single(j)] => {
                self.get_slice(&[FortranIndex::Slice(Slice::new(I::one(), I::from(self.shape[0]).expect("Failed to convert index"))), FortranIndex::Single(*j)])
            }
            [FortranIndex::Whole, FortranIndex::Whole] => {
                Self::new(&self.data, &self.shape)
            }
            _ => panic!("Unsupported slice dimensions: {indices:?}"),
        }
    }

    /// Updates elements in the array at specified indices with given values
    /// 
    /// # Arguments
    /// 
    /// * `indices` - A slice of `FortranIndex` values specifying which elements to update
    /// * `values` - A slice of values to assign to the specified indices
    /// 
    /// # Panics
    /// 
    /// Panics if:
    /// * The length of `indices` does not match the array shape length
    /// * The number of values does not match the number of indices to be updated
    /// * The slice dimensions are not supported (must be 1D or 2D)
    pub fn update_slice<I: Indexable>(&mut self, indices: &[FortranIndex<I>], values: &[T]) {
        assert_eq!(self.shape.len(), indices.len(), "Indices length must match array shape length");

        match indices.len() {
            1 => {
                let indices_vec = match &indices[0] {
                    FortranIndex::Single(s) => vec![*s],
                    FortranIndex::Slice(s) => s.indices(),
                    FortranIndex::Whole => (1..=self.len())
                        .map(|i| I::from(i).expect("Failed to convert index"))
                        .collect(),
                };

                assert_eq!(indices_vec.len(), values.len(), "Mismatch between number of indices and values");
                for (i, &val) in indices_vec.iter().zip(values.iter()) {
                    self[*i] = val;
                }
            }
            2 => {
                let row_indices = match &indices[0] {
                    FortranIndex::Single(r) => vec![*r],
                    FortranIndex::Slice(s) => s.indices(),
                    FortranIndex::Whole => (1..=self.shape[0])
                        .map(|i| I::from(i).expect("Failed to convert index"))
                        .collect(),
                };
                let col_indices = match &indices[1] {
                    FortranIndex::Single(c) => vec![*c],
                    FortranIndex::Slice(s) => s.indices(),
                    FortranIndex::Whole => (1..=self.shape[1])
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
                    self[(row, col)] = val;
                }
            }
            _ => panic!("Unsupported slice dimensions: {indices:?}"),
        }
    }
}
