use crate::element::Indexable;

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

impl<I: Indexable> Slice<I> {
    #[must_use]
    /// Creates a new `Slice` with the given start and end indices, using a default step size of 1
    pub fn new(start: I, end: I) -> Self {
        Self {
            start,
            end,
            step: I::one(),
        }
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
            current += self.step;
        }
        result
    }
}

#[derive(Debug)]
/// Represents different types of indices that can be used to access elements in a Fortran array
pub enum SliceIndex<I: Indexable> {
    /// A single index value
    Single(I),
    /// A slice of indices with start, end, and step values
    Slice(Slice<I>),
    /// Represents the entire dimension of an array
    Whole,
}
