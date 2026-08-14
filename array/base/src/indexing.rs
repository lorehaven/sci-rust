use crate::prelude::*;

/// Indexing train for `BaseArray`
pub trait Indexing<N: Number> {
    /// Returns the value at the given index in the array.
    ///
    /// # Arguments
    ///
    /// * `idx` - A slice of indices, must be either 1D or 2D
    ///
    /// # Panics
    ///
    /// Panics if the index dimension doesn't match the array dimension (not 1D or 2D)
    fn get<I: Indexable>(&self, idx: &[I]) -> N;

    /// Returns a mutable reference to the value at the given index in the array.
    ///
    /// # Arguments
    ///
    /// * `idx` - A slice of indices, must be either 1D or 2D
    ///
    /// # Panics
    ///
    /// Panics if the index dimension doesn't match the array dimension (not 1D or 2D)
    fn get_mut<I: Indexable>(&mut self, idx: &[I]) -> &mut N;
}

impl<N, A> Indexing<N> for A
where
    N: Number,
    A: BaseArray<N>,
{
    fn get<I: Indexable>(&self, idx: &[I]) -> N {
        let start_index = self.get_start_index().to_usize();
        validate_indices(idx, start_index);

        match format_indices(idx).as_slice() {
            [i] => self[*i],
            [i, j] => self[(*i, *j)],
            _ => panic!(
                "Expected 1D or 2D index, but got {}-D index: {:?}",
                idx.len(),
                idx
            ),
        }
    }

    fn get_mut<I: Indexable>(&mut self, idx: &[I]) -> &mut N {
        let start_index = self.get_start_index().to_usize();
        validate_indices(idx, start_index);

        match format_indices(idx).as_slice() {
            [i] => &mut self[*i],
            [i, j] => &mut self[(*i, *j)],
            _ => panic!(
                "Expected 1D or 2D index, but got {}-D index: {:?}",
                idx.len(),
                idx
            ),
        }
    }
}

fn validate_indices<I: Indexable>(idx: &[I], start_index: usize) {
    for (dim, i) in idx.iter().enumerate() {
        let u = i.to_usize();
        assert!(
            u >= start_index,
            "Index at dimension {dim} must be at least 1, got {u}"
        );
    }
}

fn format_indices<I: Indexable>(idx: &[I]) -> Vec<usize> {
    idx.iter().map(|i| i.to_usize()).collect()
}
