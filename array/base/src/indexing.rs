use crate::prelude::*;

/// Indexing train for `BaseArray`
pub trait Indexing<N: Number> {
    /// Returns the value at the given index in the array.
    ///
    /// # Arguments
    ///
    /// * `idx` - The subscripts: one (sequence association, or the vector index of a rank-1
    ///   array) or as many as the array has dimensions
    ///
    /// # Panics
    ///
    /// Panics if the number of subscripts does not fit the array
    fn get<I: Indexable>(&self, idx: &[I]) -> N;

    /// Returns a mutable reference to the value at the given index in the array.
    ///
    /// # Arguments
    ///
    /// * `idx` - The subscripts, as for [`get`](Indexing::get)
    ///
    /// # Panics
    ///
    /// Panics if the number of subscripts does not fit the array
    fn get_mut<I: Indexable>(&mut self, idx: &[I]) -> &mut N;
}

impl<N, A> Indexing<N> for A
where
    N: Number,
    A: BaseArray<N>,
{
    fn get<I: Indexable>(&self, idx: &[I]) -> N {
        validate_indices(self, idx);

        match (
            format_indices(idx).as_slice(),
            idx.iter().all(|i| i.to_isize() >= 0),
        ) {
            ([i], true) => self[*i],
            ([i, j], true) => self[(*i, *j)],
            _ => self.get_data()[self.offset_of(&signed(idx))],
        }
    }

    fn get_mut<I: Indexable>(&mut self, idx: &[I]) -> &mut N {
        validate_indices(self, idx);

        match (
            format_indices(idx).as_slice(),
            idx.iter().all(|i| i.to_isize() >= 0),
        ) {
            ([i], true) => &mut self[*i],
            ([i, j], true) => &mut self[(*i, *j)],
            _ => {
                let at = self.offset_of(&signed(idx));
                &mut self.get_data_mut()[at]
            }
        }
    }
}

/// Subscripts below the lower bound of their dimension. A single subscript into an array of
/// rank 2 or more counts elements in storage order, which starts at the array's start index.
fn validate_indices<N: Number, A: BaseArray<N>, I: Indexable>(array: &A, idx: &[I]) {
    for (dim, i) in idx.iter().enumerate() {
        let floor = if idx.len() == 1 && array.ndim() > 1 {
            array.get_start_index().to_isize()
        } else {
            array.lower_bound(dim)
        };
        assert!(
            i.to_isize() >= floor,
            "Index at dimension {dim} must be at least {floor}, got {}",
            i.to_isize()
        );
    }
}

fn signed<I: Indexable>(idx: &[I]) -> Vec<isize> {
    idx.iter().map(|i| i.to_isize()).collect()
}

fn format_indices<I: Indexable>(idx: &[I]) -> Vec<usize> {
    idx.iter().map(|i| i.to_usize()).collect()
}
