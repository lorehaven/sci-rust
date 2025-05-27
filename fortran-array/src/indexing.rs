use std::ops::{Index, IndexMut};

use crate::FortranArray;
use crate::number::{Indexable, Number};

impl <T: Number> FortranArray<T> {
    /// Returns the value at the given index in the array.
    /// 
    /// # Arguments
    /// 
    /// * `idx` - A slice of indices, must be either 1D or 2D
    /// 
    /// # Panics
    /// 
    /// Panics if the index dimension doesn't match the array dimension (not 1D or 2D)
    #[must_use]
    pub fn get<I: Indexable>(&self, idx: &[I]) -> T {
        match idx {
            [i] => self[*i],
            [i, j] => self[(*i, *j)],
            _ => panic!("Expected 1D or 2D index, but got {}-D index: {:?}", idx.len(), idx),
        }
    }

    /// Returns a mutable reference to the value at the given index in the array.
    /// 
    /// # Arguments
    /// 
    /// * `idx` - A slice of indices, must be either 1D or 2D
    /// 
    /// # Panics
    /// 
    /// Panics if the index dimension doesn't match the array dimension (not 1D or 2D)
    pub fn get_mut<I: Indexable>(&mut self, idx: &[I]) -> &mut T {
        match idx {
            [i] => &mut self[*i],
            [i, j] => &mut self[(*i, *j)],
            _ => panic!("Expected 1D or 2D index, but got {}-D index: {:?}", idx.len(), idx),
        }
    }
}

impl <T: Number, I: Indexable> Index<I> for FortranArray<T> {
    type Output = T;

    fn index(&self, idx: I) -> &Self::Output {
        assert_eq!(self.shape.len(), 1, "(Indexable) index can only be used on 1D arrays");
        assert!(idx.to_usize() >= 1, "Index must be at least 1");
        &self.data[idx.to_usize() - 1]
    }
}

impl <T: Number, I: Indexable> IndexMut<I> for FortranArray<T> {
    fn index_mut(&mut self, idx: I) -> &mut Self::Output {
        assert_eq!(self.shape.len(), 1, "(Indexable) index can only be used on 1D arrays");
        assert!(idx.to_usize() >= 1, "Index must be at least 1");
        &mut self.data[idx.to_usize() - 1]
    }
}

impl <T: Number, I: Indexable, J: Indexable> Index<(I, J)> for FortranArray<T> {
    type Output = T;

    fn index(&self, idx: (I, J)) -> &Self::Output {
        assert_eq!(self.shape.len(), 2, "(Indexable, Indexable) index can only be used on 2D arrays");
        assert!(idx.0.to_usize() >= 1 && idx.1.to_usize() >= 1, "Both indexes must be at least 1");
        let (i, j) = (idx.0.to_usize() - 1, idx.1.to_usize() - 1);
        &self.data[i + j * self.shape[0]]
    }
}

impl <T: Number, I: Indexable, J: Indexable> IndexMut<(I, J)> for FortranArray<T> {
    fn index_mut(&mut self, idx: (I, J)) -> &mut Self::Output {
        assert_eq!(self.shape.len(), 2, "(Indexable, Indexable) index can only be used on 2D arrays");
        assert!(idx.0.to_usize() >= 1 && idx.1.to_usize() >= 1, "Both indexes must be at least 1");
        let (i, j) = (idx.0.to_usize() - 1, idx.1.to_usize() - 1);
        &mut self.data[i + j * self.shape[0]]
    }
}
