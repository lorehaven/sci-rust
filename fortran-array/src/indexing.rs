use std::ops::{Index, IndexMut};

use crate::FortranArray;
use crate::number::Number;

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
    pub fn get(&self, idx: &[usize]) -> T {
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
    pub fn get_mut(&mut self, idx: &[usize]) -> &mut T {
        match idx {
            [i] => &mut self[*i],
            [i, j] => &mut self[(*i, *j)],
            _ => panic!("Expected 1D or 2D index, but got {}-D index: {:?}", idx.len(), idx),
        }
    }
}

impl <T: Number> Index<usize> for FortranArray<T> {
    type Output = T;

    fn index(&self, idx: usize) -> &Self::Output {
        assert_eq!(self.shape.len(), 1, "(usize) index can only be used on 1D arrays");
        &self.data[idx - 1]
    }
}

impl <T: Number> IndexMut<usize> for FortranArray<T> {
    fn index_mut(&mut self, idx: usize) -> &mut Self::Output {
        assert_eq!(self.shape.len(), 1, "(usize) index can only be used on 1D arrays");
        &mut self.data[idx - 1]
    }
}

impl <T: Number> Index<(usize, usize)> for FortranArray<T> {
    type Output = T;

    fn index(&self, idx: (usize, usize)) -> &Self::Output {
        assert_eq!(self.shape.len(), 2, "(usize, usize) index can only be used on 2D arrays");
        let (i, j) = (idx.0 - 1, idx.1 - 1);
        let rows = self.shape[0];
        &self.data[i + j * rows]
    }
}

impl <T: Number> IndexMut<(usize, usize)> for FortranArray<T> {
    fn index_mut(&mut self, idx: (usize, usize)) -> &mut Self::Output {
        assert_eq!(self.shape.len(), 2, "(usize, usize) index can only be used on 2D arrays");
        let (i, j) = (idx.0 - 1, idx.1 - 1);
        let rows = self.shape[0];
        &mut self.data[i + j * rows]
    }
}
