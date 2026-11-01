use crate::array::{FortranArray, wrong_rank};
use base_array::prelude::*;

/// `Index` and `IndexMut` for one subscript (sequence association), and for as many subscripts as
/// a rank-2, rank-3 and rank-4 array has dimensions.
macro_rules! impl_index_trait {
    ($type:ty) => {
        impl<N: Number> std::ops::Index<$type> for FortranArray<N> {
            type Output = N;

            #[inline]
            fn index(&self, idx: $type) -> &Self::Output {
                &self.get_data()[self.position1(idx.to_isize())]
            }
        }

        impl<N: Number> std::ops::IndexMut<$type> for FortranArray<N> {
            #[inline]
            fn index_mut(&mut self, idx: $type) -> &mut Self::Output {
                let at = self.position1(idx.to_isize());
                &mut self.get_data_mut()[at]
            }
        }

        impl<N: Number> std::ops::Index<($type, $type)> for FortranArray<N> {
            type Output = N;

            #[inline]
            fn index(&self, idx: ($type, $type)) -> &Self::Output {
                if self.ndim() != 2 {
                    wrong_rank(2);
                }
                &self.get_data()[self.position2(idx.0.to_isize(), idx.1.to_isize())]
            }
        }

        impl<N: Number> std::ops::IndexMut<($type, $type)> for FortranArray<N> {
            #[inline]
            fn index_mut(&mut self, idx: ($type, $type)) -> &mut Self::Output {
                if self.ndim() != 2 {
                    wrong_rank(2);
                }
                let at = self.position2(idx.0.to_isize(), idx.1.to_isize());
                &mut self.get_data_mut()[at]
            }
        }

        impl<N: Number> std::ops::Index<($type, $type, $type)> for FortranArray<N> {
            type Output = N;

            #[inline]
            fn index(&self, idx: ($type, $type, $type)) -> &Self::Output {
                if self.ndim() != 3 {
                    wrong_rank(3);
                }
                let at = self.position(&[idx.0.to_isize(), idx.1.to_isize(), idx.2.to_isize()]);
                &self.get_data()[at]
            }
        }

        impl<N: Number> std::ops::IndexMut<($type, $type, $type)> for FortranArray<N> {
            #[inline]
            fn index_mut(&mut self, idx: ($type, $type, $type)) -> &mut Self::Output {
                if self.ndim() != 3 {
                    wrong_rank(3);
                }
                let at = self.position(&[idx.0.to_isize(), idx.1.to_isize(), idx.2.to_isize()]);
                &mut self.get_data_mut()[at]
            }
        }

        impl<N: Number> std::ops::Index<($type, $type, $type, $type)> for FortranArray<N> {
            type Output = N;

            #[inline]
            fn index(&self, idx: ($type, $type, $type, $type)) -> &Self::Output {
                if self.ndim() != 4 {
                    wrong_rank(4);
                }
                let at = self.position(&[
                    idx.0.to_isize(),
                    idx.1.to_isize(),
                    idx.2.to_isize(),
                    idx.3.to_isize(),
                ]);
                &self.get_data()[at]
            }
        }

        impl<N: Number> std::ops::IndexMut<($type, $type, $type, $type)> for FortranArray<N> {
            #[inline]
            fn index_mut(&mut self, idx: ($type, $type, $type, $type)) -> &mut Self::Output {
                if self.ndim() != 4 {
                    wrong_rank(4);
                }
                let at = self.position(&[
                    idx.0.to_isize(),
                    idx.1.to_isize(),
                    idx.2.to_isize(),
                    idx.3.to_isize(),
                ]);
                &mut self.get_data_mut()[at]
            }
        }
    };
}

impl_index_trait!(usize);
impl_index_trait!(i32);
