use crate::array::FortranArray;
use base_array::prelude::*;

macro_rules! impl_index_trait {
    ($type:ty) => {
        impl<N: Number> std::ops::Index<$type> for FortranArray<N> {
            type Output = N;

            #[inline]
            fn index(&self, idx: $type) -> &Self::Output {
                assert_eq!(
                    self.get_shape().len(),
                    1,
                    "(Indexable) index can only be used on 1D arrays"
                );
                assert!(idx >= 1, "Index must be at least 1");
                &self.get_data()[idx.to_usize() - 1]
            }
        }

        impl<N: Number> std::ops::IndexMut<$type> for FortranArray<N> {
            #[inline]
            fn index_mut(&mut self, idx: $type) -> &mut Self::Output {
                assert_eq!(
                    self.get_shape().len(),
                    1,
                    "(Indexable) index can only be used on 1D arrays"
                );
                assert!(idx >= 1, "Index must be at least 1");
                &mut self.get_data_mut()[idx.to_usize() - 1]
            }
        }

        impl<N: Number> std::ops::Index<($type, $type)> for FortranArray<N> {
            type Output = N;

            #[inline]
            fn index(&self, idx: ($type, $type)) -> &Self::Output {
                assert_eq!(
                    self.get_shape().len(),
                    2,
                    "(Indexable, Indexable) index can only be used on 2D arrays"
                );
                assert!(idx.0 >= 1 && idx.1 >= 1, "Both indexes must be at least 1");
                let (i, j) = (idx.0.to_usize() - 1, idx.1.to_usize() - 1);
                &self.get_data()[i + j * self.get_shape()[0]]
            }
        }

        impl<N: Number> std::ops::IndexMut<($type, $type)> for FortranArray<N> {
            #[inline]
            fn index_mut(&mut self, idx: ($type, $type)) -> &mut Self::Output {
                assert_eq!(
                    self.get_shape().len(),
                    2,
                    "(Indexable, Indexable) index can only be used on 2D arrays"
                );
                assert!(idx.0 >= 1 && idx.1 >= 1, "Both indexes must be at least 1");
                let index = (idx.0.to_usize() - 1) + (idx.1.to_usize() - 1) * self.get_shape()[0];
                &mut self.get_data_mut()[index]
            }
        }
    };
}

impl_index_trait!(usize);
impl_index_trait!(i32);
