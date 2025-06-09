use base_array::prelude::*;
use crate::array::PythonArray;

macro_rules! impl_index_trait {
    ($array_type:ty, $type:ty) => {
        impl<E: Element> std::ops::Index<$type> for $array_type {
            type Output = E;

            fn index(&self, idx: $type) -> &Self::Output {
                &self.get_data()[idx.to_usize()]
            }
        }

        impl<E: Element> std::ops::IndexMut<$type> for $array_type {
            fn index_mut(&mut self, idx: $type) -> &mut Self::Output {
                &mut self.get_data_mut()[idx.to_usize()]
            }
        }

        impl <E: Element> std::ops::Index<($type, $type)> for $array_type {
            type Output = E;

            fn index(&self, _: ($type, $type)) -> &Self::Output {
                unimplemented!()
            }
        }

        impl <E: Element> std::ops::IndexMut<($type, $type)> for $array_type {
            fn index_mut(&mut self, _: ($type, $type)) -> &mut Self::Output {
                unimplemented!()
            }
        }
    };
}

impl_index_trait!(PythonArray<E>, usize);
impl_index_trait!(PythonArray<E>, i32);
