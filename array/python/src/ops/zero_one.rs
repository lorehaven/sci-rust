use crate::array::PythonArray;
use base_array::prelude::*;

impl<E: Element> num_core::Zero for PythonArray<E> {
    fn zero() -> Self {
        Self::new(&[E::zero()], &[1])
    }

    fn is_zero(&self) -> bool {
        self.len() == 1 && self[0] == E::zero()
    }
}

impl<E: Element> num_core::One for PythonArray<E> {
    fn one() -> Self {
        Self::new(&[E::one()], &[1])
    }
}
