use base_array::prelude::*;
use crate::array::PythonArray;

impl <E: Element> num_traits::Zero for PythonArray<E> {
    
    fn zero() -> Self {
        Self::new(&[E::zero()], &[1])
    }

    fn is_zero(&self) -> bool {
        self.len() == 1 && self[0] == E::zero()
    }
}

impl <E: Element> num_traits::One for PythonArray<E> {
    
    fn one() -> Self {
        Self::new(&[E::one()], &[1])
    }
}