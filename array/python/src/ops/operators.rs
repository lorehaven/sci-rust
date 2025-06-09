use base_array::prelude::*;
use crate::array::PythonArray;

impl <E: Element> std::ops::Add<Self> for PythonArray<E> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        let mut elems = self.get_data().to_vec();
        elems.extend(rhs.get_data().to_vec());
        Self::new(&elems, &[self.len() + rhs.len()])
    }
}

impl <E: Element> std::ops::Sub<Self> for PythonArray<E> {
    type Output = Self;

    fn sub(self, _: Self) -> Self::Output {
        unimplemented!()
    }
}

impl <E: Element, I: Indexable> std::ops::Mul<I> for PythonArray<E> {
    type Output = Self;

    fn mul(self, rhs: I) -> Self::Output {
        let elems = self
            .get_data()
            .to_vec()
            .iter()
            .cycle()
            .take(self.len() * rhs.to_usize())
            .cloned()
            .collect::<Vec<E>>();
        Self::new(&elems, &[self.len() * rhs.to_usize()])
    }
}

impl <E: Element> std::ops::Mul<Self> for PythonArray<E> {
    type Output = Self;

    fn mul(self, _: Self) -> Self::Output {
        unimplemented!()
    }
}

/// Implementation of In trait for membership testing with syntax: item._in(container)
pub trait In<T> {

    /// Returns true if item is in container
    fn _in(&self, container: &T) -> bool;
}

impl <E: Element> In <PythonArray<E>> for E {
    fn _in(&self, array: &PythonArray<E>) -> bool {
        array.contains(self)
    }
}