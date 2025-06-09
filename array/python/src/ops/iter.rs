use base_array::prelude::*;
use crate::array::PythonArray;

impl <E: Element> PythonArray<E> {

    /// for each operation
    pub fn for_each<F>(&self, f: F)
    where
        F: FnMut(&E)
    {
        self.get_data()
            .iter()
            .for_each(f);
    }

    /// map operation
    #[must_use]
    pub fn map<F>(&self, f: F) -> Self
    where
        F: FnMut(&E) -> E
    {
        let new_data = self.get_data()
            .iter()
            .map(f)
            .collect::<Vec<_>>();
        Self::new(&new_data, self.get_shape())
    }

    /// filter operation
    #[must_use]
    pub fn filter<F>(&self, mut predicate: F) -> Self
    where
        F: FnMut(&E) -> bool
    {
        let new_data = self.get_data()
            .iter()
            .filter(|&x| predicate(x))
            .cloned()
            .collect::<Vec<_>>();
        Self::new(&new_data, self.get_shape())
    }
}

/// for each operation wrapper
pub fn for_each<E: Element, F>(array: &PythonArray<E>, f: F)
where
    F: FnMut(&E)
{
    array.for_each(f);
}

/// map operation wrapper
pub fn map<E: Element, F>(array: &PythonArray<E>, f: F) -> PythonArray<E>
where
    F: FnMut(&E) -> E
{
    array.map(f)
}

/// filter operation wrapper
pub fn filter<E: Element, F>(array: &PythonArray<E>, predicate: F) -> PythonArray<E>
where
    F: FnMut(&E) -> bool
{
    array.filter(predicate)
}
