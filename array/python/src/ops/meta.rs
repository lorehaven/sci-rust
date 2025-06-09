use base_array::prelude::*;
use crate::array::PythonArray;

impl <E: Element> PythonArray<E> {

    /// append an element to the end of the array
    pub fn append(&mut self, item: &E) {
        self.data.push(item.clone());
    }

    /// extends the array with the elements of another array
    pub fn extend(&mut self, items: &Self) {
        self.data.extend(items.data.iter().cloned());
    }

    /// insert an element at the given index
    pub fn insert<I: Indexable>(&mut self, idx: I, item: &E) {
        self.data.insert(idx.to_usize(), item.clone());
    }

    /// remove an element at the given index
    pub fn remove<I: Indexable>(&mut self, idx: I) {
        self.data.remove(idx.to_usize());
    }

    /// delete an element at given index, similar to Python's `del list[i]`
    pub fn del<I: Indexable>(&mut self, idx: I) {
        let normalized_idx = if idx.to_isize() < 0 {
            self.len().to_isize() + idx.to_isize()
        } else {
            idx.to_isize()
        };

        if normalized_idx >= 0 && normalized_idx < self.len().to_isize() {
            self.remove(normalized_idx);
        }
    }

    /// pop an element at the given index
    pub fn pop(&mut self) -> Option<E> {
        self.data.pop()
    }

    /// check if the array contains the element
    pub fn contains(&self, item: &E) -> bool {
        self.data.contains(item)
    }

    /// copy the array
    #[must_use]
    pub fn copy(&self) -> Self {
        self.clone()
    }

    /// clear the array
    pub fn clear(&mut self) {
        self.data.clear();
    }

    /// clear the array
    pub fn index<I: Indexable>(&mut self, idx: I) -> Option<E> {
        if self.is_empty() {
            return None;
        }

        let normalized_idx = if idx.to_isize() < 0 {
            self.len().to_isize() + idx.to_isize()
        } else {
            idx.to_isize()
        };

        if normalized_idx >= 0 && normalized_idx < self.len().to_isize() {
            Some(self[normalized_idx.to_usize()].clone())
        } else {
            None
        }
    }

    /// count the number of occurrences of the element in an array
    pub fn count(&mut self, item: &E) -> usize {
        self.data.iter().filter(|&x| x == item).count()
    }

    /// reverse the array
    pub fn reverse(&mut self) {
        self.data.reverse();
    }

    /// Sort the array in-place
    pub fn sort(&mut self, reverse: bool)
    where
        E: Ord,
    {
        self.data.sort();
        if reverse {
            self.reverse();
        }
    }

    /// Sort the array in-place using a key function
    pub fn sort_by<F, K>(&mut self, mut key_fn: F, reverse: bool)
    where
        F: FnMut(&E) -> K,
        K: Ord,
        E: Ord,
    {
        self.data.sort_by_key(|a| key_fn(a));
        if reverse {
            self.reverse();
        }
    }

    /// Sort the array, returning a new sorted array
    #[must_use]
    pub fn sorted(&mut self, reverse: bool) -> Self
    where
        E: Ord,
    {
        let mut data = self.data.clone();
        data.sort();
        let mut array = Self::new(&data, self.get_shape());
        if reverse {
            array.reverse();
        }
        array
    }

    /// Sort the array returning a new sorted array, using a key function
    #[must_use]
    pub fn sorted_by<F, K>(&mut self, mut key_fn: F, reverse: bool) -> Self
    where
        F: FnMut(&E) -> K,
        K: Ord,
        E: Ord,
    {
        let mut data = self.data.clone();
        data.sort_by_key(|a| key_fn(a));
        let mut array = Self::new(&data, self.get_shape());
        if reverse {
            array.reverse();
        }
        array
    }
}

/// get the length of the array
#[must_use]
pub fn len<E: Element>(array: &PythonArray<E>) -> usize {
    array.len()
}

/// Sort the array, returning a new sorted array
#[must_use]
pub fn sorted<E: Element + Ord>(array: &mut PythonArray<E>, reverse: bool) -> PythonArray<E> {
    array.sorted(reverse)
}

/// Sort the array, returning a new sorted array
#[must_use]
pub fn sorted_by<F, K, E>(array: &mut PythonArray<E>, key_fn: F, reverse: bool) -> PythonArray<E>
where
    F: FnMut(&E) -> K,
    K: Ord,
    E: Element + Ord,
{
    array.sorted_by(key_fn, reverse)
}
