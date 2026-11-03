//! The list itself.

use std::ops::{Index, IndexMut};

use crate::index::{PyInt, position};

/// A Python `list`: an ordered, growable sequence of any element type.
///
/// One length, no shape. A list of lists is a `PythonArray<PythonArray<T>>`, as in Python.
///
/// ```
/// use python_array::prelude::*;
///
/// let mut a = list![1, 2, 3];
/// a.append(4);
/// assert_eq!(a[-1], 4);              // negative indexes count from the end
/// assert_eq!(a.to_string(), "[1, 2, 3, 4]");
/// a.reverse();
/// assert_eq!(a * 2, list![4, 3, 2, 1, 4, 3, 2, 1]);
/// ```
///
/// Operations that raise in Python return a [`ListError`](crate::ListError); `a[i]` panics, as `Vec` does.
/// Comparison is Python's: element by element, the shorter list first on a tie.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PythonArray<T> {
    pub(crate) data: Vec<T>,
}

impl<T> PythonArray<T> {
    /// `[]`.
    #[must_use]
    pub const fn new() -> Self {
        Self { data: Vec::new() }
    }

    /// `list(iterable)`, from a slice.
    #[must_use]
    pub fn from_slice(items: &[T]) -> Self
    where
        T: Clone,
    {
        Self {
            data: items.to_vec(),
        }
    }

    /// `len(a)`.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.data.len()
    }

    /// `len(a) == 0`, which is also `not a`.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// The elements as a slice.
    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.data
    }

    /// The elements as a `Vec`.
    #[must_use]
    pub fn into_vec(self) -> Vec<T> {
        self.data
    }

    /// `iter(a)`.
    pub fn iter(&self) -> std::slice::Iter<'_, T> {
        self.data.iter()
    }

    /// The elements, changeable in place.
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, T> {
        self.data.iter_mut()
    }

    /// `a[i]`, or `None` where Python raises `IndexError`. Negative indexes count from the end.
    #[must_use]
    pub fn get<N: PyInt>(&self, i: N) -> Option<&T> {
        position(self.len(), i.to_isize()).map(|p| &self.data[p])
    }

    /// `a[i]` as a mutable reference, or `None` where Python raises `IndexError`.
    pub fn get_mut<N: PyInt>(&mut self, i: N) -> Option<&mut T> {
        position(self.len(), i.to_isize()).map(|p| &mut self.data[p])
    }
}

impl<T> Default for PythonArray<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, N: PyInt> Index<N> for PythonArray<T> {
    type Output = T;

    /// # Panics
    /// If the index is outside the list (`IndexError: list index out of range`).
    fn index(&self, i: N) -> &T {
        self.get(i).expect("list index out of range")
    }
}

impl<T, N: PyInt> IndexMut<N> for PythonArray<T> {
    /// # Panics
    /// If the index is outside the list (`IndexError: list index out of range`).
    fn index_mut(&mut self, i: N) -> &mut T {
        self.get_mut(i).expect("list index out of range")
    }
}

impl<T> From<Vec<T>> for PythonArray<T> {
    fn from(data: Vec<T>) -> Self {
        Self { data }
    }
}

impl<T: Clone> From<&[T]> for PythonArray<T> {
    fn from(items: &[T]) -> Self {
        Self::from_slice(items)
    }
}

impl<T, const N: usize> From<[T; N]> for PythonArray<T> {
    fn from(items: [T; N]) -> Self {
        Self {
            data: Vec::from(items),
        }
    }
}

impl<T> From<PythonArray<T>> for Vec<T> {
    fn from(a: PythonArray<T>) -> Self {
        a.data
    }
}

impl<T> FromIterator<T> for PythonArray<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        Self {
            data: iter.into_iter().collect(),
        }
    }
}

impl<T> IntoIterator for PythonArray<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.into_iter()
    }
}

impl<'a, T> IntoIterator for &'a PythonArray<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut PythonArray<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.data.iter_mut()
    }
}

impl<T> Extend<T> for PythonArray<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.data.extend(iter);
    }
}

impl<'a, T: Copy + 'a> Extend<&'a T> for PythonArray<T> {
    fn extend<I: IntoIterator<Item = &'a T>>(&mut self, iter: I) {
        self.data.extend(iter);
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for PythonArray<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        &self.data == other
    }
}

impl<T: PartialEq, const N: usize> PartialEq<[T; N]> for PythonArray<T> {
    fn eq(&self, other: &[T; N]) -> bool {
        self.data == other
    }
}

impl<T: std::fmt::Debug> std::fmt::Debug for PythonArray<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(&self.data).finish()
    }
}

/// `[a, b, c]` and `[x] * n`: builds a [`PythonArray`].
///
/// ```
/// use python_array::prelude::*;
///
/// assert_eq!(list![1, 2, 3].len(), 3);
/// assert_eq!(list![0; 4], list![0, 0, 0, 0]);      // [0] * 4
/// let empty: PythonArray<i32> = list![];
/// assert!(empty.is_empty());
/// ```
#[macro_export]
macro_rules! list {
    () => { $crate::PythonArray::new() };
    ($x:expr; $n:expr) => { $crate::PythonArray::from(vec![$x; $n]) };
    ($($x:expr),+ $(,)?) => { $crate::PythonArray::from(vec![$($x),+]) };
}
