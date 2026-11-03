use crate::array::PythonArray;
use crate::error::{ListError, Result};
use crate::index::{PyInt, clamp, position};

impl<T> PythonArray<T> {
    /// `a.append(x)`.
    pub fn append(&mut self, item: T) {
        self.data.push(item);
    }

    /// `a.extend(iterable)`.
    pub fn extend<I: IntoIterator<Item = T>>(&mut self, items: I) {
        self.data.extend(items);
    }

    /// `a.insert(i, x)`: before position `i`. An index past the end appends; a negative one counts from the end and stops at
    /// the beginning.
    pub fn insert<N: PyInt>(&mut self, i: N, item: T) {
        let at = clamp(self.len(), i.to_isize());
        self.data.insert(at, item);
    }

    /// `a.remove(x)`: removes the first element equal to `x`.
    ///
    /// # Errors
    /// `ValueError: list.remove(x): x not in list`.
    pub fn remove(&mut self, item: &T) -> Result<()>
    where
        T: PartialEq,
    {
        let at = self
            .data
            .iter()
            .position(|x| x == item)
            .ok_or_else(|| ListError::value("list.remove(x): x not in list"))?;
        self.data.remove(at);
        Ok(())
    }

    /// `a.pop()`: removes and returns the last element.
    ///
    /// # Errors
    /// `IndexError: pop from empty list`.
    pub fn pop(&mut self) -> Result<T> {
        self.data
            .pop()
            .ok_or_else(|| ListError::index("pop from empty list"))
    }

    /// `a.pop(i)`: removes and returns the element at `i` (negative counts from the end).
    ///
    /// # Errors
    /// `IndexError: pop from empty list`, or `IndexError: pop index out of range`.
    pub fn pop_at<N: PyInt>(&mut self, i: N) -> Result<T> {
        if self.is_empty() {
            return Err(ListError::index("pop from empty list"));
        }
        let at = position(self.len(), i.to_isize())
            .ok_or_else(|| ListError::index("pop index out of range"))?;
        Ok(self.data.remove(at))
    }

    /// `a.clear()`.
    pub fn clear(&mut self) {
        self.data.clear();
    }

    /// `a.index(x)`: the position of the first element equal to `x`.
    ///
    /// # Errors
    /// `ValueError: list.index(x): x not in list`.
    pub fn index_of(&self, item: &T) -> Result<usize>
    where
        T: PartialEq,
    {
        self.index_in(item, 0, self.len())
    }

    /// `a.index(x, start, stop)`: the position of the first element equal to `x` in `a[start:stop]`.
    ///
    /// # Errors
    /// `ValueError: list.index(x): x not in list`.
    pub fn index_in<S: PyInt, E: PyInt>(&self, item: &T, start: S, stop: E) -> Result<usize>
    where
        T: PartialEq,
    {
        let from = clamp(self.len(), start.to_isize());
        let to = clamp(self.len(), stop.to_isize());
        if let Some(p) = self
            .data
            .get(from..to)
            .and_then(|s| s.iter().position(|x| x == item))
        {
            return Ok(from + p);
        }
        Err(ListError::value("list.index(x): x not in list"))
    }

    /// `a.count(x)`.
    #[must_use]
    pub fn count(&self, item: &T) -> usize
    where
        T: PartialEq,
    {
        self.data.iter().filter(|x| *x == item).count()
    }

    /// `x in a`.
    #[must_use]
    pub fn contains(&self, item: &T) -> bool
    where
        T: PartialEq,
    {
        self.data.contains(item)
    }

    /// `a.reverse()`.
    pub fn reverse(&mut self) {
        self.data.reverse();
    }

    /// `a.copy()`: a new list with the same elements (cloned, where Python shares them).
    #[must_use]
    pub fn copy(&self) -> Self
    where
        T: Clone,
    {
        self.clone()
    }

    /// `a[i] = x`.
    ///
    /// # Errors
    /// `IndexError: list assignment index out of range`.
    pub fn set<N: PyInt>(&mut self, i: N, item: T) -> Result<()> {
        let at = position(self.len(), i.to_isize())
            .ok_or_else(|| ListError::index("list assignment index out of range"))?;
        self.data[at] = item;
        Ok(())
    }

    /// `del a[i]`.
    ///
    /// # Errors
    /// `IndexError: list assignment index out of range`.
    pub fn del<N: PyInt>(&mut self, i: N) -> Result<()> {
        let at = position(self.len(), i.to_isize())
            .ok_or_else(|| ListError::index("list assignment index out of range"))?;
        self.data.remove(at);
        Ok(())
    }

    /// Python's truth value of the list: `bool(a)` is `False` for an empty one.
    #[must_use]
    pub const fn truthy(&self) -> bool {
        !self.is_empty()
    }
}
