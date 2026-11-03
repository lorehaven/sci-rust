//! The iterator classes of NumPy: `flatiter` (`a.flat`), `ndindex`, `ndenumerate`, `broadcast`, `lib.Arrayterator`, and
//! `lib.NumpyVersion`.

use std::cmp::Ordering;

use crate::error::{NumError, Result};
use crate::ndarray::{Idx, NdArray, broadcast_shapes};

/// `numpy.flatiter` (`a.flat`): a one-dimensional iterator over an array in C order, with indexing and assignment.
#[derive(Clone, Debug)]
pub struct Flatiter<T> {
    base: NdArray<T>,
    index: usize,
}

impl<T: Clone> Flatiter<T> {
    /// `a.flat`.
    #[must_use]
    pub fn new(a: &NdArray<T>) -> Self {
        Self {
            base: a.view(),
            index: 0,
        }
    }

    /// `flat.base`: the array iterated over.
    #[must_use]
    pub fn base(&self) -> &NdArray<T> {
        &self.base
    }

    /// `flat.index`: where the iterator is, as a position in the flattened array.
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// `flat.coords`: where the iterator is, as an index of the array.
    #[must_use]
    pub fn coords(&self) -> Vec<usize> {
        let mut rest = self.index;
        let mut out = vec![0; self.base.ndim()];
        for (slot, &n) in out.iter_mut().zip(self.base.shape()).rev() {
            if n > 0 {
                *slot = rest % n;
                rest /= n;
            }
        }
        out
    }

    /// `flat.copy()`: a one-dimensional copy of the whole array.
    #[must_use]
    pub fn copy(&self) -> NdArray<T> {
        NdArray::from_values(self.base.to_vec())
    }

    /// `len(flat)` (`flat.size`).
    #[must_use]
    pub fn len(&self) -> usize {
        self.base.size()
    }

    /// Whether the array has no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.base.size() == 0
    }

    fn position(&self, i: isize) -> Result<usize> {
        let n = isize::try_from(self.len()).unwrap_or(isize::MAX);
        let j = if i < 0 { i + n } else { i };
        if j < 0 || j >= n {
            return Err(NumError::index(format!(
                "index {i} is out of bounds for size {n}"
            )));
        }
        Ok(usize::try_from(j).unwrap_or(0))
    }

    /// `flat[i]`.
    ///
    /// # Errors
    /// `IndexError` if out of bounds.
    pub fn get(&self, i: isize) -> Result<T> {
        let p = self.position(i)?;
        Ok(self.base.to_vec()[p].clone())
    }

    /// `flat[i] = value`: writes through to the array and its views.
    ///
    /// # Errors
    /// `IndexError` if out of bounds, `ValueError` if the array is read-only.
    pub fn set(&self, i: isize, value: T) -> Result<()> {
        let p = self.position(i)?;
        let coords = {
            let mut rest = p;
            let mut out = vec![0_isize; self.base.ndim()];
            for (slot, &n) in out.iter_mut().zip(self.base.shape()).rev() {
                *slot = isize::try_from(rest % n).unwrap_or(0);
                rest /= n;
            }
            out
        };
        self.base.set(&coords, value)
    }

    /// `flat[start:stop:step]`: a copy of that part (NumPy gives a copy too).
    ///
    /// # Errors
    /// `ValueError` for a zero step.
    pub fn slice(
        &self,
        start: Option<isize>,
        stop: Option<isize>,
        step: Option<isize>,
    ) -> Result<NdArray<T>> {
        let flat = NdArray::from_values(self.base.to_vec());
        flat.slice(&[Idx::slice(start, stop, step)])
            .map(|v| NdArray::from_values(v.to_vec()))
    }

    /// `flat[:] = values`: assigns the values (repeated as needed) to every element.
    ///
    /// # Errors
    /// `ValueError` for no values or a read-only array.
    pub fn assign_all(&self, values: &[T]) -> Result<()> {
        if values.is_empty() {
            return Err(NumError::value("cannot assign an empty sequence"));
        }
        let data: Vec<T> = (0..self.len())
            .map(|i| values[i % values.len()].clone())
            .collect();
        self.base
            .assign(&NdArray::from_vec(data, self.base.shape())?)
    }
}

impl<T: Clone> Iterator for Flatiter<T> {
    type Item = T;

    fn next(&mut self) -> Option<T> {
        if self.index >= self.len() {
            return None;
        }
        let item = self.base.to_vec()[self.index].clone();
        self.index += 1;
        Some(item)
    }
}

impl<T: Clone> NdArray<T> {
    /// `a.flat`.
    #[must_use]
    pub fn flat(&self) -> Flatiter<T> {
        Flatiter::new(self)
    }
}

/// `numpy.ndindex(*shape)`: the indices of an array of that shape, in C order.
#[derive(Clone, Debug)]
pub struct NdIndex {
    shape: Vec<usize>,
    next: Option<Vec<usize>>,
}

impl NdIndex {
    /// `ndindex(*shape)`.
    #[must_use]
    pub fn new(shape: &[usize]) -> Self {
        let next = if shape.contains(&0) {
            None
        } else {
            Some(vec![0; shape.len()])
        };
        Self {
            shape: shape.to_vec(),
            next,
        }
    }

    /// `ndindex.shape`.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
}

impl Iterator for NdIndex {
    type Item = Vec<usize>;

    fn next(&mut self) -> Option<Vec<usize>> {
        let current = self.next.clone()?;
        let mut following = current.clone();
        let mut axis = following.len();
        self.next = loop {
            if axis == 0 {
                break None;
            }
            axis -= 1;
            following[axis] += 1;
            if following[axis] < self.shape[axis] {
                break Some(following);
            }
            following[axis] = 0;
        };
        Some(current)
    }
}

/// `numpy.ndenumerate(arr)`: `(index, value)` pairs in C order.
#[derive(Clone, Debug)]
pub struct Ndenumerate<T> {
    indices: NdIndex,
    values: std::vec::IntoIter<T>,
}

impl<T: Clone> Ndenumerate<T> {
    /// `ndenumerate(arr)`.
    #[must_use]
    pub fn new(arr: &NdArray<T>) -> Self {
        Self {
            indices: NdIndex::new(arr.shape()),
            values: arr.to_vec().into_iter(),
        }
    }
}

impl<T> Iterator for Ndenumerate<T> {
    type Item = (Vec<usize>, T);

    fn next(&mut self) -> Option<Self::Item> {
        Some((self.indices.next()?, self.values.next()?))
    }
}

/// `numpy.broadcast(*arrays)`: what arrays of different shapes are broadcast to, and a way to step through them together.
#[derive(Clone, Debug)]
pub struct Broadcast<T> {
    arrays: Vec<NdArray<T>>,
    shape: Vec<usize>,
    index: usize,
}

impl<T: Clone> Broadcast<T> {
    /// `broadcast(a, b, ...)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes cannot be broadcast together.
    pub fn new(arrays: &[&NdArray<T>]) -> Result<Self> {
        let shapes: Vec<&[usize]> = arrays.iter().map(|a| a.shape()).collect();
        let shape = broadcast_shapes(&shapes)?;
        let arrays = arrays
            .iter()
            .map(|a| a.broadcast_to(&shape))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            arrays,
            shape,
            index: 0,
        })
    }

    /// `broadcast.shape`.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// `broadcast.nd` and `broadcast.ndim`.
    #[must_use]
    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    /// `broadcast.size`.
    #[must_use]
    pub fn size(&self) -> usize {
        self.shape.iter().product()
    }

    /// `broadcast.numiter`: the number of arrays.
    #[must_use]
    pub fn numiter(&self) -> usize {
        self.arrays.len()
    }

    /// `broadcast.index`: how many steps have been taken.
    #[must_use]
    pub const fn index(&self) -> usize {
        self.index
    }

    /// `broadcast.iters`: the arrays, each broadcast to the common shape.
    #[must_use]
    pub fn iters(&self) -> &[NdArray<T>] {
        &self.arrays
    }

    /// `broadcast.reset()`: back to the start.
    pub fn reset(&mut self) {
        self.index = 0;
    }
}

impl<T: Clone> Iterator for Broadcast<T> {
    type Item = Vec<T>;

    fn next(&mut self) -> Option<Vec<T>> {
        if self.index >= self.size() {
            return None;
        }
        let item = self
            .arrays
            .iter()
            .map(|a| a.to_vec()[self.index].clone())
            .collect();
        self.index += 1;
        Some(item)
    }
}

/// `numpy.lib.Arrayterator(var, buf_size)`: an array that is iterated over in blocks of at most `buf_size` elements.
#[derive(Clone, Debug)]
pub struct Arrayterator<T> {
    var: NdArray<T>,
    buf_size: Option<usize>,
    start: Vec<usize>,
    stop: Vec<usize>,
    step: Vec<usize>,
}

impl<T: Clone> Arrayterator<T> {
    /// `Arrayterator(var, buf_size)`.
    #[must_use]
    pub fn new(var: &NdArray<T>, buf_size: Option<usize>) -> Self {
        let nd = var.ndim();
        Self {
            var: var.view(),
            buf_size,
            start: vec![0; nd],
            stop: var.shape().to_vec(),
            step: vec![1; nd],
        }
    }

    /// `Arrayterator.shape`: the shape of the part to be iterated over.
    #[must_use]
    pub fn shape(&self) -> Vec<usize> {
        (0..self.start.len())
            .map(|i| {
                if self.stop[i] > self.start[i] {
                    (self.stop[i] - self.start[i] - 1) / self.step[i] + 1
                } else {
                    0
                }
            })
            .collect()
    }

    /// `Arrayterator[start:stop:step, ...]` of every axis: a new arrayterator over that part. Each entry is
    /// `(start, stop, step)` with `None` for what is left out.
    #[must_use]
    pub fn sub(&self, index: &[(Option<usize>, Option<usize>, Option<usize>)]) -> Self {
        let mut out = Self::new(&self.var, self.buf_size);
        for i in 0..self.start.len() {
            let (a, b, c) = index.get(i).copied().unwrap_or((None, None, None));
            out.start[i] = self.start[i] + a.unwrap_or(0);
            out.step[i] = self.step[i] * c.unwrap_or(1);
            out.stop[i] =
                (self.start[i] + b.unwrap_or(self.stop[i] - self.start[i])).min(self.stop[i]);
        }
        out
    }

    fn block(&self, start: &[usize], stop: &[usize], step: &[usize]) -> NdArray<T> {
        let idx: Vec<Idx> = (0..start.len())
            .map(|i| {
                Idx::slice(
                    Some(isize::try_from(start[i]).unwrap_or(0)),
                    Some(isize::try_from(stop[i]).unwrap_or(0)),
                    Some(isize::try_from(step[i]).unwrap_or(1)),
                )
            })
            .collect();
        self.var
            .slice(&idx)
            .unwrap_or_else(|_| unreachable!("slices of a valid array"))
    }

    /// `np.asarray(arrayterator)`: the part as an array.
    #[must_use]
    pub fn to_array(&self) -> NdArray<T> {
        self.block(&self.start, &self.stop, &self.step)
    }

    /// Iterating over the blocks.
    #[must_use]
    pub fn blocks(&self) -> Vec<NdArray<T>> {
        let shape = self.shape();
        if shape.contains(&0) {
            return Vec::new();
        }
        let nd = self.start.len();
        let (mut start, mut stop) = (self.start.clone(), self.stop.clone());
        let mut out = Vec::new();
        loop {
            let mut count = self.buf_size.unwrap_or_else(|| shape.iter().product());
            let mut rundim = 0;
            for i in (0..nd).rev() {
                if count == 0 {
                    stop[i] = start[i] + 1;
                } else if count <= shape[i] {
                    stop[i] = start[i] + count * self.step[i];
                    rundim = i;
                } else {
                    stop[i] = self.stop[i];
                }
                stop[i] = stop[i].min(self.stop[i]);
                count /= shape[i];
            }
            out.push(self.block(&start, &stop, &self.step));
            start[rundim] = stop[rundim];
            for i in (1..nd).rev() {
                if start[i] >= self.stop[i] {
                    start[i] = self.start[i];
                    start[i - 1] += self.step[i - 1];
                }
            }
            if nd == 0 || start[0] >= self.stop[0] {
                return out;
            }
        }
    }

    /// `Arrayterator.flat`: the elements one by one.
    #[must_use]
    pub fn flat(&self) -> Vec<T> {
        self.blocks().iter().flat_map(NdArray::to_vec).collect()
    }
}

/// `numpy.lib.NumpyVersion(vstring)`: parses and compares NumPy version strings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumpyVersion {
    /// The string.
    pub vstring: String,
    /// `major.minor.bugfix`.
    pub version: String,
    /// The major number.
    pub major: u32,
    /// The minor number.
    pub minor: u32,
    /// The bug-fix number.
    pub bugfix: u32,
    /// `final`, `a1`, `b2`, `rc1`, or empty.
    pub pre_release: String,
    /// Whether the string has `.dev` in it.
    pub is_devversion: bool,
}

impl NumpyVersion {
    /// `NumpyVersion(vstring)`.
    ///
    /// # Errors
    /// `ValueError` if the string does not start with `N.N.N`.
    pub fn new(vstring: &str) -> Result<Self> {
        let bad = || NumError::value("Not a valid numpy version string");
        let mut numbers = Vec::new();
        let mut end = 0;
        for (k, part) in vstring.splitn(3, '.').enumerate() {
            let digits: String = part.chars().take_while(char::is_ascii_digit).collect();
            if digits.is_empty() || (k < 2 && digits.len() != part.len()) {
                return Err(bad());
            }
            end += digits.len() + usize::from(k < 2);
            numbers.push(digits.parse::<u32>().map_err(|_| bad())?);
            if k == 2 {
                break;
            }
        }
        if numbers.len() != 3 {
            return Err(bad());
        }
        let rest = &vstring[end..];
        let pre_release = if rest.is_empty() {
            "final".to_string()
        } else {
            let b = rest.as_bytes();
            let kind = |p: &str, n: usize| {
                rest.starts_with(p) && b.len() >= n && b[n - 1].is_ascii_digit()
            };
            if kind("rc", 3) {
                rest[..3].to_string()
            } else if kind("a", 2) || kind("b", 2) {
                rest[..2].to_string()
            } else {
                String::new()
            }
        };
        Ok(Self {
            vstring: vstring.to_string(),
            version: format!("{}.{}.{}", numbers[0], numbers[1], numbers[2]),
            major: numbers[0],
            minor: numbers[1],
            bugfix: numbers[2],
            pre_release,
            is_devversion: vstring.match_indices("dev").any(|(i, _)| i > 0),
        })
    }

    fn compare(&self, other: &Self) -> Ordering {
        let main =
            (self.major, self.minor, self.bugfix).cmp(&(other.major, other.minor, other.bugfix));
        if main != Ordering::Equal {
            return main;
        }
        let pre = if self.pre_release == other.pre_release {
            Ordering::Equal
        } else if self.pre_release == "final" {
            Ordering::Greater
        } else if other.pre_release == "final" {
            Ordering::Less
        } else {
            self.pre_release.cmp(&other.pre_release)
        };
        if pre != Ordering::Equal {
            return pre;
        }
        match (self.is_devversion, other.is_devversion) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            _ => Ordering::Equal,
        }
    }
}

impl PartialOrd for NumpyVersion {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NumpyVersion {
    fn cmp(&self, other: &Self) -> Ordering {
        self.compare(other)
    }
}

impl std::fmt::Display for NumpyVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NumpyVersion({})", self.vstring)
    }
}
