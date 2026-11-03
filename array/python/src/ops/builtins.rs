use crate::array::PythonArray;
use crate::error::{ListError, Result};

/// Python's truth value: what `bool(x)` says.
pub trait Truthy {
    /// `bool(self)`.
    fn truthy(&self) -> bool;
}

impl Truthy for bool {
    fn truthy(&self) -> bool {
        *self
    }
}

macro_rules! impl_truthy_nonzero {
    ($zero:expr; $($t:ty),*) => {$(
        impl Truthy for $t {
            #[allow(clippy::float_cmp)]
            fn truthy(&self) -> bool {
                *self != $zero
            }
        }
    )*};
}

impl_truthy_nonzero!(0; i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize);
impl_truthy_nonzero!(0.0; f32, f64);

impl Truthy for str {
    fn truthy(&self) -> bool {
        !self.is_empty()
    }
}

impl Truthy for String {
    fn truthy(&self) -> bool {
        !self.is_empty()
    }
}

impl<T> Truthy for Option<T> {
    fn truthy(&self) -> bool {
        self.is_some()
    }
}

impl<T> Truthy for PythonArray<T> {
    fn truthy(&self) -> bool {
        !self.is_empty()
    }
}

impl<T: Truthy + ?Sized> Truthy for &T {
    fn truthy(&self) -> bool {
        (**self).truthy()
    }
}

/// `len(a)`.
#[must_use]
pub const fn len<T>(array: &PythonArray<T>) -> usize {
    array.len()
}

/// `list(iterable)`.
pub fn list<T, I: IntoIterator<Item = T>>(iterable: I) -> PythonArray<T> {
    iterable.into_iter().collect()
}

/// `sorted(a, reverse=reverse)`.
#[must_use]
pub fn sorted<T: PartialOrd + Clone>(array: &PythonArray<T>, reverse: bool) -> PythonArray<T> {
    array.sorted(reverse)
}

/// `sorted(a, key=key_fn, reverse=reverse)`.
#[must_use]
pub fn sorted_by<T: Clone, K: PartialOrd>(
    array: &PythonArray<T>,
    key_fn: impl FnMut(&T) -> K,
    reverse: bool,
) -> PythonArray<T> {
    array.sorted_by(key_fn, reverse)
}

/// `list(reversed(a))`: the elements, last first, as a new list.
#[must_use]
pub fn reversed<T: Clone>(array: &PythonArray<T>) -> PythonArray<T> {
    array.iter().rev().cloned().collect()
}

/// `list(map(f, a))`: a new list of `f(x)` for each element. (Python's `map` is lazy; this is the list you get from it.)
pub fn map<T, U>(array: &PythonArray<T>, f: impl FnMut(&T) -> U) -> PythonArray<U> {
    array.iter().map(f).collect()
}

/// `list(filter(p, a))`: the elements `p` is true of.
pub fn filter<T: Clone>(
    array: &PythonArray<T>,
    mut predicate: impl FnMut(&T) -> bool,
) -> PythonArray<T> {
    array.iter().filter(|x| predicate(x)).cloned().collect()
}

/// `for x in a: f(x)`.
pub fn for_each<T>(array: &PythonArray<T>, f: impl FnMut(&T)) {
    array.iter().for_each(f);
}

/// `functools.reduce(f, a, initial)`.
pub fn reduce<T, A>(array: &PythonArray<T>, initial: A, f: impl FnMut(A, &T) -> A) -> A {
    array.iter().fold(initial, f)
}

/// `list(zip(a, b))`: pairs, up to the shorter list.
#[must_use]
pub fn zip<A: Clone, B: Clone>(a: &PythonArray<A>, b: &PythonArray<B>) -> PythonArray<(A, B)> {
    a.iter().cloned().zip(b.iter().cloned()).collect()
}

/// `list(enumerate(a, start))`: `(start, a[0])`, `(start + 1, a[1])` ...
#[must_use]
pub fn enumerate<T: Clone>(array: &PythonArray<T>, start: isize) -> PythonArray<(isize, T)> {
    (start..).zip(array.iter().cloned()).collect()
}

/// `min(a)`.
///
/// # Errors
/// `ValueError: min() iterable argument is empty`.
pub fn min<T: PartialOrd>(array: &PythonArray<T>) -> Result<&T> {
    let mut it = array.iter();
    let first = it
        .next()
        .ok_or_else(|| ListError::value("min() iterable argument is empty"))?;
    Ok(it.fold(first, |m, x| if x < m { x } else { m }))
}

/// `max(a)`.
///
/// # Errors
/// `ValueError: max() iterable argument is empty`.
pub fn max<T: PartialOrd>(array: &PythonArray<T>) -> Result<&T> {
    let mut it = array.iter();
    let first = it
        .next()
        .ok_or_else(|| ListError::value("max() iterable argument is empty"))?;
    Ok(it.fold(first, |m, x| if x > m { x } else { m }))
}

/// `sum(a)`: the elements added up, starting from zero.
#[must_use]
pub fn sum<T: Clone + std::iter::Sum<T>>(array: &PythonArray<T>) -> T {
    array.iter().cloned().sum()
}

/// `any(iterable)`: whether some element is truthy.
pub fn any<I: IntoIterator>(iterable: I) -> bool
where
    I::Item: Truthy,
{
    iterable.into_iter().any(|x| x.truthy())
}

/// `all(iterable)`: whether every element is truthy.
pub fn all<I: IntoIterator>(iterable: I) -> bool
where
    I::Item: Truthy,
{
    iterable.into_iter().all(|x| x.truthy())
}

/// `list(range(stop))`.
#[must_use]
pub fn range(stop: isize) -> PythonArray<isize> {
    range_step(0, stop, 1).unwrap_or_default()
}

/// `list(range(start, stop, step))`.
///
/// # Errors
/// `ValueError: range() arg 3 must not be zero`.
pub fn range_step(start: isize, stop: isize, step: isize) -> Result<PythonArray<isize>> {
    if step == 0 {
        return Err(ListError::value("range() arg 3 must not be zero"));
    }
    let mut out = PythonArray::new();
    let mut x = start;
    while (step > 0 && x < stop) || (step < 0 && x > stop) {
        out.append(x);
        x += step;
    }
    Ok(out)
}
