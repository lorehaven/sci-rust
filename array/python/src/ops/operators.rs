use std::ops::{Add, AddAssign, Mul, MulAssign};

use crate::array::PythonArray;
use crate::index::PyInt;

/// `list * n`: the list repeated `n` times; zero or less gives `[]`.
fn repeated<T: Clone>(data: &[T], n: isize) -> Vec<T> {
    let times = usize::try_from(n).unwrap_or(0);
    let mut out = Vec::with_capacity(data.len().saturating_mul(times));
    for _ in 0..times {
        out.extend_from_slice(data);
    }
    out
}

impl<T> Add for PythonArray<T> {
    type Output = Self;

    /// `a + b`: a new list, `a`'s elements then `b`'s.
    fn add(mut self, rhs: Self) -> Self {
        self.data.extend(rhs.data);
        self
    }
}

impl<T: Clone> Add for &PythonArray<T> {
    type Output = PythonArray<T>;

    fn add(self, rhs: Self) -> PythonArray<T> {
        let mut data = Vec::with_capacity(self.len() + rhs.len());
        data.extend_from_slice(&self.data);
        data.extend_from_slice(&rhs.data);
        PythonArray { data }
    }
}

impl<T> AddAssign for PythonArray<T> {
    /// `a += b`: the same as `a.extend(b)`.
    fn add_assign(&mut self, rhs: Self) {
        self.data.extend(rhs.data);
    }
}

impl<T: Clone> AddAssign<&Self> for PythonArray<T> {
    fn add_assign(&mut self, rhs: &Self) {
        self.data.extend_from_slice(&rhs.data);
    }
}

impl<T: Clone, N: PyInt> Mul<N> for PythonArray<T> {
    type Output = Self;

    /// `a * n`: the list repeated `n` times; `n <= 0` gives `[]`.
    fn mul(self, n: N) -> Self {
        Self {
            data: repeated(&self.data, n.to_isize()),
        }
    }
}

impl<T: Clone, N: PyInt> Mul<N> for &PythonArray<T> {
    type Output = PythonArray<T>;

    fn mul(self, n: N) -> PythonArray<T> {
        PythonArray {
            data: repeated(&self.data, n.to_isize()),
        }
    }
}

impl<T: Clone, N: PyInt> MulAssign<N> for PythonArray<T> {
    /// `a *= n`.
    fn mul_assign(&mut self, n: N) {
        self.data = repeated(&self.data, n.to_isize());
    }
}

macro_rules! impl_int_times_list {
    ($($t:ty),*) => {$(
        impl<T: Clone> Mul<PythonArray<T>> for $t {
            type Output = PythonArray<T>;

            /// `n * a`.
            fn mul(self, a: PythonArray<T>) -> PythonArray<T> {
                a * self
            }
        }

        impl<T: Clone> Mul<&PythonArray<T>> for $t {
            type Output = PythonArray<T>;

            fn mul(self, a: &PythonArray<T>) -> PythonArray<T> {
                a * self
            }
        }
    )*};
}

impl_int_times_list!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

/// `x in a`, written `x._in(&a)`.
pub trait In<T> {
    /// Whether the value is an element of the container.
    fn _in(&self, container: &T) -> bool;
}

impl<E: PartialEq> In<PythonArray<E>> for E {
    fn _in(&self, array: &PythonArray<E>) -> bool {
        array.contains(self)
    }
}
