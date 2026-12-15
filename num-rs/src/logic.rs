//! Logic functions: comparisons, `logical_*`, `isnan` and friends, `isclose`, `array_equal`, `any` and `all`.

use crate::dtype::Promote;
use crate::error::Result;
use crate::math::mixed;
use crate::ndarray::NdArray;
use crate::promotion::ResultType;
#[cfg(feature = "unsafe")]
use crate::widest::widened;
use num_core::{Complex, Float};

/// Types whose values are true or false, as `bool(x)` in NumPy: non-zero is true.
pub trait Truthy {
    /// Whether the value is non-zero (or `true`).
    fn truthy(&self) -> bool;
}

macro_rules! truthy_int {
    ($($t:ty),*) => {$(impl Truthy for $t { fn truthy(&self) -> bool { *self != 0 } })*};
}
macro_rules! truthy_float {
    ($($t:ty),*) => {$(impl Truthy for $t { fn truthy(&self) -> bool { *self != 0.0 } })*};
}
truthy_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);
truthy_float!(f32, f64);

impl Truthy for bool {
    fn truthy(&self) -> bool {
        *self
    }
}

impl<T: Float> Truthy for Complex<T> {
    fn truthy(&self) -> bool {
        self.re != T::zero() || self.im != T::zero()
    }
}

/// What `isnan`, `isinf` and `isfinite` ask of an element type: integers and booleans are never NaN or infinite.
pub trait FloatClass: Copy {
    /// Not a number.
    fn is_nan_(self) -> bool;
    /// Positive or negative infinity.
    fn is_inf_(self) -> bool;
    /// Positive infinity.
    fn is_pos_inf_(self) -> bool;
    /// Negative infinity.
    fn is_neg_inf_(self) -> bool;
    /// Zero.
    fn is_zero_(self) -> bool;
}

macro_rules! class_int {
    ($($t:ty),*) => {$(impl FloatClass for $t {
        fn is_nan_(self) -> bool { false }
        fn is_inf_(self) -> bool { false }
        fn is_pos_inf_(self) -> bool { false }
        fn is_neg_inf_(self) -> bool { false }
        #[allow(clippy::float_cmp)]
        fn is_zero_(self) -> bool { self == <$t>::default() }
    })*};
}
macro_rules! class_float {
    ($($t:ty),*) => {$(impl FloatClass for $t {
        fn is_nan_(self) -> bool { self.is_nan() }
        fn is_inf_(self) -> bool { self.is_infinite() }
        fn is_pos_inf_(self) -> bool { self == <$t>::INFINITY }
        fn is_neg_inf_(self) -> bool { self == <$t>::NEG_INFINITY }
        #[allow(clippy::float_cmp)]
        fn is_zero_(self) -> bool { self == 0.0 }
    })*};
}
class_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, bool);
class_float!(f32, f64);

impl<T: Float> FloatClass for Complex<T> {
    fn is_nan_(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }
    fn is_inf_(self) -> bool {
        self.re.is_infinite() || self.im.is_infinite()
    }
    fn is_pos_inf_(self) -> bool {
        false
    }
    fn is_neg_inf_(self) -> bool {
        false
    }
    fn is_zero_(self) -> bool {
        self.re == T::zero() && self.im == T::zero()
    }
}

/// A comparison of two contiguous arrays of one shape, in a copy compiled for AVX-512 where there is that; `None` for
/// any other pair.
#[cfg(feature = "unsafe")]
fn compare_wide<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
    f: impl Fn(T::Out, T::Out) -> bool,
) -> Option<NdArray<bool>> {
    if x1.shape() != x2.shape() || !x1.is_c_contiguous() || !x2.is_c_contiguous() {
        return None;
    }
    let (a, b) = (x1.c_data(), x2.c_data());
    let mut out = vec![false; a.len()];
    compare_slices(&a, &b, &mut out, f);
    NdArray::from_vec(out, x1.shape()).ok()
}

#[cfg(feature = "unsafe")]
widened! {
    fn compare_slices[T: ResultType<U>, U: Copy, F: Fn(T::Out, T::Out) -> bool](a: &[T], b: &[U], out: &mut [bool], f: F) {
        for ((o, &x), &y) in out.iter_mut().zip(a).zip(b) {
            *o = f(T::left(x), T::right(y));
        }
    }
}

macro_rules! comparison {
    ($name:ident, $what:literal, $bound:ident, |$a:ident, $b:ident| $body:expr) => {
        #[doc = concat!("`numpy.", stringify!($name), "(x1, x2)`: ", $what, " Both arrays become their common type first.")]
        ///
        /// # Errors
        /// `ValueError` if the shapes do not broadcast.
        pub fn $name<T: ResultType<U>, U: Copy>(x1: &NdArray<T>, x2: &NdArray<U>) -> Result<NdArray<bool>>
        where
            T::Out: $bound,
        {
            #[cfg(feature = "unsafe")]
            if let Some(done) = compare_wide(x1, x2, |$a, $b| $body) {
                return Ok(done);
            }
            mixed(x1, x2, |$a, $b| $body)
        }
    };
}

comparison!(equal, "`x1 == x2`.", PartialEq, |a, b| a == b);
comparison!(not_equal, "`x1 != x2`.", PartialEq, |a, b| a != b);
comparison!(less, "`x1 < x2`.", PartialOrd, |a, b| a < b);
comparison!(less_equal, "`x1 <= x2`.", PartialOrd, |a, b| a <= b);
comparison!(greater, "`x1 > x2`.", PartialOrd, |a, b| a > b);
comparison!(greater_equal, "`x1 >= x2`.", PartialOrd, |a, b| a >= b);

/// `numpy.logical_and(x1, x2)`: true where both are non-zero.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn logical_and<T: Truthy, U: Truthy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<bool>> {
    x1.zip_with(x2, |a, b| a.truthy() && b.truthy())
}

/// `numpy.logical_or(x1, x2)`: true where either is non-zero.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn logical_or<T: Truthy, U: Truthy>(x1: &NdArray<T>, x2: &NdArray<U>) -> Result<NdArray<bool>> {
    x1.zip_with(x2, |a, b| a.truthy() || b.truthy())
}

/// `numpy.logical_xor(x1, x2)`: true where exactly one is non-zero.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn logical_xor<T: Truthy, U: Truthy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<bool>> {
    x1.zip_with(x2, |a, b| a.truthy() != b.truthy())
}

/// `numpy.logical_not(x)`: true where zero.
#[must_use]
pub fn logical_not<T: Truthy>(x: &NdArray<T>) -> NdArray<bool> {
    x.map(|a| !a.truthy())
}

/// `numpy.isnan(x)`.
#[must_use]
pub fn isnan<T: FloatClass>(x: &NdArray<T>) -> NdArray<bool> {
    if x.is_c_contiguous() {
        // blocks of simple loops, which the compiler turns into packed compares and narrowing stores
        let src = x.c_data();
        let mut out = vec![false; src.len()];
        num_core::simd::wide(|| {
            for (o, s) in out.chunks_mut(512).zip(src.chunks(512)) {
                for (flag, &v) in o.iter_mut().zip(s) {
                    *flag = v.is_nan_();
                }
            }
        });
        return NdArray::from_vec(out, x.shape()).unwrap_or_else(|_| unreachable!("same shape"));
    }
    x.map(|&a| a.is_nan_())
}

/// `numpy.isinf(x)`.
#[must_use]
pub fn isinf<T: FloatClass>(x: &NdArray<T>) -> NdArray<bool> {
    x.map(|&a| a.is_inf_())
}

/// `numpy.isfinite(x)`.
#[must_use]
pub fn isfinite<T: FloatClass>(x: &NdArray<T>) -> NdArray<bool> {
    x.map(|&a| !a.is_nan_() && !a.is_inf_())
}

/// `numpy.isposinf(x)`.
#[must_use]
pub fn isposinf<T: FloatClass>(x: &NdArray<T>) -> NdArray<bool> {
    x.map(|&a| a.is_pos_inf_())
}

/// `numpy.isneginf(x)`.
#[must_use]
pub fn isneginf<T: FloatClass>(x: &NdArray<T>) -> NdArray<bool> {
    x.map(|&a| a.is_neg_inf_())
}

/// `numpy.isclose(a, b, rtol, atol, equal_nan)`: `|a - b| <= atol + rtol * |b|`, infinities equal only to themselves.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn isclose<T: ResultType<U>, U: Copy>(
    a: &NdArray<T>,
    b: &NdArray<U>,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> Result<NdArray<bool>>
where
    T::Out: Promote,
{
    type F<T, U> = <<T as ResultType<U>>::Out as Promote>::Float;
    let cast = |v: f64| <F<T, U> as num_core::NumCast>::from(v).unwrap_or_else(F::<T, U>::nan);
    let (rtol, atol) = (cast(rtol), cast(atol));
    mixed(a, b, |x, y| {
        let (x, y) = (x.promote(), y.promote());
        if x.is_nan() || y.is_nan() {
            return equal_nan && x.is_nan() && y.is_nan();
        }
        if x.is_infinite() || y.is_infinite() {
            return x == y;
        }
        (x - y).abs() <= atol + rtol * y.abs()
    })
}

/// `numpy.allclose(a, b, rtol, atol, equal_nan)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn allclose<T: ResultType<U>, U: Copy>(
    a: &NdArray<T>,
    b: &NdArray<U>,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
) -> Result<bool>
where
    T::Out: Promote,
{
    Ok(isclose(a, b, rtol, atol, equal_nan)?
        .to_vec()
        .into_iter()
        .all(|c| c))
}

/// `numpy.array_equal(a1, a2, equal_nan)`: the same shape and equal elements.
#[must_use]
pub fn array_equal<T: ResultType<U>, U: Copy>(
    a1: &NdArray<T>,
    a2: &NdArray<U>,
    equal_nan: bool,
) -> bool
where
    T::Out: PartialOrd,
{
    if a1.shape() != a2.shape() {
        return false;
    }
    // the data are borrowed (a copy of each is a pass over as much memory), and compared a chunk at a time: the comparisons
    // of a chunk are combined without a branch, which vectorises, and the answer is looked at between chunks
    let (d1, d2) = (a1.c_data(), a2.c_data());
    let (s1, s2): (&[T], &[U]) = (&d1, &d2);
    s1.chunks(64).zip(s2.chunks(64)).all(|(c1, c2)| {
        c1.iter().zip(c2).fold(true, |same, (&x, &y)| {
            let (x, y) = (T::left(x), T::right(y));
            same & ((x == y)
                | (equal_nan && x.partial_cmp(&x).is_none() && y.partial_cmp(&y).is_none()))
        })
    })
}

/// `numpy.array_equiv(a1, a2)`: equal after broadcasting.
#[must_use]
pub fn array_equiv<T: ResultType<U>, U: Copy>(a1: &NdArray<T>, a2: &NdArray<U>) -> bool
where
    T::Out: PartialEq,
{
    mixed(a1, a2, |x, y| x == y).is_ok_and(|e| e.to_vec().into_iter().all(|c| c))
}

/// `numpy.all(a, axis)`: whether every element is non-zero.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn all<T: Clone + Truthy>(a: &NdArray<T>, axis: Option<isize>) -> Result<NdArray<bool>> {
    a.all(axis)
}

/// `numpy.any(a, axis)`: whether any element is non-zero.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn any<T: Clone + Truthy>(a: &NdArray<T>, axis: Option<isize>) -> Result<NdArray<bool>> {
    a.any(axis)
}

/// What `iscomplex` and `isreal` ask of an element type.
pub trait ElementKind: Copy {
    /// Whether the type is complex.
    const COMPLEX: bool;

    /// Whether the imaginary part is non-zero (always false for real types).
    fn has_imag(self) -> bool;
}

macro_rules! kind_real {
    ($($t:ty),*) => {$(impl ElementKind for $t {
        const COMPLEX: bool = false;
        fn has_imag(self) -> bool { false }
    })*};
}
kind_real!(
    i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64, bool
);

impl<T: Float> ElementKind for Complex<T> {
    const COMPLEX: bool = true;

    fn has_imag(self) -> bool {
        self.im != T::zero()
    }
}

/// `numpy.iscomplex(x)`: elements with a non-zero imaginary part.
#[must_use]
pub fn iscomplex<T: ElementKind>(x: &NdArray<T>) -> NdArray<bool> {
    x.map(|&v| v.has_imag())
}

/// `numpy.isreal(x)`: elements whose imaginary part is zero.
#[must_use]
pub fn isreal<T: ElementKind>(x: &NdArray<T>) -> NdArray<bool> {
    x.map(|&v| !v.has_imag())
}

/// `numpy.iscomplexobj(x)`: whether the element type is complex.
#[must_use]
pub const fn iscomplexobj<T: ElementKind>(_x: &NdArray<T>) -> bool {
    T::COMPLEX
}

/// `numpy.isrealobj(x)`: whether the element type is not complex.
#[must_use]
pub const fn isrealobj<T: ElementKind>(_x: &NdArray<T>) -> bool {
    !T::COMPLEX
}

/// `numpy.isfortran(a)`: Fortran-contiguous and not also C-contiguous.
#[must_use]
pub fn isfortran<T>(a: &NdArray<T>) -> bool {
    a.is_f_contiguous() && !a.is_c_contiguous()
}

/// `numpy.isscalar(element)`: true for a single number, false for an array.
pub trait IsScalar {
    /// Whether this is one value.
    fn is_scalar(&self) -> bool;
}

macro_rules! scalar_true {
    ($($t:ty),*) => {$(impl IsScalar for $t { fn is_scalar(&self) -> bool { true } })*};
}
scalar_true!(
    i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, f32, f64, bool, char, String, &str
);

impl<T: Float> IsScalar for Complex<T> {
    fn is_scalar(&self) -> bool {
        true
    }
}

impl<T> IsScalar for NdArray<T> {
    fn is_scalar(&self) -> bool {
        false
    }
}

/// `numpy.isscalar(element)`.
#[must_use]
pub fn isscalar<T: IsScalar>(element: &T) -> bool {
    element.is_scalar()
}

#[cfg(test)]
mod equal_tests {
    use super::*;

    #[test]
    fn array_equal_over_chunks() {
        for n in [0_usize, 1, 63, 64, 65, 127, 128, 129, 1000] {
            let a = NdArray::from_values((0..n).map(|i| i as f64).collect::<Vec<_>>());
            assert!(array_equal(&a, &a.copy(), false));
            for at in [0, n / 2, n.saturating_sub(1)] {
                if n == 0 {
                    continue;
                }
                let mut v = a.to_vec();
                v[at] += 1.0;
                assert!(
                    !array_equal(&a, &NdArray::from_values(v), false),
                    "n {n} at {at}"
                );
            }
        }
        let a = NdArray::from_values(vec![1.0, f64::NAN, 3.0]);
        assert!(!array_equal(&a, &a.copy(), false));
        assert!(array_equal(&a, &a.copy(), true));
        let b = NdArray::from_values(vec![1.0, 2.0, 3.0]);
        assert!(!array_equal(&a, &b, true));
        // shapes, mixed types, a transposed view, -0.0
        assert!(!array_equal(
            &b,
            &NdArray::from_values(vec![1.0, 2.0]),
            false
        ));
        assert!(array_equal(
            &NdArray::from_values(vec![1_i32, 2, 3]),
            &b,
            false
        ));
        let m = NdArray::from_vec((0..6).map(f64::from).collect(), &[2, 3]).unwrap();
        assert!(array_equal(&m.t(), &m.t().copy(), false));
        assert!(!array_equal(&m, &m.t().copy(), false));
        assert!(array_equal(
            &NdArray::from_values(vec![0.0]),
            &NdArray::from_values(vec![-0.0]),
            false
        ));
    }
}
