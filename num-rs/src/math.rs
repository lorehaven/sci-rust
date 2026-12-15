//! Mathematical functions: the ufuncs (`sin`, `exp`, `add`, `floor_divide`, ...) and the routines built on them
//! (`diff`, `gradient`, `convolve`, `interp`, `trapezoid`, ...).
//!
//! Float functions take any [`Float`] (`f32` or `f64`); NumPy converts integers to `float64` first, here that is
//! `a.astype::<f64>()`. Binary functions broadcast their two arguments.

use std::ops::{Add, Mul, Sub};

use crate::dtype::Promote;
use crate::error::{NumError, Result};
use crate::ndarray::NdArray;
use crate::promotion::{Arith, ResultType, TrueDiv};
use crate::widest::widened;
use num_core::{Complex, Float, One, Zero};

fn binary<T: Copy, U>(a: &NdArray<T>, b: &NdArray<T>, f: impl Fn(T, T) -> U) -> Result<NdArray<U>> {
    a.zip_with(b, |x, y| f(*x, *y))
}

pub(crate) fn mixed<T: ResultType<U>, U: Copy, V>(
    a: &NdArray<T>,
    b: &NdArray<U>,
    f: impl Fn(T::Out, T::Out) -> V,
) -> Result<NdArray<V>> {
    a.zip_with(b, |&x, &y| f(T::left(x), T::right(y)))
}

// ------------------------------------------------------------------------------------------------------------------
// unary float ufuncs

macro_rules! float_unary {
    ($($name:ident => $method:ident;)*) => {$(
        #[doc = concat!("`numpy.", stringify!($name), "(x)`: elementwise; integers become floats (see [`Promote`]).")]
        #[must_use]
        pub fn $name<T: Promote>(x: &NdArray<T>) -> NdArray<T::Float> {
            x.map(|&v| Float::$method(v.promote()))
        }
    )*};
}

macro_rules! float_alias {
    ($($alias:ident = $name:ident;)*) => {$(
        #[doc = concat!("`numpy.", stringify!($alias), "(x)`: the same as [`", stringify!($name), "`].")]
        #[must_use]
        pub fn $alias<T: Promote>(x: &NdArray<T>) -> NdArray<T::Float> {
            $name(x)
        }
    )*};
}

float_unary! {
    arcsin => asin; arccos => acos;
    arcsinh => asinh; arccosh => acosh; arctanh => atanh;
    sqrt => sqrt; fabs => abs;
    degrees => to_degrees; radians => to_radians;
}

/// A block kernel on `f32`.
type Kernel32 = fn(&[f32], &mut [f32]);

/// Elements per thread below which a kernel call is not split: a block kernel takes one or two nanoseconds an element, and a
/// thread costs 20 to 30 microseconds to start (a call spawns them one after the other), so a part should hold about 100
/// microseconds of work. With the `unsafe` feature the threads are already there and a part costs about a microsecond to hand
/// out, so that a part of about 10 microseconds is worth it (measured on `log` and `sin`: 30 000 values take 32 and 24
/// microseconds on one thread, 14 and 13 on four).
pub(crate) const PER_THREAD: usize = if cfg!(feature = "unsafe") {
    8192
} else {
    65_536
};

/// [`PER_THREAD`] for the kernels that take about twice as long (`tan`, `tanh`).
const PER_THREAD_HEAVY: usize = if cfg!(feature = "unsafe") {
    4096
} else {
    24_576
};

/// [`PER_THREAD`] for the kernels of two arrays (`arctan2`, `angle`, `power`).
const PER_THREAD_PAIRS: usize = if cfg!(feature = "unsafe") {
    8192
} else {
    16_384
};

/// For the kernels (exp, exp2) that are so cheap (half a nanosecond an element) that writing the fresh output costs as much as
/// computing it. Starting threads for them was measured slower with every thread count, so the default build does not split;
/// the pool of the `unsafe` build gains from 100 000 elements on (47 to 29 microseconds with eight threads).
const PER_THREAD_CHEAP: usize = if cfg!(feature = "unsafe") {
    16_384
} else {
    usize::MAX / 2
};

/// How many times more values a part of an `f32` kernel holds with the pool: it takes a quarter of the time or less of the
/// `f64` one. (The default build's thresholds are as they were.)
const F32_SCALE: usize = if cfg!(feature = "unsafe") { 4 } else { 1 };

/// `part[i] = kernel(src[i])`, `BLOCK` at a time: the elements become `f64` in a block, the kernel fills a block of results
/// (straight-line code that the compiler vectorises, see [`crate::vecmath`]) and these are converted to the result type.
fn fill_part<T: Promote, F: Float>(src: &[T], part: &mut [F], kernel: fn(&[f64], &mut [f64])) {
    use crate::vecmath::BLOCK;
    use num_core::{NumCast, ToPrimitive};
    let mut input = [0.0_f64; BLOCK];
    let mut res = [0.0_f64; BLOCK];
    for (block, slot) in src.chunks(BLOCK).zip(part.chunks_mut(BLOCK)) {
        let n = block.len();
        for (t, &v) in input[..n].iter_mut().zip(block) {
            *t = v.promote().to_f64().unwrap_or(f64::NAN);
        }
        kernel(&input[..n], &mut res[..n]);
        for (o, &f) in slot.iter_mut().zip(&res[..n]) {
            *o = <F as NumCast>::from(f).unwrap_or_else(<F as Float>::nan);
        }
    }
}

/// `f` applied to every element, by [`fill_part`] on parts of the result, one per thread for a long array. An `f64` array goes
/// through the kernel with no conversion at all. Only the result array is allocated (zeroed lazily by the system for the two
/// float types, so that each page is first written by the thread that fills it).
fn block_map<T: Promote + Sync + 'static>(
    x: &NdArray<T>,
    kernel: fn(&[f64], &mut [f64]),
    kernel32: Option<Kernel32>,
    per_thread: usize,
) -> NdArray<T::Float>
where
    T::Float: 'static,
{
    use crate::vecmath::BLOCK;
    use std::any::{Any, TypeId};
    let source = x.c_data();
    let src: &[T] = &source;
    let plain_data = (x as &dyn Any)
        .downcast_ref::<NdArray<f64>>()
        .map(NdArray::c_data);
    let plain: Option<&[f64]> = plain_data.as_deref();
    let plain32_data = (x as &dyn Any)
        .downcast_ref::<NdArray<f32>>()
        .map(NdArray::c_data);
    let plain32: Option<&[f32]> = plain32_data.as_deref();
    let boxed: Box<dyn Any> = if TypeId::of::<T::Float>() == TypeId::of::<f64>() {
        let mut out = vec![0.0_f64; src.len()];
        crate::parallel::fill_parallel(&mut out, per_thread, |start, part| {
            if let Some(p) = &plain {
                for (ib, ob) in p[start..].chunks(BLOCK).zip(part.chunks_mut(BLOCK)) {
                    kernel(ib, ob);
                }
            } else {
                fill_part(&src[start..], part, kernel);
            }
        });
        Box::new(out)
    } else if TypeId::of::<T::Float>() == TypeId::of::<f32>() {
        let mut out = vec![0.0_f32; src.len()];
        crate::parallel::fill_parallel(
            &mut out,
            per_thread.saturating_mul(F32_SCALE),
            |start, part| {
                if let (Some(k), Some(p)) = (kernel32, plain32) {
                    // single precision all the way: no conversion
                    for (ib, ob) in p[start..].chunks(BLOCK).zip(part.chunks_mut(BLOCK)) {
                        k(ib, ob);
                    }
                } else {
                    fill_part(&src[start..], part, kernel);
                }
            },
        );
        Box::new(out)
    } else {
        let mut out = vec![T::Float::zero(); src.len()];
        fill_part(src, &mut out, kernel);
        Box::new(out)
    };
    let out = *boxed
        .downcast::<Vec<T::Float>>()
        .unwrap_or_else(|_| unreachable!("the vector was built as that type"));
    NdArray::from_vec(out, x.shape()).unwrap_or_else(|_| unreachable!("same shape"))
}

macro_rules! block_unary {
    ($($name:ident => $kernel:ident, $k32:expr, $per:expr, $what:literal;)*) => {$(
        #[doc = concat!("`numpy.", stringify!($name), "(x)`: elementwise; integers become floats (see [`Promote`]). ", $what)]
        #[must_use]
        pub fn $name<T: Promote + Sync + 'static>(x: &NdArray<T>) -> NdArray<T::Float>
        where
            T::Float: 'static,
        {
            block_map(x, crate::vecmath::$kernel, $k32, $per)
        }
    )*};
}

block_unary! {
    sin => sin_block, Some(crate::vecmath32::sin_block32), PER_THREAD, "Computed to about one ulp in straight-line code, which the compiler vectorises. An `f32` array is computed in `f32` (eight lanes at a time), to two `f32` ulps at most.";
    cos => cos_block, Some(crate::vecmath32::cos_block32), PER_THREAD, "Computed to about one ulp in straight-line code, which the compiler vectorises. An `f32` array is computed in `f32` (eight lanes at a time), to two `f32` ulps at most.";
    tan => tan_block, None, PER_THREAD_HEAVY, "Computed to about one ulp in straight-line code, which the compiler vectorises.";
    exp => exp_block, Some(crate::vecmath32::exp_block32), PER_THREAD_CHEAP, "Computed to about 1.5 ulp in straight-line code, which the compiler vectorises. An `f32` array is computed in `f32` (eight lanes at a time), to two `f32` ulps at most.";
    arctan => atan_block, None, PER_THREAD, "Computed to about one ulp (the C library's own method, with fused multiply-adds) in straight-line code, which the compiler vectorises.";
    sinh => sinh_block, None, PER_THREAD, "Computed to two ulps at most in straight-line code, which the compiler vectorises.";
    cosh => cosh_block, None, PER_THREAD, "Computed to two ulps at most in straight-line code, which the compiler vectorises.";
    tanh => tanh_block, None, PER_THREAD_HEAVY, "Computed to two ulps at most in straight-line code, which the compiler vectorises.";
    exp2 => exp2_block, None, PER_THREAD_CHEAP, "Computed to about one ulp in straight-line code, which the compiler vectorises.";
    expm1 => expm1_block, None, PER_THREAD, "Computed to about one ulp in straight-line code, which the compiler vectorises.";
    log => log_block, Some(crate::vecmath32::log_block32), PER_THREAD, "Computed to about one ulp in straight-line code, which the compiler vectorises. An `f32` array is computed in `f32` (eight lanes at a time), to two `f32` ulps at most.";
    log2 => log2_block, None, PER_THREAD, "Computed to about one ulp in straight-line code, which the compiler vectorises.";
    log10 => log10_block, None, PER_THREAD, "Computed to about one ulp in straight-line code, which the compiler vectorises.";
    log1p => log1p_block, None, PER_THREAD, "Computed to about one ulp in straight-line code, which the compiler vectorises.";
    cbrt => cbrt_block, None, PER_THREAD, "Computed to about one ulp in straight-line code, which the compiler vectorises.";
}

/// `numpy.atan(x)`: the same as [`arctan`].
#[must_use]
pub fn atan<T: Promote + Sync + 'static>(x: &NdArray<T>) -> NdArray<T::Float>
where
    T::Float: 'static,
{
    arctan(x)
}

float_alias! {
    asin = arcsin; acos = arccos;
    asinh = arcsinh; acosh = arccosh; atanh = arctanh;
    rad2deg = degrees; deg2rad = radians;
}

/// Rounding towards an integer value: a float is rounded, an integer stays as it is (as in NumPy 2).
pub trait Rounding: Copy {
    /// `floor(self)`.
    fn floor_(self) -> Self;
    /// `ceil(self)`.
    fn ceil_(self) -> Self;
    /// `trunc(self)`.
    fn trunc_(self) -> Self;
}

macro_rules! rounding_int {
    ($($t:ty),*) => {$(impl Rounding for $t {
        fn floor_(self) -> Self { self }
        fn ceil_(self) -> Self { self }
        fn trunc_(self) -> Self { self }
    })*};
}
macro_rules! rounding_float {
    ($($t:ty),*) => {$(impl Rounding for $t {
        fn floor_(self) -> Self { self.floor() }
        fn ceil_(self) -> Self { self.ceil() }
        fn trunc_(self) -> Self { self.trunc() }
    })*};
}
rounding_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, bool);
rounding_float!(f32, f64);

/// `numpy.floor(x)`: floats rounded down, integers unchanged.
#[must_use]
pub fn floor<T: Rounding>(x: &NdArray<T>) -> NdArray<T> {
    x.map(|&v| v.floor_())
}

/// `numpy.ceil(x)`: floats rounded up, integers unchanged.
#[must_use]
pub fn ceil<T: Rounding>(x: &NdArray<T>) -> NdArray<T> {
    x.map(|&v| v.ceil_())
}

/// `numpy.trunc(x)`: floats rounded towards zero, integers unchanged.
#[must_use]
pub fn trunc<T: Rounding>(x: &NdArray<T>) -> NdArray<T> {
    x.map(|&v| v.trunc_())
}

/// `numpy.fix(x)`: the same as [`trunc`].
#[must_use]
pub fn fix<T: Rounding>(x: &NdArray<T>) -> NdArray<T> {
    trunc(x)
}

/// `numpy.reciprocal(x)` of floats.
#[must_use]
pub fn reciprocal<T: Float>(x: &NdArray<T>) -> NdArray<T> {
    x.map(|&v| v.recip())
}

/// `numpy.rint(x)`: to the nearest integer value, halves to even; integers become floats.
#[must_use]
pub fn rint<T: Promote>(x: &NdArray<T>) -> NdArray<T::Float> {
    use num_core::{NumCast, ToPrimitive};
    x.map(|&v| {
        let v = v.promote();
        // through `f64`, which holds every `f32`, so that the rounding is the processor's own (one instruction)
        v.to_f64()
            .and_then(|w| <T::Float as NumCast>::from(w.round_ties_even()))
            .unwrap_or(v)
    })
}

/// `numpy.around(a, decimals)` (and `numpy.round`): to the given decimals, halves to even.
#[must_use]
pub fn around(a: &NdArray<f64>, decimals: i32) -> NdArray<f64> {
    a.round(decimals)
}

/// `numpy.sinc(x)`: `sin(pi x) / (pi x)`, one at zero.
#[must_use]
pub fn sinc<T: Promote>(x: &NdArray<T>) -> NdArray<T::Float> {
    let pi =
        <T::Float as num_core::NumCast>::from(std::f64::consts::PI).unwrap_or_else(T::Float::one);
    let tiny = <T::Float as num_core::NumCast>::from(1e-20).unwrap_or_else(T::Float::zero);
    x.map(|&v| {
        let v = v.promote();
        let y = pi * if v == T::Float::zero() { tiny } else { v };
        y.sin() / y
    })
}

/// `numpy.i0(x)`: the modified Bessel function of the first kind and order zero.
#[must_use]
pub fn i0<T: Promote>(x: &NdArray<T>) -> NdArray<T::Float> {
    x.map(|&v| {
        let v = v.promote();
        let four = <T::Float as num_core::NumCast>::from(4.0).unwrap_or_else(T::Float::one);
        let tolerance =
            <T::Float as num_core::NumCast>::from(1e-17).unwrap_or_else(T::Float::epsilon);
        let q = v * v / four;
        let (mut term, mut sum) = (T::Float::one(), T::Float::one());
        let mut k = T::Float::one();
        for _ in 1..500 {
            term = term * q / (k * k);
            sum = sum + term;
            k = k + T::Float::one();
            if term < sum * tolerance {
                break;
            }
        }
        sum
    })
}

/// [`i0`] of a block of `f64` (at most 256), by the same series with the same rounding, the terms of all the values added
/// together step by step so that the divisions and products run side by side (a series on its own is one chain of dependent
/// divisions). A value whose series has converged goes on being added to: the terms are below its rounding by then and only get
/// smaller, so its sum does not change, which is why the results are those of [`i0`] one value at a time.
pub(crate) fn i0_block(xs: &[f64], out: &mut [f64]) {
    const TOLERANCE: f64 = 1e-17;
    let n = xs.len();
    let mut q = [0.0_f64; 256];
    let mut term = [1.0_f64; 256];
    let mut sum = [1.0_f64; 256];
    for (q, &x) in q[..n].iter_mut().zip(xs) {
        *q = x * x / 4.0;
    }
    let mut k = 1.0_f64;
    for _ in 1..500 {
        let kk = k * k;
        let mut done = true;
        for ((t, s), &q) in term[..n].iter_mut().zip(sum[..n].iter_mut()).zip(&q[..n]) {
            *t = *t * q / kk;
            *s += *t;
            done &= *t < *s * TOLERANCE;
        }
        k += 1.0;
        if done {
            break;
        }
    }
    out[..n].copy_from_slice(&sum[..n]);
}

/// `numpy.nan_to_num(x, nan, posinf, neginf)`: NaN to `nan`, infinities to `posinf`/`neginf` (the largest/smallest
/// finite numbers if not given).
#[must_use]
pub fn nan_to_num<T: Float>(
    x: &NdArray<T>,
    nan: T,
    posinf: Option<T>,
    neginf: Option<T>,
) -> NdArray<T> {
    let (hi, lo) = (
        posinf.unwrap_or_else(T::max_value),
        neginf.unwrap_or_else(T::min_value),
    );
    x.map(|&v| {
        if v.is_nan() {
            nan
        } else if v == T::infinity() {
            hi
        } else if v == T::neg_infinity() {
            lo
        } else {
            v
        }
    })
}

/// `numpy.signbit(x)`: whether the sign bit is set (also for `-0.0` and NaNs).
#[must_use]
pub fn signbit<T: Float>(x: &NdArray<T>) -> NdArray<bool> {
    x.map(|&v| v.is_sign_negative())
}

/// `numpy.modf(x)`: the fractional and integral parts, both with the sign of `x`.
#[must_use]
pub fn modf<T: Promote<Float = f64>>(x: &NdArray<T>) -> (NdArray<f64>, NdArray<f64>) {
    let x = x.map(|&v| v.promote());
    (
        x.map(|&v| {
            if v.is_infinite() {
                0.0_f64.copysign(v)
            } else {
                v.fract().copysign(v)
            }
        }),
        x.map(|&v| v.trunc()),
    )
}

/// `numpy.frexp(x)`: mantissa in `[0.5, 1)` and exponent with `x = mantissa * 2**exponent`.
#[must_use]
pub fn frexp<T: Promote<Float = f64>>(x: &NdArray<T>) -> (NdArray<f64>, NdArray<i32>) {
    let x = &x.map(|&v| v.promote());
    let split = |v: f64| -> (f64, i32) {
        if v == 0.0 || !v.is_finite() {
            return (v, 0);
        }
        let bits = v.to_bits();
        let exp = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
        if exp == 0 {
            // subnormal: scale up first
            let (m, e) = {
                let scaled = v * 2.0_f64.powi(54);
                let b = scaled.to_bits();
                (
                    f64::from_bits((b & !(0x7ff << 52)) | (1022 << 52)),
                    i32::try_from((b >> 52) & 0x7ff).unwrap_or(0) - 1022 - 54,
                )
            };
            return (m, e);
        }
        (
            f64::from_bits((bits & !(0x7ff << 52)) | (1022 << 52)),
            exp - 1022,
        )
    };
    (x.map(|&v| split(v).0), x.map(|&v| split(v).1))
}

/// `numpy.ldexp(x1, x2)`: `x1 * 2**x2`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn ldexp<T: Promote<Float = f64>>(x1: &NdArray<T>, x2: &NdArray<i32>) -> Result<NdArray<f64>> {
    x1.zip_with(x2, |&m, &e| {
        let m = m.promote();
        // two steps, so that a large exponent does not overflow before the mantissa pulls it back
        let half = e / 2;
        m * 2.0_f64.powi(half) * 2.0_f64.powi(e - half)
    })
}

/// `numpy.nextafter(x1, x2)`: the next representable number after `x1` towards `x2`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn nextafter<T: Promote<Float = f64>>(
    x1: &NdArray<T>,
    x2: &NdArray<T>,
) -> Result<NdArray<f64>> {
    binary(x1, x2, |a, b| {
        let (a, b) = (a.promote(), b.promote());
        if a.is_nan() || b.is_nan() {
            return f64::NAN;
        }
        if a == b {
            return b;
        }
        if a == 0.0 {
            return f64::from_bits(1).copysign(b);
        }
        let bits = a.to_bits();
        f64::from_bits(if (a < b) == (a > 0.0) {
            bits + 1
        } else {
            bits - 1
        })
    })
}

/// `numpy.spacing(x)`: the distance from `x` to the next number away from zero.
#[must_use]
pub fn spacing<T: Promote<Float = f64>>(x: &NdArray<T>) -> NdArray<f64> {
    x.map(|&v| {
        let v = v.promote();
        if !v.is_finite() {
            return f64::NAN;
        }
        let toward = if v.is_sign_negative() {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        let next = nextafter(
            &NdArray::from_values(vec![v]),
            &NdArray::from_values(vec![toward]),
        )
        .map_or(f64::NAN, |a| a.to_vec()[0]);
        next - v
    })
}

// ------------------------------------------------------------------------------------------------------------------
// signs, absolute value and other arithmetic that integers share with floats

/// Types with an absolute value that does not change `-0.0` into trouble (`numpy.absolute`).
pub trait Absolute: Sized {
    /// `abs(self)`; the smallest signed integer stays as it is.
    fn absolute(self) -> Self;
}

macro_rules! absolute_signed {
    ($($t:ty),*) => {$(impl Absolute for $t { fn absolute(self) -> Self { self.wrapping_abs() } })*};
}
macro_rules! absolute_unsigned {
    ($($t:ty),*) => {$(impl Absolute for $t { fn absolute(self) -> Self { self } })*};
}
macro_rules! absolute_float {
    ($($t:ty),*) => {$(impl Absolute for $t { fn absolute(self) -> Self { self.abs() } })*};
}
absolute_signed!(i8, i16, i32, i64, isize);
absolute_unsigned!(u8, u16, u32, u64, usize);
absolute_float!(f32, f64);

/// `numpy.absolute(x)` (and `numpy.abs`).
#[must_use]
pub fn absolute<T: Absolute + Copy>(x: &NdArray<T>) -> NdArray<T> {
    x.map(|&v| v.absolute())
}

/// Types with a sign (`numpy.sign`).
pub trait Signum: Sized {
    /// -1, 0 or 1 of the type (NaN stays NaN).
    fn sign(self) -> Self;
}

macro_rules! signum_signed {
    ($($t:ty),*) => {$(impl Signum for $t { fn sign(self) -> Self { self.signum() } })*};
}
macro_rules! signum_unsigned {
    ($($t:ty),*) => {$(impl Signum for $t { fn sign(self) -> Self { Self::from(self > 0) } })*};
}
macro_rules! signum_float {
    ($($t:ty),*) => {$(impl Signum for $t {
        fn sign(self) -> Self {
            if self.is_nan() { self } else if self > 0.0 { 1.0 } else if self < 0.0 { -1.0 } else { 0.0 }
        }
    })*};
}
signum_signed!(i8, i16, i32, i64, isize);
signum_unsigned!(u8, u16, u32, u64, usize);
signum_float!(f32, f64);

/// `numpy.sign(x)`.
#[must_use]
pub fn sign<T: Signum + Copy>(x: &NdArray<T>) -> NdArray<T> {
    x.map(|&v| v.sign())
}

/// `numpy.negative(x)`.
#[must_use]
pub fn negative<T: Arith>(x: &NdArray<T>) -> NdArray<T> {
    x.map(|&v| v.neg_())
}

/// `numpy.positive(x)`: a copy.
#[must_use]
pub fn positive<T: Clone>(x: &NdArray<T>) -> NdArray<T> {
    x.copy()
}

/// `numpy.square(x)`.
#[must_use]
pub fn square<T: Mul<Output = T> + Copy>(x: &NdArray<T>) -> NdArray<T> {
    x.map(|&v| v * v)
}

// ------------------------------------------------------------------------------------------------------------------
// binary ufuncs

/// `numpy.add(x1, x2)`.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn add<T: ResultType<U>, U: Copy>(x1: &NdArray<T>, x2: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: Arith,
{
    mixed(x1, x2, Arith::add_)
}

/// `numpy.subtract(x1, x2)`.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn subtract<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Arith,
{
    mixed(x1, x2, Arith::sub_)
}

/// `numpy.multiply(x1, x2)`.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn multiply<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Arith,
{
    mixed(x1, x2, Arith::mul_)
}

/// `numpy.divide(x1, x2)`: float division (integers become floats).
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn divide<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<<T::Out as TrueDiv>::Out>>
where
    T::Out: TrueDiv + crate::logic::FloatClass,
    <T::Out as TrueDiv>::Out: crate::logic::FloatClass,
{
    use std::cell::Cell;

    use crate::errstate::{FpError, report};
    use crate::logic::FloatClass;
    let (by_zero, invalid, overflow) = (Cell::new(false), Cell::new(false), Cell::new(false));
    let out = mixed(x1, x2, |a, b| {
        let q = a.true_div(b);
        let (a_nan, b_nan) = (a.is_nan_(), b.is_nan_());
        if !a_nan && !b_nan {
            if q.is_nan_() {
                invalid.set(true);
            } else if q.is_inf_() {
                if b.is_zero_() {
                    by_zero.set(true);
                } else if !a.is_inf_() {
                    overflow.set(true);
                }
            }
        }
        q
    })?;
    if by_zero.get() {
        report(FpError::Divide, "divide")?;
    }
    if invalid.get() {
        report(FpError::Invalid, "divide")?;
    }
    if overflow.get() {
        report(FpError::Over, "divide")?;
    }
    Ok(out)
}

/// `numpy.true_divide(x1, x2)`: the same as [`divide`].
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn true_divide<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<<T::Out as TrueDiv>::Out>>
where
    T::Out: TrueDiv + crate::logic::FloatClass,
    <T::Out as TrueDiv>::Out: crate::logic::FloatClass,
{
    divide(x1, x2)
}

/// Floor division and the remainder that goes with it, as Python and NumPy define them.
pub trait DivMod: Sized + Copy {
    /// `x // y`.
    fn floor_div(self, y: Self) -> Self;
    /// `x % y`, with the sign of `y`.
    fn py_rem(self, y: Self) -> Self;
}

macro_rules! divmod_signed {
    ($($t:ty),*) => {$(impl DivMod for $t {
        fn floor_div(self, y: Self) -> Self {
            if y == 0 { return 0; }
            let q = self.wrapping_div(y);
            if self.wrapping_rem(y) != 0 && ((self < 0) != (y < 0)) { q - 1 } else { q }
        }
        fn py_rem(self, y: Self) -> Self {
            if y == 0 { return 0; }
            let r = self.wrapping_rem(y);
            if r != 0 && ((r < 0) != (y < 0)) { r + y } else { r }
        }
    })*};
}
macro_rules! divmod_unsigned {
    ($($t:ty),*) => {$(impl DivMod for $t {
        fn floor_div(self, y: Self) -> Self { if y == 0 { 0 } else { self / y } }
        fn py_rem(self, y: Self) -> Self { if y == 0 { 0 } else { self % y } }
    })*};
}
divmod_signed!(i8, i16, i32, i64, isize);
divmod_unsigned!(u8, u16, u32, u64, usize);

/// The pair NumPy's `npy_divmod` computes for floats: floor quotient and remainder with the sign of the divisor.
fn divmod_pair<T: Float + std::ops::Rem<Output = T>>(a: T, b: T) -> (T, T) {
    let zero = T::zero();
    let one = T::one();
    if b == zero {
        return (a / b, a % b);
    }
    let mut modulo = a % b;
    let mut div = (a - modulo) / b;
    if modulo == zero {
        modulo = zero.copysign(b);
    } else if (b < zero) != (modulo < zero) {
        modulo = modulo + b;
        div = div - one;
    }
    let floordiv = if div == zero {
        zero.copysign(a / b)
    } else {
        let f = div.floor();
        if div - f > T::from(0.5).unwrap_or(one) {
            f + one
        } else {
            f
        }
    };
    (floordiv, modulo)
}

macro_rules! divmod_float {
    ($($t:ty),*) => {$(impl DivMod for $t {
        fn floor_div(self, y: Self) -> Self { divmod_pair(self, y).0 }
        fn py_rem(self, y: Self) -> Self { divmod_pair(self, y).1 }
    })*};
}
divmod_float!(f32, f64);

/// `numpy.floor_divide(x1, x2)`: `x1 // x2` (zero for integers divided by zero, as NumPy gives).
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn floor_divide<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: DivMod,
{
    mixed(x1, x2, T::Out::floor_div)
}

/// `numpy.remainder(x1, x2)` (and `mod`): `x1 % x2` with the sign of `x2`.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn remainder<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: DivMod,
{
    mixed(x1, x2, T::Out::py_rem)
}

/// `numpy.divmod(x1, x2)`: `(x1 // x2, x1 % x2)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn divmod<T: DivMod>(x1: &NdArray<T>, x2: &NdArray<T>) -> Result<(NdArray<T>, NdArray<T>)> {
    Ok((floor_divide(x1, x2)?, remainder(x1, x2)?))
}

/// `numpy.fmod(x1, x2)`: the remainder with the sign of `x1` (C's `fmod`), for floats.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn fmod<T: ResultType<U>, U: Copy>(x1: &NdArray<T>, x2: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: Float + std::ops::Rem<Output = T::Out>,
{
    mixed(x1, x2, |a, b| a % b)
}

/// `numpy.power(x1, x2)` for floats.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn power<T: ResultType<U> + Sync, U: Copy + Sync>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Float + 'static,
{
    // NumPy's fast paths for a scalar exponent: 2 squares, 0.5 takes the root, -1 divides, 1 and 0 need no power at all
    if x2.size() == 1 && x2.ndim() == 0 {
        let e = num_core::ToPrimitive::to_f64(&T::right(x2.to_vec()[0])).unwrap_or(f64::NAN);
        let one = <T::Out as num_core::One>::one();
        if e == 2.0 {
            return Ok(x1.map(|&v| {
                let v = T::left(v);
                v * v
            }));
        } else if e == 0.5 {
            return Ok(x1.map(|&v| T::left(v).sqrt()));
        } else if e == -1.0 {
            return Ok(x1.map(|&v| one / T::left(v)));
        } else if e == 1.0 {
            return Ok(x1.map(|&v| T::left(v)));
        }
    }
    // the general case: the logarithm and the exponential in straight-line code, when every pair is an ordinary one
    if let Some(done) = power_fast(x1, x2) {
        return Ok(done);
    }
    mixed(x1, x2, Float::powf)
}

/// [`power`] by the fast kernel; `None` when it does not apply (the shapes need broadcasting, or some pair is not ordinary).
fn power_fast<T: ResultType<U> + Sync, U: Copy + Sync>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Option<NdArray<T::Out>>
where
    T::Out: Float + 'static,
{
    use num_core::{NumCast, ToPrimitive};
    if x2.size() != 1 && x2.shape() != x1.shape() {
        return None;
    }
    // a value that does not convert becomes NaN, which the kernel refuses (and the C library's `pow` then runs)
    let (xd, yd) = (x1.c_data(), x2.c_data());
    let (xs, ys): (&[T], &[U]) = (&xd, &yd);
    let scalar_y = (ys.len() == 1).then(|| T::right(ys[0]).to_f64().unwrap_or(f64::NAN));
    if scalar_y.is_some_and(|y| !y.is_finite()) {
        return None;
    }
    let ok = std::sync::atomic::AtomicBool::new(true);
    let mut done = vec![0.0_f64; xs.len()];
    crate::parallel::fill_parallel(&mut done, PER_THREAD_PAIRS, |start, part| {
        let fill_x = |at: usize, buf: &mut [f64]| {
            for (b, &v) in buf.iter_mut().zip(&xs[at..]) {
                *b = T::left(v).to_f64().unwrap_or(f64::NAN);
            }
        };
        let fill_y = |at: usize, buf: &mut [f64]| {
            for (b, &v) in buf.iter_mut().zip(&ys[at..]) {
                *b = T::right(v).to_f64().unwrap_or(f64::NAN);
            }
        };
        if !crate::fastmath::pow_chunk(start, part, scalar_y, &fill_x, &fill_y) {
            ok.store(false, std::sync::atomic::Ordering::Relaxed);
        }
    });
    if !ok.load(std::sync::atomic::Ordering::Relaxed) {
        return None;
    }
    // for an f64 result the array is the answer; for another type it is converted
    let boxed: Box<dyn std::any::Any> = Box::new(done);
    let data: Vec<T::Out> = match boxed.downcast::<Vec<T::Out>>() {
        Ok(same) => *same,
        Err(other) => other
            .downcast::<Vec<f64>>()
            .ok()?
            .into_iter()
            .map(|v| <T::Out as NumCast>::from(v).unwrap_or_else(<T::Out as Float>::nan))
            .collect(),
    };
    NdArray::from_vec(data, x1.shape()).ok()
}

/// `numpy.pow(x1, x2)`: the same as [`power`].
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn pow<T: ResultType<U> + Sync, U: Copy + Sync>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: Float + 'static,
{
    power(x1, x2)
}

/// `numpy.power(x1, x2)` for integers.
///
/// # Errors
/// `ValueError` for a negative exponent ("Integers to negative integer powers are not allowed.") or shapes that do not
/// broadcast.
pub fn power_int(x1: &NdArray<i64>, x2: &NdArray<i64>) -> Result<NdArray<i64>> {
    if x2.to_vec().iter().any(|&e| e < 0) {
        return Err(NumError::value(
            "Integers to negative integer powers are not allowed.",
        ));
    }
    binary(x1, x2, |a, e| {
        a.wrapping_pow(u32::try_from(e).unwrap_or(u32::MAX))
    })
}

/// `numpy.float_power(x1, x2)`: always in `f64`.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn float_power<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<f64>>
where
    T::Out: Promote,
{
    mixed(x1, x2, |a, b| {
        num_core::ToPrimitive::to_f64(&a.promote())
            .unwrap_or(f64::NAN)
            .powf(num_core::ToPrimitive::to_f64(&b.promote()).unwrap_or(f64::NAN))
    })
}

/// `numpy.maximum(x1, x2)`: the larger, NaN if either is NaN.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn maximum<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: PartialOrd,
{
    mixed(x1, x2, |a, b| {
        // `b` wins when it is larger or a NaN; `a` stays when it is a NaN (nothing is larger than it) - one select
        if b > a || b.partial_cmp(&b).is_none() {
            b
        } else {
            a
        }
    })
}

/// `numpy.minimum(x1, x2)`: the smaller, NaN if either is NaN.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn minimum<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<T::Out>>
where
    T::Out: PartialOrd,
{
    mixed(x1, x2, |a, b| {
        if b < a || b.partial_cmp(&b).is_none() {
            b
        } else {
            a
        }
    })
}

/// `numpy.fmax(x1, x2)`: the larger, ignoring a NaN.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn fmax<T: ResultType<U>, U: Copy>(x1: &NdArray<T>, x2: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: PartialOrd,
{
    mixed(x1, x2, |a, b| {
        if b.partial_cmp(&b).is_none() || a >= b {
            a
        } else {
            b
        }
    })
}

/// `numpy.fmin(x1, x2)`: the smaller, ignoring a NaN.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn fmin<T: ResultType<U>, U: Copy>(x1: &NdArray<T>, x2: &NdArray<U>) -> Result<NdArray<T::Out>>
where
    T::Out: PartialOrd,
{
    mixed(x1, x2, |a, b| {
        if b.partial_cmp(&b).is_none() || a <= b {
            a
        } else {
            b
        }
    })
}

/// `numpy.hypot(x1, x2)`: `sqrt(x1**2 + x2**2)`.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn hypot<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<<T::Out as Promote>::Float>>
where
    T::Out: Promote,
{
    mixed(x1, x2, |a, b| Float::hypot(a.promote(), b.promote()))
}

/// `numpy.arctan2(x1, x2)`: the angle of the point `(x2, x1)`.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn arctan2<T: ResultType<U> + 'static, U: Copy + 'static>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<<T::Out as Promote>::Float>>
where
    T::Out: Promote,
{
    if x1.shape() != x2.shape() {
        return mixed(x1, x2, |a, b| Float::atan2(a.promote(), b.promote()));
    }
    // two `f64` arrays: the kernel on parts of the result, one per thread for a long array
    {
        use std::any::Any;
        if let (Some(ya), Some(xa)) = (
            (x1 as &dyn Any).downcast_ref::<NdArray<f64>>(),
            (x2 as &dyn Any).downcast_ref::<NdArray<f64>>(),
        ) {
            let (yd, xd) = (ya.c_data(), xa.c_data());
            let (ys, xs): (&[f64], &[f64]) = (&yd, &xd);
            let mut out = vec![0.0_f64; ys.len()];
            crate::parallel::fill_parallel(&mut out, PER_THREAD_PAIRS, |start, part| {
                let blocks = ys[start..]
                    .chunks(crate::vecmath::BLOCK)
                    .zip(xs[start..].chunks(crate::vecmath::BLOCK));
                for ((yb, xb), ob) in blocks.zip(part.chunks_mut(crate::vecmath::BLOCK)) {
                    crate::vecmath::atan2_block(yb, xb, ob);
                }
            });
            let boxed: Box<dyn Any> = Box::new(out);
            if let Ok(done) = boxed.downcast::<Vec<<T::Out as Promote>::Float>>() {
                return NdArray::from_vec(*done, x1.shape());
            }
        }
    }
    // arrays of one shape: a block at a time through the kernel (see `block_map`)
    use crate::vecmath::{BLOCK, atan2_block};
    use num_core::{NumCast, ToPrimitive};
    let (sa, sb) = (x1.c_data(), x2.c_data());
    let (a, b): (&[T], &[U]) = (&sa, &sb);
    let mut out: Vec<<T::Out as Promote>::Float> = Vec::with_capacity(a.len());
    let (mut ys, mut xs, mut res) = ([0.0_f64; BLOCK], [0.0_f64; BLOCK], [0.0_f64; BLOCK]);
    for (ab, bb) in a.chunks(BLOCK).zip(b.chunks(BLOCK)) {
        let n = ab.len();
        for (t, &v) in ys[..n].iter_mut().zip(ab) {
            *t = T::left(v).promote().to_f64().unwrap_or(f64::NAN);
        }
        for (t, &v) in xs[..n].iter_mut().zip(bb) {
            *t = T::right(v).promote().to_f64().unwrap_or(f64::NAN);
        }
        atan2_block(&ys[..n], &xs[..n], &mut res[..n]);
        out.extend(res[..n].iter().map(|&f| {
            <<T::Out as Promote>::Float as NumCast>::from(f)
                .unwrap_or_else(<<T::Out as Promote>::Float as Float>::nan)
        }));
    }
    NdArray::from_vec(out, x1.shape())
}

/// `numpy.atan2(x1, x2)`: the same as [`arctan2`].
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn atan2<T: ResultType<U> + 'static, U: Copy + 'static>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<<T::Out as Promote>::Float>>
where
    T::Out: Promote,
{
    arctan2(x1, x2)
}

/// `numpy.copysign(x1, x2)`: the magnitude of `x1` with the sign of `x2`.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn copysign<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<<T::Out as Promote>::Float>>
where
    T::Out: Promote,
{
    mixed(x1, x2, |a, b| Float::copysign(a.promote(), b.promote()))
}

/// `numpy.heaviside(x1, x2)`: 0 below zero, `x2` at zero, 1 above.
///
/// The two arrays may differ in type; both become their common type (see [`ResultType`]).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn heaviside<T: ResultType<U>, U: Copy>(
    x1: &NdArray<T>,
    x2: &NdArray<U>,
) -> Result<NdArray<<T::Out as Promote>::Float>>
where
    T::Out: Promote,
{
    mixed(x1, x2, |a, h| {
        let (a, h) = (a.promote(), h.promote());
        let zero = <T::Out as Promote>::Float::zero();
        if a.is_nan() {
            a
        } else if a == zero {
            h
        } else if a < zero {
            zero
        } else {
            <T::Out as Promote>::Float::one()
        }
    })
}

/// `numpy.logaddexp(x1, x2)`: `log(exp(x1) + exp(x2))` without overflow.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn logaddexp<T: Promote<Float = f64>>(
    x1: &NdArray<T>,
    x2: &NdArray<T>,
) -> Result<NdArray<f64>> {
    binary(x1, x2, |x, y| {
        let (x, y) = (x.promote(), y.promote());
        if x == y {
            x + std::f64::consts::LN_2
        } else {
            let d = x - y;
            if d > 0.0 {
                x + (-d).exp().ln_1p()
            } else if d <= 0.0 {
                y + d.exp().ln_1p()
            } else {
                d
            }
        }
    })
}

/// `numpy.logaddexp2(x1, x2)`: `log2(2**x1 + 2**x2)` without overflow.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn logaddexp2<T: Promote<Float = f64>>(
    x1: &NdArray<T>,
    x2: &NdArray<T>,
) -> Result<NdArray<f64>> {
    binary(x1, x2, |x, y| {
        let (x, y) = (x.promote(), y.promote());
        if x == y {
            x + 1.0
        } else {
            let d = x - y;
            if d > 0.0 {
                x + std::f64::consts::LOG2_E * (-d).exp2().ln_1p()
            } else if d <= 0.0 {
                y + std::f64::consts::LOG2_E * d.exp2().ln_1p()
            } else {
                d
            }
        }
    })
}

fn gcd_of(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// `numpy.gcd(x1, x2)`: the greatest common divisor (non-negative).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn gcd(x1: &NdArray<i64>, x2: &NdArray<i64>) -> Result<NdArray<i64>> {
    binary(x1, x2, |a, b| {
        i64::try_from(gcd_of(a.unsigned_abs(), b.unsigned_abs())).unwrap_or(i64::MAX)
    })
}

/// `numpy.lcm(x1, x2)`: the least common multiple (non-negative).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn lcm(x1: &NdArray<i64>, x2: &NdArray<i64>) -> Result<NdArray<i64>> {
    binary(x1, x2, |a, b| {
        let g = gcd_of(a.unsigned_abs(), b.unsigned_abs());
        a.unsigned_abs().checked_div(g).map_or(0, |q| {
            i64::try_from(q * b.unsigned_abs()).unwrap_or(i64::MAX)
        })
    })
}

// ------------------------------------------------------------------------------------------------------------------
// complex numbers

/// `numpy.conjugate(x)` (and `conj`).
#[must_use]
pub fn conjugate<T: Float>(x: &NdArray<Complex<T>>) -> NdArray<Complex<T>> {
    x.map(|z| Complex {
        re: z.re,
        im: -z.im,
    })
}

/// `numpy.conj(x)`: the same as [`conjugate`].
#[must_use]
pub fn conj<T: Float>(x: &NdArray<Complex<T>>) -> NdArray<Complex<T>> {
    conjugate(x)
}

/// `numpy.real(val)` of a complex array.
#[must_use]
pub fn real<T: Float>(val: &NdArray<Complex<T>>) -> NdArray<T> {
    val.map(|z| z.re)
}

/// `numpy.imag(val)` of a complex array.
#[must_use]
pub fn imag<T: Float>(val: &NdArray<Complex<T>>) -> NdArray<T> {
    val.map(|z| z.im)
}

/// `numpy.angle(z, deg)` of a complex array.
#[must_use]
pub fn angle(z: &NdArray<Complex<f64>>, deg: bool) -> NdArray<f64> {
    use crate::vecmath::{BLOCK, atan2_block};
    let data = z.c_data();
    let values: &[Complex<f64>] = &data;
    let mut out = vec![0.0_f64; values.len()];
    // the parts are taken apart a block at a time and go through the kernel of `arctan2`
    crate::parallel::fill_parallel(&mut out, PER_THREAD_PAIRS, |start, part| {
        let (mut im, mut re) = ([0.0_f64; BLOCK], [0.0_f64; BLOCK]);
        for (zs, ob) in values[start..].chunks(BLOCK).zip(part.chunks_mut(BLOCK)) {
            let n = ob.len();
            for ((i, r), c) in im.iter_mut().zip(re.iter_mut()).zip(zs) {
                (*i, *r) = (c.im, c.re);
            }
            atan2_block(&im[..n], &re[..n], ob);
            if deg {
                for o in ob {
                    *o = o.to_degrees();
                }
            }
        }
    });
    NdArray::from_vec(out, z.shape()).unwrap_or_else(|_| unreachable!("same shape"))
}

/// What [`real_if_close`] gives back.
#[derive(Clone, Debug, PartialEq)]
pub enum RealOrComplex {
    /// All imaginary parts were within the tolerance.
    Real(NdArray<f64>),
    /// Some were not: the array unchanged.
    Complex(NdArray<Complex<f64>>),
}

/// `numpy.real_if_close(a, tol)`: the real parts if every imaginary part is below `tol` machine epsilons.
#[must_use]
pub fn real_if_close(a: &NdArray<Complex<f64>>, tol: f64) -> RealOrComplex {
    let limit = tol * f64::EPSILON;
    if a.to_vec().iter().all(|z| z.im.abs() < limit) {
        RealOrComplex::Real(real(a))
    } else {
        RealOrComplex::Complex(a.copy())
    }
}

// ------------------------------------------------------------------------------------------------------------------
// reductions under their other names

/// `numpy.amax(a, axis)`.
///
/// # Errors
/// See [`NdArray::max`].
pub fn amax<T: Clone + PartialOrd + 'static>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    a.max(axis)
}

/// `numpy.amin(a, axis)`.
///
/// # Errors
/// See [`NdArray::min`].
pub fn amin<T: Clone + PartialOrd + 'static>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    a.min(axis)
}

/// `numpy.minmax(a, axis)`: the smallest and the largest in one pass.
///
/// # Errors
/// See [`NdArray::min`].
pub fn minmax<T: Clone + PartialOrd + 'static>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<(NdArray<T>, NdArray<T>)> {
    Ok((a.min(axis)?, a.max(axis)?))
}

/// `numpy.sum(a, axis)`.
///
/// # Errors
/// See [`NdArray::sum`].
pub fn sum<T: Clone + Zero + Add<Output = T>>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    a.sum(axis)
}

/// `numpy.prod(a, axis)`.
///
/// # Errors
/// See [`NdArray::prod`].
pub fn prod<T: Clone + One + Mul<Output = T>>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    a.prod(axis)
}

/// `numpy.cumsum(a, axis)`.
///
/// # Errors
/// See [`NdArray::cumsum`].
pub fn cumsum<T: Clone + Add<Output = T>>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    a.cumsum(axis)
}

/// `numpy.cumprod(a, axis)`.
///
/// # Errors
/// See [`NdArray::cumprod`].
pub fn cumprod<T: Clone + Mul<Output = T>>(
    a: &NdArray<T>,
    axis: Option<isize>,
) -> Result<NdArray<T>> {
    a.cumprod(axis)
}

/// `numpy.clip(a, min, max)`.
#[must_use]
pub fn clip<T: Clone + PartialOrd>(a: &NdArray<T>, min: &T, max: &T) -> NdArray<T> {
    a.clip(min, max)
}

fn cumulative<T: Clone>(
    x: &NdArray<T>,
    axis: Option<isize>,
    include_initial: bool,
    initial: T,
    run: impl Fn(&NdArray<T>, Option<isize>) -> Result<NdArray<T>>,
) -> Result<NdArray<T>> {
    let ax = match axis {
        Some(a) => a,
        None if x.ndim() == 1 => 0,
        None => return Err(NumError::value("axis parameter is required for ndim > 1")),
    };
    let out = run(x, Some(ax))?;
    if !include_initial {
        return Ok(out);
    }
    let mut shape = out.shape().to_vec();
    let at = usize::try_from(if ax < 0 {
        ax + isize::try_from(shape.len()).unwrap_or(0)
    } else {
        ax
    })
    .unwrap_or(0);
    shape[at] = 1;
    let lead = crate::full(&shape, initial);
    crate::concatenate(&[&lead, &out], isize::try_from(at).unwrap_or(0))
}

/// `numpy.cumulative_sum(x, axis, include_initial)`.
///
/// # Errors
/// `ValueError` without an axis for more than one dimension; `AxisError`.
pub fn cumulative_sum<T: Clone + Zero + Add<Output = T>>(
    x: &NdArray<T>,
    axis: Option<isize>,
    include_initial: bool,
) -> Result<NdArray<T>> {
    cumulative(x, axis, include_initial, T::zero(), |a, ax| a.cumsum(ax))
}

/// `numpy.cumulative_prod(x, axis, include_initial)`.
///
/// # Errors
/// `ValueError` without an axis for more than one dimension; `AxisError`.
pub fn cumulative_prod<T: Clone + One + Mul<Output = T>>(
    x: &NdArray<T>,
    axis: Option<isize>,
    include_initial: bool,
) -> Result<NdArray<T>> {
    cumulative(x, axis, include_initial, T::one(), |a, ax| a.cumprod(ax))
}

// ------------------------------------------------------------------------------------------------------------------
// differences, gradients, sums over intervals

/// `numpy.diff(a, n, axis)`: the `n`-th difference along `axis`.
///
/// # Errors
/// `ValueError` for a negative `n` (not representable here) or a zero-dimensional array; `AxisError`.
pub fn diff<T: Clone + Sub<Output = T>>(
    a: &NdArray<T>,
    n: usize,
    axis: isize,
) -> Result<NdArray<T>> {
    if a.ndim() == 0 {
        return Err(NumError::value(
            "diff requires input that is at least one dimensional",
        ));
    }
    let ax = crate::ndarray::normalize_axis_public(axis, a.ndim())?;
    let mut out = a.view();
    for _ in 0..n {
        let len = out.shape()[ax];
        if len == 0 {
            break;
        }
        let mut hi = vec![crate::ndarray::Idx::all(); out.ndim()];
        let mut lo = hi.clone();
        hi[ax] = crate::ndarray::Idx::slice(Some(1), None, None);
        lo[ax] = crate::ndarray::Idx::slice(None, Some(-1), None);
        out = out
            .slice(&hi)?
            .zip_with(&out.slice(&lo)?, |x, y| x.clone() - y.clone())?;
    }
    Ok(out)
}

/// `numpy.ediff1d(ary, to_end, to_begin)`: differences of the flattened array, with values added at the ends.
///
/// # Errors
/// Never in practice.
pub fn ediff1d<T: Clone + Sub<Output = T>>(
    ary: &NdArray<T>,
    to_end: Option<&[T]>,
    to_begin: Option<&[T]>,
) -> Result<NdArray<T>> {
    let flat = ary.flatten();
    let mut out: Vec<T> = to_begin.map(<[T]>::to_vec).unwrap_or_default();
    out.extend(diff(&flat, 1, 0)?.to_vec());
    if let Some(end) = to_end {
        out.extend_from_slice(end);
    }
    Ok(NdArray::from_values(out))
}

/// How [`gradient`] knows the distance between samples along an axis.
#[derive(Clone, Debug)]
pub enum Spacing {
    /// The same distance everywhere.
    Uniform(f64),
    /// The coordinates of the samples (as many as the axis is long).
    Coords(NdArray<f64>),
}

/// `numpy.gradient(f, *varargs, axis, edge_order)`: second-order central differences inside, one-sided at the edges
/// (`edge_order` 1 or 2). One array per axis in `axes` (all axes if empty), with one `Spacing` per axis (or one for all).
///
/// # Errors
/// `ValueError` for an axis shorter than `edge_order + 1`, a wrong `edge_order`, or coordinates of the wrong length.
pub fn gradient(
    f: &NdArray<f64>,
    spacing: &[Spacing],
    axes: &[isize],
    edge_order: usize,
) -> Result<Vec<NdArray<f64>>> {
    if edge_order != 1 && edge_order != 2 {
        return Err(NumError::value("'edge_order' greater than 2 not supported"));
    }
    let axes: Vec<usize> = if axes.is_empty() {
        (0..f.ndim()).collect()
    } else {
        axes.iter()
            .map(|&a| crate::ndarray::normalize_axis_public(a, f.ndim()))
            .collect::<Result<_>>()?
    };
    if !spacing.is_empty() && spacing.len() != 1 && spacing.len() != axes.len() {
        return Err(NumError::value("invalid number of arguments"));
    }
    axes.iter()
        .enumerate()
        .map(|(k, &ax)| {
            let n = f.shape()[ax];
            if n < edge_order + 1 {
                return Err(NumError::value(
                    "Shape of array too small to calculate a numerical gradient, at least (edge_order + 1) elements are required.",
                ));
            }
            let sp = match spacing.len() {
                0 => Spacing::Uniform(1.0),
                1 => spacing[0].clone(),
                _ => spacing[k].clone(),
            };
            let dx: Option<Vec<f64>> = match &sp {
                Spacing::Uniform(_) => None,
                Spacing::Coords(c) => {
                    if c.size() != n {
                        return Err(NumError::value("when 1d, distances must match the length of the corresponding dimension"));
                    }
                    let c = c.to_vec();
                    Some(c.windows(2).map(|w| w[1] - w[0]).collect())
                }
            };
            f.along_axis(ax, n, |y| {
                let mut out = vec![0.0; n];
                match (&sp, &dx) {
                    (Spacing::Uniform(h), _) => {
                        for i in 1..n - 1 {
                            out[i] = (y[i + 1] - y[i - 1]) / (2.0 * h);
                        }
                        if edge_order == 1 {
                            out[0] = (y[1] - y[0]) / h;
                            out[n - 1] = (y[n - 1] - y[n - 2]) / h;
                        } else {
                            out[0] = (-1.5 * y[0] + 2.0 * y[1] - 0.5 * y[2]) / h;
                            out[n - 1] = (0.5 * y[n - 3] - 2.0 * y[n - 2] + 1.5 * y[n - 1]) / h;
                        }
                    }
                    (_, Some(d)) => {
                        for i in 1..n - 1 {
                            let (d1, d2) = (d[i - 1], d[i]);
                            let a = -d2 / (d1 * (d1 + d2));
                            let b = (d2 - d1) / (d1 * d2);
                            let c = d1 / (d2 * (d1 + d2));
                            out[i] = a * y[i - 1] + b * y[i] + c * y[i + 1];
                        }
                        if edge_order == 1 {
                            out[0] = (y[1] - y[0]) / d[0];
                            out[n - 1] = (y[n - 1] - y[n - 2]) / d[n - 2];
                        } else {
                            let (d1, d2) = (d[0], d[1]);
                            let a = -(2.0 * d1 + d2) / (d1 * (d1 + d2));
                            let b = (d1 + d2) / (d1 * d2);
                            let c = -d1 / (d2 * (d1 + d2));
                            out[0] = a * y[0] + b * y[1] + c * y[2];
                            let (d1, d2) = (d[n - 3], d[n - 2]);
                            let a = d2 / (d1 * (d1 + d2));
                            let b = -(d2 + d1) / (d1 * d2);
                            let c = (2.0 * d2 + d1) / (d2 * (d1 + d2));
                            out[n - 1] = a * y[n - 3] + b * y[n - 2] + c * y[n - 1];
                        }
                    }
                    _ => {}
                }
                out
            })
        })
        .collect()
}

/// How [`convolve`] trims the full convolution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvolveMode {
    /// Every overlap: `len(a) + len(v) - 1` values.
    Full,
    /// As long as the longer input, centred.
    Same,
    /// Only where the inputs overlap completely.
    Valid,
}

/// `numpy.convolve(a, v, mode)` of two vectors.
///
/// # Errors
/// `ValueError` for an empty input or one that is not one-dimensional.
pub fn convolve<T: Copy + Zero + Add<Output = T> + Mul<Output = T>>(
    a: &NdArray<T>,
    v: &NdArray<T>,
    mode: ConvolveMode,
) -> Result<NdArray<T>> {
    if a.ndim() != 1 || v.ndim() != 1 {
        return Err(NumError::value("object too deep for desired array"));
    }
    if a.is_empty() {
        return Err(NumError::value("a cannot be empty"));
    }
    if v.is_empty() {
        return Err(NumError::value("v cannot be empty"));
    }
    let (long, short) = if v.size() > a.size() {
        (v.to_vec(), a.to_vec())
    } else {
        (a.to_vec(), v.to_vec())
    };
    let (n, m) = (long.len(), short.len());
    let mut full = vec![T::zero(); n + m - 1];
    convolve_wide(&long, &short, &mut full);
    let out = match mode {
        ConvolveMode::Full => full,
        ConvolveMode::Same => full[(m - 1) / 2..(m - 1) / 2 + n].to_vec(),
        ConvolveMode::Valid => full[m - 1..n].to_vec(),
    };
    Ok(NdArray::from_values(out))
}

/// `out[k - first] += long[k - j] * s` for every `k` in `ks`.
#[inline(always)]
fn add_shifted<T: Copy + Add<Output = T> + Mul<Output = T>>(
    out: &mut [T],
    first: usize,
    long: &[T],
    s: T,
    j: usize,
    ks: std::ops::Range<usize>,
) {
    if ks.start < ks.end {
        let out = &mut out[ks.start - first..ks.end - first];
        for (o, &x) in out.iter_mut().zip(&long[ks.start - j..ks.end - j]) {
            *o = *o + x * s;
        }
    }
}

widened! {
    pub(crate) fn convolve_wide[T: Copy + Add<Output = T> + Mul<Output = T>](long: &[T], short: &[T], out: &mut [T]) {
        convolve_full(long, short, out);
    }
}

/// Adds the full convolution of `long` with `short` (no longer than it) to `out`, which holds zeros.
///
/// The sum for each `out[k]` adds `long[i] * short[k - i]` with `i` increasing, that is with the shift `j = k - i` of `short`
/// decreasing: so the shifts are taken from the last down, and the loop over `k` inside is one that vectorises. Four shifts
/// share a pass over `out` where all four apply, and `out` is taken a cache-sized piece at a time.
#[inline(always)]
fn convolve_full<T: Copy + Add<Output = T> + Mul<Output = T>>(
    long: &[T],
    short: &[T],
    out: &mut [T],
) {
    const PIECE: usize = 1024;
    const WIDE: usize = 4;
    let n = long.len();
    for (p, piece) in out.chunks_mut(PIECE).enumerate() {
        let (first, end) = (p * PIECE, p * PIECE + piece.len());
        // the `k` of this piece that shift `j` reaches
        let reach = |j: usize| (first.max(j), end.min(n + j));
        let mut left = short.len();
        while left >= WIDE {
            left -= WIDE;
            // the shifts `left + 3` down to `left`; all of them reach `lo..hi`
            let (lo, hi) = (first.max(left + WIDE - 1), end.min(n + left));
            if lo < hi {
                let len = hi - lo;
                let s: [T; WIDE] = std::array::from_fn(|t| short[left + t]);
                let a = &long[lo - left - 3..][..len];
                let b = &long[lo - left - 2..][..len];
                let c = &long[lo - left - 1..][..len];
                let d = &long[lo - left..][..len];
                for ((((o, &a), &b), &c), &d) in piece[lo - first..hi - first]
                    .iter_mut()
                    .zip(a)
                    .zip(b)
                    .zip(c)
                    .zip(d)
                {
                    *o = *o + a * s[3] + b * s[2] + c * s[1] + d * s[0];
                }
            }
            for j in (left..left + WIDE).rev() {
                let (from, to) = reach(j);
                if lo < hi {
                    add_shifted(piece, first, long, short[j], j, from..to.min(lo));
                    add_shifted(piece, first, long, short[j], j, from.max(hi)..to);
                } else {
                    add_shifted(piece, first, long, short[j], j, from..to);
                }
            }
        }
        for j in (0..left).rev() {
            let (from, to) = reach(j);
            add_shifted(piece, first, long, short[j], j, from..to);
        }
    }
}

/// `numpy.cross(a, b)` of 3-vectors along the last axis, with the other axes broadcast.
///
/// # Errors
/// `ValueError` if a last axis is not of length 3 or the other axes do not broadcast.
pub fn cross<T: Arith>(a: &NdArray<T>, b: &NdArray<T>) -> Result<NdArray<T>> {
    let (la, lb) = (
        a.shape().last().copied().unwrap_or(0),
        b.shape().last().copied().unwrap_or(0),
    );
    if la != 3 || lb != 3 {
        return Err(NumError::value(format!(
            "Both input arrays must be (arrays of) 3-dimensional vectors, but they are {la} and {lb} dimensional instead."
        )));
    }
    let batch = crate::ndarray::broadcast_shapes(&[
        &a.shape()[..a.ndim() - 1],
        &b.shape()[..b.ndim() - 1],
    ])?;
    let mut shape = batch;
    shape.push(3);
    let (va, vb) = (
        a.broadcast_to(&shape)?.to_vec(),
        b.broadcast_to(&shape)?.to_vec(),
    );
    let out = va
        .chunks(3)
        .zip(vb.chunks(3))
        .flat_map(|(x, y)| {
            [
                x[1].mul_(y[2]).sub_(x[2].mul_(y[1])),
                x[2].mul_(y[0]).sub_(x[0].mul_(y[2])),
                x[0].mul_(y[1]).sub_(x[1].mul_(y[0])),
            ]
        })
        .collect();
    NdArray::from_vec(out, &shape)
}

/// `numpy.interp(x, xp, fp, left, right)`: piecewise linear interpolation of the points `(xp, fp)` (`xp` increasing).
///
/// # Errors
/// `ValueError` unless `xp` and `fp` are non-empty vectors of the same length.
pub fn interp(
    x: &NdArray<f64>,
    xp: &NdArray<f64>,
    fp: &NdArray<f64>,
    left: Option<f64>,
    right: Option<f64>,
) -> Result<NdArray<f64>> {
    if xp.ndim() != 1 || fp.ndim() != 1 {
        return Err(NumError::value(
            "object of too small depth for desired array",
        ));
    }
    if xp.size() != fp.size() {
        return Err(NumError::value("fp and xp are not of the same length"));
    }
    if xp.is_empty() {
        return Err(NumError::value("array of sample points is empty"));
    }
    let (xs, ys) = (xp.to_vec(), fp.to_vec());
    let n = xs.len();
    let (lo, hi) = (left.unwrap_or(ys[0]), right.unwrap_or(ys[n - 1]));
    Ok(x.map(|&v| {
        if v.is_nan() {
            return v;
        }
        if v < xs[0] {
            return lo;
        }
        if v > xs[n - 1] {
            return hi;
        }
        let j = xs.partition_point(|&p| p <= v).saturating_sub(1);
        if j == n - 1 {
            return ys[n - 1];
        }
        if xs[j] == v {
            return ys[j];
        }
        let slope = (ys[j + 1] - ys[j]) / (xs[j + 1] - xs[j]);
        let mut r = slope * (v - xs[j]) + ys[j];
        if r.is_nan() {
            r = slope * (v - xs[j + 1]) + ys[j + 1];
            if r.is_nan() && ys[j] == ys[j + 1] {
                r = ys[j];
            }
        }
        r
    }))
}

/// `numpy.trapezoid(y, x, dx, axis)`: the integral by the trapezoid rule along `axis`, at the sample points `x` or `dx`
/// apart.
///
/// # Errors
/// `ValueError` if `x` does not fit `y`; `AxisError`.
pub fn trapezoid(
    y: &NdArray<f64>,
    x: Option<&NdArray<f64>>,
    dx: f64,
    axis: isize,
) -> Result<NdArray<f64>> {
    let ax = crate::ndarray::normalize_axis_public(axis, y.ndim())?;
    let mut hi = vec![crate::ndarray::Idx::all(); y.ndim()];
    let mut lo = hi.clone();
    hi[ax] = crate::ndarray::Idx::slice(Some(1), None, None);
    lo[ax] = crate::ndarray::Idx::slice(None, Some(-1), None);
    let pairs = y.slice(&hi)?.zip_with(&y.slice(&lo)?, |a, b| a + b)?;
    let d = match x {
        None => crate::full(&[1], dx),
        Some(x) if x.ndim() == 1 => {
            let steps = diff(x, 1, 0)?;
            let mut shape = vec![1_isize; y.ndim()];
            shape[ax] = isize::try_from(steps.size()).unwrap_or(0);
            steps.reshape(&shape)?
        }
        Some(x) => diff(x, 1, axis)?,
    };
    let terms = d.zip_with(&pairs, |a, b| a * b / 2.0)?;
    terms.sum(Some(isize::try_from(ax).unwrap_or(0)))
}

/// `numpy.unwrap(p, discont, axis, period)`: jumps larger than `discont` are corrected by multiples of `period`.
///
/// # Errors
/// `AxisError` if the axis is out of range.
pub fn unwrap(
    p: &NdArray<f64>,
    discont: Option<f64>,
    axis: isize,
    period: f64,
) -> Result<NdArray<f64>> {
    let ax = crate::ndarray::normalize_axis_public(axis, p.ndim())?;
    let n = p.shape()[ax];
    let high = period / 2.0;
    let low = -high;
    let discont = discont.unwrap_or(high).max(high);
    p.along_axis(ax, n, |lane| {
        let mut out = lane.to_vec();
        let mut running = 0.0;
        for i in 1..lane.len() {
            let dd = lane[i] - lane[i - 1];
            let mut ddmod = (dd - low).py_rem(period) + low;
            if ddmod == low && dd > 0.0 {
                ddmod = high;
            }
            let correct = if dd.abs() < discont { 0.0 } else { ddmod - dd };
            running += correct;
            out[i] = lane[i] + running;
        }
        out
    })
}

#[cfg(test)]
mod block_tests {
    use super::*;
    use crate::vecmath::{self, BLOCK};

    fn wave(n: usize, scale: f64) -> Vec<f64> {
        (0..n)
            .map(|i| ((i * 7919) % 20_011) as f64 / 20_011.0 * scale - scale / 2.0)
            .collect()
    }

    /// `kernel` over the whole slice in blocks, on one thread.
    fn blockwise(xs: &[f64], kernel: fn(&[f64], &mut [f64])) -> Vec<f64> {
        let mut out = vec![0.0; xs.len()];
        for (xb, ob) in xs.chunks(BLOCK).zip(out.chunks_mut(BLOCK)) {
            kernel(xb, ob);
        }
        out
    }

    #[test]
    fn the_threaded_functions_give_the_blockwise_kernels_values() {
        type Pair = (fn(&NdArray<f64>) -> NdArray<f64>, fn(&[f64], &mut [f64]));
        let pairs: [Pair; 6] = [
            (sin, vecmath::sin_block),
            (exp, vecmath::exp_block),
            (log, vecmath::log_block),
            (tan, vecmath::tan_block),
            (arctan, vecmath::atan_block),
            (cbrt, vecmath::cbrt_block),
        ];
        // lengths either side of the block size, and long enough to be split among threads
        for n in [0, 1, 255, 256, 257, 70_000, 300_001] {
            let xs = wave(n, 40.0);
            let a = NdArray::from_values(xs.clone());
            for (f, kernel) in pairs {
                let (got, want) = (f(&a).to_vec(), blockwise(&xs, kernel));
                assert!(
                    got.iter()
                        .zip(&want)
                        .all(|(g, w)| g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan())),
                    "length {n}"
                );
            }
        }
    }

    #[test]
    fn other_input_types_and_layouts() {
        let xs = wave(100_000, 20.0);
        // a strided view (every other element of a longer array) and a transposed one
        let long = NdArray::from_values(wave(200_000, 20.0));
        let strided = long
            .slice(&[crate::ndarray::Idx::Range {
                start: None,
                stop: None,
                step: Some(2),
            }])
            .unwrap();
        let got = sin(&strided).to_vec();
        let w = blockwise(
            &long.to_vec().into_iter().step_by(2).collect::<Vec<_>>(),
            vecmath::sin_block,
        );
        assert_eq!(got.len(), 100_000);
        assert!(got.iter().zip(&w).all(|(g, w)| g.to_bits() == w.to_bits()));
        let m = NdArray::from_vec(xs.clone(), &[250, 400]).unwrap().t();
        let flat: Vec<f64> = m.to_vec();
        let got = sin(&m);
        assert_eq!(got.shape(), [400, 250]);
        let w = blockwise(&flat, vecmath::sin_block);
        assert!(
            got.to_vec()
                .iter()
                .zip(&w)
                .all(|(g, w)| g.to_bits() == w.to_bits())
        );
        // integers become f64; f32 stays f32
        let ints = NdArray::from_values((0..70_000_i32).map(|i| i % 97 - 40).collect::<Vec<_>>());
        let as_f: Vec<f64> = ints.to_vec().into_iter().map(f64::from).collect();
        let w = blockwise(&as_f, vecmath::exp_block);
        assert!(
            exp(&ints)
                .to_vec()
                .iter()
                .zip(&w)
                .all(|(g, w)| g.to_bits() == w.to_bits())
        );
        let singles = NdArray::from_values(
            wave(70_000, 30.0)
                .into_iter()
                .map(|v| v as f32)
                .collect::<Vec<_>>(),
        );
        for (f, wide) in [
            (
                sin as fn(&NdArray<f32>) -> NdArray<f32>,
                f64::sin as fn(f64) -> f64,
            ),
            (cos, f64::cos),
            (exp, f64::exp),
            (tan, f64::tan),
        ] {
            let got = f(&singles).to_vec();
            for (&g, &x) in got.iter().zip(&singles.to_vec()) {
                let w = wide(f64::from(x)) as f32;
                let ulp = f64::from((w.abs().to_bits() as f32).max(0.0)).abs();
                let _ = ulp;
                assert!(
                    (f64::from(g) - f64::from(w)).abs()
                        <= 2.5 * f64::from(f32::EPSILON) * f64::from(w).abs().max(1e-30)
                        || g == w,
                    "x = {x}: {g} against {w}"
                );
            }
        }
        // NaN and the infinities pass through, in a long array too
        let mut special = wave(100_000, 4.0);
        special[3] = f64::NAN;
        special[70_000] = f64::INFINITY;
        special[99_999] = f64::NEG_INFINITY;
        let e = exp(&NdArray::from_values(special)).to_vec();
        assert!(e[3].is_nan() && e[70_000] == f64::INFINITY && e[99_999] == 0.0);
    }

    #[test]
    fn the_two_array_arctan2_is_threaded_and_exact() {
        for n in [0, 1, 257, 200_000] {
            let ys = wave(n, 10.0);
            let xs: Vec<f64> = wave(n, 6.0).into_iter().rev().collect();
            let got = arctan2(
                &NdArray::from_values(ys.clone()),
                &NdArray::from_values(xs.clone()),
            )
            .unwrap()
            .to_vec();
            let mut want = vec![0.0; n];
            for ((yb, xb), ob) in ys
                .chunks(BLOCK)
                .zip(xs.chunks(BLOCK))
                .zip(want.chunks_mut(BLOCK))
            {
                vecmath::atan2_block(yb, xb, ob);
            }
            assert!(
                got.iter()
                    .zip(&want)
                    .all(|(g, w)| g.to_bits() == w.to_bits())
            );
        }
    }

    #[test]
    fn i0_by_blocks_is_the_series() {
        let reference = |x: f64| -> f64 {
            let q = x * x / 4.0;
            let (mut term, mut sum, mut k) = (1.0_f64, 1.0_f64, 1.0_f64);
            for _ in 1..500 {
                term = term * q / (k * k);
                sum += term;
                k += 1.0;
                if term < sum * 1e-17 {
                    break;
                }
            }
            sum
        };
        let mut xs = wave(BLOCK, 80.0);
        xs[0] = 0.0;
        xs[1] = -0.0;
        xs[2] = 1e-300;
        xs[3] = 14.0;
        xs[4] = -14.0;
        for len in 0..=BLOCK {
            let mut out = vec![0.0; len];
            i0_block(&xs[..len], &mut out);
            for (&x, &g) in xs[..len].iter().zip(&out) {
                assert_eq!(g.to_bits(), reference(x).to_bits(), "x = {x:e}");
            }
        }
        // huge values, infinities and NaN do not converge (or overflow) in the series either way
        let odd = [1e3, 1e5, f64::INFINITY, f64::NAN, 700.0, 2.0];
        let mut out = [0.0; 6];
        i0_block(&odd, &mut out);
        for (&x, &g) in odd.iter().zip(&out) {
            let w = reference(x);
            assert!(
                g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                "x = {x:e}"
            );
        }
        // and the public i0 agrees on ordinary values
        let a = NdArray::from_values(vec![0.5_f64, 3.0, 9.0]);
        assert!(
            i0(&a)
                .to_vec()
                .iter()
                .zip([0.5_f64, 3.0, 9.0])
                .all(|(g, x)| g.to_bits() == reference(x).to_bits())
        );
    }
}
