//! `numpy.emath` (`numpy.lib.scimath`): functions that return complex numbers where the real function has no answer.
//!
//! `sqrt(-4.0)` is `2i`, `log(-1.0)` is `i pi`, `arccos(2.0)` is `-1.3169...i`. The result is real unless some element is
//! outside the real domain, then every element is complex (with NumPy's signs of zero).

use std::f64::consts::{FRAC_PI_2, PI};

use num_core::Complex;

use crate::dtype::Promote;
use crate::error::Result;
use crate::math::RealOrComplex;
use crate::ndarray::NdArray;

type C = Complex<f64>;

fn z(re: f64, im: f64) -> C {
    Complex { re, im }
}

/// Complex division as NumPy's (Smith's algorithm), so that `-inf / log(3)` gives `-inf + nan i` like NumPy.
fn divide(a: C, b: C) -> C {
    if b.re.abs() >= b.im.abs() {
        if b.re == 0.0 && b.im == 0.0 {
            return z(a.re / b.re.abs(), a.im / b.re.abs());
        }
        let rat = b.im / b.re;
        let scl = 1.0 / (b.re + b.im * rat);
        z((a.re + a.im * rat) * scl, (a.im - a.re * rat) * scl)
    } else {
        let rat = b.re / b.im;
        let scl = 1.0 / (b.im + b.re * rat);
        z((a.re * rat + a.im) * scl, (a.im * rat - a.re) * scl)
    }
}

fn complex_ln(x: f64) -> C {
    if x < 0.0 {
        z((-x).ln(), PI)
    } else {
        z(x.ln(), 0.0)
    }
}

fn convert(x: &NdArray<impl Promote<Float = f64>>) -> NdArray<f64> {
    x.map(|&v| v.promote())
}

fn map_real_or_complex(
    x: &NdArray<f64>,
    outside: impl Fn(f64) -> bool,
    real: impl Fn(f64) -> f64,
    complex: impl Fn(f64) -> C,
) -> RealOrComplex {
    if x.to_vec().iter().any(|&v| outside(v)) {
        RealOrComplex::Complex(x.map(|&v| complex(v)))
    } else {
        RealOrComplex::Real(x.map(|&v| real(v)))
    }
}

/// `numpy.emath.sqrt(x)`: the square root, complex where `x < 0`.
#[must_use]
pub fn sqrt<T: Promote<Float = f64>>(x: &NdArray<T>) -> RealOrComplex {
    map_real_or_complex(
        &convert(x),
        |v| v < 0.0,
        f64::sqrt,
        |v| {
            if v < 0.0 {
                z(0.0, (-v).sqrt())
            } else {
                z(v.sqrt(), 0.0)
            }
        },
    )
}

/// `numpy.emath.log(x)`: the natural logarithm, complex where `x < 0`.
#[must_use]
pub fn log<T: Promote<Float = f64>>(x: &NdArray<T>) -> RealOrComplex {
    map_real_or_complex(&convert(x), |v| v < 0.0, f64::ln, complex_ln)
}

/// `numpy.emath.log2(x)`: the base 2 logarithm, complex where `x < 0`.
#[must_use]
pub fn log2<T: Promote<Float = f64>>(x: &NdArray<T>) -> RealOrComplex {
    map_real_or_complex(
        &convert(x),
        |v| v < 0.0,
        f64::log2,
        |v| {
            let l = complex_ln(v);
            z(l.re / std::f64::consts::LN_2, l.im / std::f64::consts::LN_2)
        },
    )
}

/// `numpy.emath.log10(x)`: the base 10 logarithm, complex where `x < 0`.
#[must_use]
pub fn log10<T: Promote<Float = f64>>(x: &NdArray<T>) -> RealOrComplex {
    map_real_or_complex(
        &convert(x),
        |v| v < 0.0,
        f64::log10,
        |v| {
            let l = complex_ln(v);
            z(
                l.re / std::f64::consts::LN_10,
                l.im / std::f64::consts::LN_10,
            )
        },
    )
}

/// `numpy.emath.logn(n, x)`: the logarithm of `x` to base `n`, complex where `x` or `n` is negative.
#[must_use]
pub fn logn<T: Promote<Float = f64>>(n: f64, x: &NdArray<T>) -> RealOrComplex {
    let x = convert(x);
    if n < 0.0 || x.to_vec().iter().any(|&v| v < 0.0) {
        let ln_n = complex_ln(n);
        RealOrComplex::Complex(x.map(|&v| divide(complex_ln(v), ln_n)))
    } else {
        RealOrComplex::Real(x.map(|&v| v.ln() / n.ln()))
    }
}

/// `numpy.emath.arccos(x)`: complex where `|x| > 1`.
#[must_use]
pub fn arccos<T: Promote<Float = f64>>(x: &NdArray<T>) -> RealOrComplex {
    map_real_or_complex(
        &convert(x),
        |v| v.abs() > 1.0,
        f64::acos,
        |v| {
            if v > 1.0 {
                z(0.0, -v.acosh())
            } else if v < -1.0 {
                z(PI, -(-v).acosh())
            } else {
                z(v.acos(), -0.0)
            }
        },
    )
}

/// `numpy.emath.arcsin(x)`: complex where `|x| > 1`.
#[must_use]
pub fn arcsin<T: Promote<Float = f64>>(x: &NdArray<T>) -> RealOrComplex {
    map_real_or_complex(
        &convert(x),
        |v| v.abs() > 1.0,
        f64::asin,
        |v| {
            if v > 1.0 {
                z(FRAC_PI_2, v.acosh())
            } else if v < -1.0 {
                z(-FRAC_PI_2, (-v).acosh())
            } else {
                z(v.asin(), 0.0)
            }
        },
    )
}

/// `numpy.emath.arctanh(x)`: complex where `|x| > 1`.
#[must_use]
pub fn arctanh<T: Promote<Float = f64>>(x: &NdArray<T>) -> RealOrComplex {
    map_real_or_complex(
        &convert(x),
        |v| v.abs() > 1.0,
        f64::atanh,
        |v| {
            if v.abs() > 1.0 {
                z((1.0 / v).atanh(), FRAC_PI_2)
            } else {
                z(v.atanh(), 0.0)
            }
        },
    )
}

/// `x ** p` for a complex `x` the way NumPy's `npy_cpow` computes it: small integer powers by repeated multiplication,
/// otherwise through the polar form.
fn cpow(a: C, b: C) -> C {
    let mul = |p: C, q: C| z(p.re * q.re - p.im * q.im, p.re * q.im + p.im * q.re);
    if b.re == 0.0 && b.im == 0.0 {
        return z(1.0, 0.0);
    }
    if a.re == 0.0 && a.im == 0.0 {
        return if b.re > 0.0 && b.im == 0.0 {
            z(0.0, 0.0)
        } else {
            z(f64::NAN, f64::NAN)
        };
    }
    if b.im == 0.0 && b.re == b.re.trunc() && b.re.abs() < 100.0 {
        let n = b.re as i64;
        match n {
            1 => return a,
            2 => return mul(a, a),
            3 => return mul(mul(a, a), a),
            _ => {
                let (mut p, mut base, mut mask, k) = (z(1.0, 0.0), a, 1_i64, n.abs());
                while mask > 0 && k >= mask {
                    if k & mask != 0 {
                        p = mul(p, base);
                    }
                    mask <<= 1;
                    base = mul(base, base);
                }
                return if n < 0 { divide(z(1.0, 0.0), p) } else { p };
            }
        }
    }
    let r = a.re.hypot(a.im);
    let theta = a.im.atan2(a.re);
    let magnitude = (b.re * r.ln() - b.im * theta).exp();
    let angle = b.im * r.ln() + b.re * theta;
    z(magnitude * angle.cos(), magnitude * angle.sin())
}

/// `numpy.emath.power(x, p)`: `x ** p`, complex where `x < 0`. Integer powers below zero make the result a float power.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn power<T: Promote<Float = f64>, U: Promote<Float = f64>>(
    x: &NdArray<T>,
    p: &NdArray<U>,
) -> Result<RealOrComplex> {
    let (x, p) = (convert(x), convert(p));
    if x.to_vec().iter().any(|&v| v < 0.0) {
        Ok(RealOrComplex::Complex(
            x.zip_with(&p, |&a, &b| cpow(z(a, 0.0), z(b, 0.0)))?,
        ))
    } else {
        Ok(RealOrComplex::Real(x.zip_with(&p, |&a, &b| a.powf(b))?))
    }
}
