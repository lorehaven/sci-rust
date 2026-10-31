//! Complex division `(a+bi) / (c+di)`, robust against overflow/underflow.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ladiv` computes `p + qi = (a + bi) / (c + di)`, guarding against
//! overflow and underflow in the intermediate products.
//!
//! # Arguments
//! - `a`, `b`, `c`, `d`: The real/imaginary parts of the numerator and
//!   denominator.
//!
//! # Returns
//! `(p, q)`, the real and imaginary parts of the quotient.
//!
//! # Note
//! This is **not** the same algorithm as [`crate::helpers::complex_math::cdiv`]
//! (which matches a compiler's intrinsic complex division, libgcc's
//! `__divdc3`/`__divsc3` — the algorithm used wherever the reference writes a
//! plain `/` on two `COMPLEX` operands). `ladiv` is a dedicated, more
//! defensive LAPACK routine reference code calls *explicitly* by name
//! (`DLADIV`/`ZLADIV`, e.g. from [`crate::larfg`]'s complex forms) — it first
//! rescales `a,b` and `c,d` independently whenever either pair is within a
//! factor of two of overflow or underflow (`DLADIV`'s `AB`/`CD`/`BE`
//! bookkeeping), then divides via a careful two-step formulation (`DLADIV1`/
//! `DLADIV2`) that avoids the catastrophic cancellation a naive `A + B*R`
//! could hit when `B*R` is exactly zero but `A` is not. Reproducing `ladiv`'s
//! own algorithm here — rather than reusing `cdiv` — is what makes `larfg`
//! bit-exact: the two divisions round differently on some inputs, confirmed
//! by the parity sweep. This function is part of the LAPACK library.

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::lamch::{MachineParam, dlamch, slamch};

/// Real Single Precision implementation of ladiv
#[must_use]
pub fn sladiv(a: f32, b: f32, c: f32, d: f32) -> (f32, f32) {
    ladiv(
        a,
        b,
        c,
        d,
        slamch(MachineParam::OverflowThreshold),
        slamch(MachineParam::SafeMin),
        slamch(MachineParam::Eps),
    )
}

/// Real Double Precision implementation of ladiv
#[must_use]
pub fn dladiv(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    ladiv(
        a,
        b,
        c,
        d,
        dlamch(MachineParam::OverflowThreshold),
        dlamch(MachineParam::SafeMin),
        dlamch(MachineParam::Eps),
    )
}

/// Complex Single Precision implementation of cladiv
#[must_use]
pub fn cladiv(
    x: num_core::complex::Complex<f32>,
    y: num_core::complex::Complex<f32>,
) -> num_core::complex::Complex<f32> {
    let (p, q) = sladiv(x.re, x.im, y.re, y.im);
    num_core::complex::Complex::new(p, q)
}

/// Complex Double Precision implementation of zladiv
#[must_use]
pub fn zladiv(
    x: num_core::complex::Complex<f64>,
    y: num_core::complex::Complex<f64>,
) -> num_core::complex::Complex<f64> {
    let (p, q) = dladiv(x.re, x.im, y.re, y.im);
    num_core::complex::Complex::new(p, q)
}

/// Real Single Precision implementation of `ladiv1`: the quotient
/// `(a + i*b) / (c + i*d)` as `(p, q)`, assuming `|d| <= |c|`.
#[must_use]
pub fn sladiv1(a: f32, b: f32, c: f32, d: f32) -> (f32, f32) {
    ladiv1(a, b, c, d)
}

/// Real Double Precision implementation of `ladiv1`: the quotient
/// `(a + i*b) / (c + i*d)` as `(p, q)`, assuming `|d| <= |c|`.
#[must_use]
pub fn dladiv1(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    ladiv1(a, b, c, d)
}

/// Real Single Precision implementation of `ladiv2`: one component of the
/// quotient given `r = d / c` and `t = 1 / (c + d*r)`.
#[must_use]
pub fn sladiv2(a: f32, b: f32, c: f32, d: f32, r: f32, t: f32) -> f32 {
    ladiv2(a, b, c, d, r, t)
}

/// Real Double Precision implementation of `ladiv2`: one component of the
/// quotient given `r = d / c` and `t = 1 / (c + d*r)`.
#[must_use]
pub fn dladiv2(a: f64, b: f64, c: f64, d: f64, r: f64, t: f64) -> f64 {
    ladiv2(a, b, c, d, r, t)
}

/// Generic kernel, shared by both precisions.
fn ladiv<T: RealScalar>(a: T, b: T, c: T, d: T, ov: T, safmin: T, eps: T) -> (T, T) {
    let bs = T::one() + T::one();
    let two = bs;
    let half = T::from(0.5).unwrap();
    let (mut aa, mut bb, mut cc, mut dd) = (a, b, c, d);
    let ab = a.abs().gmax(b.abs());
    let cd = c.abs().gmax(d.abs());
    let mut s = T::one();

    let be = bs / (eps * eps);

    if ab >= half * ov {
        aa = half * aa;
        bb = half * bb;
        s = two * s;
    }
    if cd >= half * ov {
        cc = half * cc;
        dd = half * dd;
        s = half * s;
    }
    if ab <= safmin * bs / eps {
        aa *= be;
        bb *= be;
        s /= be;
    }
    if cd <= safmin * bs / eps {
        cc *= be;
        dd *= be;
        s *= be;
    }

    let (mut p, mut q) = if d.abs() <= c.abs() {
        ladiv1(aa, bb, cc, dd)
    } else {
        let (p, q) = ladiv1(bb, aa, dd, cc);
        (p, -q)
    };
    p *= s;
    q *= s;
    (p, q)
}

/// `DLADIV1`: divides assuming `|d| <= |c|` (the caller swaps operands and
/// negates the imaginary part otherwise, to keep this branch the only one
/// that needs writing out).
fn ladiv1<T: RealScalar>(a: T, b: T, c: T, d: T) -> (T, T) {
    let r = d / c;
    let t = T::one() / (c + d * r);
    let p = ladiv2(a, b, c, d, r, t);
    let q = ladiv2(b, -a, c, d, r, t);
    (p, q)
}

/// `DLADIV2`: one component of the quotient, computed to avoid the
/// cancellation a plain `(a + b*r) * t` risks when `b*r` underflows to
/// exactly zero but `a` does not.
#[allow(clippy::if_not_else)]
fn ladiv2<T: RealScalar>(a: T, b: T, c: T, d: T, r: T, t: T) -> T {
    let zero = T::zero();
    if r != zero {
        let br = b * r;
        if br != zero {
            (a + br) * t
        } else {
            a * t + (b * t) * r
        }
    } else {
        (a + d * (b / c)) * t
    }
}
