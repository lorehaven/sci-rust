//! Generates an elementary (Householder) reflector.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larfg` generates an elementary reflector `H` of order `n` such that
//!
//! ```text
//! H * (alpha) = (beta),   H^H * H = I
//!     (  x  )   (  0 )
//! ```
//!
//! where `alpha` and `beta` are scalars (`beta` real, even for the complex
//! forms) and `x` is an `n - 1`-element vector. `H` is represented as
//!
//! ```text
//! H = I - tau * (1) * (1 v^H),   v = the n-1 elements returned in x
//!               (v)
//! ```
//!
//! If `x` is all zero (and, for the complex forms, `alpha` is already real),
//! `tau = 0` and `H` is the identity.
//!
//! # Arguments
//! - `n`: The order of the reflector.
//! - `alpha`: The scalar `alpha` (in), overwritten with `beta` (out).
//! - `x`: The vector, dimension `1 + (n-2)*|incx|`. On entry, `x`; on exit,
//!   `v`.
//! - `incx`: The stride between successive elements of `x`. `incx > 0`.
//! - `tau`: Set to the reflector's scalar `tau`.
//!
//! # Note
//! When the computed `beta` would underflow, `x` (and the running `alpha`)
//! are repeatedly rescaled by `1/safmin` (up to 20 times) before `beta` is
//! recomputed, exactly as the reference does — the same overflow-safety
//! idiom as [`crate::lartg`]. The complex forms divide through by
//! `alpha - beta` via [`crate::ladiv`] — the reference calls `ZLADIV`
//! explicitly by name here, not the intrinsic `/`, and `ladiv`'s algorithm is
//! a distinct, more defensive one (see its own module docs); reaching for
//! `crate::helpers::complex_math::cdiv` instead compiles fine but disagrees
//! in the last ulp, caught by the parity sweep. This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::nrm2::{dnrm2, dznrm2, scnrm2, snrm2};
use crate::blas::scal::{cscal, csscal, dscal, sscal, zdscal, zscal};
use crate::ladiv::{cladiv, zladiv};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lapy2::{dlapy2, slapy2};
use crate::lapy3::{dlapy3, slapy3};

/// Real Single Precision implementation of larfg
pub fn slarfg(n: i32, alpha: &mut f32, x: &mut FortranArray<f32>, incx: i32, tau: &mut f32) {
    let safmin = slamch(MachineParam::SafeMin) / slamch(MachineParam::Eps);
    larfg_real(n, alpha, x, incx, tau, snrm2, slapy2, safmin, sscal);
}

/// Real Double Precision implementation of larfg
pub fn dlarfg(n: i32, alpha: &mut f64, x: &mut FortranArray<f64>, incx: i32, tau: &mut f64) {
    let safmin = dlamch(MachineParam::SafeMin) / dlamch(MachineParam::Eps);
    larfg_real(n, alpha, x, incx, tau, dnrm2, dlapy2, safmin, dscal);
}

/// Complex Single Precision implementation of larfg
pub fn clarfg(
    n: i32,
    alpha: &mut Complex<f32>,
    x: &mut FortranArray<Complex<f32>>,
    incx: i32,
    tau: &mut Complex<f32>,
) {
    let safmin = slamch(MachineParam::SafeMin) / slamch(MachineParam::Eps);
    larfg_complex(
        n, alpha, x, incx, tau, scnrm2, slapy3, safmin, cscal, csscal, cladiv,
    );
}

/// Complex Double Precision implementation of larfg
pub fn zlarfg(
    n: i32,
    alpha: &mut Complex<f64>,
    x: &mut FortranArray<Complex<f64>>,
    incx: i32,
    tau: &mut Complex<f64>,
) {
    let safmin = dlamch(MachineParam::SafeMin) / dlamch(MachineParam::Eps);
    larfg_complex(
        n, alpha, x, incx, tau, dznrm2, dlapy3, safmin, zscal, zdscal, zladiv,
    );
}

/// Generic kernel for the real forms.
fn larfg_real<T: RealScalar>(
    n: i32,
    alpha: &mut T,
    x: &mut FortranArray<T>,
    incx: i32,
    tau: &mut T,
    nrm2: fn(i32, &FortranArray<T>, i32) -> T,
    lapy2: fn(T, T) -> T,
    safmin: T,
    scal: fn(i32, T, &mut FortranArray<T>, i32),
) {
    let zero = T::zero();
    if n <= 1 {
        *tau = zero;
        return;
    }
    let mut xnorm = nrm2(n - 1, x, incx);
    if xnorm == zero {
        *tau = zero;
        return;
    }

    let mut beta = -(lapy2(*alpha, xnorm).abs().copysign(*alpha));
    let rsafmn = T::one() / safmin;
    let mut knt = 0;
    if beta.abs() < safmin {
        loop {
            knt += 1;
            scal(n - 1, rsafmn, x, incx);
            beta *= rsafmn;
            *alpha *= rsafmn;
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        xnorm = nrm2(n - 1, x, incx);
        beta = -(lapy2(*alpha, xnorm).abs().copysign(*alpha));
    }
    *tau = (beta - *alpha) / beta;
    scal(n - 1, T::one() / (*alpha - beta), x, incx);
    for _ in 0..knt {
        beta *= safmin;
    }
    *alpha = beta;
}

/// Generic kernel for the complex forms, generic over the real component
/// type `R` (rather than over the complex type itself, since `RealScalar` is
/// only ever `f32`/`f64`).
#[allow(clippy::too_many_arguments)]
fn larfg_complex<R: RealScalar>(
    n: i32,
    alpha: &mut Complex<R>,
    x: &mut FortranArray<Complex<R>>,
    incx: i32,
    tau: &mut Complex<R>,
    nrm2: fn(i32, &FortranArray<Complex<R>>, i32) -> R,
    lapy3: fn(R, R, R) -> R,
    safmin: R,
    zscal: fn(i32, Complex<R>, &mut FortranArray<Complex<R>>, i32),
    zdscal: fn(i32, R, &mut FortranArray<Complex<R>>, i32),
    ladiv: fn(Complex<R>, Complex<R>) -> Complex<R>,
) {
    let zero = R::zero();
    if n <= 0 {
        *tau = Complex::new(zero, zero);
        return;
    }
    let mut xnorm = nrm2(n - 1, x, incx);
    let mut alphr = alpha.re;
    let mut alphi = alpha.im;

    if xnorm == zero && alphi == zero {
        *tau = Complex::new(zero, zero);
        return;
    }

    let mut beta = -(lapy3(alphr, alphi, xnorm).abs().copysign(alphr));
    let rsafmn = R::one() / safmin;
    let mut knt = 0;
    if beta.abs() < safmin {
        loop {
            knt += 1;
            zdscal(n - 1, rsafmn, x, incx);
            beta *= rsafmn;
            alphi *= rsafmn;
            alphr *= rsafmn;
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        xnorm = nrm2(n - 1, x, incx);
        *alpha = Complex::new(alphr, alphi);
        beta = -(lapy3(alphr, alphi, xnorm).abs().copysign(alphr));
    }
    *tau = Complex::new((beta - alphr) / beta, -alphi / beta);
    *alpha = ladiv(
        Complex::new(R::one(), zero),
        *alpha - Complex::new(beta, zero),
    );
    zscal(n - 1, *alpha, x, incx);
    for _ in 0..knt {
        beta *= safmin;
    }
    *alpha = Complex::new(beta, zero);
}
