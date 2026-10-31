//! Scales a vector by the reciprocal of a scalar of the same type, safely.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `rscl` multiplies an n-element vector `x` by the scalar `1/a`, without
//! overflow or underflow as long as the final result `x/a` does not itself
//! overflow or underflow.
//!
//! # Arguments
//! - `n`: The number of components of `x`.
//! - `a`: The scalar `a` which divides each component of `x`. Must not be
//!   zero.
//! - `x`: The vector (mutable), dimension `1 + (n-1)*|incx|`.
//! - `incx`: The stride between successive elements of `x`.
//!
//! # Note
//! The real forms (`srscl`/`drscl`) are the same iterative safe-scale loop as
//! [`crate::csrscl`]. The complex forms (`crscl`/`zrscl`) are a different,
//! considerably more intricate algorithm — dividing by a genuinely complex
//! `a` can't be reduced to a single real-valued rescaling factor, so instead
//! it computes `u = 1/a` component by component (via `UR = AR + AI*(AI/AR)`,
//! the real part of `1/conj(a) ... ` — actually the *inverses* of `1/a`'s
//! real and imaginary parts, chosen so the reciprocal itself is never formed
//! where it might overflow) and only then scales by `1/u`, branching on
//! whether `a` is real, purely imaginary, or genuinely complex, and on
//! whether `u`'s components threaten overflow or underflow. When `a` is real
//! it defers to [`crate::csrscl::csrscl`]/[`crate::csrscl::zdrscl`] directly,
//! since that *is* exactly this problem restricted to a real divisor. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::scal::{cscal, csscal, dscal, sscal, zdscal, zscal};
use crate::csrscl::{csrscl, rscl_real, zdrscl};
use crate::lamch::{MachineParam, dlamch, slamch};

/// Real Single Precision implementation of srscl
pub fn srscl(n: i32, sa: f32, sx: &mut FortranArray<f32>, incx: i32) {
    if n <= 0 {
        return;
    }
    let smlnum = slamch(MachineParam::SafeMin);
    let bignum = 1.0 / smlnum;
    rscl_real(n, sa, sx, incx, smlnum, bignum, sscal);
}

/// Real Double Precision implementation of drscl
pub fn drscl(n: i32, sa: f64, sx: &mut FortranArray<f64>, incx: i32) {
    if n <= 0 {
        return;
    }
    let smlnum = dlamch(MachineParam::SafeMin);
    let bignum = 1.0 / smlnum;
    rscl_real(n, sa, sx, incx, smlnum, bignum, dscal);
}

/// Complex Single Precision implementation of crscl
pub fn crscl(
    n: i32,
    a: num_core::complex::Complex<f32>,
    x: &mut FortranArray<num_core::complex::Complex<f32>>,
    incx: i32,
) {
    crscl_generic(
        n,
        a,
        x,
        incx,
        slamch(MachineParam::SafeMin),
        slamch(MachineParam::OverflowThreshold),
        csrscl,
        cscal,
        csscal,
    );
}

/// Complex Double Precision implementation of zrscl
pub fn zrscl(
    n: i32,
    a: num_core::complex::Complex<f64>,
    x: &mut FortranArray<num_core::complex::Complex<f64>>,
    incx: i32,
) {
    crscl_generic(
        n,
        a,
        x,
        incx,
        dlamch(MachineParam::SafeMin),
        dlamch(MachineParam::OverflowThreshold),
        zdrscl,
        zscal,
        zdscal,
    );
}

/// Generic kernel for the complex-by-complex forms.
#[allow(clippy::too_many_arguments)]
fn crscl_generic<R: RealScalar>(
    n: i32,
    a: num_core::complex::Complex<R>,
    x: &mut FortranArray<num_core::complex::Complex<R>>,
    incx: i32,
    safmin: R,
    ov: R,
    rscl_real_by: fn(i32, R, &mut FortranArray<num_core::complex::Complex<R>>, i32),
    cscal: fn(
        i32,
        num_core::complex::Complex<R>,
        &mut FortranArray<num_core::complex::Complex<R>>,
        i32,
    ),
    csscal: fn(i32, R, &mut FortranArray<num_core::complex::Complex<R>>, i32),
) {
    if n <= 0 {
        return;
    }
    let (zero, one) = (R::zero(), R::one());
    let safmax = one / safmin;
    let ar = a.re;
    let ai = a.im;
    let absr = ar.abs();
    let absi = ai.abs();

    if ai == zero {
        // Alpha is real: this is exactly what csrscl/zdrscl solve.
        rscl_real_by(n, ar, x, incx);
        return;
    }
    if ar == zero {
        // Alpha has a zero real part: follow the same shape as the real
        // case, but with the sign/axis flipped onto the imaginary part.
        if absi > safmax {
            csscal(n, safmin, x, incx);
            cscal(
                n,
                num_core::complex::Complex::new(zero, -safmax / ai),
                x,
                incx,
            );
        } else if absi < safmin {
            cscal(
                n,
                num_core::complex::Complex::new(zero, -safmin / ai),
                x,
                incx,
            );
            csscal(n, safmax, x, incx);
        } else {
            cscal(n, num_core::complex::Complex::new(zero, -one / ai), x, incx);
        }
        return;
    }

    // The general case: UR/UI are the inverses of the real and imaginary
    // parts of 1/alpha (never alpha's reciprocal itself, which might
    // overflow before it can be used). Alpha's real and imaginary parts are
    // always nonzero here, so these are always computable.
    let mut ur = ar + ai * (ai / ar);
    let mut ui = ai + ar * (ar / ai);

    if ur.abs() < safmin || ui.abs() < safmin {
        // Both alphaR and alphaI are very small.
        cscal(
            n,
            num_core::complex::Complex::new(safmin / ur, -safmin / ui),
            x,
            incx,
        );
        csscal(n, safmax, x, incx);
    } else if ur.abs() > safmax || ui.abs() > safmax {
        if absr > ov || absi > ov {
            // Alpha's real and imaginary parts are both already infinite.
            cscal(
                n,
                num_core::complex::Complex::new(one / ur, -one / ui),
                x,
                incx,
            );
        } else {
            csscal(n, safmin, x, incx);
            if ur.abs() > ov || ui.abs() > ov {
                // Rescaling alone generated infinities; redo UR/UI with an
                // extra safmin factor worked into whichever term needs it.
                if absr >= absi {
                    ur = (safmin * ar) + safmin * (ai * (ai / ar));
                    ui = (safmin * ai) + ar * ((safmin * ar) / ai);
                } else {
                    ur = (safmin * ar) + ai * ((safmin * ai) / ar);
                    ui = (safmin * ai) + safmin * (ar * (ar / ai));
                }
                cscal(
                    n,
                    num_core::complex::Complex::new(one / ur, -one / ui),
                    x,
                    incx,
                );
            } else {
                cscal(
                    n,
                    num_core::complex::Complex::new(safmax / ur, -safmax / ui),
                    x,
                    incx,
                );
            }
        }
    } else {
        cscal(
            n,
            num_core::complex::Complex::new(one / ur, -one / ui),
            x,
            incx,
        );
    }
}
