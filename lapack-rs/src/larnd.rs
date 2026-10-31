//! Returns a random number from a uniform or normal distribution.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larnd` draws one number from the test-matrix generators' generator
//! ([`crate::laran`]).
//!
//! Real forms (`slarnd`/`dlarnd`): `idist = 1` uniform
//! `(0,1)`, `2` uniform `(-1,1)`, `3` normal `(0,1)` (Box-Muller). Complex
//! forms (`clarnd`/`zlarnd`): `1` real and imaginary parts uniform `(0,1)`,
//! `2` uniform `(-1,1)`, `3` normal, `4` uniform on the unit disc, `5`
//! uniform on the unit circle. Any other `idist` returns zero for the real
//! forms and leaves the complex forms' result at zero too.
//!
//! # Arguments
//! - `idist`: The distribution (see above).
//! - `iseed`: `[in,out]` the generator's seed, see [`crate::laran`].

#![allow(clippy::suboptimal_flops)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::laran::{dlaran, slaran};

const TWOPI64: f64 = std::f64::consts::TAU;
const TWOPI32: f32 = std::f32::consts::TAU;

macro_rules! larnd_real {
    ($(#[$doc:meta])* $name:ident, $t:ty, $laran:ident, $twopi:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(idist: i32, iseed: &mut FortranArray<i32>) -> $t {
            let t1 = $laran(iseed);
            match idist {
                1 => t1,
                2 => 2.0 * t1 - 1.0,
                3 => {
                    let t2 = $laran(iseed);
                    (-2.0 * t1.ln()).sqrt() * ($twopi * t2).cos()
                }
                _ => 0.0,
            }
        }
    };
}

larnd_real!(
    /// Real Single Precision implementation of `larnd`
    slarnd,
    f32,
    slaran,
    TWOPI32
);
larnd_real!(
    /// Real Double Precision implementation of `larnd`
    dlarnd,
    f64,
    dlaran,
    TWOPI64
);

macro_rules! larnd_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $laran:ident, $twopi:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(idist: i32, iseed: &mut FortranArray<i32>) -> Complex<$r> {
            let t1 = $laran(iseed);
            let t2 = $laran(iseed);
            // EXP(CMPLX(0, x)) is (cos x, sin x): the real factor e^0 is exactly 1
            let expi = |x: $r| Complex::new(x.cos(), x.sin());
            // REAL * COMPLEX converts the real to COMPLEX first
            let scale = |s: $r, z: Complex<$r>| Complex::new(s, 0.0) * z;
            match idist {
                1 => Complex::new(t1, t2),
                2 => Complex::new(2.0 * t1 - 1.0, 2.0 * t2 - 1.0),
                3 => scale((-2.0 * t1.ln()).sqrt(), expi($twopi * t2)),
                4 => scale(t1.sqrt(), expi($twopi * t2)),
                5 => expi($twopi * t2),
                _ => Complex::new(0.0, 0.0),
            }
        }
    };
}

larnd_complex!(
    /// Complex Single Precision implementation of `larnd`
    clarnd,
    f32,
    slaran,
    TWOPI32
);
larnd_complex!(
    /// Complex Double Precision implementation of `larnd`
    zlarnd,
    f64,
    dlaran,
    TWOPI64
);
