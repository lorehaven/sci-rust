//! Generates a vector of random numbers from a uniform or normal
//! distribution, on top of [`crate::laruv`]'s LCG.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larnv` returns `n` random numbers, drawn in batches of up to 64 outputs
//! (128 underlying uniform draws) from `laruv` and transformed per `idist`:
//!
//! - Real forms (`slarnv`/`dlarnv`): `1` uniform `(0,1)`, `2` uniform
//!   `(-1,1)`, `3` normal `(0,1)` (via the Box-Muller transform, consuming
//!   two uniform draws per output).
//! - Complex forms (`clarnv`/`zlarnv`): `1` uniform on the unit square (real
//!   and imaginary parts each independently uniform `(0,1)`), `2` likewise
//!   on `(-1,1)²`, `3` a complex normal, `4` uniform on the unit disk, `5`
//!   uniform on the unit circle — every one of these, including `1`/`2`,
//!   consumes two uniform draws per output (one per component), unlike the
//!   real forms where only `idist = 3` doubles the draw count.
//!
//! # Arguments
//! - `idist`: Which distribution (see above; `1..=3` real, `1..=5` complex).
//! - `iseed`: `laruv`'s seed, updated in place.
//! - `n`: How many values to generate.
//! - `x`: Filled with the generated values.
//!
//! # Note
//! The complex forms' `idist ∈ {3, 4, 5}` branches all compute
//! `EXP(DCMPLX(ZERO, TWOPI*θ))` in the reference — a complex exponential of a
//! purely imaginary argument — reproduced here as `(θ.cos(), θ.sin())`
//! directly rather than through `num_core::complex::Complex::exp`: mathematically
//! `e^(0+iθ) = e^0·(cos θ + i·sin θ) = cos θ + i·sin θ` exactly (multiplying
//! by `e^0 = 1.0` changes no bits), so this sidesteps needing to prove
//! `num-complex`'s `Complex::exp` implementation takes the identical path a
//! compiler's `CEXP`/`ZEXP` intrinsic does, verified bit-exact by the parity
//! sweep either way. This function is part of the LAPACK library.

use fortran_array::prelude::*;
use num_core::complex::Complex;

/// A precision-specific `laruv`.
type Laruv<T> = fn(&mut [i32; 4], i32, &mut FortranArray<T>);

/// Real Single Precision implementation of `larnv`
pub fn slarnv(idist: i32, iseed: &mut [i32; 4], n: i32, x: &mut FortranArray<f32>) {
    // The reference's `TWOPI` is a 39-digit literal, `6.283185307179586...`,
    // which rounds to the same nearest-`f32`/`f64` value `std::f32/f64::consts::TAU`
    // already is — using the named constant is equivalent bit for bit and
    // clears clippy's excessive-precision/approx-constant lints on the
    // literal.
    larnv_real(
        idist,
        iseed,
        n,
        x,
        crate::laruv::slaruv,
        std::f32::consts::TAU,
    );
}

/// Real Double Precision implementation of `larnv`
pub fn dlarnv(idist: i32, iseed: &mut [i32; 4], n: i32, x: &mut FortranArray<f64>) {
    larnv_real(
        idist,
        iseed,
        n,
        x,
        crate::laruv::dlaruv,
        std::f64::consts::TAU,
    );
}

/// Complex Single Precision implementation of `larnv`
pub fn clarnv(idist: i32, iseed: &mut [i32; 4], n: i32, x: &mut FortranArray<Complex<f32>>) {
    larnv_complex(
        idist,
        iseed,
        n,
        x,
        crate::laruv::slaruv,
        std::f32::consts::TAU,
    );
}

/// Complex Double Precision implementation of `larnv`
pub fn zlarnv(idist: i32, iseed: &mut [i32; 4], n: i32, x: &mut FortranArray<Complex<f64>>) {
    larnv_complex(
        idist,
        iseed,
        n,
        x,
        crate::laruv::dlaruv,
        std::f64::consts::TAU,
    );
}

/// Generic real kernel, shared by `slarnv`/`dlarnv`.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn larnv_real<T: RealScalar>(
    idist: i32,
    iseed: &mut [i32; 4],
    n: i32,
    x: &mut FortranArray<T>,
    laruv: Laruv<T>,
    twopi: T,
) {
    let nu = usize::try_from(n).unwrap_or(0);
    let two = T::one() + T::one();
    let mut iv = 0usize;
    while iv < nu {
        let il = 64.min(nu - iv);
        // Only `idist = 3` (the Box-Muller normal transform) consumes two
        // uniform draws per output; `1`/`2` consume one.
        let il2 = if idist == 3 { 2 * il } else { il };
        let mut u = FortranArray::new(&vec![T::zero(); il2.max(1)], &[il2.max(1)]);
        laruv(iseed, il2 as i32, &mut u);
        let ud = u.get_data();
        let xd = x.get_data_mut();
        match idist {
            1 => xd[iv..iv + il].copy_from_slice(&ud[..il]),
            2 => {
                for i in 0..il {
                    xd[iv + i] = two * ud[i] - T::one();
                }
            }
            3 => {
                for i in 0..il {
                    let (u1, u2) = (ud[2 * i], ud[2 * i + 1]);
                    xd[iv + i] = (-two * u1.ln()).sqrt() * (twopi * u2).cos();
                }
            }
            _ => {}
        }
        iv += il;
    }
}

/// Generic complex kernel, shared by `clarnv`/`zlarnv`. Every `idist` here
/// consumes two real uniform draws per output (one per component), unlike
/// the real kernel's `idist`-dependent split.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn larnv_complex<R: RealScalar>(
    idist: i32,
    iseed: &mut [i32; 4],
    n: i32,
    x: &mut FortranArray<Complex<R>>,
    laruv: Laruv<R>,
    twopi: R,
) {
    let nu = usize::try_from(n).unwrap_or(0);
    let two = R::one() + R::one();
    let mut iv = 0usize;
    while iv < nu {
        let il = 64.min(nu - iv);
        let il2 = 2 * il;
        let mut u = FortranArray::new(&vec![R::zero(); il2.max(1)], &[il2.max(1)]);
        laruv(iseed, il2 as i32, &mut u);
        let ud = u.get_data();
        let xd = x.get_data_mut();
        match idist {
            1 => {
                for i in 0..il {
                    xd[iv + i] = Complex::new(ud[2 * i], ud[2 * i + 1]);
                }
            }
            2 => {
                for i in 0..il {
                    xd[iv + i] =
                        Complex::new(two * ud[2 * i] - R::one(), two * ud[2 * i + 1] - R::one());
                }
            }
            3 => {
                for i in 0..il {
                    let (u1, u2) = (ud[2 * i], ud[2 * i + 1]);
                    let mag = (-two * u1.ln()).sqrt();
                    let theta = twopi * u2;
                    xd[iv + i] = Complex::new(mag * theta.cos(), mag * theta.sin());
                }
            }
            4 => {
                for i in 0..il {
                    let (u1, u2) = (ud[2 * i], ud[2 * i + 1]);
                    let mag = u1.sqrt();
                    let theta = twopi * u2;
                    xd[iv + i] = Complex::new(mag * theta.cos(), mag * theta.sin());
                }
            }
            5 => {
                for i in 0..il {
                    let theta = twopi * ud[2 * i + 1];
                    xd[iv + i] = Complex::new(theta.cos(), theta.sin());
                }
            }
            _ => {}
        }
        iv += il;
    }
}
