//! Estimates the 1-norm of a square matrix via reverse communication.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lacn2` estimates `norm1(A)` for a square matrix `A` without ever being
//! given `A` itself — instead, the caller drives a small state machine: each
//! call either finishes (returning the estimate) or asks the caller to
//! compute `A*x` or `Aᵀ*x`/`Aᴴ*x` into `x` and call back in with everything
//! else unchanged. This is exactly the reference's own reverse-communication
//! convention (`KASE`/`ISAVE` literally, not reshaped): `KASE = 0` on the
//! first call; the routine sets `KASE` to `1` or `2` and returns to ask for
//! `A*x` or `Aᵀ*x`/`Aᴴ*x` respectively; the caller overwrites `x` and calls
//! again with `n`, `est`, `kase`, and `isave` all unchanged; `KASE = 0` on
//! return means `est` now holds the estimate.
//!
//! # Arguments
//! - `n`: The order of the (implicit) matrix. `n >= 1`.
//! - `v`: On the final return, `v = A*w` for the `w` (not itself returned)
//!   that produced the estimate — `est = norm1(v) / norm1(w)`.
//! - `x`: The reflector/probe vector, in and out. On an intermediate return
//!   the caller must overwrite it with `A*x` (`kase = 1`) or
//!   `Aᵀ*x`/`Aᴴ*x` (`kase = 2`) before calling back in.
//! - `isgn`: Real-only sign-tracking scratch, dimension `n` (see the module
//!   note below).
//! - `est`: The running/final estimate. Must be preserved unchanged by the
//!   caller between calls where `isave[0] == 3` on entry (the reference's
//!   own documented requirement).
//! - `kase`: `0` to start; `1`/`2` on an intermediate return (what to
//!   compute); `0` again once `est` is final.
//! - `isave`: Opaque state, dimension 3 — the reference's own `ISAVE`,
//!   preserved by the caller unchanged between calls.
//!
//! # Note
//! **The real and complex forms are not the same state machine with
//! `conjugate()` sprinkled on top — the reference gives them genuinely
//! different control flow, reproduced here as two separate kernels rather
//! than one shared one.** The real form's convergence test compares an
//! explicit sign vector (`ISGN`, `±1` per component) against the previous
//! iteration's, exiting as soon as a component's sign changes; only when the
//! whole vector repeats does it *also* need the scalar `EST <= ESTOLD`
//! cycling check. A complex phase has no such two-valued "sign" to compare
//! component-wise, so the complex form skips straight to the scalar
//! `EST <= ESTOLD` test and has no `ISGN` parameter at all — one exit
//! condition dropped, not translated.
//!
//! Each kernel is written as an explicit small state machine (a `loop` with
//! a program-counter match) rather than an attempt to mirror Fortran's
//! computed `GOTO`/label fall-through directly: `GOTO 50` from deep inside
//! one call *reuses* the code block another entry point falls into midway
//! through its own body, which has no single well-scoped Rust equivalent —
//! but every branch and exit condition below is checked line-for-line
//! against the reference, including which fall-throughs are reachable from
//! which state.
//!
//! # Errors
//! The reference has no `INFO` and this crate returns none either — there is
//! no argument validation to report (the reference does not validate `n`
//! either) and no internal call that can fail.

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::asum::{dasum, sasum};
use crate::blas::copy::{ccopy, dcopy, scopy, zcopy};
use crate::blas::iamax::{idamax, isamax};
use crate::imax1::{icmax1, izmax1};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::sum1::{dzsum1, scsum1};

const ITMAX: i32 = 5;

/// Real Single Precision implementation of `lacn2`
pub fn slacn2(
    n: i32,
    v: &mut FortranArray<f32>,
    x: &mut FortranArray<f32>,
    isgn: &mut FortranArray<i32>,
    est: &mut f32,
    kase: &mut i32,
    isave: &mut [i32; 3],
) {
    lacn2_real(n, v, x, isgn, est, kase, isave, sasum, isamax, scopy, false);
}

/// Real Double Precision implementation of `lacn2`
pub fn dlacn2(
    n: i32,
    v: &mut FortranArray<f64>,
    x: &mut FortranArray<f64>,
    isgn: &mut FortranArray<i32>,
    est: &mut f64,
    kase: &mut i32,
    isave: &mut [i32; 3],
) {
    lacn2_real(n, v, x, isgn, est, kase, isave, dasum, idamax, dcopy, false);
}

/// Complex Single Precision implementation of `lacn2`
pub fn clacn2(
    n: i32,
    v: &mut FortranArray<Complex<f32>>,
    x: &mut FortranArray<Complex<f32>>,
    est: &mut f32,
    kase: &mut i32,
    isave: &mut [i32; 3],
) {
    lacn2_complex(n, v, x, est, kase, isave, scsum1, icmax1, ccopy, slamch);
}

/// Complex Double Precision implementation of `lacn2`
pub fn zlacn2(
    n: i32,
    v: &mut FortranArray<Complex<f64>>,
    x: &mut FortranArray<Complex<f64>>,
    est: &mut f64,
    kase: &mut i32,
    isave: &mut [i32; 3],
) {
    lacn2_complex(n, v, x, est, kase, isave, dzsum1, izmax1, zcopy, dlamch);
}

type Asum<T> = fn(i32, &FortranArray<T>, i32) -> T;
type AsumC<R> = fn(i32, &FortranArray<Complex<R>>, i32) -> R;
type Iamax<T> = fn(i32, &FortranArray<T>, i32) -> i32;
type Copy<T> = fn(i32, &FortranArray<T>, i32, &mut FortranArray<T>, i32);

/// Generic kernel shared by `slacn2`/`dlacn2`. See the module-level note for
/// why this is not shared with the complex forms.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_precision_loss,
    clippy::neg_cmp_op_on_partial_ord
)]
fn lacn2_real<T: RealScalar + Number>(
    n: i32,
    v: &mut FortranArray<T>,
    x: &mut FortranArray<T>,
    isgn: &mut FortranArray<i32>,
    est: &mut T,
    kase: &mut i32,
    isave: &mut [i32; 3],
    asum: Asum<T>,
    iamax: Iamax<T>,
    copy: Copy<T>,
    ieee_sign: bool,
) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let nf = T::from(n).unwrap();

    if *kase == 0 {
        let r = one / nf;
        x.get_data_mut()[..usize::try_from(n).unwrap_or(0)].fill(r);
        *kase = 1;
        isave[0] = 1;
        return;
    }

    // `lacn2` tests `X >= 0`; `lacon` uses `SIGN(ONE, X)`, which sees `-0`.
    let sign_code = |v: T| -> i32 {
        if (ieee_sign && v.is_sign_negative()) || (!ieee_sign && !(v >= zero)) {
            -1
        } else {
            1
        }
    };

    // `pc` walks the reference's labels reachable *within this call*,
    // starting from the persisted entry point `isave[0]`.
    let mut pc = isave[0];
    loop {
        match pc {
            // ENTRY (ISAVE(1) = 1): X has been overwritten by A*X.
            1 => {
                if n == 1 {
                    v[1i32] = x[1i32];
                    let v1: T = v[1i32];
                    *est = v1.abs();
                    *kase = 0;
                    return;
                }
                *est = asum(n, x, 1);
                for i in 1..=n {
                    let s = sign_code(x[i]);
                    x[i] = if s >= 0 { one } else { -one };
                    isgn[i] = s;
                }
                *kase = 2;
                isave[0] = 2;
                return;
            }
            // ENTRY (ISAVE(1) = 2): X has been overwritten by Aᵀ*X.
            2 => {
                isave[1] = iamax(n, x, 1);
                isave[2] = 2;
                pc = 100; // "MAIN LOOP" body, reused by the ISAVE(1)=4 loop-back.
            }
            // MAIN LOOP: not itself a persisted entry point.
            100 => {
                for i in 1..=n {
                    x[i] = zero;
                }
                x[isave[1]] = one;
                *kase = 1;
                isave[0] = 3;
                return;
            }
            // ENTRY (ISAVE(1) = 3): X has been overwritten by A*X.
            3 => {
                copy(n, x, 1, v, 1);
                let estold = *est;
                *est = asum(n, v, 1);
                let mismatch = (1..=n).find(|&i| sign_code(x[i]) != isgn[i]);
                if mismatch.is_none() {
                    // Repeated sign vector: converged.
                    pc = 120;
                } else if *est <= estold {
                    // Test for cycling.
                    pc = 120;
                } else {
                    for i in 1..=n {
                        let s = sign_code(x[i]);
                        x[i] = if s >= 0 { one } else { -one };
                        isgn[i] = s;
                    }
                    *kase = 2;
                    isave[0] = 4;
                    return;
                }
            }
            // ENTRY (ISAVE(1) = 4): X has been overwritten by Aᵀ*X.
            4 => {
                let jlast = isave[1];
                isave[1] = iamax(n, x, 1);
                if x[jlast] != x[isave[1]].abs() && isave[2] < ITMAX {
                    isave[2] += 1;
                    pc = 100;
                } else {
                    pc = 120;
                }
            }
            // ITERATION COMPLETE. FINAL STAGE.
            120 => {
                let mut altsgn = one;
                for i in 1..=n {
                    x[i] = altsgn * (one + T::from(i - 1).unwrap() / T::from(n - 1).unwrap());
                    altsgn = -altsgn;
                }
                *kase = 1;
                isave[0] = 5;
                return;
            }
            // ENTRY (ISAVE(1) = 5): X has been overwritten by A*X.
            _ => {
                let temp = two * (asum(n, x, 1) / T::from(3 * n).unwrap());
                if temp > *est {
                    copy(n, x, 1, v, 1);
                    *est = temp;
                }
                *kase = 0;
                return;
            }
        }
    }
}

type Lamch<R> = fn(MachineParam) -> R;

/// Generic kernel shared by `clacn2`/`zlacn2`. See the module-level note for
/// why this is not shared with the real forms.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
fn lacn2_complex<R: RealScalar>(
    n: i32,
    v: &mut FortranArray<Complex<R>>,
    x: &mut FortranArray<Complex<R>>,
    est: &mut R,
    kase: &mut i32,
    isave: &mut [i32; 3],
    asum: AsumC<R>,
    imax1: Iamax<Complex<R>>,
    copy: Copy<Complex<R>>,
    lamch: Lamch<R>,
) {
    let rzero = R::zero();
    let rone = R::one();
    let rtwo = rone + rone;
    let czero = Complex::new(rzero, rzero);
    let cone = Complex::new(rone, rzero);
    let safmin = lamch(MachineParam::SafeMin);
    let nf = R::from(n).unwrap();

    if *kase == 0 {
        let r = Complex::new(rone / nf, rzero);
        x.get_data_mut()[..usize::try_from(n).unwrap_or(0)].fill(r);
        *kase = 1;
        isave[0] = 1;
        return;
    }

    // `DCMPLX(DBLE(X(I))/ABSXI, DIMAG(X(I))/ABSXI)` — each component divided
    // by the real scalar `absxi` separately, matching the reference exactly
    // (not `x[i] * (1/absxi)`, a reciprocal-then-multiply that rounds
    // differently from two direct divisions).
    let normalize = |xi: Complex<R>| -> Complex<R> {
        let absxi = xi.norm();
        if absxi > safmin {
            Complex::new(xi.re / absxi, xi.im / absxi)
        } else {
            cone
        }
    };

    let mut pc = isave[0];
    loop {
        match pc {
            // ENTRY (ISAVE(1) = 1): X has been overwritten by A*X.
            1 => {
                if n == 1 {
                    v[1i32] = x[1i32];
                    let v1: Complex<R> = v[1i32];
                    *est = v1.norm();
                    *kase = 0;
                    return;
                }
                *est = asum(n, x, 1);
                for i in 1..=n {
                    x[i] = normalize(x[i]);
                }
                *kase = 2;
                isave[0] = 2;
                return;
            }
            // ENTRY (ISAVE(1) = 2): X has been overwritten by Aᴴ*X.
            2 => {
                isave[1] = imax1(n, x, 1);
                isave[2] = 2;
                pc = 100; // "MAIN LOOP" body, reused by the ISAVE(1)=4 loop-back.
            }
            // MAIN LOOP: not itself a persisted entry point.
            100 => {
                for i in 1..=n {
                    x[i] = czero;
                }
                x[isave[1]] = cone;
                *kase = 1;
                isave[0] = 3;
                return;
            }
            // ENTRY (ISAVE(1) = 3): X has been overwritten by A*X.
            3 => {
                copy(n, x, 1, v, 1);
                let estold = *est;
                *est = asum(n, v, 1);
                if *est <= estold {
                    // Test for cycling. Unlike the real form there is no
                    // separate "repeated sign vector" check first — a
                    // complex phase has no two-valued sign to compare.
                    pc = 120;
                } else {
                    for i in 1..=n {
                        x[i] = normalize(x[i]);
                    }
                    *kase = 2;
                    isave[0] = 4;
                    return;
                }
            }
            // ENTRY (ISAVE(1) = 4): X has been overwritten by Aᴴ*X.
            4 => {
                let jlast = isave[1];
                isave[1] = imax1(n, x, 1);
                if x[jlast].norm() != x[isave[1]].norm() && isave[2] < ITMAX {
                    isave[2] += 1;
                    pc = 100;
                } else {
                    pc = 120;
                }
            }
            // ITERATION COMPLETE. FINAL STAGE.
            120 => {
                let mut altsgn = rone;
                for i in 1..=n {
                    x[i] = Complex::new(
                        altsgn * (rone + R::from(i - 1).unwrap() / R::from(n - 1).unwrap()),
                        rzero,
                    );
                    altsgn = -altsgn;
                }
                *kase = 1;
                isave[0] = 5;
                return;
            }
            // ENTRY (ISAVE(1) = 5): X has been overwritten by A*X.
            _ => {
                let temp = rtwo * (asum(n, x, 1) / R::from(3 * n).unwrap());
                if temp > *est {
                    copy(n, x, 1, v, 1);
                    *est = temp;
                }
                *kase = 0;
                return;
            }
        }
    }
}

/// Real Single Precision implementation of `lacon`; `isave` is the state the
/// reference keeps in `SAVE` variables (zero it before the first call).
pub fn slacon(
    n: i32,
    v: &mut FortranArray<f32>,
    x: &mut FortranArray<f32>,
    isgn: &mut FortranArray<i32>,
    est: &mut f32,
    kase: &mut i32,
    isave: &mut [i32; 3],
) {
    lacn2_real(n, v, x, isgn, est, kase, isave, sasum, isamax, scopy, true);
}

/// Real Double Precision implementation of `lacon`; see [`slacon`].
pub fn dlacon(
    n: i32,
    v: &mut FortranArray<f64>,
    x: &mut FortranArray<f64>,
    isgn: &mut FortranArray<i32>,
    est: &mut f64,
    kase: &mut i32,
    isave: &mut [i32; 3],
) {
    lacn2_real(n, v, x, isgn, est, kase, isave, dasum, idamax, dcopy, true);
}

/// Complex Single Precision implementation of `lacon`; identical to `clacn2`
/// apart from the state living in `SAVE` variables in the reference.
pub fn clacon(
    n: i32,
    v: &mut FortranArray<Complex<f32>>,
    x: &mut FortranArray<Complex<f32>>,
    est: &mut f32,
    kase: &mut i32,
    isave: &mut [i32; 3],
) {
    clacn2(n, v, x, est, kase, isave);
}

/// Complex Double Precision implementation of `lacon`; see [`clacon`].
pub fn zlacon(
    n: i32,
    v: &mut FortranArray<Complex<f64>>,
    x: &mut FortranArray<Complex<f64>>,
    est: &mut f64,
    kase: &mut i32,
    isave: &mut [i32; 3],
) {
    zlacn2(n, v, x, est, kase, isave);
}
