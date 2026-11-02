//! Solves a 1-by-1 or 2-by-2 linear system of the form `(ca*A - w*D)*X =
//! s*B`, with scaling and perturbation as necessary.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `laln2` solves `(ca*A - w*D)*X = s*B` or `(ca*Aᵀ - w*D)*X = s*B`,
//! where `A` is a real `na`-by-`na` matrix (`na` is `1` or `2`), `ca` is
//! real, `D` is a real `na`-by-`na` diagonal matrix, `w` is real or
//! complex, and `X`/`B` are `na`-by-`1` (real `w`) or `na`-by-`2`
//! (complex `w`, first column the real part, second the imaginary part).
//! `s` (`<= 1`) is chosen so `X` doesn't overflow. Used by the Schur-form
//! eigenvector routines to solve the diagonal-block subproblems that
//! arise when back-substituting for an eigenvector.
//!
//! If both singular values of `ca*A - w*D` are below `smin`,
//! `smin*I` is used in its place; if only one is, a single entry is
//! perturbed to bring the smaller singular value up to roughly `smin`.
//!
//! # Arguments
//! - `ltrans`: Use `Aᵀ` if `true`, `A` if `false`.
//! - `na`: The order of `A`; `1` or `2`.
//! - `nw`: `1` if `w` is real, `2` if `w` is complex.
//! - `smin`: The desired lower bound on the singular values of `A`.
//! - `ca`: The coefficient `A` is multiplied by.
//! - `a`: The `na`-by-`na` matrix `A`.
//! - `lda`: Leading dimension of `A`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `d1`, `d2`: `D`'s diagonal entries; `d2` unused if `na = 1`.
//! - `b`: The `na`-by-`nw` right-hand side.
//! - `ldb`: Leading dimension of `B`; same convention as `lda`.
//! - `wr`, `wi`: The real/imaginary parts of `w`; `wi` unused if `nw = 1`.
//! - `x`: On exit, the `na`-by-`nw` solution.
//! - `ldx`: Leading dimension of `X`; same convention as `lda`.
//! - `scale`: On exit, the scale factor (`<= 1`).
//! - `xnorm`: On exit, the infinity-norm of `X`.
//! - `info`: On exit, `0` on success, `1` if `ca*A - w*D` had to be
//!   perturbed - a numerical outcome, not a rejected argument (the
//!   reference explicitly does not validate its inputs, "in the
//!   interests of speed").
//!
//! # Note
//! `smlnum` here is `2*safmin` directly - unlike most of this crate's
//! other routines (which divide `safmin` by `eps`), the reference never
//! reads `eps` at all in this one. `CR`/`CI` (the real/imaginary parts of
//! `C = ca*A - w*D`) are kept as flat 4-element arrays matching the
//! reference's own `EQUIVALENCE`-based `CRV`/`CIV` flattening of the 2-by-2
//! `CR`/`CI`, in the same column-major order: index `0` is `(1,1)`, `1` is
//! `(2,1)`, `2` is `(1,2)`, `3` is `(2,2)`. This function is part of the
//! LAPACK library.

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::ladiv::{dladiv, sladiv};

/// Real Single Precision implementation of `laln2`
#[allow(clippy::too_many_arguments)]
pub fn slaln2(
    ltrans: bool,
    na: i32,
    nw: i32,
    smin: f32,
    ca: f32,
    a: &impl AsMat<f32>,
    lda: i32,
    d1: f32,
    d2: f32,
    b: &impl AsMat<f32>,
    ldb: i32,
    wr: f32,
    wi: f32,
    x: &mut impl AsMatMut<f32>,
    ldx: i32,
    scale: &mut f32,
    xnorm: &mut f32,
    info: &mut i32,
) {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let x = &mut x.as_mat_mut();
    let safmin = crate::lamch::slamch(crate::lamch::MachineParam::SafeMin);
    let (s, xn, inf) = laln2(
        ltrans, na, nw, smin, ca, a, lda, d1, d2, b, ldb, wr, wi, x, ldx, safmin, sladiv,
    );
    *scale = s;
    *xnorm = xn;
    *info = inf;
}

/// Real Double Precision implementation of `laln2`
#[allow(clippy::too_many_arguments)]
pub fn dlaln2(
    ltrans: bool,
    na: i32,
    nw: i32,
    smin: f64,
    ca: f64,
    a: &impl AsMat<f64>,
    lda: i32,
    d1: f64,
    d2: f64,
    b: &impl AsMat<f64>,
    ldb: i32,
    wr: f64,
    wi: f64,
    x: &mut impl AsMatMut<f64>,
    ldx: i32,
    scale: &mut f64,
    xnorm: &mut f64,
    info: &mut i32,
) {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let x = &mut x.as_mat_mut();
    let safmin = crate::lamch::dlamch(crate::lamch::MachineParam::SafeMin);
    let (s, xn, inf) = laln2(
        ltrans, na, nw, smin, ca, a, lda, d1, d2, b, ldb, wr, wi, x, ldx, safmin, dladiv,
    );
    *scale = s;
    *xnorm = xn;
    *info = inf;
}

/// `slaln2` on views, so a caller can solve a 2 by 2 system without building arrays.
#[allow(clippy::too_many_arguments)]
pub fn slaln2_v(
    ltrans: bool,
    na: i32,
    nw: i32,
    smin: f32,
    ca: f32,
    a: &MatRef<'_, f32>,
    lda: i32,
    d1: f32,
    d2: f32,
    b: &MatRef<'_, f32>,
    ldb: i32,
    wr: f32,
    wi: f32,
    x: &mut MatMut<'_, f32>,
    ldx: i32,
    scale: &mut f32,
    xnorm: &mut f32,
    info: &mut i32,
) {
    let safmin = crate::lamch::slamch(crate::lamch::MachineParam::SafeMin);
    let (s, xn, inf) = laln2(
        ltrans, na, nw, smin, ca, a, lda, d1, d2, b, ldb, wr, wi, x, ldx, safmin, sladiv,
    );
    *scale = s;
    *xnorm = xn;
    *info = inf;
}

/// `dlaln2` on views, so a caller can solve a 2 by 2 system without building arrays.
#[allow(clippy::too_many_arguments)]
pub fn dlaln2_v(
    ltrans: bool,
    na: i32,
    nw: i32,
    smin: f64,
    ca: f64,
    a: &MatRef<'_, f64>,
    lda: i32,
    d1: f64,
    d2: f64,
    b: &MatRef<'_, f64>,
    ldb: i32,
    wr: f64,
    wi: f64,
    x: &mut MatMut<'_, f64>,
    ldx: i32,
    scale: &mut f64,
    xnorm: &mut f64,
    info: &mut i32,
) {
    let safmin = crate::lamch::dlamch(crate::lamch::MachineParam::SafeMin);
    let (s, xn, inf) = laln2(
        ltrans, na, nw, smin, ca, a, lda, d1, d2, b, ldb, wr, wi, x, ldx, safmin, dladiv,
    );
    *scale = s;
    *xnorm = xn;
    *info = inf;
}

/// `IPIVOT(row, ICMAX)`, 1-indexed values, from the reference's `DATA
/// IPIVOT` statement (column-major fill transcribed here row-by-row per
/// `ICMAX`).
const IPIVOT: [[usize; 4]; 4] = [[1, 2, 3, 4], [2, 1, 4, 3], [3, 4, 1, 2], [4, 3, 2, 1]];
const RSWAP: [bool; 4] = [false, true, false, true];
const ZSWAP: [bool; 4] = [false, false, true, true];

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::many_single_char_names
)]
fn laln2<T: Number + num_core::traits::Float>(
    ltrans: bool,
    na: i32,
    nw: i32,
    smin: T,
    ca: T,
    a: &impl AsMat<T>,
    _lda: i32,
    d1: T,
    d2: T,
    b: &impl AsMat<T>,
    _ldb: i32,
    wr: T,
    wi: T,
    x: &mut impl AsMatMut<T>,
    _ldx: i32,
    safmin: T,
    ladiv: fn(T, T, T, T) -> (T, T),
) -> (T, T, i32) {
    let a = &a.as_mat();
    let b = &b.as_mat();
    let x = &mut x.as_mat_mut();
    let zero = T::zero();
    let one = T::one();
    let two = one + one;

    let smlnum = two * safmin;
    let bignum = one / smlnum;
    let smini = smin.max(smlnum);
    let mut info = 0;
    let mut scale = one;

    if na == 1 {
        // C = ca*A - w*D (real part; the complex branch adds an imaginary
        // part below).
        let mut csr = ca * a[(1_i32, 1_i32)] - wr * d1;
        if nw == 1 {
            // Real 1x1 system.
            let mut cnorm = csr.abs();
            if cnorm < smini {
                csr = smini;
                cnorm = smini;
                info = 1;
            }
            let bnorm = b[(1_i32, 1_i32)].abs();
            if cnorm < one && bnorm > one && bnorm > bignum * cnorm {
                scale = one / bnorm;
            }
            x[(1_i32, 1_i32)] = (b[(1_i32, 1_i32)] * scale) / csr;
            let xnorm = x[(1_i32, 1_i32)].abs();
            (scale, xnorm, info)
        } else {
            // Complex 1x1 system (w is complex).
            let mut csi = -wi * d1;
            let mut cnorm = csr.abs() + csi.abs();
            if cnorm < smini {
                csr = smini;
                csi = zero;
                cnorm = smini;
                info = 1;
            }
            let bnorm = b[(1_i32, 1_i32)].abs() + b[(1_i32, 2_i32)].abs();
            if cnorm < one && bnorm > one && bnorm > bignum * cnorm {
                scale = one / bnorm;
            }
            let (xr, xi) = ladiv(
                scale * b[(1_i32, 1_i32)],
                scale * b[(1_i32, 2_i32)],
                csr,
                csi,
            );
            x[(1_i32, 1_i32)] = xr;
            x[(1_i32, 2_i32)] = xi;
            let xnorm = xr.abs() + xi.abs();
            (scale, xnorm, info)
        }
    } else {
        // 2x2 system. Real part of C = ca*A - w*D (or ca*Aᵀ - w*D).
        let mut cr = [zero; 4];
        cr[0] = ca * a[(1_i32, 1_i32)] - wr * d1;
        cr[3] = ca * a[(2_i32, 2_i32)] - wr * d2;
        if ltrans {
            cr[2] = ca * a[(2_i32, 1_i32)];
            cr[1] = ca * a[(1_i32, 2_i32)];
        } else {
            cr[1] = ca * a[(2_i32, 1_i32)];
            cr[2] = ca * a[(1_i32, 2_i32)];
        }

        if nw == 1 {
            // Real 2x2 system (w is real). Find the largest element in C.
            let mut cmax = zero;
            let mut icmax = 0;
            for j in 1..=4 {
                if cr[j - 1].abs() > cmax {
                    cmax = cr[j - 1].abs();
                    icmax = j;
                }
            }
            if cmax < smini {
                let bnorm = b[(1_i32, 1_i32)].abs().gmax(b[(2_i32, 1_i32)].abs());
                if smini < one && bnorm > one && bnorm > bignum * smini {
                    scale = one / bnorm;
                }
                let temp = scale / smini;
                x[(1_i32, 1_i32)] = temp * b[(1_i32, 1_i32)];
                x[(2_i32, 1_i32)] = temp * b[(2_i32, 1_i32)];
                let xnorm = temp * bnorm;
                return (scale, xnorm, 1);
            }

            // Gaussian elimination with complete pivoting.
            let ur11 = cr[icmax - 1];
            let cr21 = cr[IPIVOT[icmax - 1][1] - 1];
            let ur12 = cr[IPIVOT[icmax - 1][2] - 1];
            let cr22 = cr[IPIVOT[icmax - 1][3] - 1];
            let ur11r = one / ur11;
            let lr21 = ur11r * cr21;
            let mut ur22 = cr22 - ur12 * lr21;
            if ur22.abs() < smini {
                ur22 = smini;
                info = 1;
            }
            let (br1, mut br2) = if RSWAP[icmax - 1] {
                (b[(2_i32, 1_i32)], b[(1_i32, 1_i32)])
            } else {
                (b[(1_i32, 1_i32)], b[(2_i32, 1_i32)])
            };
            br2 -= lr21 * br1;
            let bbnd = (br1 * (ur22 * ur11r)).abs().gmax(br2.abs());
            if bbnd > one && ur22.abs() < one && bbnd >= bignum * ur22.abs() {
                scale = one / bbnd;
            }

            let xr2 = (br2 * scale) / ur22;
            let xr1 = (scale * br1) * ur11r - xr2 * (ur11r * ur12);
            if ZSWAP[icmax - 1] {
                x[(1_i32, 1_i32)] = xr2;
                x[(2_i32, 1_i32)] = xr1;
            } else {
                x[(1_i32, 1_i32)] = xr1;
                x[(2_i32, 1_i32)] = xr2;
            }
            let mut xnorm = xr1.abs().gmax(xr2.abs());

            // Further scaling if norm(A)*norm(X) > overflow.
            if xnorm > one && cmax > one && xnorm > bignum / cmax {
                let temp = cmax / bignum;
                x[(1_i32, 1_i32)] *= temp;
                x[(2_i32, 1_i32)] *= temp;
                xnorm *= temp;
                scale *= temp;
            }
            (scale, xnorm, info)
        } else {
            // Complex 2x2 system (w is complex). Find the largest element in C.
            let ci = [-wi * d1, zero, zero, -wi * d2];
            let mut cmax = zero;
            let mut icmax = 0;
            for j in 1..=4 {
                let m = cr[j - 1].abs() + ci[j - 1].abs();
                if m > cmax {
                    cmax = m;
                    icmax = j;
                }
            }
            if cmax < smini {
                let bnorm = (b[(1_i32, 1_i32)].abs() + b[(1_i32, 2_i32)].abs())
                    .max(b[(2_i32, 1_i32)].abs() + b[(2_i32, 2_i32)].abs());
                if smini < one && bnorm > one && bnorm > bignum * smini {
                    scale = one / bnorm;
                }
                let temp = scale / smini;
                x[(1_i32, 1_i32)] = temp * b[(1_i32, 1_i32)];
                x[(2_i32, 1_i32)] = temp * b[(2_i32, 1_i32)];
                x[(1_i32, 2_i32)] = temp * b[(1_i32, 2_i32)];
                x[(2_i32, 2_i32)] = temp * b[(2_i32, 2_i32)];
                let xnorm = temp * bnorm;
                return (scale, xnorm, 1);
            }

            let ur11 = cr[icmax - 1];
            let ui11 = ci[icmax - 1];
            let cr21 = cr[IPIVOT[icmax - 1][1] - 1];
            let ci21 = ci[IPIVOT[icmax - 1][1] - 1];
            let ur12 = cr[IPIVOT[icmax - 1][2] - 1];
            let ui12 = ci[IPIVOT[icmax - 1][2] - 1];
            let cr22 = cr[IPIVOT[icmax - 1][3] - 1];
            let ci22 = ci[IPIVOT[icmax - 1][3] - 1];

            let ur11r;
            let ui11r;
            let lr21;
            let li21;
            let ur12s;
            let ui12s;
            let mut ur22;
            let mut ui22;
            if icmax == 1 || icmax == 4 {
                // Off-diagonals of the pivoted C are real.
                if ur11.abs() > ui11.abs() {
                    let temp = ui11 / ur11;
                    ur11r = one / (ur11 * (one + temp * temp));
                    ui11r = -temp * ur11r;
                } else {
                    let temp = ur11 / ui11;
                    ui11r = -one / (ui11 * (one + temp * temp));
                    ur11r = -temp * ui11r;
                }
                lr21 = cr21 * ur11r;
                li21 = cr21 * ui11r;
                ur12s = ur12 * ur11r;
                ui12s = ur12 * ui11r;
                ur22 = cr22 - ur12 * lr21;
                ui22 = ci22 - ur12 * li21;
            } else {
                // Diagonals of the pivoted C are real.
                ur11r = one / ur11;
                ui11r = zero;
                lr21 = cr21 * ur11r;
                li21 = ci21 * ur11r;
                ur12s = ur12 * ur11r;
                ui12s = ui12 * ur11r;
                ur22 = cr22 - ur12 * lr21 + ui12 * li21;
                ui22 = -ur12 * li21 - ui12 * lr21;
            }
            let u22abs = ur22.abs() + ui22.abs();
            if u22abs < smini {
                ur22 = smini;
                ui22 = zero;
                info = 1;
            }

            let (mut br1, mut br2, mut bi1, mut bi2);
            if RSWAP[icmax - 1] {
                br2 = b[(1_i32, 1_i32)];
                br1 = b[(2_i32, 1_i32)];
                bi2 = b[(1_i32, 2_i32)];
                bi1 = b[(2_i32, 2_i32)];
            } else {
                br1 = b[(1_i32, 1_i32)];
                br2 = b[(2_i32, 1_i32)];
                bi1 = b[(1_i32, 2_i32)];
                bi2 = b[(2_i32, 2_i32)];
            }
            br2 = br2 - lr21 * br1 + li21 * bi1;
            bi2 = bi2 - li21 * br1 - lr21 * bi1;
            let bbnd = ((br1.abs() + bi1.abs()) * (u22abs * (ur11r.abs() + ui11r.abs())))
                .max(br2.abs() + bi2.abs());
            if bbnd > one && u22abs < one && bbnd >= bignum * u22abs {
                scale = one / bbnd;
                br1 *= scale;
                bi1 *= scale;
                br2 *= scale;
                bi2 *= scale;
            }

            let (xr2, xi2) = ladiv(br2, bi2, ur22, ui22);
            let xr1 = ur11r * br1 - ui11r * bi1 - ur12s * xr2 + ui12s * xi2;
            let xi1 = ui11r * br1 + ur11r * bi1 - ui12s * xr2 - ur12s * xi2;
            if ZSWAP[icmax - 1] {
                x[(1_i32, 1_i32)] = xr2;
                x[(2_i32, 1_i32)] = xr1;
                x[(1_i32, 2_i32)] = xi2;
                x[(2_i32, 2_i32)] = xi1;
            } else {
                x[(1_i32, 1_i32)] = xr1;
                x[(2_i32, 1_i32)] = xr2;
                x[(1_i32, 2_i32)] = xi1;
                x[(2_i32, 2_i32)] = xi2;
            }
            let mut xnorm = (xr1.abs() + xi1.abs()).max(xr2.abs() + xi2.abs());

            if xnorm > one && cmax > one && xnorm > bignum / cmax {
                let temp = cmax / bignum;
                x[(1_i32, 1_i32)] *= temp;
                x[(2_i32, 1_i32)] *= temp;
                x[(1_i32, 2_i32)] *= temp;
                x[(2_i32, 2_i32)] *= temp;
                xnorm *= temp;
                scale *= temp;
            }
            (scale, xnorm, info)
        }
    }
}
