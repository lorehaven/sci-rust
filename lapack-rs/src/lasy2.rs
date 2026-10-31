//! Solves a Sylvester-type matrix equation where the matrices are of
//! order 1 or 2.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasy2` solves for the `n1`-by-`n2` matrix `X`, `1 <= n1, n2 <= 2`, in
//!
//! ```text
//! op(TL)*X + isgn*X*op(TR) = scale*B
//! ```
//!
//! where `TL` is `n1`-by-`n1`, `TR` is `n2`-by-`n2`, `B` is `n1`-by-`n2`,
//! and `isgn` is `1` or `-1`. `op(T)` is `T` or `Tᵀ` depending on
//! `ltranl`/`ltranr`. Used by the Schur-form eigenvector/reordering
//! routines to solve the small diagonal-block subproblems that arise
//! there.
//!
//! # Arguments
//! - `ltranl`, `ltranr`: `op(TL)`/`op(TR)` is the transpose if `true`,
//!   the matrix itself if `false`.
//! - `isgn`: The sign in the equation above; `1` or `-1`.
//! - `n1`, `n2`: The orders of `TL`/`TR`; each `0`, `1`, or `2`.
//! - `tl`: The `n1`-by-`n1` matrix `TL`.
//! - `ldtl`: Leading dimension of `TL`; carried by the array's shape and
//!   kept in the signature to mirror the reference (see
//!   [`crate::ilalr`]'s equivalent note).
//! - `tr`: The `n2`-by-`n2` matrix `TR`.
//! - `ldtr`: Leading dimension of `TR`; same convention as `ldtl`.
//! - `b`: The `n1`-by-`n2` right-hand side `B`.
//! - `ldb`: Leading dimension of `B`; same convention as `ldtl`.
//! - `scale`: On exit, the scale factor (`<= 1`) chosen to keep `X` from
//!   overflowing.
//! - `x`: On exit, the `n1`-by-`n2` solution.
//! - `ldx`: Leading dimension of `X`; same convention as `ldtl`.
//! - `xnorm`: On exit, the infinity-norm of `X`.
//! - `info`: On exit, `0` on success, `1` if `TL`/`TR` had eigenvalues
//!   too close together, so one was perturbed to make the system
//!   nonsingular - a numerical outcome, not a rejected argument (the
//!   reference explicitly does not validate its inputs, "in the
//!   interests of speed").
//!
//! # Note
//! The 1-by-2 and 2-by-1 cases both reduce to the same "solve a 2-by-2
//! system by complete pivoting" tail (shared here as `solve2x2`, matching
//! the reference's own `GO TO 40` fall-through from both branches into
//! one shared block); only how `TMP`/`BTMP` are built beforehand and how
//! the two solution components are written back into `X` afterward
//! differ. The reference's `DCOPY(16, BTMP, 0, T16, 1)` (`INCX = 0`,
//! rereading a single zeroed `BTMP(1)`) is just zero-filling the 4-by-4
//! workspace; reproduced here as a plain zero-initialised array. This
//! function is part of the LAPACK library.

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::blas::iamax::{idamax, isamax};

/// Real Single Precision implementation of `lasy2`
#[allow(clippy::too_many_arguments)]
pub fn slasy2(
    ltranl: bool,
    ltranr: bool,
    isgn: i32,
    n1: i32,
    n2: i32,
    tl: &FortranArray<f32>,
    ldtl: i32,
    tr: &FortranArray<f32>,
    ldtr: i32,
    b: &FortranArray<f32>,
    ldb: i32,
    scale: &mut f32,
    x: &mut FortranArray<f32>,
    ldx: i32,
    xnorm: &mut f32,
    info: &mut i32,
) {
    let eps = crate::lamch::slamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::slamch(crate::lamch::MachineParam::SafeMin);
    let (s, xn, inf) = lasy2(
        ltranl, ltranr, isgn, n1, n2, tl, ldtl, tr, ldtr, b, ldb, x, ldx, eps, safmin, isamax,
    );
    *scale = s;
    *xnorm = xn;
    *info = inf;
}

/// Real Double Precision implementation of `lasy2`
#[allow(clippy::too_many_arguments)]
pub fn dlasy2(
    ltranl: bool,
    ltranr: bool,
    isgn: i32,
    n1: i32,
    n2: i32,
    tl: &FortranArray<f64>,
    ldtl: i32,
    tr: &FortranArray<f64>,
    ldtr: i32,
    b: &FortranArray<f64>,
    ldb: i32,
    scale: &mut f64,
    x: &mut FortranArray<f64>,
    ldx: i32,
    xnorm: &mut f64,
    info: &mut i32,
) {
    let eps = crate::lamch::dlamch(crate::lamch::MachineParam::Precision);
    let safmin = crate::lamch::dlamch(crate::lamch::MachineParam::SafeMin);
    let (s, xn, inf) = lasy2(
        ltranl, ltranr, isgn, n1, n2, tl, ldtl, tr, ldtr, b, ldb, x, ldx, eps, safmin, idamax,
    );
    *scale = s;
    *xnorm = xn;
    *info = inf;
}

/// Solves the shared 2-by-2 system (both the 1-by-2 and 2-by-1 cases
/// reduce to this) by complete pivoting. Returns `(x2, scale, info)`.
#[allow(clippy::float_cmp)]
fn solve2x2<T: Number + num_core::traits::Float>(
    tmp: [T; 4],
    mut btmp: [T; 2],
    smin: T,
    smlnum: T,
    iamax: fn(i32, &FortranArray<T>, i32) -> i32,
) -> ([T; 2], T, i32) {
    const LOC_U12: [usize; 4] = [3, 4, 1, 2];
    const LOC_L21: [usize; 4] = [2, 1, 4, 3];
    const LOC_U22: [usize; 4] = [4, 3, 2, 1];
    const XSWPIV: [bool; 4] = [false, false, true, true];
    const BSWPIV: [bool; 4] = [false, true, false, true];

    let one = T::one();
    let two = one + one;
    let half = one / two;
    let mut info = 0;

    let tmp_arr = FortranArray::new(&tmp, &[4]);
    let idx = usize::try_from(iamax(4, &tmp_arr, 1) - 1).unwrap_or(0);

    let mut u11 = tmp[idx];
    if u11.abs() <= smin {
        info = 1;
        u11 = smin;
    }
    let u12 = tmp[LOC_U12[idx] - 1];
    let l21 = tmp[LOC_L21[idx] - 1] / u11;
    let mut u22 = tmp[LOC_U22[idx] - 1] - u12 * l21;
    let xswap = XSWPIV[idx];
    let bswap = BSWPIV[idx];
    if u22.abs() <= smin {
        info = 1;
        u22 = smin;
    }
    if bswap {
        let temp = btmp[1];
        btmp[1] = btmp[0] - l21 * temp;
        btmp[0] = temp;
    } else {
        btmp[1] -= l21 * btmp[0];
    }

    let mut scale = one;
    if (two * smlnum) * btmp[1].abs() > u22.abs() || (two * smlnum) * btmp[0].abs() > u11.abs() {
        scale = half / btmp[0].abs().gmax(btmp[1].abs());
        btmp[0] *= scale;
        btmp[1] *= scale;
    }

    let mut x2 = [T::zero(); 2];
    x2[1] = btmp[1] / u22;
    x2[0] = btmp[0] / u11 - (u12 / u11) * x2[1];
    if xswap {
        x2.swap(0, 1);
    }
    (x2, scale, info)
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::many_single_char_names
)]
fn lasy2<T: Number + num_core::traits::Float>(
    ltranl: bool,
    ltranr: bool,
    isgn: i32,
    n1: i32,
    n2: i32,
    tl: &FortranArray<T>,
    _ldtl: i32,
    tr: &FortranArray<T>,
    _ldtr: i32,
    b: &FortranArray<T>,
    _ldb: i32,
    x: &mut FortranArray<T>,
    _ldx: i32,
    eps: T,
    safmin: T,
    iamax: fn(i32, &FortranArray<T>, i32) -> i32,
) -> (T, T, i32) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let eight = two + two + two + two;

    if n1 == 0 || n2 == 0 {
        return (one, zero, 0);
    }

    let smlnum = safmin / eps;
    let sgn = T::from(isgn).unwrap_or(one);
    let mut info = 0;

    let k = n1 + n1 + n2 - 2;
    match k {
        // 1-by-1: TL11*X + sgn*X*TR11 = B11.
        1 => {
            let mut tau1 = tl[(1_i32, 1_i32)] + sgn * tr[(1_i32, 1_i32)];
            if tau1.abs() <= smlnum {
                tau1 = smlnum;
                info = 1;
            }
            let mut scale = one;
            let gam = b[(1_i32, 1_i32)].abs();
            if smlnum * gam > tau1.abs() {
                scale = one / gam;
            }
            x[(1_i32, 1_i32)] = (b[(1_i32, 1_i32)] * scale) / tau1;
            let xnorm = x[(1_i32, 1_i32)].abs();
            (scale, xnorm, info)
        }
        // 1-by-2.
        2 => {
            let smin = (eps
                * tl[(1_i32, 1_i32)]
                    .abs()
                    .max(tr[(1_i32, 1_i32)].abs())
                    .max(tr[(1_i32, 2_i32)].abs())
                    .max(tr[(2_i32, 1_i32)].abs())
                    .max(tr[(2_i32, 2_i32)].abs()))
            .max(smlnum);
            let mut tmp = [zero; 4];
            tmp[0] = tl[(1_i32, 1_i32)] + sgn * tr[(1_i32, 1_i32)];
            tmp[3] = tl[(1_i32, 1_i32)] + sgn * tr[(2_i32, 2_i32)];
            if ltranr {
                tmp[1] = sgn * tr[(2_i32, 1_i32)];
                tmp[2] = sgn * tr[(1_i32, 2_i32)];
            } else {
                tmp[1] = sgn * tr[(1_i32, 2_i32)];
                tmp[2] = sgn * tr[(2_i32, 1_i32)];
            }
            let btmp = [b[(1_i32, 1_i32)], b[(1_i32, 2_i32)]];
            let (x2, scale, inf) = solve2x2(tmp, btmp, smin, smlnum, iamax);
            info = info.max(inf);
            x[(1_i32, 1_i32)] = x2[0];
            x[(1_i32, 2_i32)] = x2[1];
            let xnorm = x[(1_i32, 1_i32)].abs() + x[(1_i32, 2_i32)].abs();
            (scale, xnorm, info)
        }
        // 2-by-1.
        3 => {
            let smin = (eps
                * tr[(1_i32, 1_i32)]
                    .abs()
                    .max(tl[(1_i32, 1_i32)].abs())
                    .max(tl[(1_i32, 2_i32)].abs())
                    .max(tl[(2_i32, 1_i32)].abs())
                    .max(tl[(2_i32, 2_i32)].abs()))
            .max(smlnum);
            let mut tmp = [zero; 4];
            tmp[0] = tl[(1_i32, 1_i32)] + sgn * tr[(1_i32, 1_i32)];
            tmp[3] = tl[(2_i32, 2_i32)] + sgn * tr[(1_i32, 1_i32)];
            if ltranl {
                tmp[1] = tl[(1_i32, 2_i32)];
                tmp[2] = tl[(2_i32, 1_i32)];
            } else {
                tmp[1] = tl[(2_i32, 1_i32)];
                tmp[2] = tl[(1_i32, 2_i32)];
            }
            let btmp = [b[(1_i32, 1_i32)], b[(2_i32, 1_i32)]];
            let (x2, scale, inf) = solve2x2(tmp, btmp, smin, smlnum, iamax);
            info = info.max(inf);
            x[(1_i32, 1_i32)] = x2[0];
            x[(2_i32, 1_i32)] = x2[1];
            let xnorm = x[(1_i32, 1_i32)].abs().gmax(x[(2_i32, 1_i32)].abs());
            (scale, xnorm, info)
        }
        // 2-by-2: solve the equivalent 4-by-4 system by complete pivoting.
        _ => {
            let mut smin = tr[(1_i32, 1_i32)]
                .abs()
                .max(tr[(1_i32, 2_i32)].abs())
                .max(tr[(2_i32, 1_i32)].abs())
                .max(tr[(2_i32, 2_i32)].abs());
            smin = smin
                .max(tl[(1_i32, 1_i32)].abs())
                .max(tl[(1_i32, 2_i32)].abs())
                .max(tl[(2_i32, 1_i32)].abs())
                .max(tl[(2_i32, 2_i32)].abs());
            smin = (eps * smin).max(smlnum);

            let mut t16 = [[zero; 4]; 4];
            t16[0][0] = tl[(1_i32, 1_i32)] + sgn * tr[(1_i32, 1_i32)];
            t16[1][1] = tl[(2_i32, 2_i32)] + sgn * tr[(1_i32, 1_i32)];
            t16[2][2] = tl[(1_i32, 1_i32)] + sgn * tr[(2_i32, 2_i32)];
            t16[3][3] = tl[(2_i32, 2_i32)] + sgn * tr[(2_i32, 2_i32)];
            if ltranl {
                t16[0][1] = tl[(2_i32, 1_i32)];
                t16[1][0] = tl[(1_i32, 2_i32)];
                t16[2][3] = tl[(2_i32, 1_i32)];
                t16[3][2] = tl[(1_i32, 2_i32)];
            } else {
                t16[0][1] = tl[(1_i32, 2_i32)];
                t16[1][0] = tl[(2_i32, 1_i32)];
                t16[2][3] = tl[(1_i32, 2_i32)];
                t16[3][2] = tl[(2_i32, 1_i32)];
            }
            if ltranr {
                t16[0][2] = sgn * tr[(1_i32, 2_i32)];
                t16[1][3] = sgn * tr[(1_i32, 2_i32)];
                t16[2][0] = sgn * tr[(2_i32, 1_i32)];
                t16[3][1] = sgn * tr[(2_i32, 1_i32)];
            } else {
                t16[0][2] = sgn * tr[(2_i32, 1_i32)];
                t16[1][3] = sgn * tr[(2_i32, 1_i32)];
                t16[2][0] = sgn * tr[(1_i32, 2_i32)];
                t16[3][1] = sgn * tr[(1_i32, 2_i32)];
            }
            let mut btmp = [
                b[(1_i32, 1_i32)],
                b[(2_i32, 1_i32)],
                b[(1_i32, 2_i32)],
                b[(2_i32, 2_i32)],
            ];

            // Elimination with complete pivoting.
            let mut jpiv = [0usize; 3];
            for i in 0..3 {
                let mut xmax = zero;
                let mut ipsv = i;
                let mut jpsv = i;
                for (ip, row) in t16.iter().enumerate().skip(i) {
                    for (jp, &v) in row.iter().enumerate().skip(i) {
                        let m = v.abs();
                        if m >= xmax {
                            xmax = m;
                            ipsv = ip;
                            jpsv = jp;
                        }
                    }
                }
                if ipsv != i {
                    t16.swap(ipsv, i);
                    btmp.swap(i, ipsv);
                }
                if jpsv != i {
                    for row in &mut t16 {
                        row.swap(jpsv, i);
                    }
                }
                jpiv[i] = jpsv;
                if t16[i][i].abs() < smin {
                    info = 1;
                    t16[i][i] = smin;
                }
                for j in (i + 1)..4 {
                    t16[j][i] /= t16[i][i];
                    btmp[j] -= t16[j][i] * btmp[i];
                    for kk in (i + 1)..4 {
                        t16[j][kk] -= t16[j][i] * t16[i][kk];
                    }
                }
            }
            if t16[3][3].abs() < smin {
                info = 1;
                t16[3][3] = smin;
            }

            let mut scale = one;
            if (eight * smlnum) * btmp[0].abs() > t16[0][0].abs()
                || (eight * smlnum) * btmp[1].abs() > t16[1][1].abs()
                || (eight * smlnum) * btmp[2].abs() > t16[2][2].abs()
                || (eight * smlnum) * btmp[3].abs() > t16[3][3].abs()
            {
                let m = btmp[0]
                    .abs()
                    .max(btmp[1].abs())
                    .max(btmp[2].abs())
                    .max(btmp[3].abs());
                scale = (one / eight) / m;
                for v in &mut btmp {
                    *v *= scale;
                }
            }

            // Back substitution.
            let mut tmp4 = [zero; 4];
            for i in 0..4 {
                let k = 3 - i;
                let temp = one / t16[k][k];
                tmp4[k] = btmp[k] * temp;
                for j in (k + 1)..4 {
                    tmp4[k] -= (temp * t16[k][j]) * tmp4[j];
                }
            }
            // Undo the column pivoting, in reverse order.
            for i in 0..3 {
                let pos = 2 - i;
                if jpiv[pos] != pos {
                    tmp4.swap(pos, jpiv[pos]);
                }
            }

            x[(1_i32, 1_i32)] = tmp4[0];
            x[(2_i32, 1_i32)] = tmp4[1];
            x[(1_i32, 2_i32)] = tmp4[2];
            x[(2_i32, 2_i32)] = tmp4[3];
            let xnorm = (tmp4[0].abs() + tmp4[2].abs()).max(tmp4[1].abs() + tmp4[3].abs());
            (scale, xnorm, info)
        }
    }
}
