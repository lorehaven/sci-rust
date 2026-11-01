//! Computes the singular value decomposition of a real bidiagonal matrix,
//! optionally applying the rotations to `VT`, `U` and `C`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `bdsqr` computes the singular values and, optionally, the right and/or
//! left singular vectors from the SVD of a real `n` by `n` (upper or lower)
//! bidiagonal matrix `B` using the implicit zero-shift QR algorithm:
//! `B = Q * S * Pᵀ`, where `S` is diagonal with the singular values, and `Q`
//! and `P` are orthogonal. The routine can also apply `Q` and `Pᵀ` to given
//! matrices: it computes `Pᵀ*VT`, `U*Q` and `Qᵀ*C`, which is how
//! `gebrd`-based SVD drivers use it to accumulate the full decomposition.
//!
//! A lower bidiagonal matrix is first rotated to upper bidiagonal form. If no
//! vectors are wanted (`ncvt = nru = ncc = 0`) the faster [`crate::lasq1`]
//! (dqds) is tried first, falling back to QR iteration if it does not
//! converge.
//!
//! # Arguments
//! - `uplo`: Whether `B` is upper or lower bidiagonal.
//! - `n`: The order of `B`.
//! - `ncvt`: The number of columns of `VT`.
//! - `nru`: The number of rows of `U`.
//! - `ncc`: The number of columns of `C`.
//! - `d`: `[in,out]` - dimension `n`. The diagonal of `B`; on exit (when the
//!   result is `Ok(0)`) the singular values in decreasing order.
//! - `e`: `[in,out]` - dimension `n - 1`. The off-diagonal of `B`; on exit it
//!   is zero if the result is `Ok(0)`, otherwise it holds the entries that
//!   did not converge.
//! - `vt`: `[in,out]` - `n` by `ncvt`; on exit `Pᵀ * VT`.
//! - `u`: `[in,out]` - `nru` by `n`; on exit `U * Q`.
//! - `c`: `[in,out]` - `n` by `ncc`; on exit `Qᵀ * C`.
//! - `work`: Workspace, dimension `4*n`.
//!
//! # Errors
//! Returns [`LapackError`] for `n < 0` (2), `ncvt < 0` (3), `nru < 0` (4),
//! `ncc < 0` (5), `ldvt` too small (9), `ldu < max(1, nru)` (11) or `ldc` too
//! small (13). The reference's `UPLO` check (1) cannot occur.
//!
//! # Returns
//! `Ok(0)` on success. `Ok(k)` with `k > 0` means the algorithm did not
//! converge: `k` off-diagonal elements of the intermediate bidiagonal form
//! did not reach zero (they are left in `e`). This is a numerical outcome,
//! so it travels in the `Ok` value.
//!
//! # Note
//! The complex forms (`cbdsqr`, `zbdsqr`) take complex `vt`, `u` and `c`
//! while `d`, `e` and the rotations stay real, exactly as in the reference.
//! The reference's `DROT`/`DSWAP`/`DSCAL` calls on a sub-row or sub-column
//! are written as plain loops here because the BLAS wrappers in this crate
//! take whole arrays rather than a pointer into the middle of one, and
//! `DLASR` on `VT(LL,1)`-style sub-blocks goes through [`crate::lasr`]'s
//! offset kernel. The `GO TO` structure of the main iteration is a single
//! labelled `loop` in which every `GO TO 60` is a `continue`. This function is
//! part of the LAPACK library.

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lartg::{dlartg, slartg};
use crate::las2::{dlas2, slas2};
use crate::lasq1::{dlasq1, slasq1};
use crate::lasr::lasr_at;
use crate::lasv2::{dlasv2, slasv2};
use crate::options::{Direct, Pivot, Side, Uplo};

type Lasq1Fn<R> =
    fn(i32, &mut FortranArray<R>, &mut FortranArray<R>, &mut FortranArray<R>) -> Result<i32>;

/// The precision-specific routines `bdsqr` calls.
struct Ops<R: RealScalar> {
    eps: R,
    unfl: R,
    lartg: fn(R, R, &mut R, &mut R, &mut R),
    las2: fn(R, R, R, &mut R, &mut R),
    lasv2: fn(R, R, R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R),
    lasq1: Lasq1Fn<R>,
}

impl<R: RealScalar> core::fmt::Debug for Ops<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Ops")
    }
}

macro_rules! bdsqr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $ops:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// This function validates its arguments.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            ncvt: i32,
            nru: i32,
            ncc: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            vt: &mut impl AsMatMut<$t>,
            ldvt: i32,
            u: &mut impl AsMatMut<$t>,
            ldu: i32,
            c: &mut impl AsMatMut<$t>,
            ldc: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            bdsqr(uplo, n, ncvt, nru, ncc, d, e, vt, ldvt, u, ldu, c, ldc, work, &$ops)
        }
    };
}

bdsqr_wrapper!(
    /// Real Single Precision implementation of bdsqr
    sbdsqr,
    f32,
    f32,
    Ops {
        eps: slamch(MachineParam::Eps),
        unfl: slamch(MachineParam::SafeMin),
        lartg: slartg_t,
        las2: slas2,
        lasv2: slasv2_t,
        lasq1: slasq1,
    }
);
bdsqr_wrapper!(
    /// Real Double Precision implementation of bdsqr
    dbdsqr,
    f64,
    f64,
    Ops {
        eps: dlamch(MachineParam::Eps),
        unfl: dlamch(MachineParam::SafeMin),
        lartg: dlartg_t,
        las2: dlas2,
        lasv2: dlasv2_t,
        lasq1: dlasq1,
    }
);
bdsqr_wrapper!(
    /// Complex Single Precision implementation of bdsqr
    cbdsqr,
    num_core::complex::Complex<f32>,
    f32,
    Ops {
        eps: slamch(MachineParam::Eps),
        unfl: slamch(MachineParam::SafeMin),
        lartg: slartg_t,
        las2: slas2,
        lasv2: slasv2_t,
        lasq1: slasq1,
    }
);
bdsqr_wrapper!(
    /// Complex Double Precision implementation of bdsqr
    zbdsqr,
    num_core::complex::Complex<f64>,
    f64,
    Ops {
        eps: dlamch(MachineParam::Eps),
        unfl: dlamch(MachineParam::SafeMin),
        lartg: dlartg_t,
        las2: dlas2,
        lasv2: dlasv2_t,
        lasq1: dlasq1,
    }
);

// Adapters so the fn-pointer fields have uniform signatures.
fn slartg_t(f: f32, g: f32, c: &mut f32, s: &mut f32, r: &mut f32) {
    slartg(f, g, c, s, r);
}
fn dlartg_t(f: f64, g: f64, c: &mut f64, s: &mut f64, r: &mut f64) {
    dlartg(f, g, c, s, r);
}
fn slasv2_t(
    f: f32,
    g: f32,
    h: f32,
    ssmin: &mut f32,
    ssmax: &mut f32,
    snr: &mut f32,
    csr: &mut f32,
    snl: &mut f32,
    csl: &mut f32,
) {
    slasv2(f, g, h, ssmin, ssmax, snr, csr, snl, csl);
}
fn dlasv2_t(
    f: f64,
    g: f64,
    h: f64,
    ssmin: &mut f64,
    ssmax: &mut f64,
    snr: &mut f64,
    csr: &mut f64,
    snl: &mut f64,
    csl: &mut f64,
) {
    dlasv2(f, g, h, ssmin, ssmax, snr, csr, snl, csl);
}

/// `DROT` on rows `r1`, `r2` of `a` over columns `1..=ncols`.
fn rot_rows<T, R>(a: &mut MatMut<'_, T>, ncols: i32, r1: i32, r2: i32, c: R, s: R)
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    // Mixed-mode `C*ZX(I) + S*ZY(I)` in the reference: the real operands are
    // promoted to complex, so this is a full complex multiply (which differs
    // from `scale_real` in the sign of zero results).
    let (c, s) = (T::from_real(c), T::from_real(s));
    for j in 1..=ncols {
        let (x, y) = (a[(r1, j)], a[(r2, j)]);
        a[(r1, j)] = c * x + s * y;
        a[(r2, j)] = c * y - s * x;
    }
}

/// `DROT` on columns `c1`, `c2` of `a` over rows `1..=nrows`.
fn rot_cols<T, R>(a: &mut MatMut<'_, T>, nrows: i32, c1: i32, c2: i32, c: R, s: R)
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (c, s) = (T::from_real(c), T::from_real(s));
    for i in 1..=nrows {
        let (x, y) = (a[(i, c1)], a[(i, c2)]);
        a[(i, c1)] = c * x + s * y;
        a[(i, c2)] = c * y - s * x;
    }
}

fn swap_rows<T: Number>(a: &mut MatMut<'_, T>, ncols: i32, r1: i32, r2: i32) {
    for j in 1..=ncols {
        let t = a[(r1, j)];
        a[(r1, j)] = a[(r2, j)];
        a[(r2, j)] = t;
    }
}

fn swap_cols<T: Number>(a: &mut MatMut<'_, T>, nrows: i32, c1: i32, c2: i32) {
    for i in 1..=nrows {
        let t = a[(i, c1)];
        a[(i, c1)] = a[(i, c2)];
        a[(i, c2)] = t;
    }
}

/// Fortran `SIGN(1, x)`, which honours the sign bit of a zero.
fn sign_one<R: RealScalar>(x: R) -> R {
    if x.is_sign_negative() {
        -R::one()
    } else {
        R::one()
    }
}

#[allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::similar_names
)]
fn bdsqr<T, R>(
    uplo: Uplo,
    n: i32,
    ncvt: i32,
    nru: i32,
    ncc: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    vt: &mut impl AsMatMut<T>,
    ldvt: i32,
    u: &mut impl AsMatMut<T>,
    ldu: i32,
    c: &mut impl AsMatMut<T>,
    ldc: i32,
    work: &mut FortranArray<R>,
    ops: &Ops<R>,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (vt, u, c) = (
        &mut vt.as_mat_mut(),
        &mut u.as_mat_mut(),
        &mut c.as_mat_mut(),
    );
    let zero = R::zero();
    let one = R::one();
    let cst = |x: f64| R::from(x).expect("constant fits every Float");
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));

    if n < 0 {
        return bad(2, "N must be non-negative");
    } else if ncvt < 0 {
        return bad(3, "NCVT must be non-negative");
    } else if nru < 0 {
        return bad(4, "NRU must be non-negative");
    } else if ncc < 0 {
        return bad(5, "NCC must be non-negative");
    } else if (ncvt == 0 && ldvt < 1) || (ncvt > 0 && ldvt < 1.max(n)) {
        return bad(9, "LDVT too small");
    } else if ldu < 1.max(nru) {
        return bad(11, "LDU must be at least max(1, NRU)");
    } else if (ncc == 0 && ldc < 1) || (ncc > 0 && ldc < 1.max(n)) {
        return bad(13, "LDC too small");
    }

    if n == 0 {
        return Ok(0);
    }

    let lower = uplo == Uplo::Lower;
    let nm1 = n - 1;
    let nm12 = nm1 + nm1;
    let nm13 = nm12 + nm1;

    if n > 1 {
        let rotate = ncvt > 0 || nru > 0 || ncc > 0;

        // If no singular vectors desired, use qd algorithm.
        if !rotate {
            // The reference's DLASQ1 may write E(N) on its failure path, so
            // give it room for it.
            let mut e_tmp: Vec<R> = (1..n).map(|i| e[i]).collect();
            e_tmp.push(zero);
            let mut e_arr = FortranArray::new(&e_tmp, &[n.unsigned_abs() as usize]);
            let info = (ops.lasq1)(n, d, &mut e_arr, work)?;
            for i in 1..n {
                e[i] = e_arr[i];
            }
            if info == 0 {
                return Ok(0);
            }
        }

        let eps = ops.eps;
        let unfl = ops.unfl;
        let mut idir = 0;

        // If matrix lower bidiagonal, rotate to be upper bidiagonal by
        // applying Givens rotations on the left.
        if lower {
            for i in 1..n {
                let (mut cs, mut sn, mut r) = (zero, zero, zero);
                (ops.lartg)(d[i], e[i], &mut cs, &mut sn, &mut r);
                d[i] = r;
                e[i] = sn * d[i + 1];
                d[i + 1] = cs * d[i + 1];
                work[i] = cs;
                work[nm1 + i] = sn;
            }
            // Update singular vectors if desired.
            if nru > 0 {
                let w = &*work;
                lasr_at(
                    Side::Right,
                    Pivot::Variable,
                    Direct::Forward,
                    nru,
                    n,
                    |k| w[k],
                    |k| w[nm1 + k],
                    u,
                    1,
                    1,
                );
            }
            if ncc > 0 {
                let w = &*work;
                lasr_at(
                    Side::Left,
                    Pivot::Variable,
                    Direct::Forward,
                    n,
                    ncc,
                    |k| w[k],
                    |k| w[nm1 + k],
                    c,
                    1,
                    1,
                );
            }
        }

        // Compute singular values to relative accuracy TOL (by setting TOL
        // to be negative, algorithm will compute singular values to
        // absolute accuracy ABS(TOL)*norm(input matrix)).
        let tolmul = cst(10.0).max(cst(100.0).min(eps.powf(cst(-0.125))));
        let tol = tolmul * eps;
        let nr = cst(f64::from(n));

        // Compute approximate maximum, minimum singular values.
        let mut smax = zero;
        for i in 1..=n {
            let di: R = d[i];
            smax = smax.max(di.abs());
        }
        for i in 1..n {
            let ei: R = e[i];
            smax = smax.max(ei.abs());
        }
        let mut smin = zero;
        let thresh = if tol >= zero {
            // Relative accuracy desired.
            let d1: R = d[1];
            let mut sminoa = d1.abs();
            if sminoa != zero {
                let mut mu = sminoa;
                for i in 2..=n {
                    let (di, ei): (R, R) = (d[i], e[i - 1]);
                    mu = di.abs() * (mu / (mu + ei.abs()));
                    sminoa = sminoa.min(mu);
                    if sminoa == zero {
                        break;
                    }
                }
            }
            sminoa /= nr.sqrt();
            (tol * sminoa).max(cst(6.0) * (nr * (nr * unfl)))
        } else {
            // Absolute accuracy desired.
            (tol.abs() * smax).max(cst(6.0) * (nr * (nr * unfl)))
        };

        // Prepare for main iteration loop for the singular values (MAXIT is
        // the maximum number of passes through the inner loop permitted
        // before nonconvergence signalled).
        let maxitdivn = 6 * n;
        let mut iterdivn = 0;
        let mut iter: i32 = -1;
        let mut oldll = -1;
        let mut oldm = -1;
        // M points to last element of unconverged part of matrix.
        let mut m = n;

        // Begin main iteration loop.
        'main: loop {
            // Check for convergence or exceeding iteration count.
            if m <= 1 {
                break 'main;
            }
            if iter >= n {
                iter -= n;
                iterdivn += 1;
                if iterdivn >= maxitdivn {
                    // Maximum number of iterations exceeded: failure.
                    let mut info = 0;
                    for i in 1..n {
                        let ei: R = e[i];
                        if ei != zero {
                            info += 1;
                        }
                    }
                    return Ok(info);
                }
            }

            // Find diagonal block of matrix to work on.
            let dm: R = d[m];
            if tol < zero && dm.abs() <= thresh {
                d[m] = zero;
            }
            let dm: R = d[m];
            smax = dm.abs();
            let mut ll = 0;
            let mut split = false;
            for lll in 1..m {
                ll = m - lll;
                let (dl, el): (R, R) = (d[ll], e[ll]);
                let abss = dl.abs();
                let abse = el.abs();
                if tol < zero && abss <= thresh {
                    d[ll] = zero;
                }
                if abse <= thresh {
                    split = true;
                    break;
                }
                smax = smax.max(abss).max(abse);
            }
            if split {
                e[ll] = zero;
                // Matrix splits since E(LL) = 0.
                if ll == m - 1 {
                    // Convergence of bottom singular value, return to top.
                    m -= 1;
                    continue 'main;
                }
            } else {
                ll = 0;
            }
            ll += 1;
            // E(LL) through E(M-1) are nonzero, E(LL-1) is zero.

            if ll == m - 1 {
                // 2 by 2 block, handle separately.
                let (mut sigmn, mut sigmx) = (zero, zero);
                let (mut sinr, mut cosr, mut sinl, mut cosl) = (zero, zero, zero, zero);
                (ops.lasv2)(
                    d[m - 1],
                    e[m - 1],
                    d[m],
                    &mut sigmn,
                    &mut sigmx,
                    &mut sinr,
                    &mut cosr,
                    &mut sinl,
                    &mut cosl,
                );
                d[m - 1] = sigmx;
                e[m - 1] = zero;
                d[m] = sigmn;

                // Compute singular vectors, if desired.
                if ncvt > 0 {
                    rot_rows(vt, ncvt, m - 1, m, cosr, sinr);
                }
                if nru > 0 {
                    rot_cols(u, nru, m - 1, m, cosl, sinl);
                }
                if ncc > 0 {
                    rot_rows(c, ncc, m - 1, m, cosl, sinl);
                }
                m -= 2;
                continue 'main;
            }

            // If working on new submatrix, choose shift direction (from
            // larger end diagonal element towards smaller).
            if ll > oldm || m < oldll {
                let (dl, dm): (R, R) = (d[ll], d[m]);
                idir = if dl.abs() >= dm.abs() {
                    // Chase bulge from top (big end) to bottom (small end).
                    1
                } else {
                    // Chase bulge from bottom (big end) to top (small end).
                    2
                };
            }

            // Apply convergence tests.
            if idir == 1 {
                // Run convergence test in forward direction. First apply
                // standard test to bottom of matrix.
                let (em, dm): (R, R) = (e[m - 1], d[m]);
                if em.abs() <= tol.abs() * dm.abs() || (tol < zero && em.abs() <= thresh) {
                    e[m - 1] = zero;
                    continue 'main;
                }
                if tol >= zero {
                    // If relative accuracy desired, apply convergence
                    // criterion forward.
                    let dl: R = d[ll];
                    let mut mu = dl.abs();
                    smin = mu;
                    for lll in ll..m {
                        let el: R = e[lll];
                        if el.abs() <= tol * mu {
                            e[lll] = zero;
                            continue 'main;
                        }
                        let dn: R = d[lll + 1];
                        mu = dn.abs() * (mu / (mu + el.abs()));
                        smin = smin.min(mu);
                    }
                }
            } else {
                // Run convergence test in backward direction. First apply
                // standard test to top of matrix.
                let (el, dl): (R, R) = (e[ll], d[ll]);
                if el.abs() <= tol.abs() * dl.abs() || (tol < zero && el.abs() <= thresh) {
                    e[ll] = zero;
                    continue 'main;
                }
                if tol >= zero {
                    // If relative accuracy desired, apply convergence
                    // criterion backward.
                    let dm: R = d[m];
                    let mut mu = dm.abs();
                    smin = mu;
                    for lll in (ll..m).rev() {
                        let el: R = e[lll];
                        if el.abs() <= tol * mu {
                            e[lll] = zero;
                            continue 'main;
                        }
                        let dd: R = d[lll];
                        mu = dd.abs() * (mu / (mu + el.abs()));
                        smin = smin.min(mu);
                    }
                }
            }
            oldll = ll;
            oldm = m;

            // Compute shift. First, test if shifting would ruin relative
            // accuracy, and if so set the shift to zero.
            let mut shift;
            if tol >= zero && nr * tol * (smin / smax) <= eps.gmax(cst(0.01) * tol) {
                // Use a zero shift to avoid loss of relative accuracy.
                shift = zero;
            } else {
                // Compute the shift from 2-by-2 block at end of matrix.
                let sll;
                let mut r = zero;
                shift = zero;
                if idir == 1 {
                    let dl: R = d[ll];
                    sll = dl.abs();
                    (ops.las2)(d[m - 1], e[m - 1], d[m], &mut shift, &mut r);
                } else {
                    let dm: R = d[m];
                    sll = dm.abs();
                    (ops.las2)(d[ll], e[ll], d[ll + 1], &mut shift, &mut r);
                }
                // Test if shift negligible, and if so set to zero.
                if sll > zero && (shift / sll) * (shift / sll) < eps {
                    shift = zero;
                }
            }

            // Increment iteration count.
            iter = iter + m - ll;

            // If SHIFT = 0, do simplified QR iteration.
            if shift == zero {
                let mut cs = one;
                let mut oldcs = one;
                let mut oldsn = zero;
                let (mut sn, mut r) = (zero, zero);
                if idir == 1 {
                    // Chase bulge from top to bottom. Save cosines and sines
                    // for later singular vector updates.
                    for i in ll..m {
                        let (di, ei): (R, R) = (d[i], e[i]);
                        (ops.lartg)(di * cs, ei, &mut cs, &mut sn, &mut r);
                        if i > ll {
                            e[i - 1] = oldsn * r;
                        }
                        let dn: R = d[i + 1];
                        let mut di_new = zero;
                        (ops.lartg)(oldcs * r, dn * sn, &mut oldcs, &mut oldsn, &mut di_new);
                        d[i] = di_new;
                        work[i - ll + 1] = cs;
                        work[i - ll + 1 + nm1] = sn;
                        work[i - ll + 1 + nm12] = oldcs;
                        work[i - ll + 1 + nm13] = oldsn;
                    }
                    let dm: R = d[m];
                    let h = dm * cs;
                    d[m] = h * oldcs;
                    e[m - 1] = h * oldsn;

                    // Update singular vectors.
                    let w = &*work;
                    if ncvt > 0 {
                        lasr_at(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            m - ll + 1,
                            ncvt,
                            |k| w[k],
                            |k| w[nm1 + k],
                            vt,
                            ll,
                            1,
                        );
                    }
                    if nru > 0 {
                        lasr_at(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            nru,
                            m - ll + 1,
                            |k| w[nm12 + k],
                            |k| w[nm13 + k],
                            u,
                            1,
                            ll,
                        );
                    }
                    if ncc > 0 {
                        lasr_at(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Forward,
                            m - ll + 1,
                            ncc,
                            |k| w[nm12 + k],
                            |k| w[nm13 + k],
                            c,
                            ll,
                            1,
                        );
                    }

                    // Test convergence.
                    let em: R = e[m - 1];
                    if em.abs() <= thresh {
                        e[m - 1] = zero;
                    }
                } else {
                    // Chase bulge from bottom to top. Save cosines and sines
                    // for later singular vector updates.
                    for i in ((ll + 1)..=m).rev() {
                        let (di, ei): (R, R) = (d[i], e[i - 1]);
                        (ops.lartg)(di * cs, ei, &mut cs, &mut sn, &mut r);
                        if i < m {
                            e[i] = oldsn * r;
                        }
                        let dp: R = d[i - 1];
                        let mut di_new = zero;
                        (ops.lartg)(oldcs * r, dp * sn, &mut oldcs, &mut oldsn, &mut di_new);
                        d[i] = di_new;
                        work[i - ll] = cs;
                        work[i - ll + nm1] = -sn;
                        work[i - ll + nm12] = oldcs;
                        work[i - ll + nm13] = -oldsn;
                    }
                    let dl: R = d[ll];
                    let h = dl * cs;
                    d[ll] = h * oldcs;
                    e[ll] = h * oldsn;

                    // Update singular vectors.
                    let w = &*work;
                    if ncvt > 0 {
                        lasr_at(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Backward,
                            m - ll + 1,
                            ncvt,
                            |k| w[nm12 + k],
                            |k| w[nm13 + k],
                            vt,
                            ll,
                            1,
                        );
                    }
                    if nru > 0 {
                        lasr_at(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Backward,
                            nru,
                            m - ll + 1,
                            |k| w[k],
                            |k| w[nm1 + k],
                            u,
                            1,
                            ll,
                        );
                    }
                    if ncc > 0 {
                        lasr_at(
                            Side::Left,
                            Pivot::Variable,
                            Direct::Backward,
                            m - ll + 1,
                            ncc,
                            |k| w[k],
                            |k| w[nm1 + k],
                            c,
                            ll,
                            1,
                        );
                    }

                    // Test convergence.
                    let el: R = e[ll];
                    if el.abs() <= thresh {
                        e[ll] = zero;
                    }
                }
            } else if idir == 1 {
                // Nonzero shift: chase bulge from top to bottom.
                let dl: R = d[ll];
                let mut f = (dl.abs() - shift) * (sign_one(dl) + shift / dl);
                let mut g: R = e[ll];
                let (mut cosr, mut sinr, mut cosl, mut sinl, mut r) =
                    (zero, zero, zero, zero, zero);
                for i in ll..m {
                    (ops.lartg)(f, g, &mut cosr, &mut sinr, &mut r);
                    if i > ll {
                        e[i - 1] = r;
                    }
                    let (di, ei, dn): (R, R, R) = (d[i], e[i], d[i + 1]);
                    f = cosr * di + sinr * ei;
                    e[i] = cosr * ei - sinr * di;
                    g = sinr * dn;
                    d[i + 1] = cosr * dn;
                    (ops.lartg)(f, g, &mut cosl, &mut sinl, &mut r);
                    d[i] = r;
                    let (ei, dn): (R, R) = (e[i], d[i + 1]);
                    f = cosl * ei + sinl * dn;
                    d[i + 1] = cosl * dn - sinl * ei;
                    if i < m - 1 {
                        let en: R = e[i + 1];
                        g = sinl * en;
                        e[i + 1] = cosl * en;
                    }
                    work[i - ll + 1] = cosr;
                    work[i - ll + 1 + nm1] = sinr;
                    work[i - ll + 1 + nm12] = cosl;
                    work[i - ll + 1 + nm13] = sinl;
                }
                e[m - 1] = f;

                // Update singular vectors.
                let w = &*work;
                if ncvt > 0 {
                    lasr_at(
                        Side::Left,
                        Pivot::Variable,
                        Direct::Forward,
                        m - ll + 1,
                        ncvt,
                        |k| w[k],
                        |k| w[nm1 + k],
                        vt,
                        ll,
                        1,
                    );
                }
                if nru > 0 {
                    lasr_at(
                        Side::Right,
                        Pivot::Variable,
                        Direct::Forward,
                        nru,
                        m - ll + 1,
                        |k| w[nm12 + k],
                        |k| w[nm13 + k],
                        u,
                        1,
                        ll,
                    );
                }
                if ncc > 0 {
                    lasr_at(
                        Side::Left,
                        Pivot::Variable,
                        Direct::Forward,
                        m - ll + 1,
                        ncc,
                        |k| w[nm12 + k],
                        |k| w[nm13 + k],
                        c,
                        ll,
                        1,
                    );
                }

                // Test convergence.
                let em: R = e[m - 1];
                if em.abs() <= thresh {
                    e[m - 1] = zero;
                }
            } else {
                // Nonzero shift: chase bulge from bottom to top.
                let dm: R = d[m];
                let mut f = (dm.abs() - shift) * (sign_one(dm) + shift / dm);
                let mut g: R = e[m - 1];
                let (mut cosr, mut sinr, mut cosl, mut sinl, mut r) =
                    (zero, zero, zero, zero, zero);
                for i in ((ll + 1)..=m).rev() {
                    (ops.lartg)(f, g, &mut cosr, &mut sinr, &mut r);
                    if i < m {
                        e[i] = r;
                    }
                    let (di, ep, dp): (R, R, R) = (d[i], e[i - 1], d[i - 1]);
                    f = cosr * di + sinr * ep;
                    e[i - 1] = cosr * ep - sinr * di;
                    g = sinr * dp;
                    d[i - 1] = cosr * dp;
                    (ops.lartg)(f, g, &mut cosl, &mut sinl, &mut r);
                    d[i] = r;
                    let (ep, dp): (R, R) = (e[i - 1], d[i - 1]);
                    f = cosl * ep + sinl * dp;
                    d[i - 1] = cosl * dp - sinl * ep;
                    if i > ll + 1 {
                        let epp: R = e[i - 2];
                        g = sinl * epp;
                        e[i - 2] = cosl * epp;
                    }
                    work[i - ll] = cosr;
                    work[i - ll + nm1] = -sinr;
                    work[i - ll + nm12] = cosl;
                    work[i - ll + nm13] = -sinl;
                }
                e[ll] = f;

                // Test convergence.
                let el: R = e[ll];
                if el.abs() <= thresh {
                    e[ll] = zero;
                }

                // Update singular vectors if desired.
                let w = &*work;
                if ncvt > 0 {
                    lasr_at(
                        Side::Left,
                        Pivot::Variable,
                        Direct::Backward,
                        m - ll + 1,
                        ncvt,
                        |k| w[nm12 + k],
                        |k| w[nm13 + k],
                        vt,
                        ll,
                        1,
                    );
                }
                if nru > 0 {
                    lasr_at(
                        Side::Right,
                        Pivot::Variable,
                        Direct::Backward,
                        nru,
                        m - ll + 1,
                        |k| w[k],
                        |k| w[nm1 + k],
                        u,
                        1,
                        ll,
                    );
                }
                if ncc > 0 {
                    lasr_at(
                        Side::Left,
                        Pivot::Variable,
                        Direct::Backward,
                        m - ll + 1,
                        ncc,
                        |k| w[k],
                        |k| w[nm1 + k],
                        c,
                        ll,
                        1,
                    );
                }
            }
            // QR iteration finished, go back and check convergence.
        }
    }

    // All singular values converged, so make them positive.
    for i in 1..=n {
        let di: R = d[i];
        if di == zero {
            // Avoid -ZERO.
            d[i] = zero;
        }
        if di < zero {
            d[i] = -di;
            // Change sign of singular vectors, if desired.
            if ncvt > 0 {
                // `ZDSCAL` scales both components by the real factor
                // explicitly (`DCMPLX(DA*DBLE(ZX), DA*DIMAG(ZX))`).
                for j in 1..=ncvt {
                    let x: T = vt[(i, j)];
                    vt[(i, j)] = x.scale_real(-one);
                }
            }
        }
    }

    // Sort the singular values into decreasing order (insertion sort on
    // singular values, but only one transposition per singular vector).
    for i in 1..n {
        // Scan for smallest D(I).
        let mut isub = 1;
        let mut smin: R = d[1];
        for j in 2..=(n + 1 - i) {
            let dj: R = d[j];
            if dj <= smin {
                isub = j;
                smin = dj;
            }
        }
        if isub != n + 1 - i {
            // Swap singular values and vectors.
            let last: R = d[n + 1 - i];
            d[isub] = last;
            d[n + 1 - i] = smin;
            if ncvt > 0 {
                swap_rows(vt, ncvt, isub, n + 1 - i);
            }
            if nru > 0 {
                swap_cols(u, nru, isub, n + 1 - i);
            }
            if ncc > 0 {
                swap_rows(c, ncc, isub, n + 1 - i);
            }
        }
    }
    Ok(0)
}

/// [`sbdsqr`] on views, for callers that hold the factors as blocks of larger arrays.
pub(crate) fn sbdsqr_m(
    uplo: Uplo,
    n: i32,
    ncvt: i32,
    nru: i32,
    ncc: i32,
    d: &mut FortranArray<f32>,
    e: &mut FortranArray<f32>,
    vt: &mut MatMut<'_, f32>,
    ldvt: i32,
    u: &mut MatMut<'_, f32>,
    ldu: i32,
    c: &mut MatMut<'_, f32>,
    ldc: i32,
    work: &mut FortranArray<f32>,
) -> Result<i32> {
    sbdsqr(
        uplo, n, ncvt, nru, ncc, d, e, vt, ldvt, u, ldu, c, ldc, work,
    )
}

/// [`dbdsqr`] on views.
pub(crate) fn dbdsqr_m(
    uplo: Uplo,
    n: i32,
    ncvt: i32,
    nru: i32,
    ncc: i32,
    d: &mut FortranArray<f64>,
    e: &mut FortranArray<f64>,
    vt: &mut MatMut<'_, f64>,
    ldvt: i32,
    u: &mut MatMut<'_, f64>,
    ldu: i32,
    c: &mut MatMut<'_, f64>,
    ldc: i32,
    work: &mut FortranArray<f64>,
) -> Result<i32> {
    dbdsqr(
        uplo, n, ncvt, nru, ncc, d, e, vt, ldvt, u, ldu, c, ldc, work,
    )
}
