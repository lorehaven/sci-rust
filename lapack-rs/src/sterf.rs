//! Computes all eigenvalues of a symmetric tridiagonal matrix using the
//! Pal-Walker-Kahan variant of the QL or QR algorithm.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sterf` computes all eigenvalues of a symmetric tridiagonal matrix using
//! the Pal-Walker-Kahan variant of the QL or QR algorithm. Eigenvectors are
//! not computed; see [`crate::steqr`] for that.
//!
//! # Arguments
//! - `n`: The order of the matrix. `n >= 0`.
//! - `d`: `[in,out]` - dimension `n`. On entry the diagonal elements; on exit,
//!   if the result is `Ok(0)`, the eigenvalues in ascending order.
//! - `e`: `[in,out]` - dimension `n - 1`. On entry the subdiagonal elements;
//!   destroyed on exit.
//!
//! # Errors
//! Returns [`LapackError`] if `n < 0` (argument 1).
//!
//! # Returns
//! `Ok(0)` on success. `Ok(i)` with `i > 0` means the algorithm failed to
//! find all the eigenvalues in `30 * n` iterations; `i` off-diagonal elements
//! did not converge to zero.
//!
//! # Note
//! The reference's `GO TO` web is translated as an outer loop over unreduced
//! blocks containing, per block, a QL loop (when the block's trailing entry
//! is the larger in magnitude) or a QR loop. The `1` in `e`'s declared
//! dimension `n - 1` is respected: `e(n)` is never touched. This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lae2::lae2;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::lapy2::lapy2;
use crate::lascl::scale_range;
use crate::lasrt::{dlasrt, slasrt};
use crate::options::{Norm, SortOrder};

/// Real Single Precision implementation of `sterf`
///
/// # Errors
///
/// See the module docs.
pub fn ssterf(n: i32, d: &mut FortranArray<f32>, e: &mut FortranArray<f32>) -> Result<i32> {
    sterf(
        n,
        d,
        e,
        slamch(MachineParam::Eps),
        slamch(MachineParam::SafeMin),
        slanst,
        |n, d| {
            slasrt(SortOrder::Increasing, n, d).unwrap_or(());
        },
    )
}

/// Real Double Precision implementation of `sterf`
///
/// # Errors
///
/// See the module docs.
pub fn dsterf(n: i32, d: &mut FortranArray<f64>, e: &mut FortranArray<f64>) -> Result<i32> {
    sterf(
        n,
        d,
        e,
        dlamch(MachineParam::Eps),
        dlamch(MachineParam::SafeMin),
        dlanst,
        |n, d| {
            dlasrt(SortOrder::Increasing, n, d).unwrap_or(());
        },
    )
}

/// Fortran `SIGN( a, b )`: `|a|` with the sign bit of `b`.
pub(crate) fn sign<R: RealScalar>(a: R, b: R) -> R {
    if b.is_sign_negative() {
        -a.abs()
    } else {
        a.abs()
    }
}

/// A copy of `x( first .. first+len-1 )` as its own array (for routines that
/// the reference calls on `D( L )`).
pub(crate) fn range_copy<R: RealScalar>(
    x: &FortranArray<R>,
    first: i32,
    len: i32,
) -> FortranArray<R> {
    let (start, l) = (
        usize::try_from(first - 1).unwrap_or(0),
        usize::try_from(len.max(1)).unwrap_or(1),
    );
    let end = (start + l).min(x.get_data().len());
    let mut v = x.get_data()[start..end].to_vec();
    v.resize(l, R::zero());
    FortranArray::new(&v, &[l])
}

#[allow(
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::cognitive_complexity
)]
fn sterf<R: RealScalar>(
    n: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    eps: R,
    safmin: R,
    lanst: fn(Norm, i32, &FortranArray<R>, &FortranArray<R>) -> R,
    sort: fn(i32, &mut FortranArray<R>),
) -> Result<i32> {
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if n <= 1 {
        return Ok(0);
    }
    let zero = R::zero();
    let one = R::one();
    let two = one + one;
    let three = two + one;
    let maxit = 30;

    // Determine the unit roundoff for this environment.
    let eps2 = eps * eps;
    let safmax = one / safmin;
    let ssfmax = safmax.sqrt() / three;
    let ssfmin = safmin.sqrt() / eps2;
    let nmaxit = n * maxit;
    let mut sigma;
    let mut jtot = 0;

    // Determine where the matrix splits and choose QL or QR iteration for
    // each block, according to whether top or bottom diagonal element is
    // smaller.
    let mut l1 = 1;
    let mut info = 0;
    'blocks: loop {
        if l1 > n {
            // Order eigenvalues and eigenvectors.
            sort(n, d);
            return Ok(info);
        }
        if l1 > 1 {
            e[l1 - 1] = zero;
        }
        let mut m = n;
        for mm in l1..n {
            let (em, dm, dm1): (R, R, R) = (e[mm], d[mm], d[mm + 1]);
            if em.abs() <= (dm.abs().sqrt() * dm1.abs().sqrt()) * eps {
                e[mm] = zero;
                m = mm;
                break;
            }
        }
        let mut l = l1;
        let lsv = l;
        let mut lend = m;
        let lendsv = lend;
        l1 = m + 1;
        if lend == l {
            continue 'blocks;
        }

        // Scale submatrix in rows and columns L to LEND.
        let dl = range_copy(d, l, lend - l + 1);
        let el = range_copy(e, l, lend - l);
        let anorm = lanst(Norm::Max, lend - l + 1, &dl, &el);
        let mut iscale = 0;
        if anorm == zero {
            continue 'blocks;
        }
        if anorm > ssfmax {
            iscale = 1;
            scale_range(d, l, lend - l + 1, anorm, ssfmax, safmin);
            scale_range(e, l, lend - l, anorm, ssfmax, safmin);
        } else if anorm < ssfmin {
            iscale = 2;
            scale_range(d, l, lend - l + 1, anorm, ssfmin, safmin);
            scale_range(e, l, lend - l, anorm, ssfmin, safmin);
        }
        for i in l..lend {
            let ei: R = e[i];
            e[i] = ei * ei;
        }

        // Choose between QL and QR iteration.
        let (dle, dl0): (R, R) = (d[lend], d[l]);
        if dle.abs() < dl0.abs() {
            lend = lsv;
            l = lendsv;
        }

        if lend >= l {
            // QL iteration: look for small subdiagonal element.
            'ql: loop {
                let mut m = lend;
                if l != lend {
                    for mm in l..lend {
                        let (em, dm, dm1): (R, R, R) = (e[mm], d[mm], d[mm + 1]);
                        if em.abs() <= eps2 * (dm * dm1).abs() {
                            m = mm;
                            break;
                        }
                    }
                }
                if m < lend {
                    e[m] = zero;
                }
                let mut p: R = d[l];
                if m == l {
                    // Eigenvalue found.
                    d[l] = p;
                    l += 1;
                    if l <= lend {
                        continue 'ql;
                    }
                    break 'ql;
                }

                // If remaining matrix is 2 by 2, use DLAE2 to compute its
                // eigenvalues.
                if m == l + 1 {
                    let el: R = e[l];
                    let rte = el.sqrt();
                    let (dl, dl1): (R, R) = (d[l], d[l + 1]);
                    let (rt1, rt2) = lae2(dl, rte, dl1);
                    d[l] = rt1;
                    d[l + 1] = rt2;
                    e[l] = zero;
                    l += 2;
                    if l <= lend {
                        continue 'ql;
                    }
                    break 'ql;
                }
                if jtot == nmaxit {
                    break 'ql;
                }
                jtot += 1;

                // Form shift.
                let el: R = e[l];
                let rte = el.sqrt();
                let dl1: R = d[l + 1];
                sigma = (dl1 - p) / (two * rte);
                let mut r = lapy2(sigma, one);
                sigma = p - (rte / (sigma + sign(r, sigma)));
                let mut c = one;
                let mut s = zero;
                let dm: R = d[m];
                let mut gamma = dm - sigma;
                p = gamma * gamma;

                // Inner loop.
                for i in (l..m).rev() {
                    let bb: R = e[i];
                    r = p + bb;
                    if i != m - 1 {
                        e[i + 1] = s * r;
                    }
                    let oldc = c;
                    c = p / r;
                    s = bb / r;
                    let oldgam = gamma;
                    let alpha: R = d[i];
                    gamma = c * (alpha - sigma) - s * oldgam;
                    d[i + 1] = oldgam + (alpha - gamma);
                    p = if c == zero {
                        oldc * bb
                    } else {
                        (gamma * gamma) / c
                    };
                }
                e[l] = s * p;
                d[l] = sigma + gamma;
            }
        } else {
            // QR iteration: look for small superdiagonal element.
            'qr: loop {
                let mut m = lend;
                if l != lend {
                    for mm in ((lend + 1)..=l).rev() {
                        let (em1, dm, dm1): (R, R, R) = (e[mm - 1], d[mm], d[mm - 1]);
                        if em1.abs() <= eps2 * (dm * dm1).abs() {
                            m = mm;
                            break;
                        }
                    }
                }
                if m > lend {
                    e[m - 1] = zero;
                }
                let mut p: R = d[l];
                if m == l {
                    // Eigenvalue found.
                    d[l] = p;
                    l -= 1;
                    if l >= lend {
                        continue 'qr;
                    }
                    break 'qr;
                }

                // If remaining matrix is 2 by 2, use DLAE2 to compute its
                // eigenvalues.
                if m == l - 1 {
                    let el1: R = e[l - 1];
                    let rte = el1.sqrt();
                    let (dl, dl1): (R, R) = (d[l], d[l - 1]);
                    let (rt1, rt2) = lae2(dl, rte, dl1);
                    d[l] = rt1;
                    d[l - 1] = rt2;
                    e[l - 1] = zero;
                    l -= 2;
                    if l >= lend {
                        continue 'qr;
                    }
                    break 'qr;
                }
                if jtot == nmaxit {
                    break 'qr;
                }
                jtot += 1;

                // Form shift.
                let el1: R = e[l - 1];
                let rte = el1.sqrt();
                let dl1: R = d[l - 1];
                sigma = (dl1 - p) / (two * rte);
                let mut r = lapy2(sigma, one);
                sigma = p - (rte / (sigma + sign(r, sigma)));
                let mut c = one;
                let mut s = zero;
                let dm: R = d[m];
                let mut gamma = dm - sigma;
                p = gamma * gamma;

                // Inner loop.
                for i in m..l {
                    let bb: R = e[i];
                    r = p + bb;
                    if i != m {
                        e[i - 1] = s * r;
                    }
                    let oldc = c;
                    c = p / r;
                    s = bb / r;
                    let oldgam = gamma;
                    let alpha: R = d[i + 1];
                    gamma = c * (alpha - sigma) - s * oldgam;
                    d[i] = oldgam + (alpha - gamma);
                    p = if c == zero {
                        oldc * bb
                    } else {
                        (gamma * gamma) / c
                    };
                }
                e[l - 1] = s * p;
                d[l] = sigma + gamma;
            }
        }

        // Undo scaling if necessary.
        if iscale == 1 {
            scale_range(d, lsv, lendsv - lsv + 1, ssfmax, anorm, safmin);
        }
        if iscale == 2 {
            scale_range(d, lsv, lendsv - lsv + 1, ssfmin, anorm, safmin);
        }

        // Check for no convergence to an eigenvalue after a total of N*MAXIT
        // iterations.
        if jtot < nmaxit {
            continue 'blocks;
        }
        info = 0;
        for i in 1..n {
            let ei: R = e[i];
            if ei != zero {
                info += 1;
            }
        }
        return Ok(info);
    }
}
