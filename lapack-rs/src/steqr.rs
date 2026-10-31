//! Computes all eigenvalues and, optionally, eigenvectors of a symmetric
//! tridiagonal matrix using the implicit QL or QR method.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `steqr` computes all eigenvalues and, optionally, eigenvectors of a
//! symmetric tridiagonal matrix using the implicit QL or QR method. The
//! eigenvectors of a full or band symmetric matrix can also be found if
//! `sytrd`, `sptrd` or `sbtrd` has been used to reduce this matrix to
//! tridiagonal form.
//!
//! The real forms are `ssteqr`/`dsteqr`; the complex forms `csteqr`/`zsteqr`
//! operate on a complex `Z` while `d` and `e` stay real.
//!
//! # Arguments
//! - `compz`: [`Compz::NoVectors`] computes eigenvalues only;
//!   [`Compz::Update`] also computes the eigenvectors of the original matrix
//!   (`z` must contain the orthogonal matrix used to reduce it to
//!   tridiagonal form); [`Compz::Identity`] computes the eigenvectors of the
//!   tridiagonal matrix (`z` is initialised to the identity).
//! - `n`: The order of the matrix. `n >= 0`.
//! - `d`: `[in,out]` - dimension `n`. On entry the diagonal; on exit, if the
//!   result is `Ok(0)`, the eigenvalues in ascending order.
//! - `e`: `[in,out]` - dimension `n - 1`; destroyed on exit.
//! - `z`: `[in,out]` - `n` by `n`, referenced unless `compz` is
//!   [`Compz::NoVectors`].
//! - `ldz`: Leading dimension of `Z`: `>= 1`, and `>= max(1, n)` if vectors
//!   are wanted.
//! - `work`: Workspace, dimension `max(1, 2*n - 2)` (unused for
//!   [`Compz::NoVectors`]).
//!
//! # Errors
//! Returns [`LapackError`] for `n < 0` (argument 2) or `ldz` too small (6).
//! The `compz` check (1) cannot occur.
//!
//! # Returns
//! `Ok(0)` on success; `Ok(i)` with `i > 0` if the algorithm failed to find
//! all eigenvalues within `30 * n` iterations (`i` off-diagonal elements did
//! not converge to zero).
//!
//! # Note
//! The `GO TO` structure is translated as in [`crate::sterf`]. The block's
//! scaling decision uses the max-norm for real data but the infinity-norm for
//! complex data, as the reference does. Rotations are
//! accumulated into `Z` through the offset kernel of [`crate::lasr`]. This
//! function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lae2::lae2;
use crate::laev2::laev2;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanst::{dlanst, slanst};
use crate::lapy2::lapy2;
use crate::lartg::lartg;
use crate::lascl::scale_range;
use crate::lasr::lasr_at;
use crate::lasrt::{dlasrt, slasrt};
use crate::options::{Compz, Direct, Norm, Pivot, Side, SortOrder};
use crate::sterf::{range_copy, sign};

macro_rules! steqr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $norm:expr, $eps:expr, $safmin:expr, $lanst:ident, $lasrt:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            compz: Compz,
            n: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            steqr(compz, n, d, e, z, ldz, work, $norm, $eps, $safmin, $lanst, |n, d| {
                $lasrt(SortOrder::Increasing, n, d).unwrap_or(());
            })
        }
    };
}

steqr_wrapper!(
    /// Real Single Precision implementation of `steqr`
    ssteqr,
    f32,
    f32,
    Norm::Max,
    slamch(MachineParam::Eps),
    slamch(MachineParam::SafeMin),
    slanst,
    slasrt
);
steqr_wrapper!(
    /// Real Double Precision implementation of `steqr`
    dsteqr,
    f64,
    f64,
    Norm::Max,
    dlamch(MachineParam::Eps),
    dlamch(MachineParam::SafeMin),
    dlanst,
    dlasrt
);
steqr_wrapper!(
    /// Complex Single Precision implementation of `steqr`
    csteqr,
    num_core::complex::Complex<f32>,
    f32,
    Norm::Inf,
    slamch(MachineParam::Eps),
    slamch(MachineParam::SafeMin),
    slanst,
    slasrt
);
steqr_wrapper!(
    /// Complex Double Precision implementation of `steqr`
    zsteqr,
    num_core::complex::Complex<f64>,
    f64,
    Norm::Inf,
    dlamch(MachineParam::Eps),
    dlamch(MachineParam::SafeMin),
    dlanst,
    dlasrt
);

#[allow(
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::cognitive_complexity,
    clippy::too_many_arguments
)]
fn steqr<T: Scalar<Real = R> + Number, R: RealScalar>(
    compz: Compz,
    n: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    z: &mut FortranArray<T>,
    ldz: i32,
    work: &mut FortranArray<R>,
    anorm_kind: Norm,
    eps: R,
    safmin: R,
    lanst: fn(Norm, i32, &FortranArray<R>, &FortranArray<R>) -> R,
    sort: fn(i32, &mut FortranArray<R>),
) -> Result<i32> {
    let icompz = match compz {
        Compz::NoVectors => 0,
        Compz::Update => 1,
        Compz::Identity => 2,
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if ldz < 1 || (icompz > 0 && ldz < 1.max(n)) {
        return Err(LapackError::invalid_argument(6, "LDZ too small"));
    }

    // Quick return if possible.
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        if icompz == 2 {
            z[(1, 1)] = T::one();
        }
        return Ok(0);
    }

    let zero = R::zero();
    let one = R::one();
    let two = one + one;
    let three = two + one;
    let maxit = 30;

    // Determine the unit roundoff and over/underflow thresholds.
    let eps2 = eps * eps;
    let safmax = one / safmin;
    let ssfmax = safmax.sqrt() / three;
    let ssfmin = safmin.sqrt() / eps2;

    // Compute the eigenvalues and eigenvectors of the tridiagonal matrix.
    if icompz == 2 {
        for j in 1..=n {
            for i in 1..=n {
                z[(i, j)] = if i == j { T::one() } else { T::zero() };
            }
        }
    }
    let nmaxit = n * maxit;
    let mut jtot = 0;

    // Determine where the matrix splits and choose QL or QR iteration for
    // each block, according to whether top or bottom diagonal element is
    // smaller.
    let mut l1 = 1;
    let nm1 = n - 1;
    let mut info = 0;
    'blocks: loop {
        if l1 > n {
            // Order eigenvalues and eigenvectors.
            if icompz == 0 {
                // Use Quick Sort.
                sort(n, d);
            } else {
                // Use Selection Sort to minimize swaps of eigenvectors.
                for ii in 2..=n {
                    let i = ii - 1;
                    let mut k = i;
                    let mut p: R = d[i];
                    for j in ii..=n {
                        let dj: R = d[j];
                        if dj < p {
                            k = j;
                            p = dj;
                        }
                    }
                    if k != i {
                        let di: R = d[i];
                        d[k] = di;
                        d[i] = p;
                        for r in 1..=n {
                            let t = z[(r, i)];
                            z[(r, i)] = z[(r, k)];
                            z[(r, k)] = t;
                        }
                    }
                }
            }
            return Ok(info);
        }
        if l1 > 1 {
            e[l1 - 1] = zero;
        }
        let mut m = n;
        if l1 <= nm1 {
            for mm in l1..=nm1 {
                let em: R = e[mm];
                let tst = em.abs();
                if tst == zero {
                    m = mm;
                    break;
                }
                let (dm, dm1): (R, R) = (d[mm], d[mm + 1]);
                if tst <= (dm.abs().sqrt() * dm1.abs().sqrt()) * eps {
                    e[mm] = zero;
                    m = mm;
                    break;
                }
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
        let anorm = lanst(anorm_kind, lend - l + 1, &dl, &el);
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

        // Choose between QL and QR iteration.
        let (dle, dl0): (R, R) = (d[lend], d[l]);
        if dle.abs() < dl0.abs() {
            lend = lsv;
            l = lendsv;
        }

        if lend > l {
            // QL iteration: look for small subdiagonal element.
            'ql: loop {
                let mut m = lend;
                if l != lend {
                    for mm in l..lend {
                        let em: R = e[mm];
                        let tst = em.abs() * em.abs();
                        let (dm, dm1): (R, R) = (d[mm], d[mm + 1]);
                        if tst <= (eps2 * dm.abs()) * dm1.abs() + safmin {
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

                // If remaining matrix is 2-by-2, use DLAE2 or SLAEV2 to
                // compute its eigensystem.
                if m == l + 1 {
                    let (dl, el, dl1): (R, R, R) = (d[l], e[l], d[l + 1]);
                    let (rt1, rt2);
                    if icompz > 0 {
                        let (a, b, c, s) = laev2(dl, el, dl1);
                        rt1 = a;
                        rt2 = b;
                        work[l] = c;
                        work[n - 1 + l] = s;
                        let w = &*work;
                        lasr_at(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Backward,
                            n,
                            2,
                            |k| w[l + k - 1],
                            |k| w[n - 1 + l + k - 1],
                            z,
                            1,
                            l,
                        );
                    } else {
                        let (a, b) = lae2(dl, el, dl1);
                        rt1 = a;
                        rt2 = b;
                    }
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
                let (el, dl1, dm): (R, R, R) = (e[l], d[l + 1], d[m]);
                let mut g = (dl1 - p) / (two * el);
                let mut r = lapy2(g, one);
                g = dm - p + (el / (g + sign(r, g)));
                let mut s = one;
                let mut c = one;
                p = zero;

                // Inner loop.
                let mm1 = m - 1;
                for i in (l..=mm1).rev() {
                    let ei: R = e[i];
                    let f = s * ei;
                    let b = c * ei;
                    let (mut cc, mut ss, mut rr) = (zero, zero, zero);
                    lartg(g, f, &mut cc, &mut ss, &mut rr);
                    c = cc;
                    s = ss;
                    r = rr;
                    if i != m - 1 {
                        e[i + 1] = r;
                    }
                    let di1: R = d[i + 1];
                    g = di1 - p;
                    let di: R = d[i];
                    r = (di - g) * s + two * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;

                    // If eigenvectors are desired, then save rotations.
                    if icompz > 0 {
                        work[i] = c;
                        work[n - 1 + i] = -s;
                    }
                }

                // If eigenvectors are desired, then apply saved rotations.
                if icompz > 0 {
                    let mm = m - l + 1;
                    let w = &*work;
                    lasr_at(
                        Side::Right,
                        Pivot::Variable,
                        Direct::Backward,
                        n,
                        mm,
                        |k| w[l + k - 1],
                        |k| w[n - 1 + l + k - 1],
                        z,
                        1,
                        l,
                    );
                }
                let dl: R = d[l];
                d[l] = dl - p;
                e[l] = g;
            }
        } else {
            // QR iteration: look for small superdiagonal element.
            'qr: loop {
                let mut m = lend;
                if l != lend {
                    let lendp1 = lend + 1;
                    for mm in (lendp1..=l).rev() {
                        let em1: R = e[mm - 1];
                        let tst = em1.abs() * em1.abs();
                        let (dm, dm1): (R, R) = (d[mm], d[mm - 1]);
                        if tst <= (eps2 * dm.abs()) * dm1.abs() + safmin {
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

                // If remaining matrix is 2-by-2, use DLAE2 or SLAEV2 to
                // compute its eigensystem.
                if m == l - 1 {
                    let (dl1, el1, dl): (R, R, R) = (d[l - 1], e[l - 1], d[l]);
                    let (rt1, rt2);
                    if icompz > 0 {
                        let (a, b, c, s) = laev2(dl1, el1, dl);
                        rt1 = a;
                        rt2 = b;
                        work[m] = c;
                        work[n - 1 + m] = s;
                        let w = &*work;
                        lasr_at(
                            Side::Right,
                            Pivot::Variable,
                            Direct::Forward,
                            n,
                            2,
                            |k| w[m + k - 1],
                            |k| w[n - 1 + m + k - 1],
                            z,
                            1,
                            l - 1,
                        );
                    } else {
                        let (a, b) = lae2(dl1, el1, dl);
                        rt1 = a;
                        rt2 = b;
                    }
                    d[l - 1] = rt1;
                    d[l] = rt2;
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
                let (el1, dl1, dm): (R, R, R) = (e[l - 1], d[l - 1], d[m]);
                let mut g = (dl1 - p) / (two * el1);
                let mut r = lapy2(g, one);
                g = dm - p + (el1 / (g + sign(r, g)));
                let mut s = one;
                let mut c = one;
                p = zero;

                // Inner loop.
                let lm1 = l - 1;
                for i in m..=lm1 {
                    let ei: R = e[i];
                    let f = s * ei;
                    let b = c * ei;
                    let (mut cc, mut ss, mut rr) = (zero, zero, zero);
                    lartg(g, f, &mut cc, &mut ss, &mut rr);
                    c = cc;
                    s = ss;
                    r = rr;
                    if i != m {
                        e[i - 1] = r;
                    }
                    let di: R = d[i];
                    g = di - p;
                    let di1: R = d[i + 1];
                    r = (di1 - g) * s + two * c * b;
                    p = s * r;
                    d[i] = g + p;
                    g = c * r - b;

                    // If eigenvectors are desired, then save rotations.
                    if icompz > 0 {
                        work[i] = c;
                        work[n - 1 + i] = s;
                    }
                }

                // If eigenvectors are desired, then apply saved rotations.
                if icompz > 0 {
                    let mm = l - m + 1;
                    let w = &*work;
                    lasr_at(
                        Side::Right,
                        Pivot::Variable,
                        Direct::Forward,
                        n,
                        mm,
                        |k| w[m + k - 1],
                        |k| w[n - 1 + m + k - 1],
                        z,
                        1,
                        m,
                    );
                }
                let dl: R = d[l];
                d[l] = dl - p;
                e[lm1] = g;
            }
        }

        // Undo scaling if necessary.
        if iscale == 1 {
            scale_range(d, lsv, lendsv - lsv + 1, ssfmax, anorm, safmin);
            scale_range(e, lsv, lendsv - lsv, ssfmax, anorm, safmin);
        } else if iscale == 2 {
            scale_range(d, lsv, lendsv - lsv + 1, ssfmin, anorm, safmin);
            scale_range(e, lsv, lendsv - lsv, ssfmin, anorm, safmin);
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
