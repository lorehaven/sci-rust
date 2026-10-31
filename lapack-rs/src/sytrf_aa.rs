//! Aasen factorization: `sytrf_aa`, `hetrf_aa`, `lasyf_aa`, `lahef_aa`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes `A = U·T·Uᵀ` or `A = L·T·Lᵀ` (`Uᴴ`, `Lᴴ` for `hetrf_aa`) with `T`
//! symmetric (Hermitian) tridiagonal, by Aasen's algorithm with partial
//! pivoting, in blocks of `nb` columns.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: The matrix; overwritten by `T` and the factor.
//! - `ipiv`: `[out]` the pivot indices.
//! - `work`: At least `max(1, 2n)` entries (`n` for the one-by-one case of the
//!   real routine); `(nb + 1) * n` allows the preferred block size, a shorter
//!   buffer reduces `nb`. On exit `work(1)` holds the optimal length.
//!
//! # Errors
//! Validates `n` (2), `lda` (4) and the length of `work` (7).
//!
//! # Returns
//! `Ok(0)`: the factorization always completes (`T` may be singular).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::needless_range_loop,
    clippy::collapsible_if,
    clippy::collapsible_else_if
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::axpy::axpy_loop;
use crate::blas::gemm::gemm;
use crate::blas::gemv::gemv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::helpers::jsv::Jsv;
use crate::ilaenv::ilaenv;
use crate::options::{Trans, Uplo};
use crate::pttrf::PtElem;
use crate::sytf2::check;

/// `y := y - M·x` (`M` is `m x n` in `h` at `mo`, `x` strided in `a`, `y` a
/// contiguous piece of `h` that does not overlap `M`).
fn gemv_h_a<T: Scalar + Number>(
    m: usize,
    n: usize,
    h: &mut [T],
    mo: usize,
    ldh: usize,
    a: &[T],
    xo: usize,
    xinc: usize,
    yo: usize,
) {
    if m == 0 {
        return;
    }
    let mone = T::one().scale_real(-<T::Real as num_core::One>::one());
    let hm = block(h, mo, ldh, m, n);
    let x = vget(a, xo, xinc, n);
    let mut y = vget(h, yo, 1, m);
    let _ = gemv(
        Trans::NoTranspose,
        m as i32,
        n as i32,
        mone,
        &hm,
        m.max(1) as i32,
        &x,
        1,
        T::one(),
        &mut y,
        1,
    );
    vput(h, yo, 1, m, &y);
}

/// `lasyf_aa` / `lahef_aa`; the matrix origin `a[0]` is the reference's
/// `A(1,1)` argument.
pub(crate) fn lasyf_aa<T: PtElem + Jsv>(
    herm: bool,
    upper: bool,
    j1: usize,
    m: usize,
    nb: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [i32],
    h: &mut [T],
    ldh: usize,
    work: &mut [T],
) {
    let (zero, one) = (T::zero(), T::one());
    let ga = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let gh = |i: usize, j: usize| (i - 1) + (j - 1) * ldh;
    let neg = |z: T| z.scale_real(-<T::Real as num_core::One>::one());
    let cj = |z: T| if herm { z.conjugate() } else { z };
    let iamax = |v: &[T]| -> usize { T::iamax(v) };
    let lacgv = |a: &mut [T], o: usize, inc: usize, cnt: usize| {
        if herm {
            for t in 0..cnt {
                a[o + t * inc] = a[o + t * inc].conjugate();
            }
        }
    };
    let swap = |a: &mut [T], o1: usize, i1: usize, o2: usize, i2: usize, cnt: usize| {
        for t in 0..cnt {
            a.swap(o1 + t * i1, o2 + t * i2);
        }
    };
    let axpy_s = |alpha: T, a: &[T], xo: usize, xinc: usize, y: &mut [T], cnt: usize| {
        let xs: Vec<T> = (0..cnt).map(|t| a[xo + t * xinc]).collect();
        axpy_loop(alpha, &xs, &mut y[..cnt]);
    };
    let k1 = 3 - j1;
    let mut j = 1usize;
    // Strides: the "row of the active panel" is along `rs`, columns along `cs`.
    while j <= m.min(nb) {
        let k = j1 + j - 1;
        let mj = if j == m { 1 } else { m - j + 1 };
        // Position helpers for the two storage cases.
        // upper: panel column j is A(:, j); lower: panel row j is A(j, :)
        let (xa_o, xa_inc) = if upper {
            (ga(1, j), 1)
        } else {
            (ga(j, 1), lda)
        };
        if k > 2 {
            lacgv(a, xa_o, xa_inc, j - k1);
            gemv_h_a(mj, j - k1, h, gh(j, k1), ldh, a, xa_o, xa_inc, gh(j, j));
            lacgv(a, xa_o, xa_inc, j - k1);
        }
        for t in 0..mj {
            work[t] = h[gh(j, j) + t];
        }
        if j > k1 {
            let (ao, xo, xinc) = if upper {
                (ga(k - 1, j), ga(k - 2, j), lda)
            } else {
                (ga(j, k - 1), ga(j, k - 2), 1)
            };
            let alpha = neg(cj(a[ao]));
            axpy_s(alpha, a, xo, xinc, work, mj);
        }
        let akj = if upper { ga(k, j) } else { ga(j, k) };
        a[akj] = if herm {
            T::from_real(work[0].real_part())
        } else {
            work[0]
        };
        if j < m {
            if k > 1 {
                let alpha = neg(a[akj]);
                let (xo, xinc) = if upper {
                    (ga(k - 1, j + 1), lda)
                } else {
                    (ga(j + 1, k - 1), 1)
                };
                axpy_s(alpha, a, xo, xinc, &mut work[1..], m - j);
            }
            let mut i2 = iamax(&work[1..1 + m - j]) + 1;
            let mut piv = work[i2 - 1];
            if i2 != 2 && piv != zero {
                let mut i1 = 2usize;
                work[i2 - 1] = work[i1 - 1];
                work[i1 - 1] = piv;
                i1 += j - 1;
                i2 += j - 1;
                if upper {
                    swap(
                        a,
                        ga(j1 + i1 - 1, i1 + 1),
                        lda,
                        ga(j1 + i1, i2),
                        1,
                        i2 - i1 - 1,
                    );
                    lacgv(a, ga(j1 + i1 - 1, i1 + 1), lda, i2 - i1);
                    lacgv(a, ga(j1 + i1, i2), 1, i2 - i1 - 1);
                    if i2 < m {
                        swap(
                            a,
                            ga(j1 + i1 - 1, i2 + 1),
                            lda,
                            ga(j1 + i2 - 1, i2 + 1),
                            lda,
                            m - i2,
                        );
                    }
                    piv = a[ga(i1 + j1 - 1, i1)];
                    a[ga(j1 + i1 - 1, i1)] = a[ga(j1 + i2 - 1, i2)];
                    a[ga(j1 + i2 - 1, i2)] = piv;
                } else {
                    swap(
                        a,
                        ga(i1 + 1, j1 + i1 - 1),
                        1,
                        ga(i2, j1 + i1),
                        lda,
                        i2 - i1 - 1,
                    );
                    lacgv(a, ga(i1 + 1, j1 + i1 - 1), 1, i2 - i1);
                    lacgv(a, ga(i2, j1 + i1), lda, i2 - i1 - 1);
                    if i2 < m {
                        swap(
                            a,
                            ga(i2 + 1, j1 + i1 - 1),
                            1,
                            ga(i2 + 1, j1 + i2 - 1),
                            1,
                            m - i2,
                        );
                    }
                    piv = a[ga(i1, j1 + i1 - 1)];
                    a[ga(i1, j1 + i1 - 1)] = a[ga(i2, j1 + i2 - 1)];
                    a[ga(i2, j1 + i2 - 1)] = piv;
                }
                swap(h, gh(i1, 1), ldh, gh(i2, 1), ldh, i1 - 1);
                ipiv[i1 - 1] = i2 as i32;
                if i1 > k1 - 1 {
                    if upper {
                        swap(a, ga(1, i1), 1, ga(1, i2), 1, i1 - k1 + 1);
                    } else {
                        swap(a, ga(i1, 1), lda, ga(i2, 1), lda, i1 - k1 + 1);
                    }
                }
            } else {
                ipiv[j] = (j + 1) as i32;
            }
            let akj1 = if upper { ga(k, j + 1) } else { ga(j + 1, k) };
            a[akj1] = work[1];
            if j < nb {
                for t in 0..m - j {
                    let src = if upper {
                        ga(k + 1, j + 1) + t * lda
                    } else {
                        ga(j + 1, k + 1) + t
                    };
                    h[gh(j + 1, j + 1) + t] = a[src];
                }
            }
            if j + 1 < m {
                let (dst, dinc) = if upper {
                    (ga(k, j + 2), lda)
                } else {
                    (ga(j + 2, k), 1)
                };
                if a[akj1] == zero {
                    for t in 0..m - j - 1 {
                        a[dst + t * dinc] = zero;
                    }
                } else {
                    let alpha = one.fortran_div(a[akj1]);
                    for t in 0..m - j - 1 {
                        a[dst + t * dinc] = work[2 + t];
                    }
                    // ZSCAL / DSCAL by alpha (a unit alpha leaves the vector untouched)
                    if alpha != one {
                        for t in 0..m - j - 1 {
                            a[dst + t * dinc] = alpha * a[dst + t * dinc];
                        }
                    }
                }
            }
        }
        j += 1;
    }
}

macro_rules! lasyf_aa_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        pub fn $name(
            uplo: Uplo, j1: i32, m: i32, nb: i32, a: &mut FortranArray<$t>, lda: i32,
            ipiv: &mut FortranArray<i32>, h: &mut FortranArray<$t>, ldh: i32,
            work: &mut FortranArray<$t>,
        ) {
            lasyf_aa::<$t>(
                $herm, uplo == Uplo::Upper, j1 as usize, m as usize, nb as usize, a.get_data_mut(),
                lda as usize, ipiv.get_data_mut(), h.get_data_mut(), ldh as usize,
                work.get_data_mut(),
            );
        }
    };
}

lasyf_aa_wrapper!(
    /// Real Single Precision implementation of `lasyf_aa`
    slasyf_aa,
    f32,
    false
);
lasyf_aa_wrapper!(
    /// Real Double Precision implementation of `lasyf_aa`
    dlasyf_aa,
    f64,
    false
);
lasyf_aa_wrapper!(
    /// Complex Single Precision implementation of `lasyf_aa` (symmetric)
    clasyf_aa,
    Complex<f32>,
    false
);
lasyf_aa_wrapper!(
    /// Complex Double Precision implementation of `lasyf_aa` (symmetric)
    zlasyf_aa,
    Complex<f64>,
    false
);
lasyf_aa_wrapper!(
    /// Complex Single Precision implementation of `lahef_aa` (Hermitian)
    clahef_aa,
    Complex<f32>,
    true
);
lasyf_aa_wrapper!(
    /// Complex Double Precision implementation of `lahef_aa` (Hermitian)
    zlahef_aa,
    Complex<f64>,
    true
);

macro_rules! sytrf_aa_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $herm:expr, $csym:expr, $sname:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, ipiv: &mut FortranArray<i32>,
            work: &mut FortranArray<$t>,
        ) -> Result<i32> {
            check(n, lda)?;
            let lwork = work.get_data().len();
            let lwkmin = if $csym { 1.max(2 * n.max(0) as usize) } else if n <= 1 { 1 } else { 2 * n as usize };
            if lwork < lwkmin {
                return Err(LapackError::invalid_argument(7, "LWORK is too small"));
            }
            sytrf_aa::<$t>(
                $herm, $sname, $csym, uplo, n as usize, a.get_data_mut(), lda as usize,
                ipiv.get_data_mut(), work.get_data_mut(),
            );
            Ok(0)
        }

        /// The `work` length that lets the blocked code use the preferred
        /// block size.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> usize {
            if !$csym && n <= 1 {
                return 1;
            }
            let nb = ilaenv(1, $sname, if uplo == Uplo::Upper { "U" } else { "L" }, n, -1, -1, -1);
            ((nb + 1) * n).max(0) as usize
        }
    };
}

sytrf_aa_wrapper!(
    /// Real Single Precision implementation of `sytrf_aa`
    ssytrf_aa,
    ssytrf_aa_work_size,
    f32,
    false,
    false,
    "SSYTRF_AA"
);
sytrf_aa_wrapper!(
    /// Real Double Precision implementation of `sytrf_aa`
    dsytrf_aa,
    dsytrf_aa_work_size,
    f64,
    false,
    false,
    "DSYTRF_AA"
);
sytrf_aa_wrapper!(
    /// Complex Single Precision implementation of `sytrf_aa` (symmetric)
    csytrf_aa,
    csytrf_aa_work_size,
    Complex<f32>,
    false,
    true,
    "CSYTRF_AA"
);
sytrf_aa_wrapper!(
    /// Complex Double Precision implementation of `sytrf_aa` (symmetric)
    zsytrf_aa,
    zsytrf_aa_work_size,
    Complex<f64>,
    false,
    true,
    "ZSYTRF_AA"
);
sytrf_aa_wrapper!(
    /// Complex Single Precision implementation of `hetrf_aa` (Hermitian)
    chetrf_aa,
    chetrf_aa_work_size,
    Complex<f32>,
    true,
    false,
    "CHETRF_AA"
);
sytrf_aa_wrapper!(
    /// Complex Double Precision implementation of `hetrf_aa` (Hermitian)
    zhetrf_aa,
    zhetrf_aa_work_size,
    Complex<f64>,
    true,
    false,
    "ZHETRF_AA"
);

/// The optimal `work` length of the reference's workspace query.
pub(crate) fn sytrf_aa_lwkopt(csym: bool, name: &str, uplo: Uplo, n: i32) -> usize {
    if !csym && n <= 1 {
        return 1;
    }
    let nb = ilaenv(
        1,
        name,
        if uplo == Uplo::Upper { "U" } else { "L" },
        n,
        -1,
        -1,
        -1,
    );
    ((nb + 1) * n).max(0) as usize
}

/// The blocked driver. `csym` selects the complex-symmetric `WORK(1)`
/// convention of the reference.
pub(crate) fn sytrf_aa<T: PtElem + Jsv>(
    herm: bool,
    name: &str,
    csym: bool,
    uplo: Uplo,
    n: usize,
    a: &mut [T],
    lda: usize,
    ipiv: &mut [i32],
    work: &mut [T],
) {
    let upper = uplo == Uplo::Upper;
    let ni = n as i32;
    let mut nb = ilaenv(1, name, if upper { "U" } else { "L" }, ni, -1, -1, -1);
    let lwork = work.len();
    let lwkopt = if !csym && n <= 1 {
        1
    } else {
        (i64::from(nb + 1) * i64::from(ni)) as usize
    };
    let cr = |x: usize| T::from_real(<T::Real as num_core::NumCast>::from(x).unwrap());
    work[0] = cr(lwkopt);
    if n == 0 {
        return;
    }
    ipiv[0] = 1;
    if n == 1 {
        if herm {
            a[0] = T::from_real(a[0].real_part());
        }
        return;
    }
    if (lwork as i64) < (i64::from(1 + nb) * i64::from(ni)) {
        nb = ((lwork - n) / n) as i32;
    }
    let nbu = nb.max(0) as usize;
    let (zero, one) = (T::zero(), T::one());
    let _ = zero;
    let neg = |z: T| z.scale_real(-<T::Real as num_core::One>::one());
    let ga = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let cj = |z: T| if herm { z.conjugate() } else { z };
    let mut j = 0usize;
    // WORK(1:N, 1:NB) is H; WORK(N*NB+1:) is the panel scratch.
    if upper {
        for t in 0..n {
            work[t] = a[ga(1, 1) + t * lda];
        }
        while j < n {
            let j1 = j + 1;
            let jb = (n - j1 + 1).min(nbu);
            let k1 = j.max(1) - j;
            let off = ga(j.max(1), j + 1);
            {
                let (h, wk2) = work.split_at_mut(n * nbu);
                lasyf_aa::<T>(
                    herm,
                    true,
                    2 - k1,
                    n - j,
                    jb,
                    &mut a[off..],
                    lda,
                    &mut ipiv[j..],
                    h,
                    n,
                    wk2,
                );
            }
            for j2 in j + 2..=n.min(j + jb + 1) {
                ipiv[j2 - 1] += j as i32;
                let ip = ipiv[j2 - 1] as usize;
                if j2 != ip && (j1 as i64 - k1 as i64) > 2 {
                    for t in 0..j1 - k1 - 2 {
                        a.swap(ga(1, j2) + t, ga(1, ip) + t);
                    }
                }
            }
            j += jb;
            if j < n {
                if j1 > 1 || jb > 1 {
                    let alpha = cj(a[ga(j, j + 1)]);
                    let alpha = if herm { alpha } else { a[ga(j, j + 1)] };
                    a[ga(j, j + 1)] = one;
                    let wo = (j + 1 - j1 + 1) + jb * n; // 1-based WORK index
                    for t in 0..n - j {
                        work[wo - 1 + t] = a[ga(j - 1, j + 1) + t * lda];
                    }
                    if alpha != one {
                        for t in 0..n - j {
                            work[wo - 1 + t] = alpha * work[wo - 1 + t];
                        }
                    }
                    let (k2, mut jbb) = if j1 > 1 {
                        (1usize, jb)
                    } else {
                        (0usize, jb - 1)
                    };
                    let mut j2 = j + 1;
                    while j2 <= n {
                        let nj = nbu.min(n - j2 + 1);
                        let mut j3 = j2;
                        for mj in (1..nj).rev() {
                            // y := y - W·x with the reference's GEMV (symmetric) or GEMM (Hermitian)
                            let wmo = (j3 - j1 + 1) + k1 * n - 1; // 0-based offset of WORK(J3-J1+1+K1*N)
                            let wblk = block(work, wmo, n, mj, jbb + 1);
                            let xo = ga(j1 - k2, j3);
                            let ynd = ga(j3, j3);
                            if herm {
                                // ZGEMM('C','T', 1, MJ, JB+1, -1, A(J1-K2,J3), LDA, W, N, 1, A(J3,J3), LDA)
                                let ab = block(a, xo, lda, jbb + 1, 1);
                                let mut cb = FortranArray::new(
                                    &(0..mj).map(|t| a[ynd + t * lda]).collect::<Vec<_>>(),
                                    &[1, mj],
                                );
                                let _ = gemm(
                                    Trans::ConjugateTranspose,
                                    Trans::Transpose,
                                    1,
                                    mj as i32,
                                    (jbb + 1) as i32,
                                    neg(one),
                                    &ab,
                                    (jbb + 1) as i32,
                                    &wblk,
                                    mj.max(1) as i32,
                                    one,
                                    &mut cb,
                                    1,
                                );
                                for t in 0..mj {
                                    a[ynd + t * lda] = cb.get_data()[t];
                                }
                            } else {
                                let x = vget(a, xo, 1, jbb + 1);
                                let mut y = vget(a, ynd, lda, mj);
                                let _ = gemv(
                                    Trans::NoTranspose,
                                    mj as i32,
                                    (jbb + 1) as i32,
                                    neg(one),
                                    &wblk,
                                    mj.max(1) as i32,
                                    &x,
                                    1,
                                    one,
                                    &mut y,
                                    1,
                                );
                                vput(a, ynd, lda, mj, &y);
                            }
                            j3 += 1;
                        }
                        if n + 1 > j3 {
                            let ncols = n - j3 + 1;
                            let wmo = (j3 - j1 + 1) + k1 * n - 1;
                            let ab = block(a, ga(j1 - k2, j2), lda, jbb + 1, nj);
                            let wblk = block(work, wmo, n, ncols, jbb + 1);
                            let mut cb = block(a, ga(j2, j3), lda, nj, ncols);
                            let _ = gemm(
                                if herm {
                                    Trans::ConjugateTranspose
                                } else {
                                    Trans::Transpose
                                },
                                Trans::Transpose,
                                nj as i32,
                                ncols as i32,
                                (jbb + 1) as i32,
                                neg(one),
                                &ab,
                                (jbb + 1) as i32,
                                &wblk,
                                ncols.max(1) as i32,
                                one,
                                &mut cb,
                                nj.max(1) as i32,
                            );
                            put_block(a, ga(j2, j3), lda, nj, ncols, &cb);
                        }
                        j2 += nbu;
                    }
                    let _ = &mut jbb;
                    a[ga(j, j + 1)] = cj(alpha);
                }
                for t in 0..n - j {
                    work[t] = a[ga(j + 1, j + 1) + t * lda];
                }
            }
        }
    } else {
        for t in 0..n {
            work[t] = a[ga(1, 1) + t];
        }
        while j < n {
            let j1 = j + 1;
            let jb = (n - j1 + 1).min(nbu);
            let k1 = j.max(1) - j;
            let off = ga(j + 1, j.max(1));
            {
                let (h, wk2) = work.split_at_mut(n * nbu);
                lasyf_aa::<T>(
                    herm,
                    false,
                    2 - k1,
                    n - j,
                    jb,
                    &mut a[off..],
                    lda,
                    &mut ipiv[j..],
                    h,
                    n,
                    wk2,
                );
            }
            for j2 in j + 2..=n.min(j + jb + 1) {
                ipiv[j2 - 1] += j as i32;
                let ip = ipiv[j2 - 1] as usize;
                if j2 != ip && (j1 as i64 - k1 as i64) > 2 {
                    for t in 0..j1 - k1 - 2 {
                        a.swap(ga(j2, 1) + t * lda, ga(ip, 1) + t * lda);
                    }
                }
            }
            j += jb;
            if j < n {
                if j1 > 1 || jb > 1 {
                    let alpha = if herm {
                        cj(a[ga(j + 1, j)])
                    } else {
                        a[ga(j + 1, j)]
                    };
                    a[ga(j + 1, j)] = one;
                    let wo = (j + 1 - j1 + 1) + jb * n;
                    for t in 0..n - j {
                        work[wo - 1 + t] = a[ga(j + 1, j - 1) + t];
                    }
                    if alpha != one {
                        for t in 0..n - j {
                            work[wo - 1 + t] = alpha * work[wo - 1 + t];
                        }
                    }
                    let (k2, jbb) = if j1 > 1 {
                        (1usize, jb)
                    } else {
                        (0usize, jb - 1)
                    };
                    let mut j2 = j + 1;
                    while j2 <= n {
                        let nj = nbu.min(n - j2 + 1);
                        let mut j3 = j2;
                        for mj in (1..nj).rev() {
                            let wmo = (j3 - j1 + 1) + k1 * n - 1;
                            let wblk = block(work, wmo, n, mj, jbb + 1);
                            let xo = ga(j3, j1 - k2);
                            let ynd = ga(j3, j3);
                            if herm {
                                // ZGEMM('N','C', MJ, 1, JB+1, -1, W, N, A(J3,J1-K2), LDA, 1, A(J3,J3), LDA)
                                let ab = block(a, xo, lda, 1, jbb + 1);
                                let mut cb = FortranArray::new(
                                    &(0..mj).map(|t| a[ynd + t]).collect::<Vec<_>>(),
                                    &[mj.max(1), 1],
                                );
                                let _ = gemm(
                                    Trans::NoTranspose,
                                    Trans::ConjugateTranspose,
                                    mj as i32,
                                    1,
                                    (jbb + 1) as i32,
                                    neg(one),
                                    &wblk,
                                    mj.max(1) as i32,
                                    &ab,
                                    1,
                                    one,
                                    &mut cb,
                                    mj.max(1) as i32,
                                );
                                a[ynd..ynd + mj].copy_from_slice(&cb.get_data()[..mj]);
                            } else {
                                let x = vget(a, xo, lda, jbb + 1);
                                let mut y = vget(a, ynd, 1, mj);
                                let _ = gemv(
                                    Trans::NoTranspose,
                                    mj as i32,
                                    (jbb + 1) as i32,
                                    neg(one),
                                    &wblk,
                                    mj.max(1) as i32,
                                    &x,
                                    1,
                                    one,
                                    &mut y,
                                    1,
                                );
                                vput(a, ynd, 1, mj, &y);
                            }
                            j3 += 1;
                        }
                        if n + 1 > j3 {
                            let nrows = n - j3 + 1;
                            let wmo = (j3 - j1 + 1) + k1 * n - 1;
                            let wblk = block(work, wmo, n, nrows, jbb + 1);
                            let ab = block(a, ga(j2, j1 - k2), lda, nj, jbb + 1);
                            let mut cb = block(a, ga(j3, j2), lda, nrows, nj);
                            let _ = gemm(
                                Trans::NoTranspose,
                                if herm {
                                    Trans::ConjugateTranspose
                                } else {
                                    Trans::Transpose
                                },
                                nrows as i32,
                                nj as i32,
                                (jbb + 1) as i32,
                                neg(one),
                                &wblk,
                                nrows.max(1) as i32,
                                &ab,
                                nj.max(1) as i32,
                                one,
                                &mut cb,
                                nrows.max(1) as i32,
                            );
                            put_block(a, ga(j3, j2), lda, nrows, nj, &cb);
                        }
                        j2 += nbu;
                    }
                    a[ga(j + 1, j)] = cj(alpha);
                }
                for t in 0..n - j {
                    work[t] = a[ga(j + 1, j + 1) + t];
                }
            }
        }
    }
    work[0] = cr(lwkopt);
}
