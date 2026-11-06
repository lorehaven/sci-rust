//! Cholesky factorization with complete pivoting: `pstf2`, `pstrf`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Computes the Cholesky factorization with complete pivoting of a real
//! symmetric (complex Hermitian) positive semi-definite matrix:
//! `P^T·A·P = U^H·U` or `L·L^H`. `pstf2` is the unblocked algorithm and
//! `pstrf` the blocked one.
//!
//! # Arguments
//! - `uplo`, `n`, `a`, `lda`: The matrix, overwritten by the factor.
//! - `piv`: `[out]` the permutation `P`.
//! - `tol`: The stopping tolerance; negative selects `n * eps * max(a_jj)`.
//! - `work`: `2n` real entries.
//!
//! # Errors
//! Validates `n` (2) and `lda` (4).
//!
//! # Returns
//! `Ok((rank, info))`: `info = 1` when the matrix is rank deficient or not
//! positive semi-definite.

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::gemv::gemv_s;
use crate::blas::herk::herk;
use crate::blas::syrk::syrk;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::helpers::jacobi::Ops;
use crate::ilaenv::ilaenv;
use crate::options::{Trans, Uplo};

/// `MAXLOC` of a real vector (1-based): the first maximum, skipping NaNs.
fn maxloc<R: RealScalar>(v: &[R]) -> usize {
    let mut best = v.iter().position(|x| !x.is_nan()).unwrap_or(0);
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best + 1
}

/// `DBLE(DCONJG(x) * x)` for complex, `x * x` for real.
fn abs2<T: Scalar<Real = R> + Number, R: RealScalar + Number>(cx: bool, x: T) -> R {
    if cx {
        let (re, im) = (x.real_part(), x.imag_part());
        re * re - (-im) * im
    } else {
        let re = x.real_part();
        re * re
    }
}

macro_rules! pstrf_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $cx:expr, $nm:literal, $blocked:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, a: &mut FortranArray<$t>, lda: i32, piv: &mut FortranArray<i32>, tol: $r,
            work: &mut FortranArray<$r>,
        ) -> Result<(i32, i32)> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            }
            Ok(pstrf::<$t, $r>(
                $cx, $blocked, $nm, uplo, n as usize, a.get_data_mut(), lda as usize, piv.get_data_mut(), tol,
                work.get_data_mut(),
            ))
        }
    };
}

pstrf_wrapper!(
    /// Real Single Precision implementation of `pstf2`
    spstf2,
    f32,
    f32,
    false,
    "SPOTRF",
    false
);
pstrf_wrapper!(
    /// Real Double Precision implementation of `pstf2`
    dpstf2,
    f64,
    f64,
    false,
    "DPOTRF",
    false
);
pstrf_wrapper!(
    /// Complex Single Precision implementation of `pstf2`
    cpstf2,
    Complex<f32>,
    f32,
    true,
    "CPOTRF",
    false
);
pstrf_wrapper!(
    /// Complex Double Precision implementation of `pstf2`
    zpstf2,
    Complex<f64>,
    f64,
    true,
    "ZPOTRF",
    false
);
pstrf_wrapper!(
    /// Real Single Precision implementation of `pstrf`
    spstrf,
    f32,
    f32,
    false,
    "SPOTRF",
    true
);
pstrf_wrapper!(
    /// Real Double Precision implementation of `pstrf`
    dpstrf,
    f64,
    f64,
    false,
    "DPOTRF",
    true
);
pstrf_wrapper!(
    /// Complex Single Precision implementation of `pstrf`
    cpstrf,
    Complex<f32>,
    f32,
    true,
    "CPOTRF",
    true
);
pstrf_wrapper!(
    /// Complex Double Precision implementation of `pstrf`
    zpstrf,
    Complex<f64>,
    f64,
    true,
    "ZPOTRF",
    true
);

/// Shared body of `pstf2` and `pstrf`; returns `(rank, info)`.
fn pstrf<T: Scalar<Real = R> + Number, R: RealScalar + Number + Ops>(
    cx: bool,
    blocked: bool,
    name: &str,
    uplo: Uplo,
    n: usize,
    a: &mut [T],
    lda: usize,
    piv: &mut [i32],
    tol: R,
    work: &mut [R],
) -> (i32, i32) {
    if n == 0 {
        return (0, 0);
    }
    let upper = uplo == Uplo::Upper;
    let (zero, one) = (R::zero(), R::one());
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let neg1 = T::one().scale_real(-one);
    let cr = T::from_real;
    let nb = if blocked {
        ilaenv(1, name, if upper { "U" } else { "L" }, n as i32, -1, -1, -1)
    } else {
        1
    };
    let nbu = nb.max(0) as usize;
    let unblocked = !blocked || nb <= 1 || nbu >= n;
    for i in 1..=n {
        piv[i - 1] = i as i32;
    }
    let mut pvt;
    let mut ajj;
    if cx {
        for i in 1..=n {
            work[i - 1] = a[ix(i, i)].real_part();
        }
        pvt = maxloc(&work[..n]);
        ajj = a[ix(pvt, pvt)].real_part();
    } else {
        pvt = 1;
        ajj = a[ix(1, 1)].real_part();
        for i in 2..=n {
            if a[ix(i, i)].real_part() > ajj {
                pvt = i;
                ajj = a[ix(pvt, pvt)].real_part();
            }
        }
    }
    if ajj <= zero || ajj.is_nan() {
        return (0, 1);
    }
    let dstop = if tol < zero {
        R::from(n).expect("n") * R::eps() * ajj
    } else {
        tol
    };
    let block_size = if unblocked { n } else { nbu };
    let mut k = 1usize;
    while k <= n {
        let jb = block_size.min(n - k + 1);
        // the unblocked algorithm is one block of width n
        for i in k..=n {
            work[i - 1] = zero;
        }
        let mut j = k;
        while j < k + jb {
            for i in j..=n {
                if j > k {
                    let v = if upper {
                        a[ix(j - 1, i)]
                    } else {
                        a[ix(i, j - 1)]
                    };
                    work[i - 1] = work[i - 1] + abs2::<T, R>(cx, v);
                }
                work[n + i - 1] = a[ix(i, i)].real_part() - work[i - 1];
            }
            if j > 1 {
                let itemp = maxloc(&work[n + j - 1..2 * n]);
                pvt = itemp + j - 1;
                ajj = work[n + pvt - 1];
                if ajj <= dstop || ajj.is_nan() {
                    a[ix(j, j)] = cr(ajj);
                    return ((j - 1) as i32, 1);
                }
            }
            if j != pvt {
                a[ix(pvt, pvt)] = a[ix(j, j)];
                if upper {
                    for t in 0..j - 1 {
                        a.swap(ix(1 + t, j), ix(1 + t, pvt));
                    }
                    if pvt < n {
                        for t in 0..n - pvt {
                            a.swap(ix(j, pvt + 1 + t), ix(pvt, pvt + 1 + t));
                        }
                    }
                    if cx {
                        for i in j + 1..pvt {
                            let ztemp = a[ix(j, i)].conjugate();
                            a[ix(j, i)] = a[ix(i, pvt)].conjugate();
                            a[ix(i, pvt)] = ztemp;
                        }
                        a[ix(j, pvt)] = a[ix(j, pvt)].conjugate();
                    } else {
                        for t in 0..pvt - j - 1 {
                            a.swap(ix(j, j + 1 + t), ix(j + 1 + t, pvt));
                        }
                    }
                } else {
                    for t in 0..j - 1 {
                        a.swap(ix(j, 1 + t), ix(pvt, 1 + t));
                    }
                    if pvt < n {
                        for t in 0..n - pvt {
                            a.swap(ix(pvt + 1 + t, j), ix(pvt + 1 + t, pvt));
                        }
                    }
                    if cx {
                        for i in j + 1..pvt {
                            let ztemp = a[ix(i, j)].conjugate();
                            a[ix(i, j)] = a[ix(pvt, i)].conjugate();
                            a[ix(pvt, i)] = ztemp;
                        }
                        a[ix(pvt, j)] = a[ix(pvt, j)].conjugate();
                    } else {
                        for t in 0..pvt - j - 1 {
                            a.swap(ix(j + 1 + t, j), ix(pvt, j + 1 + t));
                        }
                    }
                }
                work.swap(j - 1, pvt - 1);
                piv.swap(j - 1, pvt - 1);
            }
            ajj = ajj.sqrt();
            a[ix(j, j)] = cr(ajj);
            if j < n {
                let nr = n - j;
                let jk = j - k;
                if upper {
                    // Row j of the trailing columns minus the block's columns times the
                    // (conjugated) column j: `gemv_s` reads the block where it lies in `a`; only the
                    // two vectors are copied, since `y` is written back into `a`.
                    let x: Vec<T> = (0..jk)
                        .map(|t| {
                            let v = a[ix(k + t, j)];
                            if cx { v.conjugate() } else { v }
                        })
                        .collect();
                    let mut y: Vec<T> = (0..nr).map(|t| a[ix(j, j + 1 + t)]).collect();
                    let _ = gemv_s(
                        Trans::Transpose,
                        jk as i32,
                        nr as i32,
                        neg1,
                        a,
                        ix(k, j + 1),
                        lda as i32,
                        &x,
                        0,
                        1,
                        T::one(),
                        &mut y,
                        0,
                        1,
                    );
                    let s = one / ajj;
                    for (t, yv) in y.iter().enumerate() {
                        a[ix(j, j + 1 + t)] = yv.scale_real(s);
                    }
                } else {
                    let x: Vec<T> = (0..jk)
                        .map(|t| {
                            let v = a[ix(j, k + t)];
                            if cx { v.conjugate() } else { v }
                        })
                        .collect();
                    let mut y: Vec<T> = (0..nr).map(|t| a[ix(j + 1 + t, j)]).collect();
                    let _ = gemv_s(
                        Trans::NoTranspose,
                        nr as i32,
                        jk as i32,
                        neg1,
                        a,
                        ix(j + 1, k),
                        lda as i32,
                        &x,
                        0,
                        1,
                        T::one(),
                        &mut y,
                        0,
                        1,
                    );
                    let s = one / ajj;
                    for (t, yv) in y.iter().enumerate() {
                        a[ix(j + 1 + t, j)] = yv.scale_real(s);
                    }
                }
            }
            j += 1;
        }
        // here `j == k + jb`
        if !unblocked && k + jb <= n {
            let m = n - j + 1;
            if upper {
                let am = block(a, ix(k, j), lda, jb, m);
                let mut cm = block(a, ix(j, j), lda, m, m);
                if cx {
                    let _ = herk(
                        false, true, m as i32, jb as i32, -one, &am, jb as i32, one, &mut cm,
                        m as i32,
                    );
                } else {
                    let _ = syrk(
                        false,
                        true,
                        m as i32,
                        jb as i32,
                        neg1,
                        &am,
                        jb as i32,
                        T::one(),
                        &mut cm,
                        m as i32,
                    );
                }
                put_block(a, ix(j, j), lda, m, m, &cm);
            } else {
                let am = block(a, ix(j, k), lda, m, jb);
                let mut cm = block(a, ix(j, j), lda, m, m);
                if cx {
                    let _ = herk(
                        true, false, m as i32, jb as i32, -one, &am, m as i32, one, &mut cm,
                        m as i32,
                    );
                } else {
                    let _ = syrk(
                        true,
                        false,
                        m as i32,
                        jb as i32,
                        neg1,
                        &am,
                        m as i32,
                        T::one(),
                        &mut cm,
                        m as i32,
                    );
                }
                put_block(a, ix(j, j), lda, m, m, &cm);
            }
        }
        k += jb;
    }
    (n as i32, 0)
}
