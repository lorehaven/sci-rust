//! Householder reconstruction from an orthonormal basis (`orhr_col`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `orhr_col` (`unhr_col` for complex) takes an `m`-by-`n` matrix `Q` with
//! orthonormal columns and reconstructs the compact-WY Householder
//! representation: `Q = H·(I; 0)` with `H = I − V·T·Vᴴ`, a sign matrix `S`
//! and `Q − S` factored as `V·U` by a modified LU without pivoting
//! (`laorhr_col_getrfnp`, `laorhr_col_getrfnp2`).
//!
//! # Arguments
//! - `m`, `n`, `nb`, `a`, `lda`: The basis (overwritten by `V` and `U`) and
//!   the block size.
//! - `t`, `ldt`: `[out]` the block reflector factors (`nb` rows).
//! - `d`: `[out]` the diagonal of the sign matrix `S`.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `nb` (3), `lda` (5) and `ldt` (7).

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::float_cmp,
    clippy::missing_const_for_fn,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::unnecessary_cast
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::jacobi::Ops;
use crate::helpers::lu::{gemm_buf, trsm_buf};
use crate::ilaenv::ilaenv;
use crate::larz::conj_trans;
use crate::options::{Diag, Side, Trans, Uplo};

/// `D(1) = -SIGN(ONE, Re A(1,1))` (a complex number with zero imaginary part
/// for the complex routine).
fn neg_sign<T: Scalar<Real = R> + Number, R: RealScalar>(a: T) -> T {
    T::from_real(-R::one().copysign(a.real_part()))
}

/// Recursive modified LU without pivoting (`laorhr_col_getrfnp2`) on the
/// `m`-by-`n` block at `ao` of `a`; `d` receives the sign vector at `do_`.
#[allow(clippy::too_many_arguments)]
fn getrfnp2<T, R>(m: usize, n: usize, a: &mut [T], ao: usize, lda: usize, d: &mut [T], do_: usize)
where
    T: Scalar<Real = R> + Number,
    R: RealScalar + Ops,
{
    if m.min(n) == 0 {
        return;
    }
    let one = T::one();
    let neg1 = one.scale_real(-R::one());
    if m == 1 {
        d[do_] = neg_sign(a[ao]);
        a[ao] = a[ao] - d[do_];
    } else if n == 1 {
        d[do_] = neg_sign(a[ao]);
        a[ao] = a[ao] - d[do_];
        let sfmin = <R as Ops>::safe_min();
        if a[ao].abs1() >= sfmin {
            let alpha = one.fortran_div(a[ao]);
            for i in 1..m {
                a[ao + i] = alpha * a[ao + i];
            }
        } else {
            for i in 1..m {
                a[ao + i] = a[ao + i].fortran_div(a[ao]);
            }
        }
    } else {
        let n1 = m.min(n) / 2;
        let n2 = n - n1;
        getrfnp2(n1, n1, a, ao, lda, d, do_);
        trsm_buf(
            Side::Right,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            m - n1,
            n1,
            one,
            a,
            ao,
            lda,
            ao + n1,
            lda,
        );
        trsm_buf(
            Side::Left,
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::Unit,
            n1,
            n2,
            one,
            a,
            ao,
            lda,
            ao + n1 * lda,
            lda,
        );
        gemm_buf(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m - n1,
            n2,
            n1,
            neg1,
            a,
            ao + n1,
            lda,
            ao + n1 * lda,
            lda,
            one,
            ao + n1 + n1 * lda,
            lda,
        );
        getrfnp2(m - n1, n2, a, ao + n1 + n1 * lda, lda, d, do_ + n1);
    }
}

/// Blocked version (`laorhr_col_getrfnp`).
fn getrfnp<T, R>(name: &str, m: usize, n: usize, a: &mut [T], lda: usize, d: &mut [T])
where
    T: Scalar<Real = R> + Number,
    R: RealScalar + Ops,
{
    if m.min(n) == 0 {
        return;
    }
    let nb = ilaenv(1, name, " ", m as i32, n as i32, -1, -1);
    let mn = m.min(n);
    if nb <= 1 || nb as usize >= mn {
        getrfnp2(m, n, a, 0, lda, d, 0);
    } else {
        let one = T::one();
        let neg1 = one.scale_real(-R::one());
        let nb = nb as usize;
        let mut j = 1;
        while j <= mn {
            let jb = (mn - j + 1).min(nb);
            let ajj = (j - 1) + (j - 1) * lda;
            getrfnp2(m - j + 1, jb, a, ajj, lda, d, j - 1);
            if j + jb <= n {
                trsm_buf(
                    Side::Left,
                    Uplo::Lower,
                    Trans::NoTranspose,
                    Diag::Unit,
                    jb,
                    n - j - jb + 1,
                    one,
                    a,
                    ajj,
                    lda,
                    (j - 1) + (j + jb - 1) * lda,
                    lda,
                );
                if j + jb <= m {
                    gemm_buf(
                        Trans::NoTranspose,
                        Trans::NoTranspose,
                        m - j - jb + 1,
                        n - j - jb + 1,
                        jb,
                        neg1,
                        a,
                        (j + jb - 1) + (j - 1) * lda,
                        lda,
                        (j - 1) + (j + jb - 1) * lda,
                        lda,
                        one,
                        (j + jb - 1) + (j + jb - 1) * lda,
                        lda,
                    );
                }
            }
            j += nb;
        }
    }
}

macro_rules! orhr_wrapper {
    ($(#[$doc:meta])* $name:ident, $getrfnp:ident, $getrfnp2:ident, $t:ty, $gname:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, nb: i32, a: &mut FortranArray<$t>, lda: i32, t: &mut FortranArray<$t>, ldt: i32,
            d: &mut FortranArray<$t>,
        ) -> Result<()> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if m < 0 {
                return bad(1, "M must be non-negative");
            } else if n < 0 || n > m {
                return bad(2, "N must be in 0..=M");
            } else if nb < 1 {
                return bad(3, "NB must be at least 1");
            } else if lda < 1.max(m) {
                return bad(5, "LDA must be at least max(1, M)");
            } else if ldt < 1.max(nb.min(n)) {
                return bad(7, "LDT must be at least max(1, min(NB, N))");
            }
            if m.min(n) == 0 {
                return Ok(());
            }
            orhr_col(m as usize, n as usize, nb as usize, a.get_data_mut(), lda as usize, t.get_data_mut(), ldt as usize, d.get_data_mut(), $gname);
            Ok(())
        }

        /// Recursive modified LU without pivoting.
        ///
        /// # Errors
        ///
        /// Validates `m` (1), `n` (2) and `lda` (4).
        pub fn $getrfnp2(m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, d: &mut FortranArray<$t>) -> Result<()> {
            check_lu(m, n, lda)?;
            getrfnp2(m as usize, n as usize, a.get_data_mut(), 0, lda as usize, d.get_data_mut(), 0);
            Ok(())
        }

        /// Blocked modified LU without pivoting.
        ///
        /// # Errors
        ///
        /// Validates `m` (1), `n` (2) and `lda` (4).
        pub fn $getrfnp(m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, d: &mut FortranArray<$t>) -> Result<()> {
            check_lu(m, n, lda)?;
            getrfnp($gname, m as usize, n as usize, a.get_data_mut(), lda as usize, d.get_data_mut());
            Ok(())
        }
    };
}

const fn check_lu(m: i32, n: i32, lda: i32) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if lda < if m > 1 { m } else { 1 } {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, M)",
        ));
    }
    Ok(())
}

orhr_wrapper!(
    /// Real Single Precision implementation of `orhr_col`
    sorhr_col,
    slaorhr_col_getrfnp,
    slaorhr_col_getrfnp2,
    f32,
    "SLAORHR_COL_GETRFNP"
);
orhr_wrapper!(
    /// Real Double Precision implementation of `orhr_col`
    dorhr_col,
    dlaorhr_col_getrfnp,
    dlaorhr_col_getrfnp2,
    f64,
    "DLAORHR_COL_GETRFNP"
);
orhr_wrapper!(
    /// Complex Single Precision implementation of `unhr_col`
    cunhr_col,
    claunhr_col_getrfnp,
    claunhr_col_getrfnp2,
    Complex<f32>,
    "CLAUNHR_COL_GETRFNP"
);
orhr_wrapper!(
    /// Complex Double Precision implementation of `unhr_col`
    zunhr_col,
    zlaunhr_col_getrfnp,
    zlaunhr_col_getrfnp2,
    Complex<f64>,
    "ZLAUNHR_COL_GETRFNP"
);

#[allow(clippy::too_many_arguments)]
fn orhr_col<T, R>(
    m: usize,
    n: usize,
    nb: usize,
    a: &mut [T],
    lda: usize,
    t: &mut [T],
    ldt: usize,
    d: &mut [T],
    gname: &str,
) where
    T: Scalar<Real = R> + Number,
    R: RealScalar + Ops,
{
    let (one, zero) = (T::one(), T::zero());
    let neg1 = one.scale_real(-R::one());
    getrfnp(gname, n, n, a, lda, d);
    if m > n {
        trsm_buf(
            Side::Right,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            m - n,
            n,
            one,
            a,
            0,
            lda,
            n,
            lda,
        );
    }
    let ct = conj_trans::<T>();
    let nplusone = n + 1;
    let mut jb = 1;
    while jb <= n {
        let jnb = (nplusone - jb).min(nb);
        let jbtemp1 = jb - 1;
        for j in jb..jb + jnb {
            for k in 0..j - jbtemp1 {
                t[k + (j - 1) * ldt] = a[(jb - 1 + k) + (j - 1) * lda];
            }
        }
        for j in jb..jb + jnb {
            if d[j - 1] == one {
                for k in 0..j - jbtemp1 {
                    t[k + (j - 1) * ldt] = neg1 * t[k + (j - 1) * ldt];
                }
            }
        }
        // T(I, J) = 0 for I = J - JB + 2 .. min(NB, N) (1-based)
        for j in jb..jb + jnb - 1 {
            for i in (j + 2 - jb)..=nb.min(n) {
                t[(i - 1) + (j - 1) * ldt] = zero;
            }
        }
        // T(1:JNB, JB:JB+JNB-1) := T(...) * inv(A(JB:, JB:)^H)  (unit lower triangular)
        let mut buf: Vec<T> = Vec::with_capacity(2 * jnb * jnb);
        for c in 0..jnb {
            for r in 0..jnb {
                buf.push(a[(jb - 1 + r) + (jb - 1 + c) * lda]);
            }
        }
        for c in 0..jnb {
            for r in 0..jnb {
                buf.push(t[r + (jb - 1 + c) * ldt]);
            }
        }
        trsm_buf(
            Side::Right,
            Uplo::Lower,
            ct,
            Diag::Unit,
            jnb,
            jnb,
            one,
            &mut buf,
            0,
            jnb,
            jnb * jnb,
            jnb,
        );
        for c in 0..jnb {
            for r in 0..jnb {
                t[r + (jb - 1 + c) * ldt] = buf[jnb * jnb + r + c * jnb];
            }
        }
        jb += nb;
    }
}
