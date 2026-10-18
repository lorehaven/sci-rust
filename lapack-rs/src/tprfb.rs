//! Applies a triangular-pentagonal block reflector to a composite matrix
//! (`stprfb`, `dtprfb`, `ctprfb`, `ztprfb`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tprfb` applies the block reflector `H = I - V·T·Vᴴ` (or its transpose)
//! to the composite matrix `[A; B]` (`Left`) or `[A B]` (`Right`), where
//! `V` is pentagonal with an upper (columnwise) or lower (rowwise) trapezoidal
//! part of order `l`. Only `Direct::Forward` is implemented, which is the only
//! direction LAPACK's own routines use.
//!
//! # Arguments
//! - `side`, `trans`, `direct`, `storev`, `m`, `n`, `k`, `l`: The operation.
//! - `v`, `ldv`, `t`, `ldt`: The pentagonal reflectors and the block factor.
//! - `a`, `lda`, `b`, `ldb`: `[in,out]` the matrices.
//! - `work`, `ldwork`: Scratch (`ldwork >= max(1, k)` for `Left`, `>= m` for
//!   `Right`). The `Left`/`Rowwise` case also addresses the first `l`-by-`n`
//!   block of `work` with leading dimension `ldb`, as the reference does, so
//!   `work` must hold at least `max(ldb, ldwork) * n` entries.
//!
//! # Errors
//! `Direct::Backward` is rejected (argument 3).

#![allow(
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_ref_mut,
    clippy::cast_lossless,
    clippy::manual_memcpy,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::needless_pass_by_value,
    clippy::match_same_arms,
    clippy::unnecessary_to_owned
)]

use fortran_array::prelude::*;
use num::complex::Complex;

use crate::blas::gemm::gemm;
use crate::blas::trmm::trmm;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::options::{Diag, Direct, Side, Storev, Trans, Uplo};

macro_rules! tprfb_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $bad:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side, trans: Trans, direct: Direct, storev: Storev, m: i32, n: i32, k: i32, l: i32,
            v: &FortranArray<$t>, ldv: i32, t: &FortranArray<$t>, ldt: i32, a: &mut FortranArray<$t>, lda: i32,
            b: &mut FortranArray<$t>, ldb: i32, work: &mut FortranArray<$t>, ldwork: i32,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            if direct == Direct::Backward {
                return Err(LapackError::invalid_argument(3, "only DIRECT = Forward is implemented"));
            }
            if m <= 0 || n <= 0 || k <= 0 || l < 0 {
                return Ok(());
            }
            tprfb(
                side, trans, storev, m as usize, n as usize, k as usize, l as usize, v.get_data(), ldv as usize,
                t.get_data(), ldt as usize, a.get_data_mut(), lda as usize, b.get_data_mut(), ldb as usize,
                work.get_data_mut(), ldwork as usize,
            );
            Ok(())
        }
    };
}

tprfb_wrapper!(
    /// Real Single Precision implementation of tprfb
    stprfb, f32, Trans::ConjugateTranspose
);
tprfb_wrapper!(
    /// Real Double Precision implementation of tprfb
    dtprfb, f64, Trans::ConjugateTranspose
);
tprfb_wrapper!(
    /// Complex Single Precision implementation of tprfb
    ctprfb, Complex<f32>, Trans::Transpose
);
tprfb_wrapper!(
    /// Complex Double Precision implementation of tprfb
    ztprfb, Complex<f64>, Trans::Transpose
);

pub(crate) fn conj_trans<T: Scalar>() -> Trans {
    if std::mem::size_of::<T>() == std::mem::size_of::<T::Real>() {
        Trans::Transpose
    } else {
        Trans::ConjugateTranspose
    }
}

type Src<'a, T> = (&'a [T], usize, usize);

/// `C := alpha·op(A)·op(B) + beta·C`; operands given as (slice, offset, ld).
#[allow(clippy::too_many_arguments)]
fn g<T: Scalar + Number>(
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: Src<'_, T>,
    b: Src<'_, T>,
    beta: T,
    c: (&mut [T], usize, usize),
) {
    if m == 0 || n == 0 {
        return;
    }
    let (ar, ac) = if ta == Trans::NoTranspose {
        (m, k)
    } else {
        (k, m)
    };
    let (br, bc) = if tb == Trans::NoTranspose {
        (k, n)
    } else {
        (n, k)
    };
    let am = block(a.0, a.1, a.2, ar, ac);
    let bm = block(b.0, b.1, b.2, br, bc);
    let mut cm = block(c.0, c.1, c.2, m, n);
    let _ = gemm(
        ta,
        tb,
        m as i32,
        n as i32,
        k as i32,
        alpha,
        &am,
        ar.max(1) as i32,
        &bm,
        br.max(1) as i32,
        beta,
        &mut cm,
        m.max(1) as i32,
    );
    put_block(c.0, c.1, c.2, m, n, &cm);
}

/// `C := alpha·op(A)·C` (or `C·op(A)`), `A` triangular.
#[allow(clippy::too_many_arguments)]
fn tr<T: Scalar + Number>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    m: usize,
    n: usize,
    alpha: T,
    a: Src<'_, T>,
    c: (&mut [T], usize, usize),
) {
    if m == 0 || n == 0 {
        return;
    }
    let kk = if side == Side::Left { m } else { n };
    let am = block(a.0, a.1, a.2, kk, kk);
    let mut cm = block(c.0, c.1, c.2, m, n);
    let _ = trmm(
        side,
        uplo,
        trans,
        Diag::NonUnit,
        m as i32,
        n as i32,
        alpha,
        &am,
        kk.max(1) as i32,
        &mut cm,
        m.max(1) as i32,
    );
    put_block(c.0, c.1, c.2, m, n, &cm);
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tprfb<T: Scalar + Number>(
    side: Side,
    trans: Trans,
    storev: Storev,
    m: usize,
    n: usize,
    k: usize,
    l: usize,
    v: &[T],
    ldv: usize,
    t: &[T],
    ldt: usize,
    a: &mut [T],
    lda: usize,
    b: &mut [T],
    ldb: usize,
    work: &mut [T],
    ldw: usize,
) {
    let one = T::one();
    let zero = T::zero();
    let mone = one.scale_real(-<T::Real as num::One>::one());
    let ct = conj_trans::<T>();
    let nt = Trans::NoTranspose;
    let iv = |i: usize, j: usize| (i - 1) + (j - 1) * ldv;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb;
    let iw = |i: usize, j: usize| (i - 1) + (j - 1) * ldw;
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let column = storev == Storev::Columnwise;
    let left = side == Side::Left;
    // work += A over the rows x cols block, A -= work
    let add_a = |work: &mut [T], a: &[T], rows: usize, cols: usize| {
        for j in 1..=cols {
            for i in 1..=rows {
                work[iw(i, j)] = work[iw(i, j)] + a[ia(i, j)];
            }
        }
    };
    let sub_a = |work: &[T], a: &mut [T], rows: usize, cols: usize| {
        for j in 1..=cols {
            for i in 1..=rows {
                a[ia(i, j)] = a[ia(i, j)] - work[iw(i, j)];
            }
        }
    };
    if column && left {
        let mp = (m + 1 - l).min(m).max(1);
        let kp = (l + 1).min(k);
        for j in 1..=n {
            for i in 1..=l {
                work[iw(i, j)] = b[ib(m - l + i, j)];
            }
        }
        tr(
            Side::Left,
            Uplo::Upper,
            ct,
            l,
            n,
            one,
            (v, iv(mp, 1), ldv),
            (work, 0, ldw),
        );
        g(
            ct,
            nt,
            l,
            n,
            m - l,
            one,
            (v, 0, ldv),
            (b, 0, ldb),
            one,
            (work, 0, ldw),
        );
        g(
            ct,
            nt,
            k - l,
            n,
            m,
            one,
            (v, iv(1, kp), ldv),
            (b, 0, ldb),
            zero,
            (work, iw(kp, 1), ldw),
        );
        add_a(work, a, k, n);
        tr(
            Side::Left,
            Uplo::Upper,
            trans,
            k,
            n,
            one,
            (t, 0, ldt),
            (work, 0, ldw),
        );
        sub_a(work, a, k, n);
        g(
            nt,
            nt,
            m - l,
            n,
            k,
            mone,
            (v, 0, ldv),
            (work, 0, ldw),
            one,
            (b, 0, ldb),
        );
        {
            let wc: Vec<T> = work.to_vec();
            g(
                nt,
                nt,
                l,
                n,
                k - l,
                mone,
                (v, iv(mp, kp), ldv),
                (&wc, iw(kp, 1), ldw),
                one,
                (b, ib(mp, 1), ldb),
            );
        }
        tr(
            Side::Left,
            Uplo::Upper,
            nt,
            l,
            n,
            one,
            (v, iv(mp, 1), ldv),
            (work, 0, ldw),
        );
        for j in 1..=n {
            for i in 1..=l {
                b[ib(m - l + i, j)] = b[ib(m - l + i, j)] - work[iw(i, j)];
            }
        }
    } else if column {
        let np = (n + 1 - l).min(n).max(1);
        let kp = (l + 1).min(k);
        for j in 1..=l {
            for i in 1..=m {
                work[iw(i, j)] = b[ib(i, n - l + j)];
            }
        }
        tr(
            Side::Right,
            Uplo::Upper,
            nt,
            m,
            l,
            one,
            (v, iv(np, 1), ldv),
            (work, 0, ldw),
        );
        g(
            nt,
            nt,
            m,
            l,
            n - l,
            one,
            (b, 0, ldb),
            (v, 0, ldv),
            one,
            (work, 0, ldw),
        );
        g(
            nt,
            nt,
            m,
            k - l,
            n,
            one,
            (b, 0, ldb),
            (v, iv(1, kp), ldv),
            zero,
            (work, iw(1, kp), ldw),
        );
        add_a(work, a, m, k);
        tr(
            Side::Right,
            Uplo::Upper,
            trans,
            m,
            k,
            one,
            (t, 0, ldt),
            (work, 0, ldw),
        );
        sub_a(work, a, m, k);
        g(
            nt,
            ct,
            m,
            n - l,
            k,
            mone,
            (&*work, 0, ldw),
            (v, 0, ldv),
            one,
            (b, 0, ldb),
        );
        g(
            nt,
            ct,
            m,
            l,
            k - l,
            mone,
            (&*work, iw(1, kp), ldw),
            (v, iv(np, kp), ldv),
            one,
            (b, ib(1, np), ldb),
        );
        tr(
            Side::Right,
            Uplo::Upper,
            ct,
            m,
            l,
            one,
            (v, iv(np, 1), ldv),
            (work, 0, ldw),
        );
        for j in 1..=l {
            for i in 1..=m {
                b[ib(i, n - l + j)] = b[ib(i, n - l + j)] - work[iw(i, j)];
            }
        }
    } else if left {
        let mp = (m + 1 - l).min(m).max(1);
        let kp = (l + 1).min(k);
        for j in 1..=n {
            for i in 1..=l {
                work[iw(i, j)] = b[ib(m - l + i, j)];
            }
        }
        // the reference addresses this block of WORK with leading dimension LDB
        tr(
            Side::Left,
            Uplo::Lower,
            nt,
            l,
            n,
            one,
            (v, iv(1, mp), ldv),
            (work, 0, ldb),
        );
        g(
            nt,
            nt,
            l,
            n,
            m - l,
            one,
            (v, 0, ldv),
            (b, 0, ldb),
            one,
            (work, 0, ldw),
        );
        g(
            nt,
            nt,
            k - l,
            n,
            m,
            one,
            (v, iv(kp, 1), ldv),
            (b, 0, ldb),
            zero,
            (work, iw(kp, 1), ldw),
        );
        add_a(work, a, k, n);
        tr(
            Side::Left,
            Uplo::Upper,
            trans,
            k,
            n,
            one,
            (t, 0, ldt),
            (work, 0, ldw),
        );
        sub_a(work, a, k, n);
        g(
            ct,
            nt,
            m - l,
            n,
            k,
            mone,
            (v, 0, ldv),
            (&*work, 0, ldw),
            one,
            (b, 0, ldb),
        );
        g(
            ct,
            nt,
            l,
            n,
            k - l,
            mone,
            (v, iv(kp, mp), ldv),
            (&*work, iw(kp, 1), ldw),
            one,
            (b, ib(mp, 1), ldb),
        );
        tr(
            Side::Left,
            Uplo::Lower,
            ct,
            l,
            n,
            one,
            (v, iv(1, mp), ldv),
            (work, 0, ldw),
        );
        for j in 1..=n {
            for i in 1..=l {
                b[ib(m - l + i, j)] = b[ib(m - l + i, j)] - work[iw(i, j)];
            }
        }
    } else {
        let np = (n + 1 - l).min(n).max(1);
        let kp = (l + 1).min(k);
        for j in 1..=l {
            for i in 1..=m {
                work[iw(i, j)] = b[ib(i, n - l + j)];
            }
        }
        tr(
            Side::Right,
            Uplo::Lower,
            ct,
            m,
            l,
            one,
            (v, iv(1, np), ldv),
            (work, 0, ldw),
        );
        g(
            nt,
            ct,
            m,
            l,
            n - l,
            one,
            (b, 0, ldb),
            (v, 0, ldv),
            one,
            (work, 0, ldw),
        );
        g(
            nt,
            ct,
            m,
            k - l,
            n,
            one,
            (b, 0, ldb),
            (v, iv(kp, 1), ldv),
            zero,
            (work, iw(1, kp), ldw),
        );
        add_a(work, a, m, k);
        tr(
            Side::Right,
            Uplo::Upper,
            trans,
            m,
            k,
            one,
            (t, 0, ldt),
            (work, 0, ldw),
        );
        sub_a(work, a, m, k);
        g(
            nt,
            nt,
            m,
            n - l,
            k,
            mone,
            (&*work, 0, ldw),
            (v, 0, ldv),
            one,
            (b, 0, ldb),
        );
        g(
            nt,
            nt,
            m,
            l,
            k - l,
            mone,
            (&*work, iw(1, kp), ldw),
            (v, iv(kp, np), ldv),
            one,
            (b, ib(1, np), ldb),
        );
        tr(
            Side::Right,
            Uplo::Lower,
            nt,
            m,
            l,
            one,
            (v, iv(1, np), ldv),
            (work, 0, ldw),
        );
        for j in 1..=l {
            for i in 1..=m {
                b[ib(i, n - l + j)] = b[ib(i, n - l + j)] - work[iw(i, j)];
            }
        }
    }
}
