//! Blocked LQ factorization with the compact WY representation (`gelqt`)
//! and its recursive panel kernel `gelqt3`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gelqt` computes `A = L·Q` with `Q` accumulated as block reflectors of
//! width `mb`.
//!
//! # Arguments
//! - `m`, `n`, `mb`, `a`, `lda`: The matrix (overwritten by `L` and `V`).
//! - `t`, `ldt`: `[out]` the `mb`-by-`min(m,n)` block reflector factors.
//! - `work`: Scratch of `mb * m` entries.
//!
//! # Errors
//! `gelqt`: `m` (1), `n` (2), `mb` (3), `lda` (5), `ldt` (7). `gelqt3`: `m` (1),
//! `n` (2), `lda` (4), `ldt` (6).

#![allow(
    clippy::missing_const_for_fn,
    clippy::needless_pass_by_ref_mut,
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names,
    clippy::many_single_char_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::geqrt::{Larfg, conj_trans, gemm_into, trmm_ab};
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::helpers::lu::trmm_buf;
use crate::helpers::win::mview;
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::{Diag, Direct, Side, Storev, Trans, Uplo};

#[allow(clippy::type_complexity)]
type Larfb<T> = fn(
    Side,
    Trans,
    Direct,
    Storev,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;

/// Recursive panel factorization (`gelqt3`).
pub(crate) fn gelqt3<T: Scalar + Number>(
    m: usize,
    n: usize,
    a: &mut [T],
    lda: usize,
    t: &mut [T],
    ldt: usize,
    larfg: Larfg<T>,
) {
    let one = T::one();
    let mone = one.scale_real(-<T::Real as num_core::One>::one());
    let ct = conj_trans::<T>();
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let it = |i: usize, j: usize| (i - 1) + (j - 1) * ldt;
    if m == 1 {
        let mut alpha = a[ia(1, 1)];
        let xo = ia(1, n.min(2));
        let mut x = vget(a, xo, lda, n - 1);
        let mut tau = T::zero();
        larfg(n as i32, &mut alpha, &mut x, 1, &mut tau);
        vput(a, xo, lda, n - 1, &x);
        a[ia(1, 1)] = alpha;
        t[it(1, 1)] = tau.conjugate();
        return;
    }
    let m1 = m / 2;
    let m2 = m - m1;
    let i1 = (m1 + 1).min(m);
    let j1 = (m + 1).min(n);
    gelqt3(m1, n, a, lda, t, ldt, larfg);
    for i in 1..=m2 {
        for j in 1..=m1 {
            t[it(i + m1, j)] = a[ia(i + m1, j)];
        }
    }
    trmm_ab(
        Side::Right,
        Uplo::Upper,
        ct,
        Diag::Unit,
        m2,
        m1,
        one,
        a,
        ia(1, 1),
        lda,
        t,
        it(i1, 1),
        ldt,
    );
    {
        let am = mview(a, ia(i1, i1) as i32, lda as i32, (n - m1) as i32);
        let bm = mview(a, ia(1, i1) as i32, lda as i32, (n - m1) as i32);
        gemm_into(
            Trans::NoTranspose,
            ct,
            m2,
            m1,
            n - m1,
            one,
            &am,
            &bm,
            t,
            it(i1, 1),
            ldt,
        );
    }
    trmm_buf(
        Side::Right,
        Uplo::Upper,
        Trans::NoTranspose,
        Diag::NonUnit,
        m2,
        m1,
        one,
        t,
        it(1, 1),
        ldt,
        it(i1, 1),
        ldt,
    );
    {
        let am = mview(t, it(i1, 1) as i32, ldt as i32, (m1) as i32);
        let bm = block(a, ia(1, i1), lda, m1, n - m1);
        gemm_into(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m2,
            n - m1,
            m1,
            mone,
            &am,
            &bm,
            a,
            ia(i1, i1),
            lda,
        );
    }
    trmm_ab(
        Side::Right,
        Uplo::Upper,
        Trans::NoTranspose,
        Diag::Unit,
        m2,
        m1,
        one,
        a,
        ia(1, 1),
        lda,
        t,
        it(i1, 1),
        ldt,
    );
    for i in 1..=m2 {
        for j in 1..=m1 {
            a[ia(i + m1, j)] = a[ia(i + m1, j)] - t[it(i + m1, j)];
            t[it(i + m1, j)] = T::zero();
        }
    }
    gelqt3(
        m2,
        n - m1,
        &mut a[ia(i1, i1)..],
        lda,
        &mut t[it(i1, i1)..],
        ldt,
        larfg,
    );
    for i in 1..=m2 {
        for j in 1..=m1 {
            t[it(j, i + m1)] = a[ia(j, i + m1)];
        }
    }
    trmm_ab(
        Side::Right,
        Uplo::Upper,
        ct,
        Diag::Unit,
        m1,
        m2,
        one,
        &a[ia(i1, i1)..],
        0,
        lda,
        t,
        it(1, i1),
        ldt,
    );
    {
        let am = mview(a, ia(1, j1) as i32, lda as i32, (n - m) as i32);
        let bm = mview(a, ia(i1, j1) as i32, lda as i32, (n - m) as i32);
        gemm_into(
            Trans::NoTranspose,
            ct,
            m1,
            m2,
            n - m,
            one,
            &am,
            &bm,
            t,
            it(1, i1),
            ldt,
        );
    }
    trmm_buf(
        Side::Left,
        Uplo::Upper,
        Trans::NoTranspose,
        Diag::NonUnit,
        m1,
        m2,
        mone,
        t,
        it(1, 1),
        ldt,
        it(1, i1),
        ldt,
    );
    trmm_buf(
        Side::Right,
        Uplo::Upper,
        Trans::NoTranspose,
        Diag::NonUnit,
        m1,
        m2,
        one,
        t,
        it(i1, i1),
        ldt,
        it(1, i1),
        ldt,
    );
}

macro_rules! gelqt_wrapper {
    ($(#[$doc:meta])* $name:ident, $name3:ident, $t:ty, $larfg:ident, $larfb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(m: i32,
    n: i32,
    mb: i32,
    a: &mut impl AsMatMut<$t>,
    lda: i32,
    t: &mut impl AsMatMut<$t>,
    ldt: i32,
    work: &mut impl AsMatMut<$t>,
) -> Result<()> {
            gelqt(m, n, mb, a, lda, t, ldt, work, $larfg, $larfb)
        }

        /// Recursive panel kernel (`gelqt3`).
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name3(m: i32,
    n: i32,
    a: &mut impl AsMatMut<$t>,
    lda: i32,
    t: &mut impl AsMatMut<$t>,
    ldt: i32,
) -> Result<()> {
    let a = &mut a.as_mat_mut();
    let t = &mut t.as_mat_mut();
            if m < 0 {
                return Err(LapackError::invalid_argument(1, "M must be non-negative"));
            } else if n < m {
                return Err(LapackError::invalid_argument(2, "N must be at least M"));
            } else if lda < 1.max(m) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, M)"));
            } else if ldt < 1.max(m) {
                return Err(LapackError::invalid_argument(6, "LDT must be at least max(1, M)"));
            }
            if m > 0 {
                gelqt3::<$t>(m as usize, n as usize, a.get_data_mut(), lda as usize, t.get_data_mut(), ldt as usize, $larfg);
            }
            Ok(())
        }
    };
}

gelqt_wrapper!(
    /// Real Single Precision implementation of gelqt
    sgelqt,
    sgelqt3,
    f32,
    slarfg,
    slarfb
);
gelqt_wrapper!(
    /// Real Double Precision implementation of gelqt
    dgelqt,
    dgelqt3,
    f64,
    dlarfg,
    dlarfb
);
gelqt_wrapper!(
    /// Complex Single Precision implementation of gelqt
    cgelqt,
    cgelqt3,
    Complex<f32>,
    clarfg,
    clarfb
);
gelqt_wrapper!(
    /// Complex Double Precision implementation of gelqt
    zgelqt,
    zgelqt3,
    Complex<f64>,
    zlarfg,
    zlarfb
);

#[allow(clippy::too_many_arguments)]
fn gelqt<T: Scalar + Number>(
    m: i32,
    n: i32,
    mb: i32,
    a: &mut impl AsMatMut<T>,
    lda: i32,
    t: &mut impl AsMatMut<T>,
    ldt: i32,
    _work: &mut impl AsMatMut<T>,
    larfg: Larfg<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    let a = &mut a.as_mat_mut();
    let t = &mut t.as_mat_mut();
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if mb < 1 || (mb > m.min(n) && m.min(n) > 0) {
        return Err(LapackError::invalid_argument(
            3,
            "MB must be in 1..=min(M, N)",
        ));
    } else if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, M)",
        ));
    } else if ldt < mb {
        return Err(LapackError::invalid_argument(7, "LDT must be at least MB"));
    }
    let k = m.min(n);
    if k == 0 {
        return Ok(());
    }
    let (ld, ldtu) = (lda as usize, ldt as usize);
    let mut i = 1;
    while i <= k {
        let ib = (k - i + 1).min(mb);
        let ibu = ib as usize;
        let ao = (i - 1) as usize + (i - 1) as usize * ld;
        let to = (i - 1) as usize * ldtu;
        gelqt3::<T>(
            ibu,
            (n - i + 1) as usize,
            &mut a.get_data_mut()[ao..],
            ld,
            &mut t.get_data_mut()[to..],
            ldtu,
            larfg,
        );
        if i + ib <= m {
            let cols = (n - i + 1) as usize;
            let rows_c = (m - i - ib + 1) as usize;
            let ad = a.get_data_mut();
            let v = block(ad, ao, ld, ibu, cols);
            let tm = block(t.get_data(), to, ldtu, ibu, ibu);
            let coff = (i + ib - 1) as usize + (i - 1) as usize * ld;
            let mut c = block(ad, coff, ld, rows_c, cols);
            let mut w = FortranArray::new(&vec![T::zero(); rows_c * ibu], &[rows_c, ibu]);
            larfb(
                Side::Right,
                Trans::NoTranspose,
                Direct::Forward,
                Storev::Rowwise,
                rows_c as i32,
                cols as i32,
                ib,
                &v,
                ib,
                &tm,
                ib,
                &mut c,
                rows_c as i32,
                &mut w,
                rows_c as i32,
            )?;
            put_block(ad, coff, ld, rows_c, cols, &c);
        }
        i += mb;
    }
    Ok(())
}
