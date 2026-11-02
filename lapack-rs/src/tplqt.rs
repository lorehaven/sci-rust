//! LQ factorization of a triangular-pentagonal matrix, and application of
//! its `Q` (`tplqt`, `tplqt2`, `tpmlqt`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tplqt` computes the LQ factorization of the `m`-by-`(m + n)` matrix
//! `[A B]` where `A` is lower triangular and `B` is pentagonal (its last
//! `l` columns are lower trapezoidal); `tpmlqt` applies the resulting `Q`.
//!
//! # Arguments
//! - `m`, `n`, `l`, `mb`: The shapes and the block size.
//! - `a`, `lda`, `b`, `ldb`, `t`, `ldt`: The matrices and block reflector factors.
//! - `work`: Scratch.
//!
//! # Errors
//! `tplqt`: `m` (1), `n` (2), `l` (3), `mb` (4), `lda` (6), `ldb` (8), `ldt` (10).
//! `tplqt2`: `m` (1), `n` (2), `l` (3), `lda` (5), `ldb` (7), `ldt` (9).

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
use num_core::complex::Complex;

use crate::blas::ger::ger;
use crate::error::{LapackError, Result};
use crate::geqrt::Larfg;
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::{Side, Storev, Trans, Uplo};
use crate::tpqrt::{gemv_w, trmv_w};
use crate::tprfb::{conj_trans, tprfb};

#[allow(clippy::too_many_arguments)]
fn tplqt2<T: Scalar + Number>(
    m: usize,
    n: usize,
    l: usize,
    a: &mut [T],
    lda: usize,
    b: &mut [T],
    ldb: usize,
    t: &mut [T],
    ldt: usize,
    larfg: Larfg<T>,
) {
    if n == 0 || m == 0 {
        return;
    }
    let (zero, one) = (T::zero(), T::one());
    let neg = |z: T| z.scale_real(-<T::Real as num_core::One>::one());
    let ct = conj_trans::<T>();
    let nt = Trans::NoTranspose;
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb;
    let it = |i: usize, j: usize| (i - 1) + (j - 1) * ldt;
    let conj_row = |b: &mut [T], i: usize, cnt: usize| {
        for j in 1..=cnt {
            let p = (i - 1) + (j - 1) * ldb;
            b[p] = b[p].conjugate();
        }
    };
    for i in 1..=m {
        let p = n - l + l.min(i);
        let mut alpha = a[ia(i, i)];
        let mut x = vget(b, ib(i, 1), ldb, p);
        let mut tau = T::zero();
        larfg((p + 1) as i32, &mut alpha, &mut x, 1, &mut tau);
        vput(b, ib(i, 1), ldb, p, &x);
        a[ia(i, i)] = alpha;
        t[it(1, i)] = tau.conjugate();
        if i < m {
            conj_row(b, i, p);
            for j in 1..=m - i {
                t[it(m, j)] = a[ia(i + j, i)];
            }
            gemv_w(
                nt,
                m - i,
                p,
                one,
                (&*b, ib(i + 1, 1), ldb),
                (&*b, ib(i, 1), ldb),
                one,
                (t, it(m, 1), ldt),
            );
            let alpha = neg(t[it(1, i)]);
            for j in 1..=m - i {
                a[ia(i + j, i)] = a[ia(i + j, i)] + alpha * t[it(m, j)];
            }
            let xv = vget(t, it(m, 1), ldt, m - i);
            let yv = vget(b, ib(i, 1), ldb, p);
            let mut cm = block(b, ib(i + 1, 1), ldb, m - i, p);
            let _ = ger(
                true,
                (m - i) as i32,
                p as i32,
                alpha,
                &xv,
                1,
                &yv,
                1,
                &mut cm,
                (m - i).max(1) as i32,
            );
            put_block(b, ib(i + 1, 1), ldb, m - i, p, &cm);
            conj_row(b, i, p);
        }
    }
    for i in 2..=m {
        let alpha = neg(t[it(1, i)]);
        for j in 1..i {
            t[it(i, j)] = zero;
        }
        let p = (i - 1).min(l);
        let np = (n - l + 1).min(n);
        let mp = (p + 1).min(m);
        conj_row(b, i, n - l + p);
        for j in 1..=p {
            t[it(i, j)] = alpha * b[ib(i, n - l + j)];
        }
        trmv_w(
            Uplo::Lower,
            nt,
            p,
            (&*b, ib(1, np), ldb),
            (t, it(i, 1), ldt),
        );
        gemv_w(
            nt,
            i - 1 - p,
            l,
            alpha,
            (&*b, ib(mp, np), ldb),
            (&*b, ib(i, np), ldb),
            zero,
            (t, it(i, mp), ldt),
        );
        gemv_w(
            nt,
            i - 1,
            n - l,
            alpha,
            (&*b, ib(1, 1), ldb),
            (&*b, ib(i, 1), ldb),
            one,
            (t, it(i, 1), ldt),
        );
        for j in 1..i {
            let q = it(i, j);
            t[q] = t[q].conjugate();
        }
        let tri = block(t, it(1, 1), ldt, i - 1, i - 1);
        trmv_w(
            Uplo::Lower,
            ct,
            i - 1,
            (tri.get_data(), 0, (i - 1).max(1)),
            (t, it(i, 1), ldt),
        );
        for j in 1..i {
            let q = it(i, j);
            t[q] = t[q].conjugate();
        }
        conj_row(b, i, n - l + p);
        t[it(i, i)] = t[it(1, i)];
        t[it(1, i)] = zero;
    }
    for i in 1..=m {
        for j in i + 1..=m {
            t[it(i, j)] = t[it(j, i)];
            t[it(j, i)] = zero;
        }
    }
}

macro_rules! tplqt_wrapper {
    ($(#[$doc:meta])* $name:ident, $name2:ident, $t:ty, $larfg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(m: i32,
    n: i32,
    l: i32,
    mb: i32,
    a: &mut impl AsMatMut<$t>,
    lda: i32,
    b: &mut impl AsMatMut<$t>,
    ldb: i32,
    t: &mut impl AsMatMut<$t>,
    ldt: i32,
    work: &mut impl AsMatMut<$t>,
) -> Result<()> {
    let a = &mut a.as_mat_mut();
    let b = &mut b.as_mat_mut();
    let t = &mut t.as_mat_mut();
    let work = &mut work.as_mat_mut();
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if m < 0 {
                return bad(1, "M must be non-negative");
            } else if n < 0 {
                return bad(2, "N must be non-negative");
            } else if l < 0 || (l > m.min(n) && m.min(n) >= 0) {
                return bad(3, "L must be in 0..=min(M, N)");
            } else if mb < 1 || (mb > m && m > 0) {
                return bad(4, "MB must be in 1..=M");
            } else if lda < 1.max(m) {
                return bad(6, "LDA must be at least max(1, M)");
            } else if ldb < 1.max(m) {
                return bad(8, "LDB must be at least max(1, M)");
            } else if ldt < mb {
                return bad(10, "LDT must be at least MB");
            }
            if m == 0 || n == 0 {
                return Ok(());
            }
            let (lda, ldb, ldt) = (lda as usize, ldb as usize, ldt as usize);
            let mut i = 1;
            while i <= m {
                let ib = (m - i + 1).min(mb);
                let nb = (n - l + i + ib - 1).min(n);
                let lb = if i >= l { 0 } else { nb - n + l - i + 1 };
                let (ao, bo, to) = ((i - 1) as usize + (i - 1) as usize * lda, (i - 1) as usize, (i - 1) as usize * ldt);
                tplqt2::<$t>(ib as usize, nb as usize, lb as usize, &mut a.get_data_mut()[ao..], lda, &mut b.get_data_mut()[bo..], ldb, &mut t.get_data_mut()[to..], ldt, $larfg);
                if i + ib <= m {
                    let rows = (m - i - ib + 1) as usize;
                    let ao2 = (i + ib - 1) as usize + (i - 1) as usize * lda;
                    let bo2 = (i + ib - 1) as usize;
                    let mut w = vec![<$t as Scalar>::from_real(0.0); rows * ib as usize + 1];
                    let bc: Vec<$t> = b.get_data()[bo..].to_vec();
                    let tc: Vec<$t> = t.get_data()[to..].to_vec();
                    tprfb::<$t>(
                        Side::Right, Trans::NoTranspose, Storev::Rowwise, rows, nb as usize, ib as usize, lb as usize,
                        &bc, ldb, &tc, ldt, &mut a.get_data_mut()[ao2..], lda, &mut b.get_data_mut()[bo2..], ldb, &mut w, rows.max(1),
                    );
                }
                i += mb;
            }
            let _ = work;
            Ok(())
        }

        /// Non-blocked kernel (`tplqt2`).
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name2(m: i32,
    n: i32,
    l: i32,
    a: &mut impl AsMatMut<$t>,
    lda: i32,
    b: &mut impl AsMatMut<$t>,
    ldb: i32,
    t: &mut impl AsMatMut<$t>,
    ldt: i32,
) -> Result<()> {
    let a = &mut a.as_mat_mut();
    let b = &mut b.as_mat_mut();
    let t = &mut t.as_mat_mut();
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if m < 0 {
                return bad(1, "M must be non-negative");
            } else if n < 0 {
                return bad(2, "N must be non-negative");
            } else if l < 0 || l > m.min(n) {
                return bad(3, "L must be in 0..=min(M, N)");
            } else if lda < 1.max(m) {
                return bad(5, "LDA must be at least max(1, M)");
            } else if ldb < 1.max(m) {
                return bad(7, "LDB must be at least max(1, M)");
            } else if ldt < 1.max(m) {
                return bad(9, "LDT must be at least max(1, M)");
            }
            tplqt2::<$t>(m as usize, n as usize, l as usize, a.get_data_mut(), lda as usize, b.get_data_mut(), ldb as usize, t.get_data_mut(), ldt as usize, $larfg);
            Ok(())
        }
    };
}

tplqt_wrapper!(
    /// Real Single Precision implementation of tplqt
    stplqt,
    stplqt2,
    f32,
    slarfg
);
tplqt_wrapper!(
    /// Real Double Precision implementation of tplqt
    dtplqt,
    dtplqt2,
    f64,
    dlarfg
);
tplqt_wrapper!(
    /// Complex Single Precision implementation of tplqt
    ctplqt,
    ctplqt2,
    Complex<f32>,
    clarfg
);
tplqt_wrapper!(
    /// Complex Double Precision implementation of tplqt
    ztplqt,
    ztplqt2,
    Complex<f64>,
    zlarfg
);

#[allow(clippy::too_many_arguments)]
fn tpmlqt<T: Scalar + Number>(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    l: i32,
    mb: i32,
    v: &impl AsMat<T>,
    ldv: i32,
    t: &impl AsMat<T>,
    ldt: i32,
    a: &mut impl AsMatMut<T>,
    lda: i32,
    b: &mut impl AsMatMut<T>,
    ldb: i32,
) -> Result<()> {
    let v = &v.as_mat();
    let t = &t.as_mat();
    let a = &mut a.as_mat_mut();
    let b = &mut b.as_mat_mut();
    let left = side == Side::Left;
    let tran = trans != Trans::NoTranspose;
    let ldaq = if left { 1.max(k) } else { 1.max(m) };
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if m < 0 {
        return bad(3, "M must be non-negative");
    } else if n < 0 {
        return bad(4, "N must be non-negative");
    } else if k < 0 {
        return bad(5, "K must be non-negative");
    } else if l < 0 || l > k {
        return bad(6, "L must be in 0..=K");
    } else if mb < 1 || (mb > k && k > 0) {
        return bad(7, "MB must be in 1..=K");
    } else if ldv < k {
        return bad(9, "LDV must be at least K");
    } else if ldt < mb {
        return bad(11, "LDT must be at least MB");
    } else if lda < ldaq {
        return bad(13, "LDA is too small");
    } else if ldb < 1.max(m) {
        return bad(15, "LDB must be at least max(1, M)");
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let ct = conj_trans::<T>();
    let (ldvu, ldtu, ldau, ldbu) = (ldv as usize, ldt as usize, lda as usize, ldb as usize);
    let forward = (left && !tran) || (!left && tran);
    let order: Vec<i32> = if forward {
        (1..=k).step_by(mb as usize).collect()
    } else {
        let mut o = Vec::new();
        let mut i = ((k - 1) / mb) * mb + 1;
        while i >= 1 {
            o.push(i);
            i -= mb;
        }
        o
    };
    for i in order {
        let ib = mb.min(k - i + 1);
        let dim = if left {
            (m - l + i + ib - 1).min(m)
        } else {
            (n - l + i + ib - 1).min(n)
        };
        let lb = if i >= l {
            0
        } else if left {
            dim - m + l - i + 1
        } else {
            dim - n + l - i + 1
        };
        let vo = (i - 1) as usize;
        let to = (i - 1) as usize * ldtu;
        let vc: Vec<T> = v.get_data()[vo..].to_vec();
        let tc: Vec<T> = t.get_data()[to..].to_vec();
        let (ao, wld, mm, nn) = if left {
            ((i - 1) as usize, ib as usize, dim as usize, n as usize)
        } else {
            (
                (i - 1) as usize * ldau,
                m as usize,
                m as usize,
                dim as usize,
            )
        };
        let ldw_n = if left { n as usize } else { ib as usize };
        let mut w = vec![T::zero(); (wld.max(ldbu) * nn.max(ldw_n)).max(1) + 1];
        let tr = if left {
            if tran { Trans::NoTranspose } else { ct }
        } else if tran {
            ct
        } else {
            Trans::NoTranspose
        };
        let tr = if left {
            tr
        } else if tran {
            Trans::NoTranspose
        } else {
            ct
        };
        let _ = tr;
        let tr = match (left, tran) {
            (true, false) => ct,
            (false, true) => Trans::NoTranspose,
            (true, true) => Trans::NoTranspose,
            (false, false) => ct,
        };
        tprfb::<T>(
            side,
            tr,
            Storev::Rowwise,
            mm,
            nn,
            ib as usize,
            lb as usize,
            &vc,
            ldvu,
            &tc,
            ldtu,
            &mut a.get_data_mut()[ao..],
            ldau,
            b.get_data_mut(),
            ldbu,
            &mut w,
            wld,
        );
    }
    Ok(())
}

macro_rules! tpmlqt_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $bad:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs (argument positions as in the reference).
        pub fn $name(side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    l: i32,
    mb: i32,
    v: &impl AsMat<$t>,
    ldv: i32,
    t: &impl AsMat<$t>,
    ldt: i32,
    a: &mut impl AsMatMut<$t>,
    lda: i32,
    b: &mut impl AsMatMut<$t>,
    ldb: i32,
    work: &mut impl AsMatMut<$t>,
) -> Result<()> {
    let v = &v.as_mat();
    let t = &t.as_mat();
    let a = &mut a.as_mat_mut();
    let b = &mut b.as_mat_mut();
    let work = &mut work.as_mat_mut();
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            let _ = work;
            tpmlqt(side, trans, m, n, k, l, mb, v, ldv, t, ldt, a, lda, b, ldb)
        }
    };
}

tpmlqt_wrapper!(
    /// Real Single Precision implementation of tpmlqt
    stpmlqt,
    f32,
    Trans::ConjugateTranspose
);
tpmlqt_wrapper!(
    /// Real Double Precision implementation of tpmlqt
    dtpmlqt,
    f64,
    Trans::ConjugateTranspose
);
tpmlqt_wrapper!(
    /// Complex Single Precision implementation of tpmlqt
    ctpmlqt,
    Complex<f32>,
    Trans::Transpose
);
tpmlqt_wrapper!(
    /// Complex Double Precision implementation of tpmlqt
    ztpmlqt,
    Complex<f64>,
    Trans::Transpose
);
