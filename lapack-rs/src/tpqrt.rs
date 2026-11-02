//! QR factorization of a triangular-pentagonal matrix, and application of
//! its `Q` (`tpqrt`, `tpqrt2`, `tpmqrt`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tpqrt` computes the QR factorization of the `(n + m)`-by-`n` matrix
//! `[A; B]` where `A` is upper triangular and `B` is pentagonal (its last
//! `l` rows are upper trapezoidal); `tpmqrt` applies the resulting `Q`.
//!
//! # Arguments
//! - `m`, `n`, `l`, `nb`: The shapes and the block size.
//! - `a`, `lda`, `b`, `ldb`, `t`, `ldt`: The matrices and block reflector factors.
//! - `work`: Scratch (`nb * n` for `tpqrt`).
//!
//! # Errors
//! `tpqrt`: `m` (1), `n` (2), `l` (3), `nb` (4), `lda` (6), `ldb` (8), `ldt` (10).
//! `tpqrt2`: `m` (1), `n` (2), `l` (3), `lda` (5), `ldb` (7), `ldt` (9).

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

use crate::blas::gemv::gemv_s;
use crate::blas::ger::ger_s;
use crate::blas::trmv::trmv;
use crate::error::{LapackError, Result};
use crate::geqrt::Larfg;
use crate::helpers::blocks::block;
use crate::helpers::blocks::{vget, vput};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::{Diag, Side, Trans, Uplo};
use crate::tprfb::{conj_trans, tprfb};

/// `y := alpha·op(A)·x + beta·y` on windows; `x` and `y` strided, `A` a block.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemv_w<T: Scalar + Number>(
    tr: Trans,
    m: usize,
    n: usize,
    alpha: T,
    a: (&[T], usize, usize),
    x: (&[T], usize, usize),
    beta: T,
    y: (&mut [T], usize, usize),
) {
    let (xl, yl) = if tr == Trans::NoTranspose {
        (n, m)
    } else {
        (m, n)
    };
    if m == 0 || n == 0 {
        return;
    }
    let xv = vget(x.0, x.1, x.2, xl);
    let mut yv = vget(y.0, y.1, y.2, yl);
    let _ = gemv_s(
        tr,
        m as i32,
        n as i32,
        alpha,
        a.0,
        a.1,
        a.2 as i32,
        xv.get_data(),
        0,
        1,
        beta,
        yv.get_data_mut(),
        0,
        1,
    );
    vput(y.0, y.1, y.2, yl, &yv);
}

/// `x := op(A)·x`, `A` an `n`-by-`n` triangle block, `x` strided.
pub(crate) fn trmv_w<T: Scalar + Number>(
    uplo: Uplo,
    tr: Trans,
    n: usize,
    a: (&[T], usize, usize),
    x: (&mut [T], usize, usize),
) {
    if n == 0 {
        return;
    }
    let am = MatRef::new(&a.0[a.1..], a.2, n, n);
    let mut xv = vget(x.0, x.1, x.2, n);
    let _ = trmv(
        uplo,
        tr,
        Diag::NonUnit,
        n as i32,
        &am,
        a.2 as i32,
        &mut xv,
        1,
    );
    vput(x.0, x.1, x.2, n, &xv);
}

#[allow(clippy::too_many_arguments)]
fn tpqrt2<T: Scalar + Number>(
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
    let ia = |i: usize, j: usize| (i - 1) + (j - 1) * lda;
    let ib = |i: usize, j: usize| (i - 1) + (j - 1) * ldb;
    let it = |i: usize, j: usize| (i - 1) + (j - 1) * ldt;
    for i in 1..=n {
        let p = m - l + l.min(i);
        let mut alpha = a[ia(i, i)];
        let mut x = vget(b, ib(1, i), 1, p);
        let mut tau = T::zero();
        larfg((p + 1) as i32, &mut alpha, &mut x, 1, &mut tau);
        vput(b, ib(1, i), 1, p, &x);
        a[ia(i, i)] = alpha;
        t[it(i, 1)] = tau;
        if i < n {
            for j in 1..=n - i {
                t[it(j, n)] = a[ia(i, i + j)].conjugate();
            }
            gemv_w(
                ct,
                p,
                n - i,
                one,
                (b, ib(1, i + 1), ldb),
                (&*b, ib(1, i), 1),
                one,
                (t, it(1, n), 1),
            );
            let alpha = neg(t[it(i, 1)].conjugate());
            for j in 1..=n - i {
                a[ia(i, i + j)] = a[ia(i, i + j)] + alpha * t[it(j, n)].conjugate();
            }
            let xv = vget(b, ib(1, i), 1, p);
            let yv = vget(t, it(1, n), 1, n - i);
            let _ = ger_s(
                true,
                p as i32,
                (n - i) as i32,
                alpha,
                xv.get_data(),
                0,
                1,
                yv.get_data(),
                0,
                1,
                b,
                ib(1, i + 1),
                ldb as i32,
            );
        }
    }
    for i in 2..=n {
        let alpha = neg(t[it(i, 1)]);
        for j in 1..i {
            t[it(j, i)] = zero;
        }
        let p = (i - 1).min(l);
        let mp = (m - l + 1).min(m);
        let np = (p + 1).min(n);
        for j in 1..=p {
            t[it(j, i)] = alpha * b[ib(m - l + j, i)];
        }
        trmv_w(Uplo::Upper, ct, p, (b, ib(mp, 1), ldb), (t, it(1, i), 1));
        gemv_w(
            ct,
            l,
            i - 1 - p,
            alpha,
            (b, ib(mp, np), ldb),
            (&*b, ib(mp, i), 1),
            zero,
            (t, it(np, i), 1),
        );
        gemv_w(
            ct,
            m - l,
            i - 1,
            alpha,
            (b, ib(1, 1), ldb),
            (&*b, ib(1, i), 1),
            one,
            (t, it(1, i), 1),
        );
        let tri = block(t, it(1, 1), ldt, i - 1, i - 1);
        trmv_w(
            Uplo::Upper,
            Trans::NoTranspose,
            i - 1,
            (tri.get_data(), 0, (i - 1).max(1)),
            (t, it(1, i), 1),
        );
        t[it(i, i)] = t[it(i, 1)];
        t[it(i, 1)] = zero;
    }
}

macro_rules! tpqrt_wrapper {
    ($(#[$doc:meta])* $name:ident, $name2:ident, $mq:ident, $t:ty, $bad:expr, $larfg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(m: i32,
    n: i32,
    l: i32,
    nb: i32,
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
            } else if nb < 1 || (nb > n && n > 0) {
                return bad(4, "NB must be in 1..=N");
            } else if lda < 1.max(n) {
                return bad(6, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(m) {
                return bad(8, "LDB must be at least max(1, M)");
            } else if ldt < nb {
                return bad(10, "LDT must be at least NB");
            }
            if m == 0 || n == 0 {
                return Ok(());
            }
            let (lda, ldb, ldt) = (lda as usize, ldb as usize, ldt as usize);
            let mut i = 1;
            while i <= n {
                let ib = (n - i + 1).min(nb);
                let mb = (m - l + i + ib - 1).min(m);
                let lb = if i >= l { 0 } else { mb - m + l - i + 1 };
                let (ao, bo, to) = ((i - 1) as usize + (i - 1) as usize * lda, (i - 1) as usize * ldb, (i - 1) as usize * ldt);
                tpqrt2::<$t>(mb as usize, ib as usize, lb as usize, &mut a.get_data_mut()[ao..], lda, &mut b.get_data_mut()[bo..], ldb, &mut t.get_data_mut()[to..], ldt, $larfg);
                if i + ib <= n {
                    let cols = (n - i - ib + 1) as usize;
                    let ao2 = (i - 1) as usize + (i + ib - 1) as usize * lda;
                    let bo2 = (i + ib - 1) as usize * ldb;
                    let mut w = vec![<$t as Scalar>::from_real(0.0); (ib as usize) * cols.max(1) + 1];
                    let bc: Vec<$t> = b.get_data()[bo..].to_vec();
                    let tc: Vec<$t> = t.get_data()[to..].to_vec();
                    tprfb::<$t>(
                        Side::Left, conj_trans::<$t>(), Storev::Columnwise, mb as usize, cols, ib as usize, lb as usize,
                        &bc, ldb, &tc, ldt, &mut a.get_data_mut()[ao2..], lda, &mut b.get_data_mut()[bo2..], ldb, &mut w, ib as usize,
                    );
                }
                i += nb;
            }
            let _ = work;
            Ok(())
        }

        /// Non-blocked kernel (`tpqrt2`).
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
            } else if lda < 1.max(n) {
                return bad(5, "LDA must be at least max(1, N)");
            } else if ldb < 1.max(m) {
                return bad(7, "LDB must be at least max(1, M)");
            } else if ldt < 1.max(n) {
                return bad(9, "LDT must be at least max(1, N)");
            }
            tpqrt2::<$t>(m as usize, n as usize, l as usize, a.get_data_mut(), lda as usize, b.get_data_mut(), ldb as usize, t.get_data_mut(), ldt as usize, $larfg);
            Ok(())
        }
    };
}

use crate::options::Storev;

tpqrt_wrapper!(
    /// Real Single Precision implementation of tpqrt
    stpqrt,
    stpqrt2,
    stpmqrt_unused,
    f32,
    Trans::ConjugateTranspose,
    slarfg
);
tpqrt_wrapper!(
    /// Real Double Precision implementation of tpqrt
    dtpqrt,
    dtpqrt2,
    dtpmqrt_unused,
    f64,
    Trans::ConjugateTranspose,
    dlarfg
);
tpqrt_wrapper!(
    /// Complex Single Precision implementation of tpqrt
    ctpqrt,
    ctpqrt2,
    ctpmqrt_unused,
    Complex<f32>,
    Trans::Transpose,
    clarfg
);
tpqrt_wrapper!(
    /// Complex Double Precision implementation of tpqrt
    ztpqrt,
    ztpqrt2,
    ztpmqrt_unused,
    Complex<f64>,
    Trans::Transpose,
    zlarfg
);

#[allow(clippy::too_many_arguments)]
fn tpmqrt<T: Scalar + Number>(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    l: i32,
    nb: i32,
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
    let (ldvq, ldaq) = if left {
        (1.max(m), 1.max(k))
    } else {
        (1.max(n), 1.max(m))
    };
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if m < 0 {
        return bad(3, "M must be non-negative");
    } else if n < 0 {
        return bad(4, "N must be non-negative");
    } else if k < 0 {
        return bad(5, "K must be non-negative");
    } else if l < 0 || l > k {
        return bad(6, "L must be in 0..=K");
    } else if nb < 1 || (nb > k && k > 0) {
        return bad(7, "NB must be in 1..=K");
    } else if ldv < ldvq {
        return bad(9, "LDV is too small");
    } else if ldt < nb {
        return bad(11, "LDT must be at least NB");
    } else if lda < ldaq {
        return bad(13, "LDA is too small");
    } else if ldb < 1.max(m) {
        return bad(15, "LDB must be at least max(1, M)");
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let (ldvu, ldtu, ldau, ldbu) = (ldv as usize, ldt as usize, lda as usize, ldb as usize);
    let forward = (left && tran) || (!left && !tran);
    let order: Vec<i32> = if forward {
        (1..=k).step_by(nb as usize).collect()
    } else {
        let mut o = Vec::new();
        let mut i = ((k - 1) / nb) * nb + 1;
        while i >= 1 {
            o.push(i);
            i -= nb;
        }
        o
    };
    let ct = conj_trans::<T>();
    for i in order {
        let ib = nb.min(k - i + 1);
        let (mb, nbx) = if left {
            ((m - l + i + ib - 1).min(m), 0)
        } else {
            (0, (n - l + i + ib - 1).min(n))
        };
        let dim = if left { mb } else { nbx };
        let lim = if left { m } else { n };
        let _ = lim;
        let lb = if i >= l {
            0
        } else {
            dim - (if left { m } else { n }) + l - i + 1
        };
        let vo = (i - 1) as usize * ldvu;
        let to = (i - 1) as usize * ldtu;
        let vc: Vec<T> = v.get_data()[vo..].to_vec();
        let tc: Vec<T> = t.get_data()[to..].to_vec();
        let wl = (if left {
            ib as usize * n as usize
        } else {
            m as usize * ib as usize
        })
        .max(1)
            + 1;
        let mut w = vec![T::zero(); wl];
        let (ao, wld) = if left {
            ((i - 1) as usize, ib as usize)
        } else {
            ((i - 1) as usize * ldau, m as usize)
        };
        let tr = if tran { ct } else { Trans::NoTranspose };
        let (mm, nn) = if left {
            (mb as usize, n as usize)
        } else {
            (m as usize, nbx as usize)
        };
        tprfb::<T>(
            side,
            tr,
            Storev::Columnwise,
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

macro_rules! tpmqrt_wrapper {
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
    nb: i32,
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
            tpmqrt(side, trans, m, n, k, l, nb, v, ldv, t, ldt, a, lda, b, ldb)
        }
    };
}

tpmqrt_wrapper!(
    /// Real Single Precision implementation of tpmqrt
    stpmqrt,
    f32,
    Trans::ConjugateTranspose
);
tpmqrt_wrapper!(
    /// Real Double Precision implementation of tpmqrt
    dtpmqrt,
    f64,
    Trans::ConjugateTranspose
);
tpmqrt_wrapper!(
    /// Complex Single Precision implementation of tpmqrt
    ctpmqrt,
    Complex<f32>,
    Trans::Transpose
);
tpmqrt_wrapper!(
    /// Complex Double Precision implementation of tpmqrt
    ztpmqrt,
    Complex<f64>,
    Trans::Transpose
);
