//! Reflectors for the RZ factorization: `larz` (apply one), `larzt` (form
//! the triangular factor) and `larzb` (apply a block).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larz` applies `H = I - tau·v·vᴴ` (whose `v` is `[1 0 … 0 v(1:l)]`) to
//! `C` from the left or right. `larzt` forms the `k`-by-`k` lower triangular
//! factor of a block reflector (backward, row-wise only) and `larzb` applies
//! the block reflector.
//!
//! # Arguments
//! See the reference documentation; `larz`'s `work` has length `n` (`Left`) or
//! `m` (`Right`), `larzb`'s is `ldwork`-by-`k`.
//!
//! # Errors
//! `larzt`: `direct` (1) and `storev` (2). `larzb`: `direct` (3), `storev` (4).

#![allow(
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

use crate::blas::gemm::gemm;
use crate::blas::gemv::gemv;
use crate::blas::ger::ger;
use crate::blas::trmm::trmm;
use crate::blas::trmv::trmv;
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget, vput};
use crate::options::{Diag, Direct, Side, Storev, Trans, Uplo};

pub(crate) const fn conj_trans<T: Scalar>() -> Trans {
    if std::mem::size_of::<T>() == std::mem::size_of::<T::Real>() {
        Trans::Transpose
    } else {
        Trans::ConjugateTranspose
    }
}

macro_rules! larz_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        pub fn $name(
            side: Side, m: i32, n: i32, l: i32, v: &FortranArray<$t>, incv: i32, tau: $t,
            c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) {
            larz(side, m as usize, n as usize, l as usize, v.get_data(), incv as usize, tau, c.get_data_mut(), ldc as usize, work.get_data_mut());
        }
    };
}

larz_wrapper!(
    /// Real Single Precision implementation of larz
    slarz,
    f32
);
larz_wrapper!(
    /// Real Double Precision implementation of larz
    dlarz,
    f64
);
larz_wrapper!(
    /// Complex Single Precision implementation of larz
    clarz,
    Complex<f32>
);
larz_wrapper!(
    /// Complex Double Precision implementation of larz
    zlarz,
    Complex<f64>
);

/// `H·C` or `C·H` for one reflector (`C` is `m`-by-`n`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn larz<T: Scalar + Number>(
    side: Side,
    m: usize,
    n: usize,
    l: usize,
    v: &[T],
    incv: usize,
    tau: T,
    c: &mut [T],
    ldc: usize,
    work: &mut [T],
) {
    let (zero, one) = (T::zero(), T::one());
    if tau == zero {
        return;
    }
    let mtau = tau.scale_real(-<T::Real as num_core::One>::one());
    let ct = conj_trans::<T>();
    let vv = vget(v, 0, incv, l);
    if side == Side::Left {
        for j in 0..n {
            work[j] = c[j * ldc];
        }
        for w in work.iter_mut().take(n) {
            *w = w.conjugate();
        }
        if n > 0 && l > 0 {
            let am = block(c, m - l, ldc, l, n);
            let mut y = vget(work, 0, 1, n);
            let _ = gemv(
                ct,
                l as i32,
                n as i32,
                one,
                &am,
                l.max(1) as i32,
                &vv,
                1,
                one,
                &mut y,
                1,
            );
            vput(work, 0, 1, n, &y);
        }
        for w in work.iter_mut().take(n) {
            *w = w.conjugate();
        }
        // C(1,:) += -tau * work
        if mtau.abs1() != <T::Real as num_core::Zero>::zero() {
            for j in 0..n {
                c[j * ldc] = c[j * ldc] + mtau * work[j];
            }
        }
        let yv = vget(work, 0, 1, n);
        let mut cm = block(c, m - l, ldc, l, n);
        let _ = ger(
            false,
            l as i32,
            n as i32,
            mtau,
            &vv,
            1,
            &yv,
            1,
            &mut cm,
            l.max(1) as i32,
        );
        put_block(c, m - l, ldc, l, n, &cm);
    } else {
        for i in 0..m {
            work[i] = c[i];
        }
        if m > 0 && l > 0 {
            let am = block(c, (n - l) * ldc, ldc, m, l);
            let mut y = vget(work, 0, 1, m);
            let _ = gemv(
                Trans::NoTranspose,
                m as i32,
                l as i32,
                one,
                &am,
                m.max(1) as i32,
                &vv,
                1,
                one,
                &mut y,
                1,
            );
            vput(work, 0, 1, m, &y);
        }
        if mtau.abs1() != <T::Real as num_core::Zero>::zero() {
            for i in 0..m {
                c[i] = c[i] + mtau * work[i];
            }
        }
        let xv = vget(work, 0, 1, m);
        let mut cm = block(c, (n - l) * ldc, ldc, m, l);
        let _ = ger(
            true,
            m as i32,
            l as i32,
            mtau,
            &xv,
            1,
            &vv,
            1,
            &mut cm,
            m.max(1) as i32,
        );
        put_block(c, (n - l) * ldc, ldc, m, l, &cm);
    }
}

macro_rules! larzt_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            direct: Direct, storev: Storev, n: i32, k: i32, v: &mut FortranArray<$t>, ldv: i32,
            tau: &FortranArray<$t>, t: &mut FortranArray<$t>, ldt: i32,
        ) -> Result<()> {
            if direct != Direct::Backward {
                return Err(LapackError::invalid_argument(1, "only DIRECT = Backward is supported"));
            } else if storev != Storev::Rowwise {
                return Err(LapackError::invalid_argument(2, "only STOREV = Rowwise is supported"));
            }
            larzt(n as usize, k as usize, v.get_data_mut(), ldv as usize, tau.get_data(), t.get_data_mut(), ldt as usize);
            Ok(())
        }
    };
}

larzt_wrapper!(
    /// Real Single Precision implementation of larzt
    slarzt,
    f32
);
larzt_wrapper!(
    /// Real Double Precision implementation of larzt
    dlarzt,
    f64
);
larzt_wrapper!(
    /// Complex Single Precision implementation of larzt
    clarzt,
    Complex<f32>
);
larzt_wrapper!(
    /// Complex Double Precision implementation of larzt
    zlarzt,
    Complex<f64>
);

pub(crate) fn larzt<T: Scalar + Number>(
    n: usize,
    k: usize,
    v: &mut [T],
    ldv: usize,
    tau: &[T],
    t: &mut [T],
    ldt: usize,
) {
    let zero = T::zero();
    let it = |i: usize, j: usize| (i - 1) + (j - 1) * ldt;
    for i in (1..=k).rev() {
        if tau[i - 1] == zero {
            for j in i..=k {
                t[it(j, i)] = zero;
            }
        } else {
            if i < k {
                for j in 0..n {
                    let p = (i - 1) + j * ldv;
                    v[p] = v[p].conjugate();
                }
                let mtau = tau[i - 1].scale_real(-<T::Real as num_core::One>::one());
                let vc = v.to_vec();
                crate::tpqrt::gemv_w(
                    Trans::NoTranspose,
                    k - i,
                    n,
                    mtau,
                    (&vc, i, ldv),
                    (&vc, i - 1, ldv),
                    zero,
                    (t, it(i + 1, i), 1),
                );
                for j in 0..n {
                    let p = (i - 1) + j * ldv;
                    v[p] = v[p].conjugate();
                }
                let tc = t.to_vec();
                let am = block(&tc, it(i + 1, i + 1), ldt, k - i, k - i);
                let mut y = vget(t, it(i + 1, i), 1, k - i);
                let _ = trmv(
                    Uplo::Lower,
                    Trans::NoTranspose,
                    Diag::NonUnit,
                    (k - i) as i32,
                    &am,
                    (k - i).max(1) as i32,
                    &mut y,
                    1,
                );
                vput(t, it(i + 1, i), 1, k - i, &y);
            }
            t[it(i, i)] = tau[i - 1];
        }
    }
}

macro_rules! larzb_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $bad:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side, trans: Trans, direct: Direct, storev: Storev, m: i32, n: i32, k: i32, l: i32,
            v: &mut FortranArray<$t>, ldv: i32, t: &mut FortranArray<$t>, ldt: i32, c: &mut FortranArray<$t>,
            ldc: i32, work: &mut FortranArray<$t>, ldwork: i32,
        ) -> Result<()> {
            if m <= 0 || n <= 0 {
                return Ok(());
            }
            if direct != Direct::Backward {
                return Err(LapackError::invalid_argument(3, "only DIRECT = Backward is supported"));
            } else if storev != Storev::Rowwise {
                return Err(LapackError::invalid_argument(4, "only STOREV = Rowwise is supported"));
            }
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            larzb(
                side, trans, m as usize, n as usize, k as usize, l as usize, v.get_data_mut(), ldv as usize,
                t.get_data_mut(), ldt as usize, c.get_data_mut(), ldc as usize, work.get_data_mut(), ldwork as usize,
            );
            Ok(())
        }
    };
}

larzb_wrapper!(
    /// Real Single Precision implementation of larzb
    slarzb,
    f32,
    Trans::ConjugateTranspose
);
larzb_wrapper!(
    /// Real Double Precision implementation of larzb
    dlarzb,
    f64,
    Trans::ConjugateTranspose
);
larzb_wrapper!(
    /// Complex Single Precision implementation of larzb
    clarzb,
    Complex<f32>,
    Trans::Transpose
);
larzb_wrapper!(
    /// Complex Double Precision implementation of larzb
    zlarzb,
    Complex<f64>,
    Trans::Transpose
);

#[allow(clippy::too_many_arguments)]
pub(crate) fn larzb<T: Scalar + Number>(
    side: Side,
    trans: Trans,
    m: usize,
    n: usize,
    k: usize,
    l: usize,
    v: &mut [T],
    ldv: usize,
    t: &mut [T],
    ldt: usize,
    c: &mut [T],
    ldc: usize,
    work: &mut [T],
    ldw: usize,
) {
    let one = T::one();
    let mone = one.scale_real(-<T::Real as num_core::One>::one());
    let ct = conj_trans::<T>();
    let transt = if trans == Trans::NoTranspose {
        ct
    } else {
        Trans::NoTranspose
    };
    let complex = std::mem::size_of::<T>() != std::mem::size_of::<T::Real>();
    let iw = |i: usize, j: usize| (i - 1) + (j - 1) * ldw;
    let it = |i: usize, j: usize| (i - 1) + (j - 1) * ldt;
    if side == Side::Left {
        for j in 1..=k {
            for i in 0..n {
                work[iw(1 + i, j)] = c[(j - 1) + i * ldc];
            }
        }
        if l > 0 {
            // WORK(N x K) += C(M-L+1:M, :)^T * V^(H or T)
            let ta = Trans::Transpose;
            let tb = if complex {
                Trans::ConjugateTranspose
            } else {
                Trans::Transpose
            };
            let am = block(c, m - l, ldc, l, n);
            let bm = block(v, 0, ldv, k, l);
            let mut cm = block(work, 0, ldw, n, k);
            let _ = gemm(
                ta,
                tb,
                n as i32,
                k as i32,
                l as i32,
                one,
                &am,
                l.max(1) as i32,
                &bm,
                k.max(1) as i32,
                one,
                &mut cm,
                n.max(1) as i32,
            );
            put_block(work, 0, ldw, n, k, &cm);
        }
        {
            let tm = block(t, 0, ldt, k, k);
            let mut wm = block(work, 0, ldw, n, k);
            let _ = trmm(
                Side::Right,
                Uplo::Lower,
                transt,
                Diag::NonUnit,
                n as i32,
                k as i32,
                one,
                &tm,
                k.max(1) as i32,
                &mut wm,
                n.max(1) as i32,
            );
            put_block(work, 0, ldw, n, k, &wm);
        }
        for j in 0..n {
            for i in 1..=k {
                c[(i - 1) + j * ldc] = c[(i - 1) + j * ldc] - work[iw(j + 1, i)];
            }
        }
        if l > 0 {
            let am = block(v, 0, ldv, k, l);
            let bm = block(work, 0, ldw, n, k);
            let mut cm = block(c, m - l, ldc, l, n);
            let _ = gemm(
                Trans::Transpose,
                Trans::Transpose,
                l as i32,
                n as i32,
                k as i32,
                mone,
                &am,
                k.max(1) as i32,
                &bm,
                n.max(1) as i32,
                one,
                &mut cm,
                l.max(1) as i32,
            );
            put_block(c, m - l, ldc, l, n, &cm);
        }
    } else {
        for j in 1..=k {
            for i in 1..=m {
                work[iw(i, j)] = c[(i - 1) + (j - 1) * ldc];
            }
        }
        if l > 0 {
            let am = block(c, (n - l) * ldc, ldc, m, l);
            let bm = block(v, 0, ldv, k, l);
            let mut cm = block(work, 0, ldw, m, k);
            let _ = gemm(
                Trans::NoTranspose,
                Trans::Transpose,
                m as i32,
                k as i32,
                l as i32,
                one,
                &am,
                m.max(1) as i32,
                &bm,
                k.max(1) as i32,
                one,
                &mut cm,
                m.max(1) as i32,
            );
            put_block(work, 0, ldw, m, k, &cm);
        }
        // conj the lower triangle columns of T around the multiplication (complex only)
        for j in 1..=k {
            for i in j..=k {
                let p = it(i, j);
                t[p] = t[p].conjugate();
            }
        }
        {
            let tm = block(t, 0, ldt, k, k);
            let mut wm = block(work, 0, ldw, m, k);
            let _ = trmm(
                Side::Right,
                Uplo::Lower,
                trans,
                Diag::NonUnit,
                m as i32,
                k as i32,
                one,
                &tm,
                k.max(1) as i32,
                &mut wm,
                m.max(1) as i32,
            );
            put_block(work, 0, ldw, m, k, &wm);
        }
        for j in 1..=k {
            for i in j..=k {
                let p = it(i, j);
                t[p] = t[p].conjugate();
            }
        }
        for j in 1..=k {
            for i in 1..=m {
                c[(i - 1) + (j - 1) * ldc] = c[(i - 1) + (j - 1) * ldc] - work[iw(i, j)];
            }
        }
        for j in 0..l {
            for i in 0..k {
                let p = i + j * ldv;
                v[p] = v[p].conjugate();
            }
        }
        if l > 0 {
            let am = block(work, 0, ldw, m, k);
            let bm = block(v, 0, ldv, k, l);
            let mut cm = block(c, (n - l) * ldc, ldc, m, l);
            let _ = gemm(
                Trans::NoTranspose,
                Trans::NoTranspose,
                m as i32,
                l as i32,
                k as i32,
                mone,
                &am,
                m.max(1) as i32,
                &bm,
                k.max(1) as i32,
                one,
                &mut cm,
                m.max(1) as i32,
            );
            put_block(c, (n - l) * ldc, ldc, m, l, &cm);
        }
        for j in 0..l {
            for i in 0..k {
                let p = i + j * ldv;
                v[p] = v[p].conjugate();
            }
        }
    }
}
