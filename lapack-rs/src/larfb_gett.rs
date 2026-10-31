//! Applies a block reflector to a triangular-pentagonal pair (`larfb_gett`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `larfb_gett` applies the block reflector `H = I − V·T·Vᴴ` to the stacked
//! matrix `(A; B)` where `A` is `k`-by-`n` and `B` is `m`-by-`n`, the top `k`
//! rows of `V` being either the identity or a unit lower triangular `V1`
//! (see [`Ident`]); it is the building block of
//! [`crate::orgtsqr`] and [`crate::getsqrhrt`].
//!
//! # Arguments
//! - `ident`, `m`, `n`, `k`: The shape and the kind of `V1`.
//! - `t`, `ldt`: The `k`-by-`k` upper triangular block reflector factor.
//! - `a`, `lda`, `b`, `ldb`: The matrices, overwritten.
//! - `work`, `ldwork`: A `k`-by-`max(k, n - k)` workspace.
//!
//! The reference silently returns for out-of-range sizes, so this routine
//! reports nothing.

#![allow(
    clippy::cast_lossless,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::redundant_clone,
    clippy::unnecessary_to_owned,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::assign_op_pattern,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::type_complexity,
    clippy::unnecessary_cast,
    clippy::similar_names
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::helpers::lu::{gemm_buf, trmm_buf};
use crate::larz::conj_trans;
use crate::options::{Diag, Side, Trans, Uplo};

/// Whether the lower triangle of `A` holds the identity-prefixed reflectors
/// (`'I'`) or general Householder vectors (`'N'`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ident {
    /// The top `k` rows of the reflector matrix are the identity (`'I'`).
    Identity,
    /// The top `k` rows hold a unit lower triangular `V1` (`'N'`).
    General,
}

impl Ident {
    /// The reference character.
    #[must_use]
    pub const fn to_char(self) -> char {
        match self {
            Self::Identity => 'I',
            Self::General => 'N',
        }
    }
}

/// `xTRMM` on windows: `B(bo) := alpha * op(A(ao)) * B(bo)` (or `B * op(A)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn trmm_w<T: Scalar + Number>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: T,
    a: &[T],
    ao: usize,
    lda: usize,
    b: &mut [T],
    bo: usize,
    ldb: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let k = if side == Side::Left { m } else { n };
    let tri = k * k;
    let mut buf: Vec<T> = Vec::with_capacity(tri + m * n);
    for c in 0..k {
        for r in 0..k {
            buf.push(a[ao + r + c * lda]);
        }
    }
    for c in 0..n {
        for r in 0..m {
            buf.push(b[bo + r + c * ldb]);
        }
    }
    trmm_buf(
        side,
        uplo,
        trans,
        diag,
        m,
        n,
        alpha,
        &mut buf,
        0,
        k,
        k * k,
        m,
    );
    for c in 0..n {
        for r in 0..m {
            b[bo + r + c * ldb] = buf[k * k + r + c * m];
        }
    }
}

/// `xGEMM` on windows of (possibly the same) slices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gemm_w<T: Scalar + Number>(
    ta: Trans,
    tb: Trans,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: &[T],
    ao: usize,
    lda: usize,
    b: &[T],
    bo: usize,
    ldb: usize,
    beta: T,
    c: &mut [T],
    co: usize,
    ldc: usize,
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
    let mut buf: Vec<T> = Vec::with_capacity(ar * ac + br * bc + m * n);
    for j in 0..ac {
        for i in 0..ar {
            buf.push(a[ao + i + j * lda]);
        }
    }
    for j in 0..bc {
        for i in 0..br {
            buf.push(b[bo + i + j * ldb]);
        }
    }
    for j in 0..n {
        for i in 0..m {
            buf.push(c[co + i + j * ldc]);
        }
    }
    gemm_buf(
        ta,
        tb,
        m,
        n,
        k,
        alpha,
        &mut buf,
        0,
        ar.max(1),
        ar * ac,
        br.max(1),
        beta,
        ar * ac + br * bc,
        m.max(1),
    );
    for j in 0..n {
        for i in 0..m {
            c[co + i + j * ldc] = buf[ar * ac + br * bc + i + j * m];
        }
    }
}

/// The kernel on one buffer holding both `A` (at `ao`) and `B` (at `bo`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn larfb_gett_core<T, R>(
    ident: Ident,
    m: usize,
    n: usize,
    k: usize,
    t: &[T],
    to: usize,
    ldt: usize,
    buf: &mut [T],
    ao: usize,
    lda: usize,
    bo: usize,
    ldb: usize,
    work: &mut [T],
    ldwork: usize,
) where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    if n == 0 || k == 0 || k > n {
        return;
    }
    let (one, zero) = (T::one(), T::zero());
    let neg1 = one.scale_real(-R::one());
    let lnotident = ident != Ident::Identity;
    let ct = conj_trans::<T>();
    if n > k {
        for j in 0..n - k {
            for i in 0..k {
                work[i + j * ldwork] = buf[ao + i + (k + j) * lda];
            }
        }
        if lnotident {
            let a_copy = buf[..].to_vec();
            trmm_w(
                Side::Left,
                Uplo::Lower,
                ct,
                Diag::Unit,
                k,
                n - k,
                one,
                &a_copy,
                ao,
                lda,
                work,
                0,
                ldwork,
            );
        }
        if m > 0 {
            let bb = buf[..].to_vec();
            gemm_w(
                ct,
                Trans::NoTranspose,
                k,
                n - k,
                m,
                one,
                &bb,
                bo,
                ldb,
                &bb,
                bo + k * ldb,
                ldb,
                one,
                work,
                0,
                ldwork,
            );
        }
        trmm_w(
            Side::Left,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            k,
            n - k,
            one,
            t,
            to,
            ldt,
            work,
            0,
            ldwork,
        );
        if m > 0 {
            let bb = buf[..].to_vec();
            let wk = work.to_vec();
            gemm_w(
                Trans::NoTranspose,
                Trans::NoTranspose,
                m,
                n - k,
                k,
                neg1,
                &bb,
                bo,
                ldb,
                &wk,
                0,
                ldwork,
                one,
                buf,
                bo + k * ldb,
                ldb,
            );
        }
        if lnotident {
            let a_copy = buf[..].to_vec();
            trmm_w(
                Side::Left,
                Uplo::Lower,
                Trans::NoTranspose,
                Diag::Unit,
                k,
                n - k,
                one,
                &a_copy,
                ao,
                lda,
                work,
                0,
                ldwork,
            );
        }
        for j in 0..n - k {
            for i in 0..k {
                let idx = ao + i + (k + j) * lda;
                buf[idx] = buf[idx] - work[i + j * ldwork];
            }
        }
    }
    for j in 0..k {
        for i in 0..=j {
            work[i + j * ldwork] = buf[ao + i + j * lda];
        }
    }
    for j in 0..k.saturating_sub(1) {
        for i in j + 1..k {
            work[i + j * ldwork] = zero;
        }
    }
    if lnotident {
        let a_copy = buf[..].to_vec();
        trmm_w(
            Side::Left,
            Uplo::Lower,
            ct,
            Diag::Unit,
            k,
            k,
            one,
            &a_copy,
            ao,
            lda,
            work,
            0,
            ldwork,
        );
    }
    trmm_w(
        Side::Left,
        Uplo::Upper,
        Trans::NoTranspose,
        Diag::NonUnit,
        k,
        k,
        one,
        t,
        to,
        ldt,
        work,
        0,
        ldwork,
    );
    if m > 0 {
        let wk = work.to_vec();
        trmm_w(
            Side::Right,
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            m,
            k,
            neg1,
            &wk,
            0,
            ldwork,
            buf,
            bo,
            ldb,
        );
    }
    if lnotident {
        let a_copy = buf[..].to_vec();
        trmm_w(
            Side::Left,
            Uplo::Lower,
            Trans::NoTranspose,
            Diag::Unit,
            k,
            k,
            one,
            &a_copy,
            ao,
            lda,
            work,
            0,
            ldwork,
        );
        for j in 0..k.saturating_sub(1) {
            for i in j + 1..k {
                buf[ao + i + j * lda] = work[i + j * ldwork].scale_real(-R::one());
            }
        }
    }
    for j in 0..k {
        for i in 0..=j {
            let idx = ao + i + j * lda;
            buf[idx] = buf[idx] - work[i + j * ldwork];
        }
    }
}

macro_rules! larfb_gett_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        pub fn $name(
            ident: Ident, m: i32, n: i32, k: i32, t: &FortranArray<$t>, ldt: i32, a: &mut FortranArray<$t>, lda: i32,
            b: &mut FortranArray<$t>, ldb: i32, work: &mut FortranArray<$t>, ldwork: i32,
        ) {
            if m < 0 || n <= 0 || k == 0 || k > n {
                return;
            }
            let (lda_u, ldb_u) = (lda as usize, ldb as usize);
            // one buffer: A (full array) followed by B
            let al = a.get_data().len();
            let mut buf: Vec<$t> = a.get_data().to_vec();
            buf.extend_from_slice(b.get_data());
            larfb_gett_core(
                ident, m as usize, n as usize, k as usize, t.get_data(), 0, ldt as usize, &mut buf, 0, lda_u, al, ldb_u,
                work.get_data_mut(), ldwork as usize,
            );
            a.get_data_mut().copy_from_slice(&buf[..al]);
            b.get_data_mut().copy_from_slice(&buf[al..]);
        }
    };
}

larfb_gett_wrapper!(
    /// Real Single Precision implementation of `larfb_gett`
    slarfb_gett,
    f32
);
larfb_gett_wrapper!(
    /// Real Double Precision implementation of `larfb_gett`
    dlarfb_gett,
    f64
);
larfb_gett_wrapper!(
    /// Complex Single Precision implementation of `larfb_gett`
    clarfb_gett,
    Complex<f32>
);
larfb_gett_wrapper!(
    /// Complex Double Precision implementation of `larfb_gett`
    zlarfb_gett,
    Complex<f64>
);
