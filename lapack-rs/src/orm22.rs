//! Multiplies a general matrix by a banded orthogonal/unitary matrix (`orm22`, `unm22`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `orm22` (real) and `unm22` (complex) overwrite the `m`-by-`n` matrix `C`
//! with `Q·C`, `Qᴴ·C`, `C·Q` or `C·Qᴴ`, where `Q = [Q11 Q12; Q21 Q22]` is a
//! banded orthogonal/unitary matrix with `Q12` upper and `Q21` lower
//! triangular (see the reference for the block shapes).
//!
//! # Arguments
//! - `side`, `trans`: Which product (`Trans::Transpose` for the real routines,
//!   `Trans::ConjugateTranspose` for the complex ones).
//! - `m`, `n`, `n1`, `n2`: Shapes, with `n1 + n2` the order of `Q`.
//! - `q`, `ldq`, `c`, `ldc`: The matrices; `c` is overwritten.
//! - `work`: Workspace; its length is `LWORK` (at least `max(1, order of Q)`).
//!
//! # Errors
//! Validates `trans` (2), `m` (3), `n` (4), `n1` (5), `n2` (6), `ldq` (8),
//! `ldc` (10) and `work` (12).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::manual_memcpy,
    clippy::cast_lossless,
    clippy::redundant_clone,
    clippy::branches_sharing_code
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::larfb_gett::{gemm_w, trmm_w};
use crate::options::{Diag, Side, Trans, Uplo};

/// `xLACPY('All', m, n, A(ao), lda, B(bo), ldb)` on windows of different slices.
pub(crate) fn lacpy_w<T: Copy>(
    m: usize,
    n: usize,
    a: &[T],
    ao: usize,
    lda: usize,
    b: &mut [T],
    bo: usize,
    ldb: usize,
) {
    for j in 0..n {
        for i in 0..m {
            b[bo + i + j * ldb] = a[ao + i + j * lda];
        }
    }
}

/// The kernel: `ct` is the reference's `'T'`/`'C'` (anything but `'N'`) op.
pub(crate) fn orm22_core<T: Scalar + Number>(
    side: Side,
    notran: bool,
    ct: Trans,
    m: usize,
    n: usize,
    n1: usize,
    n2: usize,
    q: &[T],
    ldq: usize,
    c: &mut [T],
    ldc: usize,
    work: &mut [T],
    lwork: usize,
) where
    T::Real: num_core::NumCast,
{
    let one = T::one();
    let left = side == Side::Left;
    let nq = if left { m } else { n };
    let lwkopt = m * n;
    let set1 = |w: &mut [T], v: usize| {
        w[0] = T::from_real(<T::Real as num_core::NumCast>::from(v).unwrap());
    };
    if m == 0 || n == 0 {
        set1(work, 1);
        return;
    }
    let tr = if notran { Trans::NoTranspose } else { ct };
    if n1 == 0 {
        trmm_w(
            side,
            Uplo::Upper,
            tr,
            Diag::NonUnit,
            m,
            n,
            one,
            q,
            0,
            ldq,
            c,
            0,
            ldc,
        );
        set1(work, 1);
        return;
    } else if n2 == 0 {
        trmm_w(
            side,
            Uplo::Lower,
            tr,
            Diag::NonUnit,
            m,
            n,
            one,
            q,
            0,
            ldq,
            c,
            0,
            ldc,
        );
        set1(work, 1);
        return;
    }
    let nb = 1.max(lwork.min(lwkopt) / nq);
    let q11 = 0;
    let q21 = n1;
    let q12 = n2 * ldq;
    let q22 = n1 + n2 * ldq;
    let nn = Trans::NoTranspose;
    if left {
        let mut i = 0;
        while i < n {
            let len = nb.min(n - i);
            let ldw = m;
            let ci = i * ldc;
            if notran {
                lacpy_w(n1, len, c, n2 + ci, ldc, work, 0, ldw);
                trmm_w(
                    Side::Left,
                    Uplo::Lower,
                    nn,
                    Diag::NonUnit,
                    n1,
                    len,
                    one,
                    q,
                    q12,
                    ldq,
                    work,
                    0,
                    ldw,
                );
                gemm_w(
                    nn, nn, n1, len, n2, one, q, q11, ldq, c, ci, ldc, one, work, 0, ldw,
                );
                lacpy_w(n2, len, c, ci, ldc, work, n1, ldw);
                trmm_w(
                    Side::Left,
                    Uplo::Upper,
                    nn,
                    Diag::NonUnit,
                    n2,
                    len,
                    one,
                    q,
                    q21,
                    ldq,
                    work,
                    n1,
                    ldw,
                );
                gemm_w(
                    nn,
                    nn,
                    n2,
                    len,
                    n1,
                    one,
                    q,
                    q22,
                    ldq,
                    c,
                    n2 + ci,
                    ldc,
                    one,
                    work,
                    n1,
                    ldw,
                );
                lacpy_w(m, len, work, 0, ldw, c, ci, ldc);
            } else {
                lacpy_w(n2, len, c, n1 + ci, ldc, work, 0, ldw);
                trmm_w(
                    Side::Left,
                    Uplo::Upper,
                    ct,
                    Diag::NonUnit,
                    n2,
                    len,
                    one,
                    q,
                    q21,
                    ldq,
                    work,
                    0,
                    ldw,
                );
                gemm_w(
                    ct, nn, n2, len, n1, one, q, q11, ldq, c, ci, ldc, one, work, 0, ldw,
                );
                lacpy_w(n1, len, c, ci, ldc, work, n2, ldw);
                trmm_w(
                    Side::Left,
                    Uplo::Lower,
                    ct,
                    Diag::NonUnit,
                    n1,
                    len,
                    one,
                    q,
                    q12,
                    ldq,
                    work,
                    n2,
                    ldw,
                );
                gemm_w(
                    ct,
                    nn,
                    n1,
                    len,
                    n2,
                    one,
                    q,
                    q22,
                    ldq,
                    c,
                    n1 + ci,
                    ldc,
                    one,
                    work,
                    n2,
                    ldw,
                );
                lacpy_w(m, len, work, 0, ldw, c, ci, ldc);
            }
            i += nb;
        }
    } else {
        let mut i = 0;
        while i < m {
            let len = nb.min(m - i);
            let ldw = len;
            if notran {
                lacpy_w(len, n2, c, i + n1 * ldc, ldc, work, 0, ldw);
                trmm_w(
                    Side::Right,
                    Uplo::Upper,
                    nn,
                    Diag::NonUnit,
                    len,
                    n2,
                    one,
                    q,
                    q21,
                    ldq,
                    work,
                    0,
                    ldw,
                );
                gemm_w(
                    nn, nn, len, n2, n1, one, c, i, ldc, q, q11, ldq, one, work, 0, ldw,
                );
                lacpy_w(len, n1, c, i, ldc, work, n2 * ldw, ldw);
                trmm_w(
                    Side::Right,
                    Uplo::Lower,
                    nn,
                    Diag::NonUnit,
                    len,
                    n1,
                    one,
                    q,
                    q12,
                    ldq,
                    work,
                    n2 * ldw,
                    ldw,
                );
                gemm_w(
                    nn,
                    nn,
                    len,
                    n1,
                    n2,
                    one,
                    c,
                    i + n1 * ldc,
                    ldc,
                    q,
                    q22,
                    ldq,
                    one,
                    work,
                    n2 * ldw,
                    ldw,
                );
                lacpy_w(len, n, work, 0, ldw, c, i, ldc);
            } else {
                lacpy_w(len, n1, c, i + n2 * ldc, ldc, work, 0, ldw);
                trmm_w(
                    Side::Right,
                    Uplo::Lower,
                    ct,
                    Diag::NonUnit,
                    len,
                    n1,
                    one,
                    q,
                    q12,
                    ldq,
                    work,
                    0,
                    ldw,
                );
                gemm_w(
                    nn, ct, len, n1, n2, one, c, i, ldc, q, q11, ldq, one, work, 0, ldw,
                );
                lacpy_w(len, n2, c, i, ldc, work, n1 * ldw, ldw);
                trmm_w(
                    Side::Right,
                    Uplo::Upper,
                    ct,
                    Diag::NonUnit,
                    len,
                    n2,
                    one,
                    q,
                    q21,
                    ldq,
                    work,
                    n1 * ldw,
                    ldw,
                );
                gemm_w(
                    nn,
                    ct,
                    len,
                    n2,
                    n1,
                    one,
                    c,
                    i + n2 * ldc,
                    ldc,
                    q,
                    q22,
                    ldq,
                    one,
                    work,
                    n1 * ldw,
                    ldw,
                );
                lacpy_w(len, n, work, 0, ldw, c, i, ldc);
            }
            i += nb;
        }
    }
    set1(work, lwkopt);
}

macro_rules! orm22_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $ct:expr, $bad:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side, trans: Trans, m: i32, n: i32, n1: i32, n2: i32, q: &FortranArray<$t>, ldq: i32,
            c: &mut FortranArray<$t>, ldc: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            let notran = trans == Trans::NoTranspose;
            let nq = if side == Side::Left { m } else { n };
            let nw = if n1 == 0 || n2 == 0 { 1 } else { nq };
            let lwork = work.get_data().len() as i32;
            if !notran && trans != $ct {
                return bad(2, $bad);
            } else if m < 0 {
                return bad(3, "M must be non-negative");
            } else if n < 0 {
                return bad(4, "N must be non-negative");
            } else if n1 < 0 || n1 + n2 != nq {
                return bad(5, "N1 must be non-negative and N1 + N2 = order of Q");
            } else if n2 < 0 {
                return bad(6, "N2 must be non-negative");
            } else if ldq < 1.max(nq) {
                return bad(8, "LDQ must be at least max(1, order of Q)");
            } else if ldc < 1.max(m) {
                return bad(10, "LDC must be at least max(1, M)");
            } else if lwork < nw {
                return bad(12, "WORK is too short");
            }
            orm22_core(
                side, notran, $ct, m as usize, n as usize, n1 as usize, n2 as usize, q.get_data(), ldq as usize,
                c.get_data_mut(), ldc as usize, work.get_data_mut(), lwork as usize,
            );
            Ok(())
        }
    };
}

orm22_wrapper!(
    /// Real Single Precision implementation of orm22
    sorm22,
    f32,
    Trans::Transpose,
    "TRANS must be NoTranspose or Transpose"
);
orm22_wrapper!(
    /// Real Double Precision implementation of orm22
    dorm22,
    f64,
    Trans::Transpose,
    "TRANS must be NoTranspose or Transpose"
);
orm22_wrapper!(
    /// Complex Single Precision implementation of unm22
    cunm22,
    Complex<f32>,
    Trans::ConjugateTranspose,
    "TRANS must be NoTranspose or ConjugateTranspose"
);
orm22_wrapper!(
    /// Complex Double Precision implementation of unm22
    zunm22,
    Complex<f64>,
    Trans::ConjugateTranspose,
    "TRANS must be NoTranspose or ConjugateTranspose"
);
