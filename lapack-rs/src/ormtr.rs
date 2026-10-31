//! Multiplies a general matrix by the orthogonal/unitary matrix from
//! [`crate::sytrd`] / `hetrd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Overwrites the general `m` by `n` matrix `C` with `Q*C`, `Qᵀ*C`/`Qᴴ*C`,
//! `C*Q` or `C*Qᵀ`/`C*Qᴴ`, where `Q` is the orthogonal (unitary) matrix of
//! order `nq` (`m` for `Left`, `n` for `Right`) that reduced a symmetric
//! (Hermitian) matrix to tridiagonal form. The real forms are
//! `sormtr`/`dormtr`; the complex ones `cunmtr`/`zunmtr`.
//!
//! # Arguments
//! - `side`, `trans`: Which product to form (real: `NoTranspose`/`Transpose`;
//!   complex: `NoTranspose`/`ConjugateTranspose`).
//! - `uplo`: The triangle of `A` that `sytrd` was given.
//! - `m`, `n`: The dimensions of `C`.
//! - `a`, `lda`: The reflector vectors from `sytrd`.
//! - `tau`: The reflector scalars (dimension `nq-1`).
//! - `c`, `ldc`: `[in,out]` the matrix `C`.
//! - `work`: Workspace; its length is the reference's `LWORK`, at least
//!   `max(1, n)` (`Left`) or `max(1, m)` (`Right`); `*_work_size` gives the
//!   optimum.
//!
//! # Errors
//! Validates `trans` (3), `m` (4), `n` (5), `lda` (7), `ldc` (10) and the
//! length of `work` (11).

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_memcpy,
    clippy::missing_const_for_fn,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget};
use crate::ilaenv::ilaenv;
use crate::options::{Side, Trans, Uplo};
use crate::ormql::{cunmql, dormql, sormql, zunmql};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};

type Apply<T> = fn(
    Side,
    Trans,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
) -> Result<()>;

macro_rules! ormtr_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $bad:expr, $ql:literal, $qr:literal,
     $ormql:ident, $ormqr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side,
            uplo: Uplo,
            trans: Trans,
            m: i32,
            n: i32,
            a: &FortranArray<$t>,
            lda: i32,
            tau: &FortranArray<$t>,
            c: &mut FortranArray<$t>,
            ldc: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(3, "wrong TRANS for this precision"));
            }
            ormtr(side, uplo, trans, m, n, a, lda, tau, c, ldc, work, $ql, $qr, $ormql, $ormqr)
        }

        /// The workspace length (`LWORK`) this routine performs best with.
        #[must_use]
        pub fn $size(side: Side, uplo: Uplo, trans: Trans, m: i32, n: i32) -> i32 {
            lwkopt(side, uplo, trans, m, n, $ql, $qr)
        }
    };
}

ormtr_wrapper!(
    /// Real Single Precision implementation of `ormtr`
    sormtr,
    sormtr_work_size,
    f32,
    Trans::ConjugateTranspose,
    "SORMQL",
    "SORMQR",
    sormql,
    sormqr
);
ormtr_wrapper!(
    /// Real Double Precision implementation of `ormtr`
    dormtr,
    dormtr_work_size,
    f64,
    Trans::ConjugateTranspose,
    "DORMQL",
    "DORMQR",
    dormql,
    dormqr
);
ormtr_wrapper!(
    /// Complex Single Precision implementation of `unmtr`
    cunmtr,
    cunmtr_work_size,
    num_core::complex::Complex<f32>,
    Trans::Transpose,
    "CUNMQL",
    "CUNMQR",
    cunmql,
    cunmqr
);
ormtr_wrapper!(
    /// Complex Double Precision implementation of `unmtr`
    zunmtr,
    zunmtr_work_size,
    num_core::complex::Complex<f64>,
    Trans::Transpose,
    "ZUNMQL",
    "ZUNMQR",
    zunmql,
    zunmqr
);

fn lwkopt(side: Side, uplo: Uplo, trans: Trans, m: i32, n: i32, ql: &str, qr: &str) -> i32 {
    let left = side == Side::Left;
    let nw = if left { n.max(1) } else { m.max(1) };
    let opts = format!("{}{}", side.to_char(), trans.to_char());
    let nm = if uplo == Uplo::Upper { ql } else { qr };
    let nb = if left {
        ilaenv(1, nm, &opts, m - 1, n, m - 1, -1)
    } else {
        ilaenv(1, nm, &opts, m, n - 1, n - 1, -1)
    };
    nw * nb
}

fn ormtr<T: Scalar<Real = R> + Number, R: RealScalar>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    m: i32,
    n: i32,
    a: &FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    ql: &str,
    qr: &str,
    ormql: Apply<T>,
    ormqr: Apply<T>,
) -> Result<()> {
    let left = side == Side::Left;
    let upper = uplo == Uplo::Upper;
    let (nq, nw) = if left { (m, n.max(1)) } else { (n, m.max(1)) };
    if m < 0 {
        return Err(LapackError::invalid_argument(4, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(5, "N must be non-negative"));
    }
    if lda < 1.max(nq) {
        return Err(LapackError::invalid_argument(
            7,
            "LDA must be at least max(1, NQ)",
        ));
    }
    if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            10,
            "LDC must be at least max(1, M)",
        ));
    }
    let lwork = work.get_data().len() as i32;
    if lwork < nw {
        return Err(LapackError::invalid_argument(
            11,
            "WORK is shorter than the minimum workspace",
        ));
    }
    let opt = lwkopt(side, uplo, trans, m, n, ql, qr);
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    work.get_data_mut()[0] = as_t(opt);
    if m == 0 || n == 0 || nq == 1 {
        work.get_data_mut()[0] = as_t(1);
        return Ok(());
    }
    let (mi, ni) = if left { (m - 1, n) } else { (m, n - 1) };
    let (ld, ldcu) = (lda as usize, ldc as usize);
    let nqm = (nq - 1) as usize;
    let tw = vget(tau.get_data(), 0, 1, nqm);
    if upper {
        // A(1, 2): the nq-1 reflectors sit in columns 2..nq.
        let am = block(a.get_data(), ld, ld, nq as usize, nqm);
        let (cr, cc) = (mi as usize, ni as usize);
        let mut cm = block(c.get_data(), 0, ldcu, cr, cc);
        ormql(side, trans, mi, ni, nq - 1, &am, nq, &tw, &mut cm, mi, work)?;
        put_block(c.get_data_mut(), 0, ldcu, cr, cc, &cm);
    } else {
        let (i1, i2) = if left { (2, 1) } else { (1, 2) };
        let am = block(a.get_data(), 1, ld, nq as usize - 1, nqm);
        let coff = (i1 - 1) + (i2 - 1) * ldcu;
        let (cr, cc) = (mi as usize, ni as usize);
        let mut cm = block(c.get_data(), coff, ldcu, cr, cc);
        ormqr(
            side,
            trans,
            mi,
            ni,
            nq - 1,
            &am,
            nq - 1,
            &tw,
            &mut cm,
            mi,
            work,
        )?;
        put_block(c.get_data_mut(), coff, ldcu, cr, cc, &cm);
    }
    work.get_data_mut()[0] = as_t(opt);
    Ok(())
}
