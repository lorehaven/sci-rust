//! Generalized QR and RQ factorizations: `ggqrf`, `ggrqf`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ggqrf` computes the generalized QR factorization of an `n`-by-`m` matrix
//! `A` and an `n`-by-`p` matrix `B`: `A = Q·R`, `B = Q·T·Z`. `ggrqf` computes
//! the generalized RQ factorization of an `m`-by-`n` matrix `A` and a
//! `p`-by-`n` matrix `B`: `A = R·Q`, `B = Z·T·Q`.
//!
//! # Arguments
//! - `n`, `m`, `p` (`m`, `p`, `n` for `ggrqf`): The dimensions.
//! - `a`, `lda`, `taua`, `b`, `ldb`, `taub`: The matrices and the scalar
//!   factors of the reflectors.
//! - `work`: `lwork` is its length; `work(1)` returns the optimal length.
//!   The `*_work_size` functions give the query result.
//!
//! # Errors
//! The dimensions, `lda`, `ldb` and the length of `work`.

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

use crate::error::{LapackError, Result};
use crate::geqlf::{cgerqf, dgerqf, sgerqf, zgerqf};
use crate::geqrf::{cgeqrf, dgeqrf, sgeqrf, zgeqrf};
use crate::ilaenv::ilaenv;
use crate::options::{Side, Trans};
use crate::ormqr::{cunmqr, dormqr, sormqr, zunmqr};
use crate::ormrq::{cunmrq, dormrq, sormrq, zunmrq};

type Fa<T> = FortranArray<T>;

/// The `work(1)` the reference `ormqr` returns (this crate's does not set it).
pub(crate) fn ormqr_lwkopt(name: &str, side: Side, trans: Trans, m: i32, n: i32, k: i32) -> i32 {
    if m == 0 || n == 0 || k == 0 {
        return 1;
    }
    let nw = if side == Side::Left {
        n.max(1)
    } else {
        m.max(1)
    };
    let nb = 64.min(ilaenv(
        1,
        name,
        &format!("{}{}", side.to_char(), trans.to_char()),
        m,
        n,
        k,
        -1,
    ));
    nw * nb + 65 * nb
}

macro_rules! ggqrf_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $qrf:ident, $rqf:ident, $mqr:ident, $trans:expr,
     $pq:literal, $pr:literal, $pm:literal) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, m: i32, p: i32, a: &mut Fa<$t>, lda: i32, taua: &mut Fa<$t>, b: &mut Fa<$t>,
            ldb: i32, taub: &mut Fa<$t>, work: &mut Fa<$t>,
        ) -> Result<()> {
            let lwork = work.len() as i32;
            let wmax = 1.max(n).max(m).max(p);
            if n < 0 {
                return Err(LapackError::invalid_argument(1, "N must be non-negative"));
            } else if m < 0 {
                return Err(LapackError::invalid_argument(2, "M must be non-negative"));
            } else if p < 0 {
                return Err(LapackError::invalid_argument(3, "P must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            } else if ldb < 1.max(n) {
                return Err(LapackError::invalid_argument(8, "LDB must be at least max(1, N)"));
            } else if lwork < wmax {
                return Err(LapackError::invalid_argument(11, "LWORK is too small"));
            }
            $qrf(n, m, a, lda, taua, work)?;
            let mut lopt = work.get_data()[0].real_part() as i32;
            $mqr(Side::Left, $trans, n, p, n.min(m), a, lda, taua, b, ldb, work)?;
            // `ormqr` leaves its optimal length in `work(1)`; ours does not.
            let lw_mqr = ormqr_lwkopt($pm, Side::Left, $trans, n, p, n.min(m));
            lopt = lopt.max(lw_mqr);
            $rqf(n, p, b, ldb, taub, work)?;
            let w = lopt.max(work.get_data()[0].real_part() as i32);
            work.get_data_mut()[0] = <$t as Scalar>::from_real(<<$t as Scalar>::Real as num_core::NumCast>::from(w).unwrap());
            Ok(())
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(n: i32, m: i32, p: i32) -> i32 {
            let nb1 = ilaenv(1, $pq, " ", n, m, -1, -1);
            let nb2 = ilaenv(1, $pr, " ", n, p, -1, -1);
            let nb3 = ilaenv(1, $pm, " ", n, m, p, -1);
            1.max(n.max(m).max(p) * nb1.max(nb2).max(nb3))
        }
    };
}

ggqrf_wrapper!(
    /// Real Single Precision implementation of `ggqrf`
    sggqrf,
    sggqrf_work_size,
    f32,
    sgeqrf,
    sgerqf,
    sormqr,
    Trans::Transpose,
    "SGEQRF",
    "SGERQF",
    "SORMQR"
);
ggqrf_wrapper!(
    /// Real Double Precision implementation of `ggqrf`
    dggqrf,
    dggqrf_work_size,
    f64,
    dgeqrf,
    dgerqf,
    dormqr,
    Trans::Transpose,
    "DGEQRF",
    "DGERQF",
    "DORMQR"
);
ggqrf_wrapper!(
    /// Complex Single Precision implementation of `ggqrf`
    cggqrf,
    cggqrf_work_size,
    Complex<f32>,
    cgeqrf,
    cgerqf,
    cunmqr,
    Trans::ConjugateTranspose,
    "CGEQRF",
    "CGERQF",
    "CUNMQR"
);
ggqrf_wrapper!(
    /// Complex Double Precision implementation of `ggqrf`
    zggqrf,
    zggqrf_work_size,
    Complex<f64>,
    zgeqrf,
    zgerqf,
    zunmqr,
    Trans::ConjugateTranspose,
    "ZGEQRF",
    "ZGERQF",
    "ZUNMQR"
);

macro_rules! ggrqf_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $qrf:ident, $rqf:ident, $mrq:ident, $trans:expr,
     $pq:literal, $pr:literal, $pm:literal) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, p: i32, n: i32, a: &mut Fa<$t>, lda: i32, taua: &mut Fa<$t>, b: &mut Fa<$t>,
            ldb: i32, taub: &mut Fa<$t>, work: &mut Fa<$t>,
        ) -> Result<()> {
            let lwork = work.len() as i32;
            let wmax = 1.max(n).max(m).max(p);
            if m < 0 {
                return Err(LapackError::invalid_argument(1, "M must be non-negative"));
            } else if p < 0 {
                return Err(LapackError::invalid_argument(2, "P must be non-negative"));
            } else if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if lda < 1.max(m) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, M)"));
            } else if ldb < 1.max(p) {
                return Err(LapackError::invalid_argument(8, "LDB must be at least max(1, P)"));
            } else if lwork < wmax {
                return Err(LapackError::invalid_argument(11, "LWORK is too small"));
            }
            $rqf(m, n, a, lda, taua, work)?;
            let mut lopt = work.get_data()[0].real_part() as i32;
            // A(max(1, m-n+1), 1) as a window with the same leading dimension
            let off = (1.max(m - n + 1) - 1) as usize;
            let ncols = n.max(0) as usize;
            let mut tail = a.get_data()[off.min(a.get_data().len())..].to_vec();
            tail.resize((lda as usize * ncols).max(1), <$t as num_core::Zero>::zero());
            let aw = FortranArray::new(&tail, &[(lda as usize).max(1), ncols.max(1)]);
            $mrq(Side::Right, $trans, p, n, m.min(n), &aw, lda, taua, b, ldb, work)?;
            lopt = lopt.max(work.get_data()[0].real_part() as i32);
            $qrf(p, n, b, ldb, taub, work)?;
            let w = lopt.max(work.get_data()[0].real_part() as i32);
            work.get_data_mut()[0] = <$t as Scalar>::from_real(<<$t as Scalar>::Real as num_core::NumCast>::from(w).unwrap());
            Ok(())
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(m: i32, p: i32, n: i32) -> i32 {
            let nb1 = ilaenv(1, $pr, " ", m, n, -1, -1);
            let nb2 = ilaenv(1, $pq, " ", p, n, -1, -1);
            let nb3 = ilaenv(1, $pm, " ", m, n, p, -1);
            1.max(n.max(m).max(p) * nb1.max(nb2).max(nb3))
        }
    };
}

ggrqf_wrapper!(
    /// Real Single Precision implementation of `ggrqf`
    sggrqf,
    sggrqf_work_size,
    f32,
    sgeqrf,
    sgerqf,
    sormrq,
    Trans::Transpose,
    "SGEQRF",
    "SGERQF",
    "SORMRQ"
);
ggrqf_wrapper!(
    /// Real Double Precision implementation of `ggrqf`
    dggrqf,
    dggrqf_work_size,
    f64,
    dgeqrf,
    dgerqf,
    dormrq,
    Trans::Transpose,
    "DGEQRF",
    "DGERQF",
    "DORMRQ"
);
ggrqf_wrapper!(
    /// Complex Single Precision implementation of `ggrqf`
    cggrqf,
    cggrqf_work_size,
    Complex<f32>,
    cgeqrf,
    cgerqf,
    cunmrq,
    Trans::ConjugateTranspose,
    "CGEQRF",
    "CGERQF",
    "CUNMRQ"
);
ggrqf_wrapper!(
    /// Complex Double Precision implementation of `ggrqf`
    zggrqf,
    zggrqf_work_size,
    Complex<f64>,
    zgeqrf,
    zgerqf,
    zunmrq,
    Trans::ConjugateTranspose,
    "ZGEQRF",
    "ZGERQF",
    "ZUNMRQ"
);
