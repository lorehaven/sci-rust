//! Multiplies a general matrix by the orthogonal (unitary) matrix `Q`
//! determined by [`crate::gehrd`].
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ormhr` overwrites the general real (complex, `unmhr`) `m` by `n` matrix
//! `C` with `Q * C`, `Qᴴ * C`, `C * Q` or `C * Qᴴ`, where
//! `Q = H(ilo) H(ilo+1) ... H(ihi-1)` is the product of `ihi - ilo`
//! reflectors of order `nq` returned by [`crate::gehrd`].
//!
//! # Arguments
//! - `side`: Apply `Q` from the left or right.
//! - `trans`: [`Trans::NoTranspose`], or the transpose (real) / conjugate
//!   transpose (complex).
//! - `m`, `n`: The dimensions of `C`.
//! - `ilo`, `ihi`: The values given to [`crate::gehrd`]; `ilo = 1`,
//!   `ihi = 0` if `nq = 0`, else `1 <= ilo <= ihi <= nq`.
//! - `a`, `lda`: The reflectors from [`crate::gehrd`]; `lda >= max(1, nq)`
//!   where `nq = m` (left) or `n` (right).
//! - `tau`: The scalar factors, dimension `nq - 1`.
//! - `c`, `ldc`: `[in,out]` the matrix; `ldc >= max(1, m)`.
//! - `work`: Workspace; its length plays the reference's `LWORK`, at least
//!   `max(1, n)` (left) or `max(1, m)` (right).
//!   [`dormhr_work_size`] and friends give the optimum.
//!
//! # Errors
//! Validates `trans` for the precision (2), `m` (3), `n` (4), `ilo` (5),
//! `ihi` (6), `lda` (8), `ldc` (11) and the length of `work` (12).
//!
//! # Note
//! [`crate::ormqr`] is applied to the blocks the reference addresses as
//! `A( ILO+1, ILO )`, `TAU( ILO )` and `C( I1, I2 )`, copied to compact
//! buffers (and, for `C`, back).

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vget};
use crate::ilaenv::ilaenv;
use crate::options::{Side, Trans};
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

macro_rules! ormhr_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $nm:literal, $bad:expr, $ormqr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            side: Side,
            trans: Trans,
            m: i32,
            n: i32,
            ilo: i32,
            ihi: i32,
            a: &FortranArray<$t>,
            lda: i32,
            tau: &FortranArray<$t>,
            c: &mut FortranArray<$t>,
            ldc: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            if trans == $bad {
                return Err(LapackError::invalid_argument(2, "wrong TRANS for this precision"));
            }
            ormhr(side, trans, m, n, ilo, ihi, a, lda, tau, c, ldc, work, $nm, $ormqr)
        }

        /// The workspace length (`LWORK`) this routine performs best with.
        #[must_use]
        pub fn $size(side: Side, trans: Trans, m: i32, n: i32, ilo: i32, ihi: i32) -> i32 {
            let nh = ihi - ilo;
            let opts = format!("{}{}", side.to_char(), trans.to_char());
            if side == Side::Left {
                1.max(n) * ilaenv(1, $nm, &opts, nh, n, nh, -1)
            } else {
                1.max(m) * ilaenv(1, $nm, &opts, m, nh, nh, -1)
            }
        }
    };
}

ormhr_wrapper!(
    /// Real Single Precision implementation of `ormhr`
    sormhr,
    sormhr_work_size,
    f32,
    "SORMQR",
    Trans::ConjugateTranspose,
    sormqr
);
ormhr_wrapper!(
    /// Real Double Precision implementation of `ormhr`
    dormhr,
    dormhr_work_size,
    f64,
    "DORMQR",
    Trans::ConjugateTranspose,
    dormqr
);
ormhr_wrapper!(
    /// Complex Single Precision implementation of `unmhr`
    cunmhr,
    cunmhr_work_size,
    num_core::complex::Complex<f32>,
    "CUNMQR",
    Trans::Transpose,
    cunmqr
);
ormhr_wrapper!(
    /// Complex Double Precision implementation of `unmhr`
    zunmhr,
    zunmhr_work_size,
    num_core::complex::Complex<f64>,
    "ZUNMQR",
    Trans::Transpose,
    zunmqr
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn ormhr<T: Scalar<Real = R> + Number, R: RealScalar>(
    side: Side,
    trans: Trans,
    m: i32,
    n: i32,
    ilo: i32,
    ihi: i32,
    a: &FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    c: &mut FortranArray<T>,
    ldc: i32,
    work: &mut FortranArray<T>,
    qr_name: &str,
    ormqr: Apply<T>,
) -> Result<()> {
    let nh = ihi - ilo;
    let left = side == Side::Left;
    let (nq, nw) = if left { (m, 1.max(n)) } else { (n, 1.max(m)) };
    if m < 0 {
        return Err(LapackError::invalid_argument(3, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if ilo < 1 || ilo > 1.max(nq) {
        return Err(LapackError::invalid_argument(
            5,
            "ILO must be in 1..=max(1, NQ)",
        ));
    }
    if ihi < ilo.min(nq) || ihi > nq {
        return Err(LapackError::invalid_argument(
            6,
            "IHI must be in min(ILO, NQ)..=NQ",
        ));
    }
    if lda < 1.max(nq) {
        return Err(LapackError::invalid_argument(
            8,
            "LDA must be at least max(1, NQ)",
        ));
    }
    if ldc < 1.max(m) {
        return Err(LapackError::invalid_argument(
            11,
            "LDC must be at least max(1, M)",
        ));
    }
    let lwork = work.get_data().len() as i32;
    if lwork < nw {
        return Err(LapackError::invalid_argument(
            12,
            "WORK is shorter than the minimum workspace",
        ));
    }
    let opts = format!("{}{}", side.to_char(), trans.to_char());
    let nb = if left {
        ilaenv(1, qr_name, &opts, nh, n, nh, -1)
    } else {
        ilaenv(1, qr_name, &opts, m, nh, nh, -1)
    };
    let lwkopt = nw * nb;
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    work.get_data_mut()[0] = as_t(lwkopt);

    if m == 0 || n == 0 || nh == 0 {
        work.get_data_mut()[0] = as_t(1);
        return Ok(());
    }
    let (mi, ni, i1, i2) = if left {
        (nh, n, ilo + 1, 1)
    } else {
        (m, nh, 1, ilo + 1)
    };
    let (ld, ldcu, nhu) = (lda as usize, ldc as usize, nh as usize);
    let aoff = ilo as usize + (ilo as usize - 1) * ld;
    let am = block(a.get_data(), aoff, ld, nhu, nhu);
    let tw = vget(tau.get_data(), (ilo - 1) as usize, 1, nhu);
    let coff = (i1 - 1) as usize + (i2 - 1) as usize * ldcu;
    let (cr, cc) = (mi as usize, ni as usize);
    let mut cm = block(c.get_data(), coff, ldcu, cr, cc);
    ormqr(side, trans, mi, ni, nh, &am, nh, &tw, &mut cm, mi, work)?;
    put_block(c.get_data_mut(), coff, ldcu, cr, cc, &cm);
    work.get_data_mut()[0] = as_t(lwkopt);
    Ok(())
}
