//! Generates the orthogonal/unitary matrix `Q` determined by
//! [`crate::sytrd`].
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `orgtr` generates a real orthogonal (complex unitary) matrix `Q` which is
//! defined as the product of `n - 1` elementary reflectors of order `n`, as
//! returned by `sytrd`/`hetrd`: `Q = H(n-1) . . . H(2) H(1)` if `uplo` is
//! `Upper`, `Q = H(1) H(2) . . . H(n-1)` if `Lower`.
//!
//! The real forms are `sorgtr`/`dorgtr`; the complex ones `cungtr`/`zungtr`.
//!
//! # Arguments
//! - `uplo`: Must match the `uplo` given to `sytrd`.
//! - `n`: The order of `Q`.
//! - `a`: `[in,out]` - the vectors that define the reflectors, as returned by
//!   `sytrd`; on exit the `n` by `n` matrix `Q`.
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//! - `tau`: The reflectors' scalar factors, dimension `n - 1`.
//! - `work`: Workspace; its length plays the reference's `LWORK`, at least
//!   `max(1, n - 1)`. [`dorgtr_work_size`] and friends give the optimum.
//!
//! # Errors
//! Validates `n` (2), `lda` (4) and the length of `work` (7).
//!
//! # Note
//! The reflector vectors are first shifted one column (or row) to make room
//! for the identity border, then [`crate::orgql`] / [`crate::orgqr`]
//! generates the interior `(n-1) x (n-1)` block, copied out and back since
//! the reference passes it as `A( 2, 2 )`. This function is part of the
//! LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::options::Uplo;
use crate::orgql::{cungql, dorgql, sorgql, zungql};
use crate::orgqr::{cungqr, dorgqr, sorgqr, zungqr};

type Gen<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
) -> Result<()>;

macro_rules! orgtr_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $ql:literal, $qr:literal, $orgql:ident, $orgqr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            tau: &FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            orgtr::<$t, $r>(uplo, n, a, lda, tau, work, $ql, $qr, $orgql, $orgqr)
        }

        /// The workspace length (`LWORK`) this routine performs best with.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> i32 {
            let nb = if uplo == Uplo::Upper {
                ilaenv(1, $ql, " ", n - 1, n - 1, n - 1, -1)
            } else {
                ilaenv(1, $qr, " ", n - 1, n - 1, n - 1, -1)
            };
            1.max(n - 1) * nb
        }
    };
}

orgtr_wrapper!(
    /// Real Single Precision implementation of `orgtr`
    sorgtr,
    sorgtr_work_size,
    f32,
    f32,
    "SORGQL",
    "SORGQR",
    sorgql,
    sorgqr
);
orgtr_wrapper!(
    /// Real Double Precision implementation of `orgtr`
    dorgtr,
    dorgtr_work_size,
    f64,
    f64,
    "DORGQL",
    "DORGQR",
    dorgql,
    dorgqr
);
orgtr_wrapper!(
    /// Complex Single Precision implementation of `ungtr`
    cungtr,
    cungtr_work_size,
    num_core::complex::Complex<f32>,
    f32,
    "CUNGQL",
    "CUNGQR",
    cungql,
    cungqr
);
orgtr_wrapper!(
    /// Complex Double Precision implementation of `ungtr`
    zungtr,
    zungtr_work_size,
    num_core::complex::Complex<f64>,
    f64,
    "ZUNGQL",
    "ZUNGQR",
    zungql,
    zungqr
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn orgtr<T: Scalar<Real = R> + Number, R: RealScalar>(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
    ql: &str,
    qr: &str,
    orgql: Gen<T>,
    orgqr: Gen<T>,
) -> Result<()> {
    let upper = uplo == Uplo::Upper;
    let lwork = work.get_data().len() as i32;
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, N)",
        ));
    }
    if lwork < 1.max(n - 1) {
        return Err(LapackError::invalid_argument(
            7,
            "WORK must hold at least max(1, N-1) elements",
        ));
    }
    let nb = if upper {
        ilaenv(1, ql, " ", n - 1, n - 1, n - 1, -1)
    } else {
        ilaenv(1, qr, " ", n - 1, n - 1, n - 1, -1)
    };
    let lwkopt = 1.max(n - 1) * nb;
    work.get_data_mut()[0] = T::from_real(R::from(f64::from(lwkopt)).expect("fits"));

    if n == 0 {
        work.get_data_mut()[0] = T::one();
        return Ok(());
    }
    let (zero, one) = (T::zero(), T::one());

    if upper {
        // Q was determined by a call to DSYTRD with UPLO = 'U'. Shift the
        // vectors which define the elementary reflectors one column to the
        // left, and set the last row and column of Q to those of the unit
        // matrix.
        for j in 1..n {
            for i in 1..j {
                a[(i, j)] = a[(i, j + 1)];
            }
            a[(n, j)] = zero;
        }
        for i in 1..n {
            a[(i, n)] = zero;
        }
        a[(n, n)] = one;

        // Generate Q(1:n-1,1:n-1).
        let nm = n - 1;
        let mut blk = block(a.get_data(), 0, lda as usize, nm as usize, nm as usize);
        orgql(nm, nm, nm, &mut blk, nm.max(1), tau, work)?;
        put_block(
            a.get_data_mut(),
            0,
            lda as usize,
            nm as usize,
            nm as usize,
            &blk,
        );
    } else {
        // Q was determined by a call to DSYTRD with UPLO = 'L'. Shift the
        // vectors which define the elementary reflectors one column to the
        // right, and set the first row and column of Q to those of the unit
        // matrix.
        for j in (2..=n).rev() {
            a[(1, j)] = zero;
            for i in (j + 1)..=n {
                a[(i, j)] = a[(i, j - 1)];
            }
        }
        a[(1, 1)] = one;
        for i in 2..=n {
            a[(i, 1)] = zero;
        }
        if n > 1 {
            // Generate Q(2:n,2:n).
            let nm = n - 1;
            let off = lda as usize + 1;
            let mut blk = block(a.get_data(), off, lda as usize, nm as usize, nm as usize);
            orgqr(nm, nm, nm, &mut blk, nm, tau, work)?;
            put_block(
                a.get_data_mut(),
                off,
                lda as usize,
                nm as usize,
                nm as usize,
                &blk,
            );
        }
    }
    work.get_data_mut()[0] = T::from_real(R::from(f64::from(lwkopt)).expect("fits"));
    Ok(())
}
