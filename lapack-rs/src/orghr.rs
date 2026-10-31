//! Generates the orthogonal (unitary) matrix `Q` determined by
//! [`crate::gehrd`].
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `orghr` generates the real orthogonal (complex unitary, `unghr`) matrix
//! `Q` which is defined as the product of `ihi - ilo` elementary reflectors
//! of order `n`, as returned by [`crate::gehrd`]:
//! `Q = H(ilo) H(ilo+1) ... H(ihi-1)`.
//!
//! # Arguments
//! - `n`: The order of `Q`.
//! - `ilo`, `ihi`: The same values given to [`crate::gehrd`].
//! - `a`: `[in,out]` - the vectors defining the reflectors as returned by
//!   [`crate::gehrd`]; on exit the `n` by `n` matrix `Q`.
//! - `lda`: Leading dimension of `A`, `>= max(1, n)`.
//! - `tau`: The scalar factors, dimension `n - 1`.
//! - `work`: Workspace; its length plays the reference's `LWORK`, at least
//!   `max(1, ihi - ilo)`. [`dorghr_work_size`] and friends give the optimum.
//!
//! # Errors
//! Validates `n` (1), `ilo` (2), `ihi` (3), `lda` (5) and the length of
//! `work` (7).
//!
//! # Note
//! The reflector vectors are shifted one column to the right to make room
//! for the identity border, then [`crate::orgqr`] generates the interior
//! block, which the reference addresses as `A( ILO+1, ILO+1 )` and
//! `TAU( ILO )`; it is copied to a compact buffer and back.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::gehd2::check_ilo_ihi;
use crate::helpers::blocks::{block, put_block, vget};
use crate::ilaenv::ilaenv;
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

macro_rules! orghr_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $nm:literal, $orgqr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            ilo: i32,
            ihi: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            tau: &FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            orghr(n, ilo, ihi, a, lda, tau, work, $nm, $orgqr)
        }

        /// The workspace length (`LWORK`) this routine performs best with.
        #[must_use]
        pub fn $size(ilo: i32, ihi: i32) -> i32 {
            let nh = ihi - ilo;
            1.max(nh) * ilaenv(1, $nm, " ", nh, nh, nh, -1)
        }
    };
}

orghr_wrapper!(
    /// Real Single Precision implementation of `orghr`
    sorghr,
    sorghr_work_size,
    f32,
    "SORGQR",
    sorgqr
);
orghr_wrapper!(
    /// Real Double Precision implementation of `orghr`
    dorghr,
    dorghr_work_size,
    f64,
    "DORGQR",
    dorgqr
);
orghr_wrapper!(
    /// Complex Single Precision implementation of `unghr`
    cunghr,
    cunghr_work_size,
    num_core::complex::Complex<f32>,
    "CUNGQR",
    cungqr
);
orghr_wrapper!(
    /// Complex Double Precision implementation of `unghr`
    zunghr,
    zunghr_work_size,
    num_core::complex::Complex<f64>,
    "ZUNGQR",
    zungqr
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn orghr<T: Scalar<Real = R> + Number, R: RealScalar>(
    n: i32,
    ilo: i32,
    ihi: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
    qr_name: &str,
    orgqr: Gen<T>,
) -> Result<()> {
    let nh = ihi - ilo;
    check_ilo_ihi(n, ilo, ihi)?;
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, N)",
        ));
    }
    let lwork = work.get_data().len() as i32;
    if lwork < 1.max(nh) {
        return Err(LapackError::invalid_argument(
            7,
            "WORK must hold at least max(1, IHI-ILO) elements",
        ));
    }
    let nb = ilaenv(1, qr_name, " ", nh, nh, nh, -1);
    let lwkopt = 1.max(nh) * nb;
    let as_t = |x: i32| T::from_real(R::from(f64::from(x)).expect("an i32 fits every Float"));
    work.get_data_mut()[0] = as_t(lwkopt);

    if n == 0 {
        work.get_data_mut()[0] = T::one();
        return Ok(());
    }
    let (zero, one) = (T::zero(), T::one());

    // Shift the vectors which define the elementary reflectors one column to
    // the right, and set the first ilo and the last n-ihi rows and columns to
    // those of the unit matrix.
    for j in (ilo + 1..=ihi).rev() {
        for i in 1..j {
            a[(i, j)] = zero;
        }
        for i in j + 1..=ihi {
            a[(i, j)] = a[(i, j - 1)];
        }
        for i in ihi + 1..=n {
            a[(i, j)] = zero;
        }
    }
    for j in 1..=ilo {
        for i in 1..=n {
            a[(i, j)] = zero;
        }
        a[(j, j)] = one;
    }
    for j in ihi + 1..=n {
        for i in 1..=n {
            a[(i, j)] = zero;
        }
        a[(j, j)] = one;
    }

    if nh > 0 {
        // Generate Q(ilo+1:ihi,ilo+1:ihi).
        let (ld, nhu) = (lda as usize, nh as usize);
        let off = ilo as usize + ilo as usize * ld;
        let mut blk = block(a.get_data(), off, ld, nhu, nhu);
        let tw = vget(tau.get_data(), (ilo - 1) as usize, 1, nhu);
        orgqr(nh, nh, nh, &mut blk, nh, &tw, work)?;
        put_block(a.get_data_mut(), off, ld, nhu, nhu, &blk);
    }
    work.get_data_mut()[0] = as_t(lwkopt);
    Ok(())
}
