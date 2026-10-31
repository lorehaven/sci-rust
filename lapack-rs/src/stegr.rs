//! Eigenvalues and eigenvectors of a symmetric tridiagonal matrix by MRRR:
//! `stegr` (s/d real, c/z complex `Z`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `stegr` is `stemr` with `tryrac = false` and `nzc = n`; `abstol` is
//! ignored (kept for compatibility).
//!
//! # Arguments
//! See [`crate::stemr`] and the reference documentation.
//!
//! # Errors
//! As for `stemr`.
//!
//! # Returns
//! As for `stemr`.

#![allow(clippy::too_many_arguments)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::Result;
use crate::options::{EigJob, EigRange};
use crate::stemr::{
    cstemr, cstemr_work_size, dstemr, dstemr_work_size, sstemr, sstemr_work_size, zstemr,
    zstemr_work_size,
};

macro_rules! stegr_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $stemr:ident, $stemr_size:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            jobz: EigJob,
            range: EigRange,
            n: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            vl: $r,
            vu: $r,
            il: i32,
            iu: i32,
            _abstol: $r,
            m: &mut i32,
            w: &mut FortranArray<$r>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            isuppz: &mut FortranArray<i32>,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            let mut tryrac = false;
            $stemr(
                jobz, range, n, d, e, vl, vu, il, iu, m, w, z, ldz, n, isuppz, &mut tryrac, work,
                iwork,
            )
        }

        /// The minimal `(lwork, liwork)` for this routine.
        #[must_use]
        pub const fn $size(jobz: EigJob, n: i32) -> (i32, i32) {
            $stemr_size(jobz, n)
        }
    };
}

stegr_wrapper!(
    /// Real Single Precision implementation of stegr
    sstegr,
    sstegr_work_size,
    f32,
    f32,
    sstemr,
    sstemr_work_size
);
stegr_wrapper!(
    /// Real Double Precision implementation of stegr
    dstegr,
    dstegr_work_size,
    f64,
    f64,
    dstemr,
    dstemr_work_size
);
stegr_wrapper!(
    /// Complex Single Precision implementation of stegr
    cstegr,
    cstegr_work_size,
    Complex<f32>,
    f32,
    cstemr,
    cstemr_work_size
);
stegr_wrapper!(
    /// Complex Double Precision implementation of stegr
    zstegr,
    zstegr_work_size,
    Complex<f64>,
    f64,
    zstemr,
    zstemr_work_size
);
