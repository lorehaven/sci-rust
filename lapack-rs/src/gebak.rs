//! Forms the right or left eigenvectors of a general matrix by backward
//! transformation on the computed eigenvectors of the balanced matrix
//! output by [`crate::gebal`].
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Arguments
//! - `job`: The same value given to [`crate::gebal`].
//! - `side`: [`Side::Right`] to back-transform right eigenvectors,
//!   [`Side::Left`] for left eigenvectors.
//! - `n`: The number of rows of `v`.
//! - `ilo`, `ihi`: The values returned by [`crate::gebal`].
//! - `scale`: The details of the permutation and scaling from
//!   [`crate::gebal`], dimension `n`.
//! - `m`: The number of columns of `v`.
//! - `v`: `[in,out]` - the eigenvectors, `n` by `m`.
//! - `ldv`: Leading dimension of `v`, `>= max(1, n)`.
//!
//! # Errors
//! Validates `n` (3), `ilo` (4), `ihi` (5), `m` (7) and `ldv` (9).

use fortran_array::prelude::*;

use crate::blas::scal::{csscal, dscal, sscal, zdscal};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{vget, vput};
use crate::options::{BalanceJob, Side};

type Scal<T, R> = fn(i32, R, &mut FortranArray<T>, i32);

macro_rules! gebak_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $scal:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: BalanceJob,
            side: Side,
            n: i32,
            ilo: i32,
            ihi: i32,
            scale: &FortranArray<$r>,
            m: i32,
            v: &mut FortranArray<$t>,
            ldv: i32,
        ) -> Result<()> {
            gebak(job, side, n, ilo, ihi, scale, m, v, ldv, $scal)
        }
    };
}

gebak_wrapper!(
    /// Real Single Precision implementation of `gebak`
    sgebak,
    f32,
    f32,
    sscal
);
gebak_wrapper!(
    /// Real Double Precision implementation of `gebak`
    dgebak,
    f64,
    f64,
    dscal
);
gebak_wrapper!(
    /// Complex Single Precision implementation of `gebak`
    cgebak,
    num_core::complex::Complex<f32>,
    f32,
    csscal
);
gebak_wrapper!(
    /// Complex Double Precision implementation of `gebak`
    zgebak,
    num_core::complex::Complex<f64>,
    f64,
    zdscal
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn gebak<T: Scalar<Real = R> + Number, R: RealScalar>(
    job: BalanceJob,
    side: Side,
    n: i32,
    ilo: i32,
    ihi: i32,
    scale: &FortranArray<R>,
    m: i32,
    v: &mut FortranArray<T>,
    ldv: i32,
    scal: Scal<T, R>,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if ilo < 1 || ilo > 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "ILO must be in 1..=max(1, N)",
        ));
    }
    if ihi < ilo.min(n) || ihi > n {
        return Err(LapackError::invalid_argument(
            5,
            "IHI must be in min(ILO, N)..=N",
        ));
    }
    if m < 0 {
        return Err(LapackError::invalid_argument(7, "M must be non-negative"));
    }
    if ldv < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDV must be at least max(1, N)",
        ));
    }
    if n == 0 || m == 0 || job == BalanceJob::None {
        return Ok(());
    }
    let rightv = side == Side::Right;
    let ld = ldv as usize;
    let sd = scale.get_data();
    let one = R::one();
    let row = |i: i32| (i - 1) as usize;
    let vd = v.get_data_mut();

    // Backward balance.
    if ilo != ihi && matches!(job, BalanceJob::Scale | BalanceJob::Both) {
        for i in ilo..=ihi {
            let s = if rightv { sd[row(i)] } else { one / sd[row(i)] };
            let mut r = vget(vd, row(i), ld, m as usize);
            scal(m, s, &mut r, 1);
            vput(vd, row(i), ld, m as usize, &r);
        }
    }
    // Backward permutation: for i = ilo-1 step -1 until 1,
    // ihi+1 step 1 until n do.
    if matches!(job, BalanceJob::Permute | BalanceJob::Both) {
        for ii in 1..=n {
            let mut i = ii;
            if i >= ilo && i <= ihi {
                continue;
            }
            if i < ilo {
                i = ilo - ii;
            }
            let k = sd[row(i)].to_i32().unwrap_or(0);
            if k == i {
                continue;
            }
            for c in 0..m as usize {
                vd.swap(row(i) + c * ld, row(k) + c * ld);
            }
        }
    }
    Ok(())
}
