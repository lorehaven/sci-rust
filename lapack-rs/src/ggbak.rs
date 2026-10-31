//! Back-transforms eigenvectors of a balanced matrix pair (`ggbak`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `ggbak` forms the right or left eigenvectors of the original pair from
//! those of the pair balanced by [`crate::ggbal`].
//!
//! # Arguments
//! - `job`, `side`, `n`, `ilo`, `ihi`: As returned by / given to `ggbal`.
//! - `lscale`, `rscale`: The scaling and permutation data of `ggbal`.
//! - `m`, `v`, `ldv`: The `n`-by-`m` eigenvector matrix, overwritten.
//!
//! # Errors
//! Validates `n` (3), `ilo` (4), `ihi` (5), `m` (8) and `ldv` (10).

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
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

use crate::error::{LapackError, Result};
use crate::ggbal::fint;
use crate::options::{BalanceJob, Side};

macro_rules! ggbak_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            job: BalanceJob, side: Side, n: i32, ilo: i32, ihi: i32, lscale: &FortranArray<$r>,
            rscale: &FortranArray<$r>, m: i32, v: &mut FortranArray<$t>, ldv: i32,
        ) -> Result<()> {
            ggbak(job, side, n, ilo, ihi, lscale.get_data(), rscale.get_data(), m, v.get_data_mut(), ldv)
        }
    };
}

ggbak_wrapper!(
    /// Real Single Precision implementation of ggbak
    sggbak,
    f32,
    f32
);
ggbak_wrapper!(
    /// Real Double Precision implementation of ggbak
    dggbak,
    f64,
    f64
);
ggbak_wrapper!(
    /// Complex Single Precision implementation of ggbak
    cggbak,
    Complex<f32>,
    f32
);
ggbak_wrapper!(
    /// Complex Double Precision implementation of ggbak
    zggbak,
    Complex<f64>,
    f64
);

#[allow(clippy::too_many_arguments)]
fn ggbak<T, R>(
    job: BalanceJob,
    side: Side,
    n: i32,
    ilo: i32,
    ihi: i32,
    lscale: &[R],
    rscale: &[R],
    m: i32,
    v: &mut [T],
    ldv: i32,
) -> Result<()>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let rightv = side == Side::Right;
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if n < 0 {
        return bad(3, "N must be non-negative");
    } else if ilo < 1 || (n == 0 && ihi == 0 && ilo != 1) {
        return bad(4, "ILO is out of range");
    } else if (n > 0 && (ihi < ilo || ihi > 1.max(n))) || (n == 0 && ilo == 1 && ihi != 0) {
        return bad(5, "IHI is out of range");
    } else if m < 0 {
        return bad(8, "M must be non-negative");
    } else if ldv < 1.max(n) {
        return bad(10, "LDV must be at least max(1, N)");
    }
    if n == 0 || m == 0 || job == BalanceJob::None {
        return Ok(());
    }
    let (nu, mu, ld, ilo, ihi) = (
        n as usize,
        m as usize,
        ldv as usize,
        ilo as usize,
        ihi as usize,
    );
    if ilo != ihi && matches!(job, BalanceJob::Scale | BalanceJob::Both) {
        let sc = if rightv { rscale } else { lscale };
        for i in ilo..=ihi {
            for c in 0..mu {
                v[(i - 1) + c * ld] = v[(i - 1) + c * ld].scale_real(sc[i - 1]);
            }
        }
    }
    if matches!(job, BalanceJob::Permute | BalanceJob::Both) {
        let sc = if rightv { rscale } else { lscale };
        let mut swap_rows = |i: usize| {
            let k = fint(sc[i - 1]);
            if k < 1 || k as usize == i || k as usize > nu {
                return;
            }
            for c in 0..mu {
                v.swap((i - 1) + c * ld, (k as usize - 1) + c * ld);
            }
        };
        if ilo != 1 {
            for i in (1..ilo).rev() {
                swap_rows(i);
            }
        }
        if ihi != nu {
            for i in ihi + 1..=nu {
                swap_rows(i);
            }
        }
    }
    Ok(())
}
