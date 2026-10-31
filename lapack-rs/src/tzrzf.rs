//! Reduces an upper trapezoidal matrix to upper triangular form by
//! orthogonal (unitary) transformations (`stzrzf`, `dtzrzf`, `ctzrzf`,
//! `ztzrzf`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `tzrzf` factors `A = [R 0]·Z` for the `m`-by-`n` (`m <= n`) upper
//! trapezoidal `A`, with the blocked algorithm using [`crate::latrz`],
//! [`crate::larz`]'s `larzt` and `larzb`.
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`, `tau`: The matrix, overwritten by `R` and the
//!   reflectors, and the scalar factors.
//! - `work`: Scratch of at least `m` entries (`m * nb` for the preferred block
//!   size); `work(1)` returns the optimal length.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `lda` (4) and `work` (7).

#![allow(
    clippy::useless_let_if_seq,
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
use crate::geqrt::Larfg;
use crate::ilaenv::ilaenv;
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::larz::{larzb, larzt};
use crate::latrz::latrz;
use crate::options::{Side, Trans};

macro_rules! tzrzf_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $sname:expr, $larfg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            tzrzf($sname, m, n, a, lda, tau, work, $larfg)
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(m: i32, n: i32) -> i32 {
            if m == 0 || m == n {
                return 1;
            }
            m * ilaenv(1, $sname, " ", m, n, -1, -1)
        }
    };
}

tzrzf_wrapper!(
    /// Real Single Precision implementation of tzrzf
    stzrzf,
    stzrzf_work_size,
    f32,
    "SGERQF",
    slarfg
);
tzrzf_wrapper!(
    /// Real Double Precision implementation of tzrzf
    dtzrzf,
    dtzrzf_work_size,
    f64,
    "DGERQF",
    dlarfg
);
tzrzf_wrapper!(
    /// Complex Single Precision implementation of tzrzf
    ctzrzf,
    ctzrzf_work_size,
    Complex<f32>,
    "CGERQF",
    clarfg
);
tzrzf_wrapper!(
    /// Complex Double Precision implementation of tzrzf
    ztzrzf,
    ztzrzf_work_size,
    Complex<f64>,
    "ZGERQF",
    zlarfg
);

#[allow(clippy::too_many_arguments)]
fn tzrzf<T: Scalar + Number>(
    name: &str,
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    larfg: Larfg<T>,
) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    } else if n < m {
        return Err(LapackError::invalid_argument(2, "N must be at least M"));
    } else if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, M)",
        ));
    }
    let mut nb = 0;
    let (lwkopt, lwkmin) = if m == 0 || m == n {
        (1, 1)
    } else {
        nb = ilaenv(1, name, " ", m, n, -1, -1);
        (m * nb, 1.max(m))
    };
    let lwork = work.get_data().len() as i32;
    if lwork < lwkmin {
        return Err(LapackError::invalid_argument(7, "LWORK is too small"));
    }
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    if m == 0 {
        return Ok(());
    }
    let (mu, nu, ld) = (m as usize, n as usize, lda as usize);
    if m == n {
        for t in tau.get_data_mut().iter_mut().take(nu) {
            *t = T::zero();
        }
        return Ok(());
    }
    let mut nbmin = 2;
    let mut nx = 1;
    let ldwork = m;
    if nb > 1 && nb < m {
        nx = 0.max(ilaenv(3, name, " ", m, n, -1, -1));
        if nx < m {
            let iws = ldwork * nb;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = 2.max(ilaenv(2, name, " ", m, n, -1, -1));
            }
        }
    }
    let mut mu_end = mu;
    if nb >= nbmin && nb < m && nx < m {
        let m1 = (m + 1).min(n);
        let ki = ((m - nx - 1) / nb) * nb;
        let kk = m.min(ki + nb);
        let mut i = m - kk + ki + 1;
        let stop = m - kk + 1;
        let mut last;
        loop {
            last = i;
            let ib = (m - i + 1).min(nb);
            let ibu = ib as usize;
            let ao = (i - 1) as usize + (i - 1) as usize * ld;
            {
                let (ad, td) = (a.get_data_mut(), tau.get_data_mut());
                latrz::<T>(
                    ibu,
                    (n - i + 1) as usize,
                    (n - m) as usize,
                    &mut ad[ao..],
                    ld,
                    &mut td[(i - 1) as usize..],
                    work.get_data_mut(),
                    larfg,
                );
            }
            if i > 1 {
                let vo = (i - 1) as usize + (m1 - 1) as usize * ld;
                let mut t = vec![T::zero(); ibu * ibu + 1];
                {
                    let ad = a.get_data_mut();
                    larzt::<T>(
                        (n - m) as usize,
                        ibu,
                        &mut ad[vo..],
                        ld,
                        &tau.get_data()[(i - 1) as usize..],
                        &mut t,
                        ibu,
                    );
                }
                let mut w = vec![T::zero(); (i as usize) * ibu + 1];
                let ad = a.get_data_mut();
                let mut vcopy: Vec<T> = ad[vo..].to_vec();
                let co = (i - 1) as usize * ld;
                larzb::<T>(
                    Side::Right,
                    Trans::NoTranspose,
                    (i - 1) as usize,
                    (n - i + 1) as usize,
                    ibu,
                    (n - m) as usize,
                    &mut vcopy,
                    ld,
                    &mut t,
                    ibu,
                    &mut ad[co..],
                    ld,
                    &mut w,
                    (i - 1).max(1) as usize,
                );
            }
            if i < stop + nb {
                break;
            }
            i -= nb;
        }
        mu_end = (last - nb + nb - 1) as usize;
    }
    if mu_end > 0 {
        let (ad, td) = (a.get_data_mut(), tau.get_data_mut());
        latrz::<T>(
            mu_end,
            nu,
            (n - m) as usize,
            ad,
            ld,
            td,
            work.get_data_mut(),
            larfg,
        );
    }
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    Ok(())
}
