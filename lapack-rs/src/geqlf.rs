//! Blocked QL / RQ factorization of a general matrix (`geqlf`, `gerqf`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geqlf` computes `A = Q·L` and `gerqf` computes `A = R·Q`, using the
//! blocked algorithm with [`crate::larft`] / [`crate::larfb`] and falling
//! back to [`crate::geql2`] / [`crate::gerq2`].
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`: The matrix, overwritten by the factorization.
//! - `tau`: `[out]` the reflector scalar factors.
//! - `work`: Scratch; `n * nb` (`m * nb` for `gerqf`, see the `*_work_size`
//!   functions) allows the preferred block size, a shorter buffer reduces
//!   `nb` as the reference's `LWORK` logic does. `work(1)` returns the used
//!   size.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `lda` (4) and `work` (7).

#![allow(
    clippy::needless_late_init,
    clippy::useless_let_if_seq,
    clippy::missing_const_for_fn,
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
use crate::geql2::{Larf1l, Larfg, geql2};
use crate::gerq2::gerq2;
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::larf1l::{clarf1l, dlarf1l, slarf1l, zlarf1l};
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::options::{Direct, Side, Storev, Trans};

type Larft<T> = fn(
    Direct,
    Storev,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;
#[allow(clippy::type_complexity)]
type Larfb<T> = fn(
    Side,
    Trans,
    Direct,
    Storev,
    i32,
    i32,
    i32,
    &FortranArray<T>,
    i32,
    &FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<T>,
    i32,
) -> Result<()>;

macro_rules! geqlf_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $rq:expr, $sname:expr, $trans:expr, $larfg:ident,
     $larf1l:ident, $larft:ident, $larfb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            geqlf($rq, $sname, $trans, m, n, a, lda, tau, work, $larfg, $larf1l, $larft, $larfb)
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(m: i32, n: i32) -> i32 {
            let k = m.max(0).min(n.max(0));
            if k == 0 {
                return 1;
            }
            let nb = ilaenv(1, $sname, " ", m, n, -1, -1);
            if $rq { m * nb } else { n * nb }
        }
    };
}

geqlf_wrapper!(
    /// Real Single Precision implementation of geqlf
    sgeqlf,
    sgeqlf_work_size,
    f32,
    false,
    "SGEQLF",
    Trans::Transpose,
    slarfg,
    slarf1l,
    slarft,
    slarfb
);
geqlf_wrapper!(
    /// Real Double Precision implementation of geqlf
    dgeqlf,
    dgeqlf_work_size,
    f64,
    false,
    "DGEQLF",
    Trans::Transpose,
    dlarfg,
    dlarf1l,
    dlarft,
    dlarfb
);
geqlf_wrapper!(
    /// Complex Single Precision implementation of geqlf
    cgeqlf,
    cgeqlf_work_size,
    Complex<f32>,
    false,
    "CGEQLF",
    Trans::ConjugateTranspose,
    clarfg,
    clarf1l,
    clarft,
    clarfb
);
geqlf_wrapper!(
    /// Complex Double Precision implementation of geqlf
    zgeqlf,
    zgeqlf_work_size,
    Complex<f64>,
    false,
    "ZGEQLF",
    Trans::ConjugateTranspose,
    zlarfg,
    zlarf1l,
    zlarft,
    zlarfb
);
geqlf_wrapper!(
    /// Real Single Precision implementation of gerqf
    sgerqf,
    sgerqf_work_size,
    f32,
    true,
    "SGERQF",
    Trans::NoTranspose,
    slarfg,
    slarf1l,
    slarft,
    slarfb
);
geqlf_wrapper!(
    /// Real Double Precision implementation of gerqf
    dgerqf,
    dgerqf_work_size,
    f64,
    true,
    "DGERQF",
    Trans::NoTranspose,
    dlarfg,
    dlarf1l,
    dlarft,
    dlarfb
);
geqlf_wrapper!(
    /// Complex Single Precision implementation of gerqf
    cgerqf,
    cgerqf_work_size,
    Complex<f32>,
    true,
    "CGERQF",
    Trans::NoTranspose,
    clarfg,
    clarf1l,
    clarft,
    clarfb
);
geqlf_wrapper!(
    /// Complex Double Precision implementation of gerqf
    zgerqf,
    zgerqf_work_size,
    Complex<f64>,
    true,
    "ZGERQF",
    Trans::NoTranspose,
    zlarfg,
    zlarf1l,
    zlarft,
    zlarfb
);

#[allow(clippy::too_many_arguments)]
fn geqlf<T: Scalar + Number>(
    rq: bool,
    name: &str,
    trans: Trans,
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    larfg: Larfg<T>,
    larf1l: Larf1l<T>,
    larft: Larft<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, M)",
        ));
    }
    let k = m.min(n);
    let mut nb = 0;
    let lwkopt;
    if k == 0 {
        lwkopt = 1;
    } else {
        nb = ilaenv(1, name, " ", m, n, -1, -1);
        lwkopt = if rq { m * nb } else { n * nb };
    }
    let lwork = work.get_data().len() as i32;
    let dim = if rq { m } else { n }; // the length LWORK must reach
    let need_dim = if rq { n > 0 } else { m > 0 };
    if lwork <= 0 || (need_dim && lwork < 1.max(dim)) {
        return Err(LapackError::invalid_argument(7, "LWORK is too small"));
    }
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    if k == 0 {
        return Ok(());
    }
    let mut nbmin = 2;
    let mut nx = 1;
    let mut iws = dim;
    let ldwork = dim;
    if nb > 1 && nb < k {
        nx = 0.max(ilaenv(3, name, " ", m, n, -1, -1));
        if nx < k {
            iws = ldwork * nb;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = 2.max(ilaenv(2, name, " ", m, n, -1, -1));
            }
        }
    }
    let ld = lda as usize;
    let (mu, nu);
    if nb >= nbmin && nb < k && nx < k {
        let ki = ((k - nx - 1) / nb) * nb;
        let kk = k.min(ki + nb);
        let mut i = k - kk + ki + 1;
        let stop = k - kk + 1;
        let mut last;
        loop {
            last = i;
            let ib = (k - i + 1).min(nb);
            let (ibu, tau_off) = (ib as usize, (i - 1) as usize);
            let (rows, cols) = (m - k + i + ib - 1, n - k + i + ib - 1);
            let off = if rq {
                (m - k + i - 1) as usize
            } else {
                ((n - k + i - 1) as usize) * ld
            };
            if rq {
                gerq2(
                    ib,
                    cols,
                    &mut a.get_data_mut()[off..],
                    lda,
                    &mut tau.get_data_mut()[tau_off..],
                    work,
                    larfg,
                    larf1l,
                )?;
            } else {
                geql2(
                    rows,
                    ib,
                    &mut a.get_data_mut()[off..],
                    lda,
                    &mut tau.get_data_mut()[tau_off..],
                    work,
                    larfg,
                    larf1l,
                )?;
            }
            let trail = if rq { m - k + i - 1 } else { n - k + i - 1 };
            if trail > 0 {
                let ad = a.get_data_mut();
                let (vr, vc) = if rq {
                    (ibu, cols as usize)
                } else {
                    (rows as usize, ibu)
                };
                let v = block(ad, off, ld, vr, vc);
                let tvec = FortranArray::new(&tau.get_data()[tau_off..tau_off + ibu], &[ibu]);
                let mut t = FortranArray::new(&vec![T::zero(); ibu * ibu], &[ibu, ibu]);
                let (storev, side) = if rq {
                    (Storev::Rowwise, Side::Right)
                } else {
                    (Storev::Columnwise, Side::Left)
                };
                larft(
                    Direct::Backward,
                    storev,
                    if rq { cols } else { rows },
                    ib,
                    &v,
                    vr as i32,
                    &tvec,
                    &mut t,
                    ib,
                )?;
                let (cr, cc) = if rq {
                    (trail as usize, cols as usize)
                } else {
                    (rows as usize, trail as usize)
                };
                let mut c = block(ad, 0, ld, cr, cc);
                let wr = if rq { cr } else { cc };
                let mut w = FortranArray::new(&vec![T::zero(); wr.max(1) * ibu], &[wr.max(1), ibu]);
                larfb(
                    side,
                    trans,
                    Direct::Backward,
                    storev,
                    cr as i32,
                    cc as i32,
                    ib,
                    &v,
                    vr as i32,
                    &t,
                    ib,
                    &mut c,
                    cr as i32,
                    &mut w,
                    wr.max(1) as i32,
                )?;
                put_block(ad, 0, ld, cr, cc, &c);
            }
            if i < stop + nb {
                break;
            }
            i -= nb;
        }
        let i_after = last - nb;
        mu = m - k + i_after + nb - 1;
        nu = n - k + i_after + nb - 1;
    } else {
        mu = m;
        nu = n;
    }
    if mu > 0 && nu > 0 {
        if rq {
            gerq2(
                mu,
                nu,
                a.get_data_mut(),
                lda,
                tau.get_data_mut(),
                work,
                larfg,
                larf1l,
            )?;
        } else {
            geql2(
                mu,
                nu,
                a.get_data_mut(),
                lda,
                tau.get_data_mut(),
                work,
                larfg,
                larf1l,
            )?;
        }
    }
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(iws).unwrap());
    Ok(())
}
