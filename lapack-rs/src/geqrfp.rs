//! Blocked QR factorization with non-negative diagonal of `R` (`sgeqrfp`,
//! `dgeqrfp`, `cgeqrfp`, `zgeqrfp`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `geqrfp` computes `A = Q·R` like [`crate::geqrf`], using
//! [`crate::geqr2p`] for the panels so `R` has a non-negative diagonal.
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`, `tau`: As for `geqrf`.
//! - `work`: Scratch of at least `n` entries (`n * nb` for the preferred block
//!   size); `work(1)` returns the used size.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `lda` (4) and `work` (7).

#![allow(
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
use crate::geql2::Larfg;
use crate::geqr2p::{Larf1f, geqr2p};
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larfgp::{clarfgp, dlarfgp, slarfgp, zlarfgp};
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

macro_rules! geqrfp_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $sname:expr, $trans:expr, $larfgp:ident, $larf1f:ident,
     $larft:ident, $larfb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, a: &mut FortranArray<$t>, lda: i32, tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            geqrfp($sname, $trans, m, n, a, lda, tau, work, $larfgp, $larf1f, $larft, $larfb)
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(m: i32, n: i32) -> i32 {
            if m.min(n) == 0 {
                return 1;
            }
            n * ilaenv(1, $sname, " ", m, n, -1, -1)
        }
    };
}

geqrfp_wrapper!(
    /// Real Single Precision implementation of geqrfp
    sgeqrfp,
    sgeqrfp_work_size,
    f32,
    "SGEQRF",
    Trans::Transpose,
    slarfgp,
    slarf1f,
    slarft,
    slarfb
);
geqrfp_wrapper!(
    /// Real Double Precision implementation of geqrfp
    dgeqrfp,
    dgeqrfp_work_size,
    f64,
    "DGEQRF",
    Trans::Transpose,
    dlarfgp,
    dlarf1f,
    dlarft,
    dlarfb
);
geqrfp_wrapper!(
    /// Complex Single Precision implementation of geqrfp
    cgeqrfp,
    cgeqrfp_work_size,
    Complex<f32>,
    "CGEQRF",
    Trans::ConjugateTranspose,
    clarfgp,
    clarf1f,
    clarft,
    clarfb
);
geqrfp_wrapper!(
    /// Complex Double Precision implementation of geqrfp
    zgeqrfp,
    zgeqrfp_work_size,
    Complex<f64>,
    "ZGEQRF",
    Trans::ConjugateTranspose,
    zlarfgp,
    zlarf1f,
    zlarft,
    zlarfb
);

#[allow(clippy::too_many_arguments)]
fn geqrfp<T: Scalar + Number>(
    name: &str,
    trans: Trans,
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    larfgp: Larfg<T>,
    larf1f: Larf1f<T>,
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
    let mut nb = ilaenv(1, name, " ", m, n, -1, -1);
    let k = m.min(n);
    let (lwkmin, lwkopt) = if k == 0 { (1, 1) } else { (n, n * nb) };
    let lwork = work.get_data().len() as i32;
    if lwork < lwkmin {
        return Err(LapackError::invalid_argument(7, "LWORK is too small"));
    }
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    if k == 0 {
        work.get_data_mut()[0] = T::one();
        return Ok(());
    }
    let mut nbmin = 2;
    let mut nx = 0;
    let mut iws = lwkmin;
    if nb > 1 && nb < k {
        nx = 0.max(ilaenv(3, name, " ", m, n, -1, -1));
        if nx < k {
            let ldwork = n;
            iws = ldwork * nb;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = 2.max(ilaenv(2, name, " ", m, n, -1, -1));
            }
        }
    }
    let ld = lda as usize;
    let mut i = 1;
    if nb >= nbmin && nb < k && nx < k {
        while i <= k - nx {
            let ib = (k - i + 1).min(nb);
            let ibu = ib as usize;
            let off = (i - 1) as usize + (i - 1) as usize * ld;
            geqr2p(
                m - i + 1,
                ib,
                &mut a.get_data_mut()[off..],
                lda,
                &mut tau.get_data_mut()[(i - 1) as usize..],
                work,
                larfgp,
                larf1f,
            )?;
            if i + ib <= n {
                let ad = a.get_data_mut();
                let rows = (m - i + 1) as usize;
                let v = block(ad, off, ld, rows, ibu);
                let tvec = FortranArray::new(
                    &tau.get_data()[(i - 1) as usize..(i - 1) as usize + ibu],
                    &[ibu],
                );
                let mut t = FortranArray::new(&vec![T::zero(); ibu * ibu], &[ibu, ibu]);
                larft(
                    Direct::Forward,
                    Storev::Columnwise,
                    m - i + 1,
                    ib,
                    &v,
                    rows as i32,
                    &tvec,
                    &mut t,
                    ib,
                )?;
                let cc = (n - i - ib + 1) as usize;
                let coff = (i - 1) as usize + (i + ib - 1) as usize * ld;
                let mut c = block(ad, coff, ld, rows, cc);
                let mut w = FortranArray::new(&vec![T::zero(); cc * ibu], &[cc, ibu]);
                larfb(
                    Side::Left,
                    trans,
                    Direct::Forward,
                    Storev::Columnwise,
                    m - i + 1,
                    cc as i32,
                    ib,
                    &v,
                    rows as i32,
                    &t,
                    ib,
                    &mut c,
                    rows as i32,
                    &mut w,
                    cc as i32,
                )?;
                put_block(ad, coff, ld, rows, cc, &c);
            }
            i += nb;
        }
    }
    if i <= k {
        let off = (i - 1) as usize + (i - 1) as usize * ld;
        geqr2p(
            m - i + 1,
            n - i + 1,
            &mut a.get_data_mut()[off..],
            lda,
            &mut tau.get_data_mut()[(i - 1) as usize..],
            work,
            larfgp,
            larf1f,
        )?;
    }
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(iws).unwrap());
    Ok(())
}
