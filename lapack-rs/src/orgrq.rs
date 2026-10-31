//! Generates the orthogonal (unitary) matrix of an RQ factorization,
//! blocked (`sorgrq`, `dorgrq`, `cungrq`, `zungrq`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `orgrq` generates the last `m` rows of the `n`-by-`n` matrix `Q` given as a
//! product of `k` reflectors from [`crate::gerqf`], using the blocked
//! algorithm.
//!
//! # Arguments
//! - `m`, `n`, `k`, `a`, `lda`, `tau`: The reflectors; `a` is overwritten by
//!   the rows of `Q`.
//! - `work`: Scratch of at least `m` entries (`m * nb` for the preferred block
//!   size, see the `*_work_size` functions); `work(1)` returns the used size.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `k` (3), `lda` (5) and `work` (8).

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
use crate::geql2::Larf1l;
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::larf1l::{clarf1l, dlarf1l, slarf1l, zlarf1l};
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::options::{Direct, Side, Storev, Trans};
use crate::orgr2::{check, orgr2};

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

macro_rules! orgrq_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $sname:expr, $trans:expr, $larf1l:ident, $larft:ident,
     $larfb:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, k: i32, a: &mut FortranArray<$t>, lda: i32, tau: &FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            orgrq($sname, $trans, m, n, k, a, lda, tau, work, $larf1l, $larft, $larfb)
        }

        /// The `work` length of the reference's workspace query.
        #[must_use]
        pub fn $size(m: i32, n: i32, k: i32) -> i32 {
            if m <= 0 {
                return 1;
            }
            m * ilaenv(1, $sname, " ", m, n, k, -1)
        }
    };
}

orgrq_wrapper!(
    /// Real Single Precision implementation of orgrq
    sorgrq,
    sorgrq_work_size,
    f32,
    "SORGRQ",
    Trans::Transpose,
    slarf1l,
    slarft,
    slarfb
);
orgrq_wrapper!(
    /// Real Double Precision implementation of orgrq
    dorgrq,
    dorgrq_work_size,
    f64,
    "DORGRQ",
    Trans::Transpose,
    dlarf1l,
    dlarft,
    dlarfb
);
orgrq_wrapper!(
    /// Complex Single Precision implementation of ungrq
    cungrq,
    cungrq_work_size,
    Complex<f32>,
    "CUNGRQ",
    Trans::ConjugateTranspose,
    clarf1l,
    clarft,
    clarfb
);
orgrq_wrapper!(
    /// Complex Double Precision implementation of ungrq
    zungrq,
    zungrq_work_size,
    Complex<f64>,
    "ZUNGRQ",
    Trans::ConjugateTranspose,
    zlarf1l,
    zlarft,
    zlarfb
);

#[allow(clippy::too_many_arguments)]
fn orgrq<T: Scalar + Number>(
    name: &str,
    trans: Trans,
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
    larf1l: Larf1l<T>,
    larft: Larft<T>,
    larfb: Larfb<T>,
) -> Result<()> {
    check(m, n, k, lda)?;
    let lwork = work.get_data().len() as i32;
    let mut nb = 0;
    let lwkopt = if m <= 0 {
        1
    } else {
        nb = ilaenv(1, name, " ", m, n, k, -1);
        m * nb
    };
    if lwork < 1.max(m) {
        return Err(LapackError::invalid_argument(8, "LWORK is too small"));
    }
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(lwkopt).unwrap());
    if m <= 0 {
        return Ok(());
    }
    let mut nbmin = 2;
    let mut nx = 0;
    let mut iws = m;
    let ldwork = m;
    if nb > 1 && nb < k {
        nx = 0.max(ilaenv(3, name, " ", m, n, k, -1));
        if nx < k {
            iws = ldwork * nb;
            if lwork < iws {
                nb = lwork / ldwork;
                nbmin = 2.max(ilaenv(2, name, " ", m, n, k, -1));
            }
        }
    }
    let ld = lda as usize;
    let kk;
    if nb >= nbmin && nb < k && nx < k {
        kk = k.min(((k - nx + nb - 1) / nb) * nb);
        let ad = a.get_data_mut();
        for j in n - kk + 1..=n {
            for i in 1..=m - kk {
                ad[(i - 1) as usize + (j - 1) as usize * ld] = T::zero();
            }
        }
    } else {
        kk = 0;
    }
    orgr2(
        m - kk,
        n - kk,
        k - kk,
        a.get_data_mut(),
        lda,
        tau.get_data(),
        work,
        larf1l,
    )?;
    if kk > 0 {
        let mut i = k - kk + 1;
        while i <= k {
            let ib = nb.min(k - i + 1);
            let ii = m - k + i;
            let cols = n - k + i + ib - 1;
            let ibu = ib as usize;
            let off = (ii - 1) as usize;
            if ii > 1 {
                let ad = a.get_data_mut();
                let v = block(ad, off, ld, ibu, cols as usize);
                let tvec = FortranArray::new(
                    &tau.get_data()[(i - 1) as usize..(i - 1) as usize + ibu],
                    &[ibu],
                );
                let mut t = FortranArray::new(&vec![T::zero(); ibu * ibu], &[ibu, ibu]);
                larft(
                    Direct::Backward,
                    Storev::Rowwise,
                    cols,
                    ib,
                    &v,
                    ib,
                    &tvec,
                    &mut t,
                    ib,
                )?;
                let cr = (ii - 1) as usize;
                let mut c = block(ad, 0, ld, cr, cols as usize);
                let mut w = FortranArray::new(&vec![T::zero(); cr.max(1) * ibu], &[cr.max(1), ibu]);
                larfb(
                    Side::Right,
                    trans,
                    Direct::Backward,
                    Storev::Rowwise,
                    ii - 1,
                    cols,
                    ib,
                    &v,
                    ib,
                    &t,
                    ib,
                    &mut c,
                    ii - 1,
                    &mut w,
                    cr.max(1) as i32,
                )?;
                put_block(ad, 0, ld, cr, cols as usize, &c);
            }
            orgr2(
                ib,
                cols,
                ib,
                &mut a.get_data_mut()[off..],
                lda,
                &tau.get_data()[(i - 1) as usize..],
                work,
                larf1l,
            )?;
            let ad = a.get_data_mut();
            for l in n - k + i + ib..=n {
                for j in ii..ii + ib {
                    ad[(j - 1) as usize + (l - 1) as usize * ld] = T::zero();
                }
            }
            i += nb;
        }
    }
    work.get_data_mut()[0] = T::from_real(<T::Real as num_core::NumCast>::from(iws).unwrap());
    Ok(())
}
