//! Explicit `Q` of a tall-skinny QR and the Householder reconstruction QR
//! (`orgtsqr`, `orgtsqr_row`, `getsqrhrt`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `orgtsqr` (`ungtsqr`) generates the `m`-by-`n` matrix `Q` with
//! orthonormal columns from the output of [`crate::latsqr`] by applying the
//! tall-skinny `Q` to an identity ([`crate::latsqr::slamtsqr`]);
//! `orgtsqr_row` does it block row by block row with
//! [`crate::larfb_gett`]. `getsqrhrt` computes a QR factorization via a
//! tall-skinny QR followed by [`crate::orhr_col`] Householder
//! reconstruction.
//!
//! # Arguments
//! - `m`, `n`, `mb`, `nb`, `a`, `lda`, `t`, `ldt`: As produced by `latsqr`.
//! - `getsqrhrt`: `mb1`, `nb1` are the TSQR block sizes, `nb2` the block size
//!   of the reconstructed representation; `t` is `[out]`.
//! - `work`: Scratch; `getsqrhrt_work_size` gives the optimal size.
//!
//! # Errors
//! Validates the dimensions and workspace at the reference positions.

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::type_complexity,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::items_after_statements,
    clippy::float_cmp,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::assign_op_pattern,
    clippy::if_not_else,
    clippy::manual_memcpy,
    clippy::ptr_arg,
    clippy::suboptimal_flops,
    clippy::unnecessary_cast
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::jsv::laset;
use crate::larfb_gett::{Ident, larfb_gett_core};
use crate::latsqr::{clamtsqr, clatsqr, dlamtsqr, dlatsqr, slamtsqr, slatsqr, zlamtsqr, zlatsqr};
use crate::options::{Side, Trans};
use crate::orhr_col::{cunhr_col, dorhr_col, sorhr_col, zunhr_col};

fn set_w<T: Scalar + Number>(w: &mut [T], v: i32)
where
    T::Real: num_core::NumCast,
{
    if !w.is_empty() {
        w[0] = T::from_real(<T::Real as num_core::NumCast>::from(v).unwrap());
    }
}

/// The checks shared by `orgtsqr` and `orgtsqr_row`.
fn check_common(m: i32, n: i32, mb: i32, nb: i32, lda: i32, ldt: i32) -> Result<()> {
    let bad = |p, r| Err(LapackError::invalid_argument(p, r));
    if m < 0 {
        return bad(1, "M must be non-negative");
    } else if n < 0 || m < n {
        return bad(2, "N must be in 0..=M");
    } else if mb <= n {
        return bad(3, "MB must exceed N");
    } else if nb < 1 {
        return bad(4, "NB must be at least 1");
    } else if lda < 1.max(m) {
        return bad(6, "LDA must be at least max(1, M)");
    } else if ldt < 1.max(nb.min(n)) {
        return bad(8, "LDT must be at least max(1, min(NB, N))");
    }
    Ok(())
}

macro_rules! orgtsqr_wrapper {
    ($(#[$doc:meta])* $name:ident, $rowname:ident, $t:ty, $mtsqr:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32, n: i32, mb: i32, nb: i32, a: &mut FortranArray<$t>, lda: i32, t: &FortranArray<$t>, ldt: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            check_common(m, n, mb, nb, lda, ldt)?;
            let lwork = work.get_data().len() as i32;
            let nblocal = nb.min(n);
            let ldc = m;
            let lc = ldc * n;
            let lw = n * nblocal;
            let lworkopt = lc + lw;
            if lwork < 2 || lwork < 1.max(lworkopt) {
                return Err(LapackError::invalid_argument(10, "LWORK is too small"));
            }
            if m.min(n) == 0 {
                set_w(work.get_data_mut(), lworkopt);
                return Ok(());
            }
            let (mu, nu, lcu, lwu) = (m as usize, n as usize, lc as usize, lw as usize);
            // C := identity-like (m x n), then C := Q * C with Q applied by lamtsqr
            let mut c = FortranArray::new(&vec![<$t as num_core::Zero>::zero(); lcu], &[mu, nu]);
            laset('A', mu, nu, <$t as num_core::Zero>::zero(), <$t as num_core::One>::one(), c.get_data_mut(), 0, mu);
            let mut w2 = FortranArray::new(&work.get_data()[lcu..lcu + lwu], &[lwu.max(1)]);
            $mtsqr(Side::Left, Trans::NoTranspose, m, n, n, mb, nblocal, a, lda, t, ldt, &mut c, ldc, &mut w2)?;
            let lda_u = lda as usize;
            for j in 0..nu {
                for i in 0..mu {
                    a.get_data_mut()[i + j * lda_u] = c.get_data()[i + j * mu];
                }
            }
            set_w(work.get_data_mut(), lworkopt);
            Ok(())
        }

        /// Generates the explicit `Q` from the output of `latsqr`, row-block by
        /// row-block (`orgtsqr_row`).
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $rowname(
            m: i32, n: i32, mb: i32, nb: i32, a: &mut FortranArray<$t>, lda: i32, t: &FortranArray<$t>, ldt: i32,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            check_common(m, n, mb, nb, lda, ldt)?;
            let lwork = work.get_data().len() as i32;
            let nblocal = nb.min(n);
            let lworkopt = nblocal * nblocal.max(n - nblocal);
            if lwork < 1.max(lworkopt) {
                return Err(LapackError::invalid_argument(10, "LWORK is too small"));
            }
            if m.min(n) == 0 {
                set_w(work.get_data_mut(), lworkopt);
                return Ok(());
            }
            orgtsqr_row(m as usize, n as usize, mb as usize, nblocal as usize, a.get_data_mut(), lda as usize, t.get_data(), ldt as usize, work.get_data_mut());
            set_w(work.get_data_mut(), lworkopt);
            Ok(())
        }
    };
}

orgtsqr_wrapper!(
    /// Real Single Precision implementation of `orgtsqr`
    sorgtsqr,
    sorgtsqr_row,
    f32,
    slamtsqr
);
orgtsqr_wrapper!(
    /// Real Double Precision implementation of `orgtsqr`
    dorgtsqr,
    dorgtsqr_row,
    f64,
    dlamtsqr
);
orgtsqr_wrapper!(
    /// Complex Single Precision implementation of `ungtsqr`
    cungtsqr,
    cungtsqr_row,
    Complex<f32>,
    clamtsqr
);
orgtsqr_wrapper!(
    /// Complex Double Precision implementation of `ungtsqr`
    zungtsqr,
    zungtsqr_row,
    Complex<f64>,
    zlamtsqr
);

#[allow(clippy::too_many_arguments)]
fn orgtsqr_row<T, R>(
    m: usize,
    n: usize,
    mb: usize,
    nblocal: usize,
    a: &mut [T],
    lda: usize,
    t: &[T],
    ldt: usize,
    work: &mut [T],
) where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (zero, one) = (T::zero(), T::one());
    laset('U', m, n, zero, one, a, 0, lda);
    let kb_last = ((n - 1) / nblocal) * nblocal + 1;
    if mb < m {
        let mb2 = mb - n;
        let m_plus_one = m + 1;
        let itmp = (m - mb - 1) / mb2;
        let ib_bottom = itmp * mb2 + mb + 1;
        let num_all_row_blocks = itmp + 2;
        let mut jb_t = num_all_row_blocks * n + 1;
        let mut ib = ib_bottom;
        while ib > mb {
            let imb = (m_plus_one - ib).min(mb2);
            jb_t -= n;
            let mut kb = kb_last;
            while kb >= 1 {
                let knb = nblocal.min(n - kb + 1);
                larfb_gett_core(
                    Ident::Identity,
                    imb,
                    n - kb + 1,
                    knb,
                    t,
                    (jb_t + kb - 2) * ldt,
                    ldt,
                    a,
                    (kb - 1) + (kb - 1) * lda,
                    lda,
                    (ib - 1) + (kb - 1) * lda,
                    lda,
                    work,
                    knb,
                );
                if kb < nblocal + 1 {
                    break;
                }
                kb -= nblocal;
            }
            if ib < mb + 1 + mb2 {
                break;
            }
            ib -= mb2;
        }
    }
    let mb1 = mb.min(m);
    let mut kb = kb_last;
    while kb >= 1 {
        let knb = nblocal.min(n - kb + 1);
        let off_a = (kb - 1) + (kb - 1) * lda;
        if mb1 + 1 == kb + knb {
            larfb_gett_core(
                Ident::General,
                0,
                n - kb + 1,
                knb,
                t,
                (kb - 1) * ldt,
                ldt,
                a,
                off_a,
                lda,
                0,
                1,
                work,
                knb,
            );
        } else {
            larfb_gett_core(
                Ident::General,
                mb1 + 1 - kb - knb,
                n - kb + 1,
                knb,
                t,
                (kb - 1) * ldt,
                ldt,
                a,
                off_a,
                lda,
                (kb + knb - 1) + (kb - 1) * lda,
                lda,
                work,
                knb,
            );
        }
        if kb < nblocal + 1 {
            break;
        }
        kb -= nblocal;
    }
}

macro_rules! getsqrhrt_wrapper {
    ($(#[$doc:meta])* $name:ident, $ws:ident, $t:ty, $tsqr:ident, $orhr:ident, $rowname:ident) => {
        /// Optimal `LWORK` of `getsqrhrt` (`WORK(1)` of the reference query).
        #[must_use]
        pub fn $ws(m: i32, n: i32, mb1: i32, nb1: i32) -> i32 {
            if mb1 <= n {
                return 1;
            }
            let nb1local = nb1.min(n);
            let nblocks = 1.max((m - n + mb1 - n - 1) / (mb1 - n));
            let lwt = nblocks * n * nb1local;
            let lw1 = nb1local * n;
            let lw2 = nb1local * nb1local.max(n - nb1local);
            1.max((lwt + lw1).max((lwt + n * n + lw2).max(lwt + n * n + n)))
        }

        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        #[allow(unused_variables)] // wrapper macro: some arguments are unused for the real/complex variants
        pub fn $name(
            m: i32, n: i32, mb1: i32, nb1: i32, nb2: i32, a: &mut FortranArray<$t>, lda: i32,
            t: &mut FortranArray<$t>, ldt: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            let bad = |p, r| Err(LapackError::invalid_argument(p, r));
            if m < 0 {
                return bad(1, "M must be non-negative");
            } else if n < 0 || m < n {
                return bad(2, "N must be in 0..=M");
            } else if mb1 <= n {
                return bad(3, "MB1 must exceed N");
            } else if nb1 < 1 {
                return bad(4, "NB1 must be at least 1");
            } else if nb2 < 1 {
                return bad(5, "NB2 must be at least 1");
            } else if lda < 1.max(m) {
                return bad(7, "LDA must be at least max(1, M)");
            } else if ldt < 1.max(nb2.min(n)) {
                return bad(9, "LDT must be at least max(1, min(NB2, N))");
            }
            let lwork = work.get_data().len() as i32;
            let lworkopt = $ws(m, n, mb1, nb1);
            if lwork < n * n + 1 || lwork < lworkopt {
                return bad(11, "LWORK is too small");
            }
            if m.min(n) == 0 {
                set_w(work.get_data_mut(), lworkopt);
                return Ok(());
            }
            let nb1local = nb1.min(n);
            let nb2local = nb2.min(n);
            let nblocks = 1.max((m - n + mb1 - n - 1) / (mb1 - n));
            let lwt = (nblocks * n * nb1local) as usize;
            let (nu, mu) = (n as usize, m as usize);
            let ldwt = nb1local;
            let lw1 = (nb1local * n) as usize;
            let lw2 = (nb1local * nb1local.max(n - nb1local)) as usize;
            let lda_u = lda as usize;
            // blocked TSQR: T into WORK(1:LWT), scratch into WORK(LWT+1:)
            {
                let wd = work.get_data();
                let mut tw = FortranArray::new(&wd[..lwt], &[ldwt as usize, lwt / ldwt as usize]);
                let mut w1 = FortranArray::new(&wd[lwt..lwt + lw1], &[lw1]);
                $tsqr(m, n, mb1, nb1local, a, lda, &mut tw, ldwt, &mut w1)?;
                let wm = work.get_data_mut();
                wm[..lwt].copy_from_slice(tw.get_data());
            }
            // save R (upper triangle) in WORK(LWT+1 .. LWT+N*N)
            for j in 1..=nu {
                for i in 1..=j {
                    let v = a.get_data()[(i - 1) + (j - 1) * lda_u];
                    work.get_data_mut()[lwt + nu * (j - 1) + (i - 1)] = v;
                }
            }
            // explicit Q (in A) from the reflectors
            {
                let tmat = FortranArray::new(&work.get_data()[..lwt], &[ldwt as usize, lwt / ldwt as usize]);
                let mut w2 = FortranArray::new(&work.get_data()[lwt + nu * nu..lwt + nu * nu + lw2], &[lw2.max(1)]);
                $rowname(m, n, mb1, nb1local, a, lda, &tmat, ldwt, &mut w2)?;
            }
            // Householder reconstruction; D in WORK(LWT+N*N+1 ..)
            {
                let mut d = FortranArray::new(&work.get_data()[lwt + nu * nu..lwt + nu * nu + nu], &[nu]);
                $orhr(m, n, nb2local, a, lda, t, ldt, &mut d)?;
                let wm = work.get_data_mut();
                wm[lwt + nu * nu..lwt + nu * nu + nu].copy_from_slice(d.get_data());
            }
            let (one, neg1) = (<$t as num_core::One>::one(), <$t as num_core::One>::one().scale_real(-<<$t as Scalar>::Real as num_core::One>::one()));
            let minus_one = <$t as Scalar>::from_real(-<<$t as Scalar>::Real as num_core::One>::one());
            for i in 1..=nu {
                if work.get_data()[lwt + nu * nu + i - 1] == minus_one {
                    for j in i..=nu {
                        let w = work.get_data()[lwt + nu * (j - 1) + i - 1];
                        // `-CONE * WORK(...)` is `-(CONE * WORK(...))`
                        a.get_data_mut()[(i - 1) + (j - 1) * lda_u] = (one * w).scale_real(-<<$t as Scalar>::Real as num_core::One>::one());
                    }
                } else {
                    for k in 0..=nu - i {
                        let v = work.get_data()[lwt + nu * (i - 1) + (i - 1) + k * nu];
                        a.get_data_mut()[(i - 1) + (i - 1 + k) * lda_u] = v;
                    }
                }
            }
            let _ = (one, mu);
            set_w(work.get_data_mut(), lworkopt);
            Ok(())
        }
    };
}

getsqrhrt_wrapper!(
    /// Real Single Precision implementation of `getsqrhrt`
    sgetsqrhrt,
    sgetsqrhrt_work_size,
    f32,
    slatsqr,
    sorhr_col,
    sorgtsqr_row
);
getsqrhrt_wrapper!(
    /// Real Double Precision implementation of `getsqrhrt`
    dgetsqrhrt,
    dgetsqrhrt_work_size,
    f64,
    dlatsqr,
    dorhr_col,
    dorgtsqr_row
);
getsqrhrt_wrapper!(
    /// Complex Single Precision implementation of `getsqrhrt`
    cgetsqrhrt,
    cgetsqrhrt_work_size,
    Complex<f32>,
    clatsqr,
    cunhr_col,
    cungtsqr_row
);
getsqrhrt_wrapper!(
    /// Complex Double Precision implementation of `getsqrhrt`
    zgetsqrhrt,
    zgetsqrhrt_work_size,
    Complex<f64>,
    zlatsqr,
    zunhr_col,
    zungtsqr_row
);
