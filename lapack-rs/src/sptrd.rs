//! Reduces a symmetric (Hermitian) packed matrix to tridiagonal form: `sptrd`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Reduces a real symmetric (complex Hermitian, `hptrd`) matrix `A` stored in
//! packed form to real symmetric tridiagonal form `T` by an orthogonal
//! (unitary) similarity transformation, `Qᴴ·A·Q = T`.
//!
//! # Arguments
//! - `uplo`, `n`, `ap`: The packed triangle; overwritten by `T` and the
//!   reflector vectors.
//! - `d`, `e`: `[out]` the diagonal and off-diagonal of `T`.
//! - `tau`: `[out]` the scalar factors of the reflectors.
//!
//! # Errors
//! Validates `n` (2).

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::range_plus_one,
    clippy::range_minus_one,
    clippy::type_complexity,
    clippy::if_not_else,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::float_cmp
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::axpy::axpy_loop;
use crate::blas::spmv::spmv;
use crate::blas::spr2::spr2;
use crate::error::{LapackError, Result};
use crate::gebd2::{Larfg, larfg_strided};
use crate::helpers::blocks::vget;
use crate::labrd::{get, put};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::options::Uplo;
use crate::sytd2::dotc_loop;

macro_rules! sptrd_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $herm:expr, $larfg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, ap: &mut FortranArray<$t>, d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>, tau: &mut FortranArray<$t>,
        ) -> Result<()> {
            sptrd(uplo, n, ap, d, e, tau, $herm, $larfg)
        }
    };
}

sptrd_wrapper!(
    /// Real Single Precision implementation of `sptrd`
    ssptrd,
    f32,
    f32,
    false,
    slarfg
);
sptrd_wrapper!(
    /// Real Double Precision implementation of `sptrd`
    dsptrd,
    f64,
    f64,
    false,
    dlarfg
);
sptrd_wrapper!(
    /// Complex Single Precision implementation of `hptrd`
    chptrd,
    Complex<f32>,
    f32,
    true,
    clarfg
);
sptrd_wrapper!(
    /// Complex Double Precision implementation of `hptrd`
    zhptrd,
    Complex<f64>,
    f64,
    true,
    zlarfg
);

fn sptrd<T: Scalar<Real = R> + Number, R: RealScalar>(
    uplo: Uplo,
    n: i32,
    ap: &mut FortranArray<T>,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    tau: &mut FortranArray<T>,
    herm: bool,
    larfg: Larfg<T>,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if n <= 0 {
        return Ok(());
    }
    let (zero, one) = (T::zero(), T::one());
    let neg_one = one.scale_real(-R::one());
    let neg_half = T::from_real(R::from(0.5).expect("0.5")).scale_real(-R::one());
    let re = |x: T| T::from_real(x.real_part());
    let apd = ap.get_data_mut();
    let td = tau.get_data_mut();
    let nu = n as usize;
    // 1-based packed position -> 0-based
    let p = |i: usize| i - 1;
    if uplo == Uplo::Upper {
        let mut i1 = nu * (nu - 1) / 2 + 1;
        apd[p(i1 + nu - 1)] = re(apd[p(i1 + nu - 1)]);
        for i in (1..nu).rev() {
            let mut alpha = apd[p(i1 + i - 1)];
            let mut taui = zero;
            larfg_strided(apd, p(i1), i - 1, 1, i as i32, &mut alpha, &mut taui, larfg)?;
            e[i as i32] = alpha.real_part();
            if taui != zero {
                apd[p(i1 + i - 1)] = one;
                let mat = FortranArray::new(&get(apd, 0, 1, i * (i + 1) / 2), &[i * (i + 1) / 2]);
                let x = FortranArray::new(&get(apd, p(i1), 1, i), &[i]);
                let mut y = FortranArray::new(&vec![zero; i], &[i]);
                spmv(herm, uplo, i as i32, taui, &mat, &x, 1, zero, &mut y, 1)?;
                let mut yv = y.get_data().to_vec();
                let xv = x.get_data().to_vec();
                let alpha2 = neg_half * taui * dotc_loop(&yv, &xv);
                axpy_loop(alpha2, &xv, &mut yv);
                let y2 = FortranArray::new(&yv, &[i]);
                let mut mat2 =
                    FortranArray::new(&get(apd, 0, 1, i * (i + 1) / 2), &[i * (i + 1) / 2]);
                spr2(herm, uplo, i as i32, neg_one, &x, 1, &y2, 1, &mut mat2)?;
                put(apd, 0, 1, mat2.get_data());
                put(td, 0, 1, &yv);
            }
            apd[p(i1 + i - 1)] = T::from_real(e[i as i32]);
            d[(i + 1) as i32] = apd[p(i1 + i)].real_part();
            td[i - 1] = taui;
            i1 -= i;
        }
        d[1_i32] = apd[0].real_part();
    } else {
        let mut ii = 1usize;
        apd[0] = re(apd[0]);
        for i in 1..nu {
            let i1i1 = ii + nu - i + 1;
            let mut alpha = apd[p(ii + 1)];
            let mut taui = zero;
            let first = ii + 2;
            let cnt = nu - i - 1;
            larfg_strided(
                apd,
                p(first).min(apd.len() - 1),
                cnt,
                1,
                (nu - i) as i32,
                &mut alpha,
                &mut taui,
                larfg,
            )?;
            e[i as i32] = alpha.real_part();
            if taui != zero {
                apd[p(ii + 1)] = one;
                let len = nu - i;
                let mlen = len * (len + 1) / 2;
                let mat = FortranArray::new(&get(apd, p(i1i1), 1, mlen), &[mlen]);
                let x = FortranArray::new(&get(apd, p(ii + 1), 1, len), &[len]);
                let mut y = FortranArray::new(&vec![zero; len], &[len]);
                spmv(herm, uplo, len as i32, taui, &mat, &x, 1, zero, &mut y, 1)?;
                let mut yv = y.get_data().to_vec();
                let xv = x.get_data().to_vec();
                let alpha2 = neg_half * taui * dotc_loop(&yv, &xv);
                axpy_loop(alpha2, &xv, &mut yv);
                let y2 = FortranArray::new(&yv, &[len]);
                let mut mat2 = FortranArray::new(&get(apd, p(i1i1), 1, mlen), &[mlen]);
                spr2(herm, uplo, len as i32, neg_one, &x, 1, &y2, 1, &mut mat2)?;
                put(apd, p(i1i1), 1, mat2.get_data());
                put(td, i - 1, 1, &yv);
            }
            apd[p(ii + 1)] = T::from_real(e[i as i32]);
            d[i as i32] = apd[p(ii)].real_part();
            td[i - 1] = taui;
            ii = i1i1;
        }
        d[n] = apd[p(ii)].real_part();
    }
    let _ = vget::<T>;
    Ok(())
}
