//! Reduces a generalized symmetric-definite eigenproblem in packed storage: `spgst`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Reduces `A·x = λ·B·x` (`itype = 1`), `A·B·x = λ·x` or `B·A·x = λ·x`
//! (`itype = 2, 3`) with `A` real symmetric (complex Hermitian, `hpgst`) and
//! `B` positive definite, both packed, to standard form, using the Cholesky
//! factor of `B` computed by `pptrf`.
//!
//! # Arguments
//! - `itype`, `uplo`, `n`: The problem type, the packed triangle and the
//!   order.
//! - `ap`: `[in,out]` the packed matrix `A`, overwritten by the reduced one.
//! - `bp`: The packed Cholesky factor of `B`.
//!
//! # Errors
//! Validates `itype` (1) and `n` (3).

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::needless_late_init,
    clippy::needless_range_loop,
    clippy::range_minus_one,
    clippy::range_plus_one,
    clippy::semicolon_if_nothing_returned,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq,
    clippy::missing_panics_doc,
    clippy::manual_midpoint,
    clippy::option_as_ref_deref
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::axpy::axpy_loop;
use crate::blas::spmv::spmv;
use crate::blas::spr2::spr2;
use crate::blas::tpmv::tpmv;
use crate::blas::tpsv::tpsv;
use crate::error::{LapackError, Result};
use crate::options::{Diag, Trans, Uplo};
use crate::sytd2::dotc_loop;

type Fa<T> = FortranArray<T>;

macro_rules! spgst_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $herm:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            itype: i32, uplo: Uplo, n: i32, ap: &mut FortranArray<$t>, bp: &FortranArray<$t>,
        ) -> Result<()> {
            spgst($herm, itype, uplo, n, ap, bp)
        }
    };
}

spgst_wrapper!(
    /// Real Single Precision implementation of `spgst`
    sspgst,
    f32,
    false
);
spgst_wrapper!(
    /// Real Double Precision implementation of `spgst`
    dspgst,
    f64,
    false
);
spgst_wrapper!(
    /// Complex Single Precision implementation of `hpgst`
    chpgst,
    Complex<f32>,
    true
);
spgst_wrapper!(
    /// Complex Double Precision implementation of `hpgst`
    zhpgst,
    Complex<f64>,
    true
);

fn spgst<T: Scalar<Real = R> + Number, R: RealScalar + Number>(
    herm: bool,
    itype: i32,
    uplo: Uplo,
    n: i32,
    ap: &mut Fa<T>,
    bp: &Fa<T>,
) -> Result<()> {
    if !(1..=3).contains(&itype) {
        return Err(LapackError::invalid_argument(1, "ITYPE must be 1, 2 or 3"));
    } else if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    let upper = uplo == Uplo::Upper;
    let nu = n as usize;
    let (one_r, half_r) = (R::one(), R::from(0.5).expect("0.5"));
    let (one, neg1) = (T::one(), T::one().scale_real(-R::one()));
    let cr = T::from_real;
    let re = |x: T| x.real_part();
    let tt = if herm {
        Trans::ConjugateTranspose
    } else {
        Trans::Transpose
    };
    let a = ap.get_data_mut();
    let b = bp.get_data();
    // helpers on windows of the packed arrays (0-based offsets, lengths)
    let tpsv_w = |a: &mut [T], trans: Trans, len: usize, boff: usize, xoff: usize| {
        if len == 0 {
            return;
        }
        let bw = FortranArray::new(&b[boff..boff + len * (len + 1) / 2], &[len * (len + 1) / 2]);
        let mut x = FortranArray::new(&a[xoff..xoff + len], &[len]);
        let _ = tpsv(uplo, trans, Diag::NonUnit, len as i32, &bw, &mut x, 1);
        a[xoff..xoff + len].copy_from_slice(x.get_data());
    };
    let tpmv_w = |a: &mut [T], trans: Trans, len: usize, boff: usize, xoff: usize| {
        if len == 0 {
            return;
        }
        let bw = FortranArray::new(&b[boff..boff + len * (len + 1) / 2], &[len * (len + 1) / 2]);
        let mut x = FortranArray::new(&a[xoff..xoff + len], &[len]);
        let _ = tpmv(uplo, trans, Diag::NonUnit, len as i32, &bw, &mut x, 1);
        a[xoff..xoff + len].copy_from_slice(x.get_data());
    };
    // y := alpha*A*x + y with A the packed matrix of order len at aoff, x = b[boff..], y = a[yoff..]
    let spmv_w = |a: &mut [T], alpha: T, len: usize, aoff: usize, boff: usize, yoff: usize| {
        if len == 0 {
            return;
        }
        let mlen = len * (len + 1) / 2;
        let m = FortranArray::new(&a[aoff..aoff + mlen.max(1)], &[mlen.max(1)]);
        let x = FortranArray::new(&b[boff..boff + len], &[len]);
        let mut y = FortranArray::new(&a[yoff..yoff + len], &[len]);
        let _ = spmv(herm, uplo, len as i32, alpha, &m, &x, 1, one, &mut y, 1);
        a[yoff..yoff + len].copy_from_slice(y.get_data());
    };
    // A += alpha*x*y^H + conj(alpha)*y*x^H with x = a[xoff..], y = b[boff..], A at aoff
    let spr2_w = |a: &mut [T], alpha: T, len: usize, xoff: usize, boff: usize, aoff: usize| {
        if len == 0 {
            return;
        }
        let mlen = len * (len + 1) / 2;
        let x = FortranArray::new(&a[xoff..xoff + len], &[len]);
        let y = FortranArray::new(&b[boff..boff + len], &[len]);
        let mut m = FortranArray::new(&a[aoff..aoff + mlen.max(1)], &[mlen.max(1)]);
        let _ = spr2(herm, uplo, len as i32, alpha, &x, 1, &y, 1, &mut m);
        a[aoff..aoff + mlen.max(1)].copy_from_slice(m.get_data());
    };
    let axpy_w = |a: &mut [T], alpha: T, len: usize, boff: usize, yoff: usize| {
        axpy_loop(alpha, &b[boff..boff + len], &mut a[yoff..yoff + len]);
    };
    let scal_w = |a: &mut [T], alpha: R, len: usize, off: usize| {
        for v in &mut a[off..off + len] {
            *v = v.scale_real(alpha);
        }
    };
    if itype == 1 {
        if upper {
            let mut jj = 0usize;
            for j in 1..=nu {
                let j1 = jj + 1;
                jj += j;
                a[jj - 1] = cr(re(a[jj - 1]));
                let bjj = re(b[jj - 1]);
                tpsv_w(a, tt, j, 0, j1 - 1);
                spmv_w(a, neg1, j - 1, 0, j1 - 1, j1 - 1);
                scal_w(a, one_r / bjj, j - 1, j1 - 1);
                let dot = dotc_loop(&a[j1 - 1..j1 - 1 + j - 1], &b[j1 - 1..j1 - 1 + j - 1]);
                let num = a[jj - 1] - dot;
                a[jj - 1] = num.fortran_div(cr(bjj));
            }
        } else {
            let mut kk = 1usize;
            for k in 1..=nu {
                let k1k1 = kk + nu - k + 1;
                let mut akk = re(a[kk - 1]);
                let bkk = re(b[kk - 1]);
                akk = akk / (bkk * bkk);
                a[kk - 1] = cr(akk);
                if k < nu {
                    scal_w(a, one_r / bkk, nu - k, kk);
                    let ct = cr(-(half_r * akk));
                    axpy_w(a, ct, nu - k, kk, kk);
                    spr2_w(a, neg1, nu - k, kk, kk, k1k1 - 1);
                    axpy_w(a, ct, nu - k, kk, kk);
                    tpsv_w(a, Trans::NoTranspose, nu - k, k1k1 - 1, kk);
                }
                kk = k1k1;
            }
        }
    } else if upper {
        let mut kk = 0usize;
        for k in 1..=nu {
            let k1 = kk + 1;
            kk += k;
            let akk = re(a[kk - 1]);
            let bkk = re(b[kk - 1]);
            tpmv_w(a, Trans::NoTranspose, k - 1, 0, k1 - 1);
            let ct = cr(half_r * akk);
            axpy_w(a, ct, k - 1, k1 - 1, k1 - 1);
            spr2_w(a, one, k - 1, k1 - 1, k1 - 1, 0);
            axpy_w(a, ct, k - 1, k1 - 1, k1 - 1);
            scal_w(a, bkk, k - 1, k1 - 1);
            a[kk - 1] = cr(akk * (bkk * bkk));
        }
    } else {
        let mut jj = 1usize;
        for j in 1..=nu {
            let j1j1 = jj + nu - j + 1;
            let ajj = re(a[jj - 1]);
            let bjj = re(b[jj - 1]);
            let dot = dotc_loop(&a[jj..jj + nu - j], &b[jj..jj + nu - j]);
            a[jj - 1] = cr(ajj * bjj) + dot;
            scal_w(a, bjj, nu - j, jj);
            spmv_w(a, one, nu - j, j1j1 - 1, jj, jj);
            tpmv_w(a, tt, nu - j + 1, jj - 1, jj - 1);
            jj = j1j1;
        }
    }
    Ok(())
}
