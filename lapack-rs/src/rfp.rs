//! Full, packed and RFP storage conversions: `trttf`, `tfttr`, `tpttf`, `tfttp`, `trttp`, `tpttr`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Copies a triangular matrix between standard full storage (`tr`), packed
//! storage (`tp`) and rectangular full packed storage (`tf`, RFP). The RFP
//! conversions of complex matrices conjugate the entries the reference reads
//! from the transposed half.
//!
//! # Arguments
//! - `transr`: [`Trans::NoTranspose`] for the normal RFP array, otherwise the
//!   transposed one ([`Trans::Transpose`] real, [`Trans::ConjugateTranspose`]
//!   complex).
//! - `uplo`, `n`, `a`, `lda`, `ap`, `arf`: The matrix in the respective
//!   formats.
//!
//! # Errors
//! The option, `n` and `lda` arguments, at the reference positions.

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
    clippy::useless_let_if_seq
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::options::{Trans, Uplo};

/// One RFP array entry: its position, the full-matrix element it holds and
/// whether complex conversions conjugate it.
type Entry = (isize, usize, usize, bool);

/// The RFP layout of an order-`n` triangle (`n >= 2`), in the order of the
/// reference's loops (`ij` as 0-based position).
fn rfp_entries(normal: bool, lower: bool, n: usize) -> Vec<Entry> {
    let (ni, nt) = (n as isize, (n * (n + 1) / 2) as isize);
    let (n1, n2) = if lower {
        (n - n / 2, n / 2)
    } else {
        (n / 2, n - n / 2)
    };
    let mut out: Vec<Entry> = Vec::with_capacity(n * (n + 1) / 2);
    let mut ij: isize = 0;
    let mut push = |ij: &mut isize, r: usize, c: usize, cj: bool| {
        out.push((*ij, r, c, cj));
        *ij += 1;
    };
    if n % 2 == 1 {
        if normal {
            if lower {
                for j in 0..=n2 {
                    for i in n1..=n2 + j {
                        push(&mut ij, n2 + j, i, true);
                    }
                    for i in j..n {
                        push(&mut ij, i, j, false);
                    }
                }
            } else {
                ij = nt - ni;
                for j in (n1..n).rev() {
                    for i in 0..=j {
                        push(&mut ij, i, j, false);
                    }
                    for l in j - n1..n1 {
                        push(&mut ij, j - n1, l, true);
                    }
                    ij -= 2 * ni;
                }
            }
        } else if lower {
            for j in 0..n2 {
                for i in 0..=j {
                    push(&mut ij, j, i, true);
                }
                for i in n1 + j..n {
                    push(&mut ij, i, n1 + j, false);
                }
            }
            for j in n2..n {
                for i in 0..n1 {
                    push(&mut ij, j, i, true);
                }
            }
        } else {
            for j in 0..=n1 {
                for i in n1..n {
                    push(&mut ij, j, i, true);
                }
            }
            for j in 0..n1 {
                for i in 0..=j {
                    push(&mut ij, i, j, false);
                }
                for l in n2 + j..n {
                    push(&mut ij, n2 + j, l, true);
                }
            }
        }
    } else {
        let k = n / 2;
        if normal {
            if lower {
                for j in 0..k {
                    for i in k..=k + j {
                        push(&mut ij, k + j, i, true);
                    }
                    for i in j..n {
                        push(&mut ij, i, j, false);
                    }
                }
            } else {
                ij = nt - ni - 1;
                for j in (k..n).rev() {
                    for i in 0..=j {
                        push(&mut ij, i, j, false);
                    }
                    for l in j - k..k {
                        push(&mut ij, j - k, l, true);
                    }
                    ij -= ni + ni + 2;
                }
            }
        } else if lower {
            for i in k..n {
                push(&mut ij, i, k, false);
            }
            for j in 0..k.saturating_sub(1) {
                for i in 0..=j {
                    push(&mut ij, j, i, true);
                }
                for i in k + 1 + j..n {
                    push(&mut ij, i, k + 1 + j, false);
                }
            }
            for j in k - 1..n {
                for i in 0..k {
                    push(&mut ij, j, i, true);
                }
            }
        } else {
            for j in 0..=k {
                for i in k..n {
                    push(&mut ij, j, i, true);
                }
            }
            for j in 0..k.saturating_sub(1) {
                for i in 0..=j {
                    push(&mut ij, i, j, false);
                }
                for l in k + 1 + j..n {
                    push(&mut ij, k + 1 + j, l, true);
                }
            }
            let j = k - 1;
            for i in 0..=j {
                push(&mut ij, i, j, false);
            }
        }
    }
    out
}

/// 0-based position of element `(i, j)` in the packed triangle.
const fn packed(upper: bool, n: usize, i: usize, j: usize) -> usize {
    if upper {
        i + j * (j + 1) / 2
    } else {
        i - j + j * (2 * n - j + 1) / 2
    }
}

fn conj_if<T: Scalar>(cx: bool, c: bool, v: T) -> T {
    if cx && c { v.conjugate() } else { v }
}

fn check_transr(cx: bool, transr: Trans) -> Result<bool> {
    match (cx, transr) {
        (_, Trans::NoTranspose) | (false, Trans::Transpose) | (true, Trans::ConjugateTranspose) => {
            Ok(transr == Trans::NoTranspose)
        }
        _ => Err(LapackError::invalid_argument(
            1,
            "TRANSR must be N or T (C for complex)",
        )),
    }
}

macro_rules! rfp_wrapper {
    ($(#[$doc:meta])* $trttf:ident, $tfttr:ident, $tpttf:ident, $tfttp:ident, $t:ty, $cx:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $trttf(
            transr: Trans, uplo: Uplo, n: i32, a: &FortranArray<$t>, lda: i32, arf: &mut FortranArray<$t>,
        ) -> Result<()> {
            let normal = check_transr($cx, transr)?;
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            }
            let (nu, ld) = (n as usize, lda as usize);
            let (ad, rf) = (a.get_data(), arf.get_data_mut());
            if nu == 1 {
                rf[0] = conj_if($cx, !normal, ad[0]);
            } else if nu > 1 {
                for (ij, i, j, c) in rfp_entries(normal, uplo == Uplo::Lower, nu) {
                    rf[ij as usize] = conj_if($cx, c, ad[i + j * ld]);
                }
            }
            Ok(())
        }

        /// RFP to full triangular storage.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $tfttr(
            transr: Trans, uplo: Uplo, n: i32, arf: &FortranArray<$t>, a: &mut FortranArray<$t>, lda: i32,
        ) -> Result<()> {
            let normal = check_transr($cx, transr)?;
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(6, "LDA must be at least max(1, N)"));
            }
            let (nu, ld) = (n as usize, lda as usize);
            let (rf, ad) = (arf.get_data(), a.get_data_mut());
            if nu == 1 {
                ad[0] = conj_if($cx, !normal, rf[0]);
            } else if nu > 1 {
                for (ij, i, j, c) in rfp_entries(normal, uplo == Uplo::Lower, nu) {
                    ad[i + j * ld] = conj_if($cx, c, rf[ij as usize]);
                }
            }
            Ok(())
        }

        /// Packed to RFP storage.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $tpttf(
            transr: Trans, uplo: Uplo, n: i32, ap: &FortranArray<$t>, arf: &mut FortranArray<$t>,
        ) -> Result<()> {
            let normal = check_transr($cx, transr)?;
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            }
            let nu = n as usize;
            let (p, rf) = (ap.get_data(), arf.get_data_mut());
            if nu == 1 {
                rf[0] = conj_if($cx, !normal, p[0]);
            } else if nu > 1 {
                let upper = uplo == Uplo::Upper;
                for (ij, i, j, c) in rfp_entries(normal, !upper, nu) {
                    rf[ij as usize] = conj_if($cx, c, p[packed(upper, nu, i, j)]);
                }
            }
            Ok(())
        }

        /// RFP to packed storage.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $tfttp(
            transr: Trans, uplo: Uplo, n: i32, arf: &FortranArray<$t>, ap: &mut FortranArray<$t>,
        ) -> Result<()> {
            let normal = check_transr($cx, transr)?;
            if n < 0 {
                return Err(LapackError::invalid_argument(3, "N must be non-negative"));
            }
            let nu = n as usize;
            let (rf, p) = (arf.get_data(), ap.get_data_mut());
            if nu == 1 {
                p[0] = conj_if($cx, !normal, rf[0]);
            } else if nu > 1 {
                let upper = uplo == Uplo::Upper;
                for (ij, i, j, c) in rfp_entries(normal, !upper, nu) {
                    p[packed(upper, nu, i, j)] = conj_if($cx, c, rf[ij as usize]);
                }
            }
            Ok(())
        }
    };
}

rfp_wrapper!(
    /// Real Single Precision implementation of `trttf` (full to RFP storage)
    strttf,
    stfttr,
    stpttf,
    stfttp,
    f32,
    false
);
rfp_wrapper!(
    /// Real Double Precision implementation of `trttf` (full to RFP storage)
    dtrttf,
    dtfttr,
    dtpttf,
    dtfttp,
    f64,
    false
);
rfp_wrapper!(
    /// Complex Single Precision implementation of `trttf` (full to RFP storage)
    ctrttf,
    ctfttr,
    ctpttf,
    ctfttp,
    Complex<f32>,
    true
);
rfp_wrapper!(
    /// Complex Double Precision implementation of `trttf` (full to RFP storage)
    ztrttf,
    ztfttr,
    ztpttf,
    ztfttp,
    Complex<f64>,
    true
);

macro_rules! trttp_wrapper {
    ($(#[$doc:meta])* $trttp:ident, $tpttr:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $trttp(uplo: Uplo, n: i32, a: &FortranArray<$t>, lda: i32, ap: &mut FortranArray<$t>) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(4, "LDA must be at least max(1, N)"));
            }
            let (nu, ld) = (n as usize, lda as usize);
            let (ad, p) = (a.get_data(), ap.get_data_mut());
            let mut k = 0;
            for j in 0..nu {
                let rows = if uplo == Uplo::Upper { 0..j + 1 } else { j..nu };
                for i in rows {
                    p[k] = ad[i + j * ld];
                    k += 1;
                }
            }
            Ok(())
        }

        /// Packed to full triangular storage.
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $tpttr(uplo: Uplo, n: i32, ap: &FortranArray<$t>, a: &mut FortranArray<$t>, lda: i32) -> Result<()> {
            if n < 0 {
                return Err(LapackError::invalid_argument(2, "N must be non-negative"));
            } else if lda < 1.max(n) {
                return Err(LapackError::invalid_argument(5, "LDA must be at least max(1, N)"));
            }
            let (nu, ld) = (n as usize, lda as usize);
            let (p, ad) = (ap.get_data(), a.get_data_mut());
            let mut k = 0;
            for j in 0..nu {
                let rows = if uplo == Uplo::Upper { 0..j + 1 } else { j..nu };
                for i in rows {
                    ad[i + j * ld] = p[k];
                    k += 1;
                }
            }
            Ok(())
        }
    };
}

trttp_wrapper!(
    /// Real Single Precision implementation of `trttp`
    strttp,
    stpttr,
    f32
);
trttp_wrapper!(
    /// Real Double Precision implementation of `trttp`
    dtrttp,
    dtpttr,
    f64
);
trttp_wrapper!(
    /// Complex Single Precision implementation of `trttp`
    ctrttp,
    ctpttr,
    Complex<f32>
);
trttp_wrapper!(
    /// Complex Double Precision implementation of `trttp`
    ztrttp,
    ztpttr,
    Complex<f64>
);
