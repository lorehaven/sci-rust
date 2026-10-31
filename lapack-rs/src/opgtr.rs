//! Generates the orthogonal (unitary) matrix of `sptrd`/`hptrd`: `opgtr`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Generates the real orthogonal (complex unitary, `upgtr`) matrix `Q` that
//! `sptrd` (`hptrd`) determined as a product of `n-1` elementary reflectors
//! stored in packed form.
//!
//! # Arguments
//! - `uplo`, `n`, `ap`, `tau`: As returned by `sptrd` (`hptrd`).
//! - `q`, `ldq`: `[out]` the `n` by `n` matrix `Q`.
//! - `work`: At least `n - 1` entries.
//!
//! # Errors
//! Validates `n` (2) and `ldq` (6).

#![allow(
    clippy::range_plus_one,
    clippy::branches_sharing_code,
    clippy::missing_const_for_fn,
    clippy::range_minus_one,
    clippy::type_complexity,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::semicolon_if_nothing_returned,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::float_cmp
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::options::Uplo;
use crate::org2l::{cung2l, dorg2l, sorg2l, zung2l};
use crate::org2r::{cung2r, dorg2r, sorg2r, zung2r};

type Gen<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
) -> Result<()>;

macro_rules! opgtr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $g2l:ident, $g2r:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, ap: &FortranArray<$t>, tau: &FortranArray<$t>,
            q: &mut FortranArray<$t>, ldq: i32, work: &mut FortranArray<$t>,
        ) -> Result<()> {
            opgtr::<$t>(uplo, n, ap, tau, q, ldq, work, $g2l, $g2r)
        }
    };
}

opgtr_wrapper!(
    /// Real Single Precision implementation of `opgtr`
    sopgtr,
    f32,
    sorg2l,
    sorg2r
);
opgtr_wrapper!(
    /// Real Double Precision implementation of `opgtr`
    dopgtr,
    f64,
    dorg2l,
    dorg2r
);
opgtr_wrapper!(
    /// Complex Single Precision implementation of `upgtr`
    cupgtr,
    Complex<f32>,
    cung2l,
    cung2r
);
opgtr_wrapper!(
    /// Complex Double Precision implementation of `upgtr`
    zupgtr,
    Complex<f64>,
    zung2l,
    zung2r
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn opgtr<T: Scalar + Number>(
    uplo: Uplo,
    n: i32,
    ap: &FortranArray<T>,
    tau: &FortranArray<T>,
    q: &mut FortranArray<T>,
    ldq: i32,
    work: &mut FortranArray<T>,
    g2l: Gen<T>,
    g2r: Gen<T>,
) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    } else if ldq < 1.max(n) {
        return Err(LapackError::invalid_argument(
            6,
            "LDQ must be at least max(1, N)",
        ));
    }
    if n == 0 {
        return Ok(());
    }
    let (zero, one) = (T::zero(), T::one());
    let apd = ap.get_data();
    let ld = ldq as usize;
    let nu = n as usize;
    let ix = |i: usize, j: usize| (i - 1) + (j - 1) * ld;
    if uplo == Uplo::Upper {
        let qd = q.get_data_mut();
        let mut ij = 2usize;
        for j in 1..nu {
            for i in 1..j {
                qd[ix(i, j)] = apd[ij - 1];
                ij += 1;
            }
            ij += 2;
            qd[ix(nu, j)] = zero;
        }
        for i in 1..nu {
            qd[ix(i, nu)] = zero;
        }
        qd[ix(nu, nu)] = one;
        g2l(n - 1, n - 1, n - 1, q, ldq, tau, work)?;
    } else {
        let qd = q.get_data_mut();
        qd[ix(1, 1)] = one;
        for i in 2..=nu {
            qd[ix(i, 1)] = zero;
        }
        let mut ij = 3usize;
        for j in 2..=nu {
            qd[ix(1, j)] = zero;
            for i in j + 1..=nu {
                qd[ix(i, j)] = apd[ij - 1];
                ij += 1;
            }
            ij += 2;
        }
        if n > 1 {
            let m = nu - 1;
            let mut sub = block(q.get_data(), ix(2, 2), ld, m, m);
            g2r(n - 1, n - 1, n - 1, &mut sub, m as i32, tau, work)?;
            put_block(q.get_data_mut(), ix(2, 2), ld, m, m, &sub);
        }
    }
    Ok(())
}
