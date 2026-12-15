//! Solves a positive definite tridiagonal system (`spttrs`, `dpttrs`, `cpttrs`, `zpttrs`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `pttrs` solves `A·X = B` with the factorization from [`crate::pttrf`].
//!
//! # Arguments
//! - `uplo` (complex only): Whether the factorization was `U^H·D·U` or
//!   `L·D·L^H`.
//! - `n`, `nrhs`, `d`, `e`, `b`, `ldb`: The system; `b` is overwritten by
//!   the solution.
//!
//! # Errors
//! Validates `n`, `nrhs` and `ldb` (real: 1, 2, 6; complex: 2, 3, 7).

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
use crate::ilaenv::ilaenv;
use crate::options::Uplo;
use crate::pttrf::PtElem;

fn check(pos: i32, n: i32, nrhs: i32, ldb: i32) -> Result<()> {
    if n < 0 {
        return Err(LapackError::invalid_argument(pos, "N must be non-negative"));
    } else if nrhs < 0 {
        return Err(LapackError::invalid_argument(
            pos + 1,
            "NRHS must be non-negative",
        ));
    } else if ldb < 1.max(n) {
        return Err(LapackError::invalid_argument(
            pos + 5,
            "LDB must be at least max(1, N)",
        ));
    }
    Ok(())
}

macro_rules! pttrs_real {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32, nrhs: i32, d: &FortranArray<$t>, e: &FortranArray<$t>, b: &mut FortranArray<$t>, ldb: i32,
        ) -> Result<()> {
            check(1, n, nrhs, ldb)?;
            pttrs::<$t>(false, Uplo::Lower, "PTTRS", n, nrhs, d.get_data(), e.get_data(), b.get_data_mut(), ldb);
            Ok(())
        }
    };
}

pttrs_real!(
    /// Real Single Precision implementation of pttrs
    spttrs,
    f32
);
pttrs_real!(
    /// Real Double Precision implementation of pttrs
    dpttrs,
    f64
);

macro_rules! pttrs_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo, n: i32, nrhs: i32, d: &FortranArray<$r>, e: &FortranArray<Complex<$r>>,
            b: &mut FortranArray<Complex<$r>>, ldb: i32,
        ) -> Result<()> {
            check(2, n, nrhs, ldb)?;
            pttrs::<Complex<$r>>(true, uplo, "PTTRS", n, nrhs, d.get_data(), e.get_data(), b.get_data_mut(), ldb);
            Ok(())
        }
    };
}

pttrs_complex!(
    /// Complex Single Precision implementation of pttrs
    cpttrs,
    f32
);
pttrs_complex!(
    /// Complex Double Precision implementation of pttrs
    zpttrs,
    f64
);

/// Blocked driver; `complex` selects the reference's `C/Z` name for
/// `ILAENV`.
pub(crate) fn pttrs<T: PtElem>(
    complex: bool,
    uplo: Uplo,
    _name: &str,
    n: i32,
    nrhs: i32,
    d: &[T::Real],
    e: &[T],
    b: &mut [T],
    ldb: i32,
) {
    if n == 0 || nrhs == 0 {
        return;
    }
    let nb = if nrhs == 1 {
        1
    } else {
        let name = match (complex, std::mem::size_of::<T>()) {
            (false, 4) => "SPTTRS",
            (false, _) => "DPTTRS",
            (true, 8) => "CPTTRS",
            (true, _) => "ZPTTRS",
        };
        let opt = if complex {
            match uplo {
                Uplo::Upper => "U",
                Uplo::Lower => "L",
            }
        } else {
            " "
        };
        1.max(ilaenv(1, name, opt, n, nrhs, -1, -1))
    };
    let (nu, ldbu) = (n as usize, ldb as usize);
    let iupper = complex && uplo == Uplo::Upper;
    if nb >= nrhs {
        ptts2(iupper, complex, nu, nrhs as usize, d, e, b, ldbu);
    } else {
        let mut j = 1;
        while j <= nrhs {
            let jb = (nrhs - j + 1).min(nb);
            ptts2(
                iupper,
                complex,
                nu,
                jb as usize,
                d,
                e,
                &mut b[(j as usize - 1) * ldbu..],
                ldbu,
            );
            j += nb;
        }
    }
}

/// `L D Lᴴ x = b` on `G` right-hand sides of the same length, the recurrences of one column as in the reference.
#[inline]
fn solve_side_by_side<T: PtElem, const G: usize>(
    mut cols: [&mut [T]; G],
    d: &[T::Real],
    e: &[T],
    ef: impl Fn(T) -> T,
    eb: impl Fn(T) -> T,
) {
    let n = cols[0].len();
    let mut last: [T; G] = core::array::from_fn(|g| cols[g][0]);
    for i in 1..n {
        let f = ef(e[i - 1]);
        for (col, x) in cols.iter_mut().zip(&mut last) {
            *x = col[i] - *x * f;
            col[i] = *x;
        }
    }
    for (col, x) in cols.iter_mut().zip(&mut last) {
        *x = x.div_real(d[n - 1]);
        col[n - 1] = *x;
    }
    for i in (0..n - 1).rev() {
        let (di, f) = (d[i], eb(e[i]));
        for (col, x) in cols.iter_mut().zip(&mut last) {
            *x = col[i].div_real(di) - *x * f;
            col[i] = *x;
        }
    }
}

/// The solves for `nrhs` columns (`iupper`: the complex `IUPLO = 1` form).
pub(crate) fn ptts2<T: PtElem>(
    iupper: bool,
    complex: bool,
    n: usize,
    nrhs: usize,
    d: &[T::Real],
    e: &[T],
    b: &mut [T],
    ldb: usize,
) {
    if n <= 1 {
        if n == 1 {
            let r = <T::Real as num_core::One>::one() / d[0];
            for j in 0..nrhs {
                b[j * ldb] = b[j * ldb].scale_real(r);
            }
        }
        return;
    }
    // (conjugate forward, conjugate backward)
    let (cf, cb) = if complex {
        (iupper, !iupper)
    } else {
        (false, false)
    };
    let ef = |z: T| if cf { z.conjugate() } else { z };
    let eb = |z: T| if cb { z.conjugate() } else { z };
    if complex && nrhs <= 2 {
        for j in 0..nrhs {
            let col = &mut b[j * ldb..j * ldb + n];
            for i in 1..n {
                col[i] = col[i] - col[i - 1] * ef(e[i - 1]);
            }
            for i in 0..n {
                col[i] = col[i].div_real(d[i]);
            }
            for i in (0..n - 1).rev() {
                col[i] = col[i] - col[i + 1] * eb(e[i]);
            }
        }
    } else {
        // The right-hand sides are independent, and each recurrence is a chain of dependent operations: several run
        // side by side, so that their latencies overlap.
        let mut j = 0;
        while j + 8 <= nrhs {
            let mut cols = b[j * ldb..].chunks_mut(ldb);
            let cols: [&mut [T]; 8] =
                core::array::from_fn(|_| &mut cols.next().expect("8 columns are left")[..n]);
            solve_side_by_side(cols, d, e, ef, eb);
            j += 8;
        }
        while j < nrhs {
            solve_side_by_side([&mut b[j * ldb..j * ldb + n]], d, e, ef, eb);
            j += 1;
        }
    }
}
