//! Complex scaled Hilbert matrices with known exact inverses (`clahilb`,
//! `zlahilb`).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Generates the `n` by `n` scaled complex Hilbert matrix `A`, a right-hand
//! side `B` and the exact solution `X` of `A * X = B`, built from the real
//! Hilbert matrix scaled by a diagonal of unit complex phases. The scale
//! factor `M` (the lcm of `1..=2n-1`) makes the entries integers up to
//! `n = 6`; for `7 <= n <= 11` it is only approximate and `1` is returned.
//! The real forms are [`crate::lahilb`].
//!
//! # Arguments
//! - `n`: The order of `A` (at most `11`).
//! - `nrhs`: The number of columns of `B` and `X`.
//! - `a`, `lda`: `[out]` the matrix, `lda >= n`.
//! - `x`, `ldx`: `[out]` the exact solution, `ldx >= n`.
//! - `b`, `ldb`: `[out]` the right-hand side, `ldb >= n`.
//! - `work`: Workspace, `n` reals.
//! - `path`: The three-character LAPACK path name; its characters 2-3 select
//!   the symmetric (`SY`, giving a complex symmetric `A`) or the Hermitian
//!   variant (anything else).
//!
//! # Errors
//! Validates `n` (1), `nrhs` (2), `lda` (4), `ldx` (6) and `ldb` (8).
//!
//! # Returns
//! `Ok(0)`, or `Ok(1)` when `n > 6` and the matrix is only approximate.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::manual_range_contains,
    clippy::missing_errors_doc
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::laset::{claset, zlaset};

const NMAX_EXACT: i32 = 6;
const NMAX_APPROX: i32 = 11;
const SIZE_D: i32 = 8;

macro_rules! lahilb_cplx {
    ($(#[$doc:meta])* $name:ident, $r:ty, $laset:ident) => {
        $(#[$doc])*
        pub fn $name(
            n: i32,
            nrhs: i32,
            a: &mut FortranArray<Complex<$r>>,
            lda: i32,
            x: &mut FortranArray<Complex<$r>>,
            ldx: i32,
            b: &mut FortranArray<Complex<$r>>,
            ldb: i32,
            work: &mut FortranArray<$r>,
            path: &str,
        ) -> Result<i32> {
            type C = Complex<$r>;
            let c = |re: $r, im: $r| C::new(re, im);
            let d1: [C; 8] = [
                c(-1.0, 0.0), c(0.0, 1.0), c(-1.0, -1.0), c(0.0, -1.0),
                c(1.0, 0.0), c(-1.0, 1.0), c(1.0, 1.0), c(1.0, -1.0),
            ];
            let d2: [C; 8] = [
                c(-1.0, 0.0), c(0.0, -1.0), c(-1.0, 1.0), c(0.0, 1.0),
                c(1.0, 0.0), c(-1.0, -1.0), c(1.0, -1.0), c(1.0, 1.0),
            ];
            let invd1: [C; 8] = [
                c(-1.0, 0.0), c(0.0, -1.0), c(-0.5, 0.5), c(0.0, 1.0),
                c(1.0, 0.0), c(-0.5, -0.5), c(0.5, -0.5), c(0.5, 0.5),
            ];
            let invd2: [C; 8] = [
                c(-1.0, 0.0), c(0.0, 1.0), c(-0.5, -0.5), c(0.0, -1.0),
                c(1.0, 0.0), c(-0.5, 0.5), c(0.5, 0.5), c(0.5, -0.5),
            ];

            // LSAMEN(2, PATH(2:3), 'SY')
            let sy = path
                .get(1..3)
                .is_some_and(|c2| c2.eq_ignore_ascii_case("SY"));

            if n < 0 || n > NMAX_APPROX {
                return Err(LapackError::invalid_argument(1, "N must be in 0..=11"));
            }
            if nrhs < 0 {
                return Err(LapackError::invalid_argument(2, "NRHS must be non-negative"));
            }
            if lda < n {
                return Err(LapackError::invalid_argument(4, "LDA must be at least N"));
            }
            if ldx < n {
                return Err(LapackError::invalid_argument(6, "LDX must be at least N"));
            }
            if ldb < n {
                return Err(LapackError::invalid_argument(8, "LDB must be at least N"));
            }
            let info = i32::from(n > NMAX_EXACT);

            // M = lcm(1, 2, ..., 2n-1)
            let mut m: i32 = 1;
            for i in 2..=(2 * n - 1) {
                let (mut tm, mut ti) = (m, i);
                let mut r = tm % ti;
                while r != 0 {
                    tm = ti;
                    ti = r;
                    r = tm % ti;
                }
                m = (m / ti) * i;
            }

            // REAL * COMPLEX converts the real operand to COMPLEX first
            let cr = |v: $r| C::new(v, 0.0);
            let mr = m as $r;
            for j in 1..=n {
                for i in 1..=n {
                    let ju = (j % SIZE_D) as usize;
                    let iu = (i % SIZE_D) as usize;
                    let left = d1[ju] * cr(mr / ((i + j - 1) as $r));
                    a[(i, j)] = if sy { left * d1[iu] } else { left * d2[iu] };
                }
            }
            $laset(None, n, nrhs, c(0.0, 0.0), c(mr, 0.0), b, ldb);
            work[1_i32] = n as $r;
            for j in 2..=n {
                work[j] = (((work[j - 1] / ((j - 1) as $r)) * ((j - 1 - n) as $r)) / ((j - 1) as $r))
                    * ((n + j - 1) as $r);
            }
            for j in 1..=nrhs {
                for i in 1..=n {
                    let ju = (j % SIZE_D) as usize;
                    let iu = (i % SIZE_D) as usize;
                    let left = if sy { invd1[ju] } else { invd2[ju] }
                        * cr((work[i] * work[j]) / ((i + j - 1) as $r));
                    x[(i, j)] = left * invd1[iu];
                }
            }
            Ok(info)
        }
    };
}

lahilb_cplx!(
    /// Complex Single Precision implementation of `lahilb`
    clahilb,
    f32,
    claset
);
lahilb_cplx!(
    /// Complex Double Precision implementation of `lahilb`
    zlahilb,
    f64,
    zlaset
);
