//! Generates all or part of the orthogonal/unitary matrix `Q` from a QL
//! factorization, unblocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `org2l` generates an `m` by `n` matrix `Q` with orthonormal columns,
//! defined as the last `n` columns of a product of `k` elementary reflectors
//! of order `m`: `Q = H(k) . . . H(2) H(1)`, as returned by `geqlf`.
//!
//! The real forms are `sorg2l`/`dorg2l`; the complex ones `cung2l`/`zung2l`.
//!
//! # Arguments
//! - `m`: The number of rows of `Q`. `m >= 0`.
//! - `n`: The number of columns of `Q`. `m >= n >= 0`.
//! - `k`: The number of reflectors. `n >= k >= 0`.
//! - `a`: `[in,out]` - on entry, the `n - k + i`-th column holds the vector
//!   defining `H(i)`; on exit the `m` by `n` matrix `Q`.
//! - `lda`: Leading dimension of `A`, `>= max(1, m)`.
//! - `tau`: `tau[i]` is `H(i)`'s scalar factor, dimension `k`.
//! - `work`: Scratch, dimension `n`.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `k` (3) and `lda` (5).
//!
//! # Note
//! Mirrors [`crate::org2r`]: each step applies `H(i)` to the columns on its
//! left with [`crate::larf1l`] (whose vector has an implicit trailing `1`),
//! then scales the reflector column by `-tau` and sets its diagonal to
//! `1 - tau`. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::larf1l::larf1l_s;
use crate::options::{Side, Trans};

macro_rules! org2l_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32,
            n: i32,
            k: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            tau: &FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            org2l(m, n, k, a, lda, tau, work)
        }
    };
}

org2l_wrapper!(
    /// Real Single Precision implementation of `org2l`
    sorg2l,
    f32
);
org2l_wrapper!(
    /// Real Double Precision implementation of `org2l`
    dorg2l,
    f64
);
org2l_wrapper!(
    /// Complex Single Precision implementation of `ung2l`
    cung2l,
    num_core::complex::Complex<f32>
);
org2l_wrapper!(
    /// Complex Double Precision implementation of `ung2l`
    zung2l,
    num_core::complex::Complex<f64>
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap
)]
fn org2l<T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>, R: RealScalar>(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    }
    if n < 0 || n > m {
        return Err(LapackError::invalid_argument(2, "N must be in 0..=M"));
    }
    if k < 0 || k > n {
        return Err(LapackError::invalid_argument(3, "K must be in 0..=N"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            5,
            "LDA must be at least max(1, M)",
        ));
    }
    if n <= 0 {
        return Ok(());
    }

    let (zero, one) = (T::zero(), T::one());
    let ldau = lda as usize;
    let idx = |row: i32, col: i32| (col as usize - 1) * ldau + (row as usize - 1);
    let tau_data = tau.get_data();

    // Initialise columns 1:n-k to columns of the unit matrix.
    for j in 1..=(n - k) {
        let ad = a.get_data_mut();
        for l in 1..=m {
            ad[idx(l, j)] = zero;
        }
        ad[idx(m - n + j, j)] = one;
    }

    for i in 1..=k {
        let ii = n - k + i;

        // Apply H(i) to A(1:m-k+i,1:n-k+i) from the left.
        let taui = tau_data[(i - 1) as usize];
        if ii > 1 {
            let rows = m - n + ii;
            let trans = if size_of::<T>() == size_of::<<T as Scalar>::Real>() {
                Trans::Transpose
            } else {
                Trans::ConjugateTranspose
            };
            // the reflector's column lies wholly after the columns it is applied to
            let (head, tail) = a.get_data_mut().split_at_mut(idx(1, ii));
            larf1l_s(
                Side::Left,
                rows,
                ii - 1,
                tail,
                0,
                1,
                taui,
                head,
                0,
                lda,
                work.get_data_mut(),
                trans,
                true,
            )?;
        }
        let ad = a.get_data_mut();
        // Unary negation, not `zero - taui` (see `org2r`): it matters when
        // `tau` is exactly zero.
        let negtau = -taui;
        for l in 1..(m - n + ii) {
            ad[idx(l, ii)] *= negtau;
        }
        ad[idx(m - n + ii, ii)] = one - taui;

        // Set A(m-k+i+1:m,n-k+i) to zero.
        for l in (m - n + ii + 1)..=m {
            ad[idx(l, ii)] = zero;
        }
    }
    Ok(())
}
