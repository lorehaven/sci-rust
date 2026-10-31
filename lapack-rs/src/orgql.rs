//! Generates all or part of the orthogonal/unitary matrix `Q` from a QL
//! factorization, blocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `orgql` generates an `m` by `n` matrix `Q` with orthonormal columns,
//! defined as the last `n` columns of a product of `k` elementary reflectors
//! of order `m`: `Q = H(k) . . . H(2) H(1)`, as returned by `geqlf`. It is
//! the blocked version of [`crate::org2l`].
//!
//! The real forms are `sorgql`/`dorgql`; the complex ones `cungql`/`zungql`.
//!
//! # Arguments
//! As [`crate::org2l`], plus `work`, whose length plays the reference's
//! `LWORK` (at least `max(1, n)`; [`dorgql_work_size`] and friends give the
//! optimal `n * nb`).
//!
//! # Errors
//! Validates `m` (1), `n` (2), `k` (3), `lda` (5) and that `work` holds at
//! least `max(1, n)` elements (7, the reference's `LWORK` check).
//!
//! # Note
//! The block loop applies each panel with [`crate::larft`] and
//! [`crate::larfb`] on windows of `A`, copied out and back (the reference
//! passes `A( 1, N-K+I )` and `WORK( IB+1 )` by address). This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::ilaenv::ilaenv;
use crate::larfb::{clarfb, dlarfb, slarfb, zlarfb};
use crate::larft::{clarft, dlarft, slarft, zlarft};
use crate::larft_lvl2::view;
use crate::options::{Direct, Side, Storev, Trans};
use crate::org2l::{cung2l, dorg2l, sorg2l, zung2l};

type Org2l<T> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<T>,
    i32,
    &FortranArray<T>,
    &mut FortranArray<T>,
) -> Result<()>;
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

macro_rules! orgql_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $nm:literal, $org2l:ident, $larft:ident, $larfb:ident) => {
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
            orgql(m, n, k, a, lda, tau, work, $nm, $org2l, $larft, $larfb)
        }

        /// The workspace length (`LWORK`) this routine performs best with.
        #[must_use]
        pub fn $size(m: i32, n: i32, k: i32) -> i32 {
            if n == 0 { 1 } else { n * ilaenv(1, $nm, " ", m, n, k, -1) }
        }
    };
}

orgql_wrapper!(
    /// Real Single Precision implementation of `orgql`
    sorgql,
    sorgql_work_size,
    f32,
    "SORGQL",
    sorg2l,
    slarft,
    slarfb
);
orgql_wrapper!(
    /// Real Double Precision implementation of `orgql`
    dorgql,
    dorgql_work_size,
    f64,
    "DORGQL",
    dorg2l,
    dlarft,
    dlarfb
);
orgql_wrapper!(
    /// Complex Single Precision implementation of `ungql`
    cungql,
    cungql_work_size,
    num_core::complex::Complex<f32>,
    "CUNGQL",
    cung2l,
    clarft,
    clarfb
);
orgql_wrapper!(
    /// Complex Double Precision implementation of `ungql`
    zungql,
    zungql_work_size,
    num_core::complex::Complex<f64>,
    "ZUNGQL",
    zung2l,
    zlarft,
    zlarfb
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn orgql<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    k: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    tau: &FortranArray<T>,
    work: &mut FortranArray<T>,
    name: &str,
    org2l: Org2l<T>,
    larft: Larft<T>,
    larfb: Larfb<T>,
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
    let lwork = work.get_data().len() as i32;
    let mut nb = 0;
    let lwkopt = if n == 0 {
        1
    } else {
        nb = ilaenv(1, name, " ", m, n, k, -1);
        n * nb
    };
    work.get_data_mut()[0] = T::from_real(R::from(f64::from(lwkopt)).expect("fits"));
    if lwork < 1.max(n) {
        return Err(LapackError::invalid_argument(
            7,
            "WORK must hold at least max(1, N) elements",
        ));
    }
    if n <= 0 {
        return Ok(());
    }

    let mut nbmin = 2;
    let mut nx = 0;
    let mut iws = n;
    let mut ldwork = 0;
    if nb > 1 && nb < k {
        // Determine when to cross over from blocked to unblocked code.
        nx = 0.max(ilaenv(3, name, " ", m, n, k, -1));
        if nx < k {
            // Determine if workspace is large enough for blocked code.
            ldwork = n;
            iws = ldwork * nb;
            if lwork < iws {
                // Not enough workspace to use optimal NB: reduce NB and
                // determine the minimum value of NB.
                nb = lwork / ldwork;
                nbmin = 2.max(ilaenv(2, name, " ", m, n, k, -1));
            }
        }
    }

    let (zero, ldau) = (T::zero(), lda as usize);
    let idx = |i: i32, j: i32| (j as usize - 1) * ldau + (i as usize - 1);
    let kk;
    if nb >= nbmin && nb < k && nx < k {
        // Use blocked code after the first block. The last kk columns are
        // handled by the block method.
        kk = k.min(((k - nx + nb - 1) / nb) * nb);

        // Set A(m-kk+1:m,1:n-kk) to zero.
        let ad = a.get_data_mut();
        for j in 1..=(n - kk) {
            for i in (m - kk + 1)..=m {
                ad[idx(i, j)] = zero;
            }
        }
    } else {
        kk = 0;
    }

    // Use unblocked code for the first or only block.
    {
        let (mm, nn, kn) = (m - kk, n - kk, k - kk);
        let mut blk = block(a.get_data(), 0, ldau, mm as usize, nn as usize);
        let tau_blk = FortranArray::new(tau.get_data(), &[tau.get_data().len().max(1)]);
        org2l(mm, nn, kn, &mut blk, mm.max(1), &tau_blk, work)?;
        put_block(a.get_data_mut(), 0, ldau, mm as usize, nn as usize, &blk);
    }

    if kk > 0 {
        // Use blocked code.
        let mut i = k - kk + 1;
        while i <= k {
            let ib = nb.min(k - i + 1);
            if n - k + i > 1 {
                // Form the triangular factor of the block reflector
                // H = H(i+ib-1) . . . H(i+1) H(i).
                let rows = m - k + i + ib - 1;
                let v = block(
                    a.get_data(),
                    idx(1, n - k + i),
                    ldau,
                    rows as usize,
                    ib as usize,
                );
                let tau_i = view(tau.get_data(), (i - 1) as usize, ib as usize);
                let mut t = FortranArray::new(
                    &vec![zero; (ldwork * ib) as usize],
                    &[ldwork as usize, ib as usize],
                );
                larft(
                    Direct::Backward,
                    Storev::Columnwise,
                    rows,
                    ib,
                    &v,
                    rows,
                    &tau_i,
                    &mut t,
                    ldwork,
                )?;

                // Apply H to A(1:m-k+i+ib-1,1:n-k+i-1) from the left.
                let ncols = n - k + i - 1;
                let mut c = block(a.get_data(), 0, ldau, rows as usize, ncols as usize);
                let mut w2 = FortranArray::new(
                    &vec![zero; (ldwork * ib) as usize],
                    &[ldwork as usize, ib as usize],
                );
                larfb(
                    Side::Left,
                    Trans::NoTranspose,
                    Direct::Backward,
                    Storev::Columnwise,
                    rows,
                    ncols,
                    ib,
                    &v,
                    rows,
                    &t,
                    ldwork,
                    &mut c,
                    rows,
                    &mut w2,
                    ldwork,
                )?;
                put_block(a.get_data_mut(), 0, ldau, rows as usize, ncols as usize, &c);
            }

            // Apply H to rows 1:m-k+i+ib-1 of current block.
            {
                let rows = m - k + i + ib - 1;
                let mut blk = block(
                    a.get_data(),
                    idx(1, n - k + i),
                    ldau,
                    rows as usize,
                    ib as usize,
                );
                let tau_i = view(tau.get_data(), (i - 1) as usize, ib as usize);
                org2l(rows, ib, ib, &mut blk, rows, &tau_i, work)?;
                put_block(
                    a.get_data_mut(),
                    idx(1, n - k + i),
                    ldau,
                    rows as usize,
                    ib as usize,
                    &blk,
                );
            }

            // Set rows m-k+i+ib:m of current block to zero.
            let ad = a.get_data_mut();
            for j in (n - k + i)..(n - k + i + ib) {
                for l in (m - k + i + ib)..=m {
                    ad[idx(l, j)] = zero;
                }
            }
            i += nb;
        }
    }

    work.get_data_mut()[0] = T::from_real(R::from(f64::from(iws)).expect("fits"));
    Ok(())
}
