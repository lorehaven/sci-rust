//! Reduces a symmetric (Hermitian) matrix to real symmetric tridiagonal
//! form by an orthogonal (unitary) similarity transformation, blocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `sytrd` reduces a real symmetric matrix `A` to real symmetric tridiagonal
//! form `T` by an orthogonal similarity transformation: `Qᵀ * A * Q = T`.
//! The complex counterpart `hetrd` reduces a Hermitian matrix to *real*
//! symmetric tridiagonal form with a unitary transformation. It is the
//! blocked version of [`crate::sytd2`]: panels of `nb` columns are reduced by
//! [`crate::latrd`], the trailing matrix is updated with a rank-`2nb` update,
//! and the last block is finished by `sytd2`.
//!
//! The real forms are `ssytrd`/`dsytrd`, the complex ones `chetrd`/`zhetrd`.
//!
//! # Arguments
//! As [`crate::sytd2`], plus:
//! - `work`: Scratch, at least 1 long. `n * nb` (see [`dsytrd_work_size`]
//!   and friends) lets the blocked code use the preferred block size; a
//!   shorter buffer reduces `nb` exactly as the reference's `LWORK` logic
//!   does. On exit `work(1)` holds the optimal length.
//!
//! # Errors
//! Validates `n` (2), `lda` (4) and that `work` is not empty (8, the
//! reference's `LWORK < 1` check).
//!
//! # Note
//! The rank-`2nb` trailing update (`SYR2K`/`HER2K`) acts on windows of `A`
//! and of `work`, run through the crate's own BLAS by
//! [`crate::helpers::blocks`]. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::gebd2::Larfg;
use crate::helpers::blocks::rank2k_same_blk;
use crate::ilaenv::ilaenv;
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use crate::latrd::latrd;
use crate::options::Uplo;
use crate::sytd2::{chetd2, dsytd2, ssytd2, zhetd2};

type Sytd2<T, R> = fn(
    Uplo,
    i32,
    &mut FortranArray<T>,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<T>,
) -> Result<()>;

macro_rules! sytrd_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $nm:literal, $herm:expr, $larfg:ident, $sytd2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            sytrd(uplo, n, a, lda, d, e, tau, work, $nm, $herm, $larfg, $sytd2)
        }

        /// The workspace length (`LWORK`) this routine performs best with:
        /// `max(1, n * nb)`.
        #[must_use]
        pub fn $size(uplo: Uplo, n: i32) -> i32 {
            1.max(n * ilaenv(1, $nm, &uplo.to_char().to_string(), n, -1, -1, -1))
        }
    };
}

sytrd_wrapper!(
    /// Real Single Precision implementation of `sytrd`
    ssytrd,
    ssytrd_work_size,
    f32,
    f32,
    "SSYTRD",
    false,
    slarfg,
    ssytd2
);
sytrd_wrapper!(
    /// Real Double Precision implementation of `sytrd`
    dsytrd,
    dsytrd_work_size,
    f64,
    f64,
    "DSYTRD",
    false,
    dlarfg,
    dsytd2
);
sytrd_wrapper!(
    /// Complex Single Precision implementation of `hetrd`
    chetrd,
    chetrd_work_size,
    num_core::complex::Complex<f32>,
    f32,
    "CHETRD",
    true,
    clarfg,
    chetd2
);
sytrd_wrapper!(
    /// Complex Double Precision implementation of `hetrd`
    zhetrd,
    zhetrd_work_size,
    num_core::complex::Complex<f64>,
    f64,
    "ZHETRD",
    true,
    zlarfg,
    zhetd2
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn sytrd<T: Scalar<Real = R> + Number, R: RealScalar>(
    uplo: Uplo,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    name: &str,
    herm: bool,
    larfg: Larfg<T>,
    sytd2: Sytd2<T, R>,
) -> Result<()> {
    let upper = uplo == Uplo::Upper;
    let opts = uplo.to_char().to_string();
    let lwork = work.get_data().len() as i32;
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, N)",
        ));
    }
    if lwork < 1 {
        return Err(LapackError::invalid_argument(
            8,
            "WORK must hold at least one element",
        ));
    }

    // Determine the block size.
    let mut nb = ilaenv(1, name, &opts, n, -1, -1, -1);
    let lwkopt = 1.max(n * nb);
    work.get_data_mut()[0] = T::from_real(R::from(f64::from(lwkopt)).expect("fits"));

    // Quick return if possible.
    if n == 0 {
        work.get_data_mut()[0] = T::one();
        return Ok(());
    }

    let mut nx = n;
    let mut ldwork = 1;
    if nb > 1 && nb < n {
        // Determine when to cross over from blocked to unblocked code (last
        // block is always handled by unblocked code).
        nx = nb.max(ilaenv(3, name, &opts, n, -1, -1, -1));
        if nx < n {
            // Determine if workspace is large enough for blocked code.
            ldwork = n;
            let iws = ldwork * nb;
            if lwork < iws {
                // Not enough workspace to use optimal NB: determine the
                // minimum value of NB, and reduce NB or force use of
                // unblocked code by setting NX = N.
                nb = (lwork / ldwork).max(1);
                let nbmin = ilaenv(2, name, &opts, n, -1, -1, -1);
                if nb < nbmin {
                    nx = n;
                }
            }
        } else {
            nx = n;
        }
    } else {
        nb = 1;
    }

    let (nu, ldau, ldw) = (n as usize, lda as usize, ldwork.max(1) as usize);
    let one = T::one();
    let neg_one = one.scale_real(-R::one());
    let idx = |i: usize, j: usize| (j - 1) * ldau + (i - 1);

    let kk;
    if upper {
        // Reduce the upper triangle of A. Columns 1:kk are handled by the
        // unblocked method.
        kk = n - ((n - nx + nb - 1) / nb) * nb;
        let mut i = n - nb + 1;
        while i > kk {
            // Reduce columns i:i+nb-1 to tridiagonal form and form the
            // matrix W which is needed to update the unreduced part of the
            // matrix.
            let (iu, nbu) = (i as usize, nb as usize);
            latrd(
                uplo,
                i + nb - 1,
                nb,
                a.get_data_mut(),
                0,
                lda,
                e.get_data_mut(),
                0,
                tau.get_data_mut(),
                0,
                work.get_data_mut(),
                0,
                ldwork,
                herm,
                larfg,
            )?;

            // Update the unreduced submatrix A(1:i-1,1:i-1), using an update
            // of the form: A := A - V*W**H - W*V**H.
            rank2k_same_blk(
                herm,
                uplo,
                iu - 1,
                nbu,
                neg_one,
                (a.get_data_mut(), idx(1, iu), idx(1, 1), ldau),
                (work.get_data(), 0, ldw),
                T::from_real(R::one()),
            )?;

            // Copy superdiagonal elements back into A, and diagonal elements
            // into D.
            let ed: Vec<R> = e.get_data().to_vec();
            let ad = a.get_data_mut();
            for j in iu..iu + nbu {
                ad[idx(j - 1, j)] = T::from_real(ed[j - 2]);
                d[j as i32] = ad[idx(j, j)].real_part();
            }
            i -= nb;
        }

        // Use unblocked code to reduce the last or only block.
        sytd2(uplo, kk, a, lda, d, e, tau)?;
    } else {
        // Reduce the lower triangle of A.
        let mut i = 1;
        while i <= n - nx {
            // Reduce columns i:i+nb-1 to tridiagonal form and form the
            // matrix W which is needed to update the unreduced part of the
            // matrix.
            let (iu, nbu) = (i as usize, nb as usize);
            latrd(
                uplo,
                n - i + 1,
                nb,
                a.get_data_mut(),
                idx(iu, iu),
                lda,
                e.get_data_mut(),
                iu - 1,
                tau.get_data_mut(),
                iu - 1,
                work.get_data_mut(),
                0,
                ldwork,
                herm,
                larfg,
            )?;

            // Update the unreduced submatrix A(i+nb:n,i+nb:n), using an
            // update of the form: A := A - V*W**H - W*V**H.
            rank2k_same_blk(
                herm,
                uplo,
                nu - iu - nbu + 1,
                nbu,
                neg_one,
                (
                    a.get_data_mut(),
                    idx(iu + nbu, iu),
                    idx(iu + nbu, iu + nbu),
                    ldau,
                ),
                (work.get_data(), nbu, ldw),
                T::from_real(R::one()),
            )?;

            // Copy subdiagonal elements back into A, and diagonal elements
            // into D.
            let ed: Vec<R> = e.get_data().to_vec();
            let ad = a.get_data_mut();
            for j in iu..iu + nbu {
                ad[idx(j + 1, j)] = T::from_real(ed[j - 1]);
                d[j as i32] = ad[idx(j, j)].real_part();
            }
            i += nb;
        }

        // Use unblocked code to reduce the last or only block.
        let iu = i as usize;
        let rest = n - i + 1;
        let (r, ldr) = (rest as usize, ldau);
        // Windows of A, D, E and TAU starting at index i, as compact arrays.
        let mut ablk = crate::helpers::blocks::block(a.get_data(), idx(iu, iu), ldr, r, r);
        let mut dblk = FortranArray::new(&d.get_data()[iu - 1..iu - 1 + r], &[r]);
        let mut e_buf = e.get_data()[iu - 1..iu - 1 + r.saturating_sub(1)].to_vec();
        e_buf.push(R::zero());
        let mut eblk = FortranArray::new(&e_buf, &[r]);
        let mut t_buf = tau.get_data()[iu - 1..iu - 1 + r.saturating_sub(1)].to_vec();
        t_buf.push(T::zero());
        let mut tblk = FortranArray::new(&t_buf, &[r]);
        sytd2(uplo, rest, &mut ablk, rest, &mut dblk, &mut eblk, &mut tblk)?;
        crate::helpers::blocks::put_block(a.get_data_mut(), idx(iu, iu), ldr, r, r, &ablk);
        d.get_data_mut()[iu - 1..iu - 1 + r].copy_from_slice(dblk.get_data());
        let ne = r.saturating_sub(1);
        e.get_data_mut()[iu - 1..iu - 1 + ne].copy_from_slice(&eblk.get_data()[..ne]);
        tau.get_data_mut()[iu - 1..iu - 1 + ne].copy_from_slice(&tblk.get_data()[..ne]);
    }

    work.get_data_mut()[0] = T::from_real(R::from(f64::from(lwkopt)).expect("fits"));
    Ok(())
}
