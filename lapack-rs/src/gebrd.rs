//! Reduces a general matrix to bidiagonal form, blocked.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `gebrd` reduces a general `m` by `n` matrix `A` to upper or lower
//! bidiagonal form `B` by an orthogonal (unitary) transformation:
//! `Qᴴ * A * P = B`. If `m >= n`, `B` is upper bidiagonal; if `m < n`, lower
//! bidiagonal. It is the blocked version of [`crate::gebd2`]: panels of `nb`
//! rows and columns are reduced by [`crate::labrd`], then the trailing
//! submatrix is updated with two matrix products, and the last block is
//! finished by `gebd2`.
//!
//! # Arguments
//! As [`crate::gebd2`] (`a`, `d`, `e`, `tauq`, `taup` have the same meaning
//! and layout), plus:
//! - `work`: Scratch. At least `max(m, n)` long; `(m + n) * nb` (see
//!   [`dgebrd_work_size`] and friends) lets the blocked code use the
//!   preferred block size, and a shorter buffer is accommodated by reducing
//!   `nb` exactly as the reference's `LWORK` logic does.
//!
//! # Errors
//! Validates `m` (1), `n` (2) and `lda` (4); the reference's `LWORK < max(m,
//! n)` check (10) is reported as an error on `work` (argument 9).
//!
//! # Note
//! The two trailing updates, `A := A - A_panel * Y₂ᴴ` and
//! `A := A - X₂ * A_top`, are the reference's `GEMM` calls on sub-blocks of
//! `A` and of `work`; they are written out with the reference `GEMM` loop
//! order since this crate's `gemm` takes whole arrays rather than offsets.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::gebd2::{Larf1f, Larfg, gebd2};
use crate::helpers::set_work1;
use crate::ilaenv::ilaenv;
use crate::labrd::labrd;
use crate::larf1f::{clarf1f, dlarf1f, slarf1f, zlarf1f};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};

macro_rules! gebrd_wrapper {
    ($(#[$doc:meta])* $name:ident, $size:ident, $t:ty, $r:ty, $nm:literal, $larfg:ident, $larf1f:ident, $beta:expr) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32,
            n: i32,
            a: &mut FortranArray<$t>,
            lda: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            tauq: &mut FortranArray<$t>,
            taup: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            gebrd(m, n, a, lda, d, e, tauq, taup, work, $nm, $larfg, $larf1f, $beta)
        }

        /// The workspace length this routine performs best with,
        /// `(m + n) * nb` (`1` for an empty matrix).
        #[must_use]
        pub fn $size(m: i32, n: i32) -> i32 {
            work_size(m, n, $nm)
        }
    };
}

gebrd_wrapper!(
    /// Real Single Precision implementation of `gebrd`
    sgebrd,
    sgebrd_work_size,
    f32,
    f32,
    "SGEBRD",
    slarfg,
    slarf1f,
    true
);
gebrd_wrapper!(
    /// Real Double Precision implementation of `gebrd`
    dgebrd,
    dgebrd_work_size,
    f64,
    f64,
    "DGEBRD",
    dlarfg,
    dlarf1f,
    true
);
gebrd_wrapper!(
    /// Complex Single Precision implementation of `gebrd`
    cgebrd,
    cgebrd_work_size,
    num_core::complex::Complex<f32>,
    f32,
    "CGEBRD",
    clarfg,
    clarf1f,
    false
);
gebrd_wrapper!(
    /// Complex Double Precision implementation of `gebrd`
    zgebrd,
    zgebrd_work_size,
    num_core::complex::Complex<f64>,
    f64,
    "ZGEBRD",
    zlarfg,
    zlarf1f,
    false
);

fn work_size(m: i32, n: i32, name: &str) -> i32 {
    if m.min(n) == 0 {
        1
    } else {
        (m + n) * 1.max(ilaenv(1, name, " ", m, n, -1, -1))
    }
}

/// Reference `GEMM('N', 'T'/'C', ...)` with `beta = 1`:
/// `C(0..m, 0..n) += alpha * A(0..m, 0..k) * op(B)(0..k, 0..n)` where
/// `op(B)(l, j) = conj(B(j, l))`.
fn gemm_nt<T: Scalar + Number>(
    (m, n, k): (usize, usize, usize),
    alpha: T,
    (a, aoff, lda): (&[T], usize, usize),
    (b, boff, ldb): (&[T], usize, usize),
    (c, coff, ldc): (&mut [T], usize, usize),
) {
    for j in 0..n {
        for l in 0..k {
            let temp = alpha * b[boff + l * ldb + j].conjugate();
            for i in 0..m {
                c[coff + j * ldc + i] += temp * a[aoff + l * lda + i];
            }
        }
    }
}

/// Reference `GEMM('N', 'N', ...)` with `beta = 1`.
fn gemm_nn<T: Number>(
    (m, n, k): (usize, usize, usize),
    alpha: T,
    (a, aoff, lda): (&[T], usize, usize),
    (b, boff, ldb): (&[T], usize, usize),
    (c, coff, ldc): (&mut [T], usize, usize),
) {
    for j in 0..n {
        for l in 0..k {
            let temp = alpha * b[boff + j * ldb + l];
            for i in 0..m {
                c[coff + j * ldc + i] += temp * a[aoff + l * lda + i];
            }
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn gebrd<T: Scalar<Real = R> + Number, R: RealScalar>(
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    tauq: &mut FortranArray<T>,
    taup: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    name: &str,
    larfg: Larfg<T>,
    larf1f: Larf1f<T>,
    store_beta: bool,
) -> Result<()> {
    if m < 0 {
        return Err(LapackError::invalid_argument(1, "M must be non-negative"));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if lda < 1.max(m) {
        return Err(LapackError::invalid_argument(
            4,
            "LDA must be at least max(1, M)",
        ));
    }
    let minmn = m.min(n);
    if minmn == 0 {
        set_work1(work, 1);
        return Ok(());
    }
    let lwork = work.get_data().len() as i32;
    if lwork < m.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "WORK must hold at least max(M, N) elements",
        ));
    }

    let mut nb = 1.max(ilaenv(1, name, " ", m, n, -1, -1));
    let lwkopt = (m + n) * nb;
    let ldwrkx = m;
    let ldwrky = n;
    let mut ws = m.max(n);
    let nx = if nb > 1 && nb < minmn {
        // Set the crossover point NX.
        let mut nxv = nb.max(ilaenv(3, name, " ", m, n, -1, -1));
        // Determine when to switch from blocked to unblocked code.
        if nxv < minmn {
            ws = lwkopt;
            if lwork < ws {
                // Not enough work space for the optimal NB, consider using a
                // smaller block size.
                let nbmin = ilaenv(2, name, " ", m, n, -1, -1);
                if lwork >= (m + n) * nbmin {
                    nb = lwork / (m + n);
                } else {
                    nb = 1;
                    nxv = minmn;
                }
            }
        }
        nxv
    } else {
        minmn
    };

    let (mu, nu, ldau) = (m as usize, n as usize, lda as usize);
    let (ldx, ldy) = (ldwrkx as usize, ldwrky as usize);
    let nbu = nb as usize;
    let a_data = a.get_data_mut();
    let w = work.get_data_mut();
    let one = T::one();
    let mone = T::zero() - one;
    let idx = |i: usize, j: usize| (j - 1) * ldau + (i - 1);

    let mut i = 1usize;
    while (i as i32) <= minmn - nx {
        // Reduce rows and columns i:i+nb-1 to bidiagonal form and return the
        // matrices X and Y which are needed to update the unreduced part of
        // the matrix.
        {
            let (xw, yw) = w.split_at_mut(ldx * nbu);
            labrd(
                m - i as i32 + 1,
                n - i as i32 + 1,
                nb,
                a_data,
                idx(i, i),
                lda,
                &mut d.get_data_mut()[i - 1..],
                &mut e.get_data_mut()[i - 1..],
                &mut tauq.get_data_mut()[i - 1..],
                &mut taup.get_data_mut()[i - 1..],
                xw,
                0,
                ldwrkx,
                yw,
                0,
                ldwrky,
                larfg,
                store_beta,
            )?;
        }

        // Update the trailing submatrix A(i+nb:m, i+nb:n), using an update
        // of the form A := A - V*Y**H - X*U**H.
        let (rows, cols) = (mu - i - nbu + 1, nu - i - nbu + 1);
        {
            // A(i+nb:m, i+nb:n) -= A(i+nb:m, i:i+nb-1) * Y(nb+1:, 1:nb)**H.
            let panel: Vec<T> = {
                let mut v = Vec::with_capacity(rows * nbu);
                for l in 0..nbu {
                    for r in 0..rows {
                        v.push(a_data[idx(i + nbu + r, i + l)]);
                    }
                }
                v
            };
            let (_, yw) = w.split_at(ldx * nbu);
            gemm_nt(
                (rows, cols, nbu),
                mone,
                (&panel, 0, rows),
                (yw, nbu, ldy),
                (a_data, idx(i + nbu, i + nbu), ldau),
            );
            // A(i+nb:m, i+nb:n) -= X(nb+1:, 1:nb) * A(i:i+nb-1, i+nb:n).
            let top: Vec<T> = {
                let mut v = Vec::with_capacity(nbu * cols);
                for c in 0..cols {
                    for r in 0..nbu {
                        v.push(a_data[idx(i + r, i + nbu + c)]);
                    }
                }
                v
            };
            gemm_nn(
                (rows, cols, nbu),
                mone,
                (w, nbu, ldx),
                (&top, 0, nbu),
                (a_data, idx(i + nbu, i + nbu), ldau),
            );
        }

        // Copy diagonal and off-diagonal elements of B back into A.
        let dd = d.get_data();
        let ee = e.get_data();
        if m >= n {
            for j in i..i + nbu {
                a_data[idx(j, j)] = T::from_real(dd[j - 1]);
                a_data[idx(j, j + 1)] = T::from_real(ee[j - 1]);
            }
        } else {
            for j in i..i + nbu {
                a_data[idx(j, j)] = T::from_real(dd[j - 1]);
                a_data[idx(j + 1, j)] = T::from_real(ee[j - 1]);
            }
        }
        i += nbu;
    }

    // Use unblocked code to reduce the remainder of the matrix. The
    // sub-block A(i:m, i:n) is copied out and back since gebd2 takes a whole
    // array.
    let (mr, nr) = (mu - i + 1, nu - i + 1);
    let mut blk = Vec::with_capacity(mr * nr);
    for j in 0..nr {
        for r in 0..mr {
            blk.push(a_data[idx(i + r, i + j)]);
        }
    }
    let mut ablk = FortranArray::new(&blk, &[mr, nr]);
    let k = mr.min(nr);
    let ne = k.saturating_sub(1);
    let mut dblk = FortranArray::new(&d.get_data()[i - 1..i - 1 + k], &[k]);
    // gebd2 wants room for E(k) only nominally; pad so the shape is valid.
    let mut e_buf = e.get_data()[i - 1..i - 1 + ne].to_vec();
    e_buf.push(R::zero());
    let mut eblk = FortranArray::new(&e_buf, &[ne + 1]);
    let mut qblk = FortranArray::new(&tauq.get_data()[i - 1..i - 1 + k], &[k]);
    let mut pblk = FortranArray::new(&taup.get_data()[i - 1..i - 1 + k], &[k]);
    gebd2(
        mr as i32, nr as i32, &mut ablk, mr as i32, &mut dblk, &mut eblk, &mut qblk, &mut pblk,
        work, larfg, larf1f,
    )?;
    let out = ablk.get_data();
    for j in 0..nr {
        for r in 0..mr {
            a_data[idx(i + r, i + j)] = out[j * mr + r];
        }
    }
    d.get_data_mut()[i - 1..i - 1 + k].copy_from_slice(dblk.get_data());
    e.get_data_mut()[i - 1..i - 1 + ne].copy_from_slice(&eblk.get_data()[..ne]);
    tauq.get_data_mut()[i - 1..i - 1 + k].copy_from_slice(qblk.get_data());
    taup.get_data_mut()[i - 1..i - 1 + k].copy_from_slice(pblk.get_data());
    set_work1(work, ws);
    Ok(())
}
