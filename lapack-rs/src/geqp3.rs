//! Computes a QR factorization with column pivoting of a general matrix using
//! BLAS level 3 (`sgeqp3`, `dgeqp3`, `cgeqp3`, `zgeqp3`).
//!
//! # Purpose
//! `geqp3` computes `A·P = Q·R` where `P` is chosen by the Businger-Golub
//! pivoting strategy on the (updated) column norms. Columns with
//! `jpvt(j) != 0` on entry are moved to the front and kept fixed; the rest
//! are free.
//!
//! # Arguments
//! - `m`, `n`, `a`, `lda`: The matrix, overwritten with `R` and the
//!   reflectors.
//! - `jpvt`: `[in,out]` `jpvt(j) != 0` fixes column `j` on entry; on exit
//!   column `j` of `A·P` was column `jpvt(j)` of `A`.
//! - `tau`: `[out]` the reflector scalar factors.
//! - `work`: Workspace. Its length plays the role of `LWORK`: at least
//!   `3n + 1` (real) or `n + 1` (complex); the optimal size is
//!   `geqp3_work_size`. On exit `work(1)` holds the workspace actually used.
//! - `rwork` (complex only): `2n` real workspace.
//!
//! # Errors
//! Validates `m` (1), `n` (2), `lda` (4) and the workspace (8; complex also
//! `rwork` at 9).

#![allow(
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::if_not_else,
    clippy::needless_range_loop,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]

use fortran_array::prelude::*;
use num_core::Float;
use num_core::complex::Complex;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block, vector};
use crate::helpers::jacobi::Ops;
use crate::helpers::qp3::{Qp3, laqp2, laqps};
use crate::ilaenv::ilaenv;

/// Optimal workspace length: real types `2n + (n + 1)·nb`, complex
/// `(n + 1)·nb` (with `nb` the `geqrf` block size).
#[must_use]
pub fn sgeqp3_work_size(m: i32, n: i32) -> i32 {
    work_size("SGEQRF", false, m, n)
}

/// See [`sgeqp3_work_size`].
#[must_use]
pub fn dgeqp3_work_size(m: i32, n: i32) -> i32 {
    work_size("DGEQRF", false, m, n)
}

/// See [`sgeqp3_work_size`].
#[must_use]
pub fn cgeqp3_work_size(m: i32, n: i32) -> i32 {
    work_size("CGEQRF", true, m, n)
}

/// See [`sgeqp3_work_size`].
#[must_use]
pub fn zgeqp3_work_size(m: i32, n: i32) -> i32 {
    work_size("ZGEQRF", true, m, n)
}

fn work_size(name: &str, complex: bool, m: i32, n: i32) -> i32 {
    if m.min(n) == 0 {
        return 1;
    }
    let nb = ilaenv(1, name, " ", m, n, -1, -1);
    if complex {
        (n + 1) * nb
    } else {
        2 * n + (n + 1) * nb
    }
}

/// `WORK(1)` that `xGEQRF` leaves behind after factoring (its `IWS`).
fn geqrf_iws(pfx: char, m: i32, n: i32) -> i32 {
    let k = m.min(n);
    if k == 0 {
        return 1;
    }
    let name = format!("{pfx}GEQRF");
    let nb = ilaenv(1, &name, " ", m, n, -1, -1);
    let mut iws = n;
    if nb > 1 && nb < k {
        let nx = 0.max(ilaenv(3, &name, " ", m, n, -1, -1));
        if nx < k {
            iws = n * nb;
        }
    }
    iws
}

fn geqp3<T: Qp3>(
    m: i32,
    n: i32,
    a: &mut FortranArray<T>,
    lda: i32,
    jpvt: &mut FortranArray<i32>,
    tau: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    mut rwork: Option<&mut FortranArray<T::Real>>,
) -> Result<()>
where
    T::Real: Ops,
{
    let lwork = work.get_data().len() as i32;
    let bad = |pos, reason| Err(LapackError::invalid_argument(pos, reason));
    if m < 0 {
        return bad(1, "M must be non-negative");
    } else if n < 0 {
        return bad(2, "N must be non-negative");
    } else if lda < 1.max(m) {
        return bad(4, "LDA must be at least max(1, M)");
    }
    let minmn = m.min(n);
    let (mut iws, lwkopt);
    if minmn == 0 {
        iws = 1;
        lwkopt = 1;
    } else {
        iws = if T::COMPLEX { n + 1 } else { 3 * n + 1 };
        let nb = ilaenv(1, &format!("{}GEQRF", T::PFX), " ", m, n, -1, -1);
        lwkopt = if T::COMPLEX {
            (n + 1) * nb
        } else {
            2 * n + (n + 1) * nb
        };
    }
    work.get_data_mut()[0] = T::from_int(lwkopt);
    if lwork < iws {
        return bad(8, "WORK is too short");
    }
    if T::COMPLEX && minmn > 0 && (rwork.as_ref().map_or(0, |r| r.get_data().len()) as i32) < 2 * n
    {
        return bad(9, "RWORK must hold 2N entries");
    }
    let (mu, nu, ldu) = (m as usize, n as usize, lda as usize);
    let tol3z = <T::Real as Ops>::eps().sqrt();

    // Move the initial columns up front.
    let mut nfxd = 1usize;
    {
        let ad = a.get_data_mut();
        let jp = jpvt.get_data_mut();
        for j in 1..=nu {
            if jp[j - 1] != 0 {
                if j != nfxd {
                    for r in 0..mu {
                        ad.swap((j - 1) * ldu + r, (nfxd - 1) * ldu + r);
                    }
                    jp[j - 1] = jp[nfxd - 1];
                    jp[nfxd - 1] = j as i32;
                } else {
                    jp[j - 1] = j as i32;
                }
                nfxd += 1;
            } else {
                jp[j - 1] = j as i32;
            }
        }
    }
    if minmn == 0 {
        return Ok(());
    }
    nfxd -= 1;
    if nfxd > 0 {
        let na = m.min(nfxd as i32);
        T::geqrf(m, na, a, lda, tau, work)?;
        iws = iws.max(geqrf_iws(T::PFX, m, na));
        if na < n {
            let nau = na as usize;
            let (vm, _) = (block(a.get_data(), 0, ldu, mu, nau), 0);
            let mut cm = block(a.get_data(), nau * ldu, ldu, mu, nu - nau);
            let tauv = tau.clone();
            T::ormqr_left_t(m, n - na, na, &vm, m.max(1), &tauv, &mut cm, m.max(1), work)?;
            put_block(a.get_data_mut(), nau * ldu, ldu, mu, nu - nau, &cm);
            let nw = (n - na).max(1);
            let nbo = 64.min(ilaenv(
                1,
                T::ORMQR,
                if T::COMPLEX { "LC" } else { "LT" },
                m,
                n - na,
                na,
                -1,
            ));
            iws = iws.max(nw * nbo + 65 * nbo);
        }
    }
    if (nfxd as i32) < minmn {
        let nfx = nfxd as i32;
        let sm = m - nfx;
        let sn = n - nfx;
        let sminmn = minmn - nfx;
        let pfx = T::PFX;
        let qr = format!("{pfx}GEQRF");
        let mut nb = ilaenv(1, &qr, " ", sm, sn, -1, -1);
        let mut nbmin = 2;
        let mut nx = 0;
        if nb > 1 && nb < sminmn {
            nx = 0.max(ilaenv(3, &qr, " ", sm, sn, -1, -1));
            if nx < sminmn {
                let minws = if T::COMPLEX {
                    (sn + 1) * nb
                } else {
                    2 * n + (sn + 1) * nb
                };
                iws = iws.max(minws);
                if lwork < minws {
                    nb = if T::COMPLEX {
                        lwork / (sn + 1)
                    } else {
                        (lwork - 2 * n) / (sn + 1)
                    };
                    nbmin = 2.max(ilaenv(2, &qr, " ", sm, sn, -1, -1));
                }
            }
        }
        // Partial and exact column norms (real: WORK(1:2N); complex: RWORK).
        let mut vn: Vec<T::Real> = if T::COMPLEX {
            rwork.as_ref().unwrap().get_data()[..2 * nu].to_vec()
        } else {
            T::load_real(&work.get_data()[..2 * nu])
        };
        {
            let ad = a.get_data();
            for j in (nfxd + 1)..=nu {
                let col = &ad[(j - 1) * ldu + nfxd..(j - 1) * ldu + nfxd + sm as usize];
                vn[j - 1] = T::nrm2(col);
                vn[nu + j - 1] = vn[j - 1];
            }
        }
        // Scratch/aux region: real WORK(2N+1:), complex WORK(1:).
        let aux_off = if T::COMPLEX { 0 } else { 2 * nu };
        let mut aux: Vec<T> = work.get_data()[aux_off..].to_vec();
        let (mut vn1, mut vn2): (Vec<T::Real>, Vec<T::Real>) = {
            let (x, y) = vn.split_at(nu);
            (x.to_vec(), y.to_vec())
        };
        let mut j: i32;
        if nb >= nbmin && nb < sminmn && nx < sminmn {
            j = nfx + 1;
            let topbmn = minmn - nx;
            while j <= topbmn {
                let jb = nb.min(topbmn - j + 1);
                let ju = j as usize;
                let (auxv, f) = aux.split_at_mut(jb as usize);
                let fjb = laqps(
                    m,
                    n - j + 1,
                    j - 1,
                    jb,
                    &mut a.get_data_mut()[(ju - 1) * ldu..],
                    lda,
                    &mut jpvt.get_data_mut()[ju - 1..],
                    &mut tau.get_data_mut()[ju - 1..],
                    &mut vn1[ju - 1..],
                    &mut vn2[ju - 1..],
                    auxv,
                    f,
                    n - j + 1,
                    tol3z,
                );
                j += fjb;
            }
        } else {
            j = nfx + 1;
        }
        if j <= minmn {
            let ju = j as usize;
            laqp2(
                m,
                n - j + 1,
                j - 1,
                &mut a.get_data_mut()[(ju - 1) * ldu..],
                lda,
                &mut jpvt.get_data_mut()[ju - 1..],
                &mut tau.get_data_mut()[ju - 1..],
                &mut vn1[ju - 1..],
                &mut vn2[ju - 1..],
                &mut aux,
                tol3z,
            );
        }
        // Write the workspace back.
        vn[..nu].copy_from_slice(&vn1);
        vn[nu..].copy_from_slice(&vn2);
        if T::COMPLEX {
            rwork.as_mut().unwrap().get_data_mut()[..2 * nu].copy_from_slice(&vn);
        } else {
            T::store_real(&mut work.get_data_mut()[..2 * nu], &vn);
        }
        work.get_data_mut()[aux_off..].copy_from_slice(&aux);
    }
    work.get_data_mut()[0] = T::from_int(if T::COMPLEX { lwkopt } else { iws });
    let _ = vector::<T>;
    Ok(())
}

macro_rules! geqp3_real_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty) => {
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
            jpvt: &mut FortranArray<i32>,
            tau: &mut FortranArray<$t>,
            work: &mut FortranArray<$t>,
        ) -> Result<()> {
            geqp3(m, n, a, lda, jpvt, tau, work, None)
        }
    };
}

macro_rules! geqp3_complex_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            m: i32,
            n: i32,
            a: &mut FortranArray<Complex<$r>>,
            lda: i32,
            jpvt: &mut FortranArray<i32>,
            tau: &mut FortranArray<Complex<$r>>,
            work: &mut FortranArray<Complex<$r>>,
            rwork: &mut FortranArray<$r>,
        ) -> Result<()> {
            geqp3(m, n, a, lda, jpvt, tau, work, Some(rwork))
        }
    };
}

geqp3_real_wrapper!(
    /// Real Single Precision implementation of geqp3
    sgeqp3,
    f32
);
geqp3_real_wrapper!(
    /// Real Double Precision implementation of geqp3
    dgeqp3,
    f64
);
geqp3_complex_wrapper!(
    /// Complex Single Precision implementation of geqp3
    cgeqp3,
    f32
);
geqp3_complex_wrapper!(
    /// Complex Double Precision implementation of geqp3
    zgeqp3,
    f64
);
