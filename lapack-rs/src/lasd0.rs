//! Computes the singular values and singular vectors of a real upper
//! bidiagonal `n`-by-`m` matrix with diagonal `d` and off-diagonal `e`, using
//! the divide and conquer method.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Using a divide and conquer approach, `lasd0` computes the singular value
//! decomposition (SVD) of a real upper bidiagonal `n`-by-`m` matrix `B` with
//! diagonal `d` and offdiagonal `e`, where `m = n + sqre`. The algorithm
//! computes orthogonal matrices `U` and `VT` such that `B = U * S * VT`. The
//! singular values `S` are overwritten on `d`. A related subroutine,
//! [`crate::lasda`], computes only the singular values, and optionally, the
//! singular vectors in compact form.
//!
//! # Arguments
//! - `n`: On entry, the row dimension of the upper bidiagonal matrix. This is
//!   also the dimension of the main diagonal array `d`.
//! - `sqre`: `0` if the matrix is square (`m = n`), `1` if it has an extra
//!   column (`m = n + 1`).
//! - `d`: On entry the diagonal entries of the bidiagonal matrix; on exit
//!   the `n` singular values (when `info = 0`).
//! - `e`: The off-diagonal entries (`m - 1` of them).
//! - `u`, `ldu`: `[out]` - the `n` by `n` left singular vector matrix.
//! - `vt`, `ldvt`: `[out]` - the `m` by `m` transposed right singular vector
//!   matrix.
//! - `smlsiz`: The maximum size of the subproblems at the bottom of the
//!   computation tree (at least 3).
//! - `iwork`: Integer workspace of dimension `8*n`.
//! - `work`: Real workspace of dimension `3*m**2 + 2*m`.
//!
//! # Returns
//! `Ok(0)`, or `Ok(info)` with `info > 0` when a singular value did not
//! converge (a numerical outcome).
//!
//! # Errors
//! Validates `n` (1), `sqre` (2), `ldu` (6), `ldvt` (8) and `smlsiz` (9); the
//! last three take precedence over the first two, as in the reference.
//!
//! # Note
//! The reference's calls on sub-blocks `U(NLF,NLF)`, `VT(NLF,NLF)`, `D(NLF)`
//! are done on copies of the blocks, written back afterwards.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::lasd1::{dlasd1, slasd1};
use crate::lasdq::{dlasdq, slasdq};
use crate::lasdt::{dlasdt, slasdt};
use crate::options::Uplo;

type LasdqFn<R> = fn(
    Uplo,
    i32,
    i32,
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
) -> Result<i32>;

type Lasd1Fn<R> = fn(
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
    &mut R,
    &mut R,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    &mut FortranArray<R>,
) -> Result<i32>;

type LasdtFn = fn(
    i32,
    &mut i32,
    &mut i32,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    i32,
);

struct Kit<R: RealScalar> {
    lasdq: LasdqFn<R>,
    lasd1: Lasd1Fn<R>,
    lasdt: LasdtFn,
}

macro_rules! lasd0_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lasdq:ident, $lasd1:ident, $lasdt:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            sqre: i32,
            d: &mut FortranArray<$r>,
            e: &mut FortranArray<$r>,
            u: &mut FortranArray<$r>,
            ldu: i32,
            vt: &mut FortranArray<$r>,
            ldvt: i32,
            smlsiz: i32,
            iwork: &mut FortranArray<i32>,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = Kit {
                lasdq: $lasdq,
                lasd1: $lasd1,
                lasdt: $lasdt,
            };
            lasd0(n, sqre, d, e, u, ldu, vt, ldvt, smlsiz, iwork, work, &kit)
        }
    };
}

lasd0_wrapper!(
    /// Real Single Precision implementation of `lasd0`
    slasd0,
    f32,
    slasdq,
    slasd1,
    slasdt
);
lasd0_wrapper!(
    /// Real Double Precision implementation of `lasd0`
    dlasd0,
    f64,
    dlasdq,
    dlasd1,
    dlasdt
);

/// Copy of `len` entries of `x` from 0-based `start` as a vector, clipped to
/// the end of `x` (the tail is zero).
fn vwin<T: Number>(x: &[T], start: usize, len: usize) -> FortranArray<T> {
    let end = (start + len).min(x.len());
    let mut v = x[start..end].to_vec();
    v.resize(len.max(1), T::zero());
    FortranArray::new(&v, &[len.max(1)])
}

/// Writes the first entries of `w` back into `x` from 0-based `start`.
fn put_vwin<T: Number>(x: &mut [T], start: usize, w: &FortranArray<T>) {
    let end = (start + w.get_data().len()).min(x.len());
    let n = end - start;
    x[start..end].copy_from_slice(&w.get_data()[..n]);
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn lasd0<R: RealScalar>(
    n: i32,
    sqre: i32,
    d: &mut FortranArray<R>,
    e: &mut FortranArray<R>,
    u: &mut FortranArray<R>,
    ldu: i32,
    vt: &mut FortranArray<R>,
    ldvt: i32,
    smlsiz: i32,
    iwork: &mut FortranArray<i32>,
    work: &mut FortranArray<R>,
    kit: &Kit<R>,
) -> Result<i32> {
    let m = n + sqre;
    if ldu < n {
        return Err(LapackError::invalid_argument(6, "LDU must be at least N"));
    }
    if ldvt < m {
        return Err(LapackError::invalid_argument(8, "LDVT must be at least M"));
    }
    if smlsiz < 3 {
        return Err(LapackError::invalid_argument(
            9,
            "SMLSIZ must be at least 3",
        ));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if !(0..=1).contains(&sqre) {
        return Err(LapackError::invalid_argument(2, "SQRE must be 0 or 1"));
    }

    let dummy = || FortranArray::new(&[R::zero()], &[1, 1]);
    let (ldu_u, ldvt_u) = (ldu as usize, ldvt as usize);
    let off = |r: i32, c: i32, ld: usize| (r - 1) as usize + (c - 1) as usize * ld;

    // If the input matrix is too small, call DLASDQ to find the SVD.
    if n <= smlsiz {
        return (kit.lasdq)(
            Uplo::Upper,
            sqre,
            n,
            m,
            n,
            0,
            d,
            e,
            vt,
            ldvt,
            u,
            ldu,
            &mut dummy(),
            1,
            work,
        );
    }

    // Set up the computation tree.
    let nu = n as usize;
    let inode = 0;
    let ndiml = inode + nu;
    let ndimr = ndiml + nu;
    let idxq = ndimr + nu; // 0-based offset; the reference's IDXQ is idxq + 1.
    let iwk = idxq + nu;
    let (mut nlvl, mut nd) = (0, 0);
    let mut inode_w = vwin(iwork.get_data(), inode, nu);
    let mut ndiml_w = vwin(iwork.get_data(), ndiml, nu);
    let mut ndimr_w = vwin(iwork.get_data(), ndimr, nu);
    (kit.lasdt)(
        n,
        &mut nlvl,
        &mut nd,
        &mut inode_w,
        &mut ndiml_w,
        &mut ndimr_w,
        smlsiz,
    );
    put_vwin(iwork.get_data_mut(), inode, &inode_w);
    put_vwin(iwork.get_data_mut(), ndiml, &ndiml_w);
    put_vwin(iwork.get_data_mut(), ndimr, &ndimr_w);

    // For the nodes on bottom level of the tree, solve their subproblems by
    // DLASDQ.
    let ndb1 = (nd + 1) / 2;
    let ncc = 0;
    // Solves one bottom-level subproblem of size `nsub` whose first row is
    // `first`, with `sqrei` extra column; returns the info of `lasdq`.
    let leaf = |first: i32,
                nsub: i32,
                sqrei: i32,
                d: &mut FortranArray<R>,
                e: &mut FortranArray<R>,
                u: &mut FortranArray<R>,
                vt: &mut FortranArray<R>,
                work: &mut FortranArray<R>|
     -> Result<i32> {
        let (nsu, np1) = (nsub as usize, (nsub + sqrei) as usize);
        let mut d_w = vwin(d.get_data(), (first - 1) as usize, nsu);
        let mut e_w = vwin(e.get_data(), (first - 1) as usize, nsu);
        let mut vt_w = block(vt.get_data(), off(first, first, ldvt_u), ldvt_u, np1, np1);
        let mut u_w = block(u.get_data(), off(first, first, ldu_u), ldu_u, nsu, nsu);
        let info = (kit.lasdq)(
            Uplo::Upper,
            sqrei,
            nsub,
            nsub + sqrei,
            nsub,
            ncc,
            &mut d_w,
            &mut e_w,
            &mut vt_w,
            (nsub + sqrei).max(1),
            &mut u_w,
            nsub.max(1),
            &mut dummy(),
            1,
            work,
        )?;
        put_vwin(d.get_data_mut(), (first - 1) as usize, &d_w);
        put_vwin(e.get_data_mut(), (first - 1) as usize, &e_w);
        put_block(
            vt.get_data_mut(),
            off(first, first, ldvt_u),
            ldvt_u,
            np1,
            np1,
            &vt_w,
        );
        put_block(
            u.get_data_mut(),
            off(first, first, ldu_u),
            ldu_u,
            nsu,
            nsu,
            &u_w,
        );
        Ok(info)
    };
    for i in ndb1..=nd {
        let i1 = i - 1;
        let ic: i32 = iwork[1 + inode as i32 + i1];
        let nl: i32 = iwork[1 + ndiml as i32 + i1];
        let nr: i32 = iwork[1 + ndimr as i32 + i1];
        let nlf = ic - nl;
        let nrf = ic + 1;
        let info = leaf(nlf, nl, 1, d, e, u, vt, work)?;
        if info != 0 {
            return Ok(info);
        }
        let itemp = idxq as i32 + nlf - 1;
        for j in 1..=nl {
            iwork[itemp + j] = j;
        }
        let sqrei = if i == nd { sqre } else { 1 };
        let info = leaf(nrf, nr, sqrei, d, e, u, vt, work)?;
        if info != 0 {
            return Ok(info);
        }
        let itemp = idxq as i32 + 1 + ic;
        for j in 1..=nr {
            iwork[itemp + j - 1] = j;
        }
    }

    // Now conquer each subproblem bottom-up.
    for lvl in (1..=nlvl).rev() {
        // Find the first node LF and last node LL on the current level LVL.
        let (lf, ll) = if lvl == 1 {
            (1, 1)
        } else {
            let lf = 1_i32 << (lvl - 1);
            (lf, 2 * lf - 1)
        };
        for i in lf..=ll {
            let im1 = i - 1;
            let ic: i32 = iwork[1 + inode as i32 + im1];
            let nl: i32 = iwork[1 + ndiml as i32 + im1];
            let nr: i32 = iwork[1 + ndimr as i32 + im1];
            let nlf = ic - nl;
            let sqrei = if sqre == 0 && i == ll { sqre } else { 1 };
            let idxqc = idxq + (nlf - 1) as usize;
            let mut alpha: R = d[ic];
            let mut beta: R = e[ic];
            let nloc = (nl + nr + 1) as usize;
            let mloc = nloc + sqrei as usize;
            let mut d_w = vwin(d.get_data(), (nlf - 1) as usize, nloc);
            let mut u_w = block(u.get_data(), off(nlf, nlf, ldu_u), ldu_u, nloc, nloc);
            let mut vt_w = block(vt.get_data(), off(nlf, nlf, ldvt_u), ldvt_u, mloc, mloc);
            let mut idxq_w = vwin(iwork.get_data(), idxqc, nloc);
            let mut iwk_w = vwin(iwork.get_data(), iwk, 4 * nloc);
            let info = (kit.lasd1)(
                nl,
                nr,
                sqrei,
                &mut d_w,
                &mut alpha,
                &mut beta,
                &mut u_w,
                nloc as i32,
                &mut vt_w,
                mloc as i32,
                &mut idxq_w,
                &mut iwk_w,
                work,
            )?;
            put_vwin(d.get_data_mut(), (nlf - 1) as usize, &d_w);
            put_block(
                u.get_data_mut(),
                off(nlf, nlf, ldu_u),
                ldu_u,
                nloc,
                nloc,
                &u_w,
            );
            put_block(
                vt.get_data_mut(),
                off(nlf, nlf, ldvt_u),
                ldvt_u,
                mloc,
                mloc,
                &vt_w,
            );
            put_vwin(iwork.get_data_mut(), idxqc, &idxq_w);
            put_vwin(iwork.get_data_mut(), iwk, &iwk_w);
            if info != 0 {
                return Ok(info);
            }
        }
    }
    Ok(0)
}
