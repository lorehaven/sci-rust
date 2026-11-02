//! Divide and conquer SVD of a real upper bidiagonal matrix, with the singular
//! vectors in compact form.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Using a divide and conquer approach, `lasda` computes the singular value
//! decomposition (SVD) of a real upper bidiagonal `n`-by-`m` matrix `B` with
//! diagonal `d` and offdiagonal `e`, where `m = n + sqre`. The algorithm
//! computes the singular values in the SVD `B = U * S * VT`. The orthogonal
//! matrices `U` and `VT` are optionally computed in compact form.
//!
//! A related subroutine, [`crate::lasd0`], computes the singular values and
//! the singular vectors in explicit form.
//!
//! # Arguments
//! - `icompq`: `0` computes singular values only; `1` also computes the
//!   singular vectors in compact form (the remaining output arguments).
//! - `smlsiz`: The maximum size of the subproblems at the bottom of the
//!   computation tree (at least 3).
//! - `n`: The row dimension of the upper bidiagonal matrix.
//! - `sqre`: `0` if the matrix is square (`m = n`), `1` if it has an extra
//!   column (`m = n + 1`).
//! - `d`: On entry the diagonal; on exit the `n` singular values.
//! - `e`: The off-diagonal entries (`m - 1` of them).
//! - `u`, `ldu`: `[out]` - the `n` by `smlsiz` blocks of the left singular
//!   vector matrices of the leaves (`icompq = 1`); `ldu >= n + sqre`.
//! - `vt`: `[out]` - the `m` by `smlsiz + 1` blocks of the right ones.
//! - `k`: `[out]` - for each node, the dimension of the non-deflated matrix.
//! - `difl`, `difr`, `z`, `poles`, `givptr`, `givcol`, `ldgcol`, `perm`,
//!   `givnum`, `c`, `s`: `[out]` - the factored singular vector information
//!   for each level of the tree, as described by [`crate::lasd6`].
//! - `work`: Real workspace of dimension at least `6*n + (smlsiz+1)**2`.
//! - `iwork`: Integer workspace of dimension `7*n`.
//!
//! # Returns
//! `Ok(0)`, or `Ok(info)` with `info > 0` if a singular value did not
//! converge (a numerical outcome).
//!
//! # Errors
//! Validates `icompq` (1), `smlsiz` (2), `n` (3), `sqre` (4), `ldu` (8) and
//! `ldgcol` (17).
//!
//! # Note
//! Every sub-array the reference passes to [`crate::lasdq`] and
//! [`crate::lasd6`] (`D(NLF)`, `U(NLF,1)`, `GIVCOL(NLF,LVL2)`, `WORK(VFI)`,
//! ...) is copied out and written back after the call.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lasd6::{Lasd6Out, dlasd6, slasd6};
use crate::lasdq::{dlasdq_m, slasdq_m};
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
    &mut MatMut<'_, R>,
    i32,
    &mut MatMut<'_, R>,
    i32,
    &mut MatMut<'_, R>,
    i32,
    &mut FortranArray<R>,
) -> Result<i32>;

type Lasd6Fn<R> = fn(
    i32,
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut R,
    &mut R,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    &mut FortranArray<i32>,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<R>,
    &mut FortranArray<i32>,
) -> Result<Lasd6Out<R>>;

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
    lasd6: Lasd6Fn<R>,
    lasdt: LasdtFn,
}

macro_rules! lasda_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lasdq:ident, $lasd6:ident, $lasdt:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(icompq: i32,
    smlsiz: i32,
    n: i32,
    sqre: i32,
    d: &mut impl AsMatMut<$r>,
    e: &mut impl AsMatMut<$r>,
    u: &mut impl AsMatMut<$r>,
    ldu: i32,
    vt: &mut impl AsMatMut<$r>,
    k: &mut impl AsMatMut<i32>,
    difl: &mut impl AsMatMut<$r>,
    difr: &mut impl AsMatMut<$r>,
    z: &mut impl AsMatMut<$r>,
    poles: &mut impl AsMatMut<$r>,
    givptr: &mut impl AsMatMut<i32>,
    givcol: &mut impl AsMatMut<i32>,
    ldgcol: i32,
    perm: &mut impl AsMatMut<i32>,
    givnum: &mut impl AsMatMut<$r>,
    c: &mut impl AsMatMut<$r>,
    s: &mut impl AsMatMut<$r>,
    work: &mut impl AsMatMut<$r>,
    iwork: &mut impl AsMatMut<i32>,
) -> Result<i32> {
    let d = &mut d.as_mat_mut();
    let e = &mut e.as_mat_mut();
    let u = &mut u.as_mat_mut();
    let vt = &mut vt.as_mat_mut();
    let k = &mut k.as_mat_mut();
    let difl = &mut difl.as_mat_mut();
    let difr = &mut difr.as_mat_mut();
    let z = &mut z.as_mat_mut();
    let poles = &mut poles.as_mat_mut();
    let givptr = &mut givptr.as_mat_mut();
    let givcol = &mut givcol.as_mat_mut();
    let perm = &mut perm.as_mat_mut();
    let givnum = &mut givnum.as_mat_mut();
    let c = &mut c.as_mat_mut();
    let s = &mut s.as_mat_mut();
    let work = &mut work.as_mat_mut();
    let iwork = &mut iwork.as_mat_mut();
            let kit = Kit {
                lasdq: $lasdq,
                lasd6: $lasd6,
                lasdt: $lasdt,
            };
            lasda(
                icompq, smlsiz, n, sqre, d, e, u, ldu, vt, k, difl, difr, z, poles, givptr, givcol,
                ldgcol, perm, givnum, c, s, work, iwork, &kit,
            )
        }
    };
}

lasda_wrapper!(
    /// Real Single Precision implementation of `lasda`
    slasda,
    f32,
    slasdq_m,
    slasd6,
    slasdt
);
lasda_wrapper!(
    /// Real Double Precision implementation of `lasda`
    dlasda,
    f64,
    dlasdq_m,
    dlasd6,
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

/// Writes the entries of `w` back into `x` from 0-based `start` (clipped).
fn put_vwin<T: Number>(x: &mut [T], start: usize, w: &FortranArray<T>) {
    let end = (start + w.get_data().len()).min(x.len());
    let n = end - start;
    x[start..end].copy_from_slice(&w.get_data()[..n]);
}

/// A `rows x cols` window at 0-based `off` with leading dimension `ld` as a
/// compact matrix; entries beyond the end of `x` read as zero.
fn win2<T: Number>(x: &[T], off: usize, ld: usize, rows: usize, cols: usize) -> FortranArray<T> {
    let (rows, cols) = (rows.max(1), cols.max(1));
    let mut v = vec![T::zero(); rows * cols];
    for j in 0..cols {
        for i in 0..rows {
            if let Some(&t) = x.get(off + i + j * ld) {
                v[i + j * rows] = t;
            }
        }
    }
    FortranArray::new(&v, &[rows, cols])
}

/// Writes a window made by [`win2`] back; entries beyond the end of `x` are
/// dropped.
fn put_win2<T: Number>(
    x: &mut [T],
    off: usize,
    ld: usize,
    rows: usize,
    cols: usize,
    w: &impl AsMat<T>,
) {
    let w = &w.as_mat();
    let (rows, cols) = (rows.max(1), cols.max(1));
    let src = w.get_data();
    for j in 0..cols {
        for i in 0..rows {
            if let Some(t) = x.get_mut(off + i + j * ld) {
                *t = src[i + j * rows];
            }
        }
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn lasda<R: RealScalar>(
    icompq: i32,
    smlsiz: i32,
    n: i32,
    sqre: i32,
    d: &mut MatMut<'_, R>,
    e: &mut MatMut<'_, R>,
    u: &mut MatMut<'_, R>,
    ldu: i32,
    vt: &mut MatMut<'_, R>,
    k: &mut MatMut<'_, i32>,
    difl: &mut MatMut<'_, R>,
    difr: &mut MatMut<'_, R>,
    z: &mut MatMut<'_, R>,
    poles: &mut MatMut<'_, R>,
    givptr: &mut MatMut<'_, i32>,
    givcol: &mut MatMut<'_, i32>,
    ldgcol: i32,
    perm: &mut MatMut<'_, i32>,
    givnum: &mut MatMut<'_, R>,
    c: &mut MatMut<'_, R>,
    s: &mut MatMut<'_, R>,
    work: &mut MatMut<'_, R>,
    iwork: &mut MatMut<'_, i32>,
    kit: &Kit<R>,
) -> Result<i32> {
    // Test the input parameters.
    if !(0..=1).contains(&icompq) {
        return Err(LapackError::invalid_argument(1, "ICOMPQ must be 0 or 1"));
    }
    if smlsiz < 3 {
        return Err(LapackError::invalid_argument(
            2,
            "SMLSIZ must be at least 3",
        ));
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(3, "N must be non-negative"));
    }
    if !(0..=1).contains(&sqre) {
        return Err(LapackError::invalid_argument(4, "SQRE must be 0 or 1"));
    }
    if ldu < n + sqre {
        return Err(LapackError::invalid_argument(
            8,
            "LDU must be at least N + SQRE",
        ));
    }
    if ldgcol < n {
        return Err(LapackError::invalid_argument(
            17,
            "LDGCOL must be at least N",
        ));
    }

    let (zero, one) = (R::zero(), R::one());
    let m = n + sqre;
    let dummy = || FortranArray::new(&[zero], &[1, 1]);

    // If the input matrix is too small, call DLASDQ to find the SVD.
    if n <= smlsiz {
        let (nu_, ncols) = (n.max(0) as usize, m.max(0) as usize);
        let mut d_s = vwin(d.get_data(), 0, nu_);
        let mut e_s = vwin(e.get_data(), 0, nu_);
        let mut w_s = vwin(work.get_data(), 0, (4 * nu_).max(1));
        let mut dm = dummy();
        let info = if icompq == 0 {
            (kit.lasdq)(
                Uplo::Upper,
                sqre,
                n,
                0,
                0,
                0,
                &mut d_s,
                &mut e_s,
                vt,
                ldu,
                u,
                ldu,
                &mut dm.as_mat_mut(),
                1,
                &mut w_s,
            )?
        } else {
            (kit.lasdq)(
                Uplo::Upper,
                sqre,
                n,
                m,
                n,
                0,
                &mut d_s,
                &mut e_s,
                vt,
                ldu,
                u,
                ldu,
                &mut dm.as_mat_mut(),
                1,
                &mut w_s,
            )?
        };
        let _ = ncols;
        put_vwin(d.get_data_mut(), 0, &d_s);
        put_vwin(e.get_data_mut(), 0, &e_s);
        put_vwin(work.get_data_mut(), 0, &w_s);
        return Ok(info);
    }

    // Book-keeping (0-based offsets into WORK and IWORK).
    let (nu, mu) = (n as usize, m as usize);
    let (ldu_u, ldg_u) = (ldu as usize, ldgcol as usize);
    let off = |r: i32, c: i32, ld: usize| (r - 1) as usize + (c - 1) as usize * ld;
    let inode = 0;
    let ndiml = inode + nu;
    let ndimr = ndiml + nu;
    let idxq = ndimr + nu;
    let iwk = idxq + nu;
    let smlszp = (smlsiz + 1) as usize;
    let vf = 0;
    let vl = vf + mu;
    let nwork1 = vl + mu;
    let nwork2 = nwork1 + smlszp * smlszp;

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
    for i in ndb1..=nd {
        // IC : center row of each node; NL : number of rows of left subproblem;
        // NR : number of rows of right subproblem; NLF: starting row of the
        // left subproblem; NRF: starting row of the right subproblem.
        let i1 = i - 1;
        let ic: i32 = iwork[1 + inode as i32 + i1];
        let nl: i32 = iwork[1 + ndiml as i32 + i1];
        let nr: i32 = iwork[1 + ndimr as i32 + i1];
        let nlf = ic - nl;
        let nrf = ic + 1;

        // The left (`first = nlf`, `sub = nl`, one extra column) and then the
        // right subproblem, which share the same steps.
        for side in 0..2 {
            let (first, nsub, sqrei) = if side == 0 {
                (nlf, nl, 1)
            } else {
                (nrf, nr, i32::from(!(i == nd && sqre == 0)))
            };
            let (nsu, np1) = (nsub as usize, (nsub + sqrei) as usize);
            let fo = (first - 1) as usize;
            let mut d_w = vwin(d.get_data(), fo, nsu);
            let mut e_w = vwin(e.get_data(), fo, nsu);
            // The index of this subproblem's `vf`/`vl` windows.
            let vfi = vf + fo;
            let vli = vl + fo;
            let info;
            if icompq == 0 {
                // Identity on the NP1 x NP1 block of WORK(NWORK1).
                let mut blk = win2(work.get_data(), nwork1, smlszp, np1, np1);
                for j in 1..=np1 as i32 {
                    for ii in 1..=np1 as i32 {
                        blk[(ii, j)] = if ii == j { one } else { zero };
                    }
                }
                let mut w2 = vwin(work.get_data(), nwork2, 4 * nsu);
                info = (kit.lasdq)(
                    Uplo::Upper,
                    sqrei,
                    nsub,
                    nsub + sqrei,
                    0,
                    0,
                    &mut d_w,
                    &mut e_w,
                    &mut blk.as_mat_mut(),
                    np1 as i32,
                    &mut dummy().as_mat_mut(),
                    1,
                    &mut dummy().as_mat_mut(),
                    1,
                    &mut w2,
                )?;
                put_win2(work.get_data_mut(), nwork1, smlszp, np1, np1, &blk);
                put_vwin(work.get_data_mut(), nwork2, &w2);
                // DCOPY( NP1, WORK( NWORK1 ), 1, WORK( VFI ), 1 ) and the
                // last column into WORK( VLI ).
                for j in 0..np1 {
                    let a: R = work.get_data()[nwork1 + j];
                    let b: R = work.get_data()[nwork1 + (np1 - 1) * smlszp + j];
                    work.get_data_mut()[vfi + j] = a;
                    work.get_data_mut()[vli + j] = b;
                }
            } else {
                // Identity on U( first, 1 ) (nsub x nsub) and VT( first, 1 )
                // (np1 x np1).
                let mut u_w = win2(u.get_data(), off(first, 1, ldu_u), ldu_u, nsu, nsu);
                let mut vt_w = win2(vt.get_data(), off(first, 1, ldu_u), ldu_u, np1, np1);
                for j in 1..=nsu as i32 {
                    for ii in 1..=nsu as i32 {
                        u_w[(ii, j)] = if ii == j { one } else { zero };
                    }
                }
                for j in 1..=np1 as i32 {
                    for ii in 1..=np1 as i32 {
                        vt_w[(ii, j)] = if ii == j { one } else { zero };
                    }
                }
                let mut w1 = vwin(work.get_data(), nwork1, 4 * nsu);
                info = (kit.lasdq)(
                    Uplo::Upper,
                    sqrei,
                    nsub,
                    nsub + sqrei,
                    nsub,
                    0,
                    &mut d_w,
                    &mut e_w,
                    &mut vt_w.as_mat_mut(),
                    np1 as i32,
                    &mut u_w.as_mat_mut(),
                    nsub.max(1),
                    &mut dummy().as_mat_mut(),
                    1,
                    &mut w1,
                )?;
                put_win2(
                    u.get_data_mut(),
                    off(first, 1, ldu_u),
                    ldu_u,
                    nsu,
                    nsu,
                    &u_w,
                );
                put_win2(
                    vt.get_data_mut(),
                    off(first, 1, ldu_u),
                    ldu_u,
                    np1,
                    np1,
                    &vt_w,
                );
                put_vwin(work.get_data_mut(), nwork1, &w1);
                // Copies of the first and last columns of VT( first, . ).
                for j in 0..np1 {
                    let a: R = vt.get_data()[off(first, 1, ldu_u) + j];
                    let b: R = vt.get_data()[off(first, (np1) as i32, ldu_u) + j];
                    work.get_data_mut()[vfi + j] = a;
                    work.get_data_mut()[vli + j] = b;
                }
            }
            put_vwin(d.get_data_mut(), fo, &d_w);
            put_vwin(e.get_data_mut(), fo, &e_w);
            if info != 0 {
                return Ok(info);
            }
            // IWORK( IDXQI+J ) = J, with IDXQI = IDXQ + NLF - 2 for the left
            // subproblem and IDXQ + IC - 1 (after adding NLP1) for the right.
            let base = idxq as i32 + first - 2 + 1;
            for j in 1..=nsub {
                iwork[base + j] = j;
            }
        }
    }

    // Now conquer each subproblem bottom-up.
    let mut j = 1_i32 << nlvl;
    for lvl in (1..=nlvl).rev() {
        let lvl2 = lvl * 2 - 1;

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
            let sqrei = if i == ll { sqre } else { 1 };
            let nloc = (nl + nr + 1) as usize;
            let mloc = nloc + sqrei as usize;
            let vfi = vf + (nlf - 1) as usize;
            let vli = vl + (nlf - 1) as usize;
            let idxqi = idxq + (nlf - 1) as usize;
            let mut alpha: R = d[ic];
            let mut beta: R = e[ic];

            let mut d_w = vwin(d.get_data(), (nlf - 1) as usize, nloc);
            let mut vf_w = vwin(work.get_data(), vfi, mloc);
            let mut vl_w = vwin(work.get_data(), vli, mloc);
            let mut idxq_w = vwin(iwork.get_data(), idxqi, nloc);
            let mut work_w = vwin(work.get_data(), nwork1, 4 * mloc + nloc);
            let mut iwk_w = vwin(iwork.get_data(), iwk, 3 * nloc);
            let jj = if icompq == 0 {
                1
            } else {
                j -= 1;
                j
            };
            // Origin of this node's windows in the 2-D output arrays.
            let (row, col1, col2) = if icompq == 0 {
                (1, 1, 1)
            } else {
                (nlf, lvl, lvl2)
            };
            let mut perm_w = vwin(perm.get_data(), off(row, col1, ldg_u), nloc);
            let mut givcol_w = win2(givcol.get_data(), off(row, col2, ldg_u), ldg_u, nloc, 2);
            let mut givnum_w = win2(givnum.get_data(), off(row, col2, ldu_u), ldu_u, nloc, 2);
            let mut poles_w = win2(poles.get_data(), off(row, col2, ldu_u), ldu_u, nloc, 2);
            let mut difl_w = vwin(difl.get_data(), off(row, col1, ldu_u), nloc);
            let mut difr_w = win2(difr.get_data(), off(row, col2, ldu_u), ldu_u, nloc, 2);
            let mut z_w = vwin(z.get_data(), off(row, col1, ldu_u), mloc);
            let out = (kit.lasd6)(
                icompq,
                nl,
                nr,
                sqrei,
                &mut d_w,
                &mut vf_w,
                &mut vl_w,
                &mut alpha,
                &mut beta,
                &mut idxq_w,
                &mut perm_w,
                &mut givcol_w,
                nloc as i32,
                &mut givnum_w,
                nloc as i32,
                &mut poles_w,
                &mut difl_w,
                &mut difr_w,
                &mut z_w,
                &mut work_w,
                &mut iwk_w,
            )?;
            put_vwin(d.get_data_mut(), (nlf - 1) as usize, &d_w);
            put_vwin(work.get_data_mut(), vfi, &vf_w);
            put_vwin(work.get_data_mut(), vli, &vl_w);
            put_vwin(iwork.get_data_mut(), idxqi, &idxq_w);
            put_vwin(work.get_data_mut(), nwork1, &work_w);
            put_vwin(iwork.get_data_mut(), iwk, &iwk_w);
            put_vwin(perm.get_data_mut(), off(row, col1, ldg_u), &perm_w);
            put_win2(
                givcol.get_data_mut(),
                off(row, col2, ldg_u),
                ldg_u,
                nloc,
                2,
                &givcol_w,
            );
            put_win2(
                givnum.get_data_mut(),
                off(row, col2, ldu_u),
                ldu_u,
                nloc,
                2,
                &givnum_w,
            );
            put_win2(
                poles.get_data_mut(),
                off(row, col2, ldu_u),
                ldu_u,
                nloc,
                2,
                &poles_w,
            );
            put_vwin(difl.get_data_mut(), off(row, col1, ldu_u), &difl_w);
            put_win2(
                difr.get_data_mut(),
                off(row, col2, ldu_u),
                ldu_u,
                nloc,
                2,
                &difr_w,
            );
            put_vwin(z.get_data_mut(), off(row, col1, ldu_u), &z_w);
            if icompq == 1 {
                givptr[jj] = out.givptr;
            }
            k[jj] = out.k;
            if out.cs_set {
                c[jj] = out.c;
                s[jj] = out.s;
            }
            if out.info != 0 {
                return Ok(out.info);
            }
        }
    }
    Ok(0)
}
