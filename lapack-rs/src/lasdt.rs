//! Builds the binary tree of subproblems for the bidiagonal
//! divide-and-conquer SVD solver.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasdt` lays out the divide-and-conquer recursion for an `n`-by-`n`
//! bidiagonal matrix as a binary tree: each node covers a contiguous range
//! of the diagonal, split as evenly as possible until no leaf exceeds
//! `msub` rows. Used by `sbdsdc` (not yet implemented in this crate) to
//! know, level by level, which subproblem to solve next.
//!
//! # Arguments
//! - `n`: The number of diagonal elements of the bidiagonal matrix.
//! - `lvl`: On exit, the number of levels in the computation tree.
//! - `nd`: On exit, the number of nodes in the tree.
//! - `inode`: On exit, `inode[i]` is the center of subproblem `i`
//!   (length `n`, though only the first `nd` entries are meaningful).
//! - `ndiml`: On exit, `ndiml[i]` is the row dimension of node `i`'s left
//!   child.
//! - `ndimr`: On exit, `ndimr[i]` is the row dimension of node `i`'s right
//!   child.
//! - `msub`: The maximum row dimension a leaf subproblem may have.
//!
//! # Note
//! Every array here is `INTEGER`; the only floating point value in the
//! whole routine is the single `log2` used to size `lvl`, which is why
//! this is the one place `slasdt`/`dlasdt` genuinely differ (the tree
//! itself is built by identical integer arithmetic in both). All array
//! indexing below is 1-based, exactly matching the reference (this
//! crate's [`fortran_array::FortranArray`] indexes the same way LAPACK's
//! own source does), so no index translation was needed anywhere in this
//! port. This function is part of the LAPACK library.

use fortran_array::prelude::*;

/// The number of tree levels: `int(log2(max(1,n) / (msub+1))) + 1`, in the
/// precision `slasdt`/`dlasdt` each use.
fn tree_level<T: num_core::traits::Float>(n: i32, msub: i32) -> i32 {
    let maxn = n.max(1);
    let two = T::one() + T::one();
    let temp =
        (T::from(maxn).unwrap_or_else(T::zero) / T::from(msub + 1).unwrap_or_else(T::one)).log(two);
    temp.trunc().to_i32().unwrap_or(0) + 1
}

/// Real Single Precision implementation of `lasdt`
#[allow(clippy::too_many_arguments)]
pub fn slasdt(
    n: i32,
    lvl: &mut i32,
    nd: &mut i32,
    inode: &mut FortranArray<i32>,
    ndiml: &mut FortranArray<i32>,
    ndimr: &mut FortranArray<i32>,
    msub: i32,
) {
    *lvl = tree_level::<f32>(n, msub);
    build_tree(n, *lvl, nd, inode, ndiml, ndimr);
}

/// Real Double Precision implementation of `lasdt`
#[allow(clippy::too_many_arguments)]
pub fn dlasdt(
    n: i32,
    lvl: &mut i32,
    nd: &mut i32,
    inode: &mut FortranArray<i32>,
    ndiml: &mut FortranArray<i32>,
    ndimr: &mut FortranArray<i32>,
    msub: i32,
) {
    *lvl = tree_level::<f64>(n, msub);
    build_tree(n, *lvl, nd, inode, ndiml, ndimr);
}

fn build_tree(
    n: i32,
    lvl: i32,
    nd: &mut i32,
    inode: &mut FortranArray<i32>,
    ndiml: &mut FortranArray<i32>,
    ndimr: &mut FortranArray<i32>,
) {
    let i = n / 2;
    inode[1] = i + 1;
    ndiml[1] = i;
    ndimr[1] = n - i - 1;

    let mut il = 0;
    let mut ir = 1;
    let mut llst = 1;
    for _nlvl in 1..lvl {
        // Constructing the tree at (nlvl+1)-st level: llst*2 new nodes.
        for i in 0..llst {
            il += 2;
            ir += 2;
            let ncrnt = llst + i;
            ndiml[il] = ndiml[ncrnt] / 2;
            ndimr[il] = ndiml[ncrnt] - ndiml[il] - 1;
            inode[il] = inode[ncrnt] - ndimr[il] - 1;
            ndiml[ir] = ndimr[ncrnt] / 2;
            ndimr[ir] = ndimr[ncrnt] - ndiml[ir] - 1;
            inode[ir] = inode[ncrnt] + ndiml[ir] + 1;
        }
        llst *= 2;
    }
    *nd = llst * 2 - 1;
}
