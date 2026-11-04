//! `scipy.linalg.matrix_balance` and `scipy.linalg.ldl`.

use fortran_array::prelude::*;
use lapack_rs::options::{BalanceJob, Uplo};
use num_rs::ndarray::NdArray;

use super::glue::{
    dim, finite, from_fortran, from_lapack, ints, square, to_fortran, value_error, work,
};
use crate::Result;

/// What `matrix_balance` returns with `separate`: the scaling and the permutation.
#[derive(Clone, Debug, PartialEq)]
pub struct Balance {
    /// The balanced matrix.
    pub b: NdArray<f64>,
    /// The scaling factors (one for the rows and columns between the permuted ends, else one).
    pub scaling: Vec<f64>,
    /// The permutation.
    pub perm: Vec<usize>,
}

/// `scipy.linalg.matrix_balance(A, permute, scale, separate=True)`: the balanced matrix, the scaling factors and the permutation.
///
/// # Errors
/// `ValueError` for a matrix that is not square, or has infinities or NaNs.
pub fn matrix_balance_separate(a: &NdArray<f64>, permute: bool, scale: bool) -> Result<Balance> {
    let n =
        square(a).map_err(|_| value_error("The data matrix for balancing should be square."))?;
    finite(a)?;
    if n == 0 {
        return Ok(Balance {
            b: a.copy(),
            scaling: Vec::new(),
            perm: Vec::new(),
        });
    }
    let job = match (permute, scale) {
        (true, true) => BalanceJob::Both,
        (true, false) => BalanceJob::Permute,
        (false, true) => BalanceJob::Scale,
        (false, false) => BalanceJob::None,
    };
    let mut fa = to_fortran(a)?;
    let mut ps = work(n);
    let (ilo, ihi) = lapack_rs::gebal::dgebal(job, dim(n), &mut fa, dim(n), &mut ps)
        .map_err(|e| from_lapack(&e))?;
    let (lo, hi) = (
        usize::try_from(ilo - 1).unwrap_or(0),
        usize::try_from(ihi - 1).unwrap_or(0),
    );
    let psd = ps.get_data()[..n].to_vec();
    let mut scaling = vec![1.0; n];
    scaling[lo..=hi].copy_from_slice(&psd[lo..=hi]);
    let ps_idx: Vec<usize> = psd
        .iter()
        .map(|&p| (p as usize).saturating_sub(1))
        .collect();
    let mut perm: Vec<usize> = (0..n).collect();
    if hi + 1 < n {
        for (k, &x) in ps_idx[hi + 1..].iter().rev().enumerate() {
            let ind = k + 1;
            if n - ind != x {
                perm.swap(x, n - ind);
            }
        }
    }
    if lo > 0 {
        for (ind, &x) in ps_idx[..lo].iter().enumerate() {
            if ind != x {
                perm.swap(x, ind);
            }
        }
    }
    Ok(Balance {
        b: from_fortran(&fa, n, n, n)?,
        scaling,
        perm,
    })
}

/// `scipy.linalg.matrix_balance(A, permute, scale)`: the balanced matrix `B` and the similarity transformation `T` with
/// `B = T^-1 A T`.
///
/// # Errors
/// As [`matrix_balance_separate`].
pub fn matrix_balance(
    a: &NdArray<f64>,
    permute: bool,
    scale: bool,
) -> Result<(NdArray<f64>, NdArray<f64>)> {
    let r = matrix_balance_separate(a, permute, scale)?;
    let n = r.perm.len();
    let mut iperm = vec![0; n];
    for (i, &p) in r.perm.iter().enumerate() {
        iperm[p] = i;
    }
    // np.diag(scaling)[iperm, :]
    let mut t = vec![0.0; n * n];
    for (row, &src) in iperm.iter().enumerate() {
        t[row * n + src] = r.scaling[src];
    }
    Ok((r.b, NdArray::from_vec(t, &[n, n])?))
}

/// What `ldl` returns: the (permuted) triangular factor, the block diagonal and the permutation.
#[derive(Clone, Debug, PartialEq)]
pub struct Ldl {
    /// The triangular factor, with the permutation applied to its rows (`lu[perm]` is triangular).
    pub lu: NdArray<f64>,
    /// The block diagonal matrix (blocks of order 1 and 2).
    pub d: NdArray<f64>,
    /// The permutation.
    pub perm: Vec<usize>,
}

/// `scipy.linalg.ldl(A, lower)`: `A = lu d lu^T` for a real symmetric matrix, by Bunch-Kaufman pivoting (`sytrf`).
///
/// # Errors
/// `ValueError` for a matrix that is not square, or has infinities or NaNs.
pub fn ldl(a: &NdArray<f64>, lower: bool) -> Result<Ldl> {
    let n = square(a).map_err(|_| value_error("The input array \"a\" should be square."))?;
    finite(a)?;
    if n == 0 {
        return Ok(Ldl {
            lu: a.copy(),
            d: a.copy(),
            perm: Vec::new(),
        });
    }
    let mut fa = to_fortran(a)?;
    let mut piv = ints(n);
    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };
    let mut w = work(lapack_rs::sytrf::dsytrf_work_size(uplo, dim(n)));
    lapack_rs::sytrf::dsytrf(uplo, dim(n), &mut fa, dim(n), &mut piv, &mut w)
        .map_err(|e| from_lapack(&e))?;
    let ldu = from_fortran(&fa, n, n, n)?.to_vec();
    let ipiv: Vec<i64> = piv.get_data()[..n].iter().map(|&p| i64::from(p)).collect();
    // _ldl_sanitize_ipiv
    let mut swap: Vec<usize> = (0..n).collect();
    let mut pivots = vec![0_u8; n];
    let bad = || {
        value_error(
            "While parsing the permutation array in \"scipy.linalg.ldl\", invalid entries found. The array syntax is invalid.",
        )
    };
    let order: Vec<usize> = if lower {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };
    let mut skip = false;
    for &ind in &order {
        if skip {
            skip = false;
            continue;
        }
        let cur = ipiv[ind];
        let next = if lower {
            ind.checked_add(1).filter(|&i| i < n)
        } else {
            ind.checked_sub(1)
        };
        if cur > 0 {
            if cur != i64::try_from(ind).unwrap_or(0) + 1 {
                swap[ind] = swap[usize::try_from(cur - 1).unwrap_or(0)];
            }
            pivots[ind] = 1;
        } else if cur < 0 && next.is_some_and(|nx| ipiv[nx] == cur) {
            let nx = next.unwrap_or(0);
            let target = usize::try_from(-cur - 1).unwrap_or(0);
            let expect = ind + 2;
            if usize::try_from(-cur).unwrap_or(0) != expect {
                swap[nx] = swap[target];
            }
            pivots[if lower { ind } else { nx }] = 2;
            skip = true;
        } else {
            return Err(bad());
        }
    }
    // _ldl_get_d_and_l
    let mut d = vec![0.0; n * n];
    for i in 0..n {
        d[i * n + i] = ldu[i * n + i];
    }
    let mut lu = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            if (lower && i > j) || (!lower && i < j) {
                lu[i * n + j] = ldu[i * n + j];
            }
        }
        lu[i * n + i] = 1.0;
    }
    let (x, y) = if lower { (1, 0) } else { (0, 1) };
    let mut blk_i = 0;
    for &blk in pivots.iter().filter(|&&p| p != 0) {
        if blk == 2 {
            d[(blk_i + x) * n + blk_i + y] = ldu[(blk_i + x) * n + blk_i + y];
            d[(blk_i + y) * n + blk_i + x] = ldu[(blk_i + x) * n + blk_i + y];
            lu[(blk_i + x) * n + blk_i + y] = 0.0;
        }
        blk_i += usize::from(blk);
    }
    // _ldl_construct_tri_factor
    let mut perm: Vec<usize> = (0..n).collect();
    let walk: Vec<usize> = if lower {
        (0..n).rev().collect()
    } else {
        (0..n).collect()
    };
    for &ind in &walk {
        let s = swap[ind];
        if s != ind {
            let (mut col_s, mut col_e) = if lower { (ind, n) } else { (0, ind + 1) };
            if pivots[ind] == if lower { 0 } else { 2 } {
                if lower {
                    col_s -= 1;
                } else {
                    col_e += 1;
                }
            }
            for c in col_s..col_e {
                lu.swap(s * n + c, ind * n + c);
            }
            perm.swap(s, ind);
        }
    }
    let mut argsort: Vec<usize> = (0..n).collect();
    argsort.sort_by_key(|&i| perm[i]);
    Ok(Ldl {
        lu: NdArray::from_vec(lu, &[n, n])?,
        d: NdArray::from_vec(d, &[n, n])?,
        perm: argsort,
    })
}

/// `scipy.linalg.matmul_toeplitz((c, r), x)`: the product of the Toeplitz matrix with first column `c` and first row `r` (`c` for
/// both if `None`) and `x`, a vector or matrix.
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn matmul_toeplitz(
    c: &NdArray<f64>,
    r: Option<&NdArray<f64>>,
    x: &NdArray<f64>,
) -> Result<NdArray<f64>> {
    let cv = c.to_vec();
    let rv = r.map_or_else(|| cv.clone(), NdArray::to_vec);
    let (m, n) = (cv.len(), rv.len());
    let (xm, vector) = super::glue::as_matrix(x)?;
    if xm.shape()[0] != n {
        return Err(value_error(format!(
            "Incompatible dimensions: x has {} rows, the matrix {n} columns",
            xm.shape()[0]
        )));
    }
    let k = xm.shape()[1];
    let xd = xm.to_vec();
    let mut out = vec![0.0; m * k];
    for i in 0..m {
        for j in 0..n {
            let t = if i >= j { cv[i - j] } else { rv[j - i] };
            for q in 0..k {
                out[i * k + q] += t * xd[j * k + q];
            }
        }
    }
    super::glue::back(NdArray::from_vec(out, &[m, k])?, vector)
}
