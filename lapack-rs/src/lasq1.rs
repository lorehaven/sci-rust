//! Computes the singular values of a real square bidiagonal matrix with high
//! relative accuracy (dqds algorithm).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasq1` computes the singular values of a real `n` by `n` upper bidiagonal
//! matrix with diagonal `d` and off-diagonal `e`. The singular values are
//! computed to high relative accuracy, in the absence of denormalization,
//! underflow and overflow.
//!
//! # Arguments
//! - `n`: The number of rows and columns in the matrix. `n >= 0`.
//! - `d`: `[in,out]` - dimension `n`. On entry the diagonal entries of the
//!   bidiagonal matrix; on exit (when the result is `Ok(0)`) the singular
//!   values in decreasing order of magnitude.
//! - `e`: `[in,out]` - dimension `n` (the reference declares `E(*)` and
//!   writes `E(n)` on its failure path). On entry the `n - 1` off-diagonal
//!   entries; on exit, if the result is `Ok(2)`, the off-diagonal entries of
//!   the partially converged qd array; otherwise destroyed or unchanged.
//! - `work`: Workspace, dimension `4*n`.
//!
//! # Errors
//! Returns [`LapackError`] if `n < 0` (argument 1).
//!
//! # Returns
//! `Ok(0)` on success. `Ok(k)` with `k > 0` is the outcome of
//! [`crate::lasq2`] (`1`: a shift was negative, `2`: the dqds iteration did
//! not converge, `3`: the outer loop ran out of iterations), forwarded
//! unchanged.
//!
//! # Note
//! The matrix is scaled by `sqrt(eps/safmin) / max|entry|` before the qd
//! array of squares is formed, and the singular values are unscaled on the
//! way out, exactly as the reference does. The reference's `DCOPY` with
//! stride 2 and its `DLASCL` calls are written out with plain loops and
//! [`crate::lascl`] on contiguous temporaries respectively. This function is
//! part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::las2::{dlas2, slas2};
use crate::lascl::{dlascl, slascl};
use crate::lasq2::{dlasq2, slasq2};
use crate::lasrt::{dlasrt, slasrt};
use crate::options::{MatrixType, SortOrder};

/// Real Single Precision implementation of lasq1
///
/// # Errors
///
/// This function validates its arguments.
pub fn slasq1(
    n: i32,
    d: &mut FortranArray<f32>,
    e: &mut FortranArray<f32>,
    work: &mut FortranArray<f32>,
) -> Result<i32> {
    let ops = Ops {
        eps: slamch(MachineParam::Precision),
        safmin: slamch(MachineParam::SafeMin),
        las2: slas2,
        lasq2: slasq2,
        lascl: |from, to, v: &mut FortranArray<f32>, len| {
            slascl(MatrixType::General, 0, 0, from, to, len, 1, v, len).unwrap_or(());
        },
        sort_desc: |n, d| {
            slasrt(SortOrder::Decreasing, n, d).unwrap_or(());
        },
    };
    lasq1(n, d, e, work, &ops)
}

/// Real Double Precision implementation of lasq1
///
/// # Errors
///
/// This function validates its arguments.
pub fn dlasq1(
    n: i32,
    d: &mut FortranArray<f64>,
    e: &mut FortranArray<f64>,
    work: &mut FortranArray<f64>,
) -> Result<i32> {
    let ops = Ops {
        eps: dlamch(MachineParam::Precision),
        safmin: dlamch(MachineParam::SafeMin),
        las2: dlas2,
        lasq2: dlasq2,
        lascl: |from, to, v: &mut FortranArray<f64>, len| {
            dlascl(MatrixType::General, 0, 0, from, to, len, 1, v, len).unwrap_or(());
        },
        sort_desc: |n, d| {
            dlasrt(SortOrder::Decreasing, n, d).unwrap_or(());
        },
    };
    lasq1(n, d, e, work, &ops)
}

/// The precision-specific pieces `lasq1` needs.
struct Ops<T: RealScalar> {
    eps: T,
    safmin: T,
    las2: fn(T, T, T, &mut T, &mut T),
    lasq2: fn(i32, &mut FortranArray<T>) -> Result<i32>,
    /// Scales a `len x 1` matrix by `to/from`.
    lascl: fn(T, T, &mut FortranArray<T>, i32),
    sort_desc: fn(i32, &mut FortranArray<T>),
}

// Not derivable: the fn-pointer fields would add spurious `T: Debug` bounds
// for no benefit, and the crate denies missing Debug impls.
impl<T: RealScalar> core::fmt::Debug for Ops<T> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str("Ops")
    }
}

/// Scales `v(1..=len)` by `to/from`: copies it into the `len x 1` matrix the
/// `lascl` kernels expect, scales, and copies back.
fn scale_vec<T: RealScalar>(ops: &Ops<T>, from: T, to: T, v: &mut FortranArray<T>, len: i32) {
    let mut tmp: Vec<T> = (1..=len).map(|i| v[i]).collect();
    let mut m = FortranArray::new(&tmp, &[len.unsigned_abs() as usize, 1]);
    (ops.lascl)(from, to, &mut m, len);
    tmp.copy_from_slice(m.get_data());
    for (i, x) in (1..=len).zip(tmp) {
        v[i] = x;
    }
}

fn lasq1<T: RealScalar>(
    n: i32,
    d: &mut FortranArray<T>,
    e: &mut FortranArray<T>,
    work: &mut FortranArray<T>,
    ops: &Ops<T>,
) -> Result<i32> {
    let zero = T::zero();

    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        let d1: T = d[1];
        d[1] = d1.abs();
        return Ok(0);
    }
    if n == 2 {
        let (mut sigmn, mut sigmx) = (zero, zero);
        (ops.las2)(d[1], e[1], d[2], &mut sigmn, &mut sigmx);
        d[1] = sigmx;
        d[2] = sigmn;
        return Ok(0);
    }

    // Estimate the largest singular value.
    let mut sigmx = zero;
    for i in 1..n {
        let (di, ei): (T, T) = (d[i], e[i]);
        d[i] = di.abs();
        sigmx = crate::helpers::gmax(sigmx, ei.abs());
    }
    let dn: T = d[n];
    d[n] = dn.abs();

    // Early return if SIGMX is zero (matrix is already diagonal).
    if sigmx == zero {
        (ops.sort_desc)(n, d);
        return Ok(0);
    }

    for i in 1..=n {
        let di: T = d[i];
        sigmx = crate::helpers::gmax(sigmx, di);
    }
    if sigmx.is_nan() {
        return Ok(1);
    }

    // Copy D and E into WORK (in the Z format) and scale (squaring the
    // input data makes scaling by a power of the radix pointless).
    let scale = (ops.eps / ops.safmin).sqrt();
    for i in 1..=n {
        work[2 * i - 1] = d[i];
    }
    for i in 1..n {
        work[2 * i] = e[i];
    }
    scale_vec(ops, sigmx, scale, work, 2 * n - 1);

    // Compute the q's and e's.
    for i in 1..(2 * n) {
        let w: T = work[i];
        work[i] = w * w;
    }
    work[2 * n] = zero;

    let info = (ops.lasq2)(n, work)?;

    if info == 0 {
        for i in 1..=n {
            let w: T = work[i];
            d[i] = w.sqrt();
        }
        scale_vec(ops, scale, sigmx, d, n);
    } else if info == 2 {
        // Maximum number of iterations exceeded: move data back and unscale.
        for i in 1..=n {
            let (wq, we): (T, T) = (work[2 * i - 1], work[2 * i]);
            d[i] = wq.sqrt();
            e[i] = we.sqrt();
        }
        scale_vec(ops, scale, sigmx, d, n);
        scale_vec(ops, scale, sigmx, e, n);
    }
    Ok(info)
}
