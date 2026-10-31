//! Computes all the eigenvalues of a symmetric positive definite tridiagonal
//! matrix, given in qd form, to high relative accuracy (dqds algorithm).
//!
//! Used by the bidiagonal singular value routines ([`crate::lasq1`]).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasq2` computes all the eigenvalues of the symmetric positive definite
//! tridiagonal matrix associated with the qd array `z` to high relative
//! accuracy, in the absence of denormalization, underflow and overflow.
//!
//! To see the relation of `z` to the tridiagonal matrix, let `L` be a unit
//! lower bidiagonal matrix with subdiagonals `Z(2,4,6,...)` and let `U` be an
//! upper bidiagonal matrix with 1's above and diagonal `Z(1,3,5,...)`. The
//! tridiagonal is `L*U` or, if you prefer, the symmetric tridiagonal to which
//! it is similar.
//!
//! # Arguments
//! - `n`: The number of rows and columns in the matrix. `n >= 0`.
//! - `z`: `[in,out]` - dimension `4*n`. On entry `z(1..2n)` holds the qd
//!   array. On exit, `z(1..n)` holds the eigenvalues in decreasing order,
//!   and `z(2n+1)` holds the trace, `z(2n+2)` the sum of the eigenvalues,
//!   `z(2n+3)` the iteration count, `z(2n+4)` the percentage of shifts that
//!   were successful, and `z(2n+5)` the percentage of failed shifts (the
//!   reference's own diagnostics, preserved).
//!
//! # Errors
//! Returns [`LapackError`] for `n < 0` (argument 1) or a negative entry of `z`
//! (argument 2). The reference additionally encodes *which* entry was
//! negative in `INFO = -(200 + k)`; only the argument position survives here.
//!
//! # Returns
//! `Ok(0)` on success. `Ok(1)` means a shift was found to be negative (the
//! matrix is not positive definite); `Ok(2)` means the iteration for a block
//! failed to converge within its limit (the eigenvalues are then still left
//! in `z`, shifted back to the original scale); `Ok(3)` means the outer
//! deflation loop ran out of iterations. These are numerical outcomes, so
//! they travel in the `Ok` value rather than `Err`.
//!
//! # Note
//! The reference's `GO TO` web is translated as two nested `loop`s: the outer
//! one over eigenvalue blocks (`DO 160`), the inner one over dqds sweeps
//! (`DO 140`), with the "failed to converge" recovery block (label 145) as a
//! third loop. `-ZERO` markers written into `Z` are preserved as true
//! negative zeros. `z(2n+5)` follows each precision's reference exactly,
//! including two single-precision quirks: `SLASQ2` hard-codes `IEEE = .FALSE.`
//! (the double version asks `ilaenv`) and computes the percentage with the
//! integer division `NFAIL / ITER`. This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::error::{LapackError, Result};
use crate::ilaenv::ilaenv;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lasq3::{dlasq3, slasq3};
use crate::lasrt::{dlasrt, slasrt};
use crate::options::SortOrder;

type Lasq3Fn<T> = fn(
    i32,
    &mut i32,
    &mut FortranArray<T>,
    &mut i32,
    &mut T,
    &mut T,
    &mut T,
    &mut T,
    &mut i32,
    &mut i32,
    &mut i32,
    bool,
    &mut i32,
    &mut T,
    &mut T,
    &mut T,
    &mut T,
    &mut T,
    &mut T,
    &mut T,
);

/// Real Single Precision implementation of lasq2
///
/// # Errors
///
/// This function validates its arguments.
pub fn slasq2(n: i32, z: &mut FortranArray<f32>) -> Result<i32> {
    lasq2(
        n,
        z,
        "SLASQ2",
        slamch(MachineParam::Precision),
        slamch(MachineParam::SafeMin),
        slasq3,
        |n, z| {
            slasrt(SortOrder::Decreasing, n, z).unwrap_or(()); // n was validated by the caller
        },
        true,
    )
}

/// Real Double Precision implementation of lasq2
///
/// # Errors
///
/// This function validates its arguments.
pub fn dlasq2(n: i32, z: &mut FortranArray<f64>) -> Result<i32> {
    lasq2(
        n,
        z,
        "DLASQ2",
        dlamch(MachineParam::Precision),
        dlamch(MachineParam::SafeMin),
        dlasq3,
        |n, z| {
            dlasrt(SortOrder::Decreasing, n, z).unwrap_or(()); // n was validated by the caller
        },
        false,
    )
}

#[allow(
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::many_single_char_names,
    clippy::float_cmp
)]
fn lasq2<T: Number + num_core::traits::Float>(
    n: i32,
    z: &mut FortranArray<T>,
    name: &str,
    eps: T,
    safmin: T,
    lasq3: Lasq3Fn<T>,
    sort_desc: fn(i32, &mut FortranArray<T>),
    single_precision_quirks: bool,
) -> Result<i32> {
    let c = |x: f64| T::from(x).expect("constant fits every Float");
    let zero = T::zero();
    let one = T::one();
    let two = c(2.0);
    let four = c(4.0);
    let half = c(0.5);
    let hundrd = c(100.0);
    let cbias = c(1.5);

    let tol = eps * hundrd;
    let tol2 = tol * tol;

    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    let neg_z = || LapackError::invalid_argument(2, "Z must be non-negative");
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        if z[1] < zero {
            return Err(neg_z());
        }
        return Ok(0);
    }
    if n == 2 {
        if z[1] < zero || z[2] < zero || z[3] < zero {
            return Err(neg_z());
        }
        if z[3] > z[1] {
            let d = z[3];
            z[3] = z[1];
            z[1] = d;
        }
        z[5] = z[1] + z[2] + z[3];
        if z[2] > z[3] * tol2 {
            let mut t = half * ((z[1] - z[3]) + z[2]);
            let mut s = z[3] * (z[2] / t);
            if s <= t {
                s = z[3] * (z[2] / (t * (one + (one + s / t).sqrt())));
            } else {
                s = z[3] * (z[2] / (t + t.sqrt() * (t + s).sqrt()));
            }
            t = z[1] + (s + z[2]);
            z[3] = z[3] * (z[1] / t);
            z[1] = t;
        }
        z[2] = z[3];
        z[6] = z[2] + z[1];
        return Ok(0);
    }

    // Check for negative data and compute sums of q's and e's.
    z[2 * n] = zero;
    let mut emin: T = z[2];
    let mut qmax = zero;
    let mut zmax = zero;
    let mut d = zero;
    let mut e = zero;

    let mut k = 1;
    while k <= 2 * (n - 1) {
        if z[k] < zero || z[k + 1] < zero {
            return Err(neg_z());
        }
        d += z[k];
        e += z[k + 1];
        qmax = qmax.max(z[k]);
        emin = emin.min(z[k + 1]);
        zmax = qmax.max(zmax).max(z[k + 1]);
        k += 2;
    }
    if z[2 * n - 1] < zero {
        return Err(neg_z());
    }
    d += z[2 * n - 1];
    qmax = qmax.max(z[2 * n - 1]);
    zmax = qmax.max(zmax);

    // Check for diagonality.
    if e == zero {
        for k in 2..=n {
            z[k] = z[2 * k - 1];
        }
        sort_desc(n, z);
        z[2 * n - 1] = d;
        return Ok(0);
    }

    let trace = d + e;

    // Check for zero data.
    if trace == zero {
        z[2 * n - 1] = zero;
        return Ok(0);
    }

    // Check whether the machine is IEEE conformable.
    // The single-precision reference hard-codes `IEEE = .FALSE.` instead of
    // asking `ilaenv`; the double-precision one asks.
    let ieee = !single_precision_quirks && ilaenv(10, name, "N", 1, 2, 3, 4) == 1;

    // Rearrange data for locality: Z = (q1,qq1,e1,ee1,q2,qq2,e2,ee2,...).
    let mut k = 2 * n;
    while k >= 2 {
        z[2 * k] = zero;
        z[2 * k - 1] = z[k];
        z[2 * k - 2] = zero;
        z[2 * k - 3] = z[k - 1];
        k -= 2;
    }

    let mut i0 = 1;
    let mut n0 = n;

    // Reverse the qd-array, if warranted.
    if cbias * z[4 * i0 - 3] < z[4 * n0 - 3] {
        let ipn4 = 4 * (i0 + n0);
        let mut i4 = 4 * i0;
        while i4 <= 2 * (i0 + n0 - 1) {
            let mut temp = z[i4 - 3];
            z[i4 - 3] = z[ipn4 - i4 - 3];
            z[ipn4 - i4 - 3] = temp;
            temp = z[i4 - 1];
            z[i4 - 1] = z[ipn4 - i4 - 5];
            z[ipn4 - i4 - 5] = temp;
            i4 += 4;
        }
    }

    // Initial split checking via dqd and Li's test.
    let mut pp = 0;
    for _ in 1..=2 {
        let mut d = z[4 * n0 + pp - 3];
        let mut i4 = 4 * (n0 - 1) + pp;
        while i4 >= 4 * i0 + pp {
            if z[i4 - 1] <= tol2 * d {
                z[i4 - 1] = -zero;
                d = z[i4 - 3];
            } else {
                d = z[i4 - 3] * (d / (d + z[i4 - 1]));
            }
            i4 -= 4;
        }

        // dqd maps Z to ZZ plus Li's test.
        emin = z[4 * i0 + pp + 1];
        d = z[4 * i0 + pp - 3];
        let mut i4 = 4 * i0 + pp;
        while i4 <= 4 * (n0 - 1) + pp {
            z[i4 - 2 * pp - 2] = d + z[i4 - 1];
            if z[i4 - 1] <= tol2 * d {
                z[i4 - 1] = -zero;
                z[i4 - 2 * pp - 2] = d;
                z[i4 - 2 * pp] = zero;
                d = z[i4 + 1];
            } else if safmin * z[i4 + 1] < z[i4 - 2 * pp - 2]
                && safmin * z[i4 - 2 * pp - 2] < z[i4 + 1]
            {
                let temp = z[i4 + 1] / z[i4 - 2 * pp - 2];
                z[i4 - 2 * pp] = z[i4 - 1] * temp;
                d *= temp;
            } else {
                z[i4 - 2 * pp] = z[i4 + 1] * (z[i4 - 1] / z[i4 - 2 * pp - 2]);
                d = z[i4 + 1] * (d / z[i4 - 2 * pp - 2]);
            }
            emin = emin.min(z[i4 - 2 * pp]);
            i4 += 4;
        }
        z[4 * n0 - pp - 2] = d;

        // Now find qmax.
        qmax = z[4 * i0 - pp - 2];
        let mut i4 = 4 * i0 - pp + 2;
        while i4 <= 4 * n0 - pp - 2 {
            qmax = qmax.max(z[i4]);
            i4 += 4;
        }

        // Prepare for the next iteration.
        pp = 1 - pp;
    }
    let _ = (emin, zmax);

    // Initialise variables to pass to DLASQ3.
    let mut ttype = 0;
    let mut dmin1 = zero;
    let mut dmin2 = zero;
    let mut dn = zero;
    let mut dn1 = zero;
    let mut dn2 = zero;
    let mut g = zero;
    let mut tau = zero;

    let mut iter = 2;
    let mut nfail = 0;
    let mut ndiv = 2 * (n0 - i0);

    let mut converged = false;
    'outer: for _iwhila in 1..=(n + 1) {
        // Test for deflation of the whole matrix.
        if n0 < 1 {
            converged = true;
            break 'outer;
        }

        // Find the active block: the next unreduced piece of the matrix.
        let mut desig = zero;
        let mut sigma = if n0 == n { zero } else { -z[4 * n0 - 1] };
        if sigma < zero {
            return Ok(1);
        }

        // Find the last unreduced submatrix's top index I0, find QMAX and
        // EMIN. Find Gershgorin-type bound if Q's much greater than E's.
        let mut emax = zero;
        emin = if n0 > i0 { z[4 * n0 - 5].abs() } else { zero };
        let mut qmin = z[4 * n0 - 3];
        qmax = qmin;
        let mut i4 = 4 * n0;
        let found_split = loop {
            if i4 < 8 {
                break false;
            }
            if z[i4 - 5] <= zero {
                break true;
            }
            if qmin >= four * emax {
                qmin = qmin.min(z[i4 - 3]);
                emax = emax.max(z[i4 - 5]);
            }
            qmax = qmax.max(z[i4 - 7] + z[i4 - 5]);
            emin = emin.min(z[i4 - 5]);
            i4 -= 4;
        };
        if !found_split {
            i4 = 4;
        }
        i0 = i4 / 4;
        pp = 0;

        if n0 - i0 > 1 {
            // Choose between ping and pong (flip the qd array if the
            // smallest "dee" is near the top).
            let mut dee = z[4 * i0 - 3];
            let mut deemin = dee;
            let mut kmin = i0;
            let mut i4 = 4 * i0 + 1;
            while i4 <= 4 * n0 - 3 {
                dee = z[i4] * (dee / (dee + z[i4 - 2]));
                if dee <= deemin {
                    deemin = dee;
                    kmin = (i4 + 3) / 4;
                }
                i4 += 4;
            }
            if (kmin - i0) * 2 < n0 - kmin && deemin <= half * z[4 * n0 - 3] {
                let ipn4 = 4 * (i0 + n0);
                pp = 2;
                let mut i4 = 4 * i0;
                while i4 <= 2 * (i0 + n0 - 1) {
                    let mut temp = z[i4 - 3];
                    z[i4 - 3] = z[ipn4 - i4 - 3];
                    z[ipn4 - i4 - 3] = temp;
                    temp = z[i4 - 2];
                    z[i4 - 2] = z[ipn4 - i4 - 2];
                    z[ipn4 - i4 - 2] = temp;
                    temp = z[i4 - 1];
                    z[i4 - 1] = z[ipn4 - i4 - 5];
                    z[ipn4 - i4 - 5] = temp;
                    temp = z[i4];
                    z[i4] = z[ipn4 - i4 - 4];
                    z[ipn4 - i4 - 4] = temp;
                    i4 += 4;
                }
            }
        }

        // Put -(initial shift) into DMIN.
        let mut dmin = -(zero.max(qmin - two * qmin.sqrt() * emax.sqrt()));

        // Now I0:N0 is unreduced. PP = 0 for ping, PP = 1 for pong. PP = 2
        // indicates that flipping was applied to the Z array and that the
        // tests for deflation upon entry in DLASQ3 should not be performed.
        let nbig = 100 * (n0 - i0 + 1);
        let mut block_done = false;
        for _iwhilb in 1..=nbig {
            if i0 > n0 {
                block_done = true;
                break;
            }

            // While the submatrix is unfinished, take a dqds step.
            lasq3(
                i0, &mut n0, z, &mut pp, &mut dmin, &mut sigma, &mut desig, &mut qmax, &mut nfail,
                &mut iter, &mut ndiv, ieee, &mut ttype, &mut dmin1, &mut dmin2, &mut dn, &mut dn1,
                &mut dn2, &mut g, &mut tau,
            );

            pp = 1 - pp;

            // When EMIN is very small check for splits.
            if pp == 0
                && n0 - i0 >= 3
                && (z[4 * n0] <= tol2 * qmax || z[4 * n0 - 1] <= tol2 * sigma)
            {
                let mut splt = i0 - 1;
                qmax = z[4 * i0 - 3];
                emin = z[4 * i0 - 1];
                let mut oldemn = z[4 * i0];
                let mut i4 = 4 * i0;
                while i4 <= 4 * (n0 - 3) {
                    if z[i4] <= tol2 * z[i4 - 3] || z[i4 - 1] <= tol2 * sigma {
                        z[i4 - 1] = -sigma;
                        splt = i4 / 4;
                        qmax = zero;
                        emin = z[i4 + 3];
                        oldemn = z[i4 + 4];
                    } else {
                        qmax = qmax.max(z[i4 + 1]);
                        emin = emin.min(z[i4 - 1]);
                        oldemn = oldemn.min(z[i4]);
                    }
                    i4 += 4;
                }
                z[4 * n0 - 1] = emin;
                z[4 * n0] = oldemn;
                i0 = splt + 1;
            }
        }

        if block_done {
            continue 'outer;
        }

        // Maximum number of iterations exceeded: restore the shifted
        // eigenvalue approximations and report failure (INFO = 2).
        let mut i1 = i0;
        let mut n1;
        loop {
            let mut tempq = z[4 * i0 - 3];
            z[4 * i0 - 3] += sigma;
            for k in (i0 + 1)..=n0 {
                let tempe = z[4 * k - 5];
                z[4 * k - 5] = z[4 * k - 5] * (tempq / z[4 * k - 7]);
                tempq = z[4 * k - 3];
                z[4 * k - 3] = z[4 * k - 3] + sigma + tempe - z[4 * k - 5];
            }

            // Prepare to do this on the previous block if there is one.
            if i1 > 1 {
                n1 = i1 - 1;
                while i1 >= 2 && z[4 * i1 - 5] >= zero {
                    i1 -= 1;
                }
                sigma = -z[4 * n1 - 1];
                continue;
            }
            break;
        }
        for k in 1..=n {
            z[2 * k - 1] = z[4 * k - 3];
            // Only the block's own E's are valid.
            z[2 * k] = if k < n0 { z[4 * k - 1] } else { zero };
        }
        return Ok(2);
    }

    if !converged {
        return Ok(3);
    }

    // Move q's to the front.
    for k in 2..=n {
        z[k] = z[4 * k - 3];
    }

    // Sort and compute sum of eigenvalues.
    sort_desc(n, z);

    let mut e = zero;
    for k in (1..=n).rev() {
        e += z[k];
    }

    // Store trace, sum(eigenvalues) and information on performance.
    let nf = c(f64::from(n));
    z[2 * n + 1] = trace;
    z[2 * n + 2] = e;
    z[2 * n + 3] = c(f64::from(iter));
    z[2 * n + 4] = c(f64::from(ndiv)) / (nf * nf);
    // The single-precision reference computes this slot as
    // `HUNDRD*REAL( NFAIL / ITER )` - an *integer* division - while the
    // double-precision one divides in floating point. Both are reproduced.
    z[2 * n + 5] = if single_precision_quirks {
        hundrd * c(f64::from(nfail / iter))
    } else {
        hundrd * c(f64::from(nfail)) / c(f64::from(iter))
    };
    Ok(0)
}
