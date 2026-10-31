//! Reorders the Schur factorization of a matrix.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `trexc` reorders the real Schur factorization of a real matrix
//! `A = Q*T*Qᵀ` (or the complex one `A = Q*T*Qᴴ`), so that the diagonal
//! block of `T` with row index `ifst` is moved to row `ilst`. The real Schur
//! form `T` is reordered by an orthogonal similarity transformation
//! (using [`crate::laexc`] to swap adjacent blocks); the complex `T` is
//! upper triangular and is reordered by a sequence of unitary rotations.
//!
//! # Arguments
//! - `compq`: [`Compz::Update`] to update the matrix `Q` of Schur vectors,
//!   [`Compz::NoVectors`] not to ([`Compz::Identity`] is not allowed).
//! - `n`: The order of `T`.
//! - `t`, `ldt`: `[in,out]` the (quasi-)triangular matrix `T`.
//! - `q`, `ldq`: `[in,out]` the matrix `Q`, if `compq` is `Update`.
//! - `ifst`, `ilst`: `[in,out]` (real) the rows of the block to move and its
//!   destination. If either selects the second row of a 2-by-2 block it is
//!   changed to the first row; on exit `ilst` is the row the block actually
//!   reached. (Complex: plain inputs.)
//! - `work` (real only): Scratch, dimension `n`.
//!
//! # Errors
//! Validates `compq` (1), `n` (2), `ldt` (4), `ldq` (6), `ifst` (7), `ilst`
//! (8).
//!
//! # Returns
//! Real: `Ok(0)`, or `Ok(1)` if a swap was rejected as it would have been
//! too ill-conditioned; the matrix is then reordered as far as `ilst`
//! reports.

#![allow(
    clippy::assign_op_pattern,
    clippy::unnecessary_to_owned,
    clippy::type_complexity,
    clippy::int_plus_one,
    clippy::useless_let_if_seq,
    clippy::branches_sharing_code,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::too_long_first_doc_paragraph,
    clippy::needless_range_loop,
    clippy::disallowed_names,
    clippy::needless_late_init,
    clippy::items_after_statements,
    clippy::range_minus_one,
    clippy::ignored_unit_patterns,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::unnecessary_wraps,
    clippy::mut_range_bound,
    clippy::suboptimal_flops,
    clippy::float_cmp
)]

use fortran_array::prelude::*;

use crate::blas::rot::{crot, zrot};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{vget, vput};
use crate::laexc::{dlaexc, slaexc};
use crate::lartg::{clartg, zlartg};
use crate::options::Compz;
use num_core::complex::Complex;

type Laexc<R> = fn(
    bool,
    i32,
    &mut FortranArray<R>,
    i32,
    &mut FortranArray<R>,
    i32,
    i32,
    i32,
    i32,
    &mut FortranArray<R>,
) -> Result<i32>;

/// Argument checks shared by both kernels (positions 1, 2, 4, 6, 7, 8).
fn check(compq: Compz, n: i32, ldt: i32, ldq: i32, ifst: i32, ilst: i32) -> Result<bool> {
    let wantq = match compq {
        Compz::Update => true,
        Compz::NoVectors => false,
        Compz::Identity => {
            return Err(LapackError::invalid_argument(1, "COMPQ must be 'V' or 'N'"));
        }
    };
    if n < 0 {
        return Err(LapackError::invalid_argument(2, "N must be non-negative"));
    }
    if ldt < 1.max(n) {
        return Err(LapackError::invalid_argument(
            4,
            "LDT must be at least max(1, N)",
        ));
    }
    if ldq < 1 || (wantq && ldq < 1.max(n)) {
        return Err(LapackError::invalid_argument(6, "LDQ is too small"));
    }
    if (ifst < 1 || ifst > n) && n > 0 {
        return Err(LapackError::invalid_argument(7, "IFST must be in 1..=N"));
    }
    if (ilst < 1 || ilst > n) && n > 0 {
        return Err(LapackError::invalid_argument(8, "ILST must be in 1..=N"));
    }
    Ok(wantq)
}

macro_rules! trexc_real {
    ($(#[$doc:meta])* $name:ident, $r:ty, $laexc:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            compq: Compz,
            n: i32,
            t: &mut FortranArray<$r>,
            ldt: i32,
            q: &mut FortranArray<$r>,
            ldq: i32,
            ifst: &mut i32,
            ilst: &mut i32,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let wantq = check(compq, n, ldt, ldq, *ifst, *ilst)?;
            trexc_r(wantq, n, t, ldt, q, ldq, ifst, ilst, work, $laexc)
        }
    };
}

trexc_real!(
    /// Real Single Precision implementation of `trexc`
    strexc,
    f32,
    slaexc
);
trexc_real!(
    /// Real Double Precision implementation of `trexc`
    dtrexc,
    f64,
    dlaexc
);

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn trexc_r<R: RealScalar>(
    wantq: bool,
    n: i32,
    t: &mut FortranArray<R>,
    ldt: i32,
    q: &mut FortranArray<R>,
    ldq: i32,
    ifst: &mut i32,
    ilst: &mut i32,
    work: &mut FortranArray<R>,
    laexc: Laexc<R>,
) -> Result<i32> {
    let zero = R::zero();
    // Quick return if possible
    if n <= 1 {
        return Ok(0);
    }
    // Determine the first row of specified block and find out if it is 1 by
    // 1 or 2 by 2.
    if *ifst > 1 && t[(*ifst, *ifst - 1)] != zero {
        *ifst -= 1;
    }
    let mut nbf = 1;
    if *ifst < n && t[(*ifst + 1, *ifst)] != zero {
        nbf = 2;
    }
    // Determine the first row of the final specified block and find out if it
    // is 1 by 1 or 2 by 2.
    if *ilst > 1 && t[(*ilst, *ilst - 1)] != zero {
        *ilst -= 1;
    }
    let mut nbl = 1;
    if *ilst < n && t[(*ilst + 1, *ilst)] != zero {
        nbl = 2;
    }
    if *ifst == *ilst {
        return Ok(0);
    }
    let mut ex = |t: &mut FortranArray<R>, q: &mut FortranArray<R>, j1: i32, n1: i32, n2: i32| {
        laexc(wantq, n, t, ldt, q, ldq, j1, n1, n2, work)
    };

    let mut here;
    if *ifst < *ilst {
        // Update ILST
        if nbf == 2 && nbl == 1 {
            *ilst -= 1;
        }
        if nbf == 1 && nbl == 2 {
            *ilst += 1;
        }
        here = *ifst;
        loop {
            // Swap block with next one below
            if nbf == 1 || nbf == 2 {
                // Current block either 1 by 1 or 2 by 2
                let mut nbnext = 1;
                if here + nbf + 1 <= n && t[(here + nbf + 1, here + nbf)] != zero {
                    nbnext = 2;
                }
                let info = ex(t, q, here, nbf, nbnext)?;
                if info != 0 {
                    *ilst = here;
                    return Ok(info);
                }
                here += nbnext;
                // Test if 2 by 2 block breaks into two 1 by 1 blocks
                if nbf == 2 && t[(here + 1, here)] == zero {
                    nbf = 3;
                }
            } else {
                // Current block consists of two 1 by 1 blocks each of which
                // must be swapped individually
                let mut nbnext = 1;
                if here + 3 <= n && t[(here + 3, here + 2)] != zero {
                    nbnext = 2;
                }
                let info = ex(t, q, here + 1, 1, nbnext)?;
                if info != 0 {
                    *ilst = here;
                    return Ok(info);
                }
                if nbnext == 1 {
                    // Swap two 1 by 1 blocks, no problems possible
                    ex(t, q, here, 1, nbnext)?;
                    here += 1;
                } else {
                    // Recompute NBNEXT in case 2 by 2 split
                    if t[(here + 2, here + 1)] == zero {
                        nbnext = 1;
                    }
                    if nbnext == 2 {
                        // 2 by 2 Block did not split
                        let info = ex(t, q, here, 1, nbnext)?;
                        if info != 0 {
                            *ilst = here;
                            return Ok(info);
                        }
                        here += 2;
                    } else {
                        // 2 by 2 Block did split
                        ex(t, q, here, 1, 1)?;
                        ex(t, q, here + 1, 1, 1)?;
                        here += 2;
                    }
                }
            }
            if here >= *ilst {
                break;
            }
        }
    } else {
        here = *ifst;
        loop {
            // Swap block with next one above
            if nbf == 1 || nbf == 2 {
                // Current block either 1 by 1 or 2 by 2
                let mut nbnext = 1;
                if here >= 3 && t[(here - 1, here - 2)] != zero {
                    nbnext = 2;
                }
                let info = ex(t, q, here - nbnext, nbnext, nbf)?;
                if info != 0 {
                    *ilst = here;
                    return Ok(info);
                }
                here -= nbnext;
                // Test if 2 by 2 block breaks into two 1 by 1 blocks
                if nbf == 2 && t[(here + 1, here)] == zero {
                    nbf = 3;
                }
            } else {
                // Current block consists of two 1 by 1 blocks each of which
                // must be swapped individually
                let mut nbnext = 1;
                if here >= 3 && t[(here - 1, here - 2)] != zero {
                    nbnext = 2;
                }
                let info = ex(t, q, here - nbnext, nbnext, 1)?;
                if info != 0 {
                    *ilst = here;
                    return Ok(info);
                }
                if nbnext == 1 {
                    // Swap two 1 by 1 blocks, no problems possible
                    ex(t, q, here, nbnext, 1)?;
                    here -= 1;
                } else {
                    // Recompute NBNEXT in case 2 by 2 split
                    if t[(here, here - 1)] == zero {
                        nbnext = 1;
                    }
                    if nbnext == 2 {
                        // 2 by 2 Block did not split
                        let info = ex(t, q, here - 1, 2, 1)?;
                        if info != 0 {
                            *ilst = here;
                            return Ok(info);
                        }
                        here -= 2;
                    } else {
                        // 2 by 2 Block did split
                        ex(t, q, here, 1, 1)?;
                        ex(t, q, here - 1, 1, 1)?;
                        here -= 2;
                    }
                }
            }
            if here <= *ilst {
                break;
            }
        }
    }
    *ilst = here;
    Ok(0)
}

type Lartg<T, R> = fn(T, T, &mut R, &mut T, &mut T);
type Rot<T, R> = fn(i32, &mut FortranArray<T>, i32, &mut FortranArray<T>, i32, R, T);

macro_rules! trexc_complex {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lartg:ident, $rot:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            compq: Compz,
            n: i32,
            t: &mut FortranArray<$t>,
            ldt: i32,
            q: &mut FortranArray<$t>,
            ldq: i32,
            ifst: i32,
            ilst: i32,
        ) -> Result<()> {
            let wantq = check(compq, n, ldt, ldq, ifst, ilst)?;
            trexc_c::<$t, $r>(wantq, n, t, ldt, q, ldq, ifst, ilst, $lartg, $rot);
            Ok(())
        }
    };
}

trexc_complex!(
    /// Complex Single Precision implementation of `trexc`
    ctrexc,
    Complex<f32>,
    f32,
    clartg,
    crot
);
trexc_complex!(
    /// Complex Double Precision implementation of `trexc`
    ztrexc,
    Complex<f64>,
    f64,
    zlartg,
    zrot
);

#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
fn trexc_c<T: Scalar<Real = R> + Number, R: RealScalar>(
    wantq: bool,
    n: i32,
    t: &mut FortranArray<T>,
    ldt: i32,
    q: &mut FortranArray<T>,
    ldq: i32,
    ifst: i32,
    ilst: i32,
    lartg: Lartg<T, R>,
    rot: Rot<T, R>,
) {
    if n <= 1 || ifst == ilst {
        return;
    }
    let (m1, m2, m3) = if ifst < ilst { (0, -1, 1) } else { (-1, 0, -1) };
    let (ldt_u, ldq_u) = (ldt as usize, ldq as usize);
    let it = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldt_u;
    let iq = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldq_u;
    let td = t.get_data_mut();
    let qd = q.get_data_mut();
    let rotate =
        |d: &mut [T], len: i32, x: usize, incx: usize, y: usize, incy: usize, c: R, s: T| {
            if len <= 0 {
                return;
            }
            let mut xv = vget(d, x, incx, len as usize);
            let mut yv = vget(d, y, incy, len as usize);
            rot(len, &mut xv, 1, &mut yv, 1, c, s);
            vput(d, x, incx, len as usize, &xv);
            vput(d, y, incy, len as usize, &yv);
        };
    // Interchange the k-th and (k+1)-th diagonal elements.
    let mut k = ifst + m1;
    let last = ilst + m2;
    while if m3 > 0 { k <= last } else { k >= last } {
        let t11 = td[it(k, k)];
        let t22 = td[it(k + 1, k + 1)];
        // Determine the transformation to perform the interchange.
        let (mut cs, mut sn, mut temp) = (R::zero(), T::zero(), T::zero());
        lartg(td[it(k, k + 1)], t22 - t11, &mut cs, &mut sn, &mut temp);
        // Apply transformation to the matrix T.
        if k + 2 <= n {
            rotate(
                td,
                n - k - 1,
                it(k, k + 2),
                ldt_u,
                it(k + 1, k + 2),
                ldt_u,
                cs,
                sn,
            );
        }
        rotate(td, k - 1, it(1, k), 1, it(1, k + 1), 1, cs, sn.conjugate());
        td[it(k, k)] = t22;
        td[it(k + 1, k + 1)] = t11;
        if wantq {
            // Accumulate transformation in the matrix Q.
            rotate(qd, n, iq(1, k), 1, iq(1, k + 1), 1, cs, sn.conjugate());
        }
        k += m3;
    }
}
