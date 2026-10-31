//! Computes selected eigenvectors of a symmetric tridiagonal matrix by
//! inverse iteration.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `stein` computes the eigenvectors of a real symmetric tridiagonal matrix
//! `T` corresponding to specified eigenvalues, using inverse iteration
//! ([`crate::lagtf`] / [`crate::lagts`]). The maximum number of iterations
//! allowed for each eigenvector is 5. The forms are `sstein`/`dstein`
//! (real vectors) and `cstein`/`zstein` (the same real vectors stored in a
//! complex array, for use by `heevx`).
//!
//! # Arguments
//! - `n`: The order of `T`.
//! - `d`, `e`: The diagonal and off-diagonal of `T`.
//! - `m`: The number of eigenvectors to compute.
//! - `w`: The eigenvalues (`m`), grouped by block and ascending within a
//!   block, as returned by [`crate::stebz`].
//! - `iblock`, `isplit`: The block structure from `stebz`.
//! - `z`, `ldz`: `[out]` the eigenvectors, one per column.
//! - `work` (5n), `iwork` (n): Workspace.
//! - `ifail`: `[out]` the indices of eigenvectors that failed to converge.
//!
//! # Errors
//! Validates `n` (1), `m` (4), `w` ordering (5), `iblock` ordering (6) and
//! `ldz` (9).
//!
//! # Returns
//! `Ok(0)` on success, or `Ok(k)` if `k` eigenvectors failed to converge
//! (their indices are in `ifail`).

#![allow(
    clippy::assign_op_pattern,
    clippy::branches_sharing_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::explicit_counter_loop,
    clippy::float_cmp,
    clippy::if_not_else,
    clippy::if_same_then_else,
    clippy::items_after_statements,
    clippy::manual_memcpy,
    clippy::many_single_char_names,
    clippy::missing_const_for_fn,
    clippy::mut_range_bound,
    clippy::needless_late_init,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::suspicious_operation_groupings,
    clippy::too_long_first_doc_paragraph,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unnecessary_wraps,
    clippy::useless_let_if_seq
)]

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::nrm2::{dnrm2, snrm2};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::lagtf::lagtf;
use crate::lagts::lagts;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::larnv::{dlarnv, slarnv};

macro_rules! stein_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $complex:expr, $lamch:ident, $larnv:ident,
     $nrm2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            n: i32,
            d: &FortranArray<$r>,
            e: &FortranArray<$r>,
            m: i32,
            w: &FortranArray<$r>,
            iblock: &FortranArray<i32>,
            isplit: &FortranArray<i32>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$r>,
            iwork: &mut FortranArray<i32>,
            ifail: &mut FortranArray<i32>,
        ) -> Result<i32> {
            stein::<$t, $r>(
                n, d, e, m, w, iblock, isplit, z, ldz, work, iwork, ifail, $complex,
                (
                    $lamch(MachineParam::Eps),
                    $lamch(MachineParam::Precision),
                    $lamch(MachineParam::SafeMin),
                ),
                $larnv, $nrm2,
            )
        }
    };
}

stein_wrapper!(
    /// Real Single Precision implementation of stein
    sstein,
    f32,
    f32,
    false,
    slamch,
    slarnv,
    snrm2
);
stein_wrapper!(
    /// Real Double Precision implementation of stein
    dstein,
    f64,
    f64,
    false,
    dlamch,
    dlarnv,
    dnrm2
);
stein_wrapper!(
    /// Complex Single Precision implementation of stein
    cstein,
    Complex<f32>,
    f32,
    true,
    slamch,
    slarnv,
    snrm2
);
stein_wrapper!(
    /// Complex Double Precision implementation of stein
    zstein,
    Complex<f64>,
    f64,
    true,
    dlamch,
    dlarnv,
    dnrm2
);

/// First (1-based) index of the entry of largest magnitude.
fn idamax<R: RealScalar>(x: &[R]) -> usize {
    let mut best = 0;
    let mut dmax = x[0].abs();
    for (i, v) in x.iter().enumerate().skip(1) {
        if v.abs() > dmax {
            best = i;
            dmax = v.abs();
        }
    }
    best + 1
}

fn stein<T, R>(
    n: i32,
    d: &FortranArray<R>,
    e: &FortranArray<R>,
    m: i32,
    w: &FortranArray<R>,
    iblock: &FortranArray<i32>,
    isplit: &FortranArray<i32>,
    z: &mut FortranArray<T>,
    ldz: i32,
    work: &mut FortranArray<R>,
    iwork: &mut FortranArray<i32>,
    ifail: &mut FortranArray<i32>,
    complex: bool,
    (eps_rel, eps, safmin): (R, R, R),
    larnv: fn(i32, &mut [i32; 4], i32, &mut FortranArray<R>),
    nrm2: fn(i32, &FortranArray<R>, i32) -> R,
) -> Result<i32>
where
    T: Scalar<Real = R> + Number,
    R: RealScalar,
{
    let (zero, one) = (R::zero(), R::one());
    let ten = R::from(10.0_f64).expect("representable");
    let odm3 = R::from(1.0e-3_f64).expect("representable");
    let odm1 = R::from(1.0e-1_f64).expect("representable");
    const MAXITS: i32 = 5;
    const EXTRA: i32 = 2;
    let mu = m.max(0) as usize;
    for v in &mut ifail.get_data_mut()[..mu] {
        *v = 0;
    }
    if n < 0 {
        return Err(LapackError::invalid_argument(1, "N must be non-negative"));
    }
    if m < 0 || m > n {
        return Err(LapackError::invalid_argument(4, "M must be in 0..=N"));
    }
    if ldz < 1.max(n) {
        return Err(LapackError::invalid_argument(
            9,
            "LDZ must be at least max(1, N)",
        ));
    }
    {
        let (ib, wv) = (iblock.get_data(), w.get_data());
        for j in 2..=mu {
            if ib[j - 1].abs() < ib[j - 2].abs() {
                return Err(LapackError::invalid_argument(6, "IBLOCK is not ascending"));
            }
            if ib[j - 1].abs() == ib[j - 2].abs() && wv[j - 1] < wv[j - 2] {
                return Err(LapackError::invalid_argument(
                    5,
                    "W is not ascending within a block",
                ));
            }
        }
    }
    let nu = n as usize;
    if nu == 0 || mu == 0 {
        return Ok(0);
    }
    let ldzu = ldz as usize;
    if nu == 1 {
        z.get_data_mut()[0] = T::one();
        return Ok(0);
    }
    let (dv, ev, wv) = (d.get_data(), e.get_data(), w.get_data());
    let (ib, isp) = (iblock.get_data(), isplit.get_data());
    let ifl = ifail.get_data_mut();
    let zd = z.get_data_mut();
    let wk = work.get_data_mut();
    let ind = iwork.get_data_mut();
    let mut iseed = [1i32; 4];
    let mut info = 0i32;

    let mut xjm = zero;
    let mut onenrm = zero;
    let mut ortol = zero;
    let mut dtpcrt = zero;
    let mut j1 = 1usize;
    'blocks: for nblk in 1..=ib[mu - 1].abs() {
        let b1 = if nblk == 1 {
            1usize
        } else {
            isp[nblk as usize - 2] as usize + 1
        };
        let bn = isp[nblk as usize - 1] as usize;
        let blksiz = bn - b1 + 1;
        let mut gpind = j1;
        if blksiz != 1 {
            gpind = j1;
            onenrm = dv[b1 - 1].abs() + ev[b1 - 1].abs();
            onenrm = onenrm.max(dv[bn - 1].abs() + ev[bn - 2].abs());
            for i in (b1 + 1)..bn {
                onenrm = onenrm.max(dv[i - 1].abs() + ev[i - 2].abs() + ev[i - 1].abs());
            }
            ortol = odm3 * onenrm;
            dtpcrt = (odm1 / R::from(blksiz as i32).expect("fits")).sqrt();
        }
        // Loop through eigenvalues of current block.
        let mut jblk = 0;
        for j in j1..=mu {
            if ib[j - 1].abs() != nblk {
                j1 = j;
                continue 'blocks;
            }
            jblk += 1;
            let mut xj = wv[j - 1];
            // Skip all the work if the block size is one.
            if blksiz == 1 {
                wk[0] = one;
            } else {
                // Regions of WORK: INDRV1.. INDRV5 are consecutive n-blocks.
                let mut chunks = wk.chunks_mut(nu);
                let v = chunks.next().expect("work has 5n entries");
                let r2 = chunks.next().expect("work has 5n entries");
                let r3 = chunks.next().expect("work has 5n entries");
                let r4 = chunks.next().expect("work has 5n entries");
                let r5 = chunks.next().expect("work has 5n entries");
                // If eigenvalues j and j-1 are too close, add a relative perturbation.
                if jblk > 1 {
                    let eps1 = (eps * xj).abs();
                    let pertol = ten * eps1;
                    let sep = xj - xjm;
                    if sep < pertol {
                        xj = xjm + pertol;
                    }
                }
                let mut its = 0;
                let mut nrmchk = 0;
                // Get random starting vector.
                let mut vv = vector(&v[..blksiz]);
                larnv(2, &mut iseed, blksiz as i32, &mut vv);
                v[..blksiz].copy_from_slice(&vv.get_data()[..blksiz]);
                // Copy the matrix T so it won't be destroyed in factorization.
                r4[..blksiz].copy_from_slice(&dv[b1 - 1..b1 - 1 + blksiz]);
                r2[1..blksiz].copy_from_slice(&ev[b1 - 1..b1 - 1 + blksiz - 1]);
                r3[..blksiz - 1].copy_from_slice(&ev[b1 - 1..b1 - 1 + blksiz - 1]);
                let mut tol = zero;
                lagtf(
                    blksiz as i32,
                    &mut r4[..blksiz],
                    xj,
                    &mut r2[1..blksiz],
                    &mut r3[..blksiz - 1],
                    tol,
                    &mut r5[..blksiz],
                    &mut ind[..blksiz],
                    eps_rel,
                )?;
                // Update iteration count and check for convergence.
                loop {
                    its += 1;
                    if its > MAXITS {
                        // Failed to converge in MAXITS iterations.
                        info += 1;
                        ifl[info as usize - 1] = j as i32;
                        break;
                    }
                    // Normalize and scale the righthand side vector Pb.
                    let jmax = idamax(&v[..blksiz]);
                    let scl = R::from(blksiz as i32).expect("fits")
                        * onenrm
                        * eps.gmax(r4[blksiz - 1].abs())
                        / v[jmax - 1].abs();
                    for x in &mut v[..blksiz] {
                        *x = scl * *x;
                    }
                    // Solve the system LU = Pb.
                    lagts(
                        -1,
                        blksiz as i32,
                        &r4[..blksiz],
                        &r2[1..blksiz],
                        &r3[..blksiz - 1],
                        &r5[..blksiz],
                        &ind[..blksiz],
                        &mut v[..blksiz],
                        &mut tol,
                        eps_rel,
                        safmin,
                    )?;
                    // Reorthogonalize by modified Gram-Schmidt if eigenvalues are close enough.
                    if jblk != 1 {
                        if (xj - xjm).abs() > ortol {
                            gpind = j;
                        }
                        if gpind != j {
                            for i in gpind..j {
                                if complex {
                                    let mut ztr = zero;
                                    for jr in 1..=blksiz {
                                        ztr = ztr
                                            + v[jr - 1]
                                                * zd[(b1 - 1 + jr - 1) + (i - 1) * ldzu]
                                                    .real_part();
                                    }
                                    for jr in 1..=blksiz {
                                        v[jr - 1] = v[jr - 1]
                                            - ztr
                                                * zd[(b1 - 1 + jr - 1) + (i - 1) * ldzu]
                                                    .real_part();
                                    }
                                } else {
                                    let mut dot = zero;
                                    for jr in 0..blksiz {
                                        dot = dot
                                            + v[jr]
                                                * zd[(b1 - 1 + jr) + (i - 1) * ldzu].real_part();
                                    }
                                    let ztr = -dot;
                                    if ztr != zero {
                                        for jr in 0..blksiz {
                                            v[jr] = v[jr]
                                                + ztr
                                                    * zd[(b1 - 1 + jr) + (i - 1) * ldzu]
                                                        .real_part();
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Check the infinity norm of the iterate.
                    let jmax = idamax(&v[..blksiz]);
                    let nrm = v[jmax - 1].abs();
                    // Continue for additional iterations after norm reaches stopping criterion.
                    if nrm < dtpcrt {
                        continue;
                    }
                    nrmchk += 1;
                    if nrmchk < EXTRA + 1 {
                        continue;
                    }
                    break;
                }
                // Accept iterate as jth eigenvector.
                let vq = vector(&v[..blksiz]);
                let mut scl = one / nrm2(blksiz as i32, &vq, 1);
                let jmax = idamax(&v[..blksiz]);
                if v[jmax - 1] < zero {
                    scl = -scl;
                }
                for x in &mut v[..blksiz] {
                    *x = scl * *x;
                }
            }
            // Store the eigenvector in Z (the block-1 case reaches here with WORK(1) = 1).
            for i in 1..=nu {
                zd[(i - 1) + (j - 1) * ldzu] = T::zero();
            }
            for i in 1..=blksiz {
                zd[(b1 + i - 2) + (j - 1) * ldzu] = T::from_real(wk[i - 1]);
            }
            // Save the shift to check eigenvalue spacing at next iteration.
            xjm = xj;
        }
    }
    Ok(info)
}
