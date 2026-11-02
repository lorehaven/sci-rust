//! Finds the square roots of the roots of the secular equation, and the
//! updated singular vector components, as used by the divide-and-conquer
//! SVD.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasd8` finds the square roots of the roots of the secular equation, as
//! defined by the values in `dsigma` and `z`, using [`crate::lasd4`], and
//! then also updates the singular vector components `vf` and `vl` (the first
//! and last components of the right singular vectors) of the merged problem.
//! It makes the appropriate calls to `lasd4` and then stores the new
//! singular values in `d` and the distance data in `difl`/`difr`.
//!
//! # Arguments
//! - `icompq`: `0` computes the singular values only; `1` also computes the
//!   singular vector components `vf`/`vl`, and `difr(:, 2)`.
//! - `k`: The number of terms in the rational function to be solved.
//!   `k >= 1`.
//! - `d`: `[out]` - the `k` updated singular values.
//! - `z`: `[in,out]` - the first `k` components of the updating vector; on
//!   exit the components of the updated vector (unit norm scaled).
//! - `vf`, `vl`: `[in,out]` - the first and last components of the singular
//!   vectors, dimension `k`.
//! - `difl`: `[out]` - `difl(i) = d(i) - dsigma(i)`, dimension `k`.
//! - `difr`: `[out]` - `lddifr` by 2 if `icompq == 1` (and `lddifr` by 1
//!   otherwise): the distances to the next singular value.
//! - `lddifr`: Leading dimension of `difr`, `>= k`.
//! - `dsigma`: The poles of the secular equation, dimension `k`.
//! - `work`: Workspace, dimension `3*k`.
//!
//! # Errors
//! Validates `icompq` (1), `k` (2) and `lddifr` (9).
//!
//! # Returns
//! `Ok(0)` on success; `Ok(1)` if a singular value did not converge in
//! [`crate::lasd4`] (a numerical outcome).
//!
//! # Note
//! `work` is used as the reference lays it out - three consecutive `k`-vectors
//! - and the quirk that `difr(k, 1) = -work(k + 1)` reads the first element of
//! the *second* vector is reproduced. `lasd4` is given windows into `work`
//! (copied out and back). This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::dot::{ddot, sdot};
use crate::blas::nrm2::{dnrm2, snrm2};
use crate::error::{LapackError, Result};
use crate::lamc3::{dlamc3, slamc3};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lascl::scale_range;
use crate::lasd4::{dlasd4, slasd4};
use crate::sterf::sign;

type Lasd4Fn<R> = fn(
    i32,
    i32,
    &FortranArray<R>,
    &FortranArray<R>,
    &mut FortranArray<R>,
    R,
    &mut FortranArray<R>,
) -> (R, i32);

struct Kit<R: RealScalar> {
    safmin: R,
    nrm2: fn(i32, &FortranArray<R>, i32) -> R,
    dot: fn(i32, &FortranArray<R>, i32, &FortranArray<R>, i32) -> R,
    lamc3: fn(R, R) -> R,
    lasd4: Lasd4Fn<R>,
}

macro_rules! lasd8_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $nrm2:ident, $dot:ident, $lamc3:ident, $lasd4:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            icompq: i32,
            k: i32,
            d: &mut FortranArray<$r>,
            z: &mut FortranArray<$r>,
            vf: &mut FortranArray<$r>,
            vl: &mut FortranArray<$r>,
            difl: &mut FortranArray<$r>,
            difr: &mut FortranArray<$r>,
            lddifr: i32,
            dsigma: &FortranArray<$r>,
            work: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = Kit {
                safmin: $lam(MachineParam::SafeMin),
                nrm2: $nrm2,
                dot: $dot,
                lamc3: $lamc3,
                lasd4: $lasd4,
            };
            lasd8(icompq, k, d, z, vf, vl, difl, difr, lddifr, dsigma, work, &kit)
        }
    };
}

lasd8_wrapper!(
    /// Real Single Precision implementation of `lasd8`
    slasd8,
    f32,
    slamch,
    snrm2,
    sdot,
    slamc3,
    slasd4
);
lasd8_wrapper!(
    /// Real Double Precision implementation of `lasd8`
    dlasd8,
    f64,
    dlamch,
    dnrm2,
    ddot,
    dlamc3,
    dlasd4
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn lasd8<R: RealScalar>(
    icompq: i32,
    k: i32,
    d: &mut FortranArray<R>,
    z: &mut FortranArray<R>,
    vf: &mut FortranArray<R>,
    vl: &mut FortranArray<R>,
    difl: &mut FortranArray<R>,
    difr: &mut FortranArray<R>,
    lddifr: i32,
    dsigma: &FortranArray<R>,
    work: &mut FortranArray<R>,
    kit: &Kit<R>,
) -> Result<i32> {
    // Test the input parameters.
    if !(0..=1).contains(&icompq) {
        return Err(LapackError::invalid_argument(1, "ICOMPQ must be 0 or 1"));
    }
    if k < 1 {
        return Err(LapackError::invalid_argument(2, "K must be at least 1"));
    }
    if lddifr < k {
        return Err(LapackError::invalid_argument(
            9,
            "LDDIFR must be at least K",
        ));
    }
    let one = R::one();
    // `DIFR(LDDIFR, *)` as the routine declares it: with `icompq = 0` the caller's array has
    // `k` entries, with `icompq = 1` two columns of `lddifr`.
    let ldd = lddifr.unsigned_abs() as usize;
    let mut difr = MatMut::new(difr.get_data_mut(), ldd, ldd, 2);

    // Quick return if possible.
    if k == 1 {
        let z1: R = z[1_i32];
        d[1_i32] = z1.abs();
        let d1: R = d[1_i32];
        difl[1_i32] = d1;
        if icompq == 1 {
            difl[2_i32] = one;
            difr[(1_i32, 2_i32)] = one;
        }
        return Ok(0);
    }

    // Book-keeping.
    let iwk1 = 1;
    let iwk2 = iwk1 + k;
    let iwk3 = iwk2 + k;
    let iwk2i = iwk2 - 1;
    let iwk3i = iwk3 - 1;

    // Normalize Z.
    let mut rho = (kit.nrm2)(k, z, 1);
    scale_range(z, 1, k, rho, one, kit.safmin);
    rho = rho * rho;

    // Initialize WORK(IWK3).
    for i in 0..k {
        work[iwk3 + i] = one;
    }

    // Compute the updated singular values, the arrays DIFL, DIFR, and the
    // updated Z.
    for j in 1..=k {
        let kk = k as usize;
        let mut delta = FortranArray::new(
            &work.get_data()[(iwk1 - 1) as usize..(iwk1 - 1) as usize + kk],
            &[kk],
        );
        let mut w2 = FortranArray::new(
            &work.get_data()[(iwk2 - 1) as usize..(iwk2 - 1) as usize + kk],
            &[kk],
        );
        let (sigma, info) = (kit.lasd4)(k, j, dsigma, z, &mut delta, rho, &mut w2);
        work.get_data_mut()[(iwk1 - 1) as usize..(iwk1 - 1) as usize + kk]
            .copy_from_slice(delta.get_data());
        work.get_data_mut()[(iwk2 - 1) as usize..(iwk2 - 1) as usize + kk]
            .copy_from_slice(w2.get_data());
        d[j] = sigma;

        // If the zero finder fails, report the convergence failure.
        if info != 0 {
            return Ok(info);
        }

        // Compute the components of the updated Z.
        let (wj, wi2): (R, R) = (work[j], work[iwk2i + j]);
        let w3: R = work[iwk3i + j];
        work[iwk3i + j] = w3 * wj * wi2;
        difl[j] = -wj;
        let wj1: R = work[j + 1];
        difr[(j, 1_i32)] = -wj1;
        for i in 1..j {
            let (w3, wi, wi2): (R, R, R) = (work[iwk3i + i], work[i], work[iwk2i + i]);
            let (si, sj): (R, R) = (dsigma[i], dsigma[j]);
            work[iwk3i + i] = w3 * wi * wi2 / (si - sj) / (si + sj);
        }
        for i in (j + 1)..=k {
            let (w3, wi, wi2): (R, R, R) = (work[iwk3i + i], work[i], work[iwk2i + i]);
            let (si, sj): (R, R) = (dsigma[i], dsigma[j]);
            work[iwk3i + i] = w3 * wi * wi2 / (si - sj) / (si + sj);
        }
    }

    // Compute updated Z.
    for i in 1..=k {
        let (w3, zi): (R, R) = (work[iwk3i + i], z[i]);
        z[i] = sign(w3.abs().sqrt(), zi);
    }

    // Update VF and VL.
    for j in 1..=k {
        let diflj: R = difl[j];
        let dj: R = d[j];
        let dsigj = -dsigma[j];
        let mut difrj = R::zero();
        let mut dsigjp = R::zero();
        if j < k {
            let dr: R = difr[(j, 1_i32)];
            difrj = -dr;
            let ds: R = dsigma[j + 1];
            dsigjp = -ds;
        }
        let (zj, sj): (R, R) = (z[j], dsigma[j]);
        work[j] = -zj / diflj / (sj + dj);
        for i in 1..j {
            let (zi, si): (R, R) = (z[i], dsigma[i]);
            work[i] = zi / ((kit.lamc3)(si, dsigj) - diflj) / (si + dj);
        }
        for i in (j + 1)..=k {
            let (zi, si): (R, R) = (z[i], dsigma[i]);
            work[i] = zi / ((kit.lamc3)(si, dsigjp) + difrj) / (si + dj);
        }
        let wv = FortranArray::new(&work.get_data()[..k as usize], &[k as usize]);
        let temp = (kit.nrm2)(k, &wv, 1);
        work[iwk2i + j] = (kit.dot)(k, &wv, 1, vf, 1) / temp;
        work[iwk3i + j] = (kit.dot)(k, &wv, 1, vl, 1) / temp;
        if icompq == 1 {
            difr[(j, 2_i32)] = temp;
        }
    }

    for i in 0..k {
        let (a, b): (R, R) = (work[iwk2 + i], work[iwk3 + i]);
        vf[1 + i] = a;
        vl[1 + i] = b;
    }
    Ok(0)
}
