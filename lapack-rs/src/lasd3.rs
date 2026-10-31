//! Finds all the square roots of the roots of the secular equation and
//! updates the singular vectors, for the divide-and-conquer SVD.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lasd3` finds all the square roots of the roots of the secular equation,
//! as defined by the values in `dsigma` and `z`. It makes the appropriate
//! calls to [`crate::lasd4`] and then updates the singular vectors by
//! matrix multiplication. It is called from [`crate::lasd1`].
//!
//! # Arguments
//! - `nl`, `nr`: The row dimensions of the upper and lower blocks, `>= 1`.
//! - `sqre`: `0` if the lower block is `nr` by `nr`; `1` if it is `nr` by
//!   `nr + 1`.
//! - `k`: The size of the secular equation, `1 <= k <= n`.
//! - `d`: `[out]` - the `k` updated singular values.
//! - `q`, `ldq`: Workspace of `ldq >= k` rows and `k` columns.
//! - `dsigma`: The `k` old singular values (the first is zero).
//! - `u`, `ldu`: `[out]` - the left singular vectors, `n` by `n`.
//! - `u2`, `ldu2`: The `n` by `n` output of [`crate::lasd2`].
//! - `vt`, `ldvt`: `[out]` - the transposed right singular vectors, `m` by
//!   `m`; also used as workspace on entry.
//! - `vt2`, `ldvt2`: The `m` by `m` output of [`crate::lasd2`].
//! - `idxc`, `ctot`: The column permutation and per-type column counts from
//!   [`crate::lasd2`].
//! - `z`: The first components of the updating vector; on exit the updated
//!   vector.
//!
//! # Returns
//! `Ok(0)` on success, `Ok(info)` with `info > 0` if the singular value `info`
//! failed to converge in [`crate::lasd4`] (a numerical outcome).
//!
//! # Errors
//! Validates `nl` (1), `nr` (2), `sqre` (3), `k` (4), `ldq` (7), `ldu` (10),
//! `ldu2` (12), `ldvt` (14) and `ldvt2` (16); as in the reference the
//! leading-dimension and `k` checks take precedence over the size checks.
//!
//! # Note
//! The reference's matrix products act on sub-blocks of `u2`, `q`, `vt2`; each
//! one is copied out, multiplied with the crate's `gemm` and copied back.
//! This function is part of the LAPACK library.

use fortran_array::prelude::*;

use crate::blas::gemm::{dgemm, sgemm};
use crate::blas::nrm2::{dnrm2, snrm2};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::{block, put_block};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lascl::scale_range;
use crate::lasd4::{dlasd4, slasd4};
use crate::options::Trans;
use crate::sterf::sign;

type GemmFn<R> = fn(
    Trans,
    Trans,
    i32,
    i32,
    i32,
    R,
    &FortranArray<R>,
    i32,
    &FortranArray<R>,
    i32,
    R,
    &mut FortranArray<R>,
    i32,
) -> Result<()>;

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
    gemm: GemmFn<R>,
    lasd4: Lasd4Fn<R>,
}

macro_rules! lasd3_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $nrm2:ident, $gemm:ident, $lasd4:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            nl: i32,
            nr: i32,
            sqre: i32,
            k: i32,
            d: &mut FortranArray<$r>,
            q: &mut FortranArray<$r>,
            ldq: i32,
            dsigma: &FortranArray<$r>,
            u: &mut FortranArray<$r>,
            ldu: i32,
            u2: &FortranArray<$r>,
            ldu2: i32,
            vt: &mut FortranArray<$r>,
            ldvt: i32,
            vt2: &mut FortranArray<$r>,
            ldvt2: i32,
            idxc: &FortranArray<i32>,
            ctot: &FortranArray<i32>,
            z: &mut FortranArray<$r>,
        ) -> Result<i32> {
            let kit = Kit {
                safmin: $lam(MachineParam::SafeMin),
                nrm2: $nrm2,
                gemm: $gemm,
                lasd4: $lasd4,
            };
            lasd3(
                nl, nr, sqre, k, d, q, ldq, dsigma, u, ldu, u2, ldu2, vt, ldvt, vt2, ldvt2, idxc,
                ctot, z, &kit,
            )
        }
    };
}

lasd3_wrapper!(
    /// Real Single Precision implementation of `lasd3`
    slasd3,
    f32,
    slamch,
    snrm2,
    sgemm,
    slasd4
);
lasd3_wrapper!(
    /// Real Double Precision implementation of `lasd3`
    dlasd3,
    f64,
    dlamch,
    dnrm2,
    dgemm,
    dlasd4
);

/// `C := A*B + beta*C` on the column-major blocks `A` (`m x kk` at 0-based
/// `aoff`, leading dimension `lda`), `B` (`kk x n` at `boff`) and `C`
/// (`m x n` at `coff`), each possibly part of a bigger matrix.
#[allow(
    clippy::too_many_arguments,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap
)]
fn gemm_blk<R: RealScalar>(
    kit: &Kit<R>,
    (m, n, kk): (i32, i32, i32),
    (a, aoff, lda): (&[R], usize, i32),
    (b, boff, ldb): (&[R], usize, i32),
    beta: R,
    (c, coff, ldc): (&mut [R], usize, i32),
) -> Result<()> {
    let (mu, nu, ku) = (m as usize, n as usize, kk as usize);
    let (a_blk, b_blk) = if ku == 0 {
        (
            FortranArray::new(&[R::zero()], &[1, 1]),
            FortranArray::new(&[R::zero()], &[1, 1]),
        )
    } else {
        (
            block(a, aoff, lda as usize, mu, ku),
            block(b, boff, ldb as usize, ku, nu),
        )
    };
    let mut c_blk = block(c, coff, ldc as usize, mu, nu);
    (kit.gemm)(
        Trans::NoTranspose,
        Trans::NoTranspose,
        m,
        n,
        kk,
        R::one(),
        &a_blk,
        m.max(1),
        &b_blk,
        kk.max(1),
        beta,
        &mut c_blk,
        m.max(1),
    )?;
    put_block(c, coff, ldc as usize, mu, nu, &c_blk);
    Ok(())
}

#[allow(
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::similar_names
)]
fn lasd3<R: RealScalar>(
    nl: i32,
    nr: i32,
    sqre: i32,
    k: i32,
    d: &mut FortranArray<R>,
    q: &mut FortranArray<R>,
    ldq: i32,
    dsigma: &FortranArray<R>,
    u: &mut FortranArray<R>,
    ldu: i32,
    u2: &FortranArray<R>,
    ldu2: i32,
    vt: &mut FortranArray<R>,
    ldvt: i32,
    vt2: &mut FortranArray<R>,
    ldvt2: i32,
    idxc: &FortranArray<i32>,
    ctot: &FortranArray<i32>,
    z: &mut FortranArray<R>,
    kit: &Kit<R>,
) -> Result<i32> {
    let n = nl + nr + 1;
    let m = n + sqre;
    let nlp1 = nl + 1;
    let nlp2 = nl + 2;

    // Test the input parameters.
    if k < 1 || k > n {
        return Err(LapackError::invalid_argument(
            4,
            "K must satisfy 1 <= K <= N",
        ));
    }
    if ldq < k {
        return Err(LapackError::invalid_argument(7, "LDQ must be at least K"));
    }
    if ldu < n {
        return Err(LapackError::invalid_argument(10, "LDU must be at least N"));
    }
    if ldu2 < n {
        return Err(LapackError::invalid_argument(12, "LDU2 must be at least N"));
    }
    if ldvt < m {
        return Err(LapackError::invalid_argument(14, "LDVT must be at least M"));
    }
    if ldvt2 < m {
        return Err(LapackError::invalid_argument(
            16,
            "LDVT2 must be at least M",
        ));
    }
    if nl < 1 {
        return Err(LapackError::invalid_argument(1, "NL must be at least 1"));
    }
    if nr < 1 {
        return Err(LapackError::invalid_argument(2, "NR must be at least 1"));
    }
    if !(0..=1).contains(&sqre) {
        return Err(LapackError::invalid_argument(3, "SQRE must be 0 or 1"));
    }

    let (zero, one) = (R::zero(), R::one());

    // Quick return if possible.
    if k == 1 {
        let z1: R = z[1_i32];
        d[1_i32] = z1.abs();
        for i in 1..=m {
            let v: R = vt2[(1_i32, i)];
            vt[(1_i32, i)] = v;
        }
        if z1 > zero {
            for i in 1..=n {
                let v: R = u2[(i, 1_i32)];
                u[(i, 1_i32)] = v;
            }
        } else {
            for i in 1..=n {
                let v: R = u2[(i, 1_i32)];
                u[(i, 1_i32)] = -v;
            }
        }
        return Ok(0);
    }

    // Keep a copy of Z.
    for i in 1..=k {
        let v: R = z[i];
        q[(i, 1_i32)] = v;
    }

    // Normalize Z.
    let mut rho = (kit.nrm2)(k, z, 1);
    scale_range(z, 1, k, rho, one, kit.safmin);
    rho *= rho;

    // Find the new singular values.
    let ku = k as usize;
    for j in 1..=k {
        let col = (j - 1) as usize;
        let ucol = (ldu as usize) * col;
        let vcol = (ldvt as usize) * col;
        let mut delta = FortranArray::new(&u.get_data()[ucol..ucol + ku], &[ku]);
        let mut work = FortranArray::new(&vt.get_data()[vcol..vcol + ku], &[ku]);
        let (sigma, info) = (kit.lasd4)(k, j, dsigma, z, &mut delta, rho, &mut work);
        u.get_data_mut()[ucol..ucol + ku].copy_from_slice(delta.get_data());
        vt.get_data_mut()[vcol..vcol + ku].copy_from_slice(work.get_data());
        d[j] = sigma;

        // If the zero finder fails, report the convergence failure.
        if info != 0 {
            return Ok(info);
        }
    }

    // Compute updated Z.
    for i in 1..=k {
        let (uik, vik): (R, R) = (u[(i, k)], vt[(i, k)]);
        let mut zi = uik * vik;
        let dsi: R = dsigma[i];
        for j in 1..i {
            let (uij, vij, dsj): (R, R, R) = (u[(i, j)], vt[(i, j)], dsigma[j]);
            zi *= uij * vij / (dsi - dsj) / (dsi + dsj);
        }
        for j in i..k {
            let (uij, vij, dsj): (R, R, R) = (u[(i, j)], vt[(i, j)], dsigma[j + 1]);
            zi *= uij * vij / (dsi - dsj) / (dsi + dsj);
        }
        let qi1: R = q[(i, 1_i32)];
        z[i] = sign(zi.abs().sqrt(), qi1);
    }

    // Compute left singular vectors of the modified diagonal matrix, and
    // store related information for the right singular vectors.
    for i in 1..=k {
        let (z1, u1i, v1i): (R, R, R) = (z[1_i32], u[(1_i32, i)], vt[(1_i32, i)]);
        vt[(1_i32, i)] = z1 / u1i / v1i;
        u[(1_i32, i)] = -one;
        for j in 2..=k {
            let (zj, uji, vji, dsj): (R, R, R, R) = (z[j], u[(j, i)], vt[(j, i)], dsigma[j]);
            let v = zj / uji / vji;
            vt[(j, i)] = v;
            u[(j, i)] = dsj * v;
        }
        let ucol = (ldu as usize) * ((i - 1) as usize);
        let ui = FortranArray::new(&u.get_data()[ucol..ucol + ku], &[ku]);
        let temp = (kit.nrm2)(k, &ui, 1);
        let u1: R = u[(1_i32, i)];
        q[(1_i32, i)] = u1 / temp;
        for j in 2..=k {
            let jc: i32 = idxc[j];
            let v: R = u[(jc, i)];
            q[(j, i)] = v / temp;
        }
    }

    // Update the left singular vector matrix.
    let c1: i32 = ctot[1_i32];
    let c2: i32 = ctot[2_i32];
    let c3: i32 = ctot[3_i32];
    let ld = |x: i32, y: i32, l: i32| -> usize { ((x - 1) + (y - 1) * l) as usize };
    let skip_nl_nr = k == 2;
    if skip_nl_nr {
        gemm_blk(
            kit,
            (n, k, k),
            (u2.get_data(), 0, ldu2),
            (q.get_data(), 0, ldq),
            zero,
            (u.get_data_mut(), 0, ldu),
        )?;
    } else {
        if c1 > 0 {
            gemm_blk(
                kit,
                (nl, k, c1),
                (u2.get_data(), ld(1, 2, ldu2), ldu2),
                (q.get_data(), ld(2, 1, ldq), ldq),
                zero,
                (u.get_data_mut(), 0, ldu),
            )?;
            if c3 > 0 {
                let ktemp = 2 + c1 + c2;
                gemm_blk(
                    kit,
                    (nl, k, c3),
                    (u2.get_data(), ld(1, ktemp, ldu2), ldu2),
                    (q.get_data(), ld(ktemp, 1, ldq), ldq),
                    one,
                    (u.get_data_mut(), 0, ldu),
                )?;
            }
        } else if c3 > 0 {
            let ktemp = 2 + c1 + c2;
            gemm_blk(
                kit,
                (nl, k, c3),
                (u2.get_data(), ld(1, ktemp, ldu2), ldu2),
                (q.get_data(), ld(ktemp, 1, ldq), ldq),
                zero,
                (u.get_data_mut(), 0, ldu),
            )?;
        } else {
            for j in 1..=k {
                for i in 1..=nl {
                    let v: R = u2[(i, j)];
                    u[(i, j)] = v;
                }
            }
        }
        for j in 1..=k {
            let v: R = q[(1_i32, j)];
            u[(nlp1, j)] = v;
        }
        let ktemp = 2 + c1;
        let ctemp = c2 + c3;
        gemm_blk(
            kit,
            (nr, k, ctemp),
            (u2.get_data(), ld(nlp2, ktemp, ldu2), ldu2),
            (q.get_data(), ld(ktemp, 1, ldq), ldq),
            zero,
            (u.get_data_mut(), ld(nlp2, 1, ldu), ldu),
        )?;
    }

    // Compute the right singular vector matrix.
    for i in 1..=k {
        let vcol = (ldvt as usize) * ((i - 1) as usize);
        let vi = FortranArray::new(&vt.get_data()[vcol..vcol + ku], &[ku]);
        let temp = (kit.nrm2)(k, &vi, 1);
        let v1: R = vt[(1_i32, i)];
        q[(i, 1_i32)] = v1 / temp;
        for j in 2..=k {
            let jc: i32 = idxc[j];
            let v: R = vt[(jc, i)];
            q[(i, j)] = v / temp;
        }
    }

    // Update the right singular vector matrix.
    if k == 2 {
        gemm_blk(
            kit,
            (k, m, k),
            (q.get_data(), 0, ldq),
            (vt2.get_data(), 0, ldvt2),
            zero,
            (vt.get_data_mut(), 0, ldvt),
        )?;
        return Ok(0);
    }
    let ktemp = 1 + c1;
    gemm_blk(
        kit,
        (k, nlp1, ktemp),
        (q.get_data(), 0, ldq),
        (vt2.get_data(), 0, ldvt2),
        zero,
        (vt.get_data_mut(), 0, ldvt),
    )?;
    let ktemp = 2 + c1 + c2;
    if ktemp <= ldvt2 {
        gemm_blk(
            kit,
            (k, nlp1, c3),
            (q.get_data(), ld(1, ktemp, ldq), ldq),
            (vt2.get_data(), ld(ktemp, 1, ldvt2), ldvt2),
            one,
            (vt.get_data_mut(), 0, ldvt),
        )?;
    }
    let ktemp = c1 + 1;
    let nrp1 = nr + sqre;
    if ktemp > 1 {
        for i in 1..=k {
            let v: R = q[(i, 1_i32)];
            q[(i, ktemp)] = v;
        }
        for i in nlp2..=m {
            let v: R = vt2[(1_i32, i)];
            vt2[(ktemp, i)] = v;
        }
    }
    let ctemp = 1 + c2 + c3;
    gemm_blk(
        kit,
        (k, nrp1, ctemp),
        (q.get_data(), ld(1, ktemp, ldq), ldq),
        (vt2.get_data(), ld(ktemp, nlp2, ldvt2), ldvt2),
        zero,
        (vt.get_data_mut(), ld(1, nlp2, ldvt), ldvt),
    )?;
    Ok(0)
}
