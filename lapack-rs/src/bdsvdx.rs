//! Computes the singular value decomposition of a real bidiagonal matrix,
//! selected singular values and vectors.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `bdsvdx` computes the singular values and, optionally, the singular
//! vectors of a real `n` by `n` (upper or lower) bidiagonal matrix `B`:
//! all of them, those in the half-open interval `[vl, vu)`, or the
//! `il`-th through `iu`-th largest. It forms the Golub-Kahan symmetric
//! tridiagonal matrix (the `2n` by `2n` permuted `[0 Bᵀ; B 0]`) and calls
//! [`crate::stevx`] on its irreducible blocks. The forms are `sbdsvdx` and
//! `dbdsvdx`.
//!
//! # Arguments
//! - `uplo`: Whether `B` is upper or lower bidiagonal.
//! - `jobz`: [`EigJob::NoVectors`] singular values only; [`EigJob::Vectors`]
//!   also the vectors, stacked as `Z = [U; V]` (`2n` rows).
//! - `range`, `n`, `d`, `e`, `vl`, `vu`, `il`, `iu`: As in the reference
//!   (`d` and `e` are overwritten: tiny entries are flushed to zero).
//! - `ns`: `[out]` the number of singular values found.
//! - `s`: `[out]` the singular values in decreasing order.
//! - `z`, `ldz`: `[out]` the singular vectors (`ldz >= 2n` with vectors).
//! - `work` (`14n`), `iwork` (`12n`): Workspace.
//!
//! # Errors
//! Validates, with the reference's `INFO` numbering: `n` (-4), `vl` (-7),
//! `vu` (-8), `il` (-9), `iu` (-10) and `ldz` (-14).
//!
//! # Returns
//! `Ok(0)` on success; a positive `info` from `stevx`, or `2n + 1` if a
//! singular-vector component vanished.

#![allow(
    clippy::assign_op_pattern,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cognitive_complexity,
    clippy::collapsible_if,
    clippy::float_cmp,
    clippy::if_same_then_else,
    clippy::manual_is_multiple_of,
    clippy::many_single_char_names,
    clippy::needless_pass_by_ref_mut,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    unused_assignments,
    unused_variables
)]

use fortran_array::prelude::*;

use crate::blas::nrm2::{dnrm2, snrm2};
use crate::error::{LapackError, Result};
use crate::helpers::blocks::vector;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::options::{EigJob, EigRange, Uplo};
use crate::stevx::{dstevx, sstevx};

type Fa<T> = FortranArray<T>;

macro_rules! bdsvdx_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $lamch:ident, $stevx:ident, $nrm2:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            uplo: Uplo,
            jobz: EigJob,
            range: EigRange,
            n: i32,
            d: &mut FortranArray<$t>,
            e: &mut FortranArray<$t>,
            vl: $t,
            vu: $t,
            il: i32,
            iu: i32,
            ns: &mut i32,
            s: &mut FortranArray<$t>,
            z: &mut FortranArray<$t>,
            ldz: i32,
            work: &mut FortranArray<$t>,
            iwork: &mut FortranArray<i32>,
        ) -> Result<i32> {
            bdsvdx::<$t>(
                uplo, jobz, range, n, d, e, vl, vu, il, iu, ns, s, z, ldz, work, iwork,
                (
                    $lamch(MachineParam::SafeMin),
                    $lamch(MachineParam::Precision),
                    $lamch(MachineParam::Eps),
                ),
                $stevx, $nrm2,
            )
        }
    };
}

bdsvdx_wrapper!(
    /// Real Single Precision implementation of bdsvdx
    sbdsvdx,
    f32,
    slamch,
    sstevx,
    snrm2
);
bdsvdx_wrapper!(
    /// Real Double Precision implementation of bdsvdx
    dbdsvdx,
    f64,
    dlamch,
    dstevx,
    dnrm2
);

fn sign<R: RealScalar>(mag: R, s: R) -> R {
    if s.is_sign_negative() {
        -mag.abs()
    } else {
        mag.abs()
    }
}

/// `idamax` over `n` entries at stride 1 (1-based result).
fn idamax<R: RealScalar>(x: &[R]) -> usize {
    let mut best = 0;
    let mut m = x[0].abs();
    for (i, v) in x.iter().enumerate().skip(1) {
        if v.abs() > m {
            best = i;
            m = v.abs();
        }
    }
    best + 1
}

fn dot2<R: RealScalar>(n: usize, z: &[R], a: usize, b: usize) -> R {
    let mut s = R::zero();
    for k in 0..n {
        s = s + z[a + 2 * k] * z[b + 2 * k];
    }
    s
}

fn bdsvdx<R: RealScalar + Number>(
    uplo: Uplo,
    jobz: EigJob,
    range: EigRange,
    n: i32,
    d: &mut Fa<R>,
    e: &mut Fa<R>,
    vl: R,
    vu: R,
    il: i32,
    iu: i32,
    ns_out: &mut i32,
    s: &mut Fa<R>,
    z: &mut Fa<R>,
    ldz: i32,
    work: &mut Fa<R>,
    iwork: &mut Fa<i32>,
    (safmin, ulp, eps): (R, R, R),
    stevx: fn(
        EigJob,
        EigRange,
        i32,
        &mut Fa<R>,
        &mut Fa<R>,
        R,
        R,
        i32,
        i32,
        R,
        &mut i32,
        &mut Fa<R>,
        &mut Fa<R>,
        i32,
        &mut Fa<R>,
        &mut Fa<i32>,
        &mut Fa<i32>,
    ) -> Result<i32>,
    nrm2: fn(i32, &Fa<R>, i32) -> R,
) -> Result<i32> {
    let (zero, one) = (R::zero(), R::one());
    let two = one + one;
    let ten = R::from(10.0_f64).expect("representable");
    let hndrd = R::from(100.0_f64).expect("representable");
    let meigth = R::from(-0.125_f64).expect("representable");
    let fudge = two;
    let allsv = range == EigRange::All;
    let valsv = range == EigRange::Value;
    let indsv = range == EigRange::Index;
    let wantz = jobz == EigJob::Vectors;
    let lower = uplo == Uplo::Lower;
    if n < 0 {
        return Err(LapackError::invalid_argument(4, "N must be non-negative"));
    }
    if n > 0 {
        if valsv {
            if vl < zero {
                return Err(LapackError::invalid_argument(7, "VL must be non-negative"));
            }
            if vu <= vl {
                return Err(LapackError::invalid_argument(8, "VU must exceed VL"));
            }
        } else if indsv {
            if il < 1 || il > 1.max(n) {
                return Err(LapackError::invalid_argument(
                    9,
                    "IL must be in 1..=max(1, N)",
                ));
            }
            if iu < n.min(il) || iu > n {
                return Err(LapackError::invalid_argument(
                    10,
                    "IU must be in min(N, IL)..=N",
                ));
            }
        }
    }
    if ldz < 1 || (wantz && ldz < n * 2) {
        return Err(LapackError::invalid_argument(
            14,
            "LDZ must be at least 2*N",
        ));
    }
    *ns_out = 0;
    if n == 0 {
        return Ok(0);
    }
    let nu = n as usize;
    let ldzu = ldz as usize;
    if nu == 1 {
        let d1 = d.get_data()[0];
        if allsv || indsv {
            *ns_out = 1;
            s.get_data_mut()[0] = d1.abs();
        } else if vl < d1.abs() && vu >= d1.abs() {
            *ns_out = 1;
            s.get_data_mut()[0] = d1.abs();
        }
        if wantz {
            z.get_data_mut()[0] = sign(one, d1);
            z.get_data_mut()[1] = one;
        }
        return Ok(0);
    }
    let abstol = two * safmin;
    let sqrt2 = two.sqrt();
    let ortol = ulp.sqrt();
    let tol = ten.max(hndrd.min(eps.powf(meigth))) * eps;
    let nf = R::from(n).expect("fits");
    let mut smax;
    {
        let dd = d.get_data();
        let ee = e.get_data();
        let i = idamax(&dd[..nu]);
        smax = dd[i - 1].abs();
        let i = idamax(&ee[..nu - 1]);
        smax = smax.max(ee[i - 1].abs());
    }
    let mut smin = d.get_data()[0].abs();
    if smin != zero {
        let mut mu = smin;
        for i in 2..=nu {
            mu = d.get_data()[i - 1].abs() * (mu / (mu + e.get_data()[i - 2].abs()));
            smin = smin.min(mu);
            if smin == zero {
                break;
            }
        }
    }
    smin = smin / nf.sqrt();
    let thresh = tol * smin;
    // Check for zeros in D and E (splits), i.e. subdiagonals.
    for i in 1..nu {
        if d.get_data()[i - 1].abs() <= thresh {
            d.get_data_mut()[i - 1] = zero;
        }
        if e.get_data()[i - 1].abs() <= thresh {
            e.get_data_mut()[i - 1] = zero;
        }
    }
    if d.get_data()[nu - 1].abs() <= thresh {
        d.get_data_mut()[nu - 1] = zero;
    }
    // Pointers for the Golub-Kahan matrix in WORK (1-based as in the reference).
    let idtgk = 1usize;
    let ietgk = idtgk + 2 * nu;
    let itemp = ietgk + 2 * nu;
    let mut iltgk = 0i32;
    let mut iutgk = 0i32;
    let mut vltgk = zero;
    let mut vutgk = zero;
    let rngvx;
    let wk_len = work.get_data().len();
    let zlen = z.get_data().len();
    let mut info = 0i32;
    let zero_z_cols = |z: &mut Fa<R>, rows: usize, cols: usize| {
        let zd = z.get_data_mut();
        for j in 0..cols {
            for i in 0..rows {
                zd[i + j * ldzu] = zero;
            }
        }
    };
    // Helper: DSTEVX on windows of WORK (d,e), S and Z.
    let call_stevx = |work: &mut Fa<R>,
                      s: &mut Fa<R>,
                      z: &mut Fa<R>,
                      jobz: EigJob,
                      rng: EigRange,
                      ntgk: usize,
                      dpos: usize,
                      epos: usize,
                      vlo: R,
                      vhi: R,
                      il: i32,
                      iu: i32,
                      spos: usize,
                      zpos: usize|
     -> Result<(i32, i32)> {
        let mut dw = vector(&work.get_data()[dpos - 1..dpos - 1 + ntgk]);
        let mut ew = vector(&work.get_data()[epos - 1..epos - 1 + ntgk]);
        let slen = s.get_data().len() - (spos - 1);
        let mut sw = FortranArray::new(&s.get_data()[spos - 1..], &[slen.max(1)]);
        let zt = &z.get_data()[zpos..];
        let cols = zt.len().div_ceil(ldzu).max(1);
        let mut buf = vec![zero; cols * ldzu];
        buf[..zt.len()].copy_from_slice(zt);
        let mut zw = FortranArray::new(&buf, &[ldzu, cols]);
        let mut wk = vector(&vec![zero; 5 * ntgk + 8]);
        let mut iw = FortranArray::new(&vec![0i32; 5 * ntgk + 8], &[5 * ntgk + 8]);
        let mut iff = FortranArray::new(&vec![0i32; ntgk + 1], &[ntgk + 1]);
        let mut nsl = 0;
        let inf = stevx(
            jobz,
            rng,
            ntgk as i32,
            &mut dw,
            &mut ew,
            vlo,
            vhi,
            il,
            iu,
            abstol,
            &mut nsl,
            &mut sw,
            &mut zw,
            ldz,
            &mut wk,
            &mut iw,
            &mut iff,
        )?;
        work.get_data_mut()[dpos - 1..dpos - 1 + ntgk].copy_from_slice(&dw.get_data()[..ntgk]);
        work.get_data_mut()[epos - 1..epos - 1 + ntgk].copy_from_slice(&ew.get_data()[..ntgk]);
        s.get_data_mut()[spos - 1..].copy_from_slice(&sw.get_data()[..slen]);
        let zl = zt.len();
        z.get_data_mut()[zpos..zpos + zl].copy_from_slice(&zw.get_data()[..zl]);
        Ok((nsl, inf))
    };
    let _ = (wk_len, zlen);

    if allsv {
        // All singular values: compute via index range 1..N (of the TGK matrix).
        rngvx = EigRange::Index;
        if wantz {
            zero_z_cols(z, nu * 2, nu + 1);
        }
    } else if valsv {
        rngvx = EigRange::Value;
        vltgk = -vu;
        vutgk = -vl;
        for v in &mut work.get_data_mut()[idtgk - 1..idtgk - 1 + 2 * nu] {
            *v = zero;
        }
        for k in 0..nu {
            work.get_data_mut()[ietgk - 1 + 2 * k] = d.get_data()[k];
        }
        for k in 0..nu - 1 {
            work.get_data_mut()[ietgk + 2 * k] = e.get_data()[k];
        }
        let (nsl, inf) = call_stevx(
            work,
            s,
            z,
            EigJob::NoVectors,
            EigRange::Value,
            nu * 2,
            idtgk,
            ietgk,
            vltgk,
            vutgk,
            iltgk,
            iltgk,
            1,
            0,
        )?;
        let _ = itemp;
        *ns_out = nsl;
        info = inf;
        if nsl == 0 {
            return Ok(info);
        } else if wantz {
            zero_z_cols(z, nu * 2, nsl as usize);
        }
    } else {
        iltgk = il;
        iutgk = iu;
        rngvx = EigRange::Value;
        for v in &mut work.get_data_mut()[idtgk - 1..idtgk - 1 + 2 * nu] {
            *v = zero;
        }
        for k in 0..nu {
            work.get_data_mut()[ietgk - 1 + 2 * k] = d.get_data()[k];
        }
        for k in 0..nu - 1 {
            work.get_data_mut()[ietgk + 2 * k] = e.get_data()[k];
        }
        let (nsl, inf) = call_stevx(
            work,
            s,
            z,
            EigJob::NoVectors,
            EigRange::Index,
            nu * 2,
            idtgk,
            ietgk,
            vltgk,
            vltgk,
            iltgk,
            iltgk,
            1,
            0,
        )?;
        *ns_out = nsl;
        info = inf;
        vltgk = s.get_data()[0] - fudge * smax * ulp * nf;
        for v in &mut work.get_data_mut()[idtgk - 1..idtgk - 1 + 2 * nu] {
            *v = zero;
        }
        for k in 0..nu {
            work.get_data_mut()[ietgk - 1 + 2 * k] = d.get_data()[k];
        }
        for k in 0..nu - 1 {
            work.get_data_mut()[ietgk + 2 * k] = e.get_data()[k];
        }
        let (nsl, inf) = call_stevx(
            work,
            s,
            z,
            EigJob::NoVectors,
            EigRange::Index,
            nu * 2,
            idtgk,
            ietgk,
            vutgk,
            vutgk,
            iutgk,
            iutgk,
            1,
            0,
        )?;
        *ns_out = nsl;
        info = inf;
        vutgk = s.get_data()[0] + fudge * smax * ulp * nf;
        vutgk = vutgk.min(zero);
        // If VLTGK=VUTGK, DSTEVX returns an error message, so if needed we
        // change VUTGK slightly.
        if vltgk == vutgk {
            vltgk = vltgk - tol;
        }
        if wantz {
            zero_z_cols(z, nu * 2, (iu - il + 1) as usize);
        }
    }

    // Initialize variables and pointers for S, Z, and WORK.
    let mut ns = 0usize;
    let mut nru = 0usize;
    let mut nrv = 0usize;
    let mut idbeg = 1usize;
    let mut isbeg = 1usize;
    let mut irowz = 1usize;
    let mut icolz = 1usize;
    let mut irowu = 2usize;
    let mut irowv = 1usize;
    let mut split = false;
    let mut sveq0 = false;
    for v in &mut s.get_data_mut()[..nu] {
        *v = zero;
    }
    work.get_data_mut()[ietgk + 2 * nu - 2] = zero; // WORK(IETGK+2*N-1)
    for v in &mut work.get_data_mut()[idtgk - 1..idtgk - 1 + 2 * nu] {
        *v = zero;
    }
    for k in 0..nu {
        work.get_data_mut()[ietgk - 1 + 2 * k] = d.get_data()[k];
    }
    for k in 0..nu - 1 {
        work.get_data_mut()[ietgk + 2 * k] = e.get_data()[k];
    }
    let wget = |w: &Fa<R>, i: usize| w.get_data()[i - 1];
    let mut ntgk_last = 0usize;
    let mut ieptr = 2usize;
    while ieptr <= nu * 2 {
        if wget(work, ietgk + ieptr - 1) == zero {
            // Split in E (this piece of B is square) or bottom of the matrix reached.
            let mut isplt = idbeg;
            let idend = ieptr - 1;
            let mut idptr = idbeg;
            while idptr <= idend {
                if wget(work, ietgk + idptr - 1) == zero {
                    // A zero on the diagonal of B.
                    if idptr == idbeg {
                        sveq0 = true;
                        if idbeg == idend {
                            nru = 1;
                            nrv = 1;
                        }
                    } else if idptr == idend {
                        sveq0 = true;
                        nru = (idend - isplt) / 2 + 1;
                        nrv = nru;
                        if isplt != idbeg {
                            nru += 1;
                        }
                    } else if isplt == idbeg {
                        nru = (idptr - idbeg) / 2;
                        nrv = nru + 1;
                    } else {
                        nru = (idptr - isplt) / 2 + 1;
                        nrv = nru;
                    }
                } else if idptr == idend {
                    // Reached the end of this piece of B.
                    if isplt == idbeg {
                        nru = (idend - idbeg) / 2 + 1;
                        nrv = nru;
                    } else {
                        nrv = (idend - isplt) / 2 + 1;
                        nru = nrv + 1;
                    }
                }
                let ntgk = nru + nrv;
                ntgk_last = ntgk;
                if ntgk > 0 {
                    // Compute eigenvalues/vectors of the active submatrix according to RANGE.
                    iltgk = 1;
                    iutgk = (ntgk / 2) as i32;
                    if allsv || vutgk == zero {
                        if sveq0 || smin < eps || ntgk % 2 > 0 {
                            // Special case: eigenvalue equal to zero or very small.
                            iutgk += 1;
                        }
                    }
                    let zpos = (irowz - 1) + (icolz - 1) * ldzu;
                    let (mut nsl, inf) = call_stevx(
                        work,
                        s,
                        z,
                        jobz,
                        rngvx,
                        ntgk,
                        idtgk + isplt - 1,
                        ietgk + isplt - 1,
                        vltgk,
                        vutgk,
                        iltgk,
                        iutgk,
                        isbeg,
                        zpos,
                    )?;
                    info = inf;
                    if info != 0 {
                        // Exit with the error code from DSTEVX.
                        *ns_out = ns as i32;
                        return Ok(info);
                    }
                    let emin = {
                        let sd = s.get_data();
                        let mut mx = if nsl == 0 {
                            -R::max_value()
                        } else {
                            sd[isbeg - 1]
                        };
                        for k in 0..nsl as usize {
                            if sd[isbeg - 1 + k] > mx {
                                mx = sd[isbeg - 1 + k];
                            }
                        }
                        mx.abs()
                    };
                    if nsl > 0 && wantz {
                        // Normalize u=Z([2,4,...],:) and v=Z([1,3,...],:), changing the sign of v as discussed in the leading comments.
                        let zd = z.get_data_mut();
                        let zi = |r: usize, c: usize| (r - 1) + (c - 1) * ldzu;
                        if nsl > 1 && vutgk == zero && ntgk % 2 == 0 && emin == zero && !split {
                            // Eigenvectors for a zero eigenvalue pair: combine them.
                            for r in 0..ntgk {
                                let a = zd[zi(irowz + r, icolz + nsl as usize - 2)];
                                let b = zd[zi(irowz + r, icolz + nsl as usize - 1)];
                                zd[zi(irowz + r, icolz + nsl as usize - 2)] = a + b;
                                zd[zi(irowz + r, icolz + nsl as usize - 1)] = zero;
                            }
                        }
                        let nsl_u = nsl as usize;
                        for i in 0..nsl_u.min(nru) {
                            let col = icolz + i;
                            let base = zi(irowu, col);
                            let cv: Vec<R> = (0..nru).map(|k| zd[base + 2 * k]).collect();
                            let mut nrmu = nrm2(nru as i32, &vector(&cv), 1);
                            if nrmu == zero {
                                {
                                    *ns_out = ns as i32;
                                    return Ok(n * 2 + 1);
                                }
                            }
                            for k in 0..nru {
                                zd[base + 2 * k] = (one / nrmu) * zd[base + 2 * k];
                            }
                            if nrmu != one && (nrmu - ortol).abs() * sqrt2 > one {
                                for j in 0..i {
                                    let bj = zi(irowu, icolz + j);
                                    let zjtji = -dot2(nru, zd, bj, base);
                                    if zjtji != zero {
                                        for k in 0..nru {
                                            zd[base + 2 * k] =
                                                zd[base + 2 * k] + zjtji * zd[bj + 2 * k];
                                        }
                                    }
                                }
                                let cv: Vec<R> = (0..nru).map(|k| zd[base + 2 * k]).collect();
                                nrmu = nrm2(nru as i32, &vector(&cv), 1);
                                for k in 0..nru {
                                    zd[base + 2 * k] = (one / nrmu) * zd[base + 2 * k];
                                }
                            }
                        }
                        for i in 0..nsl_u.min(nrv) {
                            let col = icolz + i;
                            let base = zi(irowv, col);
                            let cv: Vec<R> = (0..nrv).map(|k| zd[base + 2 * k]).collect();
                            let mut nrmv = nrm2(nrv as i32, &vector(&cv), 1);
                            if nrmv == zero {
                                {
                                    *ns_out = ns as i32;
                                    return Ok(n * 2 + 1);
                                }
                            }
                            for k in 0..nrv {
                                zd[base + 2 * k] = (-one / nrmv) * zd[base + 2 * k];
                            }
                            if nrmv != one && (nrmv - ortol).abs() * sqrt2 > one {
                                for j in 0..i {
                                    let bj = zi(irowv, icolz + j);
                                    let zjtji = -dot2(nrv, zd, bj, base);
                                    // DAXPY( NRU, ... ) as in the reference (note NRU).
                                    if zjtji != zero {
                                        for k in 0..nru {
                                            zd[base + 2 * k] =
                                                zd[base + 2 * k] + zjtji * zd[bj + 2 * k];
                                        }
                                    }
                                }
                                let cv: Vec<R> = (0..nrv).map(|k| zd[base + 2 * k]).collect();
                                nrmv = nrm2(nrv as i32, &vector(&cv), 1);
                                for k in 0..nrv {
                                    zd[base + 2 * k] = (one / nrmv) * zd[base + 2 * k];
                                }
                            }
                        }
                        if vutgk == zero && idptr < idend && ntgk % 2 > 0 {
                            // If IDPTR<IDEND, then the last eigenvalue/vector belongs to the next block: move it aside.
                            split = true;
                            for r in 0..ntgk {
                                let v = zd[zi(irowz + r, ns + nsl_u)];
                                zd[zi(irowz + r, nu + 1)] = v;
                                zd[zi(irowz + r, ns + nsl_u)] = zero;
                            }
                        }
                    }
                    nsl = nsl.min(nru as i32);
                    sveq0 = false;
                    {
                        let sd = s.get_data_mut();
                        for i in 0..nsl as usize {
                            sd[isbeg - 1 + i] = sd[isbeg - 1 + i].abs();
                        }
                    }
                    // Update pointers for TGK, S and Z.
                    isbeg += nsl as usize;
                    irowz += ntgk;
                    icolz += nsl as usize;
                    irowu = irowz;
                    irowv = irowz + 1;
                    isplt = idptr + 1;
                    ns += nsl as usize;
                    nru = 0;
                    nrv = 0;
                }
                if irowz < nu * 2 && wantz {
                    let zd = z.get_data_mut();
                    for r in 1..irowz {
                        zd[(r - 1) + (icolz - 1) * ldzu] = zero;
                    }
                }
                idptr += 2;
            }
            if split && wantz {
                // Merge eigenvectors of the next block's first singular value.
                let zd = z.get_data_mut();
                let zi = |r: usize, c: usize| (r - 1) + (c - 1) * ldzu;
                let hi = idend + 1 - ntgk_last; // IDEND-NTGK+1
                for r in idbeg..=hi {
                    let v = zd[zi(r, nu + 1)];
                    zd[zi(r, isbeg - 1)] = zd[zi(r, isbeg - 1)] + v;
                    zd[zi(r, nu + 1)] = zero;
                }
            }
            irowv -= 1;
            irowu += 1;
            idbeg = ieptr + 1;
            sveq0 = false;
            split = false;
        }
        ieptr += 2;
    }
    // Sort the singular values into decreasing order (insertion sort on
    // singular values, but only one transposition per singular vector)
    for i in 1..ns {
        let mut k = 1usize;
        let sd = s.get_data_mut();
        let mut smin_l = sd[0];
        for j in 2..=(ns + 1 - i) {
            if sd[j - 1] <= smin_l {
                k = j;
                smin_l = sd[j - 1];
            }
        }
        if k != ns + 1 - i {
            sd[k - 1] = sd[ns - i];
            sd[ns - i] = smin_l;
            if wantz {
                let zd = z.get_data_mut();
                for r in 0..nu * 2 {
                    zd.swap(r + (k - 1) * ldzu, r + (ns - i) * ldzu);
                }
            }
        }
    }
    // If RANGE=I, check for singular values/vectors to be discarded.
    if indsv {
        let k = (iu - il + 1) as usize;
        if k < ns {
            for v in &mut s.get_data_mut()[k..ns] {
                *v = zero;
            }
            if wantz {
                let zd = z.get_data_mut();
                for j in k..ns {
                    for r in 0..nu * 2 {
                        zd[r + j * ldzu] = zero;
                    }
                }
            }
            ns = k;
        }
    }
    // Reorder Z: U = Z(1:N,1:NS), V = Z(N+1:N*2,1:NS). If B is the lower bidiagonal, swap U and V.
    if wantz {
        for i in 1..=ns {
            let zd = z.get_data_mut();
            let col: Vec<R> = zd[(i - 1) * ldzu..(i - 1) * ldzu + 2 * nu].to_vec();
            // WORK(2:) stride 2 -> first N
            for k in 0..nu {
                let even = col[2 * k + 1]; // WORK(2+2k)
                let odd = col[2 * k]; // WORK(1+2k)
                if lower {
                    zd[(i - 1) * ldzu + nu + k] = even;
                    zd[(i - 1) * ldzu + k] = odd;
                } else {
                    zd[(i - 1) * ldzu + k] = even;
                    zd[(i - 1) * ldzu + nu + k] = odd;
                }
            }
        }
    }
    *ns_out = ns as i32;
    let _ = (&iwork, &mut info);
    Ok(info)
}
