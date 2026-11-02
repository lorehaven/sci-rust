//! Computes the eigenvalues and Schur factorization of an upper Hessenberg
//! matrix, using the double-shift/single-shift QR algorithm (the small-matrix
//! workhorse behind [`crate::hseqr`]).
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lahqr` is an auxiliary routine called by `hseqr` to update the
//! eigenvalues and Schur decomposition already computed by `hseqr`, by
//! dealing with the Hessenberg submatrix in rows and columns `ilo` to `ihi`.
//!
//! # Arguments
//! - `wantt`: `true` to compute the full Schur form `T`, `false` for the
//!   eigenvalues only.
//! - `wantz`: `true` to update `Z`.
//! - `n`: The order of `H`.
//! - `ilo`, `ihi`: `H` is assumed already upper quasi-triangular in rows and
//!   columns `ihi+1:n`, and `ilo` is `1` or `H(ilo, ilo-1) = 0`.
//! - `h`, `ldh`: `[in,out]` the upper Hessenberg matrix; on exit, if
//!   `wantt`, the (quasi-)triangular Schur form (real), else its contents
//!   are unspecified.
//! - `wr`, `wi` (real) / `w` (complex): The computed eigenvalues of rows
//!   `ilo:ihi`. In the real case complex conjugate pairs appear
//!   consecutively with the positive imaginary part first.
//! - `iloz`, `ihiz`: The rows of `Z` to which the transformations are
//!   applied.
//! - `z`, `ldz`: `[in,out]` the Schur vectors, if `wantz`.
//!
//! # Returns
//! `Ok(0)` on success. `Ok(i)` with `i > 0`: the QR algorithm failed to
//! compute all the eigenvalues in `30 * max(10, ihi - ilo + 1)` iterations;
//! elements `i+1:ihi` of the eigenvalues contain those that have converged.
//!
//! # Note
//! There are no argument checks in the reference. The control flow (a web of
//! `GO TO`s) is expressed with labelled loops; the arithmetic is kept in the
//! reference's evaluation order since the results are compared bit for bit.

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

use crate::helpers::GfMaxMin;
use fortran_array::prelude::*;

use crate::error::Result;
use crate::helpers::complex_math::csqrt;
use crate::ladiv::{cladiv, zladiv};
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lanv2::{dlanv2, slanv2};
use crate::larfg::{clarfg, dlarfg, slarfg, zlarfg};
use num_core::complex::Complex;

type Lanv2<R> = fn(&mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R, &mut R);
type Larfg<R> = fn(i32, &mut R, &mut FortranArray<R>, i32, &mut R);

#[derive(Clone, Copy)]
pub(crate) struct Kit<R: RealScalar> {
    pub safmin: R,
    pub ulp: R,
    pub lanv2: Lanv2<R>,
    pub larfg: Larfg<R>,
}

macro_rules! lahqr_wrapper {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lam:ident, $lanv2:ident, $larfg:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantt: bool,
            wantz: bool,
            n: i32,
            ilo: i32,
            ihi: i32,
            h: &mut FortranArray<$r>,
            ldh: i32,
            wr: &mut FortranArray<$r>,
            wi: &mut FortranArray<$r>,
            iloz: i32,
            ihiz: i32,
            z: &mut FortranArray<$r>,
            ldz: i32,
        ) -> Result<i32> {
            let kit = Kit {
                safmin: $lam(MachineParam::SafeMin),
                ulp: $lam(MachineParam::Precision),
                lanv2: $lanv2,
                larfg: $larfg,
            };
            lahqr(wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, iloz, ihiz, z, ldz, &kit)
        }
    };
}

lahqr_wrapper!(
    /// Real Single Precision implementation of `lahqr`
    slahqr,
    f32,
    slamch,
    slanv2,
    slarfg
);
lahqr_wrapper!(
    /// Real Double Precision implementation of `lahqr`
    dlahqr,
    f64,
    dlamch,
    dlanv2,
    dlarfg
);

/// `DROT` on `count` element pairs of one buffer: `x` at `ix` spaced `incx`,
/// `y` at `iy` spaced `incy`.
pub(crate) fn rot_in<R: RealScalar>(
    d: &mut [R],
    count: usize,
    (ix, incx): (usize, usize),
    (iy, incy): (usize, usize),
    c: R,
    s: R,
) {
    for k in 0..count {
        let (px, py) = (ix + k * incx, iy + k * incy);
        let temp = c * d[px] + s * d[py];
        d[py] = c * d[py] - s * d[px];
        d[px] = temp;
    }
}

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
pub(crate) fn lahqr<R: RealScalar>(
    wantt: bool,
    wantz: bool,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: &mut FortranArray<R>,
    ldh: i32,
    wr: &mut FortranArray<R>,
    wi: &mut FortranArray<R>,
    iloz: i32,
    ihiz: i32,
    z: &mut FortranArray<R>,
    ldz: i32,
    kit: &Kit<R>,
) -> Result<i32> {
    let (zero, one, two) = (R::zero(), R::one(), R::from(2.0_f64).expect("2"));
    let dat1 = R::from(0.75_f64).expect("0.75");
    let dat2 = R::from(-0.4375_f64).expect("-0.4375");
    const KEXSH: i32 = 10;
    if n == 0 {
        return Ok(0);
    }
    let (ldh_u, ldz_u) = (ldh as usize, ldz as usize);
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;
    let iz = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldz_u;
    let hd = h.get_data_mut();
    let zd = z.get_data_mut();
    let (wrd, wid) = (wr.get_data_mut(), wi.get_data_mut());
    let ix = |i: i32| (i - 1) as usize;

    if ilo == ihi {
        wrd[ix(ilo)] = hd[ih(ilo, ilo)];
        wid[ix(ilo)] = zero;
        return Ok(0);
    }
    // Clear out the trash.
    for j in ilo..=ihi - 3 {
        hd[ih(j + 2, j)] = zero;
        hd[ih(j + 3, j)] = zero;
    }
    if ilo <= ihi - 2 {
        hd[ih(ihi, ihi - 2)] = zero;
    }
    let nh = ihi - ilo + 1;
    let nz = ihiz - iloz + 1;

    // Set machine-dependent constants for the stopping criterion.
    let safmin = kit.safmin;
    let ulp = kit.ulp;
    let smlnum = safmin * (R::from(f64::from(nh)).expect("nh") / ulp);

    // I1 and I2 are the indices of the first row and last column of H to
    // which transformations must be applied. If eigenvalues only are being
    // computed, I1 and I2 are set inside the main loop.
    let (mut i1, mut i2) = (0, 0);
    if wantt {
        i1 = 1;
        i2 = n;
    }
    let itmax = 30 * 10.max(nh);
    let mut kdefl = 0;
    let mut v = [zero; 3];

    // The main loop begins here. I is the loop index and decreases from IHI
    // to ILO in steps of 1 or 2. Each iteration of the loop works with the
    // active submatrix in rows and columns L to I.
    let mut i = ihi;
    let mut l;
    loop {
        l = ilo;
        if i < ilo {
            return Ok(0);
        }
        // Perform QR iterations on rows and columns ILO to I until a
        // submatrix of order 1 or 2 splits off at the bottom.
        let mut converged = false;
        for _its in 0..=itmax {
            // Look for a single small subdiagonal element.
            let mut k = i;
            while k >= l + 1 {
                if hd[ih(k, k - 1)].abs() <= smlnum {
                    break;
                }
                let mut tst = hd[ih(k - 1, k - 1)].abs() + hd[ih(k, k)].abs();
                if tst == zero {
                    if k - 2 >= ilo {
                        tst = tst + hd[ih(k - 1, k - 2)].abs();
                    }
                    if k + 1 <= ihi {
                        tst = tst + hd[ih(k + 1, k)].abs();
                    }
                }
                // The following is a conservative small subdiagonal
                // deflation criterion due to Ahues & Tisseur (LAWN 122, 1997).
                if hd[ih(k, k - 1)].abs() <= ulp * tst {
                    let ab = hd[ih(k, k - 1)].abs().gmax(hd[ih(k - 1, k)].abs());
                    let ba = hd[ih(k, k - 1)].abs().gmin(hd[ih(k - 1, k)].abs());
                    let aa = hd[ih(k, k)]
                        .abs()
                        .max((hd[ih(k - 1, k - 1)] - hd[ih(k, k)]).abs());
                    let bb = hd[ih(k, k)]
                        .abs()
                        .min((hd[ih(k - 1, k - 1)] - hd[ih(k, k)]).abs());
                    let s = aa + ab;
                    if ba * (ab / s) <= smlnum.gmax(ulp * (bb * (aa / s))) {
                        break;
                    }
                }
                k -= 1;
            }
            l = k;
            if l > ilo {
                // H(L,L-1) is negligible.
                hd[ih(l, l - 1)] = zero;
            }
            // Exit from loop if a submatrix of order 1 or 2 has split off.
            if l >= i - 1 {
                converged = true;
                break;
            }
            kdefl += 1;

            // Now the active submatrix is in rows and columns L to I. If
            // eigenvalues only are being computed, only the active submatrix
            // need be transformed.
            if !wantt {
                i1 = l;
                i2 = i;
            }

            let (mut h11, mut h21, mut h12, mut h22);
            if kdefl % (2 * KEXSH) == 0 {
                // Exceptional shift.
                let s = hd[ih(i, i - 1)].abs() + hd[ih(i - 1, i - 2)].abs();
                h11 = dat1 * s + hd[ih(i, i)];
                h12 = dat2 * s;
                h21 = s;
                h22 = h11;
            } else if kdefl % KEXSH == 0 {
                // Exceptional shift.
                let s = hd[ih(l + 1, l)].abs() + hd[ih(l + 2, l + 1)].abs();
                h11 = dat1 * s + hd[ih(l, l)];
                h12 = dat2 * s;
                h21 = s;
                h22 = h11;
            } else {
                // Prepare to use Francis' double shift (i.e. 2nd degree
                // generalized Rayleigh quotient).
                h11 = hd[ih(i - 1, i - 1)];
                h21 = hd[ih(i, i - 1)];
                h12 = hd[ih(i - 1, i)];
                h22 = hd[ih(i, i)];
            }
            let s = h11.abs() + h12.abs() + h21.abs() + h22.abs();
            let (rt1r, rt1i, rt2r, rt2i);
            if s == zero {
                rt1r = zero;
                rt1i = zero;
                rt2r = zero;
                rt2i = zero;
            } else {
                h11 = h11 / s;
                h21 = h21 / s;
                h12 = h12 / s;
                h22 = h22 / s;
                let tr = (h11 + h22) / two;
                let det = (h11 - tr) * (h22 - tr) - h12 * h21;
                let rtdisc = det.abs().sqrt();
                if det >= zero {
                    // Complex conjugate shifts.
                    rt1r = tr * s;
                    rt2r = rt1r;
                    rt1i = rtdisc * s;
                    rt2i = -rt1i;
                } else {
                    // Real shifts (use only one of them).
                    let mut r1 = tr + rtdisc;
                    let mut r2 = tr - rtdisc;
                    if (r1 - h22).abs() <= (r2 - h22).abs() {
                        r1 = r1 * s;
                        r2 = r1;
                    } else {
                        r2 = r2 * s;
                        r1 = r2;
                    }
                    rt1r = r1;
                    rt2r = r2;
                    rt1i = zero;
                    rt2i = zero;
                }
            }

            // Look for two consecutive small subdiagonal elements.
            let mut m = i - 2;
            loop {
                // Determine the effect of starting the double-shift QR
                // iteration at row M, and see if this would make H(M,M-1)
                // negligible.
                let h21s = hd[ih(m + 1, m)];
                let mut s = (hd[ih(m, m)] - rt2r).abs() + rt2i.abs() + h21s.abs();
                let h21s = hd[ih(m + 1, m)] / s;
                v[0] = h21s * hd[ih(m, m + 1)]
                    + (hd[ih(m, m)] - rt1r) * ((hd[ih(m, m)] - rt2r) / s)
                    - rt1i * (rt2i / s);
                v[1] = h21s * (hd[ih(m, m)] + hd[ih(m + 1, m + 1)] - rt1r - rt2r);
                v[2] = h21s * hd[ih(m + 2, m + 1)];
                s = v[0].abs() + v[1].abs() + v[2].abs();
                v[0] = v[0] / s;
                v[1] = v[1] / s;
                v[2] = v[2] / s;
                if m == l {
                    break;
                }
                let h00 = hd[ih(m, m - 1)].abs();
                if h00 * (v[1].abs() + v[2].abs())
                    <= ulp
                        * v[0].abs()
                        * (hd[ih(m - 1, m - 1)].abs()
                            + hd[ih(m, m)].abs()
                            + hd[ih(m + 1, m + 1)].abs())
                {
                    break;
                }
                m -= 1;
            }

            // Double-shift QR step.
            for k in m..=i - 1 {
                // The first iteration of this loop determines a reflection G
                // from the vector V and applies it from left and right to H,
                // thus creating a nonzero bulge below the subdiagonal. Each
                // subsequent iteration determines a reflection G to restore
                // the Hessenberg form in the (K-1)th column, and thus chases
                // the bulge one step toward the bottom of the active
                // submatrix. NR is the order of G.
                let nr = 3.min(i - k + 1);
                if k > m {
                    for q in 0..nr as usize {
                        v[q] = hd[ih(k, k - 1) + q];
                    }
                }
                let mut alpha = v[0];
                let mut x = FortranArray::new(&[v[1], v[2]], &[2]);
                let mut t1 = zero;
                (kit.larfg)(nr, &mut alpha, &mut x, 1, &mut t1);
                v[0] = alpha;
                v[1] = x.get_data()[0];
                v[2] = x.get_data()[1];
                if k > m {
                    hd[ih(k, k - 1)] = v[0];
                    hd[ih(k + 1, k - 1)] = zero;
                    if k < i - 1 {
                        hd[ih(k + 2, k - 1)] = zero;
                    }
                } else if m > l {
                    // Use the following instead of H(K,K-1) = -H(K,K-1) to
                    // avoid a bug when v(2) and v(3) underflow.
                    hd[ih(k, k - 1)] = hd[ih(k, k - 1)] * (one - t1);
                }
                let v2 = v[1];
                let t2 = t1 * v2;
                if nr == 3 {
                    let v3 = v[2];
                    let t3 = t1 * v3;
                    // Apply G from the left to transform the rows of the
                    // matrix in columns K to I2.
                    for col in hd[ih(k, k)..]
                        .chunks_mut(ldh_u)
                        .take((i2 - k + 1).max(0) as usize)
                    {
                        let sum = col[0] + v2 * col[1] + v3 * col[2];
                        col[0] = col[0] - sum * t1;
                        col[1] = col[1] - sum * t2;
                        col[2] = col[2] - sum * t3;
                    }
                    // Apply G from the right to transform the columns of the
                    // matrix in rows I1 to min(K+3,I).
                    {
                        let (lo, hi) = ((i1 - 1) as usize, (k + 3).min(i).max(i1 - 1) as usize);
                        let (c0, rest) = hd[ih(1, k)..].split_at_mut(ldh_u);
                        let (c1, rest) = rest.split_at_mut(ldh_u);
                        let c2 = &mut rest[..ldh_u];
                        for ((x0, x1), x2) in c0[lo..hi]
                            .iter_mut()
                            .zip(c1[lo..hi].iter_mut())
                            .zip(c2[lo..hi].iter_mut())
                        {
                            let sum = *x0 + v2 * *x1 + v3 * *x2;
                            *x0 = *x0 - sum * t1;
                            *x1 = *x1 - sum * t2;
                            *x2 = *x2 - sum * t3;
                        }
                    }
                    if wantz {
                        // Accumulate transformations in the matrix Z.
                        let (lo, hi) = ((iloz - 1) as usize, ihiz.max(iloz - 1) as usize);
                        let (c0, rest) = zd[iz(1, k)..].split_at_mut(ldz_u);
                        let (c1, rest) = rest.split_at_mut(ldz_u);
                        let c2 = &mut rest[..ldz_u];
                        for ((x0, x1), x2) in c0[lo..hi]
                            .iter_mut()
                            .zip(c1[lo..hi].iter_mut())
                            .zip(c2[lo..hi].iter_mut())
                        {
                            let sum = *x0 + v2 * *x1 + v3 * *x2;
                            *x0 = *x0 - sum * t1;
                            *x1 = *x1 - sum * t2;
                            *x2 = *x2 - sum * t3;
                        }
                    }
                } else if nr == 2 {
                    // Apply G from the left to transform the rows of the
                    // matrix in columns K to I2.
                    for j in k..=i2 {
                        let sum = hd[ih(k, j)] + v2 * hd[ih(k + 1, j)];
                        hd[ih(k, j)] = hd[ih(k, j)] - sum * t1;
                        hd[ih(k + 1, j)] = hd[ih(k + 1, j)] - sum * t2;
                    }
                    // Apply G from the right to transform the columns of the
                    // matrix in rows I1 to I.
                    for j in i1..=i {
                        let sum = hd[ih(j, k)] + v2 * hd[ih(j, k + 1)];
                        hd[ih(j, k)] = hd[ih(j, k)] - sum * t1;
                        hd[ih(j, k + 1)] = hd[ih(j, k + 1)] - sum * t2;
                    }
                    if wantz {
                        for j in iloz..=ihiz {
                            let sum = zd[iz(j, k)] + v2 * zd[iz(j, k + 1)];
                            zd[iz(j, k)] = zd[iz(j, k)] - sum * t1;
                            zd[iz(j, k + 1)] = zd[iz(j, k + 1)] - sum * t2;
                        }
                    }
                }
            }
        }

        if !converged {
            // Failure to converge in remaining number of iterations.
            return Ok(i);
        }

        if l == i {
            // H(I,I-1) is negligible: one eigenvalue has converged.
            wrd[ix(i)] = hd[ih(i, i)];
            wid[ix(i)] = zero;
        } else if l == i - 1 {
            // H(I-1,I-2) is negligible: a pair of eigenvalues have
            // converged. Transform the 2-by-2 submatrix to standard Schur
            // form, and compute and store the eigenvalues.
            let (mut a, mut b, mut c, mut d) = (
                hd[ih(i - 1, i - 1)],
                hd[ih(i - 1, i)],
                hd[ih(i, i - 1)],
                hd[ih(i, i)],
            );
            let (mut r1r, mut r1i, mut r2r, mut r2i, mut cs, mut sn) =
                (zero, zero, zero, zero, zero, zero);
            (kit.lanv2)(
                &mut a, &mut b, &mut c, &mut d, &mut r1r, &mut r1i, &mut r2r, &mut r2i, &mut cs,
                &mut sn,
            );
            hd[ih(i - 1, i - 1)] = a;
            hd[ih(i - 1, i)] = b;
            hd[ih(i, i - 1)] = c;
            hd[ih(i, i)] = d;
            wrd[ix(i - 1)] = r1r;
            wid[ix(i - 1)] = r1i;
            wrd[ix(i)] = r2r;
            wid[ix(i)] = r2i;
            if wantt {
                // Apply the transformation to the rest of H.
                if i2 > i {
                    rot_in(
                        hd,
                        (i2 - i) as usize,
                        (ih(i - 1, i + 1), ldh_u),
                        (ih(i, i + 1), ldh_u),
                        cs,
                        sn,
                    );
                }
                rot_in(
                    hd,
                    (i - i1 - 1).max(0) as usize,
                    (ih(i1, i - 1), 1),
                    (ih(i1, i), 1),
                    cs,
                    sn,
                );
            }
            if wantz {
                // Apply the transformation to Z.
                rot_in(
                    zd,
                    nz.max(0) as usize,
                    (iz(iloz, i - 1), 1),
                    (iz(iloz, i), 1),
                    cs,
                    sn,
                );
            }
        }
        // Reset deflation counter.
        kdefl = 0;
        // Return to start of the main loop with new value of I.
        i = l - 1;
    }
}

// ---------------------------------------------------------------- complex ---

#[derive(Clone, Copy)]
pub(crate) struct CKit<T: Number, R: RealScalar> {
    pub safmin: R,
    pub ulp: R,
    pub larfg: Larfg<T>,
    pub sqrt: fn(T) -> T,
    pub ladiv: fn(T, T) -> T,
}

fn csqrt32(z: Complex<f32>) -> Complex<f32> {
    csqrt(z)
}
fn csqrt64(z: Complex<f64>) -> Complex<f64> {
    csqrt(z)
}

macro_rules! clahqr_wrapper {
    ($(#[$doc:meta])* $name:ident, $t:ty, $r:ty, $lam:ident, $larfg:ident, $sqrt:ident, $ladiv:ident) => {
        $(#[$doc])*
        ///
        /// # Errors
        ///
        /// See the module docs.
        pub fn $name(
            wantt: bool,
            wantz: bool,
            n: i32,
            ilo: i32,
            ihi: i32,
            h: &mut FortranArray<$t>,
            ldh: i32,
            w: &mut FortranArray<$t>,
            iloz: i32,
            ihiz: i32,
            z: &mut FortranArray<$t>,
            ldz: i32,
        ) -> Result<i32> {
            let kit = CKit::<$t, $r> {
                safmin: $lam(MachineParam::SafeMin),
                ulp: $lam(MachineParam::Precision),
                larfg: $larfg,
                sqrt: $sqrt,
                ladiv: $ladiv,
            };
            lahqr_complex(wantt, wantz, n, ilo, ihi, h, ldh, w, iloz, ihiz, z, ldz, &kit)
        }
    };
}

clahqr_wrapper!(
    /// Complex Single Precision implementation of `lahqr`
    clahqr,
    Complex<f32>,
    f32,
    slamch,
    clarfg,
    csqrt32,
    cladiv
);
clahqr_wrapper!(
    /// Complex Double Precision implementation of `lahqr`
    zlahqr,
    Complex<f64>,
    f64,
    dlamch,
    zlarfg,
    csqrt64,
    zladiv
);

#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::cognitive_complexity,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_possible_truncation
)]
pub(crate) fn lahqr_complex<
    T: Scalar<Real = R> + Number + std::ops::Neg<Output = T>,
    R: RealScalar,
>(
    wantt: bool,
    wantz: bool,
    n: i32,
    ilo: i32,
    ihi: i32,
    h: &mut FortranArray<T>,
    ldh: i32,
    w: &mut FortranArray<T>,
    iloz: i32,
    ihiz: i32,
    z: &mut FortranArray<T>,
    ldz: i32,
    kit: &CKit<T, R>,
) -> Result<i32> {
    let (rzero, half) = (R::zero(), R::from(0.5_f64).expect("0.5"));
    let (zero, one) = (T::zero(), T::one());
    let dat1 = R::from(0.75_f64).expect("0.75");
    const KEXSH: i32 = 10;
    let cr = T::from_real;
    let cabs1 = |z: T| z.abs1();
    if n == 0 {
        return Ok(0);
    }
    let (ldh_u, ldz_u) = (ldh as usize, ldz as usize);
    let ih = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldh_u;
    let iz = |r: i32, c: i32| (r - 1) as usize + (c - 1) as usize * ldz_u;
    let hd = h.get_data_mut();
    let zd = z.get_data_mut();
    let wd = w.get_data_mut();
    let ix = |i: i32| (i - 1) as usize;

    if ilo == ihi {
        wd[ix(ilo)] = hd[ih(ilo, ilo)];
        return Ok(0);
    }
    // Clear out the trash.
    for j in ilo..=ihi - 3 {
        hd[ih(j + 2, j)] = zero;
        hd[ih(j + 3, j)] = zero;
    }
    if ilo <= ihi - 2 {
        hd[ih(ihi, ihi - 2)] = zero;
    }
    let (jlo, jhi) = if wantt { (1, n) } else { (ilo, ihi) };

    // ensure that subdiagonal entries are real.
    for i in ilo + 1..=ihi {
        if hd[ih(i, i - 1)].imag_part() != rzero {
            // The following redundant normalization avoids problems with
            // both gradual and sudden underflow in ABS(H(I,I-1)).
            let mut sc = hd[ih(i, i - 1)].fortran_div(cr(cabs1(hd[ih(i, i - 1)])));
            sc = sc.conjugate().fortran_div(cr(sc.modulus()));
            hd[ih(i, i - 1)] = cr(hd[ih(i, i - 1)].modulus());
            for q in 0..(jhi - i + 1) as usize {
                let p = ih(i, i) + q * ldh_u;
                hd[p] = sc * hd[p];
            }
            for q in 0..(jhi.min(i + 1) - jlo + 1) as usize {
                let p = ih(jlo, i) + q;
                hd[p] = sc.conjugate() * hd[p];
            }
            if wantz {
                for q in 0..(ihiz - iloz + 1) as usize {
                    let p = iz(iloz, i) + q;
                    zd[p] = sc.conjugate() * zd[p];
                }
            }
        }
    }
    let nh = ihi - ilo + 1;
    let nz = ihiz - iloz + 1;

    // Set machine-dependent constants for the stopping criterion.
    let safmin = kit.safmin;
    let ulp = kit.ulp;
    let smlnum = safmin * (R::from(f64::from(nh)).expect("nh") / ulp);

    let (mut i1, mut i2) = (0, 0);
    if wantt {
        i1 = 1;
        i2 = n;
    }
    let itmax = 30 * 10.max(nh);
    let mut kdefl = 0;
    let mut v = [zero; 2];

    let mut i = ihi;
    loop {
        if i < ilo {
            return Ok(0);
        }
        // Perform QR iterations on rows and columns ILO to I until a
        // submatrix of order 1 splits off at the bottom because a
        // subdiagonal element has become negligible.
        let mut l = ilo;
        let mut converged = false;
        for _its in 0..=itmax {
            // Look for a single small subdiagonal element.
            let mut k = i;
            while k >= l + 1 {
                if cabs1(hd[ih(k, k - 1)]) <= smlnum {
                    break;
                }
                let mut tst = cabs1(hd[ih(k - 1, k - 1)]) + cabs1(hd[ih(k, k)]);
                if tst == rzero {
                    if k - 2 >= ilo {
                        tst = tst + hd[ih(k - 1, k - 2)].real_part().abs();
                    }
                    if k + 1 <= ihi {
                        tst = tst + hd[ih(k + 1, k)].real_part().abs();
                    }
                }
                // The following is a conservative small subdiagonal
                // deflation criterion due to Ahues & Tisseur (LAWN 122).
                if hd[ih(k, k - 1)].real_part().abs() <= ulp * tst {
                    let ab = cabs1(hd[ih(k, k - 1)]).max(cabs1(hd[ih(k - 1, k)]));
                    let ba = cabs1(hd[ih(k, k - 1)]).min(cabs1(hd[ih(k - 1, k)]));
                    let aa = cabs1(hd[ih(k, k)]).max(cabs1(hd[ih(k - 1, k - 1)] - hd[ih(k, k)]));
                    let bb = cabs1(hd[ih(k, k)]).min(cabs1(hd[ih(k - 1, k - 1)] - hd[ih(k, k)]));
                    let s = aa + ab;
                    if ba * (ab / s) <= smlnum.gmax(ulp * (bb * (aa / s))) {
                        break;
                    }
                }
                k -= 1;
            }
            l = k;
            if l > ilo {
                // H(L,L-1) is negligible
                hd[ih(l, l - 1)] = zero;
            }
            // Exit from loop if a submatrix of order 1 has split off.
            if l >= i {
                converged = true;
                break;
            }
            kdefl += 1;

            // Now the active submatrix is in rows and columns L to I. If
            // eigenvalues only are being computed, only the active submatrix
            // need be transformed.
            if !wantt {
                i1 = l;
                i2 = i;
            }

            let t;
            if kdefl % (2 * KEXSH) == 0 {
                // Exceptional shift.
                let s = dat1 * hd[ih(i, i - 1)].real_part().abs();
                t = cr(s) + hd[ih(i, i)];
            } else if kdefl % KEXSH == 0 {
                // Exceptional shift.
                let s = dat1 * hd[ih(l + 1, l)].real_part().abs();
                t = cr(s) + hd[ih(l, l)];
            } else {
                // Wilkinson's shift.
                let mut tt = hd[ih(i, i)];
                let u = (kit.sqrt)(hd[ih(i - 1, i)]) * (kit.sqrt)(hd[ih(i, i - 1)]);
                let mut s = cabs1(u);
                if s != rzero {
                    let x = cr(half) * (hd[ih(i - 1, i - 1)] - tt);
                    let sx = cabs1(x);
                    s = s.max(cabs1(x));
                    let xs = x.fortran_div(cr(s));
                    let us = u.fortran_div(cr(s));
                    let mut y = cr(s) * (kit.sqrt)(xs * xs + us * us);
                    if sx > rzero {
                        let xsx = x.fortran_div(cr(sx));
                        if xsx.real_part() * y.real_part() + xsx.imag_part() * y.imag_part() < rzero
                        {
                            y = -y;
                        }
                    }
                    tt = tt - u * (kit.ladiv)(u, x + y);
                }
                t = tt;
            }

            // Look for two consecutive small subdiagonal elements.
            let mut m = i - 1;
            let mut found = false;
            while m >= l + 1 {
                // Determine the effect of starting the single-shift QR
                // iteration at row M, and see if this would make H(M,M-1)
                // negligible.
                let h11 = hd[ih(m, m)];
                let h22 = hd[ih(m + 1, m + 1)];
                let mut h11s = h11 - t;
                let mut h21 = hd[ih(m + 1, m)].real_part();
                let s = cabs1(h11s) + h21.abs();
                h11s = h11s.fortran_div(cr(s));
                h21 = h21 / s;
                v[0] = h11s;
                v[1] = cr(h21);
                let h10 = hd[ih(m, m - 1)].real_part();
                if h10.abs() * h21.abs() <= ulp * (cabs1(h11s) * (cabs1(h11) + cabs1(h22))) {
                    found = true;
                    break;
                }
                m -= 1;
            }
            if !found {
                let h11 = hd[ih(l, l)];
                let mut h11s = h11 - t;
                let mut h21 = hd[ih(l + 1, l)].real_part();
                let s = cabs1(h11s) + h21.abs();
                h11s = h11s.fortran_div(cr(s));
                h21 = h21 / s;
                v[0] = h11s;
                v[1] = cr(h21);
                m = l;
            }

            // Single-shift QR step.
            for k in m..=i - 1 {
                // The first iteration of this loop determines a reflection G
                // from the vector V and applies it from left and right to H,
                // thus creating a nonzero bulge below the subdiagonal.
                // Each subsequent iteration determines a reflection G to
                // restore the Hessenberg form in the (K-1)th column, and
                // thus chases the bulge one step toward the bottom of the
                // active submatrix.
                // V(2) is always real before the call to ZLARFG, and hence
                // after the call T2 ( = T1*V(2) ) is also real.
                if k > m {
                    v[0] = hd[ih(k, k - 1)];
                    v[1] = hd[ih(k + 1, k - 1)];
                }
                let mut alpha = v[0];
                let mut x = FortranArray::new(&[v[1]], &[1]);
                let mut t1 = zero;
                (kit.larfg)(2, &mut alpha, &mut x, 1, &mut t1);
                v[0] = alpha;
                v[1] = x.get_data()[0];
                if k > m {
                    hd[ih(k, k - 1)] = v[0];
                    hd[ih(k + 1, k - 1)] = zero;
                }
                let v2 = v[1];
                let t2 = (t1 * v2).real_part();

                // Apply G from the left to transform the rows of the matrix
                // in columns K to I2.
                for j in k..=i2 {
                    let sum = t1.conjugate() * hd[ih(k, j)] + cr(t2) * hd[ih(k + 1, j)];
                    hd[ih(k, j)] = hd[ih(k, j)] - sum;
                    hd[ih(k + 1, j)] = hd[ih(k + 1, j)] - sum * v2;
                }

                // Apply G from the right to transform the columns of the
                // matrix in rows I1 to min(K+2,I).
                for j in i1..=(k + 2).min(i) {
                    let sum = t1 * hd[ih(j, k)] + cr(t2) * hd[ih(j, k + 1)];
                    hd[ih(j, k)] = hd[ih(j, k)] - sum;
                    hd[ih(j, k + 1)] = hd[ih(j, k + 1)] - sum * v2.conjugate();
                }

                if wantz {
                    // Accumulate transformations in the matrix Z.
                    for j in iloz..=ihiz {
                        let sum = t1 * zd[iz(j, k)] + cr(t2) * zd[iz(j, k + 1)];
                        zd[iz(j, k)] = zd[iz(j, k)] - sum;
                        zd[iz(j, k + 1)] = zd[iz(j, k + 1)] - sum * v2.conjugate();
                    }
                }

                if k == m && m > l {
                    // If the QR step was started at row M > L because two
                    // consecutive small subdiagonals were found, then extra
                    // scaling must be performed to ensure that H(M,M-1)
                    // remains real.
                    let mut temp = one - t1;
                    temp = temp.fortran_div(cr(temp.modulus()));
                    hd[ih(m + 1, m)] = hd[ih(m + 1, m)] * temp.conjugate();
                    if m + 2 <= i {
                        hd[ih(m + 2, m + 1)] = hd[ih(m + 2, m + 1)] * temp;
                    }
                    for j in m..=i {
                        if j != m + 1 {
                            if i2 > j {
                                for q in 0..(i2 - j) as usize {
                                    let p = ih(j, j + 1) + q * ldh_u;
                                    hd[p] = temp * hd[p];
                                }
                            }
                            for q in 0..(j - i1).max(0) as usize {
                                let p = ih(i1, j) + q;
                                hd[p] = temp.conjugate() * hd[p];
                            }
                            if wantz {
                                for q in 0..nz.max(0) as usize {
                                    let p = iz(iloz, j) + q;
                                    zd[p] = temp.conjugate() * zd[p];
                                }
                            }
                        }
                    }
                }
            }

            // Ensure that H(I,I-1) is real.
            let mut temp = hd[ih(i, i - 1)];
            if temp.imag_part() != rzero {
                let rtemp = temp.modulus();
                hd[ih(i, i - 1)] = cr(rtemp);
                temp = temp.fortran_div(cr(rtemp));
                if i2 > i {
                    for q in 0..(i2 - i) as usize {
                        let p = ih(i, i + 1) + q * ldh_u;
                        hd[p] = temp.conjugate() * hd[p];
                    }
                }
                for q in 0..(i - i1).max(0) as usize {
                    let p = ih(i1, i) + q;
                    hd[p] = temp * hd[p];
                }
                if wantz {
                    for q in 0..nz.max(0) as usize {
                        let p = iz(iloz, i) + q;
                        zd[p] = temp * zd[p];
                    }
                }
            }
        }

        if !converged {
            // Failure to converge in remaining number of iterations.
            return Ok(i);
        }

        // H(I,I-1) is negligible: one eigenvalue has converged.
        wd[ix(i)] = hd[ih(i, i)];
        // Reset deflation counter.
        kdefl = 0;
        // Return to start of the main loop with new value of I.
        i = l - 1;
    }
}
