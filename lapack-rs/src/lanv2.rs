//! Computes the Schur factorization of a real 2-by-2 nonsymmetric matrix in
//! standard form.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! `lanv2` computes the Schur factorization
//!
//! ```text
//! [ a  b ] = [ cs -sn ] [ aa  bb ] [ cs  sn ]
//! [ c  d ]   [ sn  cs ] [ cc  dd ] [-sn  cs ]
//! ```
//!
//! where either `cc = 0` (so `aa`/`dd` are the real eigenvalues), or
//! `aa = dd` and `bb*cc < 0` (so `aa +/- sqrt(bb*cc)` are complex
//! conjugate eigenvalues). `a`, `b`, `c`, `d` are overwritten with the
//! elements of the standardised form on exit.
//!
//! # Arguments
//! - `a`, `b`, `c`, `d`: The input matrix's entries (mutable). On exit,
//!   the entries of the standardised Schur form.
//! - `rt1r`, `rt1i`, `rt2r`, `rt2i`: On exit, the real and imaginary parts
//!   of the two eigenvalues. If they are a complex conjugate pair,
//!   `rt1i > 0`.
//! - `cs`, `sn`: On exit, the rotation that produced the standardised form.
//!
//! # Note
//! Modified (per the reference's own attribution to V. Sima) to reduce
//! cancellation risk when computing real eigenvalues and to try to ensure
//! `|rt1r| >= |rt2r|`. Some products below are parenthesised exactly as the
//! reference parenthesises them, to block compilers from fusing them into
//! `mul_add`s (the reference cites
//! <https://github.com/Reference-LAPACK/lapack/issues/1031> for this);
//! `#[allow(clippy::suboptimal_flops)]` follows from the same requirement.
//! Every exact float comparison below (`== 0`, `SIGN(ONE,x) != SIGN(ONE,y)`)
//! mirrors the reference's own checks bit-for-bit, hence
//! `#[allow(clippy::float_cmp)]`. This function is part of the LAPACK
//! library.

use crate::helpers::GfMaxMin;
use crate::lamch::{MachineParam, dlamch, slamch};
use crate::lapy2::lapy2;

/// Fortran `SIGN(a, b)`: `|a|` carrying the sign of `b` (with `-0.0`
/// counting as negative, matching gfortran) - same helper as
/// [`crate::lasv2`]'s `fsign`.
fn fsign<T: num_core::traits::Float>(a: T, b: T) -> T {
    a.abs().copysign(b)
}

/// Real Single Precision implementation of `lanv2`
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub fn slanv2(
    a: &mut f32,
    b: &mut f32,
    c: &mut f32,
    d: &mut f32,
    rt1r: &mut f32,
    rt1i: &mut f32,
    rt2r: &mut f32,
    rt2i: &mut f32,
    cs: &mut f32,
    sn: &mut f32,
) {
    let safmin = slamch(MachineParam::SafeMin);
    let eps = slamch(MachineParam::Precision);
    let base = slamch(MachineParam::Base);
    let k = ((safmin / eps).log(base) / 2.0).trunc() as i32;
    let safmn2 = base.powi(k);
    let safmx2 = 1.0 / safmn2;
    let out = lanv2(*a, *b, *c, *d, eps, safmn2, safmx2);
    (*a, *b, *c, *d, *rt1r, *rt1i, *rt2r, *rt2i, *cs, *sn) = out;
}

/// Real Double Precision implementation of `lanv2`
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
pub fn dlanv2(
    a: &mut f64,
    b: &mut f64,
    c: &mut f64,
    d: &mut f64,
    rt1r: &mut f64,
    rt1i: &mut f64,
    rt2r: &mut f64,
    rt2i: &mut f64,
    cs: &mut f64,
    sn: &mut f64,
) {
    let safmin = dlamch(MachineParam::SafeMin);
    let eps = dlamch(MachineParam::Precision);
    let base = dlamch(MachineParam::Base);
    let k = ((safmin / eps).log(base) / 2.0).trunc() as i32;
    let safmn2 = base.powi(k);
    let safmx2 = 1.0 / safmn2;
    let out = lanv2(*a, *b, *c, *d, eps, safmn2, safmx2);
    (*a, *b, *c, *d, *rt1r, *rt1i, *rt2r, *rt2i, *cs, *sn) = out;
}

#[allow(clippy::float_cmp, clippy::suboptimal_flops, clippy::too_many_lines)]
#[allow(clippy::type_complexity)]
fn lanv2<T: num_core::traits::Float>(
    mut a: T,
    mut b: T,
    mut c: T,
    mut d: T,
    eps: T,
    safmn2: T,
    safmx2: T,
) -> (T, T, T, T, T, T, T, T, T, T) {
    let zero = T::zero();
    let one = T::one();
    let two = one + one;
    let half = one / two;
    let multpl = two + two;

    let cs;
    let sn;

    if c == zero {
        cs = one;
        sn = zero;
    } else if b == zero {
        // Swap rows and columns.
        cs = zero;
        sn = one;
        core::mem::swap(&mut d, &mut a);
        b = -c;
        c = zero;
    } else if (a - d) == zero && fsign(one, b) != fsign(one, c) {
        cs = one;
        sn = zero;
    } else {
        let mut temp = a - d;
        let mut p = half * temp;
        let bcmax = b.abs().gmax(c.abs());
        let bcmis = b.abs().gmin(c.abs()) * fsign(one, b) * fsign(one, c);
        let scale = p.abs().gmax(bcmax);
        let mut z = (p / scale) * p + (bcmax / scale) * bcmis;

        // If z is of the order of the machine accuracy, postpone the
        // decision on the nature of the eigenvalues.
        if z >= multpl * eps {
            // Real eigenvalues. Compute a and d.
            z = p + fsign(scale.sqrt() * z.sqrt(), p);
            a = d + z;
            d = d - (bcmax / z) * bcmis;

            // Compute b and the rotation matrix.
            let tau = lapy2(c, z);
            cs = z / tau;
            sn = c / tau;
            b = b - c;
            c = zero;
        } else {
            // Complex eigenvalues, or real (almost) equal eigenvalues.
            // Make the diagonal elements equal.
            let mut sigma = b + c;
            let mut count = 0_i32;
            loop {
                count += 1;
                let scale = temp.abs().gmax(sigma.abs());
                let mut go_to_10 = false;
                if scale >= safmx2 {
                    sigma = sigma * safmn2;
                    temp = temp * safmn2;
                    if count <= 20 {
                        go_to_10 = true;
                    }
                }
                if !go_to_10 && scale <= safmn2 {
                    sigma = sigma * safmx2;
                    temp = temp * safmx2;
                    if count <= 20 {
                        go_to_10 = true;
                    }
                }
                if !go_to_10 {
                    break;
                }
            }
            p = half * temp;
            let tau = lapy2(sigma, temp);
            let mut cs_local = (half * (one + sigma.abs() / tau)).sqrt();
            let mut sn_local = -(p / (tau * cs_local)) * fsign(one, sigma);

            // [ aa  bb ]   [ a  b ] [ cs -sn ]
            // [ cc  dd ] = [ c  d ] [ sn  cs ]
            let aa = a * cs_local + b * sn_local;
            let bb = -a * sn_local + b * cs_local;
            let cc = c * cs_local + d * sn_local;
            let dd = -c * sn_local + d * cs_local;

            // [ a  b ]   [ cs  sn ] [ aa  bb ]
            // [ c  d ] = [-sn  cs ] [ cc  dd ]
            a = aa * cs_local + cc * sn_local;
            b = (bb * cs_local) + (dd * sn_local);
            c = -(aa * sn_local) + (cc * cs_local);
            d = -bb * sn_local + dd * cs_local;

            temp = half * (a + d);
            a = temp;
            d = temp;

            if c != zero {
                if b == zero {
                    b = -c;
                    c = zero;
                    let temp2 = cs_local;
                    cs_local = -sn_local;
                    sn_local = temp2;
                } else if fsign(one, b) == fsign(one, c) {
                    // Real eigenvalues: reduce to upper triangular form.
                    let sab = b.abs().sqrt();
                    let sac = c.abs().sqrt();
                    let pp = fsign(sab * sac, c);
                    let tau2 = one / (b + c).abs().sqrt();
                    a = temp + pp;
                    d = temp - pp;
                    b = b - c;
                    c = zero;
                    let cs1 = sab * tau2;
                    let sn1 = sac * tau2;
                    let temp2 = cs_local * cs1 - sn_local * sn1;
                    sn_local = cs_local * sn1 + sn_local * cs1;
                    cs_local = temp2;
                }
            }
            cs = cs_local;
            sn = sn_local;
        }
    }

    let rt1r = a;
    let rt2r = d;
    let (rt1i, rt2i) = if c == zero {
        (zero, zero)
    } else {
        let rt1i = b.abs().sqrt() * c.abs().sqrt();
        (rt1i, -rt1i)
    };

    (a, b, c, d, rt1r, rt1i, rt2r, rt2i, cs, sn)
}
