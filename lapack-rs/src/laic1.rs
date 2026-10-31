//! Incremental condition estimation step, complex: `claic1`, `zlaic1`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! Given the extreme singular value `sest` of an order-`j` triangular
//! factor `L` with singular vector `x`, and the next row `(w, gamma)`,
//! computes the extreme singular value `sestpr` of the order-`j+1` factor
//! and the rotation `(s, c)` that gives its singular vector:
//! `job = 1` tracks the largest, `job = 2` the smallest.
//!
//! # Arguments
//! - `job`: `1` for the largest, `2` for the smallest singular value.
//! - `j`: The length of `x` and `w`.
//! - `x`, `sest`, `w`, `gamma`: The current estimate and the new row.
//!
//! # Returns
//! `(sestpr, s, c)`. The real forms are in [`crate::lasmall`].

#![allow(
    clippy::float_cmp,
    clippy::imprecise_flops,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::suboptimal_flops,
    clippy::while_float
)]

use fortran_array::prelude::*;
use num_core::complex::Complex;

use crate::blas::dot::dot;
use crate::lamch::{MachineParam, dlamch, slamch};

macro_rules! laic1_complex {
    ($(#[$doc:meta])* $name:ident, $r:ty, $lamch:ident) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(
            job: i32, j: i32, x: &FortranArray<Complex<$r>>, sest: $r,
            w: &FortranArray<Complex<$r>>, gamma: Complex<$r>,
        ) -> ($r, Complex<$r>, Complex<$r>) {
            type Z = Complex<$r>;
            let (zero, one, two, half, four): ($r, $r, $r, $r, $r) = (0.0, 1.0, 2.0, 0.5, 4.0);
            let cr = |v: $r| Z::new(v, 0.0);
            let neg = |z: Z| Z::new(-z.re, -z.im);
            let eps = $lamch(MachineParam::Eps);
            let alpha = dot(j, x, 1, w, 1, true);
            let (absalp, absgam, absest) = (alpha.norm(), gamma.norm(), sest.abs());
            let (mut s, mut c, mut sestpr) = (cr(zero), cr(zero), zero);
            // DBLE(SQRT(S*DCONJG(S)+C*DCONJG(C)))
            let nrm = |s: Z, c: Z| -> $r {
                let q = s * s.conj() + c * c.conj();
                q.re.sqrt()
            };
            // SQRT of a complex with zero imaginary part and non-negative real part
            let csq = |v: $r| Z::new(v.sqrt(), 0.0);
            if job == 1 {
                if sest == zero {
                    let s1 = absgam.max(absalp);
                    if s1 == zero {
                        s = cr(zero);
                        c = cr(one);
                        sestpr = zero;
                    } else {
                        s = alpha.fortran_div(cr(s1));
                        c = gamma.fortran_div(cr(s1));
                        let tmp = nrm(s, c);
                        s = s.fortran_div(cr(tmp));
                        c = c.fortran_div(cr(tmp));
                        sestpr = s1 * tmp;
                    }
                } else if absgam <= eps * absest {
                    s = cr(one);
                    c = cr(zero);
                    let tmp = absest.max(absalp);
                    let s1 = absest / tmp;
                    let s2 = absalp / tmp;
                    sestpr = tmp * (s1 * s1 + s2 * s2).sqrt();
                } else if absalp <= eps * absest {
                    let (s1, s2) = (absgam, absest);
                    if s1 <= s2 {
                        s = cr(one);
                        c = cr(zero);
                        sestpr = s2;
                    } else {
                        s = cr(zero);
                        c = cr(one);
                        sestpr = s1;
                    }
                } else if absest <= eps * absalp || absest <= eps * absgam {
                    let (s1, s2) = (absgam, absalp);
                    if s1 <= s2 {
                        let tmp = s1 / s2;
                        let scl = (one + tmp * tmp).sqrt();
                        sestpr = s2 * scl;
                        s = alpha.fortran_div(cr(s2)).fortran_div(cr(scl));
                        c = gamma.fortran_div(cr(s2)).fortran_div(cr(scl));
                    } else {
                        let tmp = s2 / s1;
                        let scl = (one + tmp * tmp).sqrt();
                        sestpr = s1 * scl;
                        s = alpha.fortran_div(cr(s1)).fortran_div(cr(scl));
                        c = gamma.fortran_div(cr(s1)).fortran_div(cr(scl));
                    }
                } else {
                    let zeta1 = absalp / absest;
                    let zeta2 = absgam / absest;
                    let b = (one - zeta1 * zeta1 - zeta2 * zeta2) * half;
                    c = cr(zeta1 * zeta1);
                    let t = if b > zero {
                        let den = cr(b) + csq(b * b + c.re);
                        c.fortran_div(den).re
                    } else {
                        (csq(b * b + c.re) - cr(b)).re
                    };
                    let sine = neg(alpha.fortran_div(cr(absest))).fortran_div(cr(t));
                    let cosine = neg(gamma.fortran_div(cr(absest))).fortran_div(cr(one + t));
                    let tmp = nrm(sine, cosine);
                    s = sine.fortran_div(cr(tmp));
                    c = cosine.fortran_div(cr(tmp));
                    sestpr = (t + one).sqrt() * absest;
                }
            } else if job == 2 {
                if sest == zero {
                    sestpr = zero;
                    let (sine, cosine) = if absgam.max(absalp) == zero {
                        (cr(one), cr(zero))
                    } else {
                        (neg(gamma.conj()), alpha.conj())
                    };
                    let s1 = sine.norm().max(cosine.norm());
                    s = sine.fortran_div(cr(s1));
                    c = cosine.fortran_div(cr(s1));
                    let tmp = nrm(s, c);
                    s = s.fortran_div(cr(tmp));
                    c = c.fortran_div(cr(tmp));
                } else if absgam <= eps * absest {
                    s = cr(zero);
                    c = cr(one);
                    sestpr = absgam;
                } else if absalp <= eps * absest {
                    let (s1, s2) = (absgam, absest);
                    if s1 <= s2 {
                        s = cr(zero);
                        c = cr(one);
                        sestpr = s1;
                    } else {
                        s = cr(one);
                        c = cr(zero);
                        sestpr = s2;
                    }
                } else if absest <= eps * absalp || absest <= eps * absgam {
                    let (s1, s2) = (absgam, absalp);
                    if s1 <= s2 {
                        let tmp = s1 / s2;
                        let scl = (one + tmp * tmp).sqrt();
                        sestpr = absest * (tmp / scl);
                        s = neg(gamma.conj().fortran_div(cr(s2))).fortran_div(cr(scl));
                        c = alpha.conj().fortran_div(cr(s2)).fortran_div(cr(scl));
                    } else {
                        let tmp = s2 / s1;
                        let scl = (one + tmp * tmp).sqrt();
                        sestpr = absest / scl;
                        s = neg(gamma.conj().fortran_div(cr(s1))).fortran_div(cr(scl));
                        c = alpha.conj().fortran_div(cr(s1)).fortran_div(cr(scl));
                    }
                } else {
                    let zeta1 = absalp / absest;
                    let zeta2 = absgam / absest;
                    let norma = (one + zeta1 * zeta1 + zeta1 * zeta2).max(zeta1 * zeta2 + zeta2 * zeta2);
                    let test = one + two * (zeta1 - zeta2) * (zeta1 + zeta2);
                    let (sine, cosine);
                    if test >= zero {
                        let b = (zeta1 * zeta1 + zeta2 * zeta2 + one) * half;
                        c = cr(zeta2 * zeta2);
                        let t = c.fortran_div(cr(b + (b * b - c.re).abs().sqrt())).re;
                        sine = alpha.fortran_div(cr(absest)).fortran_div(cr(one - t));
                        cosine = neg(gamma.fortran_div(cr(absest))).fortran_div(cr(t));
                        sestpr = (t + four * eps * eps * norma).sqrt() * absest;
                    } else {
                        let b = (zeta2 * zeta2 + zeta1 * zeta1 - one) * half;
                        c = cr(zeta1 * zeta1);
                        let t = if b >= zero {
                            neg(c).fortran_div(cr(b) + csq(b * b + c.re)).re
                        } else {
                            (cr(b) - csq(b * b + c.re)).re
                        };
                        sine = neg(alpha.fortran_div(cr(absest))).fortran_div(cr(t));
                        cosine = neg(gamma.fortran_div(cr(absest))).fortran_div(cr(one + t));
                        sestpr = (one + t + four * eps * eps * norma).sqrt() * absest;
                    }
                    let tmp = nrm(sine, cosine);
                    s = sine.fortran_div(cr(tmp));
                    c = cosine.fortran_div(cr(tmp));
                }
            }
            (sestpr, s, c)
        }
    };
}

laic1_complex!(
    /// Complex Single Precision implementation of `laic1`
    claic1,
    f32,
    slamch
);
laic1_complex!(
    /// Complex Double Precision implementation of `laic1`
    zlaic1,
    f64,
    dlamch
);
