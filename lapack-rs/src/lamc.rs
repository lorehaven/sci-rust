//! Runtime probes of the floating point arithmetic: `lamc1`..`lamc5`.
//!
//! # [Original] Online Documentation
//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)
//!
//! # Purpose
//! The historical `lamch` determined the machine parameters by experiment
//! rather than by asking the language. These are the experiments, ported
//! step for step from the reference `INSTALL/dlamchf77.f`:
//! - `lamc1`: base, significand digits, whether addition rounds, and whether
//!   rounding follows IEEE 754 round-to-nearest-even.
//! - `lamc2`: everything `lamc1` finds plus the relative epsilon, the exponent
//!   range and the smallest and largest normal values.
//! - `lamc4`: the minimum exponent, found by repeated division from `start`.
//! - `lamc5`: the maximum exponent and the largest finite value, given the
//!   parameters above.
//!
//! # Note
//! The reference caches results in `SAVE`d locals; here every call simply
//! recomputes, which is observably the same. `lamc2` does not print the
//! reference's "EMIN may be incorrect" warning, as a library has no business
//! writing to stdout; the probes are exact on IEEE hardware.
//!
//! `lamch` itself does not use these -- it answers from the type's constants --
//! so they exist for completeness and are checked against those constants.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::suboptimal_flops,
    clippy::derive_partial_eq_without_eq,
    clippy::while_float
)]

use crate::lamc3::{dlamc3, slamc3};

/// The parameters found by `lamc2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lamc2<T> {
    /// The base of the arithmetic.
    pub beta: i32,
    /// The number of base-`beta` digits in the significand.
    pub t: i32,
    /// Whether addition rounds rather than truncates.
    pub rnd: bool,
    /// The smallest positive value with `1 + eps != 1`.
    pub eps: T,
    /// The minimum exponent before underflow.
    pub emin: i32,
    /// The smallest normal value, `beta^(emin-1)`.
    pub rmin: T,
    /// The maximum exponent before overflow.
    pub emax: i32,
    /// The largest finite value, `(1 - beta^-t) * beta^emax`.
    pub rmax: T,
}

macro_rules! lamc_impl {
    ($t:ty, $lamc1:ident, $lamc2:ident, $lamc4:ident, $lamc5:ident, $lamc3:ident, $ty:literal) => {
        #[doc = concat!("Real ", $ty, " precision implementation of `lamc1`: returns `(beta, t, rnd, ieee1)`.")]
        #[must_use]
        pub fn $lamc1() -> (i32, i32, bool, bool) {
            let one: $t = 1.0;
            let mut a: $t = 1.0;
            let mut c: $t = 1.0;
            while c == one {
                a *= 2.0;
                c = $lamc3(a, one);
                c = $lamc3(c, -a);
            }
            let mut b: $t = 1.0;
            c = $lamc3(a, b);
            while c == a {
                b *= 2.0;
                c = $lamc3(a, b);
            }
            let qtr = one / 4.0;
            let savec = c;
            c = $lamc3(c, -a);
            let beta = (c + qtr) as i32;
            let b = beta as $t;
            let mut f = $lamc3(b / 2.0, -b / 100.0);
            c = $lamc3(f, a);
            let mut rnd = c == a;
            f = $lamc3(b / 2.0, b / 100.0);
            c = $lamc3(f, a);
            if rnd && c == a {
                rnd = false;
            }
            let t1 = $lamc3(b / 2.0, a);
            let t2 = $lamc3(b / 2.0, savec);
            let ieee1 = t1 == a && t2 > savec && rnd;
            let mut t = 0;
            a = 1.0;
            c = 1.0;
            while c == one {
                t += 1;
                a *= beta as $t;
                c = $lamc3(a, one);
                c = $lamc3(c, -a);
            }
            (beta, t, rnd, ieee1)
        }

        #[doc = concat!("Real ", $ty, " precision implementation of `lamc4`: the minimum exponent probed downward from `start` in base `base`.")]
        #[must_use]
        pub fn $lamc4(start: $t, base: i32) -> i32 {
            let zero: $t = 0.0;
            let mut a = start;
            let rbase = 1.0 / base as $t;
            let mut emin = 1;
            let mut b1 = $lamc3(a * rbase, zero);
            let (mut c1, mut c2, mut d1, mut d2) = (a, a, a, a);
            while c1 == a && c2 == a && d1 == a && d2 == a {
                emin -= 1;
                a = b1;
                b1 = $lamc3(a / base as $t, zero);
                c1 = $lamc3(b1 * base as $t, zero);
                d1 = zero;
                for _ in 0..base {
                    d1 += b1;
                }
                let b2 = $lamc3(a * rbase, zero);
                c2 = $lamc3(b2 / rbase, zero);
                d2 = zero;
                for _ in 0..base {
                    d2 += b2;
                }
            }
            emin
        }

        #[doc = concat!("Real ", $ty, " precision implementation of `lamc5`: returns `(emax, rmax)` for the given base, digits, `emin` and IEEE flag.")]
        #[must_use]
        pub fn $lamc5(beta: i32, p: i32, emin: i32, ieee: bool) -> (i32, $t) {
            let (zero, one): ($t, $t) = (0.0, 1.0);
            let mut lexp = 1;
            let mut exbits = 1;
            let mut try_ = lexp * 2;
            while try_ <= -emin {
                lexp = try_;
                exbits += 1;
                try_ = lexp * 2;
            }
            let uexp = if lexp == -emin {
                lexp
            } else {
                exbits += 1;
                try_
            };
            let expsum = if uexp + emin > -lexp - emin {
                2 * lexp
            } else {
                2 * uexp
            };
            let mut emax = expsum + emin - 1;
            let nbits = 1 + exbits + p;
            if nbits % 2 == 1 && beta == 2 {
                emax -= 1;
            }
            if ieee {
                emax -= 1;
            }
            let recbas = one / beta as $t;
            let mut z = beta as $t - one;
            let mut y = zero;
            let mut oldy = zero;
            for _ in 0..p {
                z *= recbas;
                if y < one {
                    oldy = y;
                }
                y = $lamc3(y, z);
            }
            if y >= one {
                y = oldy;
            }
            for _ in 0..emax {
                y = $lamc3(y * beta as $t, zero);
            }
            (emax, y)
        }

        #[doc = concat!("Real ", $ty, " precision implementation of `lamc2`.")]
        #[must_use]
        pub fn $lamc2() -> Lamc2<$t> {
            let (zero, one, two): ($t, $t, $t) = (0.0, 1.0, 2.0);
            let (beta, t, rnd, ieee1) = $lamc1();
            let mut b = beta as $t;
            let a = b.powi(-t);
            let mut leps = a;
            b = two / 3.0;
            let half = one / 2.0;
            let sixth = $lamc3(b, -half);
            let third = $lamc3(sixth, sixth);
            b = $lamc3(third, -half);
            b = $lamc3(b, sixth);
            b = b.abs();
            if b < leps {
                b = leps;
            }
            leps = 1.0;
            while leps > b && b > zero {
                leps = b;
                let mut c = $lamc3(half * leps, two.powi(5) * (leps * leps));
                c = $lamc3(half, -c);
                b = $lamc3(half, c);
                c = $lamc3(half, -b);
                b = $lamc3(half, c);
            }
            if a < leps {
                leps = a;
            }
            let rbase = one / beta as $t;
            let mut small = one;
            for _ in 0..3 {
                small = $lamc3(small * rbase, zero);
            }
            let a = $lamc3(one, small);
            let ngpmin = $lamc4(one, beta);
            let ngnmin = $lamc4(-one, beta);
            let gpmin = $lamc4(a, beta);
            let gnmin = $lamc4(-a, beta);
            let mut ieee = false;
            let lemin;
            if ngpmin == ngnmin && gpmin == gnmin {
                if ngpmin == gpmin {
                    lemin = ngpmin;
                } else if gpmin - ngpmin == 3 {
                    lemin = ngpmin - 1 + t;
                    ieee = true;
                } else {
                    lemin = ngpmin.min(gpmin);
                }
            } else if ngpmin == gpmin && ngnmin == gnmin {
                lemin = if (ngpmin - ngnmin).abs() == 1 {
                    ngpmin.max(ngnmin)
                } else {
                    ngpmin.min(ngnmin)
                };
            } else if (ngpmin - ngnmin).abs() == 1 && gpmin == gnmin {
                lemin = if gpmin - ngpmin.min(ngnmin) == 3 {
                    ngpmin.max(ngnmin) - 1 + t
                } else {
                    ngpmin.min(ngnmin)
                };
            } else {
                lemin = ngpmin.min(ngnmin).min(gpmin).min(gnmin);
            }
            ieee = ieee || ieee1;
            let mut rmin: $t = 1.0;
            for _ in 0..(1 - lemin) {
                rmin = $lamc3(rmin * rbase, zero);
            }
            let (emax, rmax) = $lamc5(beta, t, lemin, ieee);
            Lamc2 {
                beta,
                t,
                rnd,
                eps: leps,
                emin: lemin,
                rmin,
                emax,
                rmax,
            }
        }
    };
}

lamc_impl!(f32, slamc1, slamc2, slamc4, slamc5, slamc3, "single");
lamc_impl!(f64, dlamc1, dlamc2, dlamc4, dlamc5, dlamc3, "double");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn double_matches_ieee() {
        assert_eq!(dlamc1(), (2, 53, true, true));
        let p = dlamc2();
        assert_eq!(
            (p.beta, p.t, p.rnd, p.emin, p.emax),
            (2, 53, true, -1021, 1024)
        );
        assert_eq!(p.eps, f64::EPSILON / 2.0);
        assert_eq!(p.rmin, f64::MIN_POSITIVE);
        assert_eq!(p.rmax, f64::MAX);
        assert_eq!(dlamc4(1.0, 2), -1073); // probes through the subnormals
        assert_eq!(dlamc5(2, 53, -1021, true), (1024, f64::MAX));
    }

    #[test]
    fn single_matches_ieee() {
        assert_eq!(slamc1(), (2, 24, true, true));
        let p = slamc2();
        assert_eq!(
            (p.beta, p.t, p.rnd, p.emin, p.emax),
            (2, 24, true, -125, 128)
        );
        assert_eq!(p.eps, f32::EPSILON / 2.0);
        assert_eq!(p.rmin, f32::MIN_POSITIVE);
        assert_eq!(p.rmax, f32::MAX);
    }
}
