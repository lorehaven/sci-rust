//! `erfcx`, `erfi` and Dawson's integral for real arguments, as in the Faddeeva package of Steven G. Johnson (which SciPy uses):
//! a continued fraction for large arguments and a table of 100 low-degree Chebyshev polynomials otherwise (generated, in
//! [`super::faddeeva_tables`], generated from the source). A handful of operations per call.

#![allow(clippy::excessive_precision, clippy::unreadable_literal)]

use std::f64::consts::FRAC_2_SQRT_PI;

use super::faddeeva_tables as t;

/// `1 / sqrt(pi)` and `sqrt(pi) / 2`.
const ISPI: f64 = 0.56418958354775628694807945156;
const SPI2: f64 = 0.8862269254527580136490837416705725913990;

/// `erfc(x)` for `y100 = 100 * 4 / (4 + x)`, `x >= 0`, scaled by `exp(x^2)`.
fn erfcx_y100(y100: f64) -> f64 {
    // the table has no entry for y100 = 100 (x = 0), where the value is 1; nor, as in the C code, for NaN
    if (0.0..100.0).contains(&y100) {
        t::erfcx_poly(y100 as usize, y100)
    } else {
        1.0
    }
}

/// `erfcx(x) = exp(x^2) erfc(x)`.
pub(super) fn erfcx(x: f64) -> f64 {
    if x >= 0.0 {
        if x > 50.0 {
            if x > 5e7 {
                return ISPI / x;
            }
            return ISPI * ((x * x) * (x * x + 4.5) + 2.0) / (x * ((x * x) * (x * x + 5.0) + 3.75));
        }
        erfcx_y100(400.0 / (4.0 + x))
    } else if x < -26.7 {
        f64::INFINITY
    } else if x < -6.1 {
        2.0 * (x * x).exp()
    } else {
        2.0 * (x * x).exp() - erfcx_y100(400.0 / (4.0 - x))
    }
}

/// `w_im(y100, x)`: the imaginary part of the Faddeeva function at the real `x >= 0`, with `y100 = 100 / (1 + x)`.
fn w_im_y100(y100: f64, x: f64) -> f64 {
    if y100.is_nan() {
        return f64::NAN;
    }
    let n = y100 as usize;
    if n < 99 {
        t::w_im_poly(n, y100)
    } else {
        // the Taylor expansion for small x: (2 / sqrt(pi)) (x - 2/3 x^3 + 4/15 x^5 - 8/105 x^7)
        let x2 = x * x;
        x * (FRAC_2_SQRT_PI
            - x2 * (0.75225277806367504925
                - x2 * (0.30090111122547001970 - x2 * 0.085971746064420005629)))
    }
}

/// `Im w(x) = 2 Dawson(x) / sqrt(pi)` for real `x`.
fn w_im(x: f64) -> f64 {
    if x >= 0.0 {
        if x > 45.0 {
            if x > 5e7 {
                return ISPI / x;
            }
            return ISPI * ((x * x) * (x * x - 4.5) + 2.0) / (x * ((x * x) * (x * x - 5.0) + 3.75));
        }
        w_im_y100(100.0 / (1.0 + x), x)
    } else {
        if x < -45.0 {
            if x < -5e7 {
                return ISPI / x;
            }
            return ISPI * ((x * x) * (x * x - 4.5) + 2.0) / (x * ((x * x) * (x * x - 5.0) + 3.75));
        }
        -w_im_y100(100.0 / (1.0 - x), -x)
    }
}

/// `erfi(x) = -i erf(ix)`.
pub(super) fn erfi(x: f64) -> f64 {
    if x * x > 720.0 {
        return if x > 0.0 {
            f64::INFINITY
        } else {
            f64::NEG_INFINITY
        };
    }
    (x * x).exp() * w_im(x)
}

/// Dawson's integral `exp(-x^2) * integral_0^x exp(t^2) dt`.
pub(super) fn dawsn(x: f64) -> f64 {
    SPI2 * w_im(x)
}
