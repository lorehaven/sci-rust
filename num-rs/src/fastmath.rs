//! `sin` and `cos` in straight-line code: range reduction, then a polynomial, with no table lookups, so that the
//! compiler can vectorise the loop over an array. They are accurate to about one unit in the last place (the C library's
//! are, too, within a unit); they are not bit for bit the C library's, and so NumPy's `sin` and `cos` are compared to
//! twelve digits.

#![allow(clippy::excessive_precision)] // the constants are fdlibm's, written as it writes them

use num_core::Float;

/// The nearest integer (ties to even) of a value below 2^51 in size, by the add-and-subtract trick: no call to the C
/// library's `round`, which the baseline x86-64 instruction set has no instruction for.
#[inline(always)]
fn round_nearest(v: f64) -> f64 {
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    (v + MAGIC) - MAGIC
}

const PIO2_1: f64 = 1.570_796_326_734_125_614_17;
const PIO2_2: f64 = 6.077_100_506_303_965_976_60e-11;
const PIO2_3: f64 = 2.022_266_248_711_166_455_80e-21;
const PIO2_3T: f64 = 8.478_427_660_368_899_569_97e-32;
const TWO_OVER_PI: f64 = std::f64::consts::FRAC_2_PI;
/// Beyond this the reduction below loses its exactness and the C library does the work.
const LIMIT: f64 = 1.0e5;

#[inline(always)]
fn sin_poly(r: f64) -> f64 {
    const S: [f64; 6] = [
        -1.666_666_666_666_663_243_48e-1,
        8.333_333_333_322_489_461_24e-3,
        -1.984_126_982_985_794_931_34e-4,
        2.755_731_370_707_006_767_89e-6,
        -2.505_076_025_340_686_341_95e-8,
        1.589_690_995_211_550_102_21e-10,
    ];
    let z = r * r;
    let poly = S[0] + z * (S[1] + z * (S[2] + z * (S[3] + z * (S[4] + z * S[5]))));
    r + r * z * poly
}

#[inline(always)]
fn cos_poly(r: f64) -> f64 {
    const C: [f64; 6] = [
        4.166_666_666_666_660_190_37e-2,
        -1.388_888_888_887_410_957_49e-3,
        2.480_158_728_947_672_941_78e-5,
        -2.755_731_435_139_066_330_35e-7,
        2.087_572_321_298_174_827_90e-9,
        -1.135_964_755_778_819_482_65e-11,
    ];
    let z = r * r;
    let poly = C[0] + z * (C[1] + z * (C[2] + z * (C[3] + z * (C[4] + z * C[5]))));
    1.0 - 0.5 * z + z * z * poly
}

/// `x` reduced to `r` in `[-pi/4, pi/4]` and the quadrant, for `|x| <= LIMIT`.
fn reduce(x: f64) -> (f64, i64) {
    let n = round_nearest(x * TWO_OVER_PI);
    let r = (((x - n * PIO2_1) - n * PIO2_2) - n * PIO2_3) - n * PIO2_3T;
    (r, n as i64)
}

/// `sin x`.
#[inline]
pub(crate) fn sin(x: f64) -> f64 {
    if x == 0.0 {
        return x; // keeps the sign of zero
    }
    if x.is_nan() || x.abs() > LIMIT {
        return x.sin();
    }
    let (r, n) = reduce(x);
    quadrant(r, n, true)
}

/// The value in quadrant `n` of `sin` (`want_sin`) or `cos`: both polynomials are evaluated and one chosen, with the sign
/// set by flipping the sign bit, so that the loop over an array has no branches.
#[inline(always)]
fn quadrant(r: f64, n: i64, want_sin: bool) -> f64 {
    let (s, c) = (sin_poly(r), cos_poly(r));
    // sin: q=0 s, 1 c, 2 -s, 3 -c; cos: q=0 c, 1 -s, 2 -c, 3 s
    let m = if want_sin { n } else { n + 1 };
    let v = if m & 1 == 0 { s } else { c };
    let negative = if want_sin {
        n & 2 != 0
    } else {
        (n + 1) & 2 != 0
    };
    f64::from_bits(v.to_bits() ^ (u64::from(negative) << 63))
}

/// `cos x`.
#[inline]
pub(crate) fn cos(x: f64) -> f64 {
    if x.is_nan() || x.abs() > LIMIT {
        return x.cos();
    }
    let (r, n) = reduce(x);
    quadrant(r, n, false)
}

/// A function of `f64` applied to any float type through `f64`.
#[inline(always)]
pub(crate) fn through_f64<F: Float>(x: F, f: impl Fn(f64) -> f64) -> F {
    F::from(f(x.to_f64().unwrap_or(f64::NAN))).unwrap_or_else(F::nan)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f64, b: f64) -> f64 {
        if a == b || (a.is_nan() && b.is_nan()) {
            return 0.0;
        }
        (a - b).abs() / b.abs().max(f64::MIN_POSITIVE) / f64::EPSILON
    }

    #[test]
    fn sin_and_cos_match_the_library() {
        let (mut ws, mut wc) = (0.0_f64, 0.0_f64);
        for i in -20_000..20_000 {
            let x = f64::from(i) * 0.4999;
            ws = ws.max(ulps(sin(x), x.sin()));
            wc = wc.max(ulps(cos(x), x.cos()));
        }
        assert!(ws <= 2.0 && wc <= 2.0, "worst {ws} {wc} ulps");
        for x in [
            0.0,
            -0.0,
            1e-300,
            std::f64::consts::PI,
            std::f64::consts::FRAC_PI_2,
            99_999.0,
            1e5,
            1e7,
            1e300,
        ] {
            assert!(ulps(sin(x), x.sin()) < 1e3, "sin {x}");
            assert!(ulps(cos(x), x.cos()) < 1e3, "cos {x}");
        }
        assert!(
            sin(f64::NAN).is_nan()
                && sin(f64::INFINITY).is_nan()
                && cos(f64::NEG_INFINITY).is_nan()
        );
        assert_eq!(sin(-0.0).to_bits(), (-0.0_f64).to_bits());
    }
}
