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

// ---- pow ---------------------------------------------------------------------------------------------------------------

pub(crate) const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-1; // 42 bits, so that e * LN2_HI is exact for |e| < 2^11
pub(crate) const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;

/// The coefficients 1/3, 1/5, ..., 1/27 of the series that turns `s^3 * p(s^2)` into `atanh(s) - s`.
pub(crate) const ATANH_TAIL: [f64; 13] = [
    1.0 / 3.0,
    1.0 / 5.0,
    1.0 / 7.0,
    1.0 / 9.0,
    1.0 / 11.0,
    1.0 / 13.0,
    1.0 / 15.0,
    1.0 / 17.0,
    1.0 / 19.0,
    1.0 / 21.0,
    1.0 / 23.0,
    1.0 / 25.0,
    1.0 / 27.0,
];

/// `a + b` as the rounded sum and its exact error (Knuth's two-sum).
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// [`pow_in_domain`] for the vector kernel's tail.
#[cfg(portable_simd_available)]
pub(crate) fn pow_scalar(x: f64, y: f64) -> f64 {
    pow_in_domain(x, y)
}

/// `x^y` for a normal, positive, finite `x` and finite `y`, when the result is far from overflow and underflow
/// (`|y ln x| < 700`); the second value is that check. The logarithm is carried as a sum of two doubles, so that the product
/// with `y` keeps its accuracy, and the exponential is taken of the rounded product and corrected by the rest.
#[inline(always)]
fn pow_in_domain(x: f64, y: f64) -> f64 {
    const MANT: u64 = (1 << 52) - 1;
    const TWO52: f64 = 4_503_599_627_370_496.0;
    let bits = x.to_bits();
    let mut m = f64::from_bits((bits & MANT) | (1023 << 52));
    // the exponent as a float without an integer-to-float conversion (which AVX2 has no packed form of): the biased exponent
    // in the mantissa of 2^52
    let mut ef = f64::from_bits(0x4330_0000_0000_0000 | (bits >> 52)) - TWO52 - 1023.0;
    // m in [sqrt(1/2), sqrt(2)) keeps the series short
    let high = m > std::f64::consts::SQRT_2;
    m = if high { m * 0.5 } else { m };
    ef += if high { 1.0 } else { 0.0 };
    // log m = 2 atanh(s), s = (m - 1) / (m + 1), with s as the sum s_hi + s_lo
    let num = m - 1.0;
    let (den, den_lo) = two_sum(m, 1.0);
    let inv = 1.0 / den;
    let s_hi = num * inv;
    let rem = (-s_hi).mul_add(den, num) - s_hi * den_lo;
    let s_lo = rem * inv;
    let s2 = s_hi * s_hi;
    // the series in Estrin's arrangement: the pairs are independent and the chain of dependent steps is short
    let (x2, x4) = (s2 * s2, s2 * s2 * (s2 * s2));
    let c = ATANH_TAIL;
    let q = |i: usize| c[2 * i] + c[2 * i + 1] * s2;
    let r0 = q(0) + x2 * q(1);
    let r1 = q(2) + x2 * q(3);
    let r2 = q(4) + x2 * q(5);
    let r3 = c[12];
    let p = (r0 + x4 * r1) + (x4 * x4) * (r2 + x4 * r3);
    let tail = 2.0 * s_hi * s2 * p;
    let (hi, lo1) = two_sum(ef * LN2_HI, 2.0 * s_hi);
    let lo = lo1 + (ef * LN2_LO + 2.0 * s_lo + tail);
    // y * log x as a sum of two doubles
    let ph = y * hi;
    let pl = y.mul_add(hi, -ph) + y * lo;
    let (arg, arg_lo) = two_sum(ph, pl);
    // e^arg by the series of `exp_core`, and the part that did not fit in `arg`; beyond +-700 the argument is clamped and the
    // caller finds the result outside the range it accepts
    let big = exp_core(arg.clamp(-700.0, 700.0));
    big + big * arg_lo
}

/// `e^x` for `|x| < 708` as straight-line code (see [`exp`]).
#[inline(always)]
fn exp_core(x: f64) -> f64 {
    let t = x * std::f64::consts::LOG2_E + 6_755_399_441_055_744.0;
    let k = t - 6_755_399_441_055_744.0;
    let n = t
        .to_bits()
        .wrapping_sub(6_755_399_441_055_744.0_f64.to_bits()) as i64;
    let r = (x - k * 6.931_471_803_691_238_164_90e-1) - k * 1.908_214_929_270_587_700_02e-10;
    let r2 = r * r;
    let r4 = r2 * r2;
    let r8 = r4 * r4;
    let a0 = 1.0 + r;
    let a1 = 0.5 + r * (1.0 / 6.0);
    let a2 = 1.0 / 24.0 + r * (1.0 / 120.0);
    let a3 = 1.0 / 720.0 + r * (1.0 / 5_040.0);
    let a4 = 1.0 / 40_320.0 + r * (1.0 / 362_880.0);
    let a5 = 1.0 / 3_628_800.0 + r * (1.0 / 39_916_800.0);
    let a6 = 1.0 / 479_001_600.0 + r * (1.0 / 6_227_020_800.0);
    let p = (a0 + r2 * a1) + r4 * (a2 + r2 * a3) + r8 * ((a4 + r2 * a5) + r4 * a6);
    p * f64::from_bits(((n + 1023) as u64) << 52)
}

/// `xs[i]^ys[i]` (`ys` of one element is used for all), or `None` if some pair is outside what the fast path covers (a
/// non-positive, subnormal, infinite or NaN base, a non-finite exponent, a result near overflow or underflow): then the C
/// library's `pow` has to do it.
pub(crate) fn pow_slices(xs: &[f64], ys: &[f64]) -> Option<Vec<f64>> {
    if ys.len() != 1 && ys.len() != xs.len() {
        return None;
    }
    let inputs_ok = xs.iter().fold(true, |ok, &x| {
        ok & (f64::MIN_POSITIVE..=f64::MAX).contains(&x)
    }) && ys.iter().all(|y| y.is_finite());
    if !inputs_ok {
        return None;
    }
    let mut out = vec![0.0; xs.len()];
    #[cfg(portable_simd_available)]
    crate::vector::pow_into(xs, ys, &mut out);
    #[cfg(not(portable_simd_available))]
    if let [y] = ys {
        for (o, &x) in out.iter_mut().zip(xs) {
            *o = pow_in_domain(x, *y);
        }
    } else {
        for ((o, &x), &y) in out.iter_mut().zip(xs).zip(ys) {
            *o = pow_in_domain(x, y);
        }
    }
    // the clamped argument shows as a result at the edge of the range
    let inside = out
        .iter()
        .fold(true, |ok, &v| ok & (v > 1e-300 && v < 1e300));
    inside.then_some(out)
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
    fn pow_matches_the_library() {
        let mut worst = 0.0_f64;
        let xs: Vec<f64> = (1..4000).map(|i| f64::from(i) * 0.0731 + 1e-3).collect();
        for y in [2.5, -0.37, 0.5, 3.0, 17.25, -4.0, 1.0 / 3.0, 0.0, 1.0, 10.5] {
            if let Some(got) = pow_slices(&xs, &[y]) {
                for (g, x) in got.iter().zip(&xs) {
                    worst = worst.max(ulps(*g, x.powf(y)));
                }
            }
        }
        let ys: Vec<f64> = xs.iter().map(|x| (x * 7.0).sin() * 6.0).collect();
        let small: Vec<f64> = xs.iter().map(|x| x.min(50.0)).collect();
        if let Some(got) = pow_slices(&small, &ys) {
            for ((g, x), y) in got.iter().zip(&small).zip(&ys) {
                worst = worst.max(ulps(*g, x.powf(*y)));
            }
        }
        assert!(worst <= 3.0, "worst {worst} ulps");
        assert_eq!(pow_slices(&[1.0, 2.0], &[0.0]).unwrap(), [1.0, 1.0]);
        assert_eq!(pow_slices(&[1.0, 2.0], &[5.0]).unwrap()[0], 1.0);
        assert!(pow_slices(&[-2.0], &[3.0]).is_none());
        assert!(pow_slices(&[0.0], &[3.0]).is_none());
        assert!(pow_slices(&[f64::NAN], &[3.0]).is_none());
        assert!(pow_slices(&[10.0], &[500.0]).is_none());
        assert!(pow_slices(&[2.0, 3.0], &[1.0, 2.0, 3.0]).is_none());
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
