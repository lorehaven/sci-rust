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

/// `cbrt x`: a bit-trick first guess for the inverse cube root refined by four Newton steps and a correction, in branch-free code that the compiler
/// vectorises (the C library's `cbrt` is a scalar call). Subnormal and huge arguments are scaled by a power of eight into the
/// range the steps cover; zero, infinities and NaN come back as they are.
#[inline]
pub(crate) fn cbrt(x: f64) -> f64 {
    const UP: f64 = 18_014_398_509_481_984.0; // 2^54, whose cube root is 2^18
    let a = x.abs();
    let small = a < f64::MIN_POSITIVE;
    let big = a > 1e300;
    let scaled = if small {
        a * UP
    } else if big {
        a * (1.0 / 2.0_f64.powi(300))
    } else {
        a
    };
    let undo = if small {
        1.0 / 262_144.0 // 2^-18
    } else if big {
        2.0_f64.powi(100)
    } else {
        1.0
    };
    let a = if x == 0.0 || !x.is_finite() {
        1.0
    } else {
        scaled
    };
    // z = a^(-1/3) by Newton steps that need no division, then y = a z^2 and one correction from the residual
    let mut z = f64::from_bits(0x553E_F0FF_289D_D796 - a.to_bits() / 3);
    for _ in 0..4 {
        let u = a * z * z * z;
        z *= (4.0 - u) * (1.0 / 3.0);
    }
    let mut y = a * z * z;
    y += (a - y * y * y) * (z * z * (1.0 / 3.0));
    let y = y * undo;
    if x == 0.0 || !x.is_finite() {
        x
    } else {
        f64::from_bits(y.to_bits() | (x.to_bits() & (1 << 63)))
    }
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

/// `x^y` for a normal, positive, finite `x` and finite `y`, when the result is far from overflow and underflow
/// (`|y ln x| < 700`); the second value is that check. The logarithm is carried as a sum of two doubles, so that the product
/// with `y` keeps its accuracy, and the exponential is taken of the rounded product and corrected by the rest.
#[inline(always)]
#[allow(dead_code)] // the stable loops run its two halves apart
fn pow_in_domain(x: f64, y: f64) -> f64 {
    let (hi, lo) = ln_parts(x);
    pow_finish(y, hi, lo)
}

/// `ln x` as the sum of two doubles `(hi, lo)`, for a normal positive finite `x`.
#[inline(always)]
fn ln_parts(x: f64) -> (f64, f64) {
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
    (hi, lo)
}

/// `e^(y (hi + lo))` for the two-double logarithm of [`ln_parts`].
#[inline(always)]
fn pow_finish(y: f64, hi: f64, lo: f64) -> f64 {
    // y * log x as a sum of two doubles
    let ph = y * hi;
    let pl = y.mul_add(hi, -ph) + y * lo;
    let (arg, arg_lo) = two_sum(ph, pl);
    // e^arg by the table series of `exp_core_table`, and the part that did not fit in `arg`; beyond +-700 the argument is clamped and the
    // caller finds the result outside the range it accepts
    let hi_arg = if arg < 700.0 { arg } else { 700.0 };
    let big = exp_core_table::<true>(if hi_arg > -700.0 { hi_arg } else { -700.0 });
    big + big * arg_lo
}

/// `a * b + c`: one fused instruction where the build has them (x86-64-v3), the two operations where it has not (where
/// `mul_add` would be a call into the C library).
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `2^(j/32)` for `j` in `0..32`, each rounded to the nearest double.
const EXP_TABLE: [f64; 32] = [
    1.0,
    1.0218971486541166,
    1.0442737824274138,
    1.0671404006768237,
    1.0905077326652577,
    1.1143867425958924,
    1.1387886347566916,
    1.1637248587775775,
    1.189207115002721,
    1.215247359980469,
    1.241857812073484,
    1.2690509571917332,
    1.2968395546510096,
    1.3252366431597413,
    1.3542555469368927,
    1.383909881963832,
    std::f64::consts::SQRT_2,
    1.4451808069770467,
    1.4768261459394993,
    1.5091644275934228,
    1.5422108254079407,
    1.5759808451078865,
    1.6104903319492543,
    1.645755478153965,
    1.681792830507429,
    1.718619298122478,
    1.7562521603732995,
    1.7947090750031072,
    1.8340080864093424,
    1.8741676341103,
    1.9152065613971474,
    1.9571441241754002,
];

/// `2^(j/32)` minus [`EXP_TABLE`]`[j]`: the part of the value that the double does not hold.
const EXP_TABLE_LO: [f64; 32] = [
    0.0,
    5.109225028973444e-17,
    8.551889705537965e-17,
    -7.899853966841582e-17,
    -3.046782079812471e-17,
    1.0410278456845571e-16,
    8.912812676025408e-17,
    3.8292048369240935e-17,
    3.982015231465646e-17,
    -7.712630692681488e-17,
    4.658027591836937e-17,
    2.667932131342186e-18,
    2.5382502794888315e-17,
    -2.8587312100388614e-17,
    7.70094837980299e-17,
    -6.770511658794786e-17,
    -9.667293313452913e-17,
    -3.0237581349939873e-17,
    -3.483994556892796e-17,
    -1.016455327754295e-16,
    7.949834809697621e-17,
    -1.0136916471278304e-17,
    2.4707192569797888e-17,
    -1.0125679913674773e-16,
    8.199010020581497e-17,
    -1.851380418263111e-17,
    2.960140695448873e-17,
    1.8227458427912087e-17,
    3.283107224245627e-17,
    -6.122763413004143e-17,
    -1.0619946056195963e-16,
    8.960767791036668e-17,
];

/// `e^x` for `|x| <= 700` by a table (`PRECISE`: the table's value as two doubles, which `pow` needs to give exact results
/// where the answer is exact; about 1.5 ulp without): `x = (32 m + j) ln2 / 32 + r` with `|r| <= ln2 / 64`, so that `e^x = 2^m 2^(j/32) e^r` and
/// `e^r` needs only a polynomial of degree six (the truncated term is below 4e-18).  the
/// lookup is a gather where the build has one (AVX2). `ln2 / 32` is carried as two doubles, the first with 27 significant bits,
/// so that the product with the integer is exact.
#[inline(always)]
fn exp_core_table<const PRECISE: bool>(x: f64) -> f64 {
    const LN2_32_HI: f64 = 0.021_660_849_219_188_094;
    const LN2_32_LO: f64 = 1.733_101_967_801_894e-10;
    const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52
    let t = x * 46.166_241_308_446_83 + MAGIC;
    let k = t - MAGIC;
    let n = t.to_bits().wrapping_sub(MAGIC.to_bits()) as i64;
    let r = fma(-k, LN2_32_LO, fma(-k, LN2_32_HI, x));
    let p = r + r
        * r
        * fma(
            r,
            fma(
                r,
                fma(r, fma(r, 1.0 / 720.0, 1.0 / 120.0), 1.0 / 24.0),
                1.0 / 6.0,
            ),
            0.5,
        );
    let j = (n & 31) as usize;
    // 2^(n >> 5) as bits, with no arithmetic shift (which 64-bit lanes lack before AVX-512): (n - j) << 47 is (n >> 5) << 52
    let scale = f64::from_bits((((n - (j as i64)) << 47) + (1023_i64 << 52)) as u64);
    let table = EXP_TABLE[j];
    if PRECISE {
        // one rounding: the table's two parts and the polynomial are summed before they are (the cost is a second gather)
        (table + fma(table, p, EXP_TABLE_LO[j])) * scale
    } else {
        fma(table, p, table) * scale
    }
}

/// Appends `e^x` for every `x` of `xs` to `out`: [`exp_into`] without an array to fill first, so that each result is written
/// once, straight into the new memory. A block with an argument the series cannot take is left to the C library.
pub(crate) fn exp_extend(xs: &[f64], out: &mut Vec<f64>) {
    {
        const BLOCK: usize = 256;
        for xb in xs.chunks(BLOCK) {
            let mut special = false;
            for &x in xb {
                special |= (x.abs() >= 700.0) | x.is_nan();
            }
            // the block is computed in an array on the stack (a loop over slices, which the compiler vectorises) and appended
            let mut res = [0.0_f64; BLOCK];
            let res = &mut res[..xb.len()];
            if special {
                for (o, &x) in res.iter_mut().zip(xb) {
                    *o = x.exp();
                }
            } else {
                for (o, &x) in res.iter_mut().zip(xb) {
                    *o = exp_core_table::<false>(x);
                }
            }
            out.extend_from_slice(res);
        }
    }
}

/// `xs[i]^ys[i]` (`ys` of one element is used for all), or `None` if some pair is outside what the fast path covers (a
/// non-positive, subnormal, infinite or NaN base, a non-finite exponent, a result near overflow or underflow): then the C
/// library's `pow` has to do it.
#[allow(dead_code)] // the stable build streams (`pow_streamed`); the tests use this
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
    {
        // the logarithm and the exponential in two plain loops over a block, each of which the compiler vectorises
        const BLOCK: usize = 256;
        for (b, (xb, ob)) in xs.chunks(BLOCK).zip(out.chunks_mut(BLOCK)).enumerate() {
            let mut hi = [0.0_f64; BLOCK];
            let mut lo = [0.0_f64; BLOCK];
            for ((h, l), &x) in hi.iter_mut().zip(lo.iter_mut()).zip(xb) {
                (*h, *l) = ln_parts(x);
            }
            if let [y] = ys {
                for ((o, &h), &l) in ob.iter_mut().zip(hi.iter()).zip(lo.iter()) {
                    *o = pow_finish(*y, h, l);
                }
            } else {
                let yb = &ys[b * BLOCK..];
                for (((o, &h), &l), &y) in ob.iter_mut().zip(hi.iter()).zip(lo.iter()).zip(yb) {
                    *o = pow_finish(y, h, l);
                }
            }
        }
    }
    // the clamped argument shows as a result at the edge of the range
    let inside = out
        .iter()
        .fold(true, |ok, &v| ok & (v > 1e-300 && v < 1e300));
    inside.then_some(out)
}

/// `out[i] = x[start + i]^y[start + i]` for one part of an array: `fill_x(start, buf)` writes `x[start..]` into `buf`, and
/// `fill_y` the same for the exponents (`scalar_y` is the one exponent, if there is only one). The inputs are converted a block
/// at a time, so no array of the size of the input exists besides the caller's own output. `false` as [`pow_slices`] gives
/// `None`: some pair is outside what the fast path covers, or the result is near overflow or underflow (the caller then
/// discards `out` and lets the C library's `pow` do it).
pub(crate) fn pow_chunk(
    start: usize,
    out: &mut [f64],
    scalar_y: Option<f64>,
    fill_x: &(dyn Fn(usize, &mut [f64]) + Sync),
    fill_y: &(dyn Fn(usize, &mut [f64]) + Sync),
) -> bool {
    const BLOCK: usize = 256;
    let mut inside = true;
    for (b, ob) in out.chunks_mut(BLOCK).enumerate() {
        let at = start + b * BLOCK;
        let len = ob.len();
        let mut xb = [0.0_f64; BLOCK];
        let mut yb = [0.0_f64; BLOCK];
        fill_x(at, &mut xb[..len]);
        let mut ok = true;
        for &x in &xb[..len] {
            ok &= (f64::MIN_POSITIVE..=f64::MAX).contains(&x);
        }
        match scalar_y {
            Some(y) => yb[..len].fill(y),
            None => {
                fill_y(at, &mut yb[..len]);
                for &y in &yb[..len] {
                    ok &= y.is_finite();
                }
            }
        }
        if !ok {
            return false;
        }
        {
            let mut hi = [0.0_f64; BLOCK];
            let mut lo = [0.0_f64; BLOCK];
            for ((h, l), &x) in hi.iter_mut().zip(lo.iter_mut()).zip(&xb[..len]) {
                (*h, *l) = ln_parts(x);
            }
            for (((o, &h), &l), &y) in ob.iter_mut().zip(hi.iter()).zip(lo.iter()).zip(yb.iter()) {
                *o = pow_finish(y, h, l);
            }
        }
        for &v in ob.iter() {
            inside &= v > 1e-300 && v < 1e300;
        }
    }
    inside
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
    fn cbrt_matches_the_library() {
        let mut worst = 0.0_f64;
        let mut x = 1e-300_f64;
        while x < 1e300 {
            for v in [x, -x, x * 1.37, x * 2.9999] {
                worst = worst.max(ulps(cbrt(v), v.cbrt()));
            }
            x *= 1.0123;
        }
        for v in [
            0.0,
            -0.0,
            8.0,
            -27.0,
            1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ] {
            assert!(
                ulps(cbrt(v), v.cbrt()) == 0.0
                    && cbrt(v).is_sign_negative() == v.cbrt().is_sign_negative()
            );
        }
        for v in [
            5e-324,
            -5e-324,
            1e-310,
            1e305,
            -1.7e308,
            f64::MAX,
            f64::MIN_POSITIVE,
        ] {
            let (g, w) = (cbrt(v), v.cbrt());
            assert!(((g - w) / w).abs() <= 2.0 * f64::EPSILON, "{v}: {g} {w}");
        }
        assert!(worst <= 1.0, "worst {worst} ulps");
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
