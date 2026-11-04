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
#[cfg_attr(not(portable_simd_available), allow(dead_code))] // the stable loops run its two halves apart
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
    let scale = f64::from_bits((((n >> 5) + 1023) as u64) << 52);
    let table = EXP_TABLE[j];
    if PRECISE {
        // one rounding: the table's two parts and the polynomial are summed before they are (the cost is a second gather)
        (table + fma(table, p, EXP_TABLE_LO[j])) * scale
    } else {
        fma(table, p, table) * scale
    }
}

/// `out[i] = e^xs[i]`, in the same straight-line steps for every element so that the compiler vectorises the loop (with the
/// `simd` feature, four at a time by `std::simd`). Accurate to about one unit in the last place, as the C library's is, though
/// not bit for bit the same. A value outside `|x| < 700` (and a NaN) is left to the C library, which sets the overflow and
/// underflow exactly: the loop computes every element with the argument clamped, and a second pass runs only if one was clamped.
pub(crate) fn exp_into(xs: &[f64], out: &mut [f64]) {
    debug_assert_eq!(xs.len(), out.len());
    #[cfg(portable_simd_available)]
    {
        out.copy_from_slice(xs);
        crate::vector::exp_slice(out);
    }
    #[cfg(not(portable_simd_available))]
    {
        // blocks of a few hundred values: the clamp and the series are two plain loops over a block, each of which the
        // compiler vectorises (a single loop with the flag and the series together it leaves scalar)
        const BLOCK: usize = 256;
        let mut outside = false;
        for (xb, ob) in xs.chunks(BLOCK).zip(out.chunks_mut(BLOCK)) {
            let mut arg = [0.0_f64; BLOCK];
            let arg = &mut arg[..xb.len()];
            let mut any = false;
            for (a, &x) in arg.iter_mut().zip(xb) {
                // `min`/`max` as selects are the instructions' own rule (a NaN becomes the bound, and is redone below)
                let hi = if x < 700.0 { x } else { 700.0 };
                *a = if hi > -700.0 { hi } else { -700.0 };
                any |= x.is_nan() || x.abs() >= 700.0;
            }
            for (o, &a) in ob.iter_mut().zip(arg.iter()) {
                *o = exp_core_table::<false>(a);
            }
            outside |= any;
        }
        if outside {
            for (o, &x) in out.iter_mut().zip(xs) {
                if x.is_nan() || x.abs() >= 700.0 {
                    *o = x.exp();
                }
            }
        }
    }
}

/// `xs[i]^ys[i]` (`ys` of one element is used for all), or `None` if some pair is outside what the fast path covers (a
/// non-positive, subnormal, infinite or NaN base, a non-finite exponent, a result near overflow or underflow): then the C
/// library's `pow` has to do it.
#[cfg_attr(not(portable_simd_available), allow(dead_code))] // the stable build streams (`pow_streamed`); the tests use this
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

/// [`pow_slices`] without the inputs and the output as whole arrays: `fill_x(start, buf)` writes `x[start..]` into `buf` (and
/// `fill_y` the same for the exponents; for `scalar_y` it is called once, for a buffer of one), and `sink` takes the results
/// block by block, so that the only array of the size of the input that exists is the caller's own output. `None` as
/// [`pow_slices`] gives it (the caller then throws away what `sink` was given).
pub(crate) fn pow_streamed(
    n: usize,
    scalar_y: bool,
    mut fill_x: impl FnMut(usize, &mut [f64]),
    mut fill_y: impl FnMut(usize, &mut [f64]),
    mut sink: impl FnMut(&[f64]),
) -> Option<()> {
    #[cfg(portable_simd_available)]
    {
        let mut xs = vec![0.0; n];
        fill_x(0, &mut xs);
        let mut ys = vec![0.0; if scalar_y { 1 } else { n }];
        fill_y(0, &mut ys);
        sink(&pow_slices(&xs, &ys)?);
        Some(())
    }
    #[cfg(not(portable_simd_available))]
    {
        const BLOCK: usize = 256;
        let mut y_scalar = [0.0_f64; 1];
        if scalar_y {
            fill_y(0, &mut y_scalar);
            if !y_scalar[0].is_finite() {
                return None;
            }
        }
        let mut inside = true;
        let mut start = 0;
        while start < n {
            let len = BLOCK.min(n - start);
            let mut xb = [0.0_f64; BLOCK];
            let mut yb = [0.0_f64; BLOCK];
            let mut hi = [0.0_f64; BLOCK];
            let mut lo = [0.0_f64; BLOCK];
            let mut ob = [0.0_f64; BLOCK];
            fill_x(start, &mut xb[..len]);
            let mut ok = true;
            for &x in &xb[..len] {
                ok &= (f64::MIN_POSITIVE..=f64::MAX).contains(&x);
            }
            if !scalar_y {
                fill_y(start, &mut yb[..len]);
                for &y in &yb[..len] {
                    ok &= y.is_finite();
                }
            }
            if !ok {
                return None;
            }
            for ((h, l), &x) in hi.iter_mut().zip(lo.iter_mut()).zip(&xb[..len]) {
                (*h, *l) = ln_parts(x);
            }
            if scalar_y {
                let y = y_scalar[0];
                for ((o, &h), &l) in ob[..len].iter_mut().zip(hi.iter()).zip(lo.iter()) {
                    *o = pow_finish(y, h, l);
                }
            } else {
                for (((o, &h), &l), &y) in ob[..len]
                    .iter_mut()
                    .zip(hi.iter())
                    .zip(lo.iter())
                    .zip(yb.iter())
                {
                    *o = pow_finish(y, h, l);
                }
            }
            for &v in &ob[..len] {
                inside &= v > 1e-300 && v < 1e300;
            }
            sink(&ob[..len]);
            start += len;
        }
        inside.then_some(())
    }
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
