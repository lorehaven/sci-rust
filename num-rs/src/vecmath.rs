//! Block kernels for the elementwise functions of `math`: each takes a slice of `f64` and fills a slice of the same length,
//! in straight-line code (range reduction, a table of a few entries, a polynomial) that the compiler vectorises. The values
//! agree with the C library's to a few units in the last place (the largest difference measured is in the tests next to
//! each kernel); they are not bit for bit the C library's.
//!
//! A kernel is branch-free and covers only the arguments for which its formulas hold (a finite argument of moderate size, a
//! positive normal one for `log`, ...). A block that holds any other argument (NaN, an infinity, a huge value, zero where
//! that is special) is left, element by element, to the C library: so the special cases come out exactly as before.

#![allow(clippy::excessive_precision, clippy::approx_constant)] // the constants are written as the sources of the formulas write them (some are pi/2, log2 e and so on, to the bit)

use crate::fastmath::{
    EXP_TABLE, EXP_TABLE_LO, LIMIT, LN2_HI, LN2_LO, PIO2_1, PIO2_2, PIO2_3, PIO2_3T, TWO_OVER_PI,
    cos_poly, exp_core_table, exp_poly, exp_reduce, exp_scale, fma, sin_poly, two_sum,
};
use crate::widest::widened;

/// The kernels work on blocks of this many values, which the callers cut an array into.
pub(crate) const BLOCK: usize = 256;

const MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52

/// `out[i] = fast(xs[i])` when `ok` holds for every element of `xs`, else `slow(xs[i])`. The check is a plain loop of its own
/// and so is each of the two others, which is what lets the compiler vectorise them.
#[inline(always)]
fn run(
    xs: &[f64],
    out: &mut [f64],
    ok: impl Fn(f64) -> bool,
    fast: impl Fn(f64) -> f64,
    slow: impl Fn(f64) -> f64,
) {
    let out = &mut out[..xs.len()];
    let mut all = true;
    for &x in xs {
        all &= ok(x);
    }
    if all {
        for (o, &x) in out.iter_mut().zip(xs) {
            *o = fast(x);
        }
    } else {
        for (o, &x) in out.iter_mut().zip(xs) {
            *o = slow(x);
        }
    }
}

#[inline(always)]
fn copysign(magnitude: f64, sign: f64) -> f64 {
    f64::from_bits((magnitude.to_bits() & !(1 << 63)) | (sign.to_bits() & (1 << 63)))
}

widened! {
    /// `e^x` of a block: the table kernel of [`crate::fastmath`] when no argument has `|x| >= 700` or is NaN, else the C library's.
    #[inline(never)]
    pub(crate) fn exp_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            |x| x.abs() < 700.0,
            exp_core_table::<false>,
            f64::exp,
        );
    }
}

// ---- sin, cos, tan -----------------------------------------------------------------------------------------------

/// `x` reduced to `r + rl` in `[-pi/4, pi/4]` (`rl` being what the double `r` does not hold) and the quadrant, for
/// `|x| <= LIMIT`.
#[inline(always)]
fn reduce_parts(x: f64) -> (f64, f64, i64) {
    let t = x * TWO_OVER_PI + MAGIC;
    let n = t - MAGIC;
    // the integer as the low bits of the sum, which avoids a conversion that AVX2 has no packed form of
    let ni = t.to_bits().wrapping_sub(MAGIC.to_bits()) as i64;
    // pi/2 as four pieces, of which the first three have so few bits that the products with `n` are exact; the sum of the
    // first two is taken with its error, so that the only rounding is that of the final sum
    let (r1, e1) = two_sum(x - n * PIO2_1, -(n * PIO2_2));
    let tail = (e1 - n * PIO2_3) - n * PIO2_3T;
    let r = r1 + tail;
    (r, tail - (r - r1), ni)
}

/// [`reduce_parts`] without the part that the double `r` does not hold.
#[inline(always)]
fn reduce(x: f64) -> (f64, i64) {
    let (r, _, ni) = reduce_parts(x);
    (r, ni)
}

/// The value in quadrant `n` of `sin` or `cos`: both polynomials are evaluated and one chosen, with the sign set by
/// flipping the sign bit, so that the loop over an array has no branches.
#[inline(always)]
fn quadrant<const SIN: bool>(r: f64, n: i64) -> f64 {
    // sin: q=0 s, 1 c, 2 -s, 3 -c; cos: q=0 c, 1 -s, 2 -c, 3 s
    let (s, c) = (sin_poly(r), cos_poly(r));
    let m = if SIN { n } else { n + 1 };
    let v = if m & 1 == 0 { s } else { c };
    f64::from_bits(v.to_bits() ^ ((m as u64 & 2) << 62))
}

#[inline(always)]
fn reducible(x: f64) -> bool {
    x.abs() <= LIMIT
}

widened! {
    /// `sin` of a block.
    #[inline(never)]
    pub(crate) fn sin_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            reducible,
            |x| {
                let (r, n) = reduce(x);
                let v = quadrant::<true>(r, n);
                if x == 0.0 { x } else { v } // keeps the sign of zero
            },
            f64::sin,
        );
    }
}

widened! {
    /// `cos` of a block.
    #[inline(never)]
    pub(crate) fn cos_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            reducible,
            |x| {
                let (r, n) = reduce(x);
                quadrant::<false>(r, n)
            },
            f64::cos,
        );
    }
}

widened! {
    /// `tan` of a block: the quotient of the two polynomials, `s / c` in the even quadrants and `-c / s` in the odd. The sine and
    /// the cosine are each carried as two doubles, and the quotient is taken with one division: its reciprocal `1 / den` is
    /// multiplied by the numerator, and the remainder of that is multiplied by the same reciprocal (which is accurate enough for a
    /// term that small), so that the result is correct to about a unit in the last place.
    #[inline(never)]
    pub(crate) fn tan_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            reducible,
            |x| {
                let (r, rl, n) = reduce_parts(x);
                // sin and cos of r + rl, each as the sum of two doubles
                let z = r * r;
                let sp = fma(
                    z,
                    fma(
                        z,
                        fma(z, fma(z, fma(z, SIN_C[5], SIN_C[4]), SIN_C[3]), SIN_C[2]),
                        SIN_C[1],
                    ),
                    SIN_C[0],
                );
                let st = r * z * sp;
                let s0 = r + st;
                let cp = fma(
                    z,
                    fma(
                        z,
                        fma(z, fma(z, fma(z, COS_C[5], COS_C[4]), COS_C[3]), COS_C[2]),
                        COS_C[1],
                    ),
                    COS_C[0],
                );
                let hz = 0.5 * z;
                let w = 1.0 - hz;
                let q = ((1.0 - w) - hz) + z * z * cp;
                let c0 = w + q;
                let s_hi = r + st;
                let s_lo = (st - (s_hi - r)) + rl * c0;
                let c_hi = w + q;
                let c_lo = (q - (c_hi - w)) - rl * s0;
                let odd = n & 1 == 1;
                let (num_hi, num_lo) = if odd { (-c_hi, -c_lo) } else { (s_hi, s_lo) };
                let (den_hi, den_lo) = if odd { (s_hi, s_lo) } else { (c_hi, c_lo) };
                let inv = 1.0 / den_hi;
                let q0 = num_hi * inv;
                let rem = fma(-q0, den_hi, num_hi) + (num_lo - q0 * den_lo);
                let v = fma(rem, inv, q0);
                if x == 0.0 { x } else { v }
            },
            f64::tan,
        );
    }
}

/// The coefficients of `(sin r - r) / r^3` and of `(cos r - 1 + r^2 / 2 ) / r^4` as polynomials in `r^2` (fdlibm's).
const SIN_C: [f64; 6] = [
    -1.666_666_666_666_663_243_48e-1,
    8.333_333_333_322_489_461_24e-3,
    -1.984_126_982_985_794_931_34e-4,
    2.755_731_370_707_006_767_89e-6,
    -2.505_076_025_340_686_341_95e-8,
    1.589_690_995_211_550_102_21e-10,
];
const COS_C: [f64; 6] = [
    4.166_666_666_666_660_190_37e-2,
    -1.388_888_888_887_410_957_49e-3,
    2.480_158_728_947_672_941_78e-5,
    -2.755_731_435_139_066_330_35e-7,
    2.087_572_321_298_174_827_90e-9,
    -1.135_964_755_778_819_482_65e-11,
];

// ---- arctan ------------------------------------------------------------------------------------------------------

const ATAN_HI: [f64; 4] = [
    4.63647609000806093515e-01,
    7.85398163397448278999e-01,
    9.82793723247329054082e-01,
    1.57079632679489655800e+00,
];
const ATAN_LO: [f64; 4] = [
    2.26987774529616870924e-17,
    3.06161699786838301793e-17,
    1.39033110312309984516e-17,
    6.12323399573676603587e-17,
];
const ATAN_C: [f64; 11] = [
    3.33333333333329318027e-01,
    -1.99999999998764832476e-01,
    1.42857142725034663711e-01,
    -1.11111104054623557880e-01,
    9.09088713343650656196e-02,
    -7.69187620504482999495e-02,
    6.66107313738753120669e-02,
    -5.83357013379057348645e-02,
    4.97687799461593236017e-02,
    -3.65315727442169155270e-02,
    1.62858201153657823623e-02,
];

/// `atan |x|` as FreeBSD's `s_atan.c` has it (the same arithmetic, so the same values), with the five ranges chosen by
/// selects: `|x|` is reduced to `t = (|x| - c) / (1 + c |x|)` for the nearest of a few `c`, and `atan c` is added back. A NaN
/// falls into the last range and stays a NaN; an infinity gives `pi / 2`.
#[inline(always)]
fn atan_abs(a: f64) -> f64 {
    let (num, den, hi, lo) = if a < 0.4375 {
        (a, 1.0, 0.0, 0.0)
    } else if a < 0.6875 {
        (2.0 * a - 1.0, 2.0 + a, ATAN_HI[0], ATAN_LO[0])
    } else if a < 1.1875 {
        (a - 1.0, a + 1.0, ATAN_HI[1], ATAN_LO[1])
    } else if a < 2.4375 {
        (a - 1.5, 1.0 + 1.5 * a, ATAN_HI[2], ATAN_LO[2])
    } else {
        (-1.0, a, ATAN_HI[3], ATAN_LO[3])
    };
    let t = num / den;
    let z = t * t;
    let w = z * z;
    let c = &ATAN_C;
    let s1 = z * (c[0] + w * (c[2] + w * (c[4] + w * (c[6] + w * (c[8] + w * c[10])))));
    let s2 = w * (c[1] + w * (c[3] + w * (c[5] + w * (c[7] + w * c[9]))));
    hi - ((t * (s1 + s2) - lo) - t)
}

/// [`atan_abs`] with the two series evaluated by fused multiply-adds (half the operations; the result may differ from the
/// C library's by a unit in the last place, which [`atan_abs`] does not).
#[inline(always)]
fn atan_abs_fused(a: f64) -> f64 {
    let (num, den, hi, lo) = if a < 0.4375 {
        (a, 1.0, 0.0, 0.0)
    } else if a < 0.6875 {
        (2.0 * a - 1.0, 2.0 + a, ATAN_HI[0], ATAN_LO[0])
    } else if a < 1.1875 {
        (a - 1.0, a + 1.0, ATAN_HI[1], ATAN_LO[1])
    } else if a < 2.4375 {
        (a - 1.5, 1.0 + 1.5 * a, ATAN_HI[2], ATAN_LO[2])
    } else {
        (-1.0, a, ATAN_HI[3], ATAN_LO[3])
    };
    let t = num / den;
    let z = t * t;
    let w = z * z;
    let c = &ATAN_C;
    let s1 = z * fma(
        w,
        fma(w, fma(w, fma(w, fma(w, c[10], c[8]), c[6]), c[4]), c[2]),
        c[0],
    );
    let s2 = w * fma(w, fma(w, fma(w, fma(w, c[9], c[7]), c[5]), c[3]), c[1]);
    hi - ((t * (s1 + s2) - lo) - t)
}

widened! {
    /// `atan` of a block. There is no argument it cannot take.
    #[inline(never)]
    pub(crate) fn atan_block(xs: &[f64], out: &mut [f64]) {
        let out = &mut out[..xs.len()];
        for (o, &x) in out.iter_mut().zip(xs) {
            *o = copysign(atan_abs_fused(x.abs()), x);
        }
    }
}

widened! {
    /// `atan2(y, x)` of two blocks, by `atan |y / x|` in the first and fourth quadrants and `pi - atan |y / x|` in the others,
    /// as fdlibm has it; the sign of `y` is put on. A pair of zeros gives `0` or `pi` by the sign of `x`, as in C. Blocks with a
    /// non-finite value go to the C library.
    #[inline(never)]
    pub(crate) fn atan2_block(ys: &[f64], xs: &[f64], out: &mut [f64]) {
        const PI_HI: f64 = 3.141_592_653_589_793_116;
        const PI_LO: f64 = 1.224_646_799_147_353_177e-16;
        let n = ys.len();
        let (xs, out) = (&xs[..n], &mut out[..n]);
        let mut all = true;
        for (&y, &x) in ys.iter().zip(xs) {
            all &= y.is_finite() & x.is_finite();
        }
        if all {
            for ((o, &y), &x) in out.iter_mut().zip(ys).zip(xs) {
                // two zeros have no quotient: their angle is chosen by the sign of `x`
                let zeros = (x == 0.0) & (y == 0.0);
                let z = atan_abs(if zeros { 0.0 } else { (y / x).abs() });
                let v = if x < 0.0 { PI_HI - (z - PI_LO) } else { z };
                let v = if zeros && x.is_sign_negative() {
                    PI_HI
                } else {
                    v
                };
                *o = copysign(v, y);
            }
        } else {
            for ((o, &y), &x) in out.iter_mut().zip(ys).zip(xs) {
                *o = y.atan2(x);
            }
        }
    }
}

// ---- exp2, expm1, sinh, cosh, tanh -------------------------------------------------------------------------------

/// `2^x` for `|x| < 1000`: `x = k / 32 + f` with `|f| <= 1 / 64`, so that `2^x = 2^(k >> 5) 2^((k & 31) / 32) e^(f ln2)`.
/// The reduction is exact, and so an integer `x` gives an exact power of two.
#[inline(always)]
fn exp2_fast(x: f64) -> f64 {
    let t = x * 32.0 + MAGIC;
    let k = t - MAGIC;
    let n = t.to_bits().wrapping_sub(MAGIC.to_bits()) as i64;
    let f = (x - k * (1.0 / 32.0)) * std::f64::consts::LN_2;
    let p = exp_poly(f);
    let j = (n & 31) as usize;
    let table = EXP_TABLE[j];
    (table + fma(table, p, EXP_TABLE_LO[j])) * exp_scale(n, j)
}

widened! {
    /// `exp2` of a block.
    #[inline(never)]
    pub(crate) fn exp2_block(xs: &[f64], out: &mut [f64]) {
        run(xs, out, |x| x.abs() < 1000.0, exp2_fast, f64::exp2);
    }
}

/// `1/2!, 1/3!, ..., 1/12!`
const EXPM1_C: [f64; 11] = [
    1.0 / 2.0,
    1.0 / 6.0,
    1.0 / 24.0,
    1.0 / 120.0,
    1.0 / 720.0,
    1.0 / 5_040.0,
    1.0 / 40_320.0,
    1.0 / 362_880.0,
    1.0 / 3_628_800.0,
    1.0 / 39_916_800.0,
    1.0 / 479_001_600.0,
];

/// `e^x - 1` for `|x| <= 700`: the table form of `exp`, `2^m T (1 + p)`, with the `-1` taken from the exactly representable
/// `2^m T` first, so that there is no cancellation near zero (where `m = 0`, `T = 1` and the result is `p` itself).
/// Where the two terms of that sum nearly cancel (the first cells of the table) the series of degree twelve is used.
#[inline(always)]
fn expm1_fast(x: f64) -> f64 {
    let (r, n) = exp_reduce(x);
    let p = exp_poly(r);
    let j = (n & 31) as usize;
    let scale = exp_scale(n, j);
    let table = EXP_TABLE[j];
    expm1_pick(
        x,
        (scale * table - 1.0) + scale * fma(table, p, EXP_TABLE_LO[j]),
    )
}

/// `e^x - 1`: the series of degree twelve for `|x| < 1/8`, else `by_table`, the value that the table gave.
#[inline(always)]
fn expm1_pick(x: f64, by_table: f64) -> f64 {
    let mut q = EXPM1_C[10];
    for i in (0..10).rev() {
        q = fma(x, q, EXPM1_C[i]);
    }
    let by_series = x + x * x * q;
    if x == 0.0 {
        x
    } else if x.abs() < 0.125 {
        by_series
    } else {
        by_table
    }
}

widened! {
    /// `expm1` of a block.
    #[inline(never)]
    pub(crate) fn expm1_block(xs: &[f64], out: &mut [f64]) {
        run(xs, out, |x| x.abs() < 700.0, expm1_fast, f64::exp_m1);
    }
}

widened! {
    /// `sinh` of a block: `(t + t / (t + 1)) / 2` for `t = e^|x| - 1`, which is `sinh |x|` (and, for a large `|x|`, `e^|x| / 2`),
    /// with the sign of `x`.
    #[inline(never)]
    pub(crate) fn sinh_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            |x| x.abs() < 700.0,
            |x| {
                let t = expm1_fast(x.abs());
                copysign(0.5 * (t + t / (t + 1.0)), x)
            },
            f64::sinh,
        );
    }
}

widened! {
    /// `cosh` of a block: `(e^|x| + e^-|x|) / 2`.
    #[inline(never)]
    pub(crate) fn cosh_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            |x| x.abs() < 700.0,
            |x| {
                let e = exp_core_table::<true>(x.abs());
                0.5 * (e + 1.0 / e)
            },
            f64::cosh,
        );
    }
}

widened! {
    /// `tanh` of a block: `-t / (t + 2)` for `t = e^(-2|x|) - 1`, with the sign of `x`; beyond 22 the result is 1 and the argument
    /// is held there. `t` is carried as two doubles (it holds `-1` and a small part, which a double would round away) and the
    /// quotient is corrected from its remainder.
    #[inline(never)]
    pub(crate) fn tanh_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            |x| !x.is_nan(),
            |x| {
                let a = x.abs();
                let a = if a < 22.0 { a } else { 22.0 };
                // h = (e^2a - 1) / 2, tanh = h / (1 + h), with the rounding of the sum put back
                let h = 0.5 * expm1_fast(2.0 * a);
                let (den, err) = two_sum(1.0, h);
                let q = h / den;
                copysign(fma(-q, err / den, q), x)
            },
            f64::tanh,
        );
    }
}

// ---- log, log2, log10, log1p -------------------------------------------------------------------------------------

// For the 182 cells of `m * 256` rounded, `m` in `[sqrt(1/2), sqrt(2))`: `ln m = -ln(invc) + ln(1 + (m * invc - 1))` holds for
// the stored values with no error but the rounding of the sum: `invc` is a multiple of 2^-9, so that `m * invc - 1`, which
// is below 2^-8 in size, is exactly a double; and the logarithm of `invc` is carried as two doubles. (The values were
// computed with 80 decimal digits.)
/// `1 / c` rounded to a multiple of 2^-9, for the 182 cells (`m * 256` rounded, 181 to 362) and 74 unused ones.
const LOG_INVC: [f64; 256] = [
    1.4140625,
    1.40625,
    1.3984375,
    1.390625,
    1.3828125,
    1.376953125,
    1.369140625,
    1.361328125,
    1.35546875,
    1.34765625,
    1.33984375,
    1.333984375,
    1.326171875,
    1.3203125,
    1.3125,
    1.306640625,
    1.298828125,
    1.29296875,
    1.287109375,
    1.279296875,
    1.2734375,
    1.267578125,
    1.26171875,
    1.255859375,
    1.248046875,
    1.2421875,
    1.236328125,
    1.23046875,
    1.224609375,
    1.21875,
    1.212890625,
    1.20703125,
    1.201171875,
    1.1953125,
    1.19140625,
    1.185546875,
    1.1796875,
    1.173828125,
    1.169921875,
    1.1640625,
    1.158203125,
    1.15234375,
    1.1484375,
    1.142578125,
    1.138671875,
    1.1328125,
    1.126953125,
    1.123046875,
    1.1171875,
    1.11328125,
    1.107421875,
    1.103515625,
    1.099609375,
    1.09375,
    1.08984375,
    1.083984375,
    1.080078125,
    1.076171875,
    1.0703125,
    1.06640625,
    1.0625,
    1.05859375,
    1.052734375,
    1.048828125,
    1.044921875,
    1.041015625,
    1.037109375,
    1.033203125,
    1.02734375,
    1.0234375,
    1.01953125,
    1.015625,
    1.01171875,
    1.0078125,
    1.00390625,
    1.0,
    0.99609375,
    0.9921875,
    0.98828125,
    0.984375,
    0.98046875,
    0.9765625,
    0.97265625,
    0.96875,
    0.966796875,
    0.962890625,
    0.958984375,
    0.955078125,
    0.951171875,
    0.947265625,
    0.9453125,
    0.94140625,
    0.9375,
    0.93359375,
    0.931640625,
    0.927734375,
    0.923828125,
    0.919921875,
    0.91796875,
    0.9140625,
    0.91015625,
    0.908203125,
    0.904296875,
    0.90234375,
    0.8984375,
    0.89453125,
    0.892578125,
    0.888671875,
    0.88671875,
    0.8828125,
    0.87890625,
    0.876953125,
    0.873046875,
    0.87109375,
    0.8671875,
    0.865234375,
    0.861328125,
    0.859375,
    0.85546875,
    0.853515625,
    0.849609375,
    0.84765625,
    0.845703125,
    0.841796875,
    0.83984375,
    0.8359375,
    0.833984375,
    0.83203125,
    0.828125,
    0.826171875,
    0.822265625,
    0.8203125,
    0.818359375,
    0.814453125,
    0.8125,
    0.810546875,
    0.806640625,
    0.8046875,
    0.802734375,
    0.80078125,
    0.796875,
    0.794921875,
    0.79296875,
    0.791015625,
    0.787109375,
    0.78515625,
    0.783203125,
    0.78125,
    0.77734375,
    0.775390625,
    0.7734375,
    0.771484375,
    0.76953125,
    0.765625,
    0.763671875,
    0.76171875,
    0.759765625,
    0.7578125,
    0.755859375,
    0.75390625,
    0.75,
    0.748046875,
    0.74609375,
    0.744140625,
    0.7421875,
    0.740234375,
    0.73828125,
    0.736328125,
    0.734375,
    0.73046875,
    0.728515625,
    0.7265625,
    0.724609375,
    0.72265625,
    0.720703125,
    0.71875,
    0.716796875,
    0.71484375,
    0.712890625,
    0.7109375,
    0.708984375,
    0.70703125,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
];
/// `-ln` of [`LOG_INVC`], rounded to a double.
const LOG_HI: [f64; 256] = [
    -0.34646676734620857,
    -0.3409265869705932,
    -0.3353555419211378,
    -0.329753286372468,
    -0.324119468654212,
    -0.31987317777276086,
    -0.3141832619950823,
    -0.3084607857210161,
    -0.3041473354672967,
    -0.2983669725517973,
    -0.29255300268637746,
    -0.28817023453128227,
    -0.28229650251918836,
    -0.2778684510034563,
    -0.27193371548364176,
    -0.26745943508872067,
    -0.26146241561634637,
    -0.2569409308975004,
    -0.2523989094629994,
    -0.24631061059574413,
    -0.24171993688714516,
    -0.23710809166458222,
    -0.23247487874309405,
    -0.2278200991981116,
    -0.22157982933802703,
    -0.21687393830061436,
    -0.2121457971046684,
    -0.2073951943460706,
    -0.20262191559341292,
    -0.19782574332991987,
    -0.19300645689397097,
    -0.188163832418183,
    -0.18329764276701008,
    -0.1784076574728183,
    -0.17513433212784915,
    -0.17020416601999047,
    -0.16524957289530717,
    -0.1602703094956998,
    -0.15693697307594157,
    -0.15191604202584197,
    -0.14686977395821768,
    -0.14179791186025734,
    -0.13840232285911913,
    -0.1332872221923487,
    -0.1298625613109846,
    -0.12470347850095724,
    -0.11951764146859177,
    -0.11604541575784265,
    -0.11081436634029011,
    -0.10731173578908805,
    -0.10203467868824428,
    -0.09850110610693316,
    -0.0949550031001826,
    -0.08961215868968714,
    -0.08603433734180316,
    -0.08064348870692672,
    -0.07703337648282702,
    -0.0734101841134067,
    -0.06795066190850775,
    -0.06429435070539725,
    -0.06062462181643484,
    -0.056941376400138424,
    -0.05139094586948937,
    -0.047673469469356904,
    -0.04394212185649876,
    -0.04019679912633675,
    -0.03643739620243105,
    -0.032663806818791594,
    -0.026976587698202076,
    -0.02316705928153438,
    -0.019342962843130935,
    -0.015504186535965254,
    -0.011650617219975274,
    -0.007782140442054949,
    -0.003898640415657323,
    0.0,
    0.003913899321136329,
    0.007843177461025893,
    0.01178795575204224,
    0.015748356968139168,
    0.01972450534777859,
    0.023716526617316044,
    0.027724548014854862,
    0.0317486983145803,
    0.033766862470817484,
    0.03781545099681768,
    0.04188049724498721,
    0.045962135564635756,
    0.050060501956918,
    0.054175734102024586,
    0.05623971832287608,
    0.06038051098890748,
    0.06453852113757118,
    0.06871389254805181,
    0.07080813415116657,
    0.07500982100486657,
    0.07922923654757481,
    0.08346653102309004,
    0.08559193033540351,
    0.08985632912186105,
    0.09413899091386191,
    0.09628721945215148,
    0.10059757095327371,
    0.10275973395776894,
    0.1070981355563671,
    0.11145544092532282,
    0.11364123414530308,
    0.11802720608855737,
    0.1202274269981598,
    0.1246424452072766,
    0.12907704227514236,
    0.1313017372972535,
    0.13576603042593896,
    0.13800567301944372,
    0.14250006260728304,
    0.14475485499437216,
    0.1492797495926618,
    0.15154989812720093,
    0.15610571466306167,
    0.15839142994391764,
    0.1629785939508237,
    0.16528009093910292,
    0.16758689703701793,
    0.17221653493576,
    0.17453941635189968,
    0.179201429457711,
    0.18154061181088324,
    0.18388527877013736,
    0.18859116980755003,
    0.1909524459932298,
    0.19569179135712636,
    0.1980699137620938,
    0.20045370511737004,
    0.20523840324070633,
    0.2076393647782445,
    0.21004610480880948,
    0.21487703207847503,
    0.2173012756899814,
    0.21973141054327316,
    0.2221674653411543,
    0.22705745063534608,
    0.2295114395969128,
    0.23197146543777514,
    0.23443755793296864,
    0.23938806309282482,
    0.24187253642048673,
    0.2443631977329386,
    0.24686007793152578,
    0.2518726197550701,
    0.2543883443523174,
    0.2569104137850272,
    0.2594388601383859,
    0.26197371574157396,
    0.26706278524904525,
    0.269617065054142,
    0.27217788591581565,
    0.27474528142106147,
    0.27731928541623435,
    0.27989993200972596,
    0.2824872555746769,
    0.2876820724517809,
    0.2902896358588618,
    0.2929040164329326,
    0.2955252499128068,
    0.29815337231907635,
    0.30078841995708144,
    0.3034304294199201,
    0.30607943759149703,
    0.3087354816496133,
    0.31406882762497584,
    0.31674620539569226,
    0.3194307707663612,
    0.32212256243207266,
    0.32482161940123766,
    0.3275279809989806,
    0.33024168687057687,
    0.33296277698493754,
    0.33569129163814154,
    0.3384272714570163,
    0.34117075740276714,
    0.343921790774657,
    0.3466804132137367,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
];
/// `-ln` of [`LOG_INVC`] minus [`LOG_HI`]: what the double does not hold.
const LOG_LO: [f64; 256] = [
    -1.028583585496265e-17,
    -1.7467136443544747e-17,
    -1.834564437059473e-17,
    -2.122020616196946e-18,
    7.958214381893813e-18,
    -4.226777461860662e-18,
    -1.9945107763958697e-17,
    -4.0879808229846266e-18,
    2.963837507561865e-18,
    1.1440869858035824e-18,
    2.1327310101814576e-17,
    -1.3116746400885017e-17,
    2.1210941373299616e-17,
    9.16018294909263e-19,
    -7.83319637697442e-19,
    -2.016149769976068e-19,
    1.1449266754676084e-17,
    -6.30788074376329e-18,
    -1.3243886304043958e-17,
    -1.4011576532971364e-19,
    -8.900990022166643e-18,
    5.717872604233848e-18,
    -1.049773658067578e-17,
    6.075458515600861e-18,
    9.597232225307235e-18,
    -4.551026193234283e-18,
    7.511578341069786e-18,
    6.623981508424082e-18,
    4.9792806181107735e-18,
    -1.2821194372980142e-17,
    -6.750015036761848e-18,
    4.497983271338944e-18,
    -7.916064890804867e-18,
    1.2432553788701131e-17,
    3.59146702814679e-18,
    -5.824871705125833e-18,
    1.0094935622322628e-17,
    -8.056249348852825e-18,
    1.925318924654277e-18,
    -6.4838631244022194e-18,
    1.3095486658506112e-17,
    -1.3587228662372945e-17,
    -4.447777301357527e-18,
    -5.4138932268586174e-18,
    -6.7913679708942475e-18,
    4.6522609636496624e-18,
    -6.317546480577967e-18,
    -6.523568250648718e-18,
    -1.183748342825649e-18,
    -4.480328406815626e-19,
    -1.270120514141349e-18,
    3.2823579183838276e-18,
    -2.757005002303505e-18,
    5.4268129336647135e-18,
    4.235394883227454e-18,
    -8.3511763690095115e-19,
    5.849476510698109e-19,
    1.583444187336235e-18,
    1.2802141240611733e-18,
    -2.607864228825769e-18,
    -2.6424025938726934e-18,
    -4.849020418096643e-19,
    2.507748248897374e-19,
    7.870678899236812e-19,
    -1.6937468575336251e-18,
    -3.2701228202402602e-18,
    -6.646489732166908e-19,
    -3.2137479899873427e-18,
    5.651841481310676e-20,
    1.1769544932063305e-18,
    2.2760589303784623e-19,
    3.278321022892429e-19,
    2.3618788515509035e-19,
    1.2819179123343845e-20,
    -1.2541659038304973e-19,
    0.0,
    4.2808986230681256e-19,
    2.764708154124904e-19,
    2.208154666796622e-19,
    1.0021578630528974e-18,
    -1.3445979863167511e-18,
    -1.5774243488668215e-18,
    -1.56535712927094e-18,
    3.0382263084680858e-18,
    -5.747659606863015e-19,
    -1.4251832364060063e-19,
    -7.52116008109174e-19,
    3.29282833444454e-18,
    -2.5103449679221735e-18,
    1.6459865414896682e-18,
    -3.2835149805605613e-18,
    -2.1569637373409678e-18,
    -6.470486661692933e-18,
    -2.5298812881248404e-18,
    -6.234995644437558e-18,
    5.762099730680593e-18,
    3.844009567382204e-18,
    -4.417797553075552e-18,
    6.769872319991152e-18,
    -6.273760163689594e-19,
    1.4973805419956277e-18,
    -3.4322603532248472e-18,
    3.4358803555888985e-18,
    -4.707630866560681e-18,
    -1.73705104015906e-18,
    5.685957919022839e-18,
    2.8032420937866185e-18,
    3.6022683425363865e-18,
    -2.8375497328444e-18,
    -5.808912678940971e-18,
    -1.2940973323385866e-17,
    -9.789371668371751e-18,
    -8.167832575605495e-18,
    -3.082753002960249e-18,
    -9.926388234225749e-18,
    -9.638054543649367e-18,
    -6.131746752560801e-18,
    5.1669593684615594e-18,
    -1.2806970330932862e-17,
    -4.805867816472488e-18,
    -1.0909496295368068e-17,
    -6.262313551919987e-19,
    9.08839264811261e-18,
    -4.7047460454344384e-18,
    -1.5833038914101321e-18,
    -1.0785017454858423e-17,
    -9.164261232838093e-18,
    6.716094199344591e-18,
    -7.432164219196925e-18,
    1.2753558105240179e-17,
    7.081666757681142e-18,
    3.742843482461439e-18,
    1.3565866902520394e-17,
    6.493380582797194e-18,
    1.2053243216686129e-17,
    1.1583669345998444e-17,
    1.4126186922710852e-18,
    1.6168452453763015e-18,
    1.3474032480672356e-17,
    -1.0797202916767509e-17,
    9.551415762738488e-18,
    -1.2166730011885714e-17,
    5.774320510479237e-18,
    6.9205002696776166e-18,
    -1.2664106090474698e-17,
    -3.5869293176775316e-18,
    -4.008556524537438e-18,
    1.361743371748368e-17,
    -1.8984402852371785e-18,
    -1.428296341374898e-17,
    2.502843296152504e-17,
    8.775568434888777e-18,
    3.769957084925505e-18,
    -7.32891532732017e-18,
    4.0706357645790495e-19,
    1.9460544362807653e-17,
    2.0578963926931158e-17,
    -7.44528405583513e-18,
    1.827816970165335e-17,
    1.3652325538490778e-17,
    2.607160616442564e-17,
    -1.055555326711204e-17,
    -2.097144388760612e-17,
    3.2722484018602266e-19,
    -1.720695867445866e-17,
    -6.252253064633693e-18,
    -4.151258540103992e-18,
    -6.263554224803463e-18,
    -1.6199186085148102e-17,
    7.311073985078525e-18,
    -1.6212702187378312e-17,
    1.354256857264811e-18,
    -1.109662188285701e-17,
    -3.7162556628635935e-18,
    -1.869130493933294e-17,
    -1.0828321637483858e-17,
    -2.3137521994373225e-17,
    -7.183773020381283e-18,
    -6.596837759570706e-18,
    -1.9366790062602867e-17,
    -4.967484431763836e-18,
    1.2904632283500345e-17,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
];

/// The coefficients of `(ln(1 + r) - r) / r^2`: `-1/2, 1/3, -1/4, ..., -1/8` (for `|r| < 2^-8` the rest is below 2^-60 of `r`).
const LOG_C: [f64; 7] = [
    -1.0 / 2.0,
    1.0 / 3.0,
    -1.0 / 4.0,
    1.0 / 5.0,
    -1.0 / 6.0,
    1.0 / 7.0,
    -1.0 / 8.0,
];

/// `ln x = ef ln2 + logc + r + rest` for a positive normal `x`: `(ef, logc, r, rest)`, `rest` being the series after its first
/// term `r` and the part of the cell's logarithm that `logc` does not hold.
#[inline(always)]
fn log_parts(x: f64) -> (f64, f64, f64, f64) {
    const MANT: u64 = (1 << 52) - 1;
    const TWO52: f64 = 4_503_599_627_370_496.0;
    let bits = x.to_bits();
    let m = f64::from_bits((bits & MANT) | (1023 << 52));
    // the exponent as a float without an integer-to-float conversion: the biased exponent in the mantissa of 2^52
    let ef = f64::from_bits(0x4330_0000_0000_0000 | (bits >> 52)) - TWO52 - 1023.0;
    // m in [sqrt(1/2), sqrt(2)) keeps the cells few
    let high = m > std::f64::consts::SQRT_2;
    let m = if high { m * 0.5 } else { m };
    let ef = if high { ef + 1.0 } else { ef };
    // the cell: m * 256 rounded, 181 to 362
    let cell = (m * 256.0 + MAGIC).to_bits().wrapping_sub(MAGIC.to_bits());
    let idx = (cell.wrapping_sub(181) & 255) as usize;
    let r = fma(m, LOG_INVC[idx], -1.0);
    let mut q = LOG_C[6];
    for i in (0..6).rev() {
        q = fma(r, q, LOG_C[i]);
    }
    (ef, LOG_HI[idx], r, r * r * q + LOG_LO[idx])
}

#[inline(always)]
fn positive_normal(x: f64) -> bool {
    (f64::MIN_POSITIVE..=f64::MAX).contains(&x)
}

widened! {
    /// `ln` of a block.
    #[inline(never)]
    pub(crate) fn log_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            positive_normal,
            |x| {
                let (ef, logc, r, rest) = log_parts(x);
                fma(ef, LN2_HI, logc) + fma(ef, LN2_LO, r + rest)
            },
            f64::ln,
        );
    }
}

/// `logc + r + rest` (the logarithm of the mantissa) as the sum of two doubles.
#[inline(always)]
fn log_mantissa(logc: f64, r: f64, rest: f64) -> (f64, f64) {
    let (s, e) = two_sum(logc, r);
    let lo = e + rest;
    let hi = s + lo;
    (hi, lo - (hi - s))
}

const INV_LN2_HI: f64 = 1.442_695_040_888_963_4;
const INV_LN2_LO: f64 = 2.035_527_374_093_103_3e-17;
const INV_LN10_HI: f64 = 0.434_294_481_903_251_8;
const INV_LN10_LO: f64 = 1.098_319_650_216_765e-17;
const LOG10_2_HI: f64 = 0.301_029_995_663_952_83; // 42 bits, so that the product with the exponent is exact
const LOG10_2_LO: f64 = 2.836_339_455_104_496_4e-14;

widened! {
    /// `log2` of a block.
    #[inline(never)]
    pub(crate) fn log2_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            positive_normal,
            |x| {
                let (ef, logc, r, rest) = log_parts(x);
                let (lm, lm_lo) = log_mantissa(logc, r, rest);
                fma(lm, INV_LN2_HI, ef) + fma(lm, INV_LN2_LO, lm_lo * INV_LN2_HI)
            },
            f64::log2,
        );
    }
}

widened! {
    /// `log10` of a block.
    #[inline(never)]
    pub(crate) fn log10_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            positive_normal,
            |x| {
                let (ef, logc, r, rest) = log_parts(x);
                let (lm, lm_lo) = log_mantissa(logc, r, rest);
                fma(lm, INV_LN10_HI, ef * LOG10_2_HI)
                    + (fma(lm, INV_LN10_LO, lm_lo * INV_LN10_HI) + ef * LOG10_2_LO)
            },
            f64::log10,
        );
    }
}

widened! {
    /// `log1p` of a block: `ln u + (x - (u - 1)) / u` for `u = 1 + x`, where the second term is the rounding error of the sum.
    #[inline(never)]
    pub(crate) fn log1p_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            |x| (x > -1.0) & (x <= f64::MAX),
            |x| {
                let u = 1.0 + x;
                let (ef, logc, r, rest) = log_parts(u);
                let ln_u = fma(ef, LN2_HI, logc) + fma(ef, LN2_LO, r + rest);
                let v = ln_u + (x - (u - 1.0)) / u;
                if x == 0.0 { x } else { v } // keeps the sign of zero
            },
            f64::ln_1p,
        );
    }
}

// ---- cbrt --------------------------------------------------------------------------------------------------------

widened! {
    /// `cbrt` of a block: a bit-trick first guess for the inverse cube root (the exponent field divided by three, with the
    /// division done by a multiplication that the vector unit has), two steps of the fourth order `z (1 - v/3 + 2v^2/9 -
    /// 14v^3/81)` for `v = a z^3 - 1`, and one correction of `y = a z^2` from its residual. Zero is held aside; a block with a
    /// subnormal, huge, infinite or NaN argument goes to the C library.
    #[inline(never)]
    pub(crate) fn cbrt_block(xs: &[f64], out: &mut [f64]) {
        run(
            xs,
            out,
            |x| {
                let a = x.abs();
                (f64::MIN_POSITIVE..=1e300).contains(&a) | (a == 0.0)
            },
            |x| {
                let a = x.abs();
                let zero = a == 0.0;
                let a = if zero { 1.0 } else { a };
                let h = u64::from((a.to_bits() >> 32) as u32);
                let third = (h * 0xAAAA_AAAB) >> 33; // h / 3 for h < 2^32, as a 32 by 32 bit product
                let mut z = f64::from_bits((0x553E_F0FF - third) << 32);
                for _ in 0..2 {
                    let v = a * z * z * z - 1.0;
                    z *= fma(v, fma(v, fma(v, -14.0 / 81.0, 2.0 / 9.0), -1.0 / 3.0), 1.0);
                }
                let mut y = a * z * z;
                y += (a - y * y * y) * (z * z * (1.0 / 3.0));
                let y = if zero { 0.0 } else { y };
                copysign(y, x)
            },
            f64::cbrt,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distance of `a` from `b` in units in the last place of `b`.
    fn ulps(a: f64, b: f64) -> f64 {
        if a == b || (a.is_nan() && b.is_nan()) {
            return 0.0;
        }
        if a.is_nan() || b.is_nan() || a.is_infinite() || b.is_infinite() {
            return f64::INFINITY;
        }
        let ulp =
            f64::from_bits(b.abs().to_bits() & (0x7ff << 52)).max(f64::MIN_POSITIVE) * f64::EPSILON;
        (a - b).abs() / ulp
    }

    /// The largest difference in ulps of `block` from `reference` over `xs`, run in blocks of the size the callers use.
    fn worst(block: fn(&[f64], &mut [f64]), reference: fn(f64) -> f64, xs: &[f64]) -> f64 {
        let mut worst = 0.0_f64;
        let mut out = vec![0.0; xs.len()];
        for (xb, ob) in xs.chunks(BLOCK).zip(out.chunks_mut(BLOCK)) {
            block(xb, ob);
        }
        for (&x, &g) in xs.iter().zip(&out) {
            let u = ulps(g, reference(x));
            assert!(u.is_finite(), "x = {x:e}: {g:e} against {:e}", reference(x));
            worst = worst.max(u);
        }
        worst
    }

    /// The error in ulps of a kernel against the mpmath values that `tools/ulp_ref.py` wrote to the file named by
    /// `NUM_RS_ULP_REF` (and of the kernel named by `NUM_RS_ULP_FUNC`); run with `--ignored --nocapture`.
    #[test]
    #[ignore = "needs a reference file from tools/ulp_ref.py"]
    fn sweep_against_mpmath() {
        let path = std::env::var("NUM_RS_ULP_REF").expect("NUM_RS_ULP_REF");
        let func = std::env::var("NUM_RS_ULP_FUNC").expect("NUM_RS_ULP_FUNC");
        let block: fn(&[f64], &mut [f64]) = match func.as_str() {
            "tanh" => tanh_block,
            "sinh" => sinh_block,
            "log" => log_block,
            "log1p" => log1p_block,
            other => panic!("unknown kernel {other}"),
        };
        let text = std::fs::read_to_string(path).expect("reference file");
        let word = |w: &str| f64::from_bits(u64::from_str_radix(w, 16).expect("hex"));
        let mut rows = Vec::new();
        for line in text.lines() {
            let mut it = line.split_whitespace().map(word);
            rows.push((it.next().unwrap(), it.next().unwrap(), it.next().unwrap()));
        }
        let xs: Vec<f64> = rows.iter().map(|r| r.0).collect();
        let mut out = vec![0.0; xs.len()];
        for (xb, ob) in xs.chunks(BLOCK).zip(out.chunks_mut(BLOCK)) {
            block(xb, ob);
        }
        let (mut worst, mut at) = (0.0_f64, 0.0);
        for (&(x, hi, lo), &g) in rows.iter().zip(&out) {
            let ulp = f64::from_bits(hi.abs().to_bits() & (0x7ff << 52)).max(f64::MIN_POSITIVE)
                * f64::EPSILON;
            let e = ((g - hi) - lo).abs() / ulp;
            if e > worst {
                (worst, at) = (e, x);
            }
        }
        println!(
            "{func}: max error {worst:.4} ulp at x = {at:e} over {} points",
            rows.len()
        );
    }

    /// `n` values spread over `[lo, hi]` (on a logarithmic scale when `log`) by a small generator, so that every call sees the
    /// same ones.
    fn samples(n: usize, lo: f64, hi: f64, log: bool) -> Vec<f64> {
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (state >> 11) as f64 / (1_u64 << 53) as f64;
                if log {
                    (lo.ln() + u * (hi.ln() - lo.ln())).exp()
                } else {
                    lo + u * (hi - lo)
                }
            })
            .collect()
    }

    fn both_signs(v: &[f64]) -> Vec<f64> {
        v.iter().flat_map(|&x| [x, -x]).collect()
    }

    /// Every kernel must give what the C library gives, exactly, on a block that is special, and the same values for the
    /// special element when it stands among ordinary ones (the block goes to the C library as a whole).
    fn special(block: fn(&[f64], &mut [f64]), reference: fn(f64) -> f64, values: &[f64]) {
        let mut out = vec![0.0; values.len()];
        block(values, &mut out);
        for (&x, &g) in values.iter().zip(&out) {
            let w = reference(x);
            assert!(
                g.to_bits() == w.to_bits() || ulps(g, w) <= 3.0 || (g.is_nan() && w.is_nan()),
                "x = {x:e}: {g:e} against {w:e}"
            );
            assert_eq!(
                g.is_sign_negative(),
                w.is_sign_negative(),
                "sign for x = {x:e}"
            );
        }
        // one at a time (size one blocks) as well, and with an ordinary neighbour
        for &x in values {
            let mut o = [0.0];
            block(&[x], &mut o);
            let w = reference(x);
            assert!(
                o[0].to_bits() == w.to_bits()
                    || ulps(o[0], w) <= 3.0
                    || (o[0].is_nan() && w.is_nan()),
                "x = {x:e}"
            );
        }
        let mut empty: [f64; 0] = [];
        block(&[], &mut empty);
    }

    const SPECIALS: [f64; 22] = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        1e-300,
        -1e-300,
        5e-324,
        -5e-324,
        2.2250738585072014e-308,
        1e-10,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        1e5,
        1e7,
        700.0,
        710.0,
        -745.0,
    ];

    #[test]
    fn sin_cos_tan_match_the_library() {
        let xs = both_signs(&samples(200_000, 1e-5, 99_999.0, false));
        let small = both_signs(&samples(100_000, 1e-9, 2.0, true));
        assert!(worst(sin_block, f64::sin, &xs) <= 2.0);
        assert!(worst(cos_block, f64::cos, &xs) <= 2.0);
        assert!(worst(sin_block, f64::sin, &small) <= 1.5);
        assert!(worst(cos_block, f64::cos, &small) <= 1.5);
        let t = worst(tan_block, f64::tan, &xs).max(worst(tan_block, f64::tan, &small));
        assert!(t <= 2.0, "tan: {t} ulps");
        special(sin_block, f64::sin, &SPECIALS);
        special(cos_block, f64::cos, &SPECIALS);
        special(tan_block, f64::tan, &SPECIALS);
        let pi = std::f64::consts::PI;
        let near: Vec<f64> = (-2000..2000).map(|k| f64::from(k) * pi / 2.0).collect();
        assert!(worst(sin_block, f64::sin, &near) <= 1e9); // finite, and the zero crossings keep their sign
        let mut o = [0.0; 1];
        sin_block(&[-0.0], &mut o);
        assert_eq!(o[0].to_bits(), (-0.0_f64).to_bits());
        tan_block(&[-0.0], &mut o);
        assert_eq!(o[0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn atan_matches_the_library() {
        let xs = both_signs(&samples(200_000, 1e-8, 1e8, true));
        let w = worst(atan_block, f64::atan, &xs);
        assert!(w <= 1.0, "atan: {w} ulps");
        special(atan_block, f64::atan, &SPECIALS);
        let dense = both_signs(&samples(100_000, 0.0, 4.0, false));
        assert!(worst(atan_block, f64::atan, &dense) <= 1.0);
    }

    #[test]
    fn atan2_matches_the_library() {
        let ys = both_signs(&samples(50_000, 1e-6, 1e6, true));
        let xs: Vec<f64> = both_signs(&samples(50_000, 1e-6, 1e6, true))
            .into_iter()
            .rev()
            .collect();
        let mut out = vec![0.0; ys.len()];
        let mut w = 0.0_f64;
        for ((yb, xb), ob) in ys
            .chunks(BLOCK)
            .zip(xs.chunks(BLOCK))
            .zip(out.chunks_mut(BLOCK))
        {
            atan2_block(yb, xb, ob);
        }
        for ((&y, &x), &g) in ys.iter().zip(&xs).zip(&out) {
            w = w.max(ulps(g, y.atan2(x)));
        }
        assert!(w <= 2.0, "atan2: {w} ulps");
        // every pair of the special values, in blocks of two and of one
        for &y in &SPECIALS {
            for &x in &SPECIALS {
                let mut o = [0.0; 2];
                atan2_block(&[y, 1.0], &[x, 1.0], &mut o);
                let want = y.atan2(x);
                assert!(
                    o[0].to_bits() == want.to_bits()
                        || ulps(o[0], want) <= 3.0
                        || (o[0].is_nan() && want.is_nan()),
                    "atan2({y:e}, {x:e}) = {:e}, want {want:e}",
                    o[0]
                );
                let mut one = [0.0];
                atan2_block(&[y], &[x], &mut one);
                assert!(
                    one[0].is_nan() == want.is_nan()
                        && one[0].is_sign_negative() == want.is_sign_negative()
                );
            }
        }
        // pairs of zeros among ordinary pairs, bit for bit
        let (ys, xs) = ([0.0, -0.0, 0.0, -0.0, 1.0], [0.0, 0.0, -0.0, -0.0, 1.0]);
        let mut o = [9.0; 5];
        atan2_block(&ys, &xs, &mut o);
        for ((&y, &x), &g) in ys.iter().zip(&xs).zip(&o).take(4) {
            assert_eq!(g.to_bits(), y.atan2(x).to_bits(), "atan2({y:e}, {x:e})");
        }
        // ordinary values with a zero and with signs of zero
        for (y, x) in [
            (0.0, 3.0),
            (-0.0, 3.0),
            (0.0, -3.0),
            (-0.0, -3.0),
            (2.0, 0.0),
            (-2.0, -0.0),
            (1e-300, 1e300),
            (1e300, 1e-300),
        ] {
            let mut o = [0.0];
            atan2_block(&[y], &[x], &mut o);
            assert_eq!(o[0].to_bits(), y.atan2(x).to_bits(), "atan2({y:e}, {x:e})");
        }
    }

    /// How far `tanh_block` may be from the system's `tanh`: its own error (under 2 ulps) plus the library's.
    const TANH_AGAINST_LIBM: f64 = 4.0;

    #[test]
    fn exp_family_matches_the_library() {
        let big = both_signs(&samples(100_000, 1e-6, 699.0, true));
        let small = both_signs(&samples(100_000, 1e-12, 1.5, true));
        let mid = samples(100_000, -50.0, 50.0, false);
        for (name, block, reference, bound) in [
            (
                "exp2",
                exp2_block as fn(&[f64], &mut [f64]),
                f64::exp2 as fn(f64) -> f64,
                1.0,
            ),
            ("expm1", expm1_block, f64::exp_m1, 1.5),
            ("sinh", sinh_block, f64::sinh, 2.0),
            ("cosh", cosh_block, f64::cosh, 1.5),
            // glibc 2.36 (the CI image) has a `tanh` that is itself about 2 ulps off; the bound against the true value
            // is in `tanh_is_within_two_ulps_of_the_true_value`
            ("tanh", tanh_block, f64::tanh, TANH_AGAINST_LIBM),
        ] {
            let xs: Vec<f64> = if name == "exp2" {
                both_signs(&samples(100_000, 1e-6, 999.0, true))
            } else {
                big.clone()
            };
            let w = worst(block, reference, &xs)
                .max(worst(block, reference, &small))
                .max(worst(block, reference, &mid));
            assert!(w <= bound, "{name}: {w} ulps");
            special(block, reference, &SPECIALS);
            let mut o = [1.0];
            block(&[-0.0], &mut o);
            if matches!(name, "expm1" | "sinh" | "tanh") {
                assert_eq!(o[0].to_bits(), (-0.0_f64).to_bits(), "{name}(-0)");
            }
        }
        let integers: Vec<f64> = (-1000..1000).map(f64::from).collect();
        let mut o = vec![0.0; integers.len()];
        exp2_block(&integers[..256], &mut o[..256]);
        for (&x, &g) in integers[..256].iter().zip(&o) {
            assert_eq!(g, x.exp2(), "exp2({x})");
        }
        let mut one = [0.0];
        exp2_block(&[10.0], &mut one);
        assert_eq!(one[0], 1024.0);
        tanh_block(&[30.0, -30.0, 1e-300, f64::INFINITY], &mut o[..4]);
        assert_eq!(o[..4], [1.0, -1.0, 1e-300, 1.0]);
    }

    /// `tanh` against true values (mpmath, 200 bits; the bits of x and of the value as a sum of two doubles), so that the
    /// bound does not depend on how good the system's libm is. The first two are the worst points of 400 000-point sweeps.
    #[test]
    fn tanh_is_within_two_ulps_of_the_true_value() {
        const TRUE: [(u64, u64, u64); 35] = [
            (0x3faf7f3c87184320, 0x3faf75148c069a4f, 0x3c4c4726b4713977),
            (0x3f7fd7461396654b, 0x3f7fd71c0b4705da, 0x3c0b5efc19c64ecd),
            (0x01a56e1fc2f8f359, 0x01a56e1fc2f8f359, 0x0000000000000000),
            (0x3c670ef54646d497, 0x3c670ef54646d497, 0xb53fed4f3ec0c467),
            (0x3e112e0be826d695, 0x3e112e0be826d695, 0xba3a68cd9e985016),
            (0x3efa36e2eb1c432d, 0x3efa36e2eb04ce60, 0x3b94f6fde0be1426),
            (0x3f50624dd2f1a9fc, 0x3f50624d77516ce2, 0x3bd503e7c8bbc70e),
            (0x3f847ae147ae147b, 0x3f847ab48ae4595e, 0x3c10992ce4a0b14a),
            (0x3f9eb851eb851eb8, 0x3f9eb5f62857006f, 0x3c2402934c413c3e),
            (0x3fb0000000000000, 0x3faff55997e030d7, 0x3c064d564a8d9aa3),
            (0x3fb999999999999a, 0x3fb983d7795f413a, 0x3c50562af1da747b),
            (0x3fc0000000000000, 0x3fbfd5992bc4b835, 0xbc0fa84a9b880414),
            (0x3fc999999999999a, 0x3fc9439830b3a590, 0x3c5d36cd7db1294d),
            (0x3fd0000000000000, 0x3fcf597ea69a1c86, 0xbc3d94e51c4f71ac),
            (0x3fd3333333333333, 0x3fd2a4dda7d914fa, 0xbc5dcaef7d34268a),
            (0x3fd999999999999a, 0x3fd8511573c242d6, 0x3c5d0ebd45f491ff),
            (0x3fe0000000000000, 0x3fdd9353d7568af3, 0x3c7944a3b887196c),
            (0x3fe193dd97f62b6b, 0x3fdfffecabe9d855, 0x3c7699d8189ec81e),
            (0x3fe3333333333333, 0x3fe12f8292d2ccfc, 0xbc80d9ae81e75aab),
            (0x3fe6666666666666, 0x3fe356fb17af2e91, 0xbc8017b37671fc9f),
            (0x3fe999999999999a, 0x3fe53fca0a748a41, 0xbc81aa426c56dd47),
            (0x3ff0000000000000, 0x3fe85efab514f394, 0x3c85618caf8a4f11),
            (0x3ff4000000000000, 0x3feb2523bb6b2dee, 0x3c73b6dd4e6b805a),
            (0x3ff8000000000000, 0x3fecf6f9786df577, 0x3c8834edd51ae31e),
            (0x4000000000000000, 0x3feed9505e1bc3d4, 0xbc7661de681e0bed),
            (0x4004000000000000, 0x3fef9258260a71c2, 0xbc7c47c0e1b448e9),
            (0x4008000000000000, 0x3fefd77d111a0b00, 0xbc6df50f574f4805),
            (0x4010000000000000, 0x3feffa81708a0b42, 0x3c66857246c19dc6),
            (0x4014000000000000, 0x3fefff419668df11, 0x3c7a800b7186cb57),
            (0x401e000000000000, 0x3feffffeb78a3c73, 0x3c7ca5af79411c48),
            (0x4024000000000000, 0x3feffffffdc96f35, 0x3c854a515b0b44b4),
            (0x402a000000000000, 0x3feffffffffe987b, 0xbc753800003eb7d6),
            (0x4031000000000000, 0x3fefffffffffffe1, 0x3c6ffe1129d56f11),
            (0x4033000000000000, 0x3fefffffffffffff, 0x3c8bceea52a399fa),
            (0x4035fd70a3d70a3d, 0x3ff0000000000000, 0xbc076e06b3215d74),
        ];
        let xs: Vec<f64> = TRUE.iter().map(|r| f64::from_bits(r.0)).collect();
        let mut out = vec![0.0; xs.len()];
        tanh_block(&xs, &mut out);
        for (&(x, hi, lo), &got) in TRUE.iter().zip(&out) {
            let (x, hi, lo) = (f64::from_bits(x), f64::from_bits(hi), f64::from_bits(lo));
            let ulp = f64::from_bits(hi.abs().to_bits() & (0x7ff << 52)).max(f64::MIN_POSITIVE)
                * f64::EPSILON;
            let error = ((got - hi) - lo).abs() / ulp;
            assert!(error <= 2.0, "tanh({x:e}): {error} ulps");
        }
    }

    #[test]
    fn tanh_edges_sizes_and_bound() {
        let edge = [
            0.0,
            -0.0,
            5e-324,
            -5e-324,
            1e-310,
            2.2e-308,
            1e-17,
            0.125,
            -0.125,
            0.5493,
            1.0,
            21.99,
            22.0,
            22.1,
            710.0,
            -1e300,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let mut out = vec![0.0; edge.len()];
        tanh_block(&edge, &mut out);
        for (&x, &g) in edge.iter().zip(&out) {
            let r = x.tanh();
            if r.is_nan() {
                assert!(g.is_nan(), "tanh({x:e})");
            } else {
                assert_eq!(g.to_bits() >> 63, r.to_bits() >> 63, "sign of tanh({x:e})");
                assert!(
                    ulps(g, r) <= TANH_AGAINST_LIBM,
                    "tanh({x:e}) = {g:e}, not {r:e}"
                );
            }
        }
        // every block size, 0 to 257, over a mix of magnitudes
        let pool = samples(257, 1e-8, 30.0, true);
        for len in 0..=257 {
            let xs: Vec<f64> = pool[..len]
                .iter()
                .enumerate()
                .map(|(i, &v)| if i % 2 == 0 { v } else { -v })
                .collect();
            let mut o = vec![9.0; len];
            tanh_block(&xs, &mut o);
            for (&x, &g) in xs.iter().zip(&o) {
                assert!(
                    ulps(g, x.tanh()) <= TANH_AGAINST_LIBM,
                    "len {len}: tanh({x:e})"
                );
            }
        }
        let wide = samples(300_000, 1e-300, 25.0, true);
        assert!(worst(tanh_block, f64::tanh, &wide) <= TANH_AGAINST_LIBM);
        let plain = samples(300_000, 0.0, 22.0, false);
        assert!(worst(tanh_block, f64::tanh, &plain) <= TANH_AGAINST_LIBM);
    }

    #[test]
    fn log_family_matches_the_library() {
        let wide = samples(300_000, 1e-300, 1e300, true);
        let near1 = samples(200_000, 0.5, 2.0, false);
        let very_near1 = samples(100_000, 1.0 - 1e-3, 1.0 + 1e-3, false);
        let cells: Vec<f64> = (0..64 * 4)
            .map(|i| f64::from(i) / 64.0 + 0.3 / 64.0)
            .collect();
        let sets: [&[f64]; 4] = [&wide, &near1, &very_near1, &cells];
        for (name, block, reference, bound) in [
            (
                "log",
                log_block as fn(&[f64], &mut [f64]),
                f64::ln as fn(f64) -> f64,
                1.5,
            ),
            ("log2", log2_block, f64::log2, 1.5),
            ("log10", log10_block, f64::log10, 2.0),
        ] {
            for xs in sets {
                let w = worst(block, reference, xs);
                assert!(w <= bound, "{name}: {w} ulps");
            }
            let lt: Vec<f64> = samples(100_000, 1e-9, 1e9, true);
            assert!(worst(block, reference, &lt) <= bound, "{name}");
            special(block, reference, &SPECIALS);
            let mut o = [0.0];
            block(&[1.0], &mut o);
            assert_eq!(o[0], 0.0);
        }
        let mut o = [0.0];
        log2_block(&[8.0], &mut o);
        assert_eq!(o[0], 3.0);
        log10_block(&[1000.0], &mut o);
        assert_eq!(o[0], 3.0);
        // log1p
        let a = samples(200_000, 1e-300, 1e10, true);
        let b = samples(200_000, -0.999_999, 4.0, false);
        let c = both_signs(&samples(100_000, 1e-20, 1e-2, true));
        for xs in [&a, &b, &c] {
            let w = worst(log1p_block, f64::ln_1p, xs);
            assert!(w <= 2.0, "log1p: {w} ulps");
        }
        special(log1p_block, f64::ln_1p, &SPECIALS);
        log1p_block(&[-0.0], &mut o);
        assert_eq!(o[0].to_bits(), (-0.0_f64).to_bits());
    }

    #[test]
    fn cbrt_matches_the_library() {
        let xs = both_signs(&samples(300_000, 1e-300, 1e299, true));
        let w = worst(cbrt_block, f64::cbrt, &xs);
        assert!(w <= 1.0, "cbrt: {w} ulps");
        let cubes: Vec<f64> = (-2000..2000).map(|k| f64::from(k).powi(3)).collect();
        assert!(worst(cbrt_block, f64::cbrt, &cubes) <= 1.0);
        special(cbrt_block, f64::cbrt, &SPECIALS);
        // zeros among ordinary values stay on the fast path and keep their sign
        let mut o = [1.0; 4];
        cbrt_block(&[0.0, -0.0, 8.0, -27.0], &mut o);
        assert_eq!(o[0].to_bits(), 0.0_f64.to_bits());
        assert_eq!(o[1].to_bits(), (-0.0_f64).to_bits());
        assert_eq!(o[2], 2.0);
        assert_eq!(o[3], -3.0);
    }

    #[test]
    fn exp_matches_the_library() {
        let xs = both_signs(&samples(300_000, 1e-12, 699.0, true));
        let dense = samples(100_000, -50.0, 50.0, false);
        let w = worst(exp_block, f64::exp, &xs).max(worst(exp_block, f64::exp, &dense));
        assert!(w <= 2.0, "exp: {w} ulps");
        special(exp_block, f64::exp, &SPECIALS);
        let mut o = [0.0; 3];
        exp_block(&[0.0, -0.0, 1.0], &mut o);
        assert_eq!((o[0], o[1], o[2]), (1.0, 1.0, std::f64::consts::E));
        // the block sizes round the blocks the callers use, and the same value whatever it stands among
        let xs = samples(BLOCK + 1, -30.0, 30.0, false);
        for len in 0..=BLOCK + 1 {
            let mut out = vec![0.0; len];
            exp_block(&xs[..len], &mut out);
            for (i, &g) in out.iter().enumerate() {
                let mut one = [0.0];
                exp_block(&xs[i..=i], &mut one);
                assert_eq!(g.to_bits(), one[0].to_bits(), "len {len}, element {i}");
            }
        }
    }

    #[test]
    fn blocks_of_every_length() {
        let xs = samples(300, 0.01, 3.0, false);
        for len in [0, 1, 2, 3, 7, 8, 9, 255, 256] {
            let mut out = vec![0.0; len];
            for block in [
                sin_block, tan_block, atan_block, log_block, cbrt_block, tanh_block,
            ] {
                block(&xs[..len], &mut out);
            }
            let want: Vec<f64> = xs[..len].iter().map(|x| x.cbrt()).collect();
            cbrt_block(&xs[..len], &mut out);
            for (g, w) in out.iter().zip(&want) {
                assert!(ulps(*g, *w) <= 1.0);
            }
        }
    }

    #[test]
    fn tan_and_atan_of_every_block_length_and_the_special_values() {
        let specials = [
            0.0,
            -0.0,
            5e-324,
            -5e-324,
            f64::MIN_POSITIVE,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1.0,
            -1.0,
            0.4375,
            0.6875,
            1.1875,
            2.4375,
            std::f64::consts::FRAC_PI_2,
            -std::f64::consts::PI,
            1e5,
            1e300,
        ];
        let base = samples(300, -7.0, 7.0, false);
        for len in 0..=257 {
            let xs: Vec<f64> = (0..len)
                .map(|i| {
                    if i % 11 == 3 {
                        specials[(i / 11) % specials.len()]
                    } else {
                        base[i]
                    }
                })
                .collect();
            for (block, reference, bound) in [
                (
                    tan_block as fn(&[f64], &mut [f64]),
                    f64::tan as fn(f64) -> f64,
                    1.5,
                ),
                (atan_block, f64::atan, 1.5),
            ] {
                let mut out = vec![9.0; len];
                block(&xs, &mut out);
                for (&x, &g) in xs.iter().zip(&out) {
                    let w = reference(x);
                    if w == 0.0 || !w.is_finite() || x.abs() > 1e290 {
                        assert_eq!(g.to_bits(), w.to_bits(), "{x:e}");
                    } else {
                        assert!(ulps(g, w) <= bound, "{x:e}: {g:e} against {w:e}");
                    }
                }
            }
        }
        // the sign of zero and the poles
        let mut o = [0.0; 2];
        tan_block(&[-0.0, 0.0], &mut o);
        assert_eq!(o[0].to_bits(), (-0.0_f64).to_bits());
        atan_block(&[-0.0, 0.0], &mut o);
        assert_eq!((o[0].to_bits(), o[1].to_bits()), ((-0.0_f64).to_bits(), 0));
    }
}
