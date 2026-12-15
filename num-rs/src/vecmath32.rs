//! Block kernels in single precision for `f32` arrays: `exp`, `log`, `sin` and `cos` computed in `f32` (eight lanes of a 256-bit
//! vector at a time) instead of in `f64` and rounded, which is what [`crate::vecmath`] does for them. An `f32` function costs
//! half the memory traffic and twice the lanes, at the price of some accuracy: every kernel here is within **2 ulps of `f32`**
//! of the true value (the sweeps in the tests measure the largest error they find against the C library's `f64` function, which
//! is correct to far less than an `f32` ulp), where the `f64` route gives half an ulp or a little more.
//!
//! Like the `f64` kernels, each is straight-line code over a block of up to [`BLOCK`] values, and covers only the arguments for
//! which its formulas hold (a normal positive argument for `log`, a moderate one for the others); a block that holds any other
//! (NaN, an infinity, a subnormal, zero for `log`, a large argument) is given to the `f64` kernel of [`crate::vecmath`] and
//! rounded, so that every special case comes out as before.

#![allow(clippy::excessive_precision, clippy::approx_constant)] // the constants are written as the sources of the formulas write them

use crate::vecmath::{BLOCK, cos_block, exp_block, log_block, sin_block};
use crate::widest::widened;

/// `a * b + c` fused where the build has the instruction, else two operations (where `mul_add` would be a library call).
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(target_feature = "fma") {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// `out[i] = fast(xs[i])` if `ok` holds for the whole block, else the `f64` kernel `wide` on the block, rounded.
#[inline(always)]
fn run(
    xs: &[f32],
    out: &mut [f32],
    ok: impl Fn(f32) -> bool,
    fast: impl Fn(f32) -> f32,
    wide: fn(&[f64], &mut [f64]),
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
        let (mut input, mut res) = ([0.0_f64; BLOCK], [0.0_f64; BLOCK]);
        for (t, &x) in input.iter_mut().zip(xs) {
            *t = f64::from(x);
        }
        wide(&input[..xs.len()], &mut res[..xs.len()]);
        for (o, &r) in out.iter_mut().zip(&res) {
            *o = r as f32;
        }
    }
}

const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23

widened! {
    /// `e^x` of a block, for `|x| < 86` (the result is then a normal number).
    ///
    /// `x = n ln2 + r` with `|r| <= ln2 / 2` (`ln2` in two pieces, the first with so few bits that `n` times it is exact), and
    /// `e^r = 1 + r + r^2 p(r)` with `p` of degree five; the result is that times `2^n`, which is made in the exponent field.
    #[inline(never)]
    pub(crate) fn exp_block32(xs: &[f32], out: &mut [f32]) {
        const LOG2E: f32 = 1.442_695_040_9;
        const LN2_HI: f32 = 0.693_359_375;
        const LN2_LO: f32 = -2.121_944_4e-4;
        run(
            xs,
            out,
            |x| x.abs() < 86.0,
            |x| {
                let t = x * LOG2E + MAGIC;
                let n = t - MAGIC;
                // the integer as the low bits of the sum
                let ni = t.to_bits().wrapping_sub(MAGIC.to_bits()) as i32;
                let r = fma(n, -LN2_LO, fma(n, -LN2_HI, x));
                let p = fma(
                    fma(
                        fma(
                            fma(
                                fma(1.987_569_15e-4, r, 1.398_199_950_7e-3),
                                r,
                                8.333_451_907_3e-3,
                            ),
                            r,
                            4.166_579_589_4e-2,
                        ),
                        r,
                        1.666_666_545_9e-1,
                    ),
                    r,
                    5.000_000_120_1e-1,
                );
                let e = fma(p * r, r, r) + 1.0;
                let scale = f32::from_bits(((ni + 127) << 23) as u32);
                e * scale
            },
            exp_block,
        );
    }
}

widened! {
    /// `ln x` of a block, for a positive normal `x`.
    ///
    /// `x = 2^e m` with `m` in `[sqrt(1/2), sqrt 2)`, `f = m - 1` (exact), `ln m = f - f^2 / 2 + f^3 q(f)` with `q` of degree eight,
    /// and `ln x = e ln2 + ln m`, `ln2` in two pieces.
    #[inline(never)]
    pub(crate) fn log_block32(xs: &[f32], out: &mut [f32]) {
        const LN2_HI: f32 = 0.693_359_375;
        const LN2_LO: f32 = -2.121_944_4e-4;
        run(
            xs,
            out,
            |x| (f32::MIN_POSITIVE..=f32::MAX).contains(&x),
            |x| {
                let b = x.to_bits();
                let mut e = ((b >> 23) as i32 - 127) as f32;
                let m = f32::from_bits((b & 0x007F_FFFF) | 0x3F80_0000);
                // m in [1, 2): above sqrt 2 take half of it and one more exponent
                let high = m > std::f32::consts::SQRT_2;
                let m = if high { m * 0.5 } else { m };
                e += if high { 1.0 } else { 0.0 };
                let f = m - 1.0;
                let z = f * f;
                let q = fma(
                    fma(
                        fma(
                            fma(
                                fma(
                                    fma(
                                        fma(
                                            fma(7.037_683_629_2e-2, f, -1.151_461_031_0e-1),
                                            f,
                                            1.167_699_874_0e-1,
                                        ),
                                        f,
                                        -1.242_014_084_6e-1,
                                    ),
                                    f,
                                    1.424_932_278_7e-1,
                                ),
                                f,
                                -1.666_805_766_5e-1,
                            ),
                            f,
                            2.000_071_476_5e-1,
                        ),
                        f,
                        -2.499_999_399_3e-1,
                    ),
                    f,
                    3.333_333_117_4e-1,
                );
                let y = fma(f * z, q, fma(e, LN2_LO, -0.5 * z));
                // f + y first (they are small), then the exponent's share
                fma(e, LN2_HI, f + y)
            },
            log_block,
        );
    }
}

/// `pi / 2` as four `f32`, each the rounding of what the ones before leave (24 significant bits each, so that a fused
/// multiply-add of one with an integer below `2^13` loses nothing; together they have about 100 bits).
const PIO2: [f32; 4] = [
    1.570_796_370_506_286_6,
    -4.371_138_828_673_793e-8,
    -1.715_124_510_005_881_9e-15,
    1.056_299_898_220_315e-23,
];
/// The arguments the reduction below handles with rounding errors far under an `f32` ulp of the result.
const LIMIT: f32 = 8192.0;

/// `x` reduced to `r` in `[-pi/4, pi/4]` and the quadrant, for `|x| <= LIMIT` (needs the fused multiply-add: without it the
/// kernels below send every block to the `f64` ones).
#[inline(always)]
fn reduce(x: f32) -> (f32, i32) {
    const TWO_OVER_PI: f32 = 0.636_619_772_367_581_4;
    let t = x * TWO_OVER_PI + MAGIC;
    let n = t - MAGIC;
    let ni = t.to_bits().wrapping_sub(MAGIC.to_bits()) as i32;
    let mut r = fma(-n, PIO2[0], x);
    r = fma(-n, PIO2[1], r);
    r = fma(-n, PIO2[2], r);
    r = fma(-n, PIO2[3], r);
    (r, ni)
}

#[inline(always)]
fn reducible(x: f32) -> bool {
    cfg!(target_feature = "fma") && x.abs() <= LIMIT
}

#[inline(always)]
fn sin_poly(r: f32) -> f32 {
    let z = r * r;
    let p = fma(
        fma(-1.951_529_589_1e-4, z, 8.332_160_873_6e-3),
        z,
        -1.666_665_461_1e-1,
    );
    fma(r * z, p, r)
}

#[inline(always)]
fn cos_poly(r: f32) -> f32 {
    let z = r * r;
    let p = fma(
        fma(2.443_315_711_8e-5, z, -1.388_731_625_5e-3),
        z,
        4.166_664_568_3e-2,
    );
    fma(z * z, p, fma(z, -0.5, 1.0))
}

/// The value in quadrant `n` of `sin` (`SIN`) or `cos`, as [`crate::vecmath`] has it: both polynomials, one chosen, the sign set
/// by the sign bit.
#[inline(always)]
fn quadrant<const SIN: bool>(r: f32, n: i32) -> f32 {
    let m = if SIN { n } else { n + 1 };
    let v = if m & 1 == 0 { sin_poly(r) } else { cos_poly(r) };
    f32::from_bits(v.to_bits() ^ ((m as u32 & 2) << 30))
}

widened! {
    /// `sin` of a block, for `|x| <= 8192`.
    #[inline(never)]
    pub(crate) fn sin_block32(xs: &[f32], out: &mut [f32]) {
        run(
            xs,
            out,
            reducible,
            |x| {
                let (r, n) = reduce(x);
                let v = quadrant::<true>(r, n);
                if x == 0.0 { x } else { v } // keeps the sign of zero
            },
            sin_block,
        );
    }
}

widened! {
    /// `cos` of a block, for `|x| <= 8192`.
    #[inline(never)]
    pub(crate) fn cos_block32(xs: &[f32], out: &mut [f32]) {
        run(
            xs,
            out,
            reducible,
            |x| {
                let (r, n) = reduce(x);
                quadrant::<false>(r, n)
            },
            cos_block,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The error of `got` in ulps of `f32` against the exact value `want` (an `f64`, far more accurate than an `f32`).
    fn ulps(got: f32, want: f64) -> f64 {
        if want.is_nan() {
            return if got.is_nan() { 0.0 } else { f64::INFINITY };
        }
        let r = want as f32;
        if r.is_infinite() || got.is_infinite() {
            return if got == r { 0.0 } else { f64::INFINITY };
        }
        let ulp = if r == 0.0 {
            f64::from(f32::from_bits(1))
        } else {
            // the spacing of the floats around `want`
            let b = r.abs().to_bits();
            f64::from(f32::from_bits(b + 1)) - f64::from(f32::from_bits(b))
        };
        (f64::from(got) - want).abs() / ulp
    }

    type Kernel = fn(&[f32], &mut [f32]);
    type Reference = fn(f64) -> f64;

    /// The largest error of `kernel` against `reference` over the `f32` values `lo..hi` taken by bit pattern with this stride
    /// (a dense sweep: neighbours in the thousands), blocks of 256.
    fn sweep(kernel: Kernel, reference: fn(f64) -> f64, lo: f32, hi: f32, stride: u32) -> f64 {
        let (a, b) = (lo.to_bits(), hi.to_bits());
        assert!(a < b && (lo >= 0.0));
        let mut worst = 0.0_f64;
        let mut bits = a;
        let mut buf = Vec::new();
        while bits < b {
            buf.push(f32::from_bits(bits));
            bits += stride;
            if buf.len() == BLOCK || bits >= b {
                let mut out = vec![0.0_f32; buf.len()];
                kernel(&buf, &mut out);
                for (&x, &g) in buf.iter().zip(&out) {
                    worst = worst.max(ulps(g, reference(f64::from(x))));
                    worst = worst.max(ulps(
                        {
                            let mut o = [0.0_f32];
                            kernel(&[-x], &mut o);
                            o[0]
                        },
                        reference(-f64::from(x)),
                    ));
                }
                buf.clear();
            }
        }
        worst
    }

    #[test]
    fn exp_is_within_two_ulps() {
        // the whole range of the kernel, and the small arguments where the series is nearly 1 + x
        let w = sweep(exp_block32, f64::exp, 0.0, 86.0, 97);
        let small = sweep(exp_block32, f64::exp, 1e-10, 1.0, 211);
        println!("exp: {w} {small}");
        assert!(w <= 2.0 && small <= 2.0, "{w} {small}");
    }

    #[test]
    fn log_is_within_two_ulps() {
        // every binade, and the neighbourhood of 1 where the result is small
        let w = sweep(log_block32, f64::ln, f32::MIN_POSITIVE, 3.0e38, 4099);
        let near_one = sweep(log_block32, f64::ln, 0.5, 2.0, 3);
        let one_to_two = sweep(log_block32, f64::ln, 1.0, 1.0000001, 1);
        println!("log: {w} {near_one} {one_to_two}");
        assert!(
            w <= 2.0 && near_one <= 2.0 && one_to_two <= 2.0,
            "{w} {near_one}"
        );
    }

    #[test]
    fn sin_and_cos_are_within_two_ulps() {
        if !cfg!(target_feature = "fma") {
            return; // the kernels hand every block to the f64 ones
        }
        let s = sweep(sin_block32, f64::sin, 0.0, 8192.0, 101);
        let c = sweep(cos_block32, f64::cos, 0.0, 8192.0, 101);
        let s_small = sweep(sin_block32, f64::sin, 1e-8, 4.0, 5);
        let c_small = sweep(cos_block32, f64::cos, 1e-8, 4.0, 5);
        println!("sin {s} {s_small} cos {c} {c_small}");
        assert!(s <= 2.0 && c <= 2.0 && s_small <= 2.0 && c_small <= 2.0);
    }

    #[test]
    fn the_arguments_near_the_multiples_of_half_pi_are_accurate() {
        if !cfg!(target_feature = "fma") {
            return;
        }
        // the f32 neighbours of k pi/2 are where the reduction matters most
        let mut worst = 0.0_f64;
        for k in 1..5000_u32 {
            let m = f64::from(k) * std::f64::consts::FRAC_PI_2;
            let c = m as f32;
            for d in 0..5_u32 {
                for x in [
                    f32::from_bits(c.to_bits() + d),
                    f32::from_bits(c.to_bits() - d),
                ] {
                    let (mut s, mut co) = ([0.0_f32], [0.0_f32]);
                    sin_block32(&[x], &mut s);
                    cos_block32(&[x], &mut co);
                    worst = worst.max(ulps(s[0], f64::from(x).sin()));
                    worst = worst.max(ulps(co[0], f64::from(x).cos()));
                }
            }
        }
        println!("near k pi/2: {worst}");
        assert!(worst <= 2.0, "{worst}");
    }

    #[test]
    fn special_values_come_out_as_the_wide_kernels_give_them() {
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            f32::from_bits(1),
            -f32::from_bits(1),
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            100.0,
            -100.0,
            1e5,
            -1e5,
            1.0,
            -1.0,
        ];
        let kernels: [(Kernel, Reference); 4] = [
            (exp_block32, f64::exp),
            (log_block32, f64::ln),
            (sin_block32, f64::sin),
            (cos_block32, f64::cos),
        ];
        for (kernel, reference) in kernels {
            for &s in &specials {
                // alone, and in a block of ordinary values (which then goes the wide way, as a whole)
                for len in [1, 2, 17] {
                    let mut xs = vec![0.5_f32; len];
                    xs[len - 1] = s;
                    let mut out = vec![0.0_f32; len];
                    kernel(&xs, &mut out);
                    for (&x, &g) in xs.iter().zip(&out) {
                        let want = reference(f64::from(x));
                        let e = ulps(g, want);
                        assert!(e <= 2.0, "{x:e}: got {g:e}, wanted {want:e}");
                        if want == 0.0 {
                            assert_eq!(g.to_bits(), (want as f32).to_bits(), "{x:e}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn every_block_size_and_a_non_contiguous_origin() {
        let all: Vec<f32> = (0..BLOCK + 1)
            .map(|i| (i as f32 - 100.0) * 0.173 + 0.01)
            .collect();
        for len in 0..=BLOCK + 1 {
            for kernel in [exp_block32, sin_block32, cos_block32] {
                let mut out = vec![0.0_f32; len];
                kernel(&all[..len], &mut out);
                let mut single = vec![0.0_f32; len];
                for i in 0..len {
                    kernel(&all[i..=i], &mut single[i..=i]);
                }
                assert_eq!(out, single, "block of {len}");
            }
        }
        // a strided view is made contiguous by the caller; the kernel itself sees a copy
        let strided: Vec<f32> = all.iter().step_by(3).copied().collect();
        let mut out = vec![0.0_f32; strided.len()];
        exp_block32(&strided, &mut out);
        assert!(
            out.iter()
                .zip(&strided)
                .all(|(&g, &x)| ulps(g, f64::from(x).exp()) <= 2.0)
        );
    }
}
