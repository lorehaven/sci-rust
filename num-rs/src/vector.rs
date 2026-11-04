//! Kernels written with explicit vectors (`std::simd`), for the places where the compiler's own vectorisation falls short:
//! `exp`, `pow` and the minimum and maximum.
//!
//! This is the `simd` feature, which needs a nightly compiler (`portable_simd` is not stable yet; on stable the feature does nothing). Without it the
//! same functions are plain loops with the same results, so the rest of the crate calls them either way. The vectors are as
//! wide as the build allows: 256 bits with the workspace's `x86-64-v3` setting, 128 bits for the baseline.

#[cfg(portable_simd_available)]
mod imp {
    use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
    use std::simd::num::{SimdFloat, SimdInt, SimdUint};
    use std::simd::{Mask, Select, Simd, StdFloat};

    const W: usize = 4;
    type V = Simd<f64, W>;

    /// `e^x` for four values, with no branches: valid for `|x| < 708`.
    #[inline(always)]
    fn exp4(x: V) -> V {
        let magic = V::splat(6_755_399_441_055_744.0); // 1.5 * 2^52
        let t = x * V::splat(std::f64::consts::LOG2_E) + magic;
        let k = t - magic;
        // the integer k is in the low bits of t
        let n = (t.to_bits() - magic.to_bits()).cast::<i64>();
        let r = (x - k * V::splat(6.931_471_803_691_238_164_90e-1))
            - k * V::splat(1.908_214_929_270_587_700_02e-10);
        let r2 = r * r;
        let r4 = r2 * r2;
        let r8 = r4 * r4;
        let c = |a: f64, b: f64| V::splat(a) + r * V::splat(b);
        let a0 = V::splat(1.0) + r;
        let a1 = c(0.5, 1.0 / 6.0);
        let a2 = c(1.0 / 24.0, 1.0 / 120.0);
        let a3 = c(1.0 / 720.0, 1.0 / 5_040.0);
        let a4 = c(1.0 / 40_320.0, 1.0 / 362_880.0);
        let a5 = c(1.0 / 3_628_800.0, 1.0 / 39_916_800.0);
        let a6 = c(1.0 / 479_001_600.0, 1.0 / 6_227_020_800.0);
        let p = (a0 + r2 * a1) + r4 * (a2 + r2 * a3) + r8 * ((a4 + r2 * a5) + r4 * a6);
        let scale = V::from_bits(((n + Simd::splat(1023)) << Simd::splat(52)).cast::<u64>());
        p * scale
    }

    /// `x^y` for four normal positive bases (see `fastmath::pow_in_domain`, whose steps these are).
    #[inline(always)]
    fn pow4(x: V, y: V) -> V {
        let c = V::splat;
        let bits = x.to_bits();
        let mant = Simd::<u64, W>::splat((1 << 52) - 1);
        let mut m = V::from_bits((bits & mant) | Simd::splat(1023 << 52));
        let mut ef = V::from_bits(Simd::splat(0x4330_0000_0000_0000) | (bits >> Simd::splat(52)))
            - c(4_503_599_627_370_496.0)
            - c(1023.0);
        let high = m.simd_gt(c(std::f64::consts::SQRT_2));
        m = high.select(m * c(0.5), m);
        ef += high.select(c(1.0), c(0.0));
        let num = m - c(1.0);
        let (den, den_lo) = two_sum(m, c(1.0));
        let inv = c(1.0) / den;
        let s_hi = num * inv;
        let rem = (-s_hi).mul_add(den, num) - s_hi * den_lo;
        let s_lo = rem * inv;
        let s2 = s_hi * s_hi;
        let (x2, x4) = (s2 * s2, s2 * s2 * (s2 * s2));
        let k = crate::fastmath::ATANH_TAIL;
        let q = |i: usize| s2.mul_add(c(k[2 * i + 1]), c(k[2 * i]));
        let r0 = x2.mul_add(q(1), q(0));
        let r1 = x2.mul_add(q(3), q(2));
        let r2 = x2.mul_add(q(5), q(4));
        let s1 = x4.mul_add(c(k[12]), r2);
        let p = (x4 * x4).mul_add(s1, x4.mul_add(r1, r0));
        let tail = c(2.0) * s_hi * s2 * p;
        let (hi, lo1) = two_sum(ef * c(super::LN2_HI), c(2.0) * s_hi);
        let lo = lo1 + (ef * c(super::LN2_LO) + c(2.0) * s_lo + tail);
        let ph = y * hi;
        let pl = y.mul_add(hi, -ph) + y * lo;
        let (arg, arg_lo) = two_sum(ph, pl);
        let big = exp_core4(arg.simd_clamp(c(-700.0), c(700.0)));
        big + big * arg_lo
    }

    #[inline(always)]
    fn two_sum(a: V, b: V) -> (V, V) {
        let s = a + b;
        let bb = s - a;
        (s, (a - (s - bb)) + (b - bb))
    }

    #[inline(always)]
    fn exp_core4(x: V) -> V {
        let magic = V::splat(6_755_399_441_055_744.0);
        let t = x * V::splat(std::f64::consts::LOG2_E) + magic;
        let k = t - magic;
        let n = (t.to_bits() - magic.to_bits()).cast::<i64>();
        let r = (x - k * V::splat(6.931_471_803_691_238_164_90e-1))
            - k * V::splat(1.908_214_929_270_587_700_02e-10);
        let r2 = r * r;
        let r4 = r2 * r2;
        let r8 = r4 * r4;
        let cc = |a: f64, b: f64| r.mul_add(V::splat(b), V::splat(a));
        let a0 = V::splat(1.0) + r;
        let a1 = cc(0.5, 1.0 / 6.0);
        let a2 = cc(1.0 / 24.0, 1.0 / 120.0);
        let a3 = cc(1.0 / 720.0, 1.0 / 5_040.0);
        let a4 = cc(1.0 / 40_320.0, 1.0 / 362_880.0);
        let a5 = cc(1.0 / 3_628_800.0, 1.0 / 39_916_800.0);
        let a6 = cc(1.0 / 479_001_600.0, 1.0 / 6_227_020_800.0);
        let lo = r2.mul_add(a1, a0);
        let mid = r2.mul_add(a3, a2);
        let hi = r4.mul_add(a6, r2.mul_add(a5, a4));
        let p = r8.mul_add(hi, r4.mul_add(mid, lo));
        p * V::from_bits(((n + Simd::splat(1023)) << Simd::splat(52)).cast::<u64>())
    }

    /// `out[i] = xs[i]^ys[i]` (or `ys[0]` for all) in the domain of `fastmath::pow_in_domain`, four at a time.
    pub fn pow_into(xs: &[f64], ys: &[f64], out: &mut [f64]) {
        let (xc, xt) = xs.as_chunks::<W>();
        let (oc, ot) = out.as_chunks_mut::<W>();
        for (i, (x, o)) in xc.iter().zip(oc).enumerate() {
            let y = if ys.len() == 1 {
                V::splat(ys[0])
            } else {
                V::from_slice(&ys[i * W..i * W + W])
            };
            *o = pow4(V::from_array(*x), y).to_array();
        }
        let done = xc.len() * W;
        for (j, (x, o)) in xt.iter().zip(ot).enumerate() {
            *o = super::pow_scalar(*x, if ys.len() == 1 { ys[0] } else { ys[done + j] });
        }
    }

    pub fn exp_slice(values: &mut [f64]) {
        let (head, tail) = values.as_chunks_mut::<W>();
        for chunk in head {
            let x = V::from_array(*chunk);
            let in_range: Mask<i64, W> = x.abs().simd_lt(V::splat(708.0));
            if in_range.all() {
                *chunk = exp4(x).to_array();
            } else {
                for v in chunk.iter_mut() {
                    *v = super::exp_scalar(*v);
                }
            }
        }
        for v in tail {
            *v = super::exp_scalar(*v);
        }
    }

    /// The minimum (`max = false`) or maximum of a slice: NaN if there is one, `None` if empty.
    pub fn extremum(values: &[f64], max: bool) -> Option<f64> {
        let (head, tail) = values.as_chunks::<W>();
        let first = *values.first()?;
        let mut acc = [V::splat(first); 4];
        let mut nan = Mask::<i64, W>::splat(false);
        let (quads, rest) = head.as_chunks::<4>();
        for quad in quads {
            for (a, chunk) in acc.iter_mut().zip(quad) {
                let x = V::from_array(*chunk);
                nan |= x.simd_ne(x);
                *a = if max { a.simd_max(x) } else { a.simd_min(x) };
            }
        }
        for chunk in rest {
            let x = V::from_array(*chunk);
            nan |= x.simd_ne(x);
            acc[0] = if max {
                acc[0].simd_max(x)
            } else {
                acc[0].simd_min(x)
            };
        }
        if nan.any() || tail.iter().any(|v| v.is_nan()) {
            return Some(f64::NAN);
        }
        let folded =
            acc.iter().skip(1).fold(
                acc[0],
                |m, a| if max { m.simd_max(*a) } else { m.simd_min(*a) },
            );
        let v = folded.to_array();
        let best = v
            .iter()
            .chain(tail)
            .copied()
            .fold(first, |m, x| if max { m.max(x) } else { m.min(x) });
        Some(best)
    }
}

#[cfg(not(portable_simd_available))]
mod imp {
    /// Lanes of the plain-loop kernel: sixteen values per step, two 256-bit vectors' worth for each of the two operations.
    const LANES: usize = 16;

    /// The smallest or largest element (NaN if any is NaN), in a loop of independent lanes that the compiler turns into
    /// `vminpd`/`vmaxpd` and an unordered compare. `x < a` selecting `x` is the instruction's own rule, so the select costs
    /// nothing; `f64::min`, which must also skip a NaN, would add a compare and a blend to every step.
    pub fn extremum(values: &[f64], max: bool) -> Option<f64> {
        let first = *values.first()?;
        let mut acc = [first; LANES];
        let mut nan = [false; LANES];
        let (chunks, tail) = values.as_chunks::<LANES>();
        if max {
            for chunk in chunks {
                for ((a, n), &x) in acc.iter_mut().zip(&mut nan).zip(chunk) {
                    *n |= x.is_nan();
                    *a = if x > *a { x } else { *a };
                }
            }
        } else {
            for chunk in chunks {
                for ((a, n), &x) in acc.iter_mut().zip(&mut nan).zip(chunk) {
                    *n |= x.is_nan();
                    *a = if x < *a { x } else { *a };
                }
            }
        }
        if nan.iter().any(|&n| n) || tail.iter().any(|v| v.is_nan()) {
            return Some(f64::NAN);
        }
        let best = acc.iter().chain(tail).copied().fold(first, |m, x| {
            if max {
                if x > m { x } else { m }
            } else if x < m {
                x
            } else {
                m
            }
        });
        Some(best)
    }
}

#[cfg(portable_simd_available)]
use crate::fastmath::{LN2_HI, LN2_LO, pow_scalar};

#[cfg(portable_simd_available)]
pub(crate) use imp::pow_into;

#[cfg(portable_simd_available)]
fn exp_scalar(x: f64) -> f64 {
    x.exp()
}

/// `e^x` for every element, in place.
#[cfg(portable_simd_available)]
pub(crate) fn exp_slice(values: &mut [f64]) {
    imp::exp_slice(values);
}

/// The first position holding `best` or a NaN (0 if there is none): sixteen values are compared at a time, and only the
/// block that holds it is searched for the position.
pub(crate) fn first_position(values: &[f64], best: f64) -> usize {
    const LANES: usize = 16;
    let (chunks, tail) = values.as_chunks::<LANES>();
    let mut start = 0;
    for chunk in chunks {
        let mut hit = false;
        for &x in chunk {
            hit |= x == best || x.is_nan();
        }
        if hit {
            return start
                + chunk
                    .iter()
                    .position(|&x| x == best || x.is_nan())
                    .unwrap_or(0);
        }
        start += LANES;
    }
    start
        + tail
            .iter()
            .position(|&x| x == best || x.is_nan())
            .unwrap_or(0)
}

/// The smallest or largest element (NaN if any is NaN); `None` for an empty slice.
pub(crate) fn extremum(values: &[f64], max: bool) -> Option<f64> {
    imp::extremum(values, max)
}

#[cfg(all(test, portable_simd_available))]
mod tests {
    use super::*;

    #[test]
    fn exp_matches_the_library_everywhere() {
        let mut v: Vec<f64> = (-3000..3000).map(|i| f64::from(i) * 0.2431).collect();
        v.extend([
            0.0,
            -0.0,
            709.0,
            -745.0,
            710.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            1e-300,
        ]);
        let want: Vec<f64> = v.iter().map(|x| x.exp()).collect();
        exp_slice(&mut v);
        for (g, w) in v.iter().zip(&want) {
            if w.is_nan() {
                assert!(g.is_nan());
            } else if *w == 0.0 || w.is_infinite() || *w < 1e-300 {
                assert!(
                    g == w || (g - w).abs() <= w.abs() * 1e-9 + f64::MIN_POSITIVE * 1e3,
                    "{g} {w}"
                );
            } else {
                assert!(((g - w) / w).abs() <= 4.0 * f64::EPSILON, "{g} {w}");
            }
        }
    }
}

#[cfg(test)]
mod extremum_tests {
    use super::*;

    #[test]
    fn extremum_sees_every_position_and_nan() {
        for n in [1, 3, 4, 15, 16, 17, 31, 32, 33, 64, 100, 1001] {
            let v: Vec<f64> = (0..n)
                .map(|i| ((i * 7919 + 13) % 101) as f64 - 50.0)
                .collect();
            let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(extremum(&v, false), Some(lo), "min {n}");
            assert_eq!(extremum(&v, true), Some(hi), "max {n}");
            for at in [0, n / 2, n - 1] {
                let mut w = v.clone();
                w[at] = f64::NAN;
                assert!(extremum(&w, true).unwrap().is_nan(), "nan {n} {at}");
            }
        }
        assert_eq!(extremum(&[], true), None);
    }
}
