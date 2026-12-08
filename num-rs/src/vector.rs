//! Slice kernels for the places where the compiler's own vectorisation needs a hand-shaped loop: the minimum and maximum
//! and the position of the first extremum. Stable, safe loops of independent lanes that LLVM turns into vector code.

/// Lanes of the plain-loop kernel: sixteen values per step, two 256-bit vectors' worth for each of the two operations.
const LANES: usize = 16;

/// The smallest or largest element (NaN if any is NaN; `None` for an empty slice), in a loop of independent lanes that the compiler turns into
/// `vminpd`/`vmaxpd` and an unordered compare. `x < a` selecting `x` is the instruction's own rule, so the select costs
/// nothing; `f64::min`, which must also skip a NaN, would add a compare and a blend to every step.
pub(crate) fn extremum(values: &[f64], max: bool) -> Option<f64> {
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
