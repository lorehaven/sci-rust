//! Slice kernels for the places where the compiler's own vectorisation needs a hand-shaped loop: the minimum and maximum
//! and the position of the first extremum. Stable, safe loops of independent lanes that LLVM turns into vector code.

/// Lanes of the plain-loop kernel: sixteen values per step, two 256-bit vectors' worth for each of the two operations.
const LANES: usize = 16;

macro_rules! extremum_kernels {
    ($float:ty, $extremum:ident, $first_position:ident) => {
        /// The smallest or largest element (NaN if any is NaN; `None` for an empty slice), in a loop of independent lanes
        /// that the compiler turns into minimum or maximum instructions and an unordered compare. `x < a` selecting `x` is
        /// the instruction's own rule, so the select costs nothing; `min`, which must also skip a NaN, would add a compare
        /// and a blend to every step.
        #[inline]
        pub(crate) fn $extremum(values: &[$float], max: bool) -> Option<$float> {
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
                return Some(<$float>::NAN);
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

        /// The first position holding `best` or a NaN (0 if there is none): 32 values are compared at a time (counted
        /// rather than OR-ed, which the compiler vectorises), and only the block that holds it is searched.
        #[inline]
        pub(crate) fn $first_position(values: &[$float], best: $float) -> usize {
            let (chunks, tail) = values.as_chunks::<{ 2 * LANES }>();
            let mut start = 0;
            for chunk in chunks {
                let mut hits = 0_u32;
                for &x in chunk {
                    hits += u32::from((x == best) | x.is_nan());
                }
                if hits != 0 {
                    return start
                        + chunk
                            .iter()
                            .position(|&x| x == best || x.is_nan())
                            .unwrap_or(0);
                }
                start += 2 * LANES;
            }
            start
                + tail
                    .iter()
                    .position(|&x| x == best || x.is_nan())
                    .unwrap_or(0)
        }
    };
}

extremum_kernels!(f64, extremum, first_position);
extremum_kernels!(f32, extremum_f32, first_position_f32);

// (None of these is compiled a second time for AVX-512 with `widened!`: that copy of them is the slower one.)

macro_rules! row_kernels {
    ($float:ty, $extremum:ident, $first_position:ident, $rows:ident, $arg_rows:ident) => {
        /// The extremum of every row of `len` values.
        pub(crate) fn $rows(values: &[$float], len: usize, max: bool, out: &mut [$float]) {
            for (o, row) in out.iter_mut().zip(values.chunks_exact(len)) {
                *o = $extremum(row, max).unwrap_or(<$float>::NAN);
            }
        }

        /// The position of the first extremum (or NaN) of every row of `len` values.
        pub(crate) fn $arg_rows(values: &[$float], len: usize, max: bool, out: &mut [usize]) {
            for (o, row) in out.iter_mut().zip(values.chunks_exact(len)) {
                *o = $first_position(row, $extremum(row, max).unwrap_or(<$float>::NAN));
            }
        }
    };
}

row_kernels!(
    f64,
    extremum,
    first_position,
    extremum_rows,
    arg_extremum_rows
);
row_kernels!(
    f32,
    extremum_f32,
    first_position_f32,
    extremum_rows_f32,
    arg_extremum_rows_f32
);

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
                assert_eq!(first_position(&w, f64::NAN), at, "first nan {n} {at}");
                let first = v.iter().position(|&x| x == v[at]).unwrap();
                assert_eq!(first_position(&v, v[at]), first, "first {n} {at}");
            }
        }
        assert_eq!(extremum(&[], true), None);
    }
}
