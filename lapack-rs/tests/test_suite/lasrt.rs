//! Unit tests for `lasrt`: short (insertion-sort) and long (quicksort
//! partition) paths, both orders, and argument validation.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lasrt::{dlasrt, slasrt};
    use lapack_rs::options::SortOrder;

    /// Deterministic pseudo-random sequence (LCG) with duplicates.
    fn data(n: usize) -> Vec<f64> {
        let mut s: u64 = 12345;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((s >> 33) % 50) as f64 - 25.0
            })
            .collect()
    }

    #[test]
    fn short_increasing_and_decreasing() {
        let v = [3.0, -1.0, 2.0, 2.0, 0.5_f64];
        let mut d = FortranArray::new(&v, &[5]);
        dlasrt(SortOrder::Increasing, 5, &mut d).unwrap();
        assert_eq!(d.get_data(), &[-1.0, 0.5, 2.0, 2.0, 3.0]);
        dlasrt(SortOrder::Decreasing, 5, &mut d).unwrap();
        assert_eq!(d.get_data(), &[3.0, 2.0, 2.0, 0.5, -1.0]);
    }

    #[test]
    fn long_arrays_use_quicksort_and_match_std_sort() {
        for n in [21usize, 22, 100, 1000] {
            let v = data(n);
            let mut expect = v.clone();
            expect.sort_by(|a, b| a.partial_cmp(b).unwrap());

            let mut d = FortranArray::new(&v, &[n]);
            dlasrt(SortOrder::Increasing, n as i32, &mut d).unwrap();
            assert_eq!(d.get_data(), &expect[..], "increasing n={n}");

            expect.reverse();
            let mut d = FortranArray::new(&v, &[n]);
            dlasrt(SortOrder::Decreasing, n as i32, &mut d).unwrap();
            assert_eq!(d.get_data(), &expect[..], "decreasing n={n}");
        }
    }

    #[test]
    fn already_sorted_and_reversed_inputs() {
        let up: Vec<f64> = (0..50).map(f64::from).collect();
        let mut d = FortranArray::new(&up, &[50]);
        dlasrt(SortOrder::Increasing, 50, &mut d).unwrap();
        assert_eq!(d.get_data(), &up[..]);
        dlasrt(SortOrder::Decreasing, 50, &mut d).unwrap();
        let mut down = up;
        down.reverse();
        assert_eq!(d.get_data(), &down[..]);
    }

    #[test]
    fn trivial_sizes_are_no_ops() {
        let mut d = FortranArray::new(&[4.0_f64], &[1]);
        dlasrt(SortOrder::Increasing, 1, &mut d).unwrap();
        assert_eq!(d.get_data(), &[4.0]);
        let mut e = FortranArray::new(&[4.0_f64], &[1]);
        dlasrt(SortOrder::Increasing, 0, &mut e).unwrap();
    }

    #[test]
    fn negative_n_is_rejected_as_argument_2() {
        let mut d = FortranArray::new(&[1.0_f64], &[1]);
        let err = dlasrt(SortOrder::Increasing, -1, &mut d).unwrap_err();
        assert_eq!(err.info(), -2);
    }

    #[test]
    fn single_precision() {
        let mut d = FortranArray::new(&[2.0_f32, 1.0, 3.0], &[3]);
        slasrt(SortOrder::Increasing, 3, &mut d).unwrap();
        assert_eq!(d.get_data(), &[1.0, 2.0, 3.0]);
    }
}
