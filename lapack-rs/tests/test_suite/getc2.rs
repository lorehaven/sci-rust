//! Unit tests for `getc2`. The full factor-then-solve correctness check
//! lives in `gesc2`'s test suite (see its module doc) - these focus on
//! `getc2`'s own directly-observable outputs.

#[cfg(test)]
mod tests {
    // Every value compared below is exactly representable.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::getc2::{dgetc2, sgetc2};

    /// `n = 1`: `ipiv[1] = jpiv[1] = 1` always, and a large-enough entry
    /// is left untouched (`info = 0`).
    #[test]
    fn single_element_no_perturbation_needed() {
        let mut a = FortranArray::new(&[5.0_f64], &[1, 1]);
        let mut ipiv = FortranArray::new(&[0_i32], &[1]);
        let mut jpiv = FortranArray::new(&[0_i32], &[1]);
        let info = dgetc2(1, &mut a, 1, &mut ipiv, &mut jpiv);
        assert_eq!(info, 0);
        assert_eq!((ipiv[1], jpiv[1]), (1, 1));
        assert_eq!(a.get_data()[0], 5.0);
    }

    /// Every `ipiv`/`jpiv` entry for `i` must land in `i..=n` (a pivot
    /// swap partner is always at or after the current position, per the
    /// search range `i..=n` the reference itself searches over), and the
    /// factored diagonal must never be smaller in magnitude than the
    /// singularity threshold the routine itself established (`smin`,
    /// re-derived here as `eps*xmax` where `xmax` is `A`'s largest entry
    /// before factoring).
    #[test]
    fn pivots_are_in_range_and_diagonal_is_never_perturbed_for_well_conditioned_a() {
        let a_data = [2.0, 4.0, 8.0, 1.0, 3.0, 7.0, 1.0, 3.0, 9.0_f64];
        let xmax = a_data.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
        let mut a = FortranArray::new(&a_data, &[3, 3]);
        let mut ipiv = FortranArray::new(&[0_i32; 3], &[3]);
        let mut jpiv = FortranArray::new(&[0_i32; 3], &[3]);
        let info = dgetc2(3, &mut a, 3, &mut ipiv, &mut jpiv);

        assert_eq!(info, 0);
        for i in 1_i32..=3 {
            assert!((i..=3).contains(&ipiv[i]), "ipiv[{i}] = {}", ipiv[i]);
            assert!((i..=3).contains(&jpiv[i]), "jpiv[{i}] = {}", jpiv[i]);
        }
        let eps = f64::EPSILON;
        let smin_floor = eps * xmax;
        for i in 1_i32..=3 {
            assert!(
                a[(i, i)].abs() >= smin_floor * 0.99,
                "diagonal {i} too small"
            );
        }
    }

    /// `sgetc2` is `dgetc2`'s single-precision counterpart, checked on a
    /// small, exactly representable problem.
    #[test]
    fn single_precision_form_factors_the_same_shape_problem() {
        let mut a = FortranArray::new(&[2.0_f32, 4.0, 1.0, 3.0], &[2, 2]);
        let mut ipiv = FortranArray::new(&[0_i32; 2], &[2]);
        let mut jpiv = FortranArray::new(&[0_i32; 2], &[2]);
        let info = sgetc2(2, &mut a, 2, &mut ipiv, &mut jpiv);
        assert_eq!(info, 0);
        assert_eq!(ipiv[2], 2);
        assert_eq!(jpiv[2], 2);
    }
}
