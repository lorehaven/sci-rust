//! Unit tests for `laset`, with expected layouts taken from reference LAPACK
//! `SLASET`/`ZLASET`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::laset::{claset, dlaset, slaset};
    use lapack_rs::options::Uplo;

    /// `None` fills every entry with `alpha`, then overwrites the diagonal with
    /// `beta`.
    #[test]
    fn full_sets_off_diagonal_and_diagonal() {
        let mut a = FortranArray::new(&[0.0_f64; 9], &[3, 3]);
        dlaset(None, 3, 3, 9.0, 5.0, &mut a, 3);
        for i in 1..=3 {
            for j in 1..=3 {
                let expected = if i == j { 5.0 } else { 9.0 };
                assert_eq!(a[(i, j)], expected, "entry ({i},{j})");
            }
        }
    }

    /// `Upper` touches only the strictly upper triangle; the strict lower
    /// triangle keeps its original contents.
    #[test]
    fn upper_leaves_the_strict_lower_triangle_alone() {
        let mut a = FortranArray::new(&[-1.0_f32; 9], &[3, 3]);
        slaset(Some(Uplo::Upper), 3, 3, 9.0, 5.0, &mut a, 3);
        for i in 1..=3 {
            for j in 1..=3 {
                let expected: f32 = match i.cmp(&j) {
                    core::cmp::Ordering::Less => 9.0,     // strictly upper
                    core::cmp::Ordering::Equal => 5.0,    // diagonal
                    core::cmp::Ordering::Greater => -1.0, // untouched
                };
                assert_eq!(a[(i, j)], expected, "entry ({i},{j})");
            }
        }
    }

    /// `Lower` touches only the strictly lower triangle.
    #[test]
    fn lower_leaves_the_strict_upper_triangle_alone() {
        let mut a = FortranArray::new(&[-1.0_f32; 9], &[3, 3]);
        slaset(Some(Uplo::Lower), 3, 3, 9.0, 5.0, &mut a, 3);
        for i in 1..=3 {
            for j in 1..=3 {
                let expected: f32 = match i.cmp(&j) {
                    core::cmp::Ordering::Greater => 9.0,
                    core::cmp::Ordering::Equal => 5.0,
                    core::cmp::Ordering::Less => -1.0,
                };
                assert_eq!(a[(i, j)], expected, "entry ({i},{j})");
            }
        }
    }

    /// With `lda > m`, the padding rows below row `m` are never written.
    #[test]
    fn padding_rows_are_untouched() {
        // 2x2 logical matrix stored with leading dimension 3.
        let mut a = FortranArray::new(&[7.0_f64; 6], &[3, 2]);
        dlaset(None, 2, 2, 1.0, 2.0, &mut a, 3);
        // Row 3 (the padding) of both columns stays 7.0.
        assert_eq!(a[(3, 1)], 7.0);
        assert_eq!(a[(3, 2)], 7.0);
        // The logical 2x2 is set.
        assert_eq!(a[(1, 1)], 2.0);
        assert_eq!(a[(2, 1)], 1.0);
        assert_eq!(a[(1, 2)], 1.0);
        assert_eq!(a[(2, 2)], 2.0);
    }

    /// A non-square matrix: the diagonal runs only to `min(m, n)`.
    #[test]
    fn complex_rectangular() {
        use num_core::complex::Complex;
        let alpha = Complex::new(1.0_f32, -1.0);
        let beta = Complex::new(2.0_f32, 3.0);
        // 2 rows, 3 columns, full.
        let mut a = FortranArray::new(&[Complex::new(0.0_f32, 0.0); 6], &[2, 3]);
        claset(None, 2, 3, alpha, beta, &mut a, 2);
        assert_eq!(a[(1, 1)], beta);
        assert_eq!(a[(2, 2)], beta);
        // Column 3 has no diagonal entry within 2 rows.
        assert_eq!(a[(1, 3)], alpha);
        assert_eq!(a[(2, 3)], alpha);
        assert_eq!(a[(2, 1)], alpha);
    }
}
