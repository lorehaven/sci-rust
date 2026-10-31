//! Unit tests for `lacpy`, with expected layouts taken from reference LAPACK
//! `SLACPY`/`ZLACPY`.

#[cfg(test)]
mod tests {
    // Exact comparisons: every value below is exactly representable.
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lacpy::{clacpy, dlacpy, slacpy};
    use lapack_rs::options::Uplo;

    /// `None` copies every entry.
    #[test]
    fn full_copies_everything() {
        let a = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0_f64], &[3, 3]);
        let mut b = FortranArray::new(&[0.0_f64; 9], &[3, 3]);
        dlacpy(None, 3, 3, &a, 3, &mut b, 3);
        assert_eq!(b.get_data(), a.get_data());
    }

    /// `Upper` copies the upper triangle *and* the diagonal; the strict lower
    /// triangle of `B` is left as it was.
    #[test]
    fn upper_copies_the_diagonal_and_leaves_strict_lower_alone() {
        let a = FortranArray::new(&[1.0_f32; 9], &[3, 3]);
        let mut b = FortranArray::new(&[-9.0_f32; 9], &[3, 3]);
        slacpy(Some(Uplo::Upper), 3, 3, &a, 3, &mut b, 3);
        for i in 1..=3 {
            for j in 1..=3 {
                // Upper triangle and diagonal copied (i <= j), rest untouched.
                let expected: f32 = if i <= j { 1.0 } else { -9.0 };
                assert_eq!(b[(i, j)], expected, "entry ({i},{j})");
            }
        }
    }

    /// `Lower` copies the lower triangle and the diagonal.
    #[test]
    fn lower_copies_the_diagonal_and_leaves_strict_upper_alone() {
        let a = FortranArray::new(&[1.0_f32; 9], &[3, 3]);
        let mut b = FortranArray::new(&[-9.0_f32; 9], &[3, 3]);
        slacpy(Some(Uplo::Lower), 3, 3, &a, 3, &mut b, 3);
        for i in 1..=3 {
            for j in 1..=3 {
                let expected: f32 = if i >= j { 1.0 } else { -9.0 };
                assert_eq!(b[(i, j)], expected, "entry ({i},{j})");
            }
        }
    }

    /// Copying between matrices with different leading dimensions preserves
    /// each destination's padding rows.
    #[test]
    fn respects_distinct_leading_dimensions() {
        // 2x2 logical source (lda=2) into a destination stored with ldb=3.
        let a = FortranArray::new(&[1.0, 2.0, 3.0, 4.0_f64], &[2, 2]);
        let mut b = FortranArray::new(&[8.0_f64; 6], &[3, 2]);
        dlacpy(None, 2, 2, &a, 2, &mut b, 3);
        assert_eq!(b[(1, 1)], 1.0);
        assert_eq!(b[(2, 1)], 2.0);
        assert_eq!(b[(1, 2)], 3.0);
        assert_eq!(b[(2, 2)], 4.0);
        // Padding row 3 of B is untouched.
        assert_eq!(b[(3, 1)], 8.0);
        assert_eq!(b[(3, 2)], 8.0);
    }

    /// A complex rectangular copy of the full matrix.
    #[test]
    fn complex_rectangular() {
        use num_core::complex::Complex;
        let data = [
            Complex::new(0.0_f32, 0.0),
            Complex::new(1.0, -1.0),
            Complex::new(2.0, -2.0),
            Complex::new(3.0, -3.0),
            Complex::new(4.0, -4.0),
            Complex::new(5.0, -5.0),
        ];
        let a = FortranArray::new(&data, &[2, 3]);
        let mut b = FortranArray::new(&[Complex::new(0.0_f32, 0.0); 6], &[2, 3]);
        clacpy(None, 2, 3, &a, 2, &mut b, 2);
        assert_eq!(b.get_data(), a.get_data());
    }
}
