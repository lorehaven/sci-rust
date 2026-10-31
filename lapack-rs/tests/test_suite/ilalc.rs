//! Unit tests for `ilalc`, with expected indices taken from reference LAPACK
//! `ILADLC`/`ILAZLC`.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::ilalc::{iladlc, ilazlc};
    use num_core::complex::Complex;

    /// A fully dense matrix has its last column non-zero, so the answer is `n`.
    #[test]
    fn dense_matrix_returns_n() {
        let a = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0_f64], &[2, 3]);
        assert_eq!(iladlc(2, 3, &a, 2), 3);
    }

    /// Trailing all-zero columns are skipped; the last column with any non-zero
    /// entry wins.
    #[test]
    fn trailing_zero_columns_are_skipped() {
        // 2x4: columns 3 and 4 are entirely zero.
        let a = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0_f64], &[2, 4]);
        assert_eq!(iladlc(2, 4, &a, 2), 2);
    }

    /// A single non-zero deep in an otherwise zero column still marks that
    /// column as the last non-zero one.
    #[test]
    fn a_single_nonzero_marks_its_column() {
        // 3x3, only entry (3, 2) is non-zero. Column-major index of (i=3, j=2)
        // is (3-1) + (2-1)*3 = 5.
        let mut data = [0.0_f64; 9];
        data[5] = 7.0;
        let a = FortranArray::new(&data, &[3, 3]);
        assert_eq!(iladlc(3, 3, &a, 3), 2);
    }

    /// An all-zero matrix has no non-zero column: the result is 0.
    #[test]
    fn all_zero_returns_zero() {
        let a = FortranArray::new(&[Complex::new(0.0_f64, 0.0); 6], &[2, 3]);
        assert_eq!(ilazlc(2, 3, &a, 2), 0);
    }

    /// A zero-column matrix (`n == 0`) returns 0 without reading anything.
    #[test]
    fn zero_columns_returns_zero() {
        let a = FortranArray::new(&[1.0_f64], &[1, 1]);
        assert_eq!(iladlc(3, 0, &a, 3), 0);
    }

    /// A complex imaginary-only entry still counts as non-zero.
    #[test]
    fn complex_imaginary_entry_counts() {
        let a = FortranArray::new(
            &[
                Complex::new(0.0_f64, 0.0),
                Complex::new(0.0, 1.0),
                Complex::new(0.0, 0.0),
                Complex::new(0.0, 0.0),
            ],
            &[2, 2],
        );
        // Column 1 has a non-zero imaginary part; column 2 is all zero.
        assert_eq!(ilazlc(2, 2, &a, 2), 1);
    }
}
