//! Unit tests for `ilalr`, with expected indices taken from reference LAPACK
//! `ILADLR`/`ILAZLR`.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::ilalr::{iladlr, ilazlr};
    use num_core::complex::Complex;

    /// A fully dense matrix has its last row non-zero, so the answer is `m`.
    #[test]
    fn dense_matrix_returns_m() {
        let a = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0_f64], &[2, 3]);
        assert_eq!(iladlr(2, 3, &a, 2), 2);
    }

    /// Trailing all-zero rows are skipped; the largest row index holding a
    /// non-zero across any column wins.
    #[test]
    fn trailing_zero_rows_are_skipped() {
        // 4x2 stored column-major: rows 3 and 4 entirely zero.
        // Column 1: [1, 2, 0, 0], column 2: [3, 4, 0, 0].
        let a = FortranArray::new(&[1.0, 2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0_f64], &[4, 2]);
        assert_eq!(iladlr(4, 2, &a, 4), 2);
    }

    /// The result is the max over columns: different columns may bottom out at
    /// different rows, and the deepest one wins.
    #[test]
    fn takes_the_deepest_row_across_columns() {
        // 4x2: column 1 last non-zero at row 1, column 2 last non-zero at row 3.
        // Column 1: [5, 0, 0, 0], column 2: [0, 0, 9, 0].
        let a = FortranArray::new(&[5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 9.0, 0.0_f64], &[4, 2]);
        assert_eq!(iladlr(4, 2, &a, 4), 3);
    }

    /// An all-zero matrix has no non-zero row: the result is 0.
    #[test]
    fn all_zero_returns_zero() {
        let a = FortranArray::new(&[Complex::new(0.0_f64, 0.0); 6], &[3, 2]);
        assert_eq!(ilazlr(3, 2, &a, 3), 0);
    }

    /// A zero-row matrix (`m == 0`) returns 0 without reading anything.
    #[test]
    fn zero_rows_returns_zero() {
        let a = FortranArray::new(&[1.0_f64], &[1, 3]);
        assert_eq!(iladlr(0, 3, &a, 1), 0);
    }
}
