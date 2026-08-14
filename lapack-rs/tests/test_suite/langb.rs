//! Unit tests for `langb`, with expected values taken from reference LAPACK
//! `SLANGB`/`DLANGB`/`CLANGB`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::langb::dlangb;
    use lapack_rs::options::Norm;

    /// General band, n=3, kl=1, ku=1 (ldab=3), representing:
    /// ```text
    /// [ 1  2  0]
    /// [ 3  4  5]
    /// [ 0  6  7]
    /// ```
    /// AB row 0 = superdiag `[pad,2,5]`, row 1 = diag `[1,4,7]`,
    /// row 2 = subdiag `[3,6,pad]`.
    fn ab() -> FortranArray<f64> {
        FortranArray::new(
            &[0.0, 1.0, 3.0, 2.0, 4.0, 6.0, 5.0, 7.0, 0.0],
            &[3, 3],
        )
    }

    #[test]
    fn max_norm() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        assert_eq!(dlangb(Norm::Max, 3, 1, 1, &ab(), 3, &mut work), 7.0);
    }

    #[test]
    fn one_norm_is_max_column_sum() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        // Columns: 1+3=4, 2+4+6=12, 5+7=12 -> 12.
        assert_eq!(dlangb(Norm::One, 3, 1, 1, &ab(), 3, &mut work), 12.0);
    }

    #[test]
    fn inf_norm_is_max_row_sum() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        // Rows: 1+2=3, 3+4+5=12, 6+7=13 -> 13.
        assert_eq!(dlangb(Norm::Inf, 3, 1, 1, &ab(), 3, &mut work), 13.0);
    }

    #[test]
    fn frobenius_norm() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        let v = dlangb(Norm::Frobenius, 3, 1, 1, &ab(), 3, &mut work);
        // sqrt(1+4+9+16+25+36+49) = sqrt(140).
        assert!((v - 140.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn kl_zero_is_upper_triangular_band() {
        // ku=1, kl=0: only diag and superdiag.
        let ab = FortranArray::new(&[0.0, 1.0, 2.0, 4.0], &[2, 2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        assert_eq!(dlangb(Norm::One, 2, 0, 1, &ab, 2, &mut work), 6.0);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[0.0_f64; 1], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlangb(norm, 0, 0, 0, &empty, 1, &mut work), 0.0);
        }
    }
}
