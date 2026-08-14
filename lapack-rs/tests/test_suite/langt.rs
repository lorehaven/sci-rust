//! Unit tests for `langt`, with expected values taken from reference LAPACK
//! `SLANGT`/`DLANGT`/`CLANGT`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::langt::dlangt;
    use lapack_rs::options::Norm;

    /// General tridiagonal 3x3, asymmetric sub/super diagonals:
    /// ```text
    /// [ 1  5  0]
    /// [ 2 -5  6]
    /// [ 0  4  3]
    /// ```
    fn dl() -> FortranArray<f64> {
        FortranArray::new(&[2.0, 4.0], &[2])
    }
    fn d() -> FortranArray<f64> {
        FortranArray::new(&[1.0, -5.0, 3.0], &[3])
    }
    fn du() -> FortranArray<f64> {
        FortranArray::new(&[5.0, 6.0], &[2])
    }

    #[test]
    fn max_norm() {
        assert_eq!(dlangt(Norm::Max, 3, &dl(), &d(), &du()), 6.0);
    }

    #[test]
    fn one_norm_is_max_column_sum() {
        // Columns: |1|+|2|=3, |5|+|-5|+|4|=14, |6|+|3|=9 -> 14.
        assert_eq!(dlangt(Norm::One, 3, &dl(), &d(), &du()), 14.0);
    }

    #[test]
    fn inf_norm_is_max_row_sum_and_differs_from_one_norm() {
        // Rows: |1|+|5|=6, |2|+|-5|+|6|=13, |4|+|3|=7 -> 13.
        assert_eq!(dlangt(Norm::Inf, 3, &dl(), &d(), &du()), 13.0);
        assert_ne!(
            dlangt(Norm::Inf, 3, &dl(), &d(), &du()),
            dlangt(Norm::One, 3, &dl(), &d(), &du())
        );
    }

    #[test]
    fn frobenius_norm_is_not_doubled() {
        let v = dlangt(Norm::Frobenius, 3, &dl(), &d(), &du());
        // sqrt(1+25+9 + 4+16 + 25+36) = sqrt(116).
        assert!((v - 116.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlangt(norm, 0, &empty, &empty, &empty), 0.0);
        }
    }

    #[test]
    fn n_one_uses_only_the_diagonal() {
        let d1 = FortranArray::new(&[7.0_f64], &[1]);
        let e0 = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlangt(norm, 1, &e0, &d1, &e0), 7.0);
        }
    }
}
