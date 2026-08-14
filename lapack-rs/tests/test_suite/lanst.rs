//! Unit tests for `lanst`, with expected values taken from reference LAPACK
//! `SLANST`/`DLANST`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lanst::dlanst;
    use lapack_rs::options::Norm;

    /// Tridiagonal matrix with diagonal `[1, -5, 3]` and off-diagonal `[2, 4]`:
    /// ```text
    /// [ 1  2  0]
    /// [ 2 -5  4]
    /// [ 0  4  3]
    /// ```
    fn d() -> FortranArray<f64> {
        FortranArray::new(&[1.0, -5.0, 3.0], &[3])
    }
    fn e() -> FortranArray<f64> {
        FortranArray::new(&[2.0, 4.0], &[2])
    }

    #[test]
    fn max_norm() {
        assert_eq!(dlanst(Norm::Max, 3, &d(), &e()), 5.0);
    }

    #[test]
    fn one_norm_is_max_column_sum() {
        // Columns: |1|+|2|=3, |2|+|-5|+|4|=11, |4|+|3|=7 -> 11.
        assert_eq!(dlanst(Norm::One, 3, &d(), &e()), 11.0);
    }

    #[test]
    fn inf_norm_equals_one_norm_for_symmetric_matrix() {
        assert_eq!(
            dlanst(Norm::Inf, 3, &d(), &e()),
            dlanst(Norm::One, 3, &d(), &e())
        );
    }

    #[test]
    fn frobenius_norm() {
        // sqrt(1 + 25 + 9 + 2*(4 + 16)) = sqrt(75).
        let v = dlanst(Norm::Frobenius, 3, &d(), &e());
        assert!((v - 75.0_f64.sqrt()).abs() < 1e-12);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlanst(norm, 0, &empty, &empty), 0.0);
        }
    }

    #[test]
    fn n_one_uses_only_the_diagonal() {
        let d1 = FortranArray::new(&[7.0_f64], &[1]);
        let e0 = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlanst(norm, 1, &d1, &e0), 7.0);
        }
    }

    #[test]
    fn nan_propagates() {
        let dn = FortranArray::new(&[1.0_f64, f64::NAN, 3.0], &[3]);
        assert!(dlanst(Norm::Max, 3, &dn, &e()).is_nan());
        assert!(dlanst(Norm::One, 3, &dn, &e()).is_nan());
    }
}
