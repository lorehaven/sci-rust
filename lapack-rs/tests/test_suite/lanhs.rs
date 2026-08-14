//! Unit tests for `lanhs`, with expected values taken from reference LAPACK
//! `SLANHS`/`DLANHS`/`CLANHS`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::lanhs::dlanhs;
    use lapack_rs::options::Norm;

    /// Upper Hessenberg 3x3:
    /// ```text
    /// [ 1  2  3]
    /// [ 4  5  6]
    /// [ 0  7  8]
    /// ```
    /// (the (3,1) entry below the first subdiagonal is never read, even
    /// though it's stored as nonzero here, to confirm the band restriction.)
    fn a() -> FortranArray<f64> {
        FortranArray::new(&[1.0, 4.0, 99.0, 2.0, 5.0, 7.0, 3.0, 6.0, 8.0], &[3, 3])
    }

    #[test]
    fn max_norm_ignores_below_the_subdiagonal() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        assert_eq!(dlanhs(Norm::Max, 3, &a(), 3, &mut work), 8.0);
    }

    #[test]
    fn one_norm_is_max_column_sum_over_the_band() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        // Columns: 1+4=5, 2+5+7=14, 3+6+8=17 -> 17.
        assert_eq!(dlanhs(Norm::One, 3, &a(), 3, &mut work), 17.0);
    }

    #[test]
    fn inf_norm_is_max_row_sum_over_the_band() {
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        // Rows: 1+2+3=6, 4+5+6=15, 7+8=15 -> 15.
        assert_eq!(dlanhs(Norm::Inf, 3, &a(), 3, &mut work), 15.0);
    }

    #[test]
    fn n_zero_is_zero() {
        let empty = FortranArray::new(&[0.0_f64; 1], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        for norm in [Norm::Max, Norm::One, Norm::Inf, Norm::Frobenius] {
            assert_eq!(dlanhs(norm, 0, &empty, 1, &mut work), 0.0);
        }
    }
}
