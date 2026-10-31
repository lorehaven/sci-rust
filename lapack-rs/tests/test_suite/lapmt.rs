//! Unit tests for `lapmt`, mirroring [`crate::lapmr`]'s own test style
//! (transposed: rows <-> columns).

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lapmt::{clapmt, dlapmt, slapmt, zlapmt};

    /// `X = [[1,2,3],[4,5,6]]` (2 rows, 3 columns), `K = [2,3,1]`. Forward:
    /// `X(*,2) -> X(*,1)`, `X(*,3) -> X(*,2)`, `X(*,1) -> X(*,3)`, giving
    /// `[[2,3,1],[5,6,4]]`. `K` must be restored to `[2,3,1]` afterward.
    #[test]
    fn forward_permutation() {
        let mut x = FortranArray::new(&[1.0, 4.0, 2.0, 5.0, 3.0, 6.0_f64], &[2, 3]);
        let mut k = FortranArray::new(&[2, 3, 1], &[3]);
        dlapmt(true, 2, 3, &mut x, 2, &mut k);

        assert_eq!(x.get_data(), &[2.0, 5.0, 3.0, 6.0, 1.0, 4.0]);
        assert_eq!((k[1], k[2], k[3]), (2, 3, 1));
    }

    /// Backward permutation undoes the forward one: `X(*,J) -> X(*,K(J))`,
    /// so running it on the forward result with the same `K` recovers the
    /// original matrix.
    #[test]
    fn backward_permutation_undoes_forward() {
        let original = [1.0, 4.0, 2.0, 5.0, 3.0, 6.0_f64];
        let mut x = FortranArray::new(&original, &[2, 3]);
        let mut k = FortranArray::new(&[2, 3, 1], &[3]);
        dlapmt(true, 2, 3, &mut x, 2, &mut k);
        dlapmt(false, 2, 3, &mut x, 2, &mut k);

        assert_eq!(x.get_data(), &original);
        assert_eq!((k[1], k[2], k[3]), (2, 3, 1));
    }

    /// `n <= 1` is a no-op.
    #[test]
    fn single_column_is_a_no_op() {
        let mut x = FortranArray::new(&[7.0, 8.0_f64], &[2, 1]);
        let mut k = FortranArray::new(&[1], &[1]);
        dlapmt(true, 2, 1, &mut x, 2, &mut k);
        assert_eq!(x.get_data(), &[7.0, 8.0]);
    }

    /// `slapmt`/`clapmt`/`zlapmt` are `dlapmt`'s single- and
    /// complex-precision counterparts.
    #[test]
    fn other_precisions_match_the_shape() {
        let mut xs = FortranArray::new(&[1.0_f32, 4.0, 2.0, 5.0], &[2, 2]);
        let mut ks = FortranArray::new(&[2, 1], &[2]);
        slapmt(true, 2, 2, &mut xs, 2, &mut ks);
        assert_eq!(xs.get_data(), &[2.0, 5.0, 1.0, 4.0]);

        let mut xc = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f32, 0.0),
                num_core::complex::Complex::new(4.0, 0.0),
                num_core::complex::Complex::new(2.0, 0.0),
                num_core::complex::Complex::new(5.0, 0.0),
            ],
            &[2, 2],
        );
        let mut kc = FortranArray::new(&[2, 1], &[2]);
        clapmt(true, 2, 2, &mut xc, 2, &mut kc);
        assert_eq!(xc.get_data()[0], num_core::complex::Complex::new(2.0, 0.0));

        let mut xz = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f64, 0.0),
                num_core::complex::Complex::new(4.0, 0.0),
                num_core::complex::Complex::new(2.0, 0.0),
                num_core::complex::Complex::new(5.0, 0.0),
            ],
            &[2, 2],
        );
        let mut kz = FortranArray::new(&[2, 1], &[2]);
        zlapmt(true, 2, 2, &mut xz, 2, &mut kz);
        assert_eq!(xz.get_data()[0], num_core::complex::Complex::new(2.0, 0.0));
    }
}
