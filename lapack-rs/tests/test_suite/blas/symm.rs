#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::symm::*;
    use lapack_rs::options::{Side, Uplo};
    use num_core::complex::Complex;

    type SymmFn<N> = fn(
        Side,
        Uplo,
        i32,
        i32,
        N,
        &FortranArray<N>,
        i32,
        &FortranArray<N>,
        i32,
        N,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    fn scalar<N: Number + num_core::NumCast>(v: f64) -> N {
        num_core::cast(v).expect("cast")
    }

    /// Left product with symmetric `[[1,2],[2,3]]` (upper) and `B = [1,1]ᵀ`:
    /// `C = A*B = [3, 5]ᵀ`.
    #[rstest]
    #[case::f32(ssymm)]
    #[case::f64(dsymm)]
    #[case::c32(csymm)]
    #[case::c64(zsymm)]
    fn left_symmetric_product<N: Number + num_core::NumCast>(#[case] symm_fn: SymmFn<N>) {
        let a = convert(&FortranArray::new(&[1., 0., 2., 3.], &[2, 2]));
        let b = convert(&FortranArray::new(&[1., 1.], &[2, 1]));
        let mut c = convert(&FortranArray::new(&[0., 0.], &[2, 1]));
        symm_fn(
            Side::Left,
            Uplo::Upper,
            2,
            1,
            scalar(1.0),
            &a,
            2,
            &b,
            2,
            scalar(0.0),
            &mut c,
            2,
        )
        .unwrap();
        assert_eq!(c, convert(&FortranArray::new(&[3., 5.], &[2, 1])));
    }

    /// Hermitian `[[3, 2+i],[2-i, 5]]` vs the same read as symmetric, `B=[1,1]ᵀ`.
    /// hemm gives `[5+i, 7-i]`, csymm gives `[5+i, 7+i]`.
    #[test]
    fn hermitian_differs_from_symmetric() {
        let a = FortranArray::new(
            &[
                Complex::new(3., 0.),
                Complex::new(0., 0.),
                Complex::new(2., 1.),
                Complex::new(5., 0.),
            ],
            &[2, 2],
        );
        let b = FortranArray::new(&[Complex::new(1., 0.), Complex::new(1., 0.)], &[2, 1]);
        let (one, zero) = (Complex::new(1.0_f32, 0.), Complex::new(0.0_f32, 0.));

        let mut ch = FortranArray::new(&[zero; 2], &[2, 1]);
        chemm(
            Side::Left,
            Uplo::Upper,
            2,
            1,
            one,
            &a,
            2,
            &b,
            2,
            zero,
            &mut ch,
            2,
        )
        .unwrap();
        assert_eq!(
            ch,
            FortranArray::new(&[Complex::new(5., 1.), Complex::new(7., -1.)], &[2, 1]),
            "hemm"
        );

        let mut cs = FortranArray::new(&[zero; 2], &[2, 1]);
        csymm(
            Side::Left,
            Uplo::Upper,
            2,
            1,
            one,
            &a,
            2,
            &b,
            2,
            zero,
            &mut cs,
            2,
        )
        .unwrap();
        assert_eq!(
            cs,
            FortranArray::new(&[Complex::new(5., 1.), Complex::new(7., 1.)], &[2, 1]),
            "symm"
        );
        assert_ne!(ch, cs);
    }

    fn valid_call(m: i32, n: i32, lda: i32, ldb: i32, ldc: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let b = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let mut c = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        ssymm(
            Side::Left,
            Uplo::Upper,
            m,
            n,
            1.0,
            &a,
            lda,
            &b,
            ldb,
            1.0,
            &mut c,
            ldc,
        )
    }

    #[test]
    fn negative_m_rejected() {
        assert_eq!(valid_call(-1, 3, 8, 8, 8).unwrap_err().info(), -3);
    }
    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(3, -1, 8, 8, 8).unwrap_err().info(), -4);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(4, 3, 3, 8, 8).unwrap_err().info(), -7);
    }
    #[test]
    fn small_ldb_rejected() {
        assert_eq!(valid_call(4, 3, 8, 3, 8).unwrap_err().info(), -9);
    }
    #[test]
    fn small_ldc_rejected() {
        assert_eq!(valid_call(4, 3, 8, 8, 3).unwrap_err().info(), -12);
    }
}
