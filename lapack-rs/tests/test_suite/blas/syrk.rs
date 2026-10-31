#[cfg(test)]
mod tests {
    use rstest::rstest;

    use crate::shared::convert::convert;
    use fortran_array::prelude::*;
    use lapack_rs::blas::herk::*;
    use lapack_rs::blas::syrk::*;
    use lapack_rs::options::{Trans, Uplo};
    use num_core::complex::Complex;

    type SyrkFn<N> = fn(
        Uplo,
        Trans,
        i32,
        i32,
        N,
        &FortranArray<N>,
        i32,
        N,
        &mut FortranArray<N>,
        i32,
    ) -> lapack_rs::error::Result<()>;

    fn scalar<N: Number + num_core::NumCast>(v: f64) -> N {
        num_core::cast(v).expect("cast")
    }

    /// `C := A*Aᵀ` with `A = [1,2]ᵀ` (2x1, k=1) gives `[[1,2],[2,4]]` (upper).
    #[rstest]
    #[case::f32(ssyrk)]
    #[case::f64(dsyrk)]
    #[case::c32(csyrk)]
    #[case::c64(zsyrk)]
    fn rank_one_from_column<N: Number + num_core::NumCast>(#[case] syrk_fn: SyrkFn<N>) {
        let a = convert(&FortranArray::new(&[1., 2.], &[2, 1]));
        let mut c = convert(&FortranArray::new(&[0.; 4], &[2, 2]));
        syrk_fn(
            Uplo::Upper,
            Trans::NoTranspose,
            2,
            1,
            scalar(1.0),
            &a,
            2,
            scalar(0.0),
            &mut c,
            2,
        )
        .unwrap();
        assert_eq!(c, convert(&FortranArray::new(&[1., 0., 2., 4.], &[2, 2])));
    }

    /// `herk` forces a real diagonal; `csyrk` does not. `A = [1+i, 2]ᵀ`:
    /// cherk diagonal `C(1,1) = 2`, csyrk `C(1,1) = 2i`.
    #[test]
    fn hermitian_diagonal_is_real() {
        let a = FortranArray::new(&[Complex::new(1., 1.), Complex::new(2., 0.)], &[2, 1]);
        let (zero, one) = (Complex::new(0.0_f32, 0.), Complex::new(1.0_f32, 0.));

        let mut ch = FortranArray::new(&[zero; 4], &[2, 2]);
        cherk(
            Uplo::Upper,
            Trans::NoTranspose,
            2,
            1,
            1.0,
            &a,
            2,
            0.0,
            &mut ch,
            2,
        )
        .unwrap();
        assert_eq!(
            ch,
            FortranArray::new(
                &[
                    Complex::new(2., 0.),
                    zero,
                    Complex::new(2., 2.),
                    Complex::new(4., 0.)
                ],
                &[2, 2]
            ),
            "cherk"
        );

        let mut cs = FortranArray::new(&[zero; 4], &[2, 2]);
        csyrk(
            Uplo::Upper,
            Trans::NoTranspose,
            2,
            1,
            one,
            &a,
            2,
            zero,
            &mut cs,
            2,
        )
        .unwrap();
        assert_eq!(
            cs,
            FortranArray::new(
                &[
                    Complex::new(0., 2.),
                    zero,
                    Complex::new(2., 2.),
                    Complex::new(4., 0.)
                ],
                &[2, 2]
            ),
            "csyrk"
        );
        assert_ne!(ch, cs);
    }

    #[test]
    fn complex_syrk_rejects_conjugate_transpose() {
        let a = FortranArray::new(&[Complex::new(0.0_f32, 0.); 4], &[2, 2]);
        let mut c = FortranArray::new(&[Complex::new(0.0_f32, 0.); 4], &[2, 2]);
        let e = csyrk(
            Uplo::Upper,
            Trans::ConjugateTranspose,
            2,
            1,
            Complex::new(1., 0.),
            &a,
            2,
            Complex::new(0., 0.),
            &mut c,
            2,
        );
        assert_eq!(e.unwrap_err().info(), -2);
    }

    #[test]
    fn herk_rejects_transpose() {
        let a = FortranArray::new(&[Complex::new(0.0_f32, 0.); 4], &[2, 2]);
        let mut c = FortranArray::new(&[Complex::new(0.0_f32, 0.); 4], &[2, 2]);
        let e = cherk(
            Uplo::Upper,
            Trans::Transpose,
            2,
            1,
            1.0,
            &a,
            2,
            0.0,
            &mut c,
            2,
        );
        assert_eq!(e.unwrap_err().info(), -2);
    }

    fn valid_call(n: i32, k: i32, lda: i32, ldc: i32) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let mut c = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        ssyrk(
            Uplo::Upper,
            Trans::NoTranspose,
            n,
            k,
            1.0,
            &a,
            lda,
            1.0,
            &mut c,
            ldc,
        )
    }

    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 2, 8, 8).unwrap_err().info(), -3);
    }
    #[test]
    fn negative_k_rejected() {
        assert_eq!(valid_call(3, -1, 8, 8).unwrap_err().info(), -4);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(8, 3, 4, 8).unwrap_err().info(), -7);
    }
    #[test]
    fn small_ldc_rejected() {
        assert_eq!(valid_call(8, 3, 8, 4).unwrap_err().info(), -10);
    }
}
