#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::tpmv::*;
    use lapack_rs::blas::tpsv::*;
    use lapack_rs::options::{Diag, Trans, Uplo};

    /// `tpmv` inverts `tpsv`: solving then multiplying recovers the input.
    #[test]
    fn multiply_inverts_solve() {
        let ap = FortranArray::new(&[1., 2., 4., 3., 5., 6.], &[6]);
        let x0 = FortranArray::new(&[7., 8., 9.], &[3]);
        let mut x = x0.clone();
        dtpsv(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            3,
            &ap,
            &mut x,
            1,
        )
        .unwrap();
        dtpmv(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            3,
            &ap,
            &mut x,
            1,
        )
        .unwrap();
        assert!(
            x.get_data()
                .iter()
                .zip(x0.get_data())
                .all(|(a, b)| (a - b).abs() < 1e-12)
        );
    }

    fn valid_call(n: i32, incx: i32) -> lapack_rs::error::Result<()> {
        let ap = FortranArray::new(&[1.0_f32; 64], &[64]);
        let mut x = FortranArray::new(&[0.0_f32; 32], &[32]);
        stpmv(
            Uplo::Upper,
            Trans::NoTranspose,
            Diag::NonUnit,
            n,
            &ap,
            &mut x,
            incx,
        )
    }
    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(-1, 1).unwrap_err().info(), -4);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(4, 0).unwrap_err().info(), -7);
    }
}
