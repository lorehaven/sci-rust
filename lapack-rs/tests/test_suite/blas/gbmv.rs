#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::blas::gbmv::*;
    use lapack_rs::options::Trans;

    /// A tridiagonal 3x3 (kl=ku=1) `[[2,1,0],[3,2,1],[0,3,2]]` times `x=[1,1,1]`.
    /// Band storage rows: ku+1+i-j. y = A*x = [3, 6, 5].
    #[test]
    fn banded_product() {
        // column-major band, lda = kl+ku+1 = 3. Column j stores rows [j-ku..j+kl].
        // a(row=ku+1+i-j, j). Superdiag row1, diag row2, subdiag row3.
        let a = FortranArray::new(
            &[
                0., 2., 3., // col1: (-, a11=2, a21=3)
                1., 2., 3., // col2: (a12=1, a22=2, a32=3)
                1., 2., 0., // col3: (a23=1, a33=2, -)
            ],
            &[3, 3],
        );
        let x = FortranArray::new(&[1., 1., 1.], &[3]);
        let mut y = FortranArray::new(&[0., 0., 0.], &[3]);
        dgbmv(
            Trans::NoTranspose,
            3,
            3,
            1,
            1,
            1.0,
            &a,
            3,
            &x,
            1,
            0.0,
            &mut y,
            1,
        )
        .unwrap();
        assert_eq!(y, FortranArray::new(&[3., 6., 5.], &[3]));
    }

    fn valid_call(
        m: i32,
        n: i32,
        kl: i32,
        ku: i32,
        lda: i32,
        incx: i32,
        incy: i32,
    ) -> lapack_rs::error::Result<()> {
        let a = FortranArray::new(&[0.0_f32; 64], &[8, 8]);
        let x = FortranArray::new(&[0.0_f32; 32], &[32]);
        let mut y = FortranArray::new(&[0.0_f32; 32], &[32]);
        sgbmv(
            Trans::NoTranspose,
            m,
            n,
            kl,
            ku,
            1.0,
            &a,
            lda,
            &x,
            incx,
            1.0,
            &mut y,
            incy,
        )
    }
    #[test]
    fn negative_m_rejected() {
        assert_eq!(valid_call(-1, 3, 1, 1, 8, 1, 1).unwrap_err().info(), -2);
    }
    #[test]
    fn negative_n_rejected() {
        assert_eq!(valid_call(3, -1, 1, 1, 8, 1, 1).unwrap_err().info(), -3);
    }
    #[test]
    fn negative_kl_rejected() {
        assert_eq!(valid_call(3, 3, -1, 1, 8, 1, 1).unwrap_err().info(), -4);
    }
    #[test]
    fn negative_ku_rejected() {
        assert_eq!(valid_call(3, 3, 1, -1, 8, 1, 1).unwrap_err().info(), -5);
    }
    #[test]
    fn small_lda_rejected() {
        assert_eq!(valid_call(3, 3, 2, 2, 4, 1, 1).unwrap_err().info(), -8);
    }
    #[test]
    fn zero_incx_rejected() {
        assert_eq!(valid_call(3, 3, 1, 1, 8, 0, 1).unwrap_err().info(), -10);
    }
    #[test]
    fn zero_incy_rejected() {
        assert_eq!(valid_call(3, 3, 1, 1, 8, 1, 0).unwrap_err().info(), -13);
    }
}
