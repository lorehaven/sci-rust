//! Unit tests for `lacp2`.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lacp2::zlacp2;
    use lapack_rs::options::Uplo;
    use num_core::complex::Complex;

    /// `A = [[1,2],[3,4]]`. Full copy: `B` matches `A` exactly, imaginary
    /// part zero throughout.
    #[test]
    fn full_copy() {
        let a = FortranArray::new(&[1.0, 3.0, 2.0, 4.0_f64], &[2, 2]);
        let mut b = FortranArray::new(&[Complex::new(0.0_f64, 0.0); 4], &[2, 2]);
        zlacp2(None, 2, 2, &a, 2, &mut b, 2);
        assert_eq!(b[(1, 1)], Complex::new(1.0, 0.0));
        assert_eq!(b[(2, 1)], Complex::new(3.0, 0.0));
        assert_eq!(b[(1, 2)], Complex::new(2.0, 0.0));
        assert_eq!(b[(2, 2)], Complex::new(4.0, 0.0));
    }

    /// Upper-triangle copy leaves `B(2,1)` untouched (still its sentinel).
    #[test]
    fn upper_triangle_only() {
        let a = FortranArray::new(&[1.0, 3.0, 2.0, 4.0_f64], &[2, 2]);
        let sentinel = Complex::new(9.0_f64, 9.0);
        let mut b = FortranArray::new(&[sentinel; 4], &[2, 2]);
        zlacp2(Some(Uplo::Upper), 2, 2, &a, 2, &mut b, 2);
        assert_eq!(b[(1, 1)], Complex::new(1.0, 0.0));
        assert_eq!(b[(1, 2)], Complex::new(2.0, 0.0));
        assert_eq!(b[(2, 2)], Complex::new(4.0, 0.0));
        assert_eq!(b[(2, 1)], sentinel, "below the diagonal is untouched");
    }

    /// Lower-triangle copy leaves `B(1,2)` untouched.
    #[test]
    fn lower_triangle_only() {
        let a = FortranArray::new(&[1.0, 3.0, 2.0, 4.0_f64], &[2, 2]);
        let sentinel = Complex::new(9.0_f64, 9.0);
        let mut b = FortranArray::new(&[sentinel; 4], &[2, 2]);
        zlacp2(Some(Uplo::Lower), 2, 2, &a, 2, &mut b, 2);
        assert_eq!(b[(1, 1)], Complex::new(1.0, 0.0));
        assert_eq!(b[(2, 1)], Complex::new(3.0, 0.0));
        assert_eq!(b[(2, 2)], Complex::new(4.0, 0.0));
        assert_eq!(b[(1, 2)], sentinel, "above the diagonal is untouched");
    }
}
