//! Unit tests for `csrscl`/`zdrscl`, with expected values taken from
//! reference LAPACK `CSRSCL`/`ZDRSCL`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::csrscl::zdrscl;
    use num_core::complex::Complex;

    #[test]
    fn scales_by_the_reciprocal() {
        let mut x = FortranArray::new(&[Complex::new(6.0_f64, 4.0), Complex::new(2.0, -2.0)], &[2]);
        zdrscl(2, 2.0, &mut x, 1);
        let d = x.get_data();
        assert!((d[0] - Complex::new(3.0, 2.0)).norm() < 1e-12);
        assert!((d[1] - Complex::new(1.0, -1.0)).norm() < 1e-12);
    }

    #[test]
    fn n_zero_is_a_no_op() {
        let mut x = FortranArray::new(&[Complex::new(1.0_f64, 2.0)], &[1]);
        zdrscl(0, 5.0, &mut x, 1);
        assert_eq!(x.get_data()[0], Complex::new(1.0, 2.0));
    }

    /// An infinite scalar takes a direct `*scal` fast path that scales by
    /// `sa` itself, **not** `1/sa` — matching the reference exactly (rather
    /// than looping forever trying to rescale by an already-infinite
    /// denominator through the ordinary safe-scale loop below).
    #[test]
    fn infinite_scalar_scales_by_itself_not_its_reciprocal() {
        let mut x = FortranArray::new(&[Complex::new(1.0_f64, 1.0)], &[1]);
        zdrscl(1, f64::INFINITY, &mut x, 1);
        let d = x.get_data()[0];
        assert!(d.re.is_infinite() && d.im.is_infinite());
    }

    #[test]
    fn respects_stride() {
        let mut x = FortranArray::new(
            &[
                Complex::new(4.0_f64, 0.0),
                Complex::new(99.0, 0.0),
                Complex::new(8.0, 0.0),
            ],
            &[3],
        );
        zdrscl(2, 2.0, &mut x, 2);
        let d = x.get_data();
        assert_eq!(d[0], Complex::new(2.0, 0.0));
        assert_eq!(d[1], Complex::new(99.0, 0.0));
        assert_eq!(d[2], Complex::new(4.0, 0.0));
    }
}
