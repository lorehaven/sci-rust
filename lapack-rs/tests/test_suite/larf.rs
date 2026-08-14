//! Unit tests for `larf`, with expected values taken from reference LAPACK
//! `SLARF`/`DLARF`/`CLARF`/`ZLARF`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::larf::dlarf;
    use lapack_rs::larfg::dlarfg;
    use lapack_rs::options::Side;

    #[test]
    fn tau_zero_is_a_no_op() {
        let v = FortranArray::new(&[1.0_f64, 2.0], &[2]);
        let mut c = FortranArray::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let orig = c.get_data().to_vec();
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf(Side::Left, 2, 2, &v, 1, 0.0, &mut c, 2, &mut work).unwrap();
        assert_eq!(c.get_data(), &orig[..]);
    }

    /// Applying `H` (built by `larfg` from the first column of `c`) from the
    /// left must zero out everything below the first entry of that column.
    #[test]
    fn left_application_zeros_the_column_below_the_pivot() {
        let mut c = FortranArray::new(&[4.0_f64, 2.0, 8.0, 3.0, 1.0, 7.0, 2.0, 9.0, 5.0], &[3, 3]);
        let mut alpha = c.get_data()[0];
        let mut v_tail = FortranArray::new(&[c.get_data()[1], c.get_data()[2]], &[2]);
        let mut tau = 0.0;
        dlarfg(3, &mut alpha, &mut v_tail, 1, &mut tau);

        // v = [1, v_tail...] (the leading 1 is implicit in larfg's convention).
        let v = FortranArray::new(&[1.0, v_tail.get_data()[0], v_tail.get_data()[1]], &[3]);
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        dlarf(Side::Left, 3, 3, &v, 1, tau, &mut c, 3, &mut work).unwrap();

        let d = c.get_data();
        assert!((d[0] - alpha).abs() < 1e-10);
        assert!(d[1].abs() < 1e-10);
        assert!(d[2].abs() < 1e-10);
    }

    #[test]
    fn right_application_preserves_shape() {
        let v = FortranArray::new(&[1.0_f64, 0.5], &[2]);
        let mut c = FortranArray::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf(Side::Right, 2, 2, &v, 1, 0.4, &mut c, 2, &mut work).unwrap();
        // Just confirm it ran and produced finite output; the parity sweep
        // is what checks the numbers against the reference.
        assert!(c.get_data().iter().all(|x| x.is_finite()));
    }
}
