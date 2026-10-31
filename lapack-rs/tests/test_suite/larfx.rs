//! Unit tests for `larfx`. The `k = 1` and `2 <= k <= 10` branches are
//! checked with values traced by hand against the reference's own
//! formulas; the `k > 10` fallback (delegating to [`lapack_rs::larf`]) and
//! the general `2 <= k <= 10` loop are both checked against `larfg`'s
//! defining zeroing property, at several orders spanning both branches.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::larfg::dlarfg;
    use lapack_rs::larfx::{dlarfx, zlarfx};
    use lapack_rs::options::Side;
    use num_core::complex::Complex;

    #[test]
    fn tau_zero_is_a_no_op() {
        let v = FortranArray::new(&[1.0_f64, 2.0], &[2]);
        let mut c = FortranArray::new(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
        let orig = c.get_data().to_vec();
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarfx(Side::Left, 2, 2, &v, 0.0, &mut c, 2, &mut work);
        assert_eq!(c.get_data(), &orig[..]);
    }

    /// `k = 1`: `H` is the scalar `1 - tau*v(1)^2 = 1 - 0.5*4 = -1`, so the
    /// single row of `C` is just negated.
    #[test]
    fn order_one_left_hand_computed() {
        let v = FortranArray::new(&[2.0_f64], &[1]);
        let mut c = FortranArray::new(&[3.0_f64, 5.0], &[1, 2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarfx(Side::Left, 1, 2, &v, 0.5, &mut c, 1, &mut work);
        assert_eq!(c[(1_i32, 1_i32)], -3.0);
        assert_eq!(c[(1_i32, 2_i32)], -5.0);
    }

    /// Same `H` as above, applied from the right to a single column.
    #[test]
    fn order_one_right_hand_computed() {
        let v = FortranArray::new(&[2.0_f64], &[1]);
        let mut c = FortranArray::new(&[3.0_f64, 5.0], &[2, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarfx(Side::Right, 2, 1, &v, 0.5, &mut c, 2, &mut work);
        assert_eq!(c[(1_i32, 1_i32)], -3.0);
        assert_eq!(c[(2_i32, 1_i32)], -5.0);
    }

    /// `k = 2`, right application: `C*H = C - tau*(C*v)*vᴴ`, traced by
    /// hand for `v = [1,1]`, `tau = 1`, `C = [[1,2],[3,4]]`:
    /// `C*v = [3,7]`, `(C*v)*vᴴ = [[3,3],[7,7]]`,
    /// `C - (C*v)*vᴴ = [[-2,-1],[-4,-3]]`.
    #[test]
    fn order_two_right_hand_computed() {
        let v = FortranArray::new(&[Complex::new(1.0_f64, 0.0); 2], &[2]);
        let mut c = FortranArray::new(
            &[
                Complex::new(1.0_f64, 0.0),
                Complex::new(3.0, 0.0),
                Complex::new(2.0, 0.0),
                Complex::new(4.0, 0.0),
            ],
            &[2, 2],
        );
        let mut work = FortranArray::new(&[Complex::new(0.0_f64, 0.0); 2], &[2]);
        zlarfx(
            Side::Right,
            2,
            2,
            &v,
            Complex::new(1.0, 0.0),
            &mut c,
            2,
            &mut work,
        );
        assert!((c[(1_i32, 1_i32)] - Complex::new(-2.0, 0.0)).norm() < 1e-12);
        assert!((c[(1_i32, 2_i32)] - Complex::new(-1.0, 0.0)).norm() < 1e-12);
        assert!((c[(2_i32, 1_i32)] - Complex::new(-4.0, 0.0)).norm() < 1e-12);
        assert!((c[(2_i32, 2_i32)] - Complex::new(-3.0, 0.0)).norm() < 1e-12);
    }

    /// A genuine reflector built by `larfg` must zero out every entry below
    /// the pivot when applied from the left, for orders spanning both the
    /// unrolled (`k <= 10`) and fallback-to-`larf` (`k > 10`) branches.
    #[test]
    fn left_application_zeros_the_column_below_the_pivot() {
        let pool = [4.0_f64, 2.0, 8.0, 3.0, 1.0, 7.0, 2.0, 9.0, 5.0, 6.0, 10.0];
        for k in [2, 3, 5, 10, 11] {
            let mut c = FortranArray::new(&pool[..k], &[k, 1]);
            let mut alpha = c.get_data()[0];
            let mut v_tail = FortranArray::new(&c.get_data()[1..k], &[k - 1]);
            let mut tau = 0.0;
            dlarfg(
                i32::try_from(k).expect("k is a small test constant"),
                &mut alpha,
                &mut v_tail,
                1,
                &mut tau,
            );

            let mut v_data = vec![1.0];
            v_data.extend_from_slice(v_tail.get_data());
            let v = FortranArray::new(&v_data, &[k]);
            let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
            dlarfx(
                Side::Left,
                i32::try_from(k).expect("k is a small test constant"),
                1,
                &v,
                tau,
                &mut c,
                i32::try_from(k).expect("k is a small test constant"),
                &mut work,
            );

            let d = c.get_data();
            assert!((d[0] - alpha).abs() < 1e-9, "k={k}: pivot mismatch");
            for &x in &d[1..] {
                assert!(x.abs() < 1e-9, "k={k}: entry not zeroed: {x}");
            }
        }
    }
}
