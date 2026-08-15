//! Unit tests for `larf1l`, with expected values hand-computed by stepping
//! through the reference `DLARF1L`/`CLARF1L` algorithm.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::larf1l::{dlarf1l, zlarf1l};
    use lapack_rs::options::Side;
    use num::complex::Complex;

    #[test]
    fn tau_zero_is_a_no_op() {
        let v = FortranArray::new(&[1.0_f64, 2.0, 3.0], &[3]);
        let mut c = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let orig = c.get_data().to_vec();
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf1l(Side::Left, 3, 2, &v, 1, 0.0, &mut c, 3, &mut work).unwrap();
        assert_eq!(c.get_data(), &orig[..]);
    }

    /// `m=3, n=2, incv=1, tau=2`, `v = [5, 7, (1)]` (the last entry, `v(3)`,
    /// is the implicit `1` and never read). Hand-traced through the
    /// reference: `W = C(1:2,:)^T*v(1:2) + C(3,:)`, then
    /// `C(3,:) -= tau*W` and `C(1:2,:) -= tau*v(1:2)*W^T`.
    #[test]
    fn left_general_case_matches_hand_trace() {
        let v = FortranArray::new(&[5.0_f64, 7.0, 999.0], &[3]);
        #[rustfmt::skip]
        let mut c = FortranArray::new(
            &[
                1.0, 2.0, 3.0,
                4.0, 5.0, 6.0,
            ],
            &[3, 2],
        );
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf1l(Side::Left, 3, 2, &v, 1, 2.0, &mut c, 3, &mut work).unwrap();

        let d = c.get_data();
        assert_eq!(d, &[-219.0, -306.0, -41.0, -606.0, -849.0, -116.0]);
    }

    /// `m=1`: `v` is entirely the implicit `1`, so `H = 1 - tau`, a pure
    /// scale.
    #[test]
    fn left_trivial_m_eq_1() {
        let v = FortranArray::new(&[999.0_f64], &[1]);
        let mut c = FortranArray::new(&[3.0_f64, 4.0], &[1, 2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf1l(Side::Left, 1, 2, &v, 1, 0.25, &mut c, 1, &mut work).unwrap();
        assert_eq!(c.get_data(), &[3.0 * 0.75, 4.0 * 0.75]);
    }

    /// The reference's real and complex forms genuinely disagree on the
    /// `side = Right`, `firstv == lastv` trivial branch when `n > 1` and
    /// every entry of `v` before the last is exactly zero: `DLARF1L` scales
    /// `C(:,1)` (the literal base address, ignoring `lastv`), while
    /// `CLARF1L` scales `C(:,lastv)` (the column the reflector actually
    /// touches). This locks in that documented discrepancy directly, rather
    /// than relying solely on the parity sweep to notice it.
    #[test]
    fn right_trivial_column_disagrees_between_real_and_complex() {
        let v = FortranArray::new(&[0.0_f64, 0.0, 999.0], &[3]);
        let tau = 0.5_f64;

        let mut c_d = FortranArray::new(&[1.0_f64, 2.0, 4.0, 5.0, 7.0, 8.0], &[2, 3]);
        let mut work_d = FortranArray::new(&[0.0_f64; 2], &[2]);
        dlarf1l(Side::Right, 2, 3, &v, 1, tau, &mut c_d, 2, &mut work_d).unwrap();
        // DLARF1L scales column 1 (C(:,1)), not column `lastv` (= 3).
        assert_eq!(c_d.get_data(), &[0.5, 1.0, 4.0, 5.0, 7.0, 8.0]);

        let v_c = FortranArray::new(
            &[
                Complex::new(0.0_f64, 0.0),
                Complex::new(0.0, 0.0),
                Complex::new(999.0, 0.0),
            ],
            &[3],
        );
        let tau_c = Complex::new(0.5_f64, 0.0);
        let mut c_c = FortranArray::new(
            &[
                Complex::new(1.0_f64, 0.0),
                Complex::new(2.0, 0.0),
                Complex::new(4.0, 0.0),
                Complex::new(5.0, 0.0),
                Complex::new(7.0, 0.0),
                Complex::new(8.0, 0.0),
            ],
            &[2, 3],
        );
        let mut work_c = FortranArray::new(&[Complex::new(0.0_f64, 0.0); 2], &[2]);
        zlarf1l(Side::Right, 2, 3, &v_c, 1, tau_c, &mut c_c, 2, &mut work_c).unwrap();
        // ZLARF1L scales column `lastv` (= 3), leaving columns 1 and 2 alone.
        let cd = c_c.get_data();
        assert_eq!(cd[0], Complex::new(1.0, 0.0));
        assert_eq!(cd[1], Complex::new(2.0, 0.0));
        assert_eq!(cd[4], Complex::new(3.5, 0.0));
        assert_eq!(cd[5], Complex::new(4.0, 0.0));
    }
}
