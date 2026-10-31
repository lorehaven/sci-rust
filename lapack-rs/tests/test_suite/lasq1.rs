//! Unit tests for `lasq1`. Expected singular values come from an independent
//! SVD of the same bidiagonal matrix.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lasq1::{dlasq1, slasq1};

    fn run(d: &[f64], e: &[f64]) -> (i32, Vec<f64>) {
        let n = d.len();
        let mut dd = FortranArray::new(d, &[n]);
        let mut ee_v = e.to_vec();
        ee_v.push(0.0); // the reference may write E(n)
        let mut ee = FortranArray::new(&ee_v, &[n]);
        let mut work = FortranArray::new(&vec![0.0; 4 * n.max(1)], &[4 * n.max(1)]);
        let info = dlasq1(n as i32, &mut dd, &mut ee, &mut work).unwrap();
        (info, dd.get_data().to_vec())
    }

    fn close(got: &[f64], want: &[f64], rel: f64) {
        for (g, w) in got.iter().zip(want) {
            assert!((g - w).abs() <= rel * w.abs(), "got {g}, want {w}");
        }
    }

    #[test]
    fn six_by_six_mixed_signs() {
        let (info, s) = run(
            &[3.0, -2.0, 1.5, 0.7, 4.0, -0.3],
            &[0.5, 1.0, -0.8, 0.2, 0.9],
        );
        assert_eq!(info, 0);
        close(
            &s,
            &[
                4.105_314_907_257_255,
                3.080_755_851_518_950_4,
                2.362_728_867_785_350_4,
                1.489_470_252_366_353,
                0.582_489_817_058_946_2,
                0.291_597_622_170_023_9,
            ],
            1e-12,
        );
    }

    #[test]
    fn tiny_entries_are_scaled_safely() {
        let (info, s) = run(&[1e-150, 2e-150, 3e-150], &[1e-150, 1e-150]);
        assert_eq!(info, 0);
        close(
            &s,
            &[
                3.273_072_863_067_666_6e-150,
                2.132_637_493_579_839e-150,
                0.859_564_630_512_172_4e-150,
            ],
            1e-12,
        );
    }

    #[test]
    fn two_by_two_uses_las2() {
        let (info, s) = run(&[2.0, 3.0], &[1.0]);
        assert_eq!(info, 0);
        close(
            &s,
            &[3.256_616_537_982_939_3, 1.842_402_975_609_845_2],
            1e-14,
        );
    }

    #[test]
    fn one_by_one_is_abs() {
        let (_, s) = run(&[-4.0], &[]);
        assert_eq!(s, [4.0]);
    }

    #[test]
    fn diagonal_matrix_is_just_sorted_abs() {
        let (info, s) = run(&[1.0, -3.0, 2.0], &[0.0, 0.0]);
        assert_eq!(info, 0);
        assert_eq!(s, [3.0, 2.0, 1.0]);
    }

    #[test]
    fn empty_and_negative_n() {
        let mut d = FortranArray::new(&[0.0_f64], &[1]);
        let mut e = FortranArray::new(&[0.0_f64], &[1]);
        let mut w = FortranArray::new(&[0.0_f64; 4], &[4]);
        assert_eq!(dlasq1(0, &mut d, &mut e, &mut w).unwrap(), 0);
        assert_eq!(dlasq1(-1, &mut d, &mut e, &mut w).unwrap_err().info(), -1);
    }

    #[test]
    fn single_precision() {
        let mut d = FortranArray::new(&[2.0_f32, 3.0, 1.0], &[3]);
        let mut e = FortranArray::new(&[1.0_f32, 0.5, 0.0], &[3]);
        let mut w = FortranArray::new(&[0.0_f32; 12], &[12]);
        assert_eq!(slasq1(3, &mut d, &mut e, &mut w).unwrap(), 0);
        let s = d.get_data();
        assert!(s[0] >= s[1] && s[1] >= s[2] && s[2] > 0.0);
        // Frobenius norm is preserved: sum of squares of singular values.
        let fro: f32 = 4.0 + 9.0 + 1.0 + 1.0 + 0.25;
        let got: f32 = s.iter().map(|x| x * x).sum();
        assert!((got - fro).abs() < 1e-4);
    }
}
