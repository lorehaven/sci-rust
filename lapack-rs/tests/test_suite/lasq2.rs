//! Unit tests for `lasq2`. Expected eigenvalues were produced independently
//! (symmetric tridiagonal eigensolver on `T` with diagonal `q_i + e_{i-1}`
//! and off-diagonal `sqrt(q_i e_i)`), so these check the whole dqds
//! pipeline - deflation, shifts, the ping/pong flip - end to end.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lasq2::{dlasq2, slasq2};

    /// Interleaves `q` and `e` into `z = (q1,e1,q2,e2,...,qn)` padded to the
    /// `4n` workspace the routine needs.
    fn qd(q: &[f64], e: &[f64]) -> FortranArray<f64> {
        let n = q.len();
        let mut z = vec![0.0; 4 * n];
        for i in 0..n {
            z[2 * i] = q[i];
            if i + 1 < n {
                z[2 * i + 1] = e[i];
            }
        }
        FortranArray::new(&z, &[4 * n])
    }

    fn check(q: &[f64], e: &[f64], expect: &[f64]) {
        let n = q.len();
        let mut z = qd(q, e);
        let info = dlasq2(n as i32, &mut z).unwrap();
        assert_eq!(info, 0);
        let d = z.get_data();
        for (i, want) in expect.iter().enumerate() {
            assert!(
                (d[i] - want).abs() < 1e-10 * want.abs().max(1.0),
                "eigenvalue {i}: got {} want {want}",
                d[i]
            );
        }
        // z(2n+1) = trace, z(2n+2) = sum of eigenvalues.
        let trace: f64 = q.iter().sum::<f64>() + e.iter().sum::<f64>();
        assert!((d[2 * n] - trace).abs() < 1e-12 * trace);
        assert!((d[2 * n + 1] - trace).abs() < 1e-10 * trace);
    }

    #[test]
    fn four_by_four() {
        check(
            &[4.0, 3.0, 2.0, 1.0],
            &[0.5, 0.4, 0.3],
            &[
                5.376_767_500_623_91,
                3.228_347_155_539_608_6,
                1.845_817_960_258_777_9,
                0.749_067_383_577_702_2,
            ],
        );
    }

    #[test]
    fn twelve_by_twelve_exercises_deflation_loop() {
        check(
            &[
                1.0, 1.37, 1.74, 2.11, 2.48, 2.85, 3.22, 3.59, 3.96, 1.33, 1.70, 2.07,
            ],
            &[
                0.2, 0.31, 0.42, 0.53, 0.64, 0.75, 0.86, 0.27, 0.38, 0.49, 0.6,
            ],
            &[
                6.537_503_742_680_822,
                5.146_781_081_851_845,
                4.363_537_424_212_918,
                3.588_307_770_503_231_4,
                3.388_502_638_937_062,
                2.606_484_221_527_284_5,
                1.957_573_971_383_144_4,
                1.769_722_546_091_867_5,
                1.355_219_377_139_063_5,
                0.933_445_120_101_838_9,
                0.630_765_667_087_929_4,
                0.592_156_438_482_997_8,
            ],
        );
    }

    /// Ascending q's make `cbias * q1 < qn` true, hitting the up-front
    /// qd-array reversal.
    #[test]
    fn reversal_branch() {
        let q = [1.0, 2.0, 3.0, 4.0];
        let e = [0.5, 0.4, 0.3];
        let mut z = qd(&q, &e);
        assert_eq!(dlasq2(4, &mut z).unwrap(), 0);
        let d = z.get_data();
        // Same spectrum as a reversed-order matrix must be sorted descending.
        assert!(d[0] >= d[1] && d[1] >= d[2] && d[2] >= d[3]);
        assert!((d[0] + d[1] + d[2] + d[3] - 10.0 - 1.2).abs() < 1e-10);
        assert!(d[3] > 0.0);
    }

    #[test]
    fn two_by_two() {
        let mut z = FortranArray::new(&[2.0_f64, 0.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], &[8]);
        // z = (q1, e1, q2).
        assert_eq!(dlasq2(2, &mut z).unwrap(), 0);
        let d = z.get_data();
        assert!((d[0] - 2.780_776_406_404_415_4).abs() < 1e-12);
        assert!((d[1] - 0.719_223_593_595_585).abs() < 1e-12);
    }

    #[test]
    fn diagonal_input_is_sorted() {
        let mut z = qd(&[1.0, 3.0, 2.0], &[0.0, 0.0]);
        assert_eq!(dlasq2(3, &mut z).unwrap(), 0);
        let d = z.get_data();
        assert_eq!(&d[..3], &[3.0, 2.0, 1.0]);
    }

    #[test]
    fn trivial_and_zero_data() {
        let mut z = FortranArray::new(&[0.0_f64; 4], &[4]);
        assert_eq!(dlasq2(0, &mut z).unwrap(), 0);
        let mut z1 = FortranArray::new(&[5.0_f64, 0.0, 0.0, 0.0], &[4]);
        assert_eq!(dlasq2(1, &mut z1).unwrap(), 0);
        assert_eq!(z1.get_data()[0], 5.0);
        let mut zz = FortranArray::new(&[0.0_f64; 12], &[12]);
        assert_eq!(dlasq2(3, &mut zz).unwrap(), 0);
        assert_eq!(zz.get_data()[4], 0.0);
    }

    #[test]
    fn rejects_negative_n_and_negative_data() {
        let mut z = qd(&[1.0, 1.0, 1.0], &[0.1, 0.1]);
        assert_eq!(dlasq2(-1, &mut z).unwrap_err().info(), -1);
        let mut z = qd(&[1.0, -1.0, 1.0], &[0.1, 0.1]);
        assert_eq!(dlasq2(3, &mut z).unwrap_err().info(), -2);
        let mut z1 = FortranArray::new(&[-1.0_f64, 0.0, 0.0, 0.0], &[4]);
        assert_eq!(dlasq2(1, &mut z1).unwrap_err().info(), -2);
    }

    #[test]
    fn single_precision_four_by_four() {
        let mut z = FortranArray::new(
            &[
                4.0_f32, 0.5, 3.0, 0.4, 2.0, 0.3, 1.0, 0.0, 0., 0., 0., 0., 0., 0., 0., 0.,
            ],
            &[16],
        );
        assert_eq!(slasq2(4, &mut z).unwrap(), 0);
        let d = z.get_data();
        assert!((d[0] - 5.376_767_5).abs() < 1e-4);
        assert!((d[3] - 0.749_067_4).abs() < 1e-4);
    }
}
