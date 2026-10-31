//! Unit tests for `lascl`: each matrix type touches exactly its own
//! region, extreme ratios are applied without overflow, and the argument
//! checks report the reference's `INFO` positions.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lamch::{MachineParam, dlamch};
    use lapack_rs::lascl::{clascl, dlascl, slascl};
    use lapack_rs::options::MatrixType;

    fn ones(m: usize, n: usize) -> FortranArray<f64> {
        FortranArray::new(&vec![1.0_f64; m * n], &[m, n])
    }

    #[test]
    fn general_scales_every_entry() {
        let mut a = ones(3, 2);
        dlascl(MatrixType::General, 0, 0, 2.0, 6.0, 3, 2, &mut a, 3).unwrap();
        assert!(a.get_data().iter().all(|&x| (x - 3.0).abs() < 1e-15));
    }

    #[test]
    fn lower_upper_hessenberg_regions() {
        let scaled = |kind| {
            let mut a = ones(4, 4);
            dlascl(kind, 0, 0, 1.0, 2.0, 4, 4, &mut a, 4).unwrap();
            let mut mask = [[false; 4]; 4];
            for i in 0..4 {
                for j in 0..4 {
                    mask[i][j] = (a[(i as i32 + 1, j as i32 + 1)] - 2.0).abs() < 1e-15;
                }
            }
            mask
        };
        let lower = scaled(MatrixType::LowerTriangular);
        let upper = scaled(MatrixType::UpperTriangular);
        let hess = scaled(MatrixType::UpperHessenberg);
        for i in 0..4 {
            for j in 0..4 {
                assert_eq!(lower[i][j], i >= j, "L ({i},{j})");
                assert_eq!(upper[i][j], i <= j, "U ({i},{j})");
                assert_eq!(hess[i][j], i <= j + 1, "H ({i},{j})");
            }
        }
    }

    #[test]
    fn band_types_touch_only_the_band_rows() {
        // 'B': lower half of a symmetric band, kl = ku = 1, n = 4 => rows 1..=2,
        // but the last column only has one valid row.
        let mut a = ones(2, 4);
        dlascl(
            MatrixType::SymmetricBandLower,
            1,
            1,
            1.0,
            5.0,
            4,
            4,
            &mut a,
            2,
        )
        .unwrap();
        let d = a.get_data();
        assert_eq!(d, &[5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 1.0]);

        // 'Q': upper half, column 1 has only the diagonal (row 2).
        let mut a = ones(2, 4);
        dlascl(
            MatrixType::SymmetricBandUpper,
            1,
            1,
            1.0,
            5.0,
            4,
            4,
            &mut a,
            2,
        )
        .unwrap();
        assert_eq!(a.get_data(), &[1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0]);

        // 'Z': lda = 2*kl+ku+1 = 4; fill-in rows (1..=kl) are untouched.
        let mut a = ones(4, 3);
        dlascl(MatrixType::Band, 1, 1, 1.0, 5.0, 3, 3, &mut a, 4).unwrap();
        let d = a.get_data();
        for j in 0..3 {
            assert_eq!(d[j * 4], 1.0, "fill-in row of column {j}");
        }
        assert_eq!(d[4 + 1], 5.0);
    }

    #[test]
    fn extreme_ratio_does_not_overflow() {
        // The factor cto/cfrom = 1e-600 (first case) or 1e600 (second) is not
        // representable, so it must be applied in safe steps.
        let mut a = FortranArray::new(&[1e300_f64], &[1, 1]);
        dlascl(MatrixType::General, 0, 0, 1e300, 1e-300, 1, 1, &mut a, 1).unwrap();
        // 1e300 * 1e-600 = 1e-300, reached without ever forming 1e-600.
        let u: f64 = a[(1, 1)];
        assert!((u / 1e-300 - 1.0).abs() < 1e-14);

        let mut b = FortranArray::new(&[1e-300_f64], &[1, 1]);
        dlascl(MatrixType::General, 0, 0, 1e-300, 1e300, 1, 1, &mut b, 1).unwrap();
        let v: f64 = b[(1, 1)];
        assert!((v / 1e300 - 1.0).abs() < 1e-14);
        assert!(dlamch(MachineParam::SafeMin) > 0.0);
    }

    #[test]
    fn identity_ratio_is_a_no_op() {
        let mut a = FortranArray::new(&[1.5_f64, 2.5], &[2, 1]);
        dlascl(MatrixType::General, 0, 0, 3.0, 3.0, 2, 1, &mut a, 2).unwrap();
        assert_eq!(a.get_data(), &[1.5, 2.5]);
    }

    #[test]
    fn complex_and_single_precision() {
        let mut c = FortranArray::new(&[num_core::complex::Complex::new(1.0_f32, -2.0)], &[1, 1]);
        clascl(MatrixType::General, 0, 0, 1.0, 3.0, 1, 1, &mut c, 1).unwrap();
        assert_eq!(c[(1, 1)], num_core::complex::Complex::new(3.0_f32, -6.0));

        let mut s = FortranArray::new(&[2.0_f32], &[1, 1]);
        slascl(MatrixType::General, 0, 0, 4.0, 1.0, 1, 1, &mut s, 1).unwrap();
        let v: f32 = s[(1, 1)];
        assert!((v - 0.5).abs() < 1e-7);
    }

    #[test]
    fn argument_errors_use_reference_positions() {
        let mut a = ones(2, 2);
        let info = |r: lapack_rs::error::Result<()>| r.unwrap_err().info();
        assert_eq!(
            info(dlascl(MatrixType::General, 0, 0, 0.0, 1.0, 2, 2, &mut a, 2)),
            -4
        );
        assert_eq!(
            info(dlascl(
                MatrixType::General,
                0,
                0,
                f64::NAN,
                1.0,
                2,
                2,
                &mut a,
                2
            )),
            -4
        );
        assert_eq!(
            info(dlascl(
                MatrixType::General,
                0,
                0,
                1.0,
                f64::NAN,
                2,
                2,
                &mut a,
                2
            )),
            -5
        );
        assert_eq!(
            info(dlascl(
                MatrixType::General,
                0,
                0,
                1.0,
                1.0,
                -1,
                2,
                &mut a,
                2
            )),
            -6
        );
        assert_eq!(
            info(dlascl(
                MatrixType::General,
                0,
                0,
                1.0,
                1.0,
                2,
                -1,
                &mut a,
                2
            )),
            -7
        );
        assert_eq!(
            info(dlascl(MatrixType::General, 0, 0, 1.0, 1.0, 2, 2, &mut a, 1)),
            -9
        );
        assert_eq!(
            info(dlascl(
                MatrixType::SymmetricBandLower,
                5,
                5,
                1.0,
                1.0,
                2,
                2,
                &mut a,
                2
            )),
            -2
        );
        assert_eq!(
            info(dlascl(
                MatrixType::SymmetricBandLower,
                1,
                0,
                1.0,
                1.0,
                2,
                2,
                &mut a,
                2
            )),
            -3
        );
        assert_eq!(
            info(dlascl(MatrixType::Band, 1, 1, 1.0, 1.0, 2, 2, &mut a, 2)),
            -9
        );
    }

    #[test]
    fn empty_matrix_is_ok() {
        let mut a = ones(1, 1);
        dlascl(MatrixType::General, 0, 0, 1.0, 2.0, 0, 3, &mut a, 1).unwrap();
        assert_eq!(a[(1, 1)], 1.0);
    }
}
