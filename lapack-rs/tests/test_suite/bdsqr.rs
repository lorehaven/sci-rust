//! Unit tests for `bdsqr`. With identity inputs for `VT`, `U` and `C` the
//! outputs are `Pᵀ`, `Q` and `Qᵀ`, so the decomposition can be verified by
//! reconstructing `B = U * diag(d) * VT` and checking `U = Cᵀ`, without a
//! reference SVD.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::bdsqr::{dbdsqr, sbdsqr, zbdsqr};
    use lapack_rs::options::Uplo;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 33) as f64) / f64::from(1u32 << 31) * 2.0 - 1.0
    }

    fn identity(n: usize) -> FortranArray<f64> {
        let mut v = vec![0.0; n * n];
        for i in 0..n {
            v[i * n + i] = 1.0;
        }
        FortranArray::new(&v, &[n, n])
    }

    /// Dense `n x n` bidiagonal matrix as a row-major `Vec<Vec<f64>>`.
    fn dense(uplo: Uplo, d: &[f64], e: &[f64]) -> Vec<Vec<f64>> {
        let n = d.len();
        let mut b = vec![vec![0.0; n]; n];
        for i in 0..n {
            b[i][i] = d[i];
        }
        for i in 0..n - 1 {
            match uplo {
                Uplo::Upper => b[i][i + 1] = e[i],
                Uplo::Lower => b[i + 1][i] = e[i],
            }
        }
        b
    }

    struct Out {
        info: i32,
        d: Vec<f64>,
        vt: FortranArray<f64>,
        u: FortranArray<f64>,
        c: FortranArray<f64>,
    }

    fn run(uplo: Uplo, d: &[f64], e: &[f64]) -> Out {
        let n = d.len();
        let mut dd = FortranArray::new(d, &[n]);
        let mut ee = FortranArray::new(e, &[n - 1]);
        let mut vt = identity(n);
        let mut u = identity(n);
        let mut c = identity(n);
        let mut work = FortranArray::new(&vec![0.0; 4 * n], &[4 * n]);
        let info = dbdsqr(
            uplo, n as i32, n as i32, n as i32, n as i32, &mut dd, &mut ee, &mut vt, n as i32,
            &mut u, n as i32, &mut c, n as i32, &mut work,
        )
        .unwrap();
        Out {
            info,
            d: dd.get_data().to_vec(),
            vt,
            u,
            c,
        }
    }

    fn check(uplo: Uplo, d: &[f64], e: &[f64]) {
        let n = d.len();
        let o = run(uplo, d, e);
        assert_eq!(o.info, 0);
        let b = dense(uplo, d, e);
        let scale = d
            .iter()
            .chain(e)
            .fold(0.0_f64, |a, x| a.max(x.abs()))
            .max(1e-300);

        for w in o.d.windows(2) {
            assert!(w[0] >= w[1], "not sorted: {:?}", o.d);
        }
        assert!(o.d.iter().all(|&x| x >= 0.0));

        for i in 0..n {
            for j in 0..n {
                // (U diag(d) VT)(i,j)
                let mut s = 0.0;
                for k in 0..n {
                    let (ik, kj): (f64, f64) = (
                        o.u[(i as i32 + 1, k as i32 + 1)],
                        o.vt[(k as i32 + 1, j as i32 + 1)],
                    );
                    s += ik * o.d[k] * kj;
                }
                assert!(
                    (s - b[i][j]).abs() < 1e-12 * scale * n as f64,
                    "B({i},{j}): {s} vs {}",
                    b[i][j]
                );
                // C = Qᵀ and U = Q.
                let (cij, uji): (f64, f64) = (
                    o.c[(i as i32 + 1, j as i32 + 1)],
                    o.u[(j as i32 + 1, i as i32 + 1)],
                );
                assert!((cij - uji).abs() < 1e-13, "C != Uᵀ at ({i},{j})");
            }
        }
        // VT orthogonal: VT * VTᵀ = I.
        for i in 0..n {
            for j in 0..n {
                let mut s = 0.0;
                for k in 0..n {
                    let (a, b2): (f64, f64) = (
                        o.vt[(i as i32 + 1, k as i32 + 1)],
                        o.vt[(j as i32 + 1, k as i32 + 1)],
                    );
                    s += a * b2;
                }
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((s - want).abs() < 1e-12 * n as f64);
            }
        }
    }

    fn random(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut s = seed;
        let d = (0..n).map(|_| lcg(&mut s) * 3.0).collect();
        let e = (0..n - 1).map(|_| lcg(&mut s) * 2.0).collect();
        (d, e)
    }

    #[test]
    fn upper_random_matrices() {
        for (n, seed) in [(2, 1), (3, 2), (6, 3), (10, 4), (40, 5)] {
            let (d, e) = random(n, seed);
            check(Uplo::Upper, &d, &e);
        }
    }

    #[test]
    fn lower_random_matrices() {
        for (n, seed) in [(2, 11), (5, 12), (9, 13), (30, 14)] {
            let (d, e) = random(n, seed);
            check(Uplo::Lower, &d, &e);
        }
    }

    /// Strongly graded entries make the convergence tests choose a zero
    /// shift (`smin/smax` tiny) in both chase directions.
    #[test]
    fn graded_matrices_use_zero_shift() {
        let n = 12;
        let up: Vec<f64> = (0..n).map(|i| 10f64.powi(-i)).collect();
        let ue: Vec<f64> = (0..n - 1).map(|i| 0.5 * 10f64.powi(-i)).collect();
        check(Uplo::Upper, &up, &ue);
        let rd: Vec<f64> = up.iter().rev().copied().collect();
        let re: Vec<f64> = ue.iter().rev().copied().collect();
        check(Uplo::Upper, &rd, &re);
        check(Uplo::Lower, &up, &ue);
    }

    #[test]
    fn known_singular_values_without_vectors() {
        // Same matrix as the lasq1 test: dqds path (no vectors wanted).
        let d = [3.0, -2.0, 1.5, 0.7, 4.0, -0.3];
        let e = [0.5, 1.0, -0.8, 0.2, 0.9];
        let n = 6;
        let mut dd = FortranArray::new(&d, &[n]);
        let mut ee = FortranArray::new(&e, &[n - 1]);
        let mut vt = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut u = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut c = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 24], &[24]);
        let info = dbdsqr(
            Uplo::Upper,
            6,
            0,
            0,
            0,
            &mut dd,
            &mut ee,
            &mut vt,
            1,
            &mut u,
            1,
            &mut c,
            1,
            &mut work,
        )
        .unwrap();
        assert_eq!(info, 0);
        let want = [
            4.105_314_907_257_255,
            3.080_755_851_518_950_4,
            2.362_728_867_785_350_4,
            1.489_470_252_366_353,
            0.582_489_817_058_946_2,
            0.291_597_622_170_023_9,
        ];
        for (g, w) in dd.get_data().iter().zip(want) {
            assert!((g - w).abs() < 1e-12 * w);
        }
        // Lower bidiagonal without vectors goes through the same rotation to
        // upper form and gives the same values as the vector path.
        let (d2, e2) = random(8, 77);
        let with = run(Uplo::Lower, &d2, &e2);
        let mut dd = FortranArray::new(&d2, &[8]);
        let mut ee = FortranArray::new(&e2, &[7]);
        let mut work = FortranArray::new(&[0.0_f64; 32], &[32]);
        dbdsqr(
            Uplo::Lower,
            8,
            0,
            0,
            0,
            &mut dd,
            &mut ee,
            &mut vt,
            1,
            &mut u,
            1,
            &mut c,
            1,
            &mut work,
        )
        .unwrap();
        for (a, b) in dd.get_data().iter().zip(&with.d) {
            assert!((a - b).abs() < 1e-12 * b.max(1e-3));
        }
    }

    #[test]
    fn one_by_one_negative_flips_vt() {
        let mut d = FortranArray::new(&[-2.5_f64], &[1]);
        let mut e = FortranArray::new(&[0.0_f64], &[1]);
        let mut vt = FortranArray::new(&[1.0, 2.0_f64], &[1, 2]);
        let mut u = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut c = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut work = FortranArray::new(&[0.0_f64; 4], &[4]);
        let info = dbdsqr(
            Uplo::Upper,
            1,
            2,
            0,
            0,
            &mut d,
            &mut e,
            &mut vt,
            1,
            &mut u,
            1,
            &mut c,
            1,
            &mut work,
        )
        .unwrap();
        assert_eq!(info, 0);
        assert_eq!(d[1], 2.5);
        assert_eq!(vt.get_data(), &[-1.0, -2.0]);
    }

    #[test]
    fn n_zero_and_argument_errors() {
        let mut d = FortranArray::new(&[0.0_f64], &[1]);
        let mut e = FortranArray::new(&[0.0_f64], &[1]);
        let mut vt = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let mut u = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let mut c = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let mut w = FortranArray::new(&[0.0_f64; 8], &[8]);
        let mut go = |n, ncvt, nru, ncc, ldvt, ldu, ldc| {
            dbdsqr(
                Uplo::Upper,
                n,
                ncvt,
                nru,
                ncc,
                &mut d,
                &mut e,
                &mut vt,
                ldvt,
                &mut u,
                ldu,
                &mut c,
                ldc,
                &mut w,
            )
        };
        assert_eq!(go(0, 0, 0, 0, 1, 1, 1).unwrap(), 0);
        assert_eq!(go(-1, 0, 0, 0, 1, 1, 1).unwrap_err().info(), -2);
        assert_eq!(go(2, -1, 0, 0, 1, 1, 1).unwrap_err().info(), -3);
        assert_eq!(go(2, 0, -1, 0, 1, 1, 1).unwrap_err().info(), -4);
        assert_eq!(go(2, 0, 0, -1, 1, 1, 1).unwrap_err().info(), -5);
        assert_eq!(go(2, 2, 0, 0, 1, 1, 1).unwrap_err().info(), -9);
        assert_eq!(go(2, 0, 2, 0, 1, 1, 1).unwrap_err().info(), -11);
        assert_eq!(go(2, 0, 0, 2, 1, 1, 1).unwrap_err().info(), -13);
    }

    #[test]
    fn single_precision_and_complex_agree_with_real() {
        let (d, e) = random(7, 99);
        let real = run(Uplo::Upper, &d, &e);

        let n = 7;
        let mut ds = FortranArray::new(&d.iter().map(|&x| x as f32).collect::<Vec<_>>(), &[n]);
        let mut es = FortranArray::new(&e.iter().map(|&x| x as f32).collect::<Vec<_>>(), &[n - 1]);
        let mut x = FortranArray::new(&[0.0_f32], &[1, 1]);
        let mut w = FortranArray::new(&vec![0.0_f32; 4 * n], &[4 * n]);
        let (mut y, mut z) = (x.clone(), x.clone());
        sbdsqr(
            Uplo::Upper,
            n as i32,
            0,
            0,
            0,
            &mut ds,
            &mut es,
            &mut x,
            1,
            &mut y,
            1,
            &mut z,
            1,
            &mut w,
        )
        .unwrap();
        for (a, b) in ds.get_data().iter().zip(&real.d) {
            assert!((f64::from(*a) - b).abs() < 1e-4, "{a} vs {b}");
        }

        // Complex VT = identity (complex): VT_out is real-valued and equal to
        // the real routine's.
        let mut dz = FortranArray::new(&d, &[n]);
        let mut ez = FortranArray::new(&e, &[n - 1]);
        let zero = num_core::complex::Complex::new(0.0_f64, 0.0);
        let mut v = vec![zero; n * n];
        for i in 0..n {
            v[i * n + i] = num_core::complex::Complex::new(1.0, 0.0);
        }
        let mut vt = FortranArray::new(&v, &[n, n]);
        let mut u = FortranArray::new(&[zero], &[1, 1]);
        let mut c = FortranArray::new(&[zero], &[1, 1]);
        let mut wz = FortranArray::new(&vec![0.0_f64; 4 * n], &[4 * n]);
        let info = zbdsqr(
            Uplo::Upper,
            n as i32,
            n as i32,
            0,
            0,
            &mut dz,
            &mut ez,
            &mut vt,
            n as i32,
            &mut u,
            1,
            &mut c,
            1,
            &mut wz,
        )
        .unwrap();
        assert_eq!(info, 0);
        for i in 1..=n as i32 {
            for j in 1..=n as i32 {
                let z: num_core::complex::Complex<f64> = vt[(i, j)];
                let r: f64 = real.vt[(i, j)];
                assert!((z.re - r).abs() < 1e-12 && z.im == 0.0);
            }
        }
    }
}
