//! Unit tests for `gesvd` that need no reference LAPACK: the factorisation
//! must reconstruct `A`, `U` and `Vᴴ` must be unitary, and the singular
//! values must come back non-negative and in descending order, for every
//! job combination, both orientations and both algorithm families (direct
//! bidiagonalisation vs QR/LQ first).

#[cfg(test)]
mod tests {
    use crate::shared::bidiag::{
        C, Mat, adjoint, colmajor_padded, from_fortran, max_diff, mul, random,
    };
    use fortran_array::prelude::*;
    use lapack_rs::gesvd::{dgesvd, dgesvd_work_size, zgesvd, zgesvd_work_size};
    use lapack_rs::options::SvdJob as J;

    fn eye(n: usize) -> Mat {
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            C::new(1.0, 0.0)
                        } else {
                            C::new(0.0, 0.0)
                        }
                    })
                    .collect()
            })
            .collect()
    }

    /// Everything `gesvd` produced, as dense complex matrices.
    struct Out {
        info: i32,
        s: Vec<f64>,
        a: Mat,
        u: Mat,
        vt: Mat,
    }

    fn run_real(jobu: J, jobvt: J, m: usize, n: usize, orig: &Mat) -> Out {
        let flat: Vec<f64> = colmajor_padded(orig, m, n).iter().map(|z| z.re).collect();
        let mut a = FortranArray::new(&flat, &[m, n]);
        let k = m.min(n);
        let mut s = FortranArray::new(&vec![0.0_f64; k], &[k]);
        let mut u = FortranArray::new(&vec![0.0_f64; m * m], &[m, m]);
        let mut vt = FortranArray::new(&vec![0.0_f64; n * n], &[n, n]);
        let lw = dgesvd_work_size(jobu, jobvt, m as i32, n as i32).max(1) as usize;
        let mut w = FortranArray::new(&vec![0.0_f64; lw], &[lw]);
        let info = dgesvd(
            jobu, jobvt, m as i32, n as i32, &mut a, m as i32, &mut s, &mut u, m as i32, &mut vt,
            n as i32, &mut w,
        )
        .unwrap();
        let conv = |x: f64| C::new(x, 0.0);
        Out {
            info,
            s: s.get_data().to_vec(),
            a: from_fortran(&a, m, n, m, conv),
            u: from_fortran(&u, m, m, m, conv),
            vt: from_fortran(&vt, n, n, n, conv),
        }
    }

    fn run_complex(jobu: J, jobvt: J, m: usize, n: usize, orig: &Mat) -> Out {
        let flat = colmajor_padded(orig, m, n);
        let mut a = FortranArray::new(&flat, &[m, n]);
        let k = m.min(n);
        let mut s = FortranArray::new(&vec![0.0_f64; k], &[k]);
        let z0 = C::new(0.0, 0.0);
        let mut u = FortranArray::new(&vec![z0; m * m], &[m, m]);
        let mut vt = FortranArray::new(&vec![z0; n * n], &[n, n]);
        let lw = zgesvd_work_size(jobu, jobvt, m as i32, n as i32).max(1) as usize;
        let mut w = FortranArray::new(&vec![z0; lw], &[lw]);
        let mut rw = FortranArray::new(&vec![0.0_f64; 5 * k.max(1)], &[5 * k.max(1)]);
        let info = zgesvd(
            jobu, jobvt, m as i32, n as i32, &mut a, m as i32, &mut s, &mut u, m as i32, &mut vt,
            n as i32, &mut w, &mut rw,
        )
        .unwrap();
        Out {
            info,
            s: s.get_data().to_vec(),
            a: from_fortran(&a, m, n, m, |x| x),
            u: from_fortran(&u, m, m, m, |x| x),
            vt: from_fortran(&vt, n, n, n, |x| x),
        }
    }

    fn check(
        run: fn(J, J, usize, usize, &Mat) -> Out,
        cplx: bool,
        jobu: J,
        jobvt: J,
        m: usize,
        n: usize,
    ) {
        let orig = random(m, n, (m * 7 + n) as u64, cplx);
        let o = run(jobu, jobvt, m, n, &orig);
        let case = format!("{jobu:?}/{jobvt:?} {m}x{n}");
        assert_eq!(o.info, 0, "{case}");
        let k = m.min(n);
        for w in o.s.windows(2) {
            assert!(w[0] >= w[1], "not descending for {case}: {:?}", o.s);
        }
        assert!(o.s.iter().all(|&x| x >= 0.0));

        // The factors are returned in u / vt, or overwritten into a.
        let left: Option<Mat> = match jobu {
            J::All => Some(o.u.clone()),
            J::Leading => Some(o.u.iter().map(|r| r[..k].to_vec()).collect()),
            J::Overwrite => Some(o.a.iter().map(|r| r[..k].to_vec()).collect()),
            J::NoVectors => None,
        };
        let right: Option<Mat> = match jobvt {
            J::All => Some(o.vt.clone()),
            J::Leading => Some(o.vt[..k].to_vec()),
            J::Overwrite => Some(o.a[..k].to_vec()),
            J::NoVectors => None,
        };
        if let Some(l) = &left {
            let cols = l[0].len();
            assert!(
                max_diff(&mul(&adjoint(l), l), &eye(cols)) < 1e-11,
                "U unitary: {case}"
            );
        }
        if let Some(r) = &right {
            let rows = r.len();
            assert!(
                max_diff(&mul(r, &adjoint(r)), &eye(rows)) < 1e-11,
                "Vt unitary: {case}"
            );
        }
        if let (Some(l), Some(r)) = (&left, &right) {
            let lk: Mat = l.iter().map(|row| row[..k].to_vec()).collect();
            let rk: Mat = r[..k].to_vec();
            let scaled: Mat = lk
                .iter()
                .map(|row| row.iter().zip(&o.s).map(|(x, sv)| *x * *sv).collect())
                .collect();
            assert!(
                max_diff(&mul(&scaled, &rk), &orig) < 1e-11,
                "A = U S Vt: {case}"
            );
        }
        if left.is_none() && right.is_none() {
            // Singular values alone must equal those of the all-vectors run.
            let full = run(J::All, J::All, m, n, &orig);
            for (a, b) in o.s.iter().zip(&full.s) {
                assert!((a - b).abs() < 1e-11 * b.max(1.0), "{case}");
            }
        }
    }

    fn all_combinations(run: fn(J, J, usize, usize, &Mat) -> Out, cplx: bool) {
        let jobs = [J::All, J::Leading, J::Overwrite, J::NoVectors];
        // Shapes beyond 1.6x take the QR/LQ-first paths.
        for (m, n) in [
            (7, 4),
            (4, 7),
            (12, 5),
            (5, 12),
            (6, 6),
            (9, 8),
            (1, 4),
            (4, 1),
            (2, 2),
        ] {
            for &ju in &jobs {
                for &jv in &jobs {
                    if ju == J::Overwrite && jv == J::Overwrite {
                        continue;
                    }
                    check(run, cplx, ju, jv, m, n);
                }
            }
        }
    }

    #[test]
    fn real_all_job_combinations() {
        all_combinations(run_real, false);
    }

    #[test]
    fn complex_all_job_combinations() {
        all_combinations(run_complex, true);
    }

    #[test]
    fn argument_errors_and_empty_input() {
        let mk = |len: usize| FortranArray::new(&vec![0.0_f64; len], &[len]);
        let mut a = FortranArray::new(&vec![1.0_f64; 9], &[3, 3]);
        let (mut s, mut u, mut vt, mut w) = (
            mk(3),
            FortranArray::new(&[0.0_f64; 9], &[3, 3]),
            FortranArray::new(&[0.0_f64; 9], &[3, 3]),
            mk(200),
        );
        let mut go = |ju, jv, m, n, lda, ldu, ldvt, w: &mut FortranArray<f64>| -> i32 {
            dgesvd(
                ju, jv, m, n, &mut a, lda, &mut s, &mut u, ldu, &mut vt, ldvt, w,
            )
            .unwrap_err()
            .info()
        };
        assert_eq!(go(J::Overwrite, J::Overwrite, 3, 3, 3, 3, 3, &mut w), -2);
        assert_eq!(go(J::All, J::All, -1, 3, 3, 3, 3, &mut w), -3);
        assert_eq!(go(J::All, J::All, 3, -1, 3, 3, 3, &mut w), -4);
        assert_eq!(go(J::All, J::All, 3, 3, 2, 3, 3, &mut w), -6);
        assert_eq!(go(J::All, J::All, 3, 3, 3, 2, 3, &mut w), -9);
        assert_eq!(go(J::All, J::All, 3, 3, 3, 3, 2, &mut w), -11);
        let mut tiny = mk(2);
        assert_eq!(go(J::All, J::All, 3, 3, 3, 3, 3, &mut tiny), -12);

        // An empty matrix is fine and reports the minimal optimal workspace.
        let mut w1 = mk(1);
        let mut e = FortranArray::new(&[0.0_f64], &[1]);
        let mut es = mk(1);
        let mut eu = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut ev = FortranArray::new(&[0.0_f64], &[1, 1]);
        assert_eq!(
            dgesvd(
                J::All,
                J::All,
                0,
                3,
                &mut e,
                1,
                &mut es,
                &mut eu,
                1,
                &mut ev,
                3,
                &mut w1
            )
            .unwrap(),
            0
        );
        assert_eq!(w1.get_data()[0], 1.0);
    }
}
