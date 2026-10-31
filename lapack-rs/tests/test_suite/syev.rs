//! Unit tests for `syev`/`heev` that need no reference LAPACK: eigenvalues
//! ascend, the eigenvector matrix is unitary, and `A V = V diag(w)`.

#[cfg(test)]
mod tests {
    use crate::shared::bidiag::{
        C, Mat, adjoint, colmajor_padded, from_fortran, max_diff, mul, random,
    };
    use fortran_array::prelude::*;
    use lapack_rs::options::{EigJob, Uplo};
    use lapack_rs::syev::{dsyev, dsyev_work_size, zheev, zheev_work_size};

    /// A Hermitian (or symmetric, real) matrix `B + Bᴴ`.
    fn hermitian(n: usize, seed: u64, cplx: bool) -> Mat {
        let b = random(n, n, seed, cplx);
        let bh = adjoint(&b);
        (0..n)
            .map(|i| (0..n).map(|j| b[i][j] + bh[i][j]).collect())
            .collect()
    }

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

    fn check(n: usize, uplo: Uplo, cplx: bool) {
        let a = hermitian(n, (n * 5 + 1) as u64, cplx);
        // Only the requested triangle is passed in; the other is left as garbage.
        let mut stored = a.clone();
        for (i, row) in stored.iter_mut().enumerate() {
            for (j, x) in row.iter_mut().enumerate() {
                let drop = match uplo {
                    Uplo::Upper => i > j,
                    Uplo::Lower => i < j,
                };
                if drop {
                    *x = C::new(99.0, 99.0);
                }
            }
        }
        let flat = colmajor_padded(&stored, n, n);
        let (w, v, info) = if cplx {
            let mut am = FortranArray::new(&flat, &[n, n]);
            let mut w = FortranArray::new(&vec![0.0_f64; n], &[n]);
            let lw = zheev_work_size(uplo, n as i32) as usize;
            let mut work = FortranArray::new(&vec![C::new(0.0, 0.0); lw], &[lw]);
            let mut rw = FortranArray::new(&vec![0.0_f64; 3 * n], &[3 * n]);
            let info = zheev(
                EigJob::Vectors,
                uplo,
                n as i32,
                &mut am,
                n as i32,
                &mut w,
                &mut work,
                &mut rw,
            )
            .unwrap();
            (
                w.get_data().to_vec(),
                from_fortran(&am, n, n, n, |x| x),
                info,
            )
        } else {
            let real: Vec<f64> = flat.iter().map(|z| z.re).collect();
            let mut am = FortranArray::new(&real, &[n, n]);
            let mut w = FortranArray::new(&vec![0.0_f64; n], &[n]);
            let lw = dsyev_work_size(uplo, n as i32) as usize;
            let mut work = FortranArray::new(&vec![0.0_f64; lw], &[lw]);
            let info = dsyev(
                EigJob::Vectors,
                uplo,
                n as i32,
                &mut am,
                n as i32,
                &mut w,
                &mut work,
            )
            .unwrap();
            (
                w.get_data().to_vec(),
                from_fortran(&am, n, n, n, |x| C::new(x, 0.0)),
                info,
            )
        };
        let case = format!("{uplo:?} n={n} complex={cplx}");
        assert_eq!(info, 0, "{case}");
        for pair in w.windows(2) {
            assert!(pair[0] <= pair[1], "not ascending for {case}: {w:?}");
        }
        assert!(
            max_diff(&mul(&adjoint(&v), &v), &eye(n)) < 1e-11,
            "V unitary: {case}"
        );
        let av = mul(&a, &v);
        let vl: Mat = v
            .iter()
            .map(|row| row.iter().zip(&w).map(|(x, l)| *x * *l).collect())
            .collect();
        assert!(max_diff(&av, &vl) < 1e-10, "A V = V L: {case}");
    }

    #[test]
    fn real_symmetric() {
        for n in [1, 2, 3, 5, 8, 20, 40] {
            check(n, Uplo::Upper, false);
            check(n, Uplo::Lower, false);
        }
    }

    #[test]
    fn complex_hermitian() {
        for n in [1, 2, 3, 5, 8, 20, 40] {
            check(n, Uplo::Upper, true);
            check(n, Uplo::Lower, true);
        }
    }

    #[test]
    fn argument_errors() {
        let mut a = FortranArray::new(&[1.0_f64; 9], &[3, 3]);
        let mut w = FortranArray::new(&[0.0_f64; 3], &[3]);
        let mut work = FortranArray::new(&[0.0_f64; 64], &[64]);
        let mut small = FortranArray::new(&[0.0_f64; 2], &[2]);
        let mut go = |n, lda, wk: &mut FortranArray<f64>| {
            dsyev(EigJob::Vectors, Uplo::Upper, n, &mut a, lda, &mut w, wk)
                .unwrap_err()
                .info()
        };
        assert_eq!(go(-1, 3, &mut work), -3);
        assert_eq!(go(3, 2, &mut work), -5);
        assert_eq!(go(3, 3, &mut small), -7);
    }
}
