//! Unit tests for `orgl2`/`ungl2`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    #![allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss
    )]

    use fortran_array::prelude::*;
    use lapack_rs::blas::gemm::dgemm;
    use lapack_rs::gelq2::dgelq2;
    use lapack_rs::options::Trans;
    use lapack_rs::orgl2::{dorgl2, sorgl2};

    /// `k = 0`: no reflectors, `Q` is just the leading `m` rows of the
    /// `n` by `n` identity.
    #[test]
    fn k_zero_is_the_identity_rows() {
        let mut a = FortranArray::new(&[9.0_f64; 12], &[3, 4]);
        let tau = FortranArray::new(&[0.0_f64; 0], &[0]);
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        dorgl2(3, 4, 0, &mut a, 3, &tau, &mut work).unwrap();
        // Column-major (3, 4): rows 0..3 of a 4-col identity's first 3 rows.
        let expected = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(a.get_data(), &expected[..]);
    }

    /// `Q` built from a real `gelq2` factorization must be genuinely
    /// orthogonal: `Q * Q^T = I`, checked at several shapes including
    /// `k < m` (exercises the identity-row initialisation).
    #[test]
    fn generated_q_is_orthogonal() {
        for &(m, n, k) in &[(5usize, 5, 5), (4, 6, 4), (2, 6, 2), (8, 8, 8), (5, 7, 3)] {
            let a0: Vec<f64> = (0..(m * n))
                .map(|i| ((i * 37 + 11) % 23) as f64 - 11.0)
                .collect();
            let mut a = FortranArray::new(&a0, &[m, n]);
            let full_k = m.min(n);
            let mut tau = FortranArray::new(&vec![0.0_f64; full_k], &[full_k]);
            let mut work = FortranArray::new(&vec![0.0_f64; m], &[m]);
            dgelq2(m as i32, n as i32, &mut a, m as i32, &mut tau, &mut work).unwrap();

            let kk = k.min(full_k);
            let mut q = a.clone();
            let mut work2 = FortranArray::new(&vec![0.0_f64; m], &[m]);
            dorgl2(
                m as i32, n as i32, kk as i32, &mut q, m as i32, &tau, &mut work2,
            )
            .unwrap();

            let mut qqt = FortranArray::new(&vec![0.0_f64; m * m], &[m, m]);
            dgemm(
                Trans::NoTranspose,
                Trans::Transpose,
                m as i32,
                m as i32,
                n as i32,
                1.0,
                &q,
                m as i32,
                &q,
                m as i32,
                0.0,
                &mut qqt,
                m as i32,
            )
            .unwrap();

            for row in 0..m {
                for col in 0..m {
                    let expect = if row == col { 1.0 } else { 0.0 };
                    let got = qqt.get_data()[col * m + row];
                    assert!(
                        (got - expect).abs() < 1e-9,
                        "Q*Q^T[{row},{col}] = {got}, expected {expect} (m={m} n={n} k={k})"
                    );
                }
            }
        }
    }

    /// Single precision smoke test.
    #[test]
    fn single_precision_smoke_test() {
        let mut a = FortranArray::new(&[4.0_f32, 2.0, 0.0, 3.0], &[2, 2]);
        let tau = FortranArray::new(&[0.5_f32, 0.0], &[2]);
        let mut work = FortranArray::new(&[0.0_f32; 2], &[2]);
        sorgl2(2, 2, 1, &mut a, 2, &tau, &mut work).unwrap();
        assert!(a.get_data().iter().all(|x| x.is_finite()));
    }
}
