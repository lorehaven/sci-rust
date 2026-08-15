//! Unit tests for `orglq`/`unglq`.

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
    use lapack_rs::gelqf::dgelqf;
    use lapack_rs::options::Trans;
    use lapack_rs::orglq::{dorglq, dorglq_work_size};

    /// `k = 0`: no reflectors at all, so `Q` is just the leading `m` rows of
    /// the `n` by `n` identity — same as `orgl2`'s own `k = 0` case,
    /// exercised through the blocked entry point instead.
    #[test]
    fn k_zero_is_the_identity_rows() {
        let mut a = FortranArray::new(&[9.0_f64; 12], &[3, 4]);
        let tau = FortranArray::new(&[0.0_f64; 0], &[0]);
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        dorglq(3, 4, 0, &mut a, 3, &tau, &mut work).unwrap();
        // Row-major identity read out of column-major storage: row i, col i
        // is 1.0 for i < m, everything else 0.0.
        let expected = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(a.get_data(), &expected[..]);
    }

    /// A `Q` built by `orglq` from a real `gelqf` factorization must be
    /// genuinely orthogonal — with orthonormal *rows* this time
    /// (`Q * Q^T = I`, the `m` by `m` identity, not `Q^T * Q`) — at sizes
    /// comfortably above a few multiples of `ilaenv`'s block size for
    /// `"DORGLQ"` to actually force the blocked panel loop.
    #[test]
    fn generated_q_is_orthogonal_when_blocked() {
        let nb = lapack_rs::ilaenv::ilaenv(1, "DORGLQ", " ", 200, 200, 200, -1);
        for &(m, n, k) in &[(200usize, 200, 200), (150, 200, 100), (96, 128, 96)] {
            assert!(
                m > nb as usize * 2,
                "test shape too small to exercise the blocked path (m={m}, nb={nb})"
            );
            let a0: Vec<f64> = (0..(m * n))
                .map(|i| ((i * 37 + 11) % 23) as f64 - 11.0)
                .collect();
            let mut a = FortranArray::new(&a0, &[m, n]);
            let full_k = m.min(n);
            let mut tau = FortranArray::new(&vec![0.0_f64; full_k], &[full_k]);
            let ws = lapack_rs::gelqf::dgelqf_work_size(m as i32, n as i32).max(1) as usize;
            let mut work = FortranArray::new(&vec![0.0_f64; ws], &[ws]);
            dgelqf(m as i32, n as i32, &mut a, m as i32, &mut tau, &mut work).unwrap();

            let kk = k.min(full_k);
            let ws2 = dorglq_work_size(m as i32, n as i32, kk as i32).max(1) as usize;
            let mut work2 = FortranArray::new(&vec![0.0_f64; ws2], &[ws2]);
            dorglq(
                m as i32, n as i32, kk as i32, &mut a, m as i32, &tau, &mut work2,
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
                &a,
                m as i32,
                &a,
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
                        (got - expect).abs() < 1e-8,
                        "Q*Q^T[{row},{col}] = {got}, expected {expect} (m={m} n={n} k={k})"
                    );
                }
            }
        }
    }
}
