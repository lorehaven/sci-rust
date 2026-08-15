//! Unit tests for `orgqr`/`ungqr`.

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
    use lapack_rs::geqrf::dgeqrf;
    use lapack_rs::options::Trans;
    use lapack_rs::orgqr::{dorgqr, dorgqr_work_size};

    /// `k = 0`: no reflectors at all, so `Q` is just the leading `n` columns
    /// of the `m` by `m` identity — same as `org2r`'s own `k = 0` case,
    /// exercised through the blocked entry point instead.
    #[test]
    fn k_zero_is_the_identity_columns() {
        let mut a = FortranArray::new(&[9.0_f64; 12], &[4, 3]);
        let tau = FortranArray::new(&[0.0_f64; 0], &[0]);
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        dorgqr(4, 3, 0, &mut a, 4, &tau, &mut work).unwrap();
        let expected = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        assert_eq!(a.get_data(), &expected[..]);
    }

    /// A `Q` built by `orgqr` from a real `geqrf` factorization must be
    /// genuinely orthogonal (`Q^T * Q = I`), at sizes comfortably above a
    /// few multiples of `ilaenv`'s block size for `"DORGQR"` — large enough
    /// to actually force the blocked panel loop, not just the unblocked
    /// `kk == 0` fallback.
    #[test]
    fn generated_q_is_orthogonal_when_blocked() {
        let nb = lapack_rs::ilaenv::ilaenv(1, "DORGQR", " ", 200, 200, 200, -1);
        for &(m, n, k) in &[(200usize, 200, 200), (200, 150, 100), (128, 96, 96)] {
            assert!(
                n > nb as usize * 2,
                "test shape too small to exercise the blocked path (n={n}, nb={nb})"
            );
            let a0: Vec<f64> = (0..(m * n))
                .map(|i| ((i * 37 + 11) % 23) as f64 - 11.0)
                .collect();
            let mut a = FortranArray::new(&a0, &[m, n]);
            let full_k = m.min(n);
            let mut tau = FortranArray::new(&vec![0.0_f64; full_k], &[full_k]);
            let ws = lapack_rs::geqrf::dgeqrf_work_size(m as i32, n as i32).max(1) as usize;
            let mut work = FortranArray::new(&vec![0.0_f64; ws], &[ws]);
            dgeqrf(m as i32, n as i32, &mut a, m as i32, &mut tau, &mut work).unwrap();

            let kk = k.min(full_k);
            let ws2 = dorgqr_work_size(m as i32, n as i32, kk as i32).max(1) as usize;
            let mut work2 = FortranArray::new(&vec![0.0_f64; ws2], &[ws2]);
            dorgqr(
                m as i32, n as i32, kk as i32, &mut a, m as i32, &tau, &mut work2,
            )
            .unwrap();

            let mut qtq = FortranArray::new(&vec![0.0_f64; n * n], &[n, n]);
            dgemm(
                Trans::Transpose,
                Trans::NoTranspose,
                n as i32,
                n as i32,
                m as i32,
                1.0,
                &a,
                m as i32,
                &a,
                m as i32,
                0.0,
                &mut qtq,
                n as i32,
            )
            .unwrap();

            for row in 0..n {
                for col in 0..n {
                    let expect = if row == col { 1.0 } else { 0.0 };
                    let got = qtq.get_data()[col * n + row];
                    assert!(
                        (got - expect).abs() < 1e-8,
                        "Q^T*Q[{row},{col}] = {got}, expected {expect} (m={m} n={n} k={k})"
                    );
                }
            }
        }
    }
}
