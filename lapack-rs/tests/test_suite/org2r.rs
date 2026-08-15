//! Unit tests for `org2r`/`ung2r`.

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
    use lapack_rs::geqr2::dgeqr2;
    use lapack_rs::options::Trans;
    use lapack_rs::org2r::{dorg2r, sorg2r};

    /// `m = n = k = 1`: `H(1) = I - tau*v*v^T` with `v = [1]` (no tail), so
    /// `Q = [1 - tau]` — matches the reference's own `A(I,I) = ONE - TAU(I)`
    /// literally, with nothing else in the algorithm reachable at this size.
    #[test]
    fn one_by_one_is_one_minus_tau() {
        let mut a = FortranArray::new(&[0.0_f64], &[1, 1]);
        let tau = FortranArray::new(&[0.37_f64], &[1]);
        let mut work = FortranArray::new(&[0.0_f64], &[1]);
        dorg2r(1, 1, 1, &mut a, 1, &tau, &mut work).unwrap();
        assert_eq!(a.get_data()[0], 1.0 - 0.37);
    }

    /// `k = 0`: no reflectors at all, so `Q` is just the leading `n` columns
    /// of the `m` by `m` identity.
    #[test]
    fn k_zero_is_the_identity_columns() {
        let mut a = FortranArray::new(&[9.0_f64; 12], &[4, 3]);
        let tau = FortranArray::new(&[0.0_f64; 0], &[0]);
        let mut work = FortranArray::new(&[0.0_f64; 3], &[3]);
        dorg2r(4, 3, 0, &mut a, 4, &tau, &mut work).unwrap();
        let expected = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0];
        assert_eq!(a.get_data(), &expected[..]);
    }

    /// A `Q` built from a real `geqr2` factorization must be genuinely
    /// orthogonal: `Q^T * Q = I`. This is a much stronger check than
    /// hand-tracing individual entries for anything past the trivial cases
    /// above, and doesn't depend on `org2r`'s own internals being right in
    /// any particular way, only on the algebraic identity holding.
    #[test]
    fn generated_q_is_orthogonal() {
        for &(m, n, k) in &[(5usize, 5, 5), (6, 4, 4), (6, 4, 3), (8, 8, 8), (7, 5, 2)] {
            let a0: Vec<f64> = (0..(m * n))
                .map(|i| ((i * 37 + 11) % 23) as f64 - 11.0)
                .collect();
            let mut a = FortranArray::new(&a0, &[m, n]);
            // `geqr2` always factors `min(m, n)` columns; `tau` must be
            // sized for that, independent of how many of those reflectors
            // `org2r`'s own `k` below asks to actually build `Q` from.
            let full_k = m.min(n);
            let mut tau = FortranArray::new(&vec![0.0_f64; full_k], &[full_k]);
            let mut work = FortranArray::new(&vec![0.0_f64; n], &[n]);
            dgeqr2(m as i32, n as i32, &mut a, m as i32, &mut tau, &mut work).unwrap();

            let kk = k.min(n).min(m);
            let mut q = a.clone();
            let mut work2 = FortranArray::new(&vec![0.0_f64; n], &[n]);
            dorg2r(
                m as i32, n as i32, kk as i32, &mut q, m as i32, &tau, &mut work2,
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
                &q,
                m as i32,
                &q,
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
                        (got - expect).abs() < 1e-9,
                        "Q^T*Q[{row},{col}] = {got}, expected {expect} (m={m} n={n} k={k})"
                    );
                }
            }
        }
    }

    /// Single precision generates the same shape of result (looser
    /// tolerance) — a light cross-precision sanity check, not a substitute
    /// for the `f64` orthogonality sweep above.
    #[test]
    fn single_precision_smoke_test() {
        let mut a = FortranArray::new(&[4.0_f32, 2.0, 0.0, 3.0], &[2, 2]);
        let tau = FortranArray::new(&[0.5_f32, 0.0], &[2]);
        let mut work = FortranArray::new(&[0.0_f32; 2], &[2]);
        sorg2r(2, 2, 1, &mut a, 2, &tau, &mut work).unwrap();
        assert!(a.get_data().iter().all(|x| x.is_finite()));
    }
}
