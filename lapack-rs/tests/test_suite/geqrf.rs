//! Unit tests for `geqrf`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    #![allow(clippy::cast_sign_loss, clippy::cast_precision_loss)]

    use fortran_array::prelude::*;
    use lapack_rs::blas::gemm::dgemm;
    use lapack_rs::geqrf::{dgeqrf, dgeqrf_work_size};
    use lapack_rs::larf::dlarf;
    use lapack_rs::options::{Side, Trans};

    /// A deterministic pseudo-random `f64` in roughly `[-2, 2)`, for
    /// building test matrices without an external RNG dependency.
    fn sample(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss)]
        let v = (*seed >> 11) as f64 / (1u64 << 53) as f64;
        v.mul_add(4.0, -2.0)
    }

    /// Rebuilds `A` from `Q*R` and checks it matches the original, for a
    /// given `(m, n)` — the strong structural check this crate has used for
    /// every Householder/QR routine, reused unchanged from `geqr2`'s own
    /// test (`Q = H(1)*H(2)*...*H(k)`, rebuilt by applying `H(k)..H(1)` via
    /// `larf` to the identity).
    fn check_reconstructs(m: i32, n: i32, work_len: usize) {
        let mu = m as usize;
        let nu = n as usize;
        let k = mu.min(nu);

        let mut seed = 42u64;
        let a0: Vec<f64> = (0..mu * nu).map(|_| sample(&mut seed)).collect();

        let mut a = FortranArray::new(&a0, &[mu, nu]);
        let mut tau = FortranArray::new(&vec![0.0_f64; k.max(1)], &[k.max(1)]);
        let mut work = FortranArray::new(&vec![0.0_f64; work_len.max(1)], &[work_len.max(1)]);
        dgeqrf(m, n, &mut a, m, &mut tau, &mut work).unwrap();

        let mut r = vec![0.0_f64; mu * nu];
        for j in 0..nu {
            for i in 0..=j.min(mu - 1) {
                r[j * mu + i] = a.get_data()[j * mu + i];
            }
        }

        let mut q = vec![0.0_f64; mu * mu];
        for i in 0..mu {
            q[i * mu + i] = 1.0;
        }
        let mut q_arr = FortranArray::new(&q, &[mu, mu]);
        let mut work_m = FortranArray::new(&vec![0.0_f64; mu], &[mu]);
        for i in (0..k).rev() {
            let taui = tau.get_data()[i];
            let mut v = vec![0.0_f64; mu];
            v[i] = 1.0;
            v[i + 1..].copy_from_slice(&a.get_data()[i * mu + i + 1..i * mu + mu]);
            let v_arr = FortranArray::new(&v, &[v.len()]);
            dlarf(
                Side::Left,
                m,
                m,
                &v_arr,
                1,
                taui,
                &mut q_arr,
                m,
                &mut work_m,
            )
            .unwrap();
        }

        let r_arr = FortranArray::new(&r, &[mu, nu]);
        let mut a_reconstructed = FortranArray::new(&vec![0.0_f64; mu * nu], &[mu, nu]);
        dgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            m,
            1.0,
            &q_arr,
            m,
            &r_arr,
            m,
            0.0,
            &mut a_reconstructed,
            m,
        )
        .unwrap();

        for (got, want) in a_reconstructed.get_data().iter().zip(a0.iter()) {
            assert!(
                (got - want).abs() < 1e-8,
                "m={m} n={n}: got={got} want={want}"
            );
        }
    }

    /// `ilaenv` returns `NB=32`, `NX=128` for `"DGEQRF"` regardless of size,
    /// so blocking only actually triggers once `k = min(m,n) > 128`. `250`
    /// (square, `> 128`, several multiples of `NB`) is comfortably inside
    /// the blocked path, with a partial final panel (`250 = 7*32 + 26`).
    #[test]
    fn reconstructs_a_from_q_times_r_blocked_path() {
        check_reconstructs(250, 250, 250 * 32);
    }

    /// `m > n`, still comfortably above the blocking crossover.
    #[test]
    fn reconstructs_a_from_q_times_r_blocked_path_tall() {
        check_reconstructs(300, 150, 150 * 32);
    }

    /// `m < n`, above the crossover.
    #[test]
    fn reconstructs_a_from_q_times_r_blocked_path_wide() {
        check_reconstructs(150, 300, 300 * 32);
    }

    /// Well below `NX=128`: the blocked branch is skipped entirely
    /// (`NB.LT.K` and `NX.LT.K` both false), falling straight to `geqr2` on
    /// the whole matrix — the same code path `geqr2`'s own tests exercise,
    /// but reached through `geqrf`'s dispatch logic instead of called
    /// directly.
    #[test]
    fn reconstructs_a_from_q_times_r_unblocked_fallback() {
        check_reconstructs(30, 20, 20);
    }

    /// A `work` buffer too small for the "optimal" `N*NB` forces the
    /// reference's `NB`-reduction branch (`NB = LWORK/LDWORK`, floored by
    /// `NBMIN`) — still must produce a bit-identical (to tolerance)
    /// factorization, just via smaller/more panels.
    #[test]
    fn reconstructs_a_from_q_times_r_undersized_work() {
        check_reconstructs(250, 250, 250 * 4); // NB forced down from 32 to ~4
    }

    /// `m = 0` or `n = 0`: `k = min(m, n) = 0`, a pure no-op.
    #[test]
    fn degenerate_dimensions_are_a_no_op() {
        let mut a = FortranArray::new(&[9.0_f64], &[1, 1]);
        let mut tau = FortranArray::new(&[0.0_f64; 0], &[0]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        dgeqrf(0, 1, &mut a, 1, &mut tau, &mut work).unwrap();
        assert_eq!(a.get_data()[0], 9.0);
    }

    /// Invalid arguments are rejected at the matching 1-based reference
    /// `INFO` position.
    #[test]
    fn rejects_invalid_arguments() {
        let mut a = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut tau = FortranArray::new(&[0.0_f64], &[1]);
        let mut work = FortranArray::new(&[0.0_f64], &[1]);
        assert!(dgeqrf(-1, 1, &mut a, 1, &mut tau, &mut work).is_err());
        assert!(dgeqrf(1, -1, &mut a, 1, &mut tau, &mut work).is_err());
        assert!(dgeqrf(1, 1, &mut a, 0, &mut tau, &mut work).is_err());
    }

    /// `geqrf_work_size` reports `N*NB` for `k > 0`, and `1` for the
    /// degenerate `k = 0` case — matching the reference's `LQUERY` branch.
    #[test]
    fn work_size_matches_the_reference_lquery_formula() {
        assert_eq!(dgeqrf_work_size(0, 5), 1);
        assert_eq!(dgeqrf_work_size(5, 0), 1);
        assert_eq!(dgeqrf_work_size(200, 200), 200 * 32);
    }
}
