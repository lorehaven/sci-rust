//! Unit tests for `gelq2`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::blas::gemm::dgemm;
    use lapack_rs::gelq2::dgelq2;
    use lapack_rs::larf::dlarf;
    use lapack_rs::options::{Side, Trans};

    /// `A` reconstructs from `L*Q` for a case that runs the full loop
    /// (`m < n`, `k = m = 3`, an asymmetric non-trivial matrix), where `Q`
    /// is rebuilt explicitly from the reflectors (`Q = H(k)*...*H(2)*H(1)`,
    /// applied to the identity via `larf` in *forward* index order:
    /// left-multiplying by `H(1)` first, then `H(2)`, ..., `H(k)` last, so
    /// successive left-multiplication accumulates `H(k)*...*H(1)`, the
    /// reference's stated product order) and `L` is `A`'s output lower
    /// triangle (columns `0..m`), zero-extended out to `n` columns for the
    /// `L * Q` product to type-check against the full `n x n` `Q`.
    #[test]
    #[allow(clippy::cast_sign_loss, clippy::needless_range_loop)]
    fn reconstructs_a_from_l_times_q() {
        #[rustfmt::skip]
        let a0: Vec<f64> = vec![
            2.0, 1.0, -3.0,
            -1.0, 4.0, 2.0,
            3.0, -2.0, 1.0,
            0.5, 1.5, -0.5,
        ];
        let (m, n): (i32, i32) = (3, 4);
        let mu = m as usize;
        let nu = n as usize;
        let k = mu.min(nu);

        let mut a = FortranArray::new(&a0, &[mu, nu]);
        let mut tau = FortranArray::new(&vec![0.0_f64; k], &[k]);
        let mut work = FortranArray::new(&vec![0.0_f64; mu], &[mu]);
        dgelq2(m, n, &mut a, m, &mut tau, &mut work).unwrap();

        // L: lower triangle of the output's first `m` columns, zero
        // elsewhere (including the `0` block for columns `m..n`).
        let mut l = vec![0.0_f64; mu * nu];
        for j in 0..mu {
            for i in j..mu {
                l[j * mu + i] = a.get_data()[j * mu + i];
            }
        }

        // Q: apply H(1)..H(k) (forward index order) to the identity.
        let mut q = vec![0.0_f64; nu * nu];
        for i in 0..nu {
            q[i * nu + i] = 1.0;
        }
        let mut q_arr = FortranArray::new(&q, &[nu, nu]);
        let mut work_n = FortranArray::new(&vec![0.0_f64; nu], &[nu]);
        for i in 0..k {
            let taui = tau.get_data()[i];
            // `dlarf` applies to the full n-column `Q`, so `v` needs
            // v(1:i)=0, v(i+1)=1, v(i+2:n) the stored tail -- the full
            // length-`n` vector, not just its nonzero suffix. `H(i)`'s
            // vector lives along row `i` of `A`, not a column.
            let mut v = vec![0.0_f64; nu];
            v[i] = 1.0;
            for c in (i + 1)..nu {
                v[c] = a.get_data()[c * mu + i];
            }
            let v_arr = FortranArray::new(&v, &[v.len()]);
            dlarf(
                Side::Left,
                n,
                n,
                &v_arr,
                1,
                taui,
                &mut q_arr,
                n,
                &mut work_n,
            )
            .unwrap();
        }

        // A_reconstructed = L * Q.
        let l_arr = FortranArray::new(&l, &[mu, nu]);
        let mut a_reconstructed = FortranArray::new(&vec![0.0_f64; mu * nu], &[mu, nu]);
        dgemm(
            Trans::NoTranspose,
            Trans::NoTranspose,
            m,
            n,
            n,
            1.0,
            &l_arr,
            m,
            &q_arr,
            n,
            0.0,
            &mut a_reconstructed,
            m,
        )
        .unwrap();

        for (got, want) in a_reconstructed.get_data().iter().zip(a0.iter()) {
            assert!((got - want).abs() < 1e-10, "got={got} want={want}");
        }
    }

    /// `m = 0` or `n = 0`: the loop bound `k = min(m, n)` is `0`, so nothing
    /// is touched — a pure no-op, not a special case in the translation.
    #[test]
    fn degenerate_dimensions_are_a_no_op() {
        let mut a = FortranArray::new(&[9.0_f64], &[1, 1]);
        let mut tau = FortranArray::new(&[0.0_f64; 0], &[0]);
        let mut work = FortranArray::new(&[0.0_f64; 1], &[1]);
        dgelq2(0, 1, &mut a, 1, &mut tau, &mut work).unwrap();
        assert_eq!(a.get_data()[0], 9.0);
    }

    /// Invalid arguments are rejected exactly like the reference's `INFO`
    /// checks, at the matching 1-based argument position.
    #[test]
    fn rejects_invalid_arguments() {
        let mut a = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut tau = FortranArray::new(&[0.0_f64], &[1]);
        let mut work = FortranArray::new(&[0.0_f64], &[1]);
        assert!(dgelq2(-1, 1, &mut a, 1, &mut tau, &mut work).is_err());
        assert!(dgelq2(1, -1, &mut a, 1, &mut tau, &mut work).is_err());
        assert!(dgelq2(2, 1, &mut a, 1, &mut tau, &mut work).is_err()); // lda < m
    }
}
