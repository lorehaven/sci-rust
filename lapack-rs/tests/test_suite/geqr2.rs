//! Unit tests for `geqr2`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]

    use fortran_array::prelude::*;
    use lapack_rs::blas::gemm::dgemm;
    use lapack_rs::geqr2::dgeqr2;
    use lapack_rs::larf::dlarf;
    use lapack_rs::options::{Side, Trans};

    /// `m=3, n=2`, `A(:,1) = [0, 3, 4]` — a 3-4-5 right triangle, so the
    /// first reflector's `beta`/`tau`/`v` come out exact:
    ///
    /// `alpha=0`, `x=[3,4]`, `norm=sqrt(9+16)=5`. `SIGN(5,0)=5` (Fortran's
    /// `SIGN` treats `0` as non-negative), so `beta=-5`, `tau=(beta-alpha)/
    /// beta=(-5-0)/-5=1`, `v≈x/(alpha-beta)=[3,4]/5≈[0.6,0.8]` (the exact bit
    /// pattern is `larfg`'s own concern — already verified bit-exact against
    /// the reference elsewhere in this crate — so this only checks the
    /// mathematical value to a tight tolerance, not the last bit).
    #[test]
    fn first_reflector_matches_the_345_triangle_by_hand() {
        #[rustfmt::skip]
        let mut a = FortranArray::new(
            &[
                0.0, 3.0, 4.0,
                1.0, 1.0, 1.0,
            ],
            &[3, 2],
        );
        let mut tau = FortranArray::new(&[0.0_f64; 2], &[2]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dgeqr2(3, 2, &mut a, 3, &mut tau, &mut work).unwrap();

        let d = a.get_data();
        assert_eq!(d[0], -5.0); // R(1,1) = beta, exact
        assert!((d[1] - 0.6).abs() < 1e-15); // v_1(2), stored below the diagonal
        assert!((d[2] - 0.8).abs() < 1e-15); // v_1(3)
        assert_eq!(tau.get_data()[0], 1.0);
    }

    /// `A` reconstructs from `Q*R` for a case that runs the full loop
    /// (`m > n`, `k = n = 3`, an asymmetric non-trivial matrix), where `Q` is
    /// rebuilt explicitly from the reflectors (`Q = H(1)*H(2)*...*H(k)`,
    /// applied to the identity via `larf` in *reverse* index order: applying
    /// `H(k)` first, then `H(k-1)`, ..., `H(1)` last, so the left-to-right
    /// accumulation ends up in the reference's stated product order) and `R`
    /// is `A`'s output upper triangle with the strict lower part zeroed.
    #[test]
    #[allow(clippy::cast_sign_loss)]
    fn reconstructs_a_from_q_times_r() {
        #[rustfmt::skip]
        let a0: Vec<f64> = vec![
            2.0, -1.0, 3.0, 0.5,
            1.0, 4.0, -2.0, 1.5,
            -3.0, 2.0, 1.0, -0.5,
        ];
        let (m, n): (i32, i32) = (4, 3);
        let mu = m as usize;
        let nu = n as usize;
        let k = mu.min(nu);

        let mut a = FortranArray::new(&a0, &[mu, nu]);
        let mut tau = FortranArray::new(&vec![0.0_f64; k], &[k]);
        let mut work = FortranArray::new(&vec![0.0_f64; nu], &[nu]);
        dgeqr2(m, n, &mut a, m, &mut tau, &mut work).unwrap();

        // R: upper triangle of the output, zeroed below the diagonal.
        let mut r = vec![0.0_f64; mu * nu];
        for j in 0..nu {
            for i in 0..=j.min(mu - 1) {
                r[j * mu + i] = a.get_data()[j * mu + i];
            }
        }

        // Q: apply H(k)..H(1) (reverse index order) to the identity.
        let mut q = vec![0.0_f64; mu * mu];
        for i in 0..mu {
            q[i * mu + i] = 1.0;
        }
        let mut q_arr = FortranArray::new(&q, &[mu, mu]);
        let mut work_m = FortranArray::new(&vec![0.0_f64; mu], &[mu]);
        for i in (0..k).rev() {
            let taui = tau.get_data()[i];
            // `dlarf` applies to the full m-row `Q`, so `v` needs v(1:i)=0,
            // v(i+1)=1, v(i+2:m) the stored tail — the full length-`m`
            // vector, not just its nonzero suffix.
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

        // A_reconstructed = Q * R.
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
        dgeqr2(0, 1, &mut a, 1, &mut tau, &mut work).unwrap();
        assert_eq!(a.get_data()[0], 9.0);
    }

    /// Invalid arguments are rejected exactly like the reference's `INFO`
    /// checks, at the matching 1-based argument position.
    #[test]
    fn rejects_invalid_arguments() {
        let mut a = FortranArray::new(&[0.0_f64], &[1, 1]);
        let mut tau = FortranArray::new(&[0.0_f64], &[1]);
        let mut work = FortranArray::new(&[0.0_f64], &[1]);
        assert!(dgeqr2(-1, 1, &mut a, 1, &mut tau, &mut work).is_err());
        assert!(dgeqr2(1, -1, &mut a, 1, &mut tau, &mut work).is_err());
        assert!(dgeqr2(2, 1, &mut a, 1, &mut tau, &mut work).is_err()); // lda < m
    }
}
