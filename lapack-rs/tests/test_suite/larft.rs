//! Unit tests for `larft`.

#[cfg(test)]
mod tests {
    #![allow(clippy::float_cmp)]
    #![allow(clippy::cast_possible_truncation)]
    #![allow(clippy::cast_possible_wrap)]
    #![allow(clippy::cast_sign_loss)]
    #![allow(clippy::suboptimal_flops)]

    use fortran_array::prelude::*;
    use lapack_rs::larf::dlarf;
    use lapack_rs::larft::dlarft;
    use lapack_rs::larft_lvl2::dlarft_lvl2;
    use lapack_rs::options::{Direct, Side, Storev};

    /// `k = 1` is a base case handled by `larft` itself (before it ever
    /// computes `NX` or delegates to `larft_lvl2`): `T` is always `[tau(1)]`.
    #[test]
    fn k_equals_one_is_just_tau() {
        let v = FortranArray::new(&[1.0_f64, 2.0, 3.0, 4.0, 5.0], &[5, 1]);
        let tau = FortranArray::new(&[7.0_f64], &[1]);
        let mut t = FortranArray::new(&[0.0_f64], &[1, 1]);
        dlarft(
            Direct::Forward,
            Storev::Columnwise,
            5,
            1,
            &v,
            5,
            &tau,
            &mut t,
            1,
        )
        .unwrap();
        assert_eq!(t.get_data()[0], 7.0);
    }

    /// `n = 1` is likewise a base case, regardless of `k`.
    #[test]
    fn n_equals_one_is_just_tau() {
        let v = FortranArray::new(&[9.0_f64], &[1, 1]);
        let tau = FortranArray::new(&[3.0_f64], &[1]);
        let mut t = FortranArray::new(&[0.0_f64], &[1, 1]);
        dlarft(
            Direct::Forward,
            Storev::Columnwise,
            1,
            1,
            &v,
            1,
            &tau,
            &mut t,
            1,
        )
        .unwrap();
        assert_eq!(t.get_data()[0], 3.0);
    }

    /// Below `ilaenv`'s crossover (`NX = 64` for `"DLARFT"`, confirmed by
    /// reading `ilaenv`'s `"LA"`/`"RFT"` branch), `larft` is a pure
    /// passthrough to `larft_lvl2` — so on identical input the two must
    /// produce *bit-identical* `T`, not just numerically close ones.
    #[test]
    fn below_crossover_matches_larft_lvl2_exactly() {
        for &direct in &[Direct::Forward, Direct::Backward] {
            for &storev in &[Storev::Columnwise, Storev::Rowwise] {
                let (n, k) = (12, 5);
                let ldv = if storev == Storev::Columnwise { n } else { k };
                let vcols = if storev == Storev::Columnwise { k } else { n };
                let v_data: Vec<f64> = (0..(ldv * vcols))
                    .map(|i| f64::from(i) * 0.37 - 3.1)
                    .collect();
                let tau_data: Vec<f64> = (0..k).map(|i| f64::from(i) * 0.21 + 0.5).collect();

                let v = FortranArray::new(&v_data, &[ldv as usize, vcols as usize]);
                let tau = FortranArray::new(&tau_data, &[k as usize]);

                let mut t_direct =
                    FortranArray::new(&vec![0.0_f64; (k * k) as usize], &[k as usize, k as usize]);
                dlarft_lvl2(direct, storev, n, k, &v, ldv, &tau, &mut t_direct, k).unwrap();

                let mut t_larft =
                    FortranArray::new(&vec![0.0_f64; (k * k) as usize], &[k as usize, k as usize]);
                dlarft(direct, storev, n, k, &v, ldv, &tau, &mut t_larft, k).unwrap();

                assert_eq!(
                    t_direct.get_data(),
                    t_larft.get_data(),
                    "direct={direct:?} storev={storev:?}"
                );
            }
        }
    }

    /// Above the crossover, `larft` genuinely recurses (split, build each
    /// half, combine). Cross-checked mathematically rather than bit-for-bit
    /// (the recursive combine and `larft_lvl2`'s direct accumulation are
    /// different algorithms, so they aren't expected to round identically):
    /// build `k = 80` *genuine* Householder reflector vectors (`Forward`/
    /// `Columnwise` storage — column `j` zero above its own diagonal, `1` on
    /// it, `dlarfg`'s output tail below), each independently derived via
    /// `dlarfg` from its own random length-`(n-j)` vector. Each is
    /// individually norm-preserving, which keeps `T` (and every intermediate
    /// product below) at a sane magnitude — unlike arbitrary/unnormalized
    /// vectors, which this session's first attempt at this test found
    /// compound into ~1e28-magnitude entries after 80 reflectors, an
    /// amplification that made an absolute tolerance meaningless (the two
    /// algorithms agreed to relative machine epsilon throughout, but that's
    /// invisible next to values that large). The `T`-factor identity itself
    /// — `H = product of (I - tau_i v_i v_i^T) = I - V*T*V^T` — is a purely
    /// algebraic fact about *any* valid reflector vectors, not something
    /// that requires them to come from reducing a shared matrix, so
    /// generating them independently like this is still a faithful check.
    #[test]
    fn above_crossover_recursion_matches_sequential_larf_application() {
        let n = 90;
        let k = 80; // > NX = 64, forces at least one recursive split
        let mut rng_state = 12_345_u64;
        let mut next = || {
            rng_state = rng_state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            #[allow(clippy::cast_precision_loss)]
            let v = ((rng_state >> 11) as f64 / (1_u64 << 53) as f64).mul_add(2.0, -1.0);
            v
        };

        let mut v_data = vec![0.0_f64; n * k];
        let mut tau_data = vec![0.0_f64; k];
        for j in 0..k {
            let len = n - j;
            let mut alpha = next();
            let mut tail_data: Vec<f64> = (0..len - 1).map(|_| next()).collect();
            let mut tail = FortranArray::new(&tail_data, &[len - 1]);
            let mut tau = 0.0_f64;
            lapack_rs::larfg::dlarfg(len as i32, &mut alpha, &mut tail, 1, &mut tau);
            tail_data.copy_from_slice(tail.get_data());

            v_data[j * n + j] = 1.0;
            v_data[j * n + j + 1..j * n + n].copy_from_slice(&tail_data);
            tau_data[j] = tau;
        }

        let v = FortranArray::new(&v_data, &[n, k]);
        let tau = FortranArray::new(&tau_data, &[k]);
        let mut t = FortranArray::new(&vec![0.0_f64; k * k], &[k, k]);
        dlarft(
            Direct::Forward,
            Storev::Columnwise,
            n as i32,
            k as i32,
            &v,
            n as i32,
            &tau,
            &mut t,
            k as i32,
        )
        .unwrap();

        // Diagonal of T must be TAU, and T must be upper triangular (the
        // routine's own documented contract).
        for (j, &tau_j) in tau_data.iter().enumerate() {
            assert_eq!(t.get_data()[j * k + j], tau_j);
            for i in (j + 1)..k {
                assert_eq!(
                    t.get_data()[j * k + i],
                    0.0,
                    "T not upper triangular at ({i},{j})"
                );
            }
        }

        // Apply H = I - V*T*V^T to a probe vector two ways: once via the
        // recursively-built T (through two GEMVs), once by applying the k
        // reflectors sequentially via `dlarf`. Both read the same V/TAU;
        // only the *application* method differs.
        let mut probe = vec![0.0_f64; n];
        for x in &mut probe {
            *x = next();
        }

        // Sequential application: H = H(1) H(2) ... H(k) applied to a vector
        // is H(1)*(H(2)*(...*(H(k)*x))) — H(k) innermost/first, H(1) applied
        // last — so the loop runs *backward*; forward would instead compute
        // H(k-1)*...*H(1)*H(0)*x, the wrong composition order.
        let mut c_seq = FortranArray::new(&probe, &[n, 1]);
        let mut work1 = FortranArray::new(&[0.0_f64], &[1]);
        for j in (0..k).rev() {
            let v_col = FortranArray::new(&v_data[j * n..(j + 1) * n], &[n]);
            dlarf(
                Side::Left,
                n as i32,
                1,
                &v_col,
                1,
                tau_data[j],
                &mut c_seq,
                n as i32,
                &mut work1,
            )
            .unwrap();
        }

        // Block application via T: w = V^T * probe; probe -= V * (T * w).
        let mut w = FortranArray::new(&vec![0.0_f64; k], &[k]);
        lapack_rs::blas::gemv::dgemv(
            lapack_rs::options::Trans::Transpose,
            n as i32,
            k as i32,
            1.0,
            &v,
            n as i32,
            &FortranArray::new(&probe, &[n]),
            1,
            0.0,
            &mut w,
            1,
        )
        .unwrap();
        let mut tw = FortranArray::new(&vec![0.0_f64; k], &[k]);
        lapack_rs::blas::gemv::dgemv(
            lapack_rs::options::Trans::NoTranspose,
            k as i32,
            k as i32,
            1.0,
            &t,
            k as i32,
            &w,
            1,
            0.0,
            &mut tw,
            1,
        )
        .unwrap();
        let mut c_block = FortranArray::new(&probe, &[n]);
        lapack_rs::blas::gemv::dgemv(
            lapack_rs::options::Trans::NoTranspose,
            n as i32,
            k as i32,
            -1.0,
            &v,
            n as i32,
            &tw,
            1,
            1.0,
            &mut c_block,
            1,
        )
        .unwrap();

        for (i, (&seq, &block)) in c_seq
            .get_data()
            .iter()
            .zip(c_block.get_data().iter())
            .enumerate()
        {
            assert!(
                (seq - block).abs() < 1e-8,
                "mismatch at {i}: seq={seq} block={block}"
            );
        }
    }
}
