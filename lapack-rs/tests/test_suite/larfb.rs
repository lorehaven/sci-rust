//! Unit tests for `larfb`. The primary check is a cross-routine consistency
//! test: applying a block of `k` reflectors via `larfb` (using the `T`
//! `larft_lvl2` builds) must match applying each reflector individually via
//! `larf`, since both already have independent bit-exact parity coverage
//! against the reference.

#[cfg(test)]
mod tests {
    #![allow(clippy::cast_possible_truncation)]
    #![allow(clippy::cast_possible_wrap)]
    #![allow(clippy::comparison_chain)]

    use fortran_array::prelude::*;
    use lapack_rs::larf::dlarf;
    use lapack_rs::larfb::dlarfb;
    use lapack_rs::larft_lvl2::dlarft_lvl2;
    use lapack_rs::options::{Direct, Side, Storev, Trans};

    /// A small deterministic LCG, so the test is reproducible.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            #[allow(clippy::cast_precision_loss)]
            let v = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
            v.mul_add(2.0, -1.0)
        }
    }

    #[test]
    fn left_forward_columnwise_matches_sequential_larf() {
        let (m, n, k) = (6usize, 4usize, 3usize);
        let mut rng = Rng(42);

        // Arbitrary reflector vectors (not derived from any QR process —
        // `larfb`'s `H = H(1)...H(k)` identity holds for any `v`/`tau`, so
        // there is no need to construct a genuine panel factorization to
        // exercise it).
        let mut v = vec![0.0_f64; m * k];
        for j in 0..k {
            for i in (j + 1)..m {
                v[j * m + i] = rng.next();
            }
        }
        let tau: Vec<f64> = (0..k).map(|_| rng.next() + 1.0).collect();

        let v_arr = FortranArray::new(&v, &[m, k]);
        let tau_arr = FortranArray::new(&tau, &[k]);
        let mut t_arr = FortranArray::new(&vec![0.0_f64; k * k], &[k, k]);
        dlarft_lvl2(
            Direct::Forward,
            Storev::Columnwise,
            m as i32,
            k as i32,
            &v_arr,
            m as i32,
            &tau_arr,
            &mut t_arr,
            k as i32,
        )
        .unwrap();

        // Apply H to a fresh random C via larfb.
        let c0: Vec<f64> = (0..m * n).map(|_| rng.next()).collect();
        let mut c_block = FortranArray::new(&c0, &[m, n]);
        let mut work = FortranArray::new(&vec![0.0_f64; n * k], &[n, k]);
        dlarfb(
            Side::Left,
            Trans::NoTranspose,
            Direct::Forward,
            Storev::Columnwise,
            m as i32,
            n as i32,
            k as i32,
            &v_arr,
            m as i32,
            &t_arr,
            k as i32,
            &mut c_block,
            m as i32,
            &mut work,
            n as i32,
        )
        .unwrap();

        // Apply H(1)..H(k) sequentially via larf to the same C. `Forward`
        // means `H = H(1)*H(2)*...*H(k)`, so as a matrix product applied to
        // `C`, `H(k)` acts first (rightmost) and `H(1)` last (leftmost).
        let mut c_seq = FortranArray::new(&c0, &[m, n]);
        let mut wk = FortranArray::new(&vec![0.0_f64; n], &[n]);
        for j in (0..k).rev() {
            let vj: Vec<f64> = (0..m)
                .map(|i| {
                    if i == j {
                        1.0
                    } else if i > j {
                        v[j * m + i]
                    } else {
                        0.0
                    }
                })
                .collect();
            let vj_arr = FortranArray::new(&vj, &[m]);
            dlarf(
                Side::Left,
                m as i32,
                n as i32,
                &vj_arr,
                1,
                tau[j],
                &mut c_seq,
                m as i32,
                &mut wk,
            )
            .unwrap();
        }

        for (a, b) in c_block.get_data().iter().zip(c_seq.get_data()) {
            assert!((a - b).abs() < 1e-9, "block={a} sequential={b}");
        }
    }

    #[test]
    fn m_le_zero_is_a_no_op() {
        let v = FortranArray::new(&[1.0_f64], &[1, 1]);
        let t = FortranArray::new(&[1.0_f64], &[1, 1]);
        let mut c = FortranArray::new(&[9.0_f64], &[1, 1]);
        let orig = c.get_data().to_vec();
        let mut work = FortranArray::new(&[0.0_f64], &[1, 1]);
        dlarfb(
            Side::Left,
            Trans::NoTranspose,
            Direct::Forward,
            Storev::Columnwise,
            0,
            1,
            1,
            &v,
            1,
            &t,
            1,
            &mut c,
            1,
            &mut work,
            1,
        )
        .unwrap();
        assert_eq!(c.get_data(), &orig[..]);
    }
}
