//! Unit tests for `ormlq`/`unmlq`.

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
    use lapack_rs::gelqf::dgelqf;
    use lapack_rs::options::{Side, Trans};
    use lapack_rs::orglq::dorglq;
    use lapack_rs::ormlq::dormlq;

    /// `k = 0`: no reflectors at all, `C` is left untouched.
    #[test]
    fn k_zero_is_a_no_op() {
        let mut c = FortranArray::new(&[1.0_f64, 2.0, 3.0, 4.0], &[2, 2]);
        let orig = c.get_data().to_vec();
        let a = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let tau = FortranArray::new(&[0.0_f64; 0], &[0]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dormlq(
            Side::Left,
            Trans::NoTranspose,
            2,
            2,
            0,
            &a,
            2,
            &tau,
            &mut c,
            2,
            &mut work,
        )
        .unwrap();
        assert_eq!(c.get_data(), &orig[..]);
    }

    /// `ormlq`'s blocked application must agree with applying the
    /// *explicitly formed* `nq x nq` `Q` (via `orglq`, already verified
    /// orthogonal against `gelqf` separately) through a plain matrix
    /// multiply — for every `Side`/`Trans` combination, at a size well
    /// above the blocking crossover, so the blocked panel loop (and its
    /// flipped `TRANST`/loop direction relative to `ormqr`) actually runs.
    #[test]
    fn matches_explicit_q_times_c_when_blocked() {
        let nq = 96usize;
        let k = 96usize;
        let a0: Vec<f64> = (0..(nq * nq))
            .map(|i| ((i * 37 + 11) % 23) as f64 - 11.0)
            .collect();
        let mut a = FortranArray::new(&a0, &[nq, nq]);
        let mut tau = FortranArray::new(&vec![0.0_f64; k], &[k]);
        let ws = lapack_rs::gelqf::dgelqf_work_size(nq as i32, nq as i32).max(1) as usize;
        let mut work = FortranArray::new(&vec![0.0_f64; ws], &[ws]);
        dgelqf(nq as i32, nq as i32, &mut a, nq as i32, &mut tau, &mut work).unwrap();

        let mut q = a.clone();
        let ws2 =
            lapack_rs::orglq::dorglq_work_size(nq as i32, nq as i32, k as i32).max(1) as usize;
        let mut work2 = FortranArray::new(&vec![0.0_f64; ws2], &[ws2]);
        dorglq(
            nq as i32, nq as i32, k as i32, &mut q, nq as i32, &tau, &mut work2,
        )
        .unwrap();

        for &side in &[Side::Left, Side::Right] {
            for &trans in &[Trans::NoTranspose, Trans::Transpose] {
                // `C` is always `nq x nq` here since the underlying `Q` was
                // built square (see above), regardless of `side`.
                let (cm, cn) = (nq, nq);
                let c0: Vec<f64> = (0..(cm * cn))
                    .map(|i| ((i * 13 + 5) % 17) as f64 - 8.0)
                    .collect();

                let mut c_orm = FortranArray::new(&c0, &[cm, cn]);
                let mut work3 =
                    FortranArray::new(&vec![0.0_f64; cn.max(cm) * 64], &[cn.max(cm) * 64]);
                dormlq(
                    side, trans, cm as i32, cn as i32, k as i32, &a, nq as i32, &tau, &mut c_orm,
                    cm as i32, &mut work3,
                )
                .unwrap();

                let c_ref = FortranArray::new(&c0, &[cm, cn]);
                let mut out = FortranArray::new(&vec![0.0_f64; cm * cn], &[cm, cn]);
                if side == Side::Left {
                    lapack_rs::blas::gemm::dgemm(
                        trans,
                        Trans::NoTranspose,
                        cm as i32,
                        cn as i32,
                        cm as i32,
                        1.0,
                        &q,
                        nq as i32,
                        &c_ref,
                        cm as i32,
                        0.0,
                        &mut out,
                        cm as i32,
                    )
                    .unwrap();
                } else {
                    lapack_rs::blas::gemm::dgemm(
                        Trans::NoTranspose,
                        trans,
                        cm as i32,
                        cn as i32,
                        cn as i32,
                        1.0,
                        &c_ref,
                        cm as i32,
                        &q,
                        nq as i32,
                        0.0,
                        &mut out,
                        cm as i32,
                    )
                    .unwrap();
                }

                for i in 0..(cm * cn) {
                    let got = c_orm.get_data()[i];
                    let want = out.get_data()[i];
                    assert!(
                        (got - want).abs() < 1e-6,
                        "mismatch at flat index {i}: ormlq={got} explicit={want} (side={side:?} trans={trans:?})"
                    );
                }
            }
        }
    }
}
