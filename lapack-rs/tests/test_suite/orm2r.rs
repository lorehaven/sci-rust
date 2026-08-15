//! Unit tests for `orm2r`/`unm2r`.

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
    use lapack_rs::options::{Side, Trans};
    use lapack_rs::org2r::dorg2r;
    use lapack_rs::orm2r::dorm2r;

    /// `k = 0`: no reflectors at all, `C` is left untouched.
    #[test]
    fn k_zero_is_a_no_op() {
        let mut c = FortranArray::new(&[1.0_f64, 2.0, 3.0, 4.0], &[2, 2]);
        let orig = c.get_data().to_vec();
        let a = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let tau = FortranArray::new(&[0.0_f64; 0], &[0]);
        let mut work = FortranArray::new(&[0.0_f64; 2], &[2]);
        dorm2r(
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

    /// `orm2r`'s incremental reflector application must agree with applying
    /// the *explicitly formed* `m x m` `Q` (via `org2r`, already verified
    /// orthogonal against `geqr2` separately) through a plain matrix
    /// multiply — for every `Side`/`Trans` combination the reference
    /// supports. This checks `orm2r` end-to-end without depending on any
    /// particular internal structure being right, only that the two ways of
    /// applying the same mathematical `Q` produce the same numbers.
    #[test]
    fn matches_explicit_q_times_c() {
        for &(m, n, k) in &[(5usize, 5, 3), (6, 4, 4), (6, 4, 2), (7, 5, 5)] {
            let a0: Vec<f64> = (0..(m * n))
                .map(|i| ((i * 37 + 11) % 23) as f64 - 11.0)
                .collect();
            let mut a = FortranArray::new(&a0, &[m, n]);
            let full_k = m.min(n);
            let mut tau = FortranArray::new(&vec![0.0_f64; full_k], &[full_k]);
            let mut work = FortranArray::new(&vec![0.0_f64; n], &[n]);
            dgeqr2(m as i32, n as i32, &mut a, m as i32, &mut tau, &mut work).unwrap();

            let kk = k.min(full_k);

            // The explicit m x m Q built from the same kk reflectors: pack
            // them into an m x m array (the reference's own convention for
            // "extend to a full square orthogonal factor").
            let mut q = FortranArray::new(&vec![0.0_f64; m * m], &[m, m]);
            for col in 0..kk {
                for row in 0..m {
                    q.get_data_mut()[col * m + row] = a.get_data()[col * m + row];
                }
            }
            let mut workm = FortranArray::new(&vec![0.0_f64; m], &[m]);
            dorg2r(
                m as i32, m as i32, kk as i32, &mut q, m as i32, &tau, &mut workm,
            )
            .unwrap();

            for &side in &[Side::Left, Side::Right] {
                for &trans in &[Trans::NoTranspose, Trans::Transpose] {
                    let (cm, cn) = if side == Side::Left { (m, n) } else { (n, m) };
                    let c0: Vec<f64> = (0..(cm * cn))
                        .map(|i| ((i * 13 + 5) % 17) as f64 - 8.0)
                        .collect();

                    let mut c_orm = FortranArray::new(&c0, &[cm, cn]);
                    let mut work2 = FortranArray::new(&vec![0.0_f64; cn.max(cm)], &[cn.max(cm)]);
                    dorm2r(
                        side, trans, cm as i32, cn as i32, kk as i32, &a, m as i32, &tau,
                        &mut c_orm, cm as i32, &mut work2,
                    )
                    .unwrap();

                    let c_ref = FortranArray::new(&c0, &[cm, cn]);
                    let mut out = FortranArray::new(&vec![0.0_f64; cm * cn], &[cm, cn]);
                    if side == Side::Left {
                        // out = op(Q) * C, Q is m x m == cm x cm.
                        dgemm(
                            trans,
                            Trans::NoTranspose,
                            cm as i32,
                            cn as i32,
                            cm as i32,
                            1.0,
                            &q,
                            m as i32,
                            &c_ref,
                            cm as i32,
                            0.0,
                            &mut out,
                            cm as i32,
                        )
                        .unwrap();
                    } else {
                        // out = C * op(Q), Q is m x m == cn x cn.
                        dgemm(
                            Trans::NoTranspose,
                            trans,
                            cm as i32,
                            cn as i32,
                            cn as i32,
                            1.0,
                            &c_ref,
                            cm as i32,
                            &q,
                            m as i32,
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
                            (got - want).abs() < 1e-8,
                            "mismatch at flat index {i}: orm2r={got} explicit={want} \
                             (m={m} n={n} k={k} side={side:?} trans={trans:?})"
                        );
                    }
                }
            }
        }
    }
}
