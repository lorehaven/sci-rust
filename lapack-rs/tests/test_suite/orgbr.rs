//! Unit tests for `orgbr`: `Q` and `Pᴴ` generated from `gebd2`'s reflectors
//! must be unitary and reproduce `A = Q * B * Pᴴ`; the thin forms must be
//! leading parts of the full ones.

#[cfg(test)]
mod tests {
    use crate::shared::bidiag::{
        C, Mat, adjoint, bidiagonal, colmajor_padded, from_fortran, max_diff, mul, random,
    };
    use fortran_array::prelude::*;
    use lapack_rs::gebd2::{dgebd2, zgebd2};
    use lapack_rs::options::Vect;
    use lapack_rs::orgbr::{dorgbr, zungbr};

    fn eye(n: usize) -> Mat {
        (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            C::new(1.0, 0.0)
                        } else {
                            C::new(0.0, 0.0)
                        }
                    })
                    .collect()
            })
            .collect()
    }

    macro_rules! suite {
        ($modname:ident, $gebd2:ident, $orgbr:ident, $t:ty, $cplx:expr, $from_c:expr, $to_c:expr, $z:expr) => {
            mod $modname {
                use super::*;

                fn fa(data: &[C], shape: &[usize]) -> FortranArray<$t> {
                    let v: Vec<$t> = data.iter().map(|&z| ($from_c)(z)).collect();
                    FortranArray::new(&v, shape)
                }
                fn zeros(len: usize) -> FortranArray<$t> {
                    FortranArray::new(&vec![$z; len], &[len])
                }
                fn realv(len: usize) -> FortranArray<<$t as Scalar>::Real> {
                    FortranArray::new(&vec![Default::default(); len], &[len])
                }

                /// Returns (A, d, e, tauq, taup) after `gebd2`.
                fn reduce(
                    m: usize,
                    n: usize,
                    seed: u64,
                ) -> (
                    Mat,
                    FortranArray<$t>,
                    Vec<f64>,
                    Vec<f64>,
                    FortranArray<$t>,
                    FortranArray<$t>,
                ) {
                    let orig = random(m, n, seed, $cplx);
                    let mut a = fa(&colmajor_padded(&orig, m, n), &[m, n]);
                    let k = m.min(n);
                    let mut d = realv(k);
                    let mut e = realv(k.max(2) - 1);
                    let mut tq = zeros(k);
                    let mut tp = zeros(k);
                    let mut w = zeros(m.max(n));
                    $gebd2(
                        m as i32, n as i32, &mut a, m as i32, &mut d, &mut e, &mut tq, &mut tp,
                        &mut w,
                    )
                    .unwrap();
                    let dv = d.get_data().iter().map(|&x| f64::from(x)).collect();
                    let ev = e.get_data().iter().map(|&x| f64::from(x)).collect();
                    (orig, a, dv, ev, tq, tp)
                }

                /// Generates the full `m x m` Q and `n x n` Pᴴ.
                fn full_qp(
                    a: &FortranArray<$t>,
                    m: usize,
                    n: usize,
                    tq: &FortranArray<$t>,
                    tp: &FortranArray<$t>,
                ) -> (Mat, Mat) {
                    let ac = from_fortran(a, m, n, m, $to_c);
                    let mut aq = fa(&colmajor_padded(&ac, m, m), &[m, m]);
                    let mut w = zeros(m.max(n) * 64);
                    $orgbr(
                        Vect::Q,
                        m as i32,
                        m as i32,
                        n as i32,
                        &mut aq,
                        m as i32,
                        tq,
                        &mut w,
                    )
                    .unwrap();
                    let mut ap = fa(&colmajor_padded(&ac, n, n), &[n, n]);
                    $orgbr(
                        Vect::P,
                        n as i32,
                        n as i32,
                        m as i32,
                        &mut ap,
                        n as i32,
                        tp,
                        &mut w,
                    )
                    .unwrap();
                    (
                        from_fortran(&aq, m, m, m, $to_c),
                        from_fortran(&ap, n, n, n, $to_c),
                    )
                }

                #[test]
                fn full_q_and_pt_reconstruct_a() {
                    for (m, n) in [
                        (5, 5),
                        (7, 4),
                        (4, 7),
                        (1, 1),
                        (3, 1),
                        (1, 3),
                        (6, 2),
                        (2, 6),
                        (30, 20),
                        (20, 30),
                    ] {
                        let (orig, a, d, e, tq, tp) = reduce(m, n, (m * 13 + n) as u64);
                        let (q, pt) = full_qp(&a, m, n, &tq, &tp);
                        let b = bidiagonal(m, n, &d, &e);
                        assert!(
                            max_diff(&mul(&q, &adjoint(&q)), &eye(m)) < 1e-12,
                            "Q unitary {m}x{n}"
                        );
                        assert!(
                            max_diff(&mul(&pt, &adjoint(&pt)), &eye(n)) < 1e-12,
                            "PT unitary {m}x{n}"
                        );
                        let rec = mul(&mul(&q, &b), &pt);
                        assert!(max_diff(&rec, &orig) < 1e-12, "A = Q B PT for {m}x{n}");
                    }
                }

                #[test]
                fn thin_forms_are_leading_parts() {
                    for (m, n) in [(7, 4), (4, 7), (6, 6)] {
                        let (_, a, _, _, tq, tp) = reduce(m, n, (m * 7 + n) as u64);
                        let (q, pt) = full_qp(&a, m, n, &tq, &tp);
                        let ac = from_fortran(&a, m, n, m, $to_c);
                        let mut w = zeros(m.max(n) * 64);
                        if m >= n {
                            // Q thin: m x n, from an m x n array.
                            let mut aq = fa(&colmajor_padded(&ac, m, n), &[m, n]);
                            $orgbr(
                                Vect::Q,
                                m as i32,
                                n as i32,
                                n as i32,
                                &mut aq,
                                m as i32,
                                &tq,
                                &mut w,
                            )
                            .unwrap();
                            let qt = from_fortran(&aq, m, n, m, $to_c);
                            let lead: Mat = q.iter().map(|r| r[..n].to_vec()).collect();
                            assert!(max_diff(&qt, &lead) < 1e-13);
                        }
                        if m <= n {
                            // PT thin: m x n, from an m x n array.
                            let mut ap = fa(&colmajor_padded(&ac, m, n), &[m, n]);
                            $orgbr(
                                Vect::P,
                                m as i32,
                                n as i32,
                                m as i32,
                                &mut ap,
                                m as i32,
                                &tp,
                                &mut w,
                            )
                            .unwrap();
                            let pthin = from_fortran(&ap, m, n, m, $to_c);
                            let lead: Mat = pt[..m].to_vec();
                            assert!(max_diff(&pthin, &lead) < 1e-13);
                        }
                    }
                }

                #[test]
                fn argument_errors() {
                    let mut a = fa(&colmajor_padded(&random(3, 3, 1, false), 3, 3), &[3, 3]);
                    let tau = zeros(3);
                    let mut w = zeros(16);
                    let mut go = |v, m, n, k, lda| {
                        $orgbr(v, m, n, k, &mut a, lda, &tau, &mut w)
                            .unwrap_err()
                            .info()
                    };
                    assert_eq!(go(Vect::Q, -1, 3, 3, 3), -2);
                    assert_eq!(go(Vect::Q, 3, 4, 3, 3), -3);
                    assert_eq!(go(Vect::Q, 3, 1, 3, 3), -3);
                    assert_eq!(go(Vect::P, 4, 3, 3, 4), -3);
                    assert_eq!(go(Vect::Q, 3, 3, -1, 3), -4);
                    assert_eq!(go(Vect::Q, 3, 3, 3, 2), -6);
                }
            }
        };
    }

    suite!(
        real,
        dgebd2,
        dorgbr,
        f64,
        false,
        |z: C| z.re,
        |x: f64| C::new(x, 0.0),
        0.0_f64
    );
    suite!(
        complex,
        zgebd2,
        zungbr,
        C,
        true,
        |z: C| z,
        |x: C| x,
        C::new(0.0, 0.0)
    );
}
