//! Unit tests for `lasr`: all twelve side/pivot/direction combinations are
//! checked against an independent dense computation (explicit rotation
//! matrices multiplied in the documented order).

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::lasr::{clasr, dlasr, slasr};
    use lapack_rs::options::{Direct, Pivot, Side};

    type Mat = Vec<Vec<f64>>;

    fn matmul(x: &Mat, y: &Mat) -> Mat {
        let (r, k, c) = (x.len(), y.len(), y[0].len());
        let mut out = vec![vec![0.0; c]; r];
        for i in 0..r {
            for j in 0..c {
                for l in 0..k {
                    out[i][j] += x[i][l] * y[l][j];
                }
            }
        }
        out
    }

    fn transpose(x: &Mat) -> Mat {
        (0..x[0].len())
            .map(|j| x.iter().map(|row| row[j]).collect())
            .collect()
    }

    /// Rotation `k` (1-based) as a `z x z` matrix acting in plane `(p, q)`.
    fn rotation(z: usize, p: usize, q: usize, c: f64, s: f64) -> Mat {
        let mut g: Mat = (0..z)
            .map(|i| (0..z).map(|j| f64::from(u8::from(i == j))).collect())
            .collect();
        g[p][p] = c;
        g[p][q] = s;
        g[q][p] = -s;
        g[q][q] = c;
        g
    }

    fn reference(side: Side, pivot: Pivot, direct: Direct, a: &Mat, cs: &[(f64, f64)]) -> Mat {
        let (m, n) = (a.len(), a[0].len());
        let z = if side == Side::Left { m } else { n };
        let mut order: Vec<usize> = (1..z).collect();
        if direct == Direct::Backward {
            order.reverse();
        }
        let mut out = a.clone();
        for k in order {
            let (p, q) = match pivot {
                Pivot::Variable => (k - 1, k),
                Pivot::Top => (0, k),
                Pivot::Bottom => (k - 1, z - 1),
            };
            let (c, s) = cs[k - 1];
            let g = rotation(z, p, q, c, s);
            out = match side {
                Side::Left => matmul(&g, &out),
                Side::Right => matmul(&out, &transpose(&g)),
            };
        }
        out
    }

    fn rotations(count: usize) -> Vec<(f64, f64)> {
        (0..count)
            .map(|i| {
                let t = 0.3 + 0.41 * i as f64;
                (t.cos(), t.sin())
            })
            .collect()
    }

    #[test]
    fn all_twelve_combinations_match_dense_reference() {
        let (m, n) = (4usize, 5usize);
        let a: Mat = (0..m)
            .map(|i| (0..n).map(|j| (1 + i * n + j) as f64 * 0.5 - 3.0).collect())
            .collect();
        for side in [Side::Left, Side::Right] {
            for pivot in [Pivot::Variable, Pivot::Top, Pivot::Bottom] {
                for direct in [Direct::Forward, Direct::Backward] {
                    let z = if side == Side::Left { m } else { n };
                    let cs = rotations(z - 1);
                    let c =
                        FortranArray::new(&cs.iter().map(|x| x.0).collect::<Vec<_>>(), &[z - 1]);
                    let s =
                        FortranArray::new(&cs.iter().map(|x| x.1).collect::<Vec<_>>(), &[z - 1]);
                    let flat: Vec<f64> = (0..n)
                        .flat_map(|j| (0..m).map(move |i| (i, j)))
                        .map(|(i, j)| a[i][j])
                        .collect();
                    let mut fa = FortranArray::new(&flat, &[m, n]);
                    dlasr(
                        side, pivot, direct, m as i32, n as i32, &c, &s, &mut fa, m as i32,
                    )
                    .unwrap();
                    let want = reference(side, pivot, direct, &a, &cs);
                    for i in 0..m {
                        for j in 0..n {
                            let got: f64 = fa[(i as i32 + 1, j as i32 + 1)];
                            assert!(
                                (got - want[i][j]).abs() < 1e-12,
                                "{side:?} {pivot:?} {direct:?} ({i},{j}): {got} vs {}",
                                want[i][j]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn identity_rotations_are_skipped() {
        let c = FortranArray::new(&[1.0_f64, 1.0], &[2]);
        let s = FortranArray::new(&[0.0_f64, 0.0], &[2]);
        let mut a = FortranArray::new(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0_f64], &[3, 2]);
        dlasr(
            Side::Left,
            Pivot::Variable,
            Direct::Forward,
            3,
            2,
            &c,
            &s,
            &mut a,
            3,
        )
        .unwrap();
        assert_eq!(a.get_data(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    #[test]
    fn complex_and_single_apply_real_rotation_to_both_parts() {
        let c = FortranArray::new(&[0.0_f32], &[1]);
        let s = FortranArray::new(&[1.0_f32], &[1]);
        // 90-degree rotation on rows: [r0; r1] -> [r1; -r0].
        let mut a = FortranArray::new(
            &[
                num_core::complex::Complex::new(1.0_f32, 2.0),
                num_core::complex::Complex::new(3.0, 4.0),
            ],
            &[2, 1],
        );
        clasr(
            Side::Left,
            Pivot::Variable,
            Direct::Forward,
            2,
            1,
            &c,
            &s,
            &mut a,
            2,
        )
        .unwrap();
        assert_eq!(a[(1, 1)], num_core::complex::Complex::new(3.0_f32, 4.0));
        assert_eq!(a[(2, 1)], num_core::complex::Complex::new(-1.0_f32, -2.0));

        let mut r = FortranArray::new(&[1.0_f32, 3.0], &[2, 1]);
        slasr(
            Side::Left,
            Pivot::Variable,
            Direct::Forward,
            2,
            1,
            &c,
            &s,
            &mut r,
            2,
        )
        .unwrap();
        assert_eq!(r.get_data(), &[3.0, -1.0]);
    }

    #[test]
    fn argument_errors() {
        let c = FortranArray::new(&[1.0_f64], &[1]);
        let s = FortranArray::new(&[0.0_f64], &[1]);
        let mut a = FortranArray::new(&[0.0_f64; 4], &[2, 2]);
        let f = |m, n, lda, a: &mut FortranArray<f64>| {
            dlasr(
                Side::Left,
                Pivot::Variable,
                Direct::Forward,
                m,
                n,
                &c,
                &s,
                a,
                lda,
            )
            .unwrap_err()
            .info()
        };
        assert_eq!(f(-1, 2, 2, &mut a), -4);
        assert_eq!(f(2, -1, 2, &mut a), -5);
        assert_eq!(f(2, 2, 1, &mut a), -9);
    }
}
