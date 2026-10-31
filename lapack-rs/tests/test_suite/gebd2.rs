//! Unit tests for `gebd2`: rebuild `Q`, `B` and `P` from the stored
//! reflectors with dense arithmetic and check `A = Q * B * Pᴴ`.

#[cfg(test)]
mod tests {
    use fortran_array::prelude::*;
    use lapack_rs::gebd2::{dgebd2, sgebd2, zgebd2};
    use num_core::complex::Complex;

    type C = Complex<f64>;
    type Mat = Vec<Vec<C>>;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((*seed >> 33) as f64) / f64::from(1u32 << 31) * 2.0 - 1.0
    }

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

    fn mul(x: &Mat, y: &Mat) -> Mat {
        let (r, k, c) = (x.len(), y.len(), y[0].len());
        let mut o = vec![vec![C::new(0.0, 0.0); c]; r];
        for i in 0..r {
            for j in 0..c {
                for l in 0..k {
                    o[i][j] += x[i][l] * y[l][j];
                }
            }
        }
        o
    }

    /// `I - tau * v * vᴴ`.
    fn reflector(len: usize, tau: C, v: &[C]) -> Mat {
        let mut h = eye(len);
        for i in 0..len {
            for j in 0..len {
                h[i][j] -= tau * v[i] * v[j].conj();
            }
        }
        h
    }

    /// Checks the factorisation held in `a` (column-major `m x n`, leading
    /// dimension `m`) against `orig`.
    fn verify(orig: &Mat, a: &[C], d: &[f64], e: &[f64], tauq: &[C], taup: &[C], conj_u: bool) {
        let (m, n) = (orig.len(), orig[0].len());
        let at = |i: usize, j: usize| a[j * m + i];
        let k = m.min(n);
        let mut q = eye(m);
        let mut p = eye(n);
        for i in 0..k {
            // H(i): v(0..start)=0, v(start)=1, tail from A.
            let qs = if m >= n { i } else { i + 1 };
            if qs < m && !(m < n && i + 1 >= m) {
                let mut v = vec![C::new(0.0, 0.0); m];
                v[qs] = C::new(1.0, 0.0);
                for r in qs + 1..m {
                    v[r] = at(r, i);
                }
                q = mul(&q, &reflector(m, tauq[i], &v));
            }
            let ps = if m >= n { i + 1 } else { i };
            if ps < n && !(m >= n && i + 1 >= n) {
                let mut u = vec![C::new(0.0, 0.0); n];
                u[ps] = C::new(1.0, 0.0);
                for c in ps + 1..n {
                    u[c] = if conj_u { at(i, c).conj() } else { at(i, c) };
                }
                p = mul(&p, &reflector(n, taup[i], &u));
            }
        }
        let mut b = vec![vec![C::new(0.0, 0.0); n]; m];
        for i in 0..k {
            b[i][i] = C::new(d[i], 0.0);
            if i + 1 < k || (m >= n && i + 1 < n) || (m < n && i + 1 < m) {
                if m >= n {
                    b[i][i + 1] = C::new(e[i], 0.0);
                } else {
                    b[i + 1][i] = C::new(e[i], 0.0);
                }
            }
        }
        let ph: Mat = (0..n)
            .map(|i| (0..n).map(|j| p[j][i].conj()).collect())
            .collect();
        let rec = mul(&mul(&q, &b), &ph);
        for i in 0..m {
            for j in 0..n {
                assert!(
                    (rec[i][j] - orig[i][j]).norm() < 1e-12,
                    "({i},{j}): {} vs {}",
                    rec[i][j],
                    orig[i][j]
                );
            }
        }
    }

    fn random(m: usize, n: usize, seed: u64, cplx: bool) -> Mat {
        let mut s = seed;
        (0..m)
            .map(|_| {
                (0..n)
                    .map(|_| C::new(lcg(&mut s), if cplx { lcg(&mut s) } else { 0.0 }))
                    .collect()
            })
            .collect()
    }

    fn colmajor(a: &Mat) -> Vec<C> {
        let (m, n) = (a.len(), a[0].len());
        (0..n)
            .flat_map(|j| (0..m).map(move |i| (i, j)))
            .map(|(i, j)| a[i][j])
            .collect()
    }

    #[test]
    fn real_all_shapes() {
        for (m, n) in [
            (5, 5),
            (7, 4),
            (4, 7),
            (1, 1),
            (3, 1),
            (1, 3),
            (6, 2),
            (2, 6),
        ] {
            let orig = random(m, n, (m * 31 + n) as u64, false);
            let flat: Vec<f64> = colmajor(&orig).iter().map(|z| z.re).collect();
            let k = m.min(n);
            let mut a = FortranArray::new(&flat, &[m, n]);
            let mut d = FortranArray::new(&vec![0.0; k], &[k]);
            let mut e = FortranArray::new(&vec![0.0; k.max(2) - 1], &[k.max(2) - 1]);
            let mut tq = FortranArray::new(&vec![0.0; k], &[k]);
            let mut tp = FortranArray::new(&vec![0.0; k], &[k]);
            let mut w = FortranArray::new(&vec![0.0; m.max(n)], &[m.max(n)]);
            dgebd2(
                m as i32, n as i32, &mut a, m as i32, &mut d, &mut e, &mut tq, &mut tp, &mut w,
            )
            .unwrap();
            let ac: Vec<C> = a.get_data().iter().map(|&x| C::new(x, 0.0)).collect();
            let cv = |v: &FortranArray<f64>| {
                v.get_data()
                    .iter()
                    .map(|&x| C::new(x, 0.0))
                    .collect::<Vec<_>>()
            };
            verify(
                &orig,
                &ac,
                d.get_data(),
                e.get_data(),
                &cv(&tq),
                &cv(&tp),
                false,
            );
        }
    }

    #[test]
    fn complex_all_shapes() {
        for (m, n) in [(5, 5), (7, 4), (4, 7), (1, 3), (3, 1)] {
            let orig = random(m, n, (m * 17 + n) as u64, true);
            let flat = colmajor(&orig);
            let k = m.min(n);
            let mut a = FortranArray::new(&flat, &[m, n]);
            let mut d = FortranArray::new(&vec![0.0; k], &[k]);
            let mut e = FortranArray::new(&vec![0.0; k.max(2) - 1], &[k.max(2) - 1]);
            let z0 = C::new(0.0, 0.0);
            let mut tq = FortranArray::new(&vec![z0; k], &[k]);
            let mut tp = FortranArray::new(&vec![z0; k], &[k]);
            let mut w = FortranArray::new(&vec![z0; m.max(n)], &[m.max(n)]);
            zgebd2(
                m as i32, n as i32, &mut a, m as i32, &mut d, &mut e, &mut tq, &mut tp, &mut w,
            )
            .unwrap();
            verify(
                &orig,
                a.get_data(),
                d.get_data(),
                e.get_data(),
                tq.get_data(),
                tp.get_data(),
                true,
            );
        }
    }

    #[test]
    fn single_precision_runs_and_validates() {
        let mut a = FortranArray::new(&[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0], &[3, 2]);
        let mut d = FortranArray::new(&[0.0_f32; 2], &[2]);
        let mut e = FortranArray::new(&[0.0_f32; 1], &[1]);
        let mut tq = FortranArray::new(&[0.0_f32; 2], &[2]);
        let mut tp = FortranArray::new(&[0.0_f32; 2], &[2]);
        let mut w = FortranArray::new(&[0.0_f32; 3], &[3]);
        sgebd2(3, 2, &mut a, 3, &mut d, &mut e, &mut tq, &mut tp, &mut w).unwrap();
        // |d1| is the norm of the first column.
        let d1: f32 = d[1];
        assert!((d1.abs() - 14.0_f32.sqrt()).abs() < 1e-5);
        assert_eq!(
            sgebd2(-1, 2, &mut a, 3, &mut d, &mut e, &mut tq, &mut tp, &mut w)
                .unwrap_err()
                .info(),
            -1
        );
        assert_eq!(
            sgebd2(3, -1, &mut a, 3, &mut d, &mut e, &mut tq, &mut tp, &mut w)
                .unwrap_err()
                .info(),
            -2
        );
        assert_eq!(
            sgebd2(3, 2, &mut a, 2, &mut d, &mut e, &mut tq, &mut tp, &mut w)
                .unwrap_err()
                .info(),
            -4
        );
    }
}
