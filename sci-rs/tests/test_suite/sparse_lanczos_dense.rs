//! `eigsh` and `svds` (the Lanczos process that goes on instead of starting again, the partial-sum dot product) against the dense
//! `eigh` and `svdvals` of the same matrix: the eigenvalues to a relative 1e-9, the eigenvectors by their residuals.

#![allow(clippy::needless_range_loop)]

use num_rs::ndarray::NdArray;
use sci_rs::linalg::{eigh, svdvals};
use sci_rs::sparse::CsrMatrix;
use sci_rs::sparse::{Which, eigsh, svds};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
    fn unit(&mut self) -> f64 {
        (self.next() % 2_000_001) as f64 / 1_000_000.0 - 1.0
    }
}

/// A symmetric matrix of the given density, the diagonal spread so that the spectrum is not clustered at one point.
fn symmetric(n: usize, density: u64, seed: u64) -> Vec<Vec<f64>> {
    let mut r = Lcg(seed);
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        a[i][i] = r.unit() * 4.0 + (i as f64) * 0.05;
        for j in 0..i {
            if r.next() % 100 < density {
                let v = r.unit();
                a[i][j] = v;
                a[j][i] = v;
            }
        }
    }
    a
}

fn flat(a: &[Vec<f64>]) -> NdArray<f64> {
    let (m, n) = (a.len(), a[0].len());
    NdArray::from_vec(a.iter().flatten().copied().collect(), &[m, n]).expect("shape")
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn expected(all: &[f64], k: usize, which: Which) -> Vec<f64> {
    let mut v = all.to_vec();
    match which {
        Which::LargestAlgebraic => v.sort_by(|a, b| b.total_cmp(a)),
        Which::SmallestAlgebraic => v.sort_by(f64::total_cmp),
        Which::LargestMagnitude => v.sort_by(|a, b| b.abs().total_cmp(&a.abs())),
    }
    v.truncate(k);
    v.sort_by(f64::total_cmp);
    v
}

#[test]
fn eigsh_matches_dense_eigh_values_and_has_small_residuals() {
    for (si, &(n, density)) in [(12, 40), (25, 20), (60, 8), (150, 4), (300, 2)]
        .iter()
        .enumerate()
    {
        let dense = symmetric(n, density, 17 + si as u64);
        let (w, _) = eigh(&flat(&dense), false).expect("eigh");
        let all = w.to_vec();
        let scale = all.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let csr = CsrMatrix::from_dense(&dense);
        for k in [1, 2, 4, 6] {
            if k >= n {
                continue;
            }
            for which in [
                Which::LargestAlgebraic,
                Which::SmallestAlgebraic,
                Which::LargestMagnitude,
            ] {
                let what = format!("n={n} k={k} {which:?}");
                let r = eigsh(&csr, k, which, 1e-12).expect("eigsh");
                let want = expected(&all, k, which);
                assert_eq!(r.values.len(), k, "{what}");
                for (g, w) in r.values.iter().zip(&want) {
                    // relative to the eigenvalue, but not below a thousandth of the spectral radius (an eigenvalue near zero)
                    let tol = 1e-9 * w.abs().max(1e-3 * scale);
                    assert!((g - w).abs() <= tol, "{what}: {g} against {w}");
                }
                assert!(
                    r.values.windows(2).all(|p| p[0] <= p[1]),
                    "{what}: ascending"
                );
                assert_eq!(r.vectors.len(), n, "{what}");
                for (j, &lambda) in r.values.iter().enumerate() {
                    let v: Vec<f64> = (0..n).map(|i| r.vectors[i][j]).collect();
                    assert!((norm(&v) - 1.0).abs() < 1e-10, "{what}: unit vector {j}");
                    let av: Vec<f64> = (0..n)
                        .map(|i| (0..n).map(|c| dense[i][c] * v[c]).sum::<f64>() - lambda * v[i])
                        .collect();
                    assert!(
                        norm(&av) <= 1e-8 * scale,
                        "{what}: residual {j} {}",
                        norm(&av)
                    );
                    // orthogonal to the others
                    for l in 0..j {
                        let u: Vec<f64> = (0..n).map(|i| r.vectors[i][l]).collect();
                        let d: f64 = u.iter().zip(&v).map(|(x, y)| x * y).sum();
                        assert!(d.abs() < 1e-8, "{what}: vectors {l} and {j} overlap by {d}");
                    }
                }
            }
        }
    }
}

#[test]
fn eigsh_of_a_matrix_with_repeated_and_clustered_eigenvalues() {
    // diagonal with a degenerate top: the largest value three times, then a gap
    let n = 40;
    let mut dense = vec![vec![0.0; n]; n];
    for (i, row) in dense.iter_mut().enumerate() {
        row[i] = if i < 3 { 10.0 } else { 1.0 + i as f64 * 0.01 };
    }
    let r = eigsh(
        &CsrMatrix::from_dense(&dense),
        3,
        Which::LargestAlgebraic,
        1e-12,
    )
    .expect("eigsh");
    for v in &r.values {
        assert!((v - 10.0).abs() < 1e-9, "{v}");
    }
}

#[test]
fn eigsh_rejects_bad_arguments() {
    let dense = symmetric(10, 30, 3);
    let csr = CsrMatrix::from_dense(&dense);
    assert!(eigsh(&csr, 0, Which::LargestAlgebraic, 0.0).is_err());
    assert!(eigsh(&csr, 10, Which::LargestAlgebraic, 0.0).is_err());
    let rect = CsrMatrix::from_dense(&[vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
    assert!(eigsh(&rect, 1, Which::LargestAlgebraic, 0.0).is_err());
}

fn rectangular(m: usize, n: usize, density: u64, seed: u64) -> Vec<Vec<f64>> {
    let mut r = Lcg(seed);
    (0..m)
        .map(|_| {
            (0..n)
                .map(|_| {
                    if r.next() % 100 < density {
                        r.unit() * 3.0
                    } else {
                        0.0
                    }
                })
                .collect()
        })
        .collect()
}

#[test]
fn svds_matches_dense_singular_values() {
    for (si, &(m, n, density)) in [
        (20, 8, 40),
        (8, 20, 40),
        (50, 50, 10),
        (120, 40, 6),
        (40, 150, 5),
    ]
    .iter()
    .enumerate()
    {
        let dense = rectangular(m, n, density, 71 + si as u64);
        let sv = svdvals(&flat(&dense)).expect("svdvals").to_vec();
        let csr = CsrMatrix::from_dense(&dense);
        for k in [1, 2, 3, 5] {
            if k >= m.min(n) {
                continue;
            }
            let got = svds(&csr, k, 1e-12).expect("svds");
            assert_eq!(got.len(), k);
            assert!(got.windows(2).all(|p| p[0] >= p[1]), "descending");
            for (g, w) in got.iter().zip(&sv) {
                assert!(
                    (g - w).abs() <= 1e-9 * w.max(1e-3 * sv[0]),
                    "{m}x{n} k={k}: {g} against {w}"
                );
            }
        }
    }
}
