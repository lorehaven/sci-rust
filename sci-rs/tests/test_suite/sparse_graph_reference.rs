//! `connected_components` against a transitive closure written out here (weak, strong, undirected; self loops, isolated nodes, the
//! empty graph), and `reverse_cuthill_mckee` for what holds whatever the heuristic: a permutation, deterministic, one run of positions
//! per connected component, the same for a graph and its symmetrised form, never different for the two symmetric modes of a
//! symmetric matrix. (A bandwidth no worse than the identity ordering is not guaranteed, so it is not tested.)

#![allow(clippy::needless_range_loop)]

use sci_rs::sparse::csgraph::connected_components;
use sci_rs::sparse::{CsrMatrix, reverse_cuthill_mckee};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 11
    }
}

/// An adjacency matrix with the given edge probability (per mille), self loops included at a tenth of it; `symmetric` mirrors it.
fn graph(n: usize, permille: u64, symmetric: bool, seed: u64) -> Vec<Vec<f64>> {
    let mut r = Lcg(seed);
    let mut a = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..n {
            let p = if i == j { permille / 10 } else { permille };
            if r.next() % 1000 < p {
                a[i][j] = 1.0 + (r.next() % 3) as f64;
                if symmetric {
                    a[j][i] = a[i][j];
                }
            }
        }
    }
    a
}

/// The labels numbered in order of the first node of each class, from `same(i, j)`.
fn canonical(n: usize, same: impl Fn(usize, usize) -> bool) -> (usize, Vec<usize>) {
    let mut label = vec![usize::MAX; n];
    let mut count = 0;
    for i in 0..n {
        if label[i] != usize::MAX {
            continue;
        }
        for j in i..n {
            if label[j] == usize::MAX && same(i, j) {
                label[j] = count;
            }
        }
        count += 1;
    }
    (count, label)
}

fn closure(a: &[Vec<f64>], undirected: bool) -> Vec<Vec<bool>> {
    let n = a.len();
    let mut r: Vec<Vec<bool>> = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| i == j || a[i][j] != 0.0 || (undirected && a[j][i] != 0.0))
                .collect()
        })
        .collect();
    for k in 0..n {
        for i in 0..n {
            if r[i][k] {
                for j in 0..n {
                    if r[k][j] {
                        r[i][j] = true;
                    }
                }
            }
        }
    }
    r
}

#[test]
fn connected_components_equal_the_closure_of_the_graph() {
    for (si, &(n, permille)) in [
        (1, 500),
        (2, 400),
        (7, 150),
        (20, 60),
        (40, 35),
        (40, 100),
        (90, 12),
    ]
    .iter()
    .enumerate()
    {
        for symmetric in [false, true] {
            for rep in 0..4 {
                let a = graph(n, permille, symmetric, (si * 10 + rep) as u64 + 1);
                let g = CsrMatrix::from_dense(&a);
                let weak = closure(&a, true);
                let strong = closure(&a, false);
                let what = format!("n={n} p={permille} sym={symmetric} rep={rep}");
                let want_weak = canonical(n, |i, j| weak[i][j]);
                let want_strong = canonical(n, |i, j| strong[i][j] && strong[j][i]);
                // undirected, and directed with the weak connection
                assert_eq!(
                    connected_components(&g, false, true).expect("cc"),
                    want_weak,
                    "{what} undirected"
                );
                assert_eq!(
                    connected_components(&g, false, false).expect("cc"),
                    want_weak,
                    "{what} undirected weak"
                );
                assert_eq!(
                    connected_components(&g, true, false).expect("cc"),
                    want_weak,
                    "{what} weak"
                );
                let (count, label) = connected_components(&g, true, true).expect("cc");
                // the same partition as the strong closure (the numbering may differ from the canonical one)
                assert_eq!(count, want_strong.0, "{what} strong count");
                for i in 0..n {
                    for j in 0..n {
                        assert_eq!(
                            label[i] == label[j],
                            want_strong.1[i] == want_strong.1[j],
                            "{what} strong {i} {j}"
                        );
                    }
                }
                assert!(label.iter().all(|&l| l < count), "{what}");
                if symmetric {
                    // a symmetric graph has the same strong and weak components
                    assert_eq!(count, want_weak.0, "{what}");
                }
            }
        }
    }
}

#[test]
fn connected_components_of_special_graphs() {
    // the empty graph
    let empty = sci_rs::sparse::CooMatrix::new((0, 0), vec![], vec![], vec![])
        .expect("coo")
        .tocsr();
    for (directed, strong) in [(true, true), (true, false), (false, true)] {
        assert_eq!(
            connected_components(&empty, directed, strong).expect("cc"),
            (0, vec![])
        );
    }
    assert_eq!(
        reverse_cuthill_mckee(&empty, true).expect("rcm"),
        Vec::<usize>::new()
    );
    assert_eq!(
        reverse_cuthill_mckee(&empty, false).expect("rcm"),
        Vec::<usize>::new()
    );
    // isolated nodes and self loops: every node alone
    let mut a = vec![vec![0.0; 5]; 5];
    a[1][1] = 1.0;
    a[3][3] = 2.0;
    let g = CsrMatrix::from_dense(&a);
    for (directed, strong) in [(true, true), (true, false), (false, true)] {
        assert_eq!(
            connected_components(&g, directed, strong).expect("cc"),
            (5, vec![0, 1, 2, 3, 4])
        );
    }
    // a directed path 0 -> 1 -> 2 -> 3: weakly one, strongly four
    let mut p = vec![vec![0.0; 4]; 4];
    for i in 0..3 {
        p[i][i + 1] = 1.0;
    }
    let g = CsrMatrix::from_dense(&p);
    assert_eq!(connected_components(&g, true, false).expect("cc").0, 1);
    assert_eq!(connected_components(&g, true, true).expect("cc").0, 4);
    // closing it into a cycle makes it one strong component
    p[3][0] = 1.0;
    assert_eq!(
        connected_components(&CsrMatrix::from_dense(&p), true, true).expect("cc"),
        (1, vec![0; 4])
    );
    // a long path (deep for a recursive search)
    let n = 200_000;
    let mut dense_free = Vec::new();
    for i in 0..n - 1 {
        dense_free.push((i, i + 1));
    }
    let g = path_graph(n, &dense_free);
    assert_eq!(connected_components(&g, true, true).expect("cc").0, n);
    assert_eq!(connected_components(&g, true, false).expect("cc").0, 1);
    // not square
    let r = CsrMatrix::from_dense(&[vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 0.0]]);
    assert!(connected_components(&r, true, true).is_err());
}

/// A graph from its edges, through the dense rows only for small `n`: here by a banded path built in triplets.
fn path_graph(n: usize, edges: &[(usize, usize)]) -> CsrMatrix {
    use sci_rs::sparse::CooMatrix;
    let rows: Vec<usize> = edges.iter().map(|e| e.0).collect();
    let cols: Vec<usize> = edges.iter().map(|e| e.1).collect();
    CooMatrix::new((n, n), rows, cols, vec![1.0; edges.len()])
        .expect("coo")
        .tocsr()
}

fn is_permutation(p: &[usize], n: usize) -> bool {
    let mut seen = vec![false; n];
    p.len() == n
        && p.iter().all(|&i| {
            let fresh = i < n && !seen[i];
            if i < n {
                seen[i] = true;
            }
            fresh
        })
}

#[test]
fn reverse_cuthill_mckee_is_a_deterministic_permutation_in_runs_of_components() {
    for (si, &(n, permille)) in [(1, 500), (2, 500), (9, 200), (30, 60), (60, 30), (120, 12)]
        .iter()
        .enumerate()
    {
        for rep in 0..4 {
            let sym = graph(n, permille, true, 500 + (si * 10 + rep) as u64);
            let general = graph(n, permille, false, 900 + (si * 10 + rep) as u64);
            let what = format!("n={n} p={permille} rep={rep}");
            let gs = CsrMatrix::from_dense(&sym);
            for mode in [true, false] {
                let p = reverse_cuthill_mckee(&gs, mode).expect("rcm");
                assert!(is_permutation(&p, n), "{what} mode {mode}");
                assert_eq!(
                    p,
                    reverse_cuthill_mckee(&gs, mode).expect("rcm"),
                    "{what} deterministic"
                );
                // the nodes of each connected component are consecutive in the ordering
                let (count, label) = connected_components(&gs, false, true).expect("cc");
                let runs = 1 + p.windows(2).filter(|w| label[w[0]] != label[w[1]]).count();
                assert_eq!(runs, count, "{what}: one run per component");
            }
            assert_eq!(
                reverse_cuthill_mckee(&gs, true).expect("rcm"),
                reverse_cuthill_mckee(&gs, false).expect("rcm"),
                "{what}: symmetric mode of a symmetric graph"
            );
            // a general graph in the non-symmetric mode is the symmetrised graph in the symmetric one
            let sy: Vec<Vec<f64>> = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            if general[i][j] != 0.0 || general[j][i] != 0.0 {
                                1.0
                            } else {
                                0.0
                            }
                        })
                        .collect()
                })
                .collect();
            let p = reverse_cuthill_mckee(&CsrMatrix::from_dense(&general), false).expect("rcm");
            assert!(is_permutation(&p, n), "{what}");
            assert_eq!(
                p,
                reverse_cuthill_mckee(&CsrMatrix::from_dense(&sy), true).expect("rcm"),
                "{what}: non-symmetric mode is the symmetrised graph"
            );
        }
    }
}

#[test]
fn reverse_cuthill_mckee_of_special_graphs() {
    // isolated nodes only
    let g = CsrMatrix::from_dense(&vec![vec![0.0; 6]; 6]);
    let p = reverse_cuthill_mckee(&g, true).expect("rcm");
    assert!(is_permutation(&p, 6));
    // self loops only
    let mut a = vec![vec![0.0; 4]; 4];
    for (i, row) in a.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    assert!(is_permutation(
        &reverse_cuthill_mckee(&CsrMatrix::from_dense(&a), false).expect("rcm"),
        4
    ));
    // a path numbered in a scrambled way comes out with bandwidth 1
    let order = [3usize, 0, 4, 1, 5, 2];
    let mut path = vec![vec![0.0; 6]; 6];
    for w in order.windows(2) {
        path[w[0]][w[1]] = 1.0;
        path[w[1]][w[0]] = 1.0;
    }
    let p = reverse_cuthill_mckee(&CsrMatrix::from_dense(&path), true).expect("rcm");
    assert!(is_permutation(&p, 6));
    let mut pos = [0usize; 6];
    for (k, &v) in p.iter().enumerate() {
        pos[v] = k;
    }
    for w in order.windows(2) {
        assert_eq!(pos[w[0]].abs_diff(pos[w[1]]), 1, "{p:?}");
    }
    // not square
    let r = CsrMatrix::from_dense(&[vec![1.0, 0.0, 1.0], vec![0.0, 1.0, 0.0]]);
    assert!(reverse_cuthill_mckee(&r, true).is_err());
}
