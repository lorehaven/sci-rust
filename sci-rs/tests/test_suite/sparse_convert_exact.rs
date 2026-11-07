//! `tocsr`, `transpose` and `tocsc` on unsorted entries with duplicates and explicit zeros, against a dense reference.

// loops over positions that index several arrays are the plainest way to write a check against the definition
#![allow(clippy::needless_range_loop)]

use sci_rs::sparse::CooMatrix;

#[test]
fn conversions_sum_duplicates_and_keep_explicit_zeros() {
    let (rows, cols) = (7, 5);
    let mut state = 99u64;
    let mut next = move |m: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % m
    };
    let nnz = 60;
    let (row, col): (Vec<usize>, Vec<usize>) = (0..nnz).map(|_| (next(rows), next(cols))).unzip();
    let data: Vec<f64> = (0..nnz)
        .map(|k| {
            if k % 11 == 0 {
                0.0
            } else {
                (k as f64) * 0.25 - 3.0
            }
        })
        .collect();
    let mut dense = vec![vec![0.0; cols]; rows];
    for k in 0..nnz {
        dense[row[k]][col[k]] += data[k];
    }
    let coo = CooMatrix::new((rows, cols), row, col, data).expect("coo");
    let csr = coo.tocsr();
    assert_eq!(csr.to_dense(), dense);
    for i in 0..rows {
        let r = &csr.indices[csr.indptr[i]..csr.indptr[i + 1]];
        assert!(
            r.windows(2).all(|w| w[0] < w[1]),
            "row {i} sorted without duplicates"
        );
    }
    let t = csr.transpose();
    assert_eq!((t.nrows, t.ncols), (cols, rows));
    let dense_t: Vec<Vec<f64>> = (0..cols)
        .map(|j| dense.iter().map(|row| row[j]).collect())
        .collect();
    assert_eq!(t.to_dense(), dense_t);
    for j in 0..cols {
        let r = &t.indices[t.indptr[j]..t.indptr[j + 1]];
        assert!(r.windows(2).all(|w| w[0] < w[1]));
    }
    assert_eq!(t.transpose().to_dense(), dense);
    assert_eq!(csr.tocsc().to_dense(), dense);
    // a CSR matrix with a duplicate entry built by hand: the transpose sums it, as the COO route does
    let hand = sci_rs::sparse::CsrMatrix {
        nrows: 2,
        ncols: 3,
        indptr: vec![0, 3, 4],
        indices: vec![2, 0, 2, 1],
        data: vec![1.0, 2.0, 4.0, 8.0],
    };
    let th = hand.transpose();
    assert_eq!(
        th.to_dense(),
        vec![vec![2.0, 0.0], vec![0.0, 8.0], vec![5.0, 0.0]]
    );
}

#[test]
fn diags_equals_the_dense_matrix_for_any_offsets() {
    use sci_rs::sparse::diags;
    let diagonals = [
        vec![1.0, 2.0, 3.0, 4.0],
        vec![5.0; 1],
        vec![6.0, 7.0, 8.0, 9.0, 10.0],
    ];
    // a 6 x 7 matrix: offset -2 has 4 entries, 0 has 6 (a scalar here), 1 has 6
    let d = vec![
        diagonals[0].clone(),
        vec![5.0],
        vec![6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
    ];
    let m = diags(&d, &[-2, 0, 1], (6, 7)).expect("diags").to_dense();
    let mut want = vec![vec![0.0; 7]; 6];
    for t in 0..4 {
        want[t + 2][t] = d[0][t];
    }
    for (t, row) in want.iter_mut().enumerate() {
        row[t] = 5.0;
        row[t + 1] = d[2][t];
    }
    assert_eq!(m, want);
    // unsorted offsets take the general route and agree
    let m2 = diags(
        &[d[2].clone(), d[0].clone(), d[1].clone()],
        &[1, -2, 0],
        (6, 7),
    )
    .expect("diags")
    .to_dense();
    assert_eq!(m2, want);
    // a wrong length is an error
    assert!(diags(&[vec![1.0, 2.0]], &[0], (6, 7)).is_err());
}

fn random_csr(rows: usize, cols: usize, per_row: usize, salt: u64) -> sci_rs::sparse::CsrMatrix {
    let mut state = salt;
    let mut next = move |m: usize| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as usize) % m
    };
    let (mut row, mut col, mut data) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..rows {
        for _ in 0..per_row {
            row.push(i);
            col.push(next(cols));
            // values that cancel in places, so that explicit zeros appear
            data.push(next(5) as f64 - 2.0 + next(3) as f64 * 0.25);
        }
    }
    CooMatrix::new((rows, cols), row, col, data)
        .expect("coo")
        .tocsr()
}

#[test]
fn matmul_equals_the_ordered_accumulation() {
    for &(m, k, n, per_row) in &[
        (1usize, 1usize, 1usize, 1usize),
        (7, 9, 5, 3),
        (30, 40, 25, 4),
        (50, 50, 50, 6),
        (4, 6, 8, 0),
    ] {
        let a = random_csr(m, k, per_row, 5);
        let b = random_csr(k, n, per_row, 77);
        let c = a.matmul(&b).expect("matmul");
        assert_eq!((c.nrows, c.ncols), (m, n));
        for i in 0..m {
            let mut acc: std::collections::BTreeMap<usize, f64> = std::collections::BTreeMap::new();
            for p in a.indptr[i]..a.indptr[i + 1] {
                let j = a.indices[p];
                for q in b.indptr[j]..b.indptr[j + 1] {
                    *acc.entry(b.indices[q]).or_insert(0.0) += a.data[p] * b.data[q];
                }
            }
            let got: Vec<(usize, u64)> = (c.indptr[i]..c.indptr[i + 1])
                .map(|p| (c.indices[p], c.data[p].to_bits()))
                .collect();
            let want: Vec<(usize, u64)> =
                acc.into_iter().map(|(col, v)| (col, v.to_bits())).collect();
            assert_eq!(got, want, "row {i} of {m}x{k} @ {k}x{n}");
        }
    }
    assert!(
        random_csr(3, 4, 1, 1)
            .matmul(&random_csr(5, 2, 1, 2))
            .is_err()
    );
}

#[test]
fn breadth_first_order_visits_neighbours_in_the_documented_order() {
    use sci_rs::sparse::csgraph::breadth_first_order;
    for &(n, per_row) in &[(1usize, 0usize), (8, 2), (60, 2), (200, 3)] {
        let g = random_csr(n, n, per_row, 31 + n as u64);
        for directed in [true, false] {
            for start in [0, n / 2, n - 1] {
                // outgoing in the stored order, then (undirected) incoming by source
                let neighbours = |u: usize| -> Vec<usize> {
                    let mut v: Vec<usize> = g.indices[g.indptr[u]..g.indptr[u + 1]].to_vec();
                    if !directed {
                        let mut inc: Vec<usize> = (0..n)
                            .filter(|&i| g.indices[g.indptr[i]..g.indptr[i + 1]].contains(&u))
                            .collect();
                        inc.sort_unstable();
                        v.extend(inc);
                    }
                    v
                };
                let mut seen = vec![false; n];
                let mut pred = vec![None; n];
                let mut order = vec![start];
                seen[start] = true;
                let mut head = 0;
                while head < order.len() {
                    let u = order[head];
                    head += 1;
                    for v in neighbours(u) {
                        if !seen[v] {
                            seen[v] = true;
                            pred[v] = Some(u);
                            order.push(v);
                        }
                    }
                }
                let (got_order, got_pred) = breadth_first_order(&g, start, directed).expect("bfs");
                assert_eq!(got_order, order, "n={n} directed={directed} start={start}");
                assert_eq!(got_pred, pred, "n={n} directed={directed} start={start}");
            }
        }
    }
}

#[test]
fn connected_components_equal_the_reachability_classes() {
    use sci_rs::sparse::csgraph::connected_components;
    for &(n, per_row) in &[(1usize, 0usize), (2, 1), (9, 1), (30, 2), (60, 1), (80, 3)] {
        for salt in 0..6u64 {
            let g = random_csr(n, n, per_row, 1000 + salt * 7 + n as u64);
            // reachability by Warshall's closure, directed and undirected
            let mut reach = vec![vec![false; n]; n];
            for i in 0..n {
                reach[i][i] = true;
                for p in g.indptr[i]..g.indptr[i + 1] {
                    reach[i][g.indices[p]] = true;
                }
            }
            let mut sym = reach.clone();
            for i in 0..n {
                for j in 0..n {
                    sym[i][j] = reach[i][j] || reach[j][i];
                }
            }
            for closure in [&mut reach, &mut sym] {
                for m in 0..n {
                    for i in 0..n {
                        if closure[i][m] {
                            for j in 0..n {
                                if closure[m][j] {
                                    closure[i][j] = true;
                                }
                            }
                        }
                    }
                }
            }
            for (strong, directed) in [(true, true), (false, true), (true, false)] {
                let (count, labels) =
                    connected_components(&g, directed, strong).expect("components");
                // strongly connected: reachable both ways; otherwise: connected ignoring directions
                let same = |i: usize, j: usize| {
                    if directed && strong {
                        reach[i][j] && reach[j][i]
                    } else {
                        sym[i][j]
                    }
                };
                // numbered in order of the first node of each class
                let mut number = vec![usize::MAX; n];
                let mut expected = 0;
                for i in 0..n {
                    let first = (0..=i).find(|&j| same(j, i)).expect("itself");
                    if first == i {
                        number[i] = expected;
                        expected += 1;
                    } else {
                        number[i] = number[first];
                    }
                    assert_eq!(
                        labels[i], number[i],
                        "n={n} salt={salt} strong={strong} directed={directed} node {i}"
                    );
                }
                assert_eq!(count, expected);
            }
        }
    }
}
