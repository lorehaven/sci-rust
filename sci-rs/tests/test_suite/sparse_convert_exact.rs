//! `tocsr`, `transpose` and `tocsc` on unsorted entries with duplicates and explicit zeros, against a dense reference.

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
