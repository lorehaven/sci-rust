//! `solve_triangular` (the vector fast path for `trans = 0` and one right-hand side, the `dtrtrs` path otherwise) against a
//! substitution written out here, for every `trans`, triangle, `unit_diagonal`, one and several right-hand sides, the empty and the
//! one-by-one systems and the inputs it must refuse.
//!
//! The Rust function has no `check_finite` argument (it is always on), so there is no unchecked path to test with NaN: the
//! error for NaN and infinities is checked instead, on `a` (also in the triangle that is not read, as in SciPy) and on `b`.

use num_rs::ndarray::NdArray;
use sci_rs::linalg::solve_triangular;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) % 2001) as f64 / 500.0 - 2.0
    }
}

/// `x` with `op(a) x = b` by substitution on the dense triangle (`a` row-major `n x n`, `b` row-major `n x m`).
fn reference(
    a: &[f64],
    b: &[f64],
    n: usize,
    m: usize,
    trans: u8,
    lower: bool,
    unit: bool,
) -> Vec<f64> {
    // op(a)[i][j]; it is lower triangular when (lower and not transposed) or (upper and transposed)
    let el = |i: usize, j: usize| -> f64 {
        let (r, c) = if trans == 0 { (i, j) } else { (j, i) };
        let inside = if lower { c <= r } else { c >= r };
        if !inside {
            0.0
        } else if unit && r == c {
            1.0
        } else {
            a[r * n + c]
        }
    };
    let op_lower = lower == (trans == 0);
    let mut x = b.to_vec();
    for col in 0..m {
        let order: Vec<usize> = if op_lower {
            (0..n).collect()
        } else {
            (0..n).rev().collect()
        };
        for &i in &order {
            let mut s = x[i * m + col];
            for j in 0..n {
                if j != i && (if op_lower { j < i } else { j > i }) {
                    s -= el(i, j) * x[j * m + col];
                }
            }
            x[i * m + col] = s / el(i, i);
        }
    }
    x
}

/// A triangular matrix well away from singular: the diagonal in `[2, 3]`, the rest small; garbage in the triangle not read.
fn matrix(n: usize, lower: bool, rng: &mut Lcg) -> Vec<f64> {
    let mut a = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            a[i * n + j] = if i == j {
                2.0 + (rng.next() + 2.0) / 4.0
            } else if (lower && j < i) || (!lower && j > i) {
                rng.next() / 8.0
            } else {
                1e3 * rng.next() // never read
            };
        }
    }
    a
}

fn close(g: &[f64], w: &[f64], what: &str) {
    assert_eq!(g.len(), w.len(), "{what}");
    for (i, (x, y)) in g.iter().zip(w).enumerate() {
        assert!(
            (x - y).abs() <= 1e-11 * y.abs().max(1.0),
            "{what} at {i}: {x} against {y}"
        );
    }
}

#[test]
fn every_trans_triangle_unit_and_number_of_right_hand_sides() {
    let mut rng = Lcg(5);
    for n in [1usize, 2, 3, 8, 9, 17, 40] {
        for lower in [false, true] {
            for unit in [false, true] {
                let a = matrix(n, lower, &mut rng);
                let am = NdArray::from_vec(a.clone(), &[n, n]).expect("a");
                for m in [1usize, 2, 5] {
                    let b: Vec<f64> = (0..n * m).map(|_| rng.next()).collect();
                    let bm = NdArray::from_vec(b.clone(), &[n, m]).expect("b");
                    for trans in [0u8, 1, 2] {
                        let what = format!("n={n} m={m} trans={trans} lower={lower} unit={unit}");
                        let got = solve_triangular(&am, &bm, trans, lower, unit).expect("solve");
                        assert_eq!(got.shape(), &[n, m], "{what}");
                        close(
                            &got.to_vec(),
                            &reference(&a, &b, n, m, trans, lower, unit),
                            &what,
                        );
                        if m == 1 {
                            // a vector gives a vector of the same values
                            let bv = NdArray::from_vec(b.clone(), &[n]).expect("b");
                            let gv = solve_triangular(&am, &bv, trans, lower, unit).expect("solve");
                            assert_eq!(gv.shape(), &[n], "{what}");
                            close(&gv.to_vec(), &got.to_vec(), &what);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn trans_is_the_solve_with_the_transposed_matrix() {
    let mut rng = Lcg(77);
    let n = 12;
    let a = matrix(n, true, &mut rng);
    let at: Vec<f64> = (0..n * n).map(|k| a[(k % n) * n + k / n]).collect();
    let b: Vec<f64> = (0..n * 3).map(|_| rng.next()).collect();
    let am = NdArray::from_vec(a, &[n, n]).expect("a");
    let atm = NdArray::from_vec(at, &[n, n]).expect("at");
    let bm = NdArray::from_vec(b, &[n, 3]).expect("b");
    for trans in [1u8, 2] {
        let via = solve_triangular(&am, &bm, trans, true, false).expect("solve");
        // the transpose of a lower matrix is upper
        let direct = solve_triangular(&atm, &bm, 0, false, false).expect("solve");
        close(&via.to_vec(), &direct.to_vec(), "transposed");
    }
}

#[test]
fn unit_diagonal_ignores_what_is_stored_on_the_diagonal() {
    let a = NdArray::from_vec(vec![0.0, 9.0, 2.0, 0.0], &[2, 2]).expect("a");
    let b = NdArray::from_vec(vec![3.0, 10.0], &[2]).expect("b");
    // upper triangle read: [[1, 9], [0, 1]] x = [3, 10] -> x1 = 10, x0 = 3 - 90
    let x = solve_triangular(&a, &b, 0, false, true).expect("unit diagonal");
    assert_eq!(x.to_vec(), vec![-87.0, 10.0]);
    // a zero on the diagonal is singular unless it is unit
    assert!(solve_triangular(&a, &b, 0, false, false).is_err());
    let m = NdArray::from_vec(vec![3.0, 10.0, 1.0, 2.0], &[2, 2]).expect("b");
    assert!(solve_triangular(&a, &m, 0, false, false).is_err());
    assert!(solve_triangular(&a, &m, 1, true, false).is_err());
    assert!(solve_triangular(&a, &m, 1, true, true).is_ok());
}

#[test]
fn empty_and_one_by_one_systems() {
    let a0 = NdArray::from_vec(Vec::<f64>::new(), &[0, 0]).expect("a");
    let b0 = NdArray::from_vec(Vec::<f64>::new(), &[0]).expect("b");
    let b02 = NdArray::from_vec(Vec::<f64>::new(), &[0, 3]).expect("b");
    for trans in [0u8, 1, 2] {
        assert_eq!(
            solve_triangular(&a0, &b0, trans, true, false)
                .expect("empty")
                .shape(),
            &[0]
        );
        assert_eq!(
            solve_triangular(&a0, &b02, trans, false, false)
                .expect("empty")
                .shape(),
            &[0, 3]
        );
    }
    let a1 = NdArray::from_vec(vec![4.0], &[1, 1]).expect("a");
    let b1 = NdArray::from_vec(vec![2.0], &[1]).expect("b");
    for trans in [0u8, 1, 2] {
        for lower in [false, true] {
            let x = solve_triangular(&a1, &b1, trans, lower, false).expect("1x1");
            assert_eq!(x.to_vec(), vec![0.5]);
            let u = solve_triangular(&a1, &b1, trans, lower, true).expect("1x1");
            assert_eq!(u.to_vec(), vec![2.0]);
        }
    }
    let z = NdArray::from_vec(vec![0.0], &[1, 1]).expect("a");
    assert!(solve_triangular(&z, &b1, 0, true, false).is_err());
    assert!(solve_triangular(&z, &b1, 1, true, false).is_err());
}

#[test]
fn non_finite_input_and_bad_shapes_are_errors() {
    let b = NdArray::from_vec(vec![1.0, 2.0], &[2]).expect("b");
    let b2 = NdArray::from_vec(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).expect("b");
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        // in the triangle that is read, in the one that is not (SciPy checks the whole matrix), and in b
        for pos in [0usize, 1, 2, 3] {
            let mut a = vec![1.0, 0.5, 0.5, 1.0];
            a[pos] = bad;
            let am = NdArray::from_vec(a, &[2, 2]).expect("a");
            for trans in [0u8, 1, 2] {
                for rhs in [&b, &b2] {
                    let e = solve_triangular(&am, rhs, trans, true, false).expect_err("non-finite");
                    assert_eq!(e.kind().name(), "ValueError", "{bad} at {pos}");
                }
            }
        }
        let ok = NdArray::from_vec(vec![1.0, 0.5, 0.5, 1.0], &[2, 2]).expect("a");
        let mut bb = vec![1.0, 2.0];
        bb[1] = bad;
        let bv = NdArray::from_vec(bb.clone(), &[2]).expect("b");
        let bm = NdArray::from_vec(bb, &[2, 1]).expect("b");
        for trans in [0u8, 1, 2] {
            for rhs in [&bv, &bm] {
                let e = solve_triangular(&ok, rhs, trans, false, false).expect_err("non-finite");
                assert_eq!(e.kind().name(), "ValueError");
            }
        }
    }
    let ok = NdArray::from_vec(vec![1.0, 0.0, 0.5, 1.0], &[2, 2]).expect("a");
    let three = NdArray::from_vec(vec![1.0, 2.0, 3.0], &[3]).expect("b");
    assert_eq!(
        solve_triangular(&ok, &three, 0, true, false)
            .expect_err("shape")
            .kind()
            .name(),
        "ValueError"
    );
    assert!(solve_triangular(&ok, &b, 3, true, false).is_err());
    let rect = NdArray::from_vec(vec![1.0; 6], &[2, 3]).expect("a");
    assert!(solve_triangular(&rect, &b, 0, true, false).is_err());
}
