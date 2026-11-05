//! `scipy.optimize.quadratic_assignment`: the `faq` (Fast Approximate QAP) and `2opt` methods.

#![allow(clippy::cast_precision_loss, clippy::needless_range_loop)]

use num_rs::random::{BitGenerator, Generator};

use super::lp::linear_sum_assignment;
use crate::{ErrorKind, NumError, Result};

type M = Vec<Vec<f64>>;

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The method of [`quadratic_assignment`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QapMethod {
    /// Fast approximate QAP (Frank-Wolfe on the doubly stochastic relaxation).
    Faq,
    /// Local search by pairwise exchanges.
    TwoOpt,
}

/// The initialisation `P0` of the `faq` method.
#[derive(Clone, Debug, PartialEq)]
pub enum QapStart {
    /// The barycenter of the doubly stochastic matrices.
    Barycenter,
    /// A random doubly stochastic matrix averaged with the barycenter.
    Randomized,
    /// A given doubly stochastic matrix.
    Matrix(Vec<Vec<f64>>),
}

/// The options of [`quadratic_assignment`].
#[derive(Clone, Debug)]
pub struct QapOptions {
    /// Maximise instead of minimise.
    pub maximize: bool,
    /// Pairs `(row of A, column of B)` that are fixed.
    pub partial_match: Vec<(usize, usize)>,
    /// `2opt` only: pairs used for the initial permutation but free to change.
    pub partial_guess: Vec<(usize, usize)>,
    /// `faq` only: the initial point.
    pub p0: QapStart,
    /// `faq` only: the maximum number of Frank-Wolfe iterations.
    pub maxiter: usize,
    /// `faq` only: the tolerance on the change of `P`.
    pub tol: f64,
}

impl Default for QapOptions {
    fn default() -> Self {
        Self {
            maximize: false,
            partial_match: Vec::new(),
            partial_guess: Vec::new(),
            p0: QapStart::Barycenter,
            maxiter: 30,
            tol: 0.03,
        }
    }
}

/// The result of [`quadratic_assignment`].
#[derive(Clone, Debug, PartialEq)]
pub struct QapResult {
    /// The column of `B` matched with each row of `A`.
    pub col_ind: Vec<usize>,
    /// The objective value `sum(A * B[perm][:, perm])`.
    pub fun: f64,
    /// The number of iterations.
    pub nit: usize,
}

fn calc_score(a: &M, b: &M, perm: &[usize]) -> f64 {
    let n = a.len();
    let mut s = 0.0;
    for i in 0..n {
        for j in 0..n {
            s += a[i][j] * b[perm[i]][perm[j]];
        }
    }
    s
}

fn matmul(a: &M, b: &M) -> M {
    let (n, k, m) = (a.len(), b.len(), b.first().map_or(0, Vec::len));
    (0..n)
        .map(|i| {
            (0..m)
                .map(|j| (0..k).map(|l| a[i][l] * b[l][j]).sum())
                .collect()
        })
        .collect()
}

fn transpose(a: &M) -> M {
    let m = a.first().map_or(0, Vec::len);
    (0..m).map(|j| a.iter().map(|r| r[j]).collect()).collect()
}

fn add(a: &M, b: &M) -> M {
    a.iter()
        .zip(b)
        .map(|(r, s)| r.iter().zip(s).map(|(x, y)| x + y).collect())
        .collect()
}

fn elem_sum(a: &M, b: &M) -> f64 {
    a.iter()
        .zip(b)
        .map(|(r, s)| r.iter().zip(s).map(|(x, y)| x * y).sum::<f64>())
        .sum()
}

fn sub_block(x: &M, r0: usize, r1: usize, c0: usize, c1: usize) -> M {
    x[r0..r1].iter().map(|r| r[c0..c1].to_vec()).collect()
}

fn doubly_stochastic(p: &M, tol: f64) -> M {
    let n = p.len();
    let col_sums: Vec<f64> = (0..n).map(|j| (0..n).map(|i| p[i][j]).sum()).collect();
    let mut c: Vec<f64> = col_sums.iter().map(|s| 1.0 / s).collect();
    let mut r: Vec<f64> = (0..n)
        .map(|i| 1.0 / (0..n).map(|j| p[i][j] * c[j]).sum::<f64>())
        .collect();
    let mut pe = p.clone();
    for _ in 0..1000 {
        let rows_ok = (0..n).all(|i| (pe[i].iter().sum::<f64>() - 1.0).abs() < tol);
        let cols_ok = (0..n).all(|j| ((0..n).map(|i| pe[i][j]).sum::<f64>() - 1.0).abs() < tol);
        if rows_ok && cols_ok {
            break;
        }
        c = (0..n)
            .map(|j| 1.0 / (0..n).map(|i| r[i] * p[i][j]).sum::<f64>())
            .collect();
        r = (0..n)
            .map(|i| 1.0 / (0..n).map(|j| p[i][j] * c[j]).sum::<f64>())
            .collect();
        pe = (0..n)
            .map(|i| (0..n).map(|j| r[i] * p[i][j] * c[j]).collect())
            .collect();
    }
    pe
}

fn validate(a: &M, b: &M, pm: &[(usize, usize)]) -> Result<()> {
    let n = a.len();
    if a.iter().any(|r| r.len() != n) {
        return Err(value_error("`A` must be square"));
    }
    if b.len() != n || b.iter().any(|r| r.len() != n) {
        return Err(value_error("`A` and `B` matrices must be of equal size"));
    }
    if pm.len() > n {
        return Err(value_error(
            "`partial_match` can have only as many seeds as there are nodes",
        ));
    }
    if pm.iter().any(|&(x, y)| x >= n || y >= n) {
        return Err(value_error(
            "`partial_match` entries must be less than number of nodes",
        ));
    }
    let mut rows: Vec<usize> = pm.iter().map(|p| p.0).collect();
    let mut cols: Vec<usize> = pm.iter().map(|p| p.1).collect();
    rows.sort_unstable();
    cols.sort_unstable();
    rows.dedup();
    cols.dedup();
    if rows.len() != pm.len() || cols.len() != pm.len() {
        return Err(value_error("`partial_match` column entries must be unique"));
    }
    Ok(())
}

/// `scipy.optimize.quadratic_assignment(A, B, method, options)`: a permutation of the nodes of `B` that minimises (or maximises)
/// `sum(A * B[perm][:, perm])`.
///
/// # Errors
/// `ValueError` for non-square or mismatched matrices or invalid `partial_match`, `P0` or options.
pub fn quadratic_assignment<R: BitGenerator>(
    a: &M,
    b: &M,
    method: QapMethod,
    options: &QapOptions,
    rng: &mut Generator<R>,
) -> Result<QapResult> {
    validate(a, b, &options.partial_match)?;
    match method {
        QapMethod::Faq => faq(a, b, options, rng),
        QapMethod::TwoOpt => two_opt(a, b, options, rng),
    }
}

fn setdiff(n: usize, taken: &[usize]) -> Vec<usize> {
    (0..n).filter(|i| !taken.contains(i)).collect()
}

fn faq<R: BitGenerator>(a: &M, b: &M, o: &QapOptions, rng: &mut Generator<R>) -> Result<QapResult> {
    if o.maxiter == 0 {
        return Err(value_error("'maxiter' must be a positive integer"));
    }
    if o.tol <= 0.0 {
        return Err(value_error("'tol' must be a positive float"));
    }
    let n = a.len();
    let seeds = o.partial_match.len();
    let m = n - seeds;
    let mut p = match &o.p0 {
        QapStart::Barycenter => vec![vec![1.0 / m as f64; m]; m],
        QapStart::Randomized => {
            let u = rng.uniform(0.0, 1.0, &[m * m])?.to_vec();
            let k = doubly_stochastic(&u.chunks(m).map(<[f64]>::to_vec).collect(), 1e-3);
            k.iter()
                .map(|r| r.iter().map(|v| (1.0 / m as f64 + v) / 2.0).collect())
                .collect()
        }
        QapStart::Matrix(p0) => {
            let ok = p0.len() == m
                && p0
                    .iter()
                    .all(|r| r.len() == m && r.iter().all(|&v| v >= 0.0))
                && p0
                    .iter()
                    .all(|r| (r.iter().sum::<f64>() - 1.0).abs() < 1e-8)
                && (0..m).all(|j| ((0..m).map(|i| p0[i][j]).sum::<f64>() - 1.0).abs() < 1e-8);
            if !ok {
                return Err(value_error(
                    "`P0` matrix must be doubly stochastic of shape m' x m'",
                ));
            }
            p0.clone()
        }
    };
    if n == 0 || seeds == n {
        let perm: Vec<usize> = o.partial_match.iter().map(|p| p.1).collect();
        return Ok(QapResult {
            fun: calc_score(a, b, &perm),
            col_ind: perm,
            nit: 0,
        });
    }
    let scalar = if o.maximize { -1.0 } else { 1.0 };
    let rows_a: Vec<usize> = o.partial_match.iter().map(|p| p.0).collect();
    let cols_b: Vec<usize> = o.partial_match.iter().map(|p| p.1).collect();
    let nonseed_b = setdiff(n, &cols_b);
    let nonseed_a = setdiff(n, &rows_a);
    let perm_a: Vec<usize> = rows_a.iter().chain(&nonseed_a).copied().collect();
    let perm_b: Vec<usize> = cols_b.iter().chain(&nonseed_b).copied().collect();
    let pa: M = perm_a
        .iter()
        .map(|&i| perm_a.iter().map(|&j| a[i][j]).collect())
        .collect();
    let pb: M = perm_b
        .iter()
        .map(|&i| perm_b.iter().map(|&j| b[i][j]).collect())
        .collect();
    let a12 = sub_block(&pa, 0, seeds, seeds, n);
    let a21 = sub_block(&pa, seeds, n, 0, seeds);
    let a22 = sub_block(&pa, seeds, n, seeds, n);
    let b12 = sub_block(&pb, 0, seeds, seeds, n);
    let b21 = sub_block(&pb, seeds, n, 0, seeds);
    let b22 = sub_block(&pb, seeds, n, seeds, n);
    let const_sum = if seeds == 0 {
        vec![vec![0.0; m]; m]
    } else {
        add(
            &matmul(&a21, &transpose(&b21)),
            &matmul(&transpose(&a12), &b12),
        )
    };
    let (a22t, b22t) = (transpose(&a22), transpose(&b22));
    let mut n_iter = 0;
    for it in 1..=o.maxiter {
        n_iter = it;
        let grad = add(
            &add(&const_sum, &matmul(&matmul(&a22, &p), &b22t)),
            &matmul(&matmul(&a22t, &p), &b22),
        );
        let (_, cols) = linear_sum_assignment(&grad, o.maximize)?;
        let mut q = vec![vec![0.0; m]; m];
        for (i, &c) in cols.iter().enumerate() {
            q[i][c] = 1.0;
        }
        let r: M = p
            .iter()
            .zip(&q)
            .map(|(x, y)| x.iter().zip(y).map(|(u, v)| u - v).collect())
            .collect();
        let rt = transpose(&r);
        let (b21v, b12v) = if seeds == 0 {
            (0.0, 0.0)
        } else {
            (
                elem_sum(&matmul(&rt, &a21), &b21),
                elem_sum(&matmul(&rt, &transpose(&a12)), &transpose(&b12)),
            )
        };
        let ar22 = matmul(&a22t, &r);
        let br22 = matmul(&b22, &rt);
        let b22t_cols: M = cols.iter().map(|&c| b22t[c].clone()).collect();
        let br22_cols: M = cols.iter().map(|&c| br22[c].clone()).collect();
        let b22a = elem_sum(&ar22, &b22t_cols);
        let b22b = elem_sum(&a22, &br22_cols);
        let aa = elem_sum(&transpose(&ar22), &br22);
        let bb = b21v + b12v + b22a + b22b;
        let alpha = if aa * scalar > 0.0 && (0.0..=1.0).contains(&(-bb / (2.0 * aa))) {
            -bb / (2.0 * aa)
        } else if (bb + aa) * scalar < 0.0 {
            1.0
        } else {
            0.0
        };
        let p1: M = p
            .iter()
            .zip(&q)
            .map(|(x, y)| {
                x.iter()
                    .zip(y)
                    .map(|(u, v)| alpha * u + (1.0 - alpha) * v)
                    .collect()
            })
            .collect();
        let diff: f64 = p
            .iter()
            .zip(&p1)
            .map(|(x, y)| x.iter().zip(y).map(|(u, v)| (u - v).powi(2)).sum::<f64>())
            .sum();
        let done = diff.sqrt() / (m as f64).sqrt() < o.tol;
        p = p1;
        if done {
            break;
        }
    }
    let (_, col) = linear_sum_assignment(&p, true)?;
    let mut perm: Vec<usize> = (0..seeds).collect();
    perm.extend(col.iter().map(|c| c + seeds));
    let mut unshuffled = vec![0usize; n];
    for (k, &pa_k) in perm_a.iter().enumerate() {
        unshuffled[pa_k] = perm_b[perm[k]];
    }
    Ok(QapResult {
        fun: calc_score(a, b, &unshuffled),
        col_ind: unshuffled,
        nit: n_iter,
    })
}

fn two_opt<R: BitGenerator>(
    a: &M,
    b: &M,
    o: &QapOptions,
    rng: &mut Generator<R>,
) -> Result<QapResult> {
    let n = a.len();
    if n == 0 || o.partial_match.len() == n {
        let perm: Vec<usize> = o.partial_match.iter().map(|p| p.1).collect();
        return Ok(QapResult {
            fun: calc_score(a, b, &perm),
            col_ind: perm,
            nit: 0,
        });
    }
    let guess = &o.partial_guess;
    if guess.len() > n || guess.iter().any(|&(x, y)| x >= n || y >= n) {
        return Err(value_error(
            "`partial_guess` entries must be less than number of nodes",
        ));
    }
    let mut fixed_rows = vec![false; n];
    let mut perm = vec![0usize; n];
    let mut perm_set;
    if !o.partial_match.is_empty() || !guess.is_empty() {
        let mut guess_rows = vec![false; n];
        let mut guess_cols = vec![false; n];
        let mut fixed_cols = vec![false; n];
        for &(r, c) in guess {
            guess_rows[r] = true;
            guess_cols[c] = true;
            perm[r] = c;
        }
        for &(r, c) in &o.partial_match {
            fixed_rows[r] = true;
            fixed_cols[c] = true;
            perm[r] = c;
        }
        let random_rows: Vec<usize> = (0..n)
            .filter(|&i| !fixed_rows[i] && !guess_rows[i])
            .collect();
        let random_cols: Vec<usize> = (0..n)
            .filter(|&i| !fixed_cols[i] && !guess_cols[i])
            .collect();
        let shuffled = rng.permutation(random_cols.len());
        for (k, &r) in random_rows.iter().enumerate() {
            perm[r] = random_cols[usize::try_from(shuffled[k]).unwrap_or(0)];
        }
        perm_set = true;
    } else {
        perm = rng
            .permutation(n)
            .into_iter()
            .map(|v| usize::try_from(v).unwrap_or(0))
            .collect();
        perm_set = true;
    }
    let _ = &mut perm_set;
    let mut best = calc_score(a, b, &perm);
    let free: Vec<usize> = (0..n).filter(|&i| !fixed_rows[i]).collect();
    let better = |s: f64, best: f64| if o.maximize { s > best } else { s < best };
    let mut n_iter = 0;
    loop {
        let mut swapped = false;
        'search: for (xi, &i) in free.iter().enumerate() {
            for &j in &free[xi..] {
                n_iter += 1;
                perm.swap(i, j);
                let s = calc_score(a, b, &perm);
                if better(s, best) {
                    best = s;
                    swapped = true;
                    break 'search;
                }
                perm.swap(i, j);
            }
        }
        if !swapped {
            break;
        }
    }
    Ok(QapResult {
        col_ind: perm,
        fun: best,
        nit: n_iter,
    })
}
