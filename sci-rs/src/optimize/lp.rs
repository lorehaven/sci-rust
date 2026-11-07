//! `linprog` (a dense two-phase simplex with Bland's rule), `linear_sum_assignment` and `isotonic_regression`.

use crate::{ErrorKind, NumError, Result};

/// The result of [`linprog`].
#[derive(Clone, Debug, PartialEq)]
pub struct LinprogResult {
    /// The solution, empty when none was found.
    pub x: Vec<f64>,
    /// The value of the objective.
    pub fun: f64,
    /// 0 optimal, 2 infeasible, 3 unbounded.
    pub status: i32,
    /// Whether an optimum was found.
    pub success: bool,
    /// `b_ub - A_ub x`.
    pub slack: Vec<f64>,
    /// `b_eq - A_eq x`.
    pub con: Vec<f64>,
    /// Simplex pivots.
    pub nit: usize,
}

/// The linear program `min c.x` subject to `A_ub x <= b_ub`, `A_eq x = b_eq` and `bounds`.
#[derive(Clone, Debug, Default)]
pub struct LinearProgram {
    /// The objective.
    pub c: Vec<f64>,
    /// The inequality constraint matrix.
    pub a_ub: Vec<Vec<f64>>,
    /// The inequality right-hand side.
    pub b_ub: Vec<f64>,
    /// The equality constraint matrix.
    pub a_eq: Vec<Vec<f64>>,
    /// The equality right-hand side.
    pub b_eq: Vec<f64>,
    /// `(lower, upper)` per variable (`(0, inf)` by default); `-inf` and `inf` for none.
    pub bounds: Option<Vec<(f64, f64)>>,
}

struct Tableau {
    t: Vec<Vec<f64>>,
    basis: Vec<usize>,
    nit: usize,
}

const TOL: f64 = 1e-9;

impl Tableau {
    fn pivot(&mut self, row: usize, col: usize) {
        let p = self.t[row][col];
        for v in &mut self.t[row] {
            *v /= p;
        }
        let pr = self.t[row].clone();
        for (r, line) in self.t.iter_mut().enumerate() {
            if r != row {
                let f = line[col];
                if f != 0.0 {
                    for (v, pv) in line.iter_mut().zip(&pr) {
                        *v -= f * pv;
                    }
                }
            }
        }
        self.basis[row] = col;
        self.nit += 1;
    }

    /// Runs the simplex on the last row (the reduced costs); `usable` columns may enter. Returns false if unbounded.
    fn optimise(&mut self, usable: usize) -> bool {
        let m = self.basis.len();
        for _ in 0..50_000 {
            let obj = &self.t[m];
            let Some(col) = (0..usable).find(|&j| obj[j] < -TOL) else {
                return true;
            };
            let mut best: Option<(usize, f64)> = None;
            for r in 0..m {
                let a = self.t[r][col];
                if a > TOL {
                    let ratio = self.t[r][self.t[r].len() - 1] / a;
                    match best {
                        Some((br, bv))
                            if ratio > bv + 1e-12
                                || (ratio >= bv - 1e-12 && self.basis[r] > self.basis[br]) => {}
                        _ => best = Some((r, ratio)),
                    }
                }
            }
            let Some((row, _)) = best else {
                return false;
            };
            self.pivot(row, col);
        }
        true
    }
}

/// `scipy.optimize.linprog(c, A_ub, b_ub, A_eq, b_eq, bounds)`.
///
/// # Errors
/// `ValueError` for inconsistent dimensions or reversed bounds.
pub fn linprog(lp: &LinearProgram) -> Result<LinprogResult> {
    let n = lp.c.len();
    let bad = |m: &str| NumError::new(ErrorKind::Value, m.to_string());
    if lp.a_ub.iter().chain(&lp.a_eq).any(|r| r.len() != n) {
        return Err(bad(
            "Invalid input for linprog: the constraint matrices must have as many columns as `c` has entries.",
        ));
    }
    if lp.a_ub.len() != lp.b_ub.len() || lp.a_eq.len() != lp.b_eq.len() {
        return Err(bad(
            "Invalid input for linprog: constraint matrices and right-hand sides differ in rows.",
        ));
    }
    let bounds: Vec<(f64, f64)> = lp
        .bounds
        .clone()
        .unwrap_or_else(|| vec![(0.0, f64::INFINITY); n]);
    if bounds.len() != n || bounds.iter().any(|(l, u)| l > u) {
        return Err(bad(
            "Invalid input for linprog: bounds are reversed or of the wrong length.",
        ));
    }
    // variables: x_j = shift_j + sign_j * z_a  [ - z_b for free ]
    #[derive(Clone, Copy)]
    struct Map {
        shift: f64,
        sign: f64,
        z: usize,
        z2: Option<usize>,
    }
    let mut maps = Vec::with_capacity(n);
    let mut nz = 0usize;
    let mut extra_rows: Vec<(usize, f64)> = Vec::new(); // z_k <= bound
    for &(l, u) in &bounds {
        if l.is_finite() {
            maps.push(Map {
                shift: l,
                sign: 1.0,
                z: nz,
                z2: None,
            });
            if u.is_finite() {
                extra_rows.push((nz, u - l));
            }
            nz += 1;
        } else if u.is_finite() {
            maps.push(Map {
                shift: u,
                sign: -1.0,
                z: nz,
                z2: None,
            });
            nz += 1;
        } else {
            maps.push(Map {
                shift: 0.0,
                sign: 1.0,
                z: nz,
                z2: Some(nz + 1),
            });
            nz += 2;
        }
    }
    // rows in z-space
    let to_z = |row: &[f64]| -> (Vec<f64>, f64) {
        let mut out = vec![0.0; nz];
        let mut off = 0.0;
        for (j, mp) in maps.iter().enumerate() {
            out[mp.z] += row[j] * mp.sign;
            if let Some(z2) = mp.z2 {
                out[z2] -= row[j];
            }
            off += row[j] * mp.shift;
        }
        (out, off)
    };
    let mut rows: Vec<(Vec<f64>, f64, bool)> = Vec::new(); // (coeffs, rhs, is_inequality)
    for (r, b) in lp.a_ub.iter().zip(&lp.b_ub) {
        let (z, off) = to_z(r);
        rows.push((z, b - off, true));
    }
    for (k, ub) in &extra_rows {
        let mut z = vec![0.0; nz];
        z[*k] = 1.0;
        rows.push((z, *ub, true));
    }
    for (r, b) in lp.a_eq.iter().zip(&lp.b_eq) {
        let (z, off) = to_z(r);
        rows.push((z, b - off, false));
    }
    let (cz, c_off) = to_z(&lp.c);
    let m = rows.len();
    let n_slack = rows.iter().filter(|r| r.2).count();
    let ncols = nz + n_slack + m; // z, slacks, artificials
    let mut t = vec![vec![0.0; ncols + 1]; m + 1];
    let mut basis = vec![0usize; m];
    let mut s_idx = nz;
    for (i, (coef, rhs, ineq)) in rows.iter().enumerate() {
        let neg = *rhs < 0.0;
        let sg = if neg { -1.0 } else { 1.0 };
        for (j, v) in coef.iter().enumerate() {
            t[i][j] = sg * v;
        }
        if *ineq {
            t[i][s_idx] = sg;
            s_idx += 1;
        }
        t[i][nz + n_slack + i] = 1.0;
        t[i][ncols] = sg * rhs;
        basis[i] = nz + n_slack + i;
    }
    // phase 1: minimise the sum of artificials
    for i in 0..m {
        t[m][nz + n_slack + i] = 1.0;
    }
    for i in 0..m {
        let row = t[i].clone();
        for (v, r) in t[m].iter_mut().zip(&row) {
            *v -= r;
        }
    }
    let mut tab = Tableau { t, basis, nit: 0 };
    tab.optimise(nz + n_slack);
    let infeasibility = -tab.t[m][ncols];
    if infeasibility
        > 1e-7
            * (1.0
                + lp.b_eq
                    .iter()
                    .chain(&lp.b_ub)
                    .fold(0.0_f64, |s, v| s.max(v.abs())))
    {
        return Ok(LinprogResult {
            x: Vec::new(),
            fun: f64::NAN,
            status: 2,
            success: false,
            slack: Vec::new(),
            con: Vec::new(),
            nit: tab.nit,
        });
    }
    // drive artificials out of the basis
    for i in 0..m {
        let col = if tab.basis[i] >= nz + n_slack {
            (0..nz + n_slack).find(|&j| tab.t[i][j].abs() > 1e-9)
        } else {
            None
        };
        if let Some(col) = col {
            tab.pivot(i, col);
        }
    }
    // phase 2
    let mut obj = vec![0.0; ncols + 1];
    obj[..nz].copy_from_slice(&cz);
    for (i, &b) in tab.basis.clone().iter().enumerate() {
        if b < nz && obj[b] != 0.0 {
            let f = obj[b];
            for (v, r) in obj.iter_mut().zip(&tab.t[i]) {
                *v -= f * r;
            }
        } else if b < nz {
            // zero cost: nothing to eliminate
        }
    }
    // recompute the reduced costs exactly: obj = c - c_B B^-1 A
    let mut red = vec![0.0; ncols + 1];
    red[..nz].copy_from_slice(&cz);
    for (i, &b) in tab.basis.iter().enumerate() {
        let cb = if b < nz { cz[b] } else { 0.0 };
        if cb != 0.0 {
            for (v, r) in red.iter_mut().zip(&tab.t[i]) {
                *v -= cb * r;
            }
        }
    }
    tab.t[m] = red;
    let bounded = tab.optimise(nz + n_slack);
    if !bounded {
        return Ok(LinprogResult {
            x: Vec::new(),
            fun: f64::NAN,
            status: 3,
            success: false,
            slack: Vec::new(),
            con: Vec::new(),
            nit: tab.nit,
        });
    }
    let mut z = vec![0.0; ncols];
    for (i, &b) in tab.basis.iter().enumerate() {
        z[b] = tab.t[i][ncols];
    }
    let x: Vec<f64> = maps
        .iter()
        .map(|mp| mp.shift + mp.sign * z[mp.z] - mp.z2.map_or(0.0, |z2| z[z2]))
        .collect();
    let fun = lp.c.iter().zip(&x).map(|(c, v)| c * v).sum::<f64>();
    let _ = c_off;
    let slack = lp
        .a_ub
        .iter()
        .zip(&lp.b_ub)
        .map(|(r, b)| b - r.iter().zip(&x).map(|(a, v)| a * v).sum::<f64>())
        .collect();
    let con = lp
        .a_eq
        .iter()
        .zip(&lp.b_eq)
        .map(|(r, b)| b - r.iter().zip(&x).map(|(a, v)| a * v).sum::<f64>())
        .collect();
    Ok(LinprogResult {
        x,
        fun,
        status: 0,
        success: true,
        slack,
        con,
        nit: tab.nit,
    })
}

/// `scipy.optimize.linear_sum_assignment(cost_matrix, maximize)`: the assignment of rows to columns of least (or greatest) total cost.
/// Returns `(row_ind, col_ind)`.
///
/// # Errors
/// `ValueError` for a ragged matrix or one with `inf`/`nan` that has no finite assignment.
pub fn linear_sum_assignment(
    cost: &[Vec<f64>],
    maximize: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let nr = cost.len();
    let nc = cost.first().map_or(0, Vec::len);
    if cost.iter().any(|r| r.len() != nc) {
        return Err(NumError::new(
            ErrorKind::Value,
            "expected a matrix (2-D array), got a ragged array".to_string(),
        ));
    }
    if nr == 0 || nc == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    // SciPy's `rectangular_lsap`: rows are not more than columns (the matrix is transposed if they are), the signs are changed to
    // maximise, and then the shortest augmenting path algorithm of Crouse, row by row
    let transpose = nc < nr;
    let (n, m) = if transpose { (nc, nr) } else { (nr, nc) };
    let sign = if maximize { -1.0 } else { 1.0 };
    let mut c = vec![0.0; n * m];
    for i in 0..nr {
        for j in 0..nc {
            let v = sign * cost[i][j];
            if transpose {
                c[j * m + i] = v;
            } else {
                c[i * m + j] = v;
            }
        }
    }
    if c.iter().any(|v| v.is_nan() || *v == f64::NEG_INFINITY) {
        return Err(NumError::new(
            ErrorKind::Value,
            "matrix contains invalid numeric entries".to_string(),
        ));
    }
    let Some(col4row) = lsap_rows(&c, n, m) else {
        return Err(NumError::new(
            ErrorKind::Value,
            "cost matrix is infeasible".to_string(),
        ));
    };
    if transpose {
        // the rows of the original are the columns assigned: ordered by them
        let mut by_col: Vec<usize> = (0..n).collect();
        by_col.sort_by_key(|&k| col4row[k]);
        Ok((by_col.iter().map(|&k| col4row[k]).collect(), by_col))
    } else {
        Ok(((0..n).collect(), col4row))
    }
}

/// The columns assigned to the rows of the `n x m` cost matrix `cost` (row-major, `n <= m`) by the shortest augmenting path algorithm
/// as `rectangular_lsap.cpp` of SciPy has it, or `None` if no assignment has a finite cost.
fn lsap_rows(cost: &[f64], n: usize, m: usize) -> Option<Vec<usize>> {
    const NONE: usize = usize::MAX;
    let mut u = vec![0.0; n];
    let mut v = vec![0.0; m];
    let mut shortest = vec![0.0; m];
    let mut path = vec![NONE; m];
    let mut col4row = vec![NONE; n];
    let mut row4col = vec![NONE; m];
    let mut seen_row = vec![false; n];
    let mut seen_col = vec![false; m];
    let mut remaining = vec![0usize; m];
    for cur_row in 0..n {
        // the augmenting path from `cur_row`
        for (it, r) in remaining.iter_mut().enumerate() {
            *r = m - it - 1;
        }
        let mut num_remaining = m;
        seen_row.fill(false);
        seen_col.fill(false);
        shortest.fill(f64::INFINITY);
        let mut min_val = 0.0;
        let mut i = cur_row;
        let sink = loop {
            let mut index = NONE;
            let mut lowest = f64::INFINITY;
            seen_row[i] = true;
            let row = &cost[i * m..(i + 1) * m];
            for (it, &j) in remaining[..num_remaining].iter().enumerate() {
                let r = min_val + row[j] - u[i] - v[j];
                if r < shortest[j] {
                    path[j] = i;
                    shortest[j] = r;
                }
                if shortest[j] < lowest || (shortest[j] == lowest && row4col[j] == NONE) {
                    lowest = shortest[j];
                    index = it;
                }
            }
            min_val = lowest;
            if min_val == f64::INFINITY {
                return None;
            }
            let j = remaining[index];
            seen_col[j] = true;
            num_remaining -= 1;
            remaining[index] = remaining[num_remaining];
            if row4col[j] == NONE {
                break j;
            }
            i = row4col[j];
        };
        u[cur_row] += min_val;
        for r in 0..n {
            if seen_row[r] && r != cur_row {
                u[r] += min_val - shortest[col4row[r]];
            }
        }
        for j in 0..m {
            if seen_col[j] {
                v[j] -= min_val - shortest[j];
            }
        }
        // augment along the path
        let mut j = sink;
        loop {
            let r = path[j];
            row4col[j] = r;
            std::mem::swap(&mut col4row[r], &mut j);
            if r == cur_row {
                break;
            }
        }
    }
    Some(col4row)
}

/// `scipy.optimize.isotonic_regression(y, weights, increasing)`: the pool-adjacent-violators solution.
///
/// # Errors
/// `ValueError` for weights that are not positive or of another length.
pub fn isotonic_regression(
    y: &[f64],
    weights: Option<&[f64]>,
    increasing: bool,
) -> Result<Vec<f64>> {
    let n = y.len();
    let w: Vec<f64> = match weights {
        Some(w) => {
            if w.len() != n || w.iter().any(|v| *v <= 0.0) {
                return Err(NumError::new(
                    ErrorKind::Value,
                    "Weights w must be strictly positive and of the same length as y.".to_string(),
                ));
            }
            w.to_vec()
        }
        None => vec![1.0; n],
    };
    if n == 0 {
        return Ok(Vec::new());
    }
    // SciPy's `pava` (pool adjacent violators, in place): blocks that violate the order (the previous value `>=` the next) are merged
    // with the weighted sum carried along, then every element takes the value of its block
    let mut x: Vec<f64> = if increasing {
        y.to_vec()
    } else {
        y.iter().rev().copied().collect()
    };
    let mut wt: Vec<f64> = if increasing {
        w
    } else {
        w.iter().rev().copied().collect()
    };
    let mut r = vec![0usize; n + 1];
    r[1] = 1;
    let mut b = 0usize;
    let (mut xb_prev, mut wb_prev) = (x[0], wt[0]);
    let mut i = 1;
    while i < n {
        b += 1;
        let (mut xb, mut wb) = (x[i], wt[i]);
        if xb_prev >= xb {
            b -= 1;
            let mut sb = wb_prev * xb_prev + wb * xb;
            wb += wb_prev;
            xb = sb / wb;
            // up violations: absorb the following elements that the pooled value does not stay below
            while i < n - 1 && xb >= x[i + 1] {
                i += 1;
                sb += wt[i] * x[i];
                wb += wt[i];
                xb = sb / wb;
            }
            // down violations: absorb the previous blocks that the pooled value does not stay above
            while b > 0 && x[b - 1] >= xb {
                b -= 1;
                sb += wt[b] * x[b];
                wb += wt[b];
                xb = sb / wb;
            }
        }
        x[b] = xb;
        xb_prev = xb;
        wt[b] = wb;
        wb_prev = wb;
        r[b + 1] = i + 1;
        i += 1;
    }
    // spread the block values over their elements, from the last block back
    let mut from = n;
    for k in (0..=b).rev() {
        let to = r[k];
        let xk = x[k];
        x[to..from].fill(xk);
        from = to;
    }
    if !increasing {
        x.reverse();
    }
    Ok(x)
}

/// `scipy.optimize.rosen(x)`: the Rosenbrock function.
#[must_use]
pub fn rosen(x: &[f64]) -> f64 {
    x.windows(2)
        .map(|w| 100.0 * (w[1] - w[0] * w[0]).powi(2) + (1.0 - w[0]).powi(2))
        .sum()
}

/// `scipy.optimize.rosen_der(x)`: its gradient.
#[must_use]
pub fn rosen_der(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let mut g = vec![0.0; n];
    if n < 2 {
        return g;
    }
    for i in 1..n - 1 {
        g[i] = 200.0 * (x[i] - x[i - 1] * x[i - 1])
            - 400.0 * (x[i + 1] - x[i] * x[i]) * x[i]
            - 2.0 * (1.0 - x[i]);
    }
    g[0] = -400.0 * x[0] * (x[1] - x[0] * x[0]) - 2.0 * (1.0 - x[0]);
    g[n - 1] = 200.0 * (x[n - 1] - x[n - 2] * x[n - 2]);
    g
}

/// `scipy.optimize.rosen_hess(x)`: its Hessian.
#[must_use]
pub fn rosen_hess(x: &[f64]) -> Vec<Vec<f64>> {
    let n = x.len();
    let mut h = vec![vec![0.0; n]; n];
    if n < 2 {
        return h;
    }
    for i in 0..n - 1 {
        h[i][i + 1] = -400.0 * x[i];
        h[i + 1][i] = -400.0 * x[i];
    }
    let mut diag = vec![0.0; n];
    diag[0] = 1200.0 * x[0] * x[0] - 400.0 * x[1] + 2.0;
    diag[n - 1] = 200.0;
    for i in 1..n - 1 {
        diag[i] = 202.0 + 1200.0 * x[i] * x[i] - 400.0 * x[i + 1];
    }
    for (i, d) in diag.into_iter().enumerate() {
        h[i][i] += d;
    }
    h
}

/// The result of [`milp`].
#[derive(Clone, Debug, PartialEq)]
pub struct MilpResult {
    /// The solution, empty when none was found.
    pub x: Vec<f64>,
    /// The objective value.
    pub fun: f64,
    /// 0 optimal, 2 infeasible, 3 unbounded.
    pub status: i32,
    /// Whether an optimum was found.
    pub success: bool,
}

/// `scipy.optimize.milp(c, integrality, bounds, constraints)`: minimises `c.x` subject to `lb <= A x <= ub` rows, variable `bounds`
/// and integrality of the variables flagged in `integrality`, by branch and bound over [`linprog`].
///
/// `constraints` are `(row, lb, ub)` triples; `bounds` default to `(0, inf)` as in SciPy.
///
/// # Errors
/// `ValueError` for inconsistent sizes.
pub fn milp(
    c: &[f64],
    integrality: &[bool],
    bounds: Option<&[(f64, f64)]>,
    constraints: &[(Vec<f64>, f64, f64)],
) -> Result<MilpResult> {
    let n = c.len();
    if integrality.len() != n
        || bounds.is_some_and(|b| b.len() != n)
        || constraints.iter().any(|(r, _, _)| r.len() != n)
    {
        return Err(NumError::new(
            ErrorKind::Value,
            "inconsistent sizes in `milp`".to_string(),
        ));
    }
    let (mut a_ub, mut b_ub, mut a_eq, mut b_eq) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (row, lb, ub) in constraints {
        if lb == ub {
            a_eq.push(row.clone());
            b_eq.push(*ub);
            continue;
        }
        if ub.is_finite() {
            a_ub.push(row.clone());
            b_ub.push(*ub);
        }
        if lb.is_finite() {
            a_ub.push(row.iter().map(|v| -v).collect());
            b_ub.push(-lb);
        }
    }
    let root: Vec<(f64, f64)> =
        bounds.map_or_else(|| vec![(0.0, f64::INFINITY); n], <[(f64, f64)]>::to_vec);
    let mut best: Option<(f64, Vec<f64>)> = None;
    let mut stack = vec![root];
    let mut unbounded = false;
    let mut nodes = 0usize;
    while let Some(bnd) = stack.pop() {
        nodes += 1;
        if nodes > 200_000 {
            break;
        }
        if bnd.iter().any(|&(l, u)| l > u) {
            continue;
        }
        let lp = LinearProgram {
            c: c.to_vec(),
            a_ub: a_ub.clone(),
            b_ub: b_ub.clone(),
            a_eq: a_eq.clone(),
            b_eq: b_eq.clone(),
            bounds: Some(bnd.clone()),
        };
        let r = linprog(&lp)?;
        if r.status == 3 {
            unbounded = true;
            continue;
        }
        if !r.success {
            continue;
        }
        if best.as_ref().is_some_and(|(f, _)| r.fun >= *f - 1e-9) {
            continue;
        }
        // the most fractional integer variable
        let frac = (0..n)
            .filter(|&i| integrality[i])
            .map(|i| (i, (r.x[i] - r.x[i].round()).abs()))
            .filter(|&(_, f)| f > 1e-6)
            .max_by(|a, b| a.1.total_cmp(&b.1));
        match frac {
            None => {
                let mut x = r.x.clone();
                for i in 0..n {
                    if integrality[i] {
                        x[i] = x[i].round();
                    }
                }
                best = Some((r.fun, x));
            }
            Some((i, _)) => {
                let v = r.x[i];
                let mut up = bnd.clone();
                up[i].0 = v.ceil();
                let mut down = bnd;
                down[i].1 = v.floor();
                stack.push(up);
                stack.push(down);
            }
        }
    }
    Ok(match best {
        Some((fun, x)) => MilpResult {
            x,
            fun,
            status: 0,
            success: true,
        },
        None if unbounded => MilpResult {
            x: Vec::new(),
            fun: f64::NAN,
            status: 3,
            success: false,
        },
        None => MilpResult {
            x: Vec::new(),
            fun: f64::NAN,
            status: 2,
            success: false,
        },
    })
}
