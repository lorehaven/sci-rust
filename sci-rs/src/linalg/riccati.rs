//! `scipy.linalg.solve_continuous_are` and `solve_discrete_are`: algebraic Riccati equations by the ordered generalised Schur
//! form of the (balanced) Hamiltonian or symplectic pencil.

use num_rs::linalg::matmul;
use num_rs::ndarray::NdArray;

use super::balance::matrix_balance_separate;
use super::basic::{lu, solve_triangular};
use super::decomp::{QrMode, qr, svdvals};
use super::glue::{finite, lin_alg, value_error};
use super::qz::{QzSort, ordqz};
use crate::Result;

/// A dense real matrix with `rows` rows, row-major.
#[derive(Clone)]
struct Dense {
    rows: usize,
    cols: usize,
    d: Vec<f64>,
}

impl Dense {
    fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            d: vec![0.0; rows * cols],
        }
    }

    fn from(a: &NdArray<f64>) -> Self {
        Self {
            rows: a.shape()[0],
            cols: a.shape()[1],
            d: a.to_vec(),
        }
    }

    fn array(&self) -> Result<NdArray<f64>> {
        NdArray::from_vec(self.d.clone(), &[self.rows, self.cols])
    }

    fn put(&mut self, r0: usize, c0: usize, b: &Dense) {
        for i in 0..b.rows {
            for j in 0..b.cols {
                self.d[(r0 + i) * self.cols + c0 + j] = b.d[i * b.cols + j];
            }
        }
    }

    fn block(&self, r0: usize, r1: usize, c0: usize, c1: usize) -> Dense {
        let mut out = Dense::zeros(r1 - r0, c1 - c0);
        for i in r0..r1 {
            for j in c0..c1 {
                out.d[(i - r0) * out.cols + j - c0] = self.d[i * self.cols + j];
            }
        }
        out
    }

    fn t(&self) -> Dense {
        let mut out = Dense::zeros(self.cols, self.rows);
        for i in 0..self.rows {
            for j in 0..self.cols {
                out.d[j * self.rows + i] = self.d[i * self.cols + j];
            }
        }
        out
    }

    fn mul(&self, o: &Dense) -> Result<Dense> {
        Ok(Dense::from(&matmul(&self.array()?, &o.array()?)?))
    }

    fn neg(&self) -> Dense {
        Dense {
            rows: self.rows,
            cols: self.cols,
            d: self.d.iter().map(|v| -v).collect(),
        }
    }

    fn norm1(&self) -> f64 {
        (0..self.cols)
            .map(|j| {
                (0..self.rows)
                    .map(|i| self.d[i * self.cols + j].abs())
                    .sum::<f64>()
            })
            .fold(0.0, f64::max)
    }
}

/// NumPy's `round` (half to even).
fn round_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && r % 2.0 != 0.0 {
        r - x.signum()
    } else {
        r
    }
}

struct Are {
    a: Dense,
    b: Dense,
    q: Dense,
    r: Dense,
    e: Option<Dense>,
    s: Option<Dense>,
    m: usize,
    n: usize,
}

fn validate(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    q: &NdArray<f64>,
    r: &NdArray<f64>,
    e: Option<&NdArray<f64>>,
    s: Option<&NdArray<f64>>,
    care: bool,
) -> Result<Are> {
    for x in [a, b, q, r] {
        finite(x)?;
        if x.ndim() != 2 {
            return Err(value_error("expected two-dimensional matrices"));
        }
    }
    for (label, x) in [("a", a), ("q", q), ("r", r)] {
        if x.shape()[0] != x.shape()[1] {
            return Err(value_error(format!("Matrix {label} should be square.")));
        }
    }
    let (m, n) = (b.shape()[0], b.shape()[1]);
    if m != a.shape()[0] {
        return Err(value_error(
            "Matrix a and b should have the same number of rows.",
        ));
    }
    if m != q.shape()[0] {
        return Err(value_error("Matrix a and q should have the same shape."));
    }
    if n != r.shape()[0] {
        return Err(value_error(
            "Matrix b and r should have the same number of cols.",
        ));
    }
    for (label, x) in [("q", q), ("r", r)] {
        let d = Dense::from(x);
        let diff = Dense {
            rows: d.rows,
            cols: d.cols,
            d: d.d.iter().zip(&d.t().d).map(|(p, q)| p - q).collect(),
        };
        // np.spacing(norm(mat, 1)) * 100
        let spacing = d.norm1().abs() * f64::EPSILON;
        if diff.norm1() > spacing * 100.0 {
            return Err(value_error(format!(
                "Matrix {label} should be symmetric/hermitian."
            )));
        }
    }
    if care {
        let min_sv = svdvals(r)?.to_vec().last().copied().unwrap_or(0.0);
        if min_sv == 0.0 || min_sv < f64::EPSILON * Dense::from(r).norm1() {
            return Err(value_error("Matrix r is numerically singular."));
        }
    }
    let e = match e {
        Some(e) => {
            finite(e)?;
            if e.ndim() != 2 || e.shape()[0] != e.shape()[1] {
                return Err(value_error("Matrix e should be square."));
            }
            if e.shape()[0] != m {
                return Err(value_error("Matrix a and e should have the same shape."));
            }
            let min_sv = svdvals(e)?.to_vec().last().copied().unwrap_or(0.0);
            if min_sv == 0.0 || min_sv < f64::EPSILON * Dense::from(e).norm1() {
                return Err(value_error("Matrix e is numerically singular."));
            }
            Some(Dense::from(e))
        }
        None => None,
    };
    let s = match s {
        Some(s) => {
            finite(s)?;
            if s.shape() != b.shape() {
                return Err(value_error("Matrix b and s should have the same shape."));
            }
            Some(Dense::from(s))
        }
        None => None,
    };
    Ok(Are {
        a: Dense::from(a),
        b: Dense::from(b),
        q: Dense::from(q),
        r: Dense::from(r),
        e,
        s,
        m,
        n,
    })
}

/// The balancing of the pencil (`H`, `J`) of SciPy's solvers; returns the scaling factors if it changed anything.
fn balance_pencil(h: &mut Dense, j: &mut Dense, m: usize) -> Result<Option<Vec<f64>>> {
    let size = h.rows;
    let mut mm = Dense::zeros(size, size);
    for i in 0..size {
        for k in 0..size {
            mm.d[i * size + k] = if i == k {
                0.0
            } else {
                h.d[i * size + k].abs() + j.d[i * size + k].abs()
            };
        }
    }
    let sca = matrix_balance_separate(&mm.array()?, false, true)?.scaling;
    let close = sca.iter().all(|&x| (x - 1.0).abs() <= 1e-8 + 1e-5 * 1.0);
    if close {
        return Ok(None);
    }
    let lg: Vec<f64> = sca.iter().map(|x| x.log2()).collect();
    let shifts: Vec<f64> = (0..m)
        .map(|i| round_even((lg[m + i] - lg[i]) / 2.0))
        .collect();
    let mut scale = Vec::with_capacity(size);
    scale.extend(shifts.iter().map(|&s| 2.0_f64.powf(s)));
    scale.extend(shifts.iter().map(|&s| 2.0_f64.powf(-s)));
    scale.extend(lg[2 * m..].iter().map(|&x| 2.0_f64.powf(x)));
    for i in 0..size {
        for k in 0..size {
            let f = scale[i] * (1.0 / scale[k]);
            h.d[i * size + k] *= f;
            j.d[i * size + k] *= f;
        }
    }
    Ok(Some(scale))
}

fn finish(are: &Are, u: Dense, sca: Option<&Vec<f64>>, care: bool) -> Result<NdArray<f64>> {
    let m = are.m;
    let u = if let Some(e) = &are.e {
        let u00 = u.block(0, m, 0, m);
        let u10 = u.block(m, 2 * m, 0, m);
        let mut stack = Dense::zeros(2 * m, m);
        stack.put(0, 0, &e.mul(&u00)?);
        stack.put(m, 0, &u10);
        let (q, _) = qr(&stack.array()?, QrMode::Full)?;
        Dense::from(&q.ok_or_else(|| lin_alg("no q"))?)
    } else {
        u
    };
    let u00 = u.block(0, m, 0, m);
    let u10 = u.block(m, 2 * m, 0, m);
    let f = lu(&u00.array()?)?;
    let (up, ul, uu) = (Dense::from(&f.p), Dense::from(&f.l), Dense::from(&f.u));
    let sv = svdvals(&uu.array()?)?.to_vec();
    let cond = sv.first().copied().unwrap_or(0.0) / sv.last().copied().unwrap_or(0.0);
    if 1.0 / cond < f64::EPSILON {
        return Err(lin_alg("Failed to find a finite solution."));
    }
    let inner = solve_triangular(&uu.t().array()?, &u10.t().array()?, 0, true, false)?;
    let outer = solve_triangular(&ul.t().array()?, &inner, 0, false, true)?;
    let mut x = Dense::from(&outer).t().mul(&up.t())?;
    if let Some(sca) = sca {
        for i in 0..m {
            for j in 0..m {
                x.d[i * m + j] *= sca[i] * sca[j];
            }
        }
    }
    let usym = u00.t().mul(&u10)?;
    let n_u_sym = usym.norm1();
    let diff = Dense {
        rows: m,
        cols: m,
        d: usym.d.iter().zip(&usym.t().d).map(|(a, b)| a - b).collect(),
    };
    let threshold = 1.136_868_377_216_160_3e-13_f64.max(0.1 * n_u_sym);
    if diff.norm1() > threshold {
        return Err(lin_alg(if care {
            "The associated Hamiltonian pencil has eigenvalues too close to the imaginary axis"
        } else {
            "The associated symplectic pencil has eigenvalues too close to the unit circle"
        }));
    }
    let xt = x.t();
    let out = Dense {
        rows: m,
        cols: m,
        d: x.d.iter().zip(&xt.d).map(|(a, b)| (a + b) / 2.0).collect(),
    };
    out.array()
}

/// `scipy.linalg.solve_continuous_are(a, b, q, r, e, s, balanced)`: `X` with `a^T X + X a - (X b + s) r^-1 (b^T X + s^T) + q = 0`
/// (generalised with `e` and `s`).
///
/// # Errors
/// `ValueError` for matrices that do not fit (or `q`, `r` not symmetric, `r`, `e` singular); `LinAlgError` if there is no finite
/// solution or the Hamiltonian pencil has eigenvalues too close to the imaginary axis.
pub fn solve_continuous_are(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    q: &NdArray<f64>,
    r: &NdArray<f64>,
    e: Option<&NdArray<f64>>,
    s: Option<&NdArray<f64>>,
    balanced: bool,
) -> Result<NdArray<f64>> {
    let are = validate(a, b, q, r, e, s, true)?;
    let (m, n) = (are.m, are.n);
    let size = 2 * m + n;
    let mut h = Dense::zeros(size, size);
    h.put(0, 0, &are.a);
    h.put(0, 2 * m, &are.b);
    h.put(m, 0, &are.q.neg());
    h.put(m, m, &are.a.t().neg());
    if let Some(s) = &are.s {
        h.put(m, 2 * m, &s.neg());
        h.put(2 * m, 0, &s.t());
    }
    h.put(2 * m, m, &are.b.t());
    h.put(2 * m, 2 * m, &are.r);
    let mut j = Dense::zeros(size, size);
    if let Some(e) = &are.e {
        j.put(0, 0, e);
        j.put(m, m, &e.t());
    } else {
        for i in 0..2 * m {
            j.d[i * size + i] = 1.0;
        }
    }
    let sca = if balanced {
        balance_pencil(&mut h, &mut j, m)?
    } else {
        None
    };
    let (qm, _) = qr(&h.block(0, size, size - n, size).array()?, QrMode::Full)?;
    let qm = Dense::from(&qm.ok_or_else(|| lin_alg("no q"))?);
    let qn = qm.block(0, size, n, size).t();
    let h2 = qn.mul(&h.block(0, size, 0, 2 * m))?;
    let j2 = qm
        .block(0, 2 * m, n, size)
        .t()
        .mul(&j.block(0, 2 * m, 0, 2 * m))?;
    let z = ordqz(&h2.array()?, &j2.array()?, QzSort::LeftHalfPlane)?.z;
    finish(&are, Dense::from(&z), sca.as_ref(), true)
}

/// `scipy.linalg.solve_discrete_are(a, b, q, r, e, s, balanced)`: `X` with `a^T X a - X - (a^T X b + s)(b^T X b + r)^-1 (b^T X a +
/// s^T) + q = 0` (generalised with `e` and `s`).
///
/// # Errors
/// As [`solve_continuous_are`].
pub fn solve_discrete_are(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    q: &NdArray<f64>,
    r: &NdArray<f64>,
    e: Option<&NdArray<f64>>,
    s: Option<&NdArray<f64>>,
    balanced: bool,
) -> Result<NdArray<f64>> {
    let are = validate(a, b, q, r, e, s, false)?;
    let (m, n) = (are.m, are.n);
    let size = 2 * m + n;
    let eye = |k: usize| {
        let mut d = Dense::zeros(k, k);
        for i in 0..k {
            d.d[i * k + i] = 1.0;
        }
        d
    };
    let mut h = Dense::zeros(size, size);
    h.put(0, 0, &are.a);
    h.put(0, 2 * m, &are.b);
    h.put(m, 0, &are.q.neg());
    h.put(m, m, &are.e.as_ref().map_or_else(|| eye(m), Dense::t));
    if let Some(s) = &are.s {
        h.put(m, 2 * m, &s.neg());
        h.put(2 * m, 0, &s.t());
    }
    h.put(2 * m, 2 * m, &are.r);
    let mut j = Dense::zeros(size, size);
    j.put(0, 0, &are.e.clone().unwrap_or_else(|| eye(m)));
    j.put(m, m, &are.a.t());
    j.put(2 * m, m, &are.b.t().neg());
    let sca = if balanced {
        balance_pencil(&mut h, &mut j, m)?
    } else {
        None
    };
    let (qm, _) = qr(&h.block(0, size, size - n, size).array()?, QrMode::Full)?;
    let qm = Dense::from(&qm.ok_or_else(|| lin_alg("no q"))?);
    let qn = qm.block(0, size, n, size).t();
    let h2 = qn.mul(&h.block(0, size, 0, 2 * m))?;
    let j2 = qn.mul(&j.block(0, size, 0, 2 * m))?;
    let z = ordqz(&h2.array()?, &j2.array()?, QzSort::InsideUnitCircle)?.z;
    finish(&are, Dense::from(&z), sca.as_ref(), false)
}
