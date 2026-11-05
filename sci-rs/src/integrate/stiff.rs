//! The implicit methods of `solve_ivp`: `Radau` (Radau IIA of order 5) and `BDF` (variable-order backward differences), step for
//! step as SciPy takes them, with its numerical Jacobian. The linear systems are small and dense, so they are solved here with a
//! partially pivoted LU (the complex ones of Radau as a real system of twice the size).

#![allow(
    clippy::cast_precision_loss,
    clippy::needless_range_loop,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::excessive_precision,
    clippy::collapsible_if,
    clippy::type_complexity
)]

use super::ivp::{Dense, Stepper, next_after, rms};

const EPS: f64 = f64::EPSILON;
const NEWTON_MAXITER_RADAU: usize = 6;
const NEWTON_MAXITER_BDF: usize = 4;
const MIN_FACTOR: f64 = 0.2;
const MAX_FACTOR: f64 = 10.0;

pub(super) type Fun<'f> = Box<dyn FnMut(f64, &[f64]) -> Vec<f64> + 'f>;

/// A partially pivoted LU of a square matrix.
struct Lu {
    n: usize,
    a: Vec<f64>,
    piv: Vec<usize>,
}

impl Lu {
    fn new(mut a: Vec<f64>, n: usize) -> Self {
        let mut piv = vec![0; n];
        for k in 0..n {
            let mut p = k;
            for i in k + 1..n {
                if a[i * n + k].abs() > a[p * n + k].abs() {
                    p = i;
                }
            }
            piv[k] = p;
            if p != k {
                for j in 0..n {
                    a.swap(k * n + j, p * n + j);
                }
            }
            let d = a[k * n + k];
            if d != 0.0 {
                for i in k + 1..n {
                    a[i * n + k] /= d;
                    let l = a[i * n + k];
                    for j in k + 1..n {
                        a[i * n + j] -= l * a[k * n + j];
                    }
                }
            }
        }
        Self { n, a, piv }
    }

    fn solve(&self, b: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut x = b.to_vec();
        for k in 0..n {
            x.swap(k, self.piv[k]);
        }
        for i in 0..n {
            for j in 0..i {
                x[i] -= self.a[i * n + j] * x[j];
            }
        }
        for i in (0..n).rev() {
            for j in i + 1..n {
                x[i] -= self.a[i * n + j] * x[j];
            }
            x[i] /= self.a[i * n + i];
        }
        x
    }
}

/// Solves `(re + i im) (x + i y) = (fr + i fi)` through the real block system.
struct ComplexLu {
    n: usize,
    lu: Lu,
}

impl ComplexLu {
    fn new(re: &[f64], im: &[f64], n: usize) -> Self {
        let m = 2 * n;
        let mut a = vec![0.0; m * m];
        for i in 0..n {
            for j in 0..n {
                a[i * m + j] = re[i * n + j];
                a[i * m + n + j] = -im[i * n + j];
                a[(n + i) * m + j] = im[i * n + j];
                a[(n + i) * m + n + j] = re[i * n + j];
            }
        }
        Self {
            n,
            lu: Lu::new(a, m),
        }
    }

    fn solve(&self, fr: &[f64], fi: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut b = fr.to_vec();
        b.extend_from_slice(fi);
        let x = self.lu.solve(&b);
        (x[..self.n].to_vec(), x[self.n..].to_vec())
    }
}

const NUM_JAC_FACTOR_INCREASE: f64 = 10.0;
const NUM_JAC_FACTOR_DECREASE: f64 = 0.1;

/// `common.num_jac`, dense: the Jacobian of `fun` at `(t, y)` by forward differences, with SciPy's adaptive step factors.
fn num_jac(
    fun: &mut dyn FnMut(f64, &[f64]) -> Vec<f64>,
    t: f64,
    y: &[f64],
    f: &[f64],
    threshold: f64,
    factor: &mut Option<Vec<f64>>,
) -> Vec<f64> {
    let n = y.len();
    let diff_reject = EPS.powf(0.875);
    let diff_small = EPS.powf(0.75);
    let diff_big = EPS.powf(0.25);
    let min_factor = 1e3 * EPS;
    let mut fac = factor.clone().unwrap_or_else(|| vec![EPS.sqrt(); n]);
    let y_scale: Vec<f64> = (0..n)
        .map(|i| (if f[i] >= 0.0 { 1.0 } else { -1.0 }) * threshold.max(y[i].abs()))
        .collect();
    let mut h: Vec<f64> = (0..n)
        .map(|i| (y[i] + fac[i] * y_scale[i]) - y[i])
        .collect();
    for i in 0..n {
        while h[i] == 0.0 {
            fac[i] *= 10.0;
            h[i] = (y[i] + fac[i] * y_scale[i]) - y[i];
        }
    }
    // column j of f_new: fun(t, y + h_j e_j)
    let column = |fun: &mut dyn FnMut(f64, &[f64]) -> Vec<f64>, j: usize, hj: f64| -> Vec<f64> {
        let mut yy = y.to_vec();
        yy[j] += hj;
        fun(t, &yy)
    };
    let mut f_new: Vec<Vec<f64>> = (0..n).map(|j| column(fun, j, h[j])).collect();
    let stats = |fc: &[f64]| -> (usize, f64, f64) {
        let mut best = 0;
        for i in 1..n {
            if (fc[i] - f[i]).abs() > (fc[best] - f[best]).abs() {
                best = i;
            }
        }
        (
            best,
            (fc[best] - f[best]).abs(),
            f[best].abs().max(fc[best].abs()),
        )
    };
    let mut max_diff = vec![0.0; n];
    let mut scale = vec![0.0; n];
    for j in 0..n {
        let (_, md, sc) = stats(&f_new[j]);
        max_diff[j] = md;
        scale[j] = sc;
    }
    let too_small: Vec<usize> = (0..n)
        .filter(|&j| max_diff[j] < diff_reject * scale[j])
        .collect();
    if !too_small.is_empty() {
        for &j in &too_small {
            let new_factor = NUM_JAC_FACTOR_INCREASE * fac[j];
            let h_new = (y[j] + new_factor * y_scale[j]) - y[j];
            let fc = column(fun, j, h_new);
            let (_, md, sc) = stats(&fc);
            if max_diff[j] * sc < md * scale[j] {
                fac[j] = new_factor;
                h[j] = h_new;
                f_new[j] = fc;
                scale[j] = sc;
                max_diff[j] = md;
            }
        }
    }
    let mut jac = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            jac[i * n + j] = (f_new[j][i] - f[i]) / h[j];
        }
    }
    for j in 0..n {
        if max_diff[j] < diff_small * scale[j] {
            fac[j] *= NUM_JAC_FACTOR_INCREASE;
        }
        if max_diff[j] > diff_big * scale[j] {
            fac[j] *= NUM_JAC_FACTOR_DECREASE;
        }
        fac[j] = fac[j].max(min_factor);
    }
    *factor = Some(fac);
    jac
}

/// `common.select_initial_step`.
fn initial_step(
    fun: &mut dyn FnMut(f64, &[f64]) -> Vec<f64>,
    nfev: &mut usize,
    t0: f64,
    y0: &[f64],
    t_bound: f64,
    max_step: f64,
    f0: &[f64],
    direction: f64,
    order: f64,
    rtol: f64,
    atol: f64,
) -> f64 {
    if y0.is_empty() {
        return f64::INFINITY;
    }
    let interval = (t_bound - t0).abs();
    if interval == 0.0 {
        return 0.0;
    }
    let scale: Vec<f64> = y0.iter().map(|v| atol + v.abs() * rtol).collect();
    let d0 = rms(&y0
        .iter()
        .zip(&scale)
        .map(|(a, b)| a / b)
        .collect::<Vec<_>>());
    let d1 = rms(&f0
        .iter()
        .zip(&scale)
        .map(|(a, b)| a / b)
        .collect::<Vec<_>>());
    let h0 = if d0 < 1e-5 || d1 < 1e-5 {
        1e-6
    } else {
        0.01 * d0 / d1
    };
    let h0 = h0.min(interval);
    let y1: Vec<f64> = y0
        .iter()
        .zip(f0)
        .map(|(y, f)| y + h0 * direction * f)
        .collect();
    *nfev += 1;
    let f1 = fun(t0 + h0 * direction, &y1);
    let d2 = rms(&f1
        .iter()
        .zip(f0)
        .zip(&scale)
        .map(|((a, b), s)| (a - b) / s)
        .collect::<Vec<_>>())
        / h0;
    let h1 = if d1 <= 1e-15 && d2 <= 1e-15 {
        1e-6_f64.max(h0 * 1e-3)
    } else {
        (0.01 / d1.max(d2)).powf(1.0 / (order + 1.0))
    };
    (100.0 * h0).min(h1).min(interval).min(max_step)
}

pub(super) struct Common<'f> {
    fun: Fun<'f>,
    pub nfev: usize,
    n: usize,
    pub t: f64,
    t_old: f64,
    pub y: Vec<f64>,
    t_bound: f64,
    pub direction: f64,
    max_step: f64,
    rtol: f64,
    atol: f64,
    pub running: bool,
    pub failed: bool,
}

impl Common<'_> {
    fn call(&mut self, t: f64, y: &[f64]) -> Vec<f64> {
        self.nfev += 1;
        (self.fun)(t, y)
    }
}

// ---- Radau -------------------------------------------------------------------------------------------------------------------

const S6: f64 = 2.449_489_742_783_178; // sqrt(6)

fn radau_c() -> [f64; 3] {
    [(4.0 - S6) / 10.0, (4.0 + S6) / 10.0, 1.0]
}

fn radau_e() -> [f64; 3] {
    [
        (-13.0 - 7.0 * S6) / 3.0,
        (-13.0 + 7.0 * S6) / 3.0,
        -1.0 / 3.0,
    ]
}

const T_MAT: [[f64; 3]; 3] = [
    [
        0.094_438_762_488_975_24,
        -0.141_255_295_020_954_21,
        0.030_029_194_105_147_42,
    ],
    [
        0.250_213_122_965_333_32,
        0.204_129_352_293_799_94,
        -0.382_942_112_757_261_92,
    ],
    [1.0, 1.0, 0.0],
];
const TI_MAT: [[f64; 3]; 3] = [
    [
        4.178_718_591_551_904_3,
        0.327_682_820_761_062_37,
        0.523_376_445_499_449_5,
    ],
    [
        -4.178_718_591_551_904_3,
        -0.327_682_820_761_062_37,
        0.476_623_554_500_550_44,
    ],
    [
        0.502_872_634_945_786_8,
        -2.571_926_949_855_605,
        0.596_039_204_828_224_9,
    ],
];

fn radau_p() -> [[f64; 3]; 3] {
    [
        [
            13.0 / 3.0 + 7.0 * S6 / 3.0,
            -23.0 / 3.0 - 22.0 * S6 / 3.0,
            10.0 / 3.0 + 5.0 * S6,
        ],
        [
            13.0 / 3.0 - 7.0 * S6 / 3.0,
            -23.0 / 3.0 + 22.0 * S6 / 3.0,
            10.0 / 3.0 - 5.0 * S6,
        ],
        [1.0 / 3.0, -8.0 / 3.0, 10.0 / 3.0],
    ]
}

fn mu_real() -> f64 {
    3.0 + 3f64.powf(2.0 / 3.0) - 3f64.cbrt()
}

fn mu_complex() -> (f64, f64) {
    (
        3.0 + 0.5 * (3f64.cbrt() - 3f64.powf(2.0 / 3.0)),
        -0.5 * (3f64.powf(5.0 / 6.0) + 3f64.powf(7.0 / 6.0)),
    )
}

fn predict_factor(
    h_abs: f64,
    h_abs_old: Option<f64>,
    error_norm: f64,
    error_norm_old: Option<f64>,
) -> f64 {
    let multiplier = match (error_norm_old, h_abs_old) {
        (Some(eo), Some(ho)) if error_norm != 0.0 => h_abs / ho * (eo / error_norm).powf(0.25),
        _ => 1.0,
    };
    multiplier.min(1.0) * error_norm.powf(-0.25)
}

pub(super) struct Radau<'f> {
    c: Common<'f>,
    f: Vec<f64>,
    h_abs: f64,
    h_abs_old: Option<f64>,
    error_norm_old: Option<f64>,
    newton_tol: f64,
    sol: Option<(f64, f64, Vec<[f64; 3]>, Vec<f64>)>,
    jac_factor: Option<Vec<f64>>,
    jac: Vec<f64>,
    current_jac: bool,
    lu_real: Option<Lu>,
    lu_complex: Option<ComplexLu>,
    z: Vec<Vec<f64>>,
    y_old: Vec<f64>,
}

#[allow(clippy::type_complexity)]
impl<'f> Radau<'f> {
    pub fn new(
        fun: Fun<'f>,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        max_step: f64,
        rtol: f64,
        atol: f64,
        first_step: Option<f64>,
    ) -> Self {
        let direction = if t_bound == t0 {
            1.0
        } else {
            (t_bound - t0).signum()
        };
        let mut c = Common {
            fun,
            nfev: 0,
            n: y0.len(),
            t: t0,
            t_old: t0,
            y: y0.to_vec(),
            t_bound,
            direction,
            max_step,
            rtol,
            atol,
            running: true,
            failed: false,
        };
        let f = c.call(t0, y0);
        let h_abs = first_step.unwrap_or_else(|| {
            initial_step(
                &mut *c.fun,
                &mut c.nfev,
                t0,
                y0,
                t_bound,
                max_step,
                &f,
                direction,
                3.0,
                rtol,
                atol,
            )
        });
        let mut jac_factor = None;
        let jac = num_jac(&mut *c.fun, t0, y0, &f, atol, &mut jac_factor);
        let n = y0.len();
        Self {
            c,
            f,
            h_abs,
            h_abs_old: None,
            error_norm_old: None,
            newton_tol: (10.0 * EPS / rtol).max(0.03_f64.min(rtol.sqrt())),
            sol: None,
            jac_factor,
            jac,
            current_jac: true,
            lu_real: None,
            lu_complex: None,
            z: vec![vec![0.0; n]; 3],
            y_old: y0.to_vec(),
        }
    }

    fn sol_at(&self, t: f64) -> Vec<f64> {
        let (t_old, h, q, y_old) = self.sol.as_ref().expect("sol");
        let x = (t - t_old) / h;
        let p = [x, x * x, x * x * x];
        (0..y_old.len())
            .map(|i| q[i].iter().zip(&p).map(|(a, b)| a * b).sum::<f64>() + y_old[i])
            .collect()
    }

    fn factor(&self, h: f64) -> (Lu, ComplexLu) {
        let n = self.c.n;
        let mr = mu_real() / h;
        let (mcr, mci) = mu_complex();
        let (mcr, mci) = (mcr / h, mci / h);
        let mut a = vec![0.0; n * n];
        let mut b = vec![0.0; n * n];
        let mut im = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                let jv = self.jac[i * n + j];
                a[i * n + j] = (if i == j { mr } else { 0.0 }) - jv;
                b[i * n + j] = (if i == j { mcr } else { 0.0 }) - jv;
                im[i * n + j] = if i == j { mci } else { 0.0 };
            }
        }
        (Lu::new(a, n), ComplexLu::new(&b, &im, n))
    }

    /// `solve_collocation_system`: converged, iterations, Z, rate.
    fn collocation(
        &mut self,
        t: f64,
        y: &[f64],
        h: f64,
        z0: &[Vec<f64>],
        scale: &[f64],
        lu_real: &Lu,
        lu_complex: &ComplexLu,
    ) -> (bool, usize, Vec<Vec<f64>>, Option<f64>) {
        let n = y.len();
        let mr = mu_real() / h;
        let (mcr, mci) = mu_complex();
        let (mcr, mci) = (mcr / h, mci / h);
        let cc = radau_c();
        let mut w: Vec<Vec<f64>> = (0..3)
            .map(|i| {
                (0..n)
                    .map(|k| (0..3).map(|j| TI_MAT[i][j] * z0[j][k]).sum())
                    .collect()
            })
            .collect();
        let mut z = z0.to_vec();
        let mut dw_norm_old: Option<f64> = None;
        let mut converged = false;
        let mut rate: Option<f64> = None;
        let mut k = 0;
        while k < NEWTON_MAXITER_RADAU {
            let mut fvals: Vec<Vec<f64>> = Vec::with_capacity(3);
            for i in 0..3 {
                let yy: Vec<f64> = (0..n).map(|m| y[m] + z[i][m]).collect();
                fvals.push(self.c.call(t + h * cc[i], &yy));
            }
            if fvals.iter().any(|r| r.iter().any(|v| !v.is_finite())) {
                break;
            }
            let f_real: Vec<f64> = (0..n)
                .map(|m| (0..3).map(|j| fvals[j][m] * TI_MAT[0][j]).sum::<f64>() - mr * w[0][m])
                .collect();
            let mut f_re = vec![0.0; n];
            let mut f_im = vec![0.0; n];
            for m in 0..n {
                let fr: f64 = (0..3).map(|j| fvals[j][m] * TI_MAT[1][j]).sum();
                let fi: f64 = (0..3).map(|j| fvals[j][m] * TI_MAT[2][j]).sum();
                f_re[m] = fr - (mcr * w[1][m] - mci * w[2][m]);
                f_im[m] = fi - (mcr * w[2][m] + mci * w[1][m]);
            }
            let dw0 = lu_real.solve(&f_real);
            let (dw1, dw2) = lu_complex.solve(&f_re, &f_im);
            let dw = [dw0, dw1, dw2];
            let dw_norm = rms(&(0..3)
                .flat_map(|i| (0..n).map(move |m| (i, m)))
                .map(|(i, m)| dw[i][m] / scale[m])
                .collect::<Vec<_>>());
            if let Some(old) = dw_norm_old {
                rate = Some(dw_norm / old);
            }
            if let Some(r) = rate {
                if r >= 1.0
                    || r.powi((NEWTON_MAXITER_RADAU - k) as i32) / (1.0 - r) * dw_norm
                        > self.newton_tol
                {
                    break;
                }
            }
            for i in 0..3 {
                for m in 0..n {
                    w[i][m] += dw[i][m];
                }
            }
            z = (0..3)
                .map(|i| {
                    (0..n)
                        .map(|m| (0..3).map(|j| T_MAT[i][j] * w[j][m]).sum())
                        .collect()
                })
                .collect();
            if dw_norm == 0.0 || rate.is_some_and(|r| r / (1.0 - r) * dw_norm < self.newton_tol) {
                converged = true;
                break;
            }
            dw_norm_old = Some(dw_norm);
            k += 1;
        }
        (converged, (k + 1).min(NEWTON_MAXITER_RADAU), z, rate)
    }

    fn step_impl(&mut self) -> bool {
        let n = self.c.n;
        let t = self.c.t;
        let y = self.c.y.clone();
        let f = self.f.clone();
        let min_step = 10.0 * (next_after(t, self.c.direction * f64::INFINITY) - t).abs();
        let (mut h_abs, h_abs_old, error_norm_old) = if self.h_abs > self.c.max_step {
            (self.c.max_step, None, None)
        } else if self.h_abs < min_step {
            (min_step, None, None)
        } else {
            (self.h_abs, self.h_abs_old, self.error_norm_old)
        };
        let mut lu_real = self.lu_real.take();
        let mut lu_complex = self.lu_complex.take();
        let mut current_jac = self.current_jac;
        let (mut rejected, mut step_accepted) = (false, false);
        let ee = radau_e();
        let cc = radau_c();
        let (mut z, mut n_iter, mut rate, mut y_new, mut error_norm, mut safety, mut t_new) =
            (Vec::new(), 0, None, Vec::new(), 0.0, 0.0, t);
        while !step_accepted {
            if h_abs < min_step {
                return false;
            }
            let mut h = h_abs * self.c.direction;
            t_new = t + h;
            if self.c.direction * (t_new - self.c.t_bound) > 0.0 {
                t_new = self.c.t_bound;
            }
            h = t_new - t;
            h_abs = h.abs();
            let z0: Vec<Vec<f64>> = if self.sol.is_none() {
                vec![vec![0.0; n]; 3]
            } else {
                (0..3)
                    .map(|i| {
                        let s = self.sol_at(t + h * cc[i]);
                        (0..n).map(|m| s[m] - y[m]).collect()
                    })
                    .collect()
            };
            let scale: Vec<f64> = y
                .iter()
                .map(|v| self.c.atol + v.abs() * self.c.rtol)
                .collect();
            let mut converged = false;
            while !converged {
                if lu_real.is_none() || lu_complex.is_none() {
                    let (a, b) = self.factor(h);
                    lu_real = Some(a);
                    lu_complex = Some(b);
                }
                let (lr, lc) = (lu_real.take().expect("lu"), lu_complex.take().expect("lu"));
                let (cv, ni, zz, rt) = self.collocation(t, &y, h, &z0, &scale, &lr, &lc);
                lu_real = Some(lr);
                lu_complex = Some(lc);
                converged = cv;
                n_iter = ni;
                z = zz;
                rate = rt;
                if !converged {
                    if current_jac {
                        break;
                    }
                    self.jac = num_jac(
                        &mut *self.c.fun,
                        t,
                        &y,
                        &f,
                        self.c.atol,
                        &mut self.jac_factor,
                    );
                    current_jac = true;
                    lu_real = None;
                    lu_complex = None;
                }
            }
            if !converged {
                h_abs *= 0.5;
                lu_real = None;
                lu_complex = None;
                continue;
            }
            y_new = (0..n).map(|m| y[m] + z[2][m]).collect();
            let ze: Vec<f64> = (0..n)
                .map(|m| (0..3).map(|j| z[j][m] * ee[j]).sum::<f64>() / h)
                .collect();
            let lr = lu_real.as_ref().expect("lu");
            let rhs: Vec<f64> = (0..n).map(|m| f[m] + ze[m]).collect();
            let mut error = lr.solve(&rhs);
            let scale: Vec<f64> = (0..n)
                .map(|m| self.c.atol + y[m].abs().max(y_new[m].abs()) * self.c.rtol)
                .collect();
            error_norm = rms(&(0..n).map(|m| error[m] / scale[m]).collect::<Vec<_>>());
            safety = 0.9 * (2 * NEWTON_MAXITER_RADAU + 1) as f64
                / (2 * NEWTON_MAXITER_RADAU + n_iter) as f64;
            if rejected && error_norm > 1.0 {
                let yy: Vec<f64> = (0..n).map(|m| y[m] + error[m]).collect();
                let fy = self.c.call(t, &yy);
                let rhs: Vec<f64> = (0..n).map(|m| fy[m] + ze[m]).collect();
                error = lr.solve(&rhs);
                error_norm = rms(&(0..n).map(|m| error[m] / scale[m]).collect::<Vec<_>>());
            }
            if error_norm > 1.0 {
                let factor = predict_factor(h_abs, h_abs_old, error_norm, error_norm_old);
                h_abs *= MIN_FACTOR.max(safety * factor);
                lu_real = None;
                lu_complex = None;
                rejected = true;
            } else {
                step_accepted = true;
            }
        }
        let recompute_jac = n_iter > 2 && rate.is_some_and(|r| r > 1e-3);
        let mut factor = predict_factor(h_abs, h_abs_old, error_norm, error_norm_old);
        factor = MAX_FACTOR.min(safety * factor);
        if !recompute_jac && factor < 1.2 {
            factor = 1.0;
        } else {
            lu_real = None;
            lu_complex = None;
        }
        let f_new = self.c.call(t_new, &y_new);
        if recompute_jac {
            self.jac = num_jac(
                &mut *self.c.fun,
                t_new,
                &y_new,
                &f_new,
                self.c.atol,
                &mut self.jac_factor,
            );
            current_jac = true;
        } else {
            current_jac = false;
        }
        self.h_abs_old = Some(self.h_abs);
        self.error_norm_old = Some(error_norm);
        self.h_abs = h_abs * factor;
        self.y_old = y.clone();
        self.c.t = t_new;
        self.c.y = y_new;
        self.f = f_new;
        self.z = z;
        self.lu_real = lu_real;
        self.lu_complex = lu_complex;
        self.current_jac = current_jac;
        self.c.t_old = t;
        let p = radau_p();
        let q: Vec<[f64; 3]> = (0..n)
            .map(|i| {
                let mut row = [0.0; 3];
                for k in 0..3 {
                    row[k] = (0..3).map(|j| self.z[j][i] * p[j][k]).sum();
                }
                row
            })
            .collect();
        self.sol = Some((t, self.c.t - t, q, y));
        true
    }
}

impl Stepper for Radau<'_> {
    fn step(&mut self) {
        if self.c.n == 0 || self.c.t == self.c.t_bound {
            self.c.t_old = self.c.t;
            self.c.t = self.c.t_bound;
            self.c.running = false;
            return;
        }
        if self.step_impl() {
            if self.c.direction * (self.c.t - self.c.t_bound) >= 0.0 {
                self.c.running = false;
            }
        } else {
            self.c.running = false;
            self.c.failed = true;
        }
    }
    fn failed(&self) -> bool {
        self.c.failed
    }
    fn running(&self) -> bool {
        self.c.running
    }
    fn t(&self) -> f64 {
        self.c.t
    }
    fn y(&self) -> Vec<f64> {
        self.c.y.clone()
    }
    fn direction(&self) -> f64 {
        self.c.direction
    }
    fn nfev(&self) -> usize {
        self.c.nfev
    }
    fn dense_output(&mut self) -> Dense {
        let (t_old, h, q, y_old) = self.sol.clone().expect("sol");
        Dense::Radau { t_old, h, q, y_old }
    }
}

// ---- BDF ---------------------------------------------------------------------------------------------------------------------

const MAX_ORDER: usize = 5;

fn compute_r(order: usize, factor: f64) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; order + 1]; order + 1];
    for j in 0..=order {
        m[0][j] = 1.0;
    }
    for i in 1..=order {
        for j in 1..=order {
            m[i][j] = ((i as f64) - 1.0 - factor * j as f64) / i as f64;
        }
    }
    for i in 1..=order {
        for j in 0..=order {
            m[i][j] *= m[i - 1][j];
        }
    }
    m
}

fn change_d(d: &mut [Vec<f64>], order: usize, factor: f64) {
    let r = compute_r(order, factor);
    let u = compute_r(order, 1.0);
    let k = order + 1;
    let mut ru = vec![vec![0.0; k]; k];
    for i in 0..k {
        for j in 0..k {
            ru[i][j] = (0..k).map(|l| r[i][l] * u[l][j]).sum();
        }
    }
    let n = d[0].len();
    let old: Vec<Vec<f64>> = d[..k].to_vec();
    for i in 0..k {
        for m in 0..n {
            d[i][m] = (0..k).map(|l| ru[l][i] * old[l][m]).sum();
        }
    }
}

pub(super) struct Bdf<'f> {
    c: Common<'f>,
    h_abs: f64,
    newton_tol: f64,
    jac_factor: Option<Vec<f64>>,
    jac: Vec<f64>,
    gamma: [f64; MAX_ORDER + 1],
    alpha: [f64; MAX_ORDER + 1],
    error_const: [f64; MAX_ORDER + 1],
    d: Vec<Vec<f64>>,
    order: usize,
    n_equal_steps: usize,
    lu: Option<Lu>,
    safety: f64,
}

impl<'f> Bdf<'f> {
    pub fn new(
        fun: Fun<'f>,
        t0: f64,
        y0: &[f64],
        t_bound: f64,
        max_step: f64,
        rtol: f64,
        atol: f64,
        first_step: Option<f64>,
    ) -> Self {
        let direction = if t_bound == t0 {
            1.0
        } else {
            (t_bound - t0).signum()
        };
        let n = y0.len();
        let mut c = Common {
            fun,
            nfev: 0,
            n,
            t: t0,
            t_old: t0,
            y: y0.to_vec(),
            t_bound,
            direction,
            max_step,
            rtol,
            atol,
            running: true,
            failed: false,
        };
        let f = c.call(t0, y0);
        let h_abs = first_step.unwrap_or_else(|| {
            initial_step(
                &mut *c.fun,
                &mut c.nfev,
                t0,
                y0,
                t_bound,
                max_step,
                &f,
                direction,
                1.0,
                rtol,
                atol,
            )
        });
        // the numerical Jacobian evaluates the right-hand side once more at the start (not counted in `nfev`)
        let f0 = (c.fun)(t0, y0);
        let mut jac_factor = None;
        let jac = num_jac(&mut *c.fun, t0, y0, &f0, atol, &mut jac_factor);
        let kappa = [0.0, -0.1850, -1.0 / 9.0, -0.0823, -0.0415, 0.0];
        let mut gamma = [0.0; MAX_ORDER + 1];
        for i in 1..=MAX_ORDER {
            gamma[i] = gamma[i - 1] + 1.0 / i as f64;
        }
        let mut alpha = [0.0; MAX_ORDER + 1];
        let mut error_const = [0.0; MAX_ORDER + 1];
        for i in 0..=MAX_ORDER {
            alpha[i] = (1.0 - kappa[i]) * gamma[i];
            error_const[i] = kappa[i] * gamma[i] + 1.0 / (i as f64 + 1.0);
        }
        let mut d = vec![vec![0.0; n]; MAX_ORDER + 3];
        d[0] = y0.to_vec();
        d[1] = f.iter().map(|v| v * h_abs * direction).collect();
        Self {
            c,
            h_abs,
            newton_tol: (10.0 * EPS / rtol).max(0.03_f64.min(rtol.sqrt())),
            jac_factor,
            jac,
            gamma,
            alpha,
            error_const,
            d,
            order: 1,
            n_equal_steps: 0,
            lu: None,
            safety: 1.0,
        }
    }

    fn lu_of(&self, c: f64) -> Lu {
        let n = self.c.n;
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = (if i == j { 1.0 } else { 0.0 }) - c * self.jac[i * n + j];
            }
        }
        Lu::new(a, n)
    }

    fn step_impl(&mut self) -> bool {
        let n = self.c.n;
        let t = self.c.t;
        let min_step = 10.0 * (next_after(t, self.c.direction * f64::INFINITY) - t).abs();
        let mut h_abs;
        if self.h_abs > self.c.max_step {
            h_abs = self.c.max_step;
            change_d(&mut self.d, self.order, self.c.max_step / self.h_abs);
            self.n_equal_steps = 0;
        } else if self.h_abs < min_step {
            h_abs = min_step;
            change_d(&mut self.d, self.order, min_step / self.h_abs);
            self.n_equal_steps = 0;
        } else {
            h_abs = self.h_abs;
        }
        let (atol, rtol) = (self.c.atol, self.c.rtol);
        let order = self.order;
        let mut lu = self.lu.take();
        let mut current_jac = false;
        let mut step_accepted = false;
        let (mut t_new, mut y_new, mut dd, mut n_iter, mut error_norm, mut scale) =
            (t, Vec::new(), Vec::new(), 0, 0.0, Vec::new());
        while !step_accepted {
            if h_abs < min_step {
                return false;
            }
            let mut h = h_abs * self.c.direction;
            t_new = t + h;
            if self.c.direction * (t_new - self.c.t_bound) > 0.0 {
                t_new = self.c.t_bound;
                change_d(&mut self.d, order, (t_new - t).abs() / h_abs);
                self.n_equal_steps = 0;
                lu = None;
            }
            h = t_new - t;
            h_abs = h.abs();
            let y_predict: Vec<f64> = (0..n)
                .map(|m| (0..=order).map(|i| self.d[i][m]).sum())
                .collect();
            let scale_p: Vec<f64> = y_predict.iter().map(|v| atol + rtol * v.abs()).collect();
            let psi: Vec<f64> = (0..n)
                .map(|m| {
                    (1..=order)
                        .map(|i| self.d[i][m] * self.gamma[i])
                        .sum::<f64>()
                        / self.alpha[order]
                })
                .collect();
            let c = h / self.alpha[order];
            let mut converged = false;
            while !converged {
                if lu.is_none() {
                    lu = Some(self.lu_of(c));
                }
                // solve_bdf_system
                let mut yv = y_predict.clone();
                let mut dsum = vec![0.0; n];
                let mut dy_norm_old: Option<f64> = None;
                let mut k = 0;
                while k < NEWTON_MAXITER_BDF {
                    let fv = self.c.call(t_new, &yv);
                    if fv.iter().any(|v| !v.is_finite()) {
                        break;
                    }
                    let rhs: Vec<f64> = (0..n).map(|m| c * fv[m] - psi[m] - dsum[m]).collect();
                    let dy = lu.as_ref().expect("lu").solve(&rhs);
                    let dy_norm = rms(&(0..n).map(|m| dy[m] / scale_p[m]).collect::<Vec<_>>());
                    let rate = dy_norm_old.map(|o| dy_norm / o);
                    if let Some(r) = rate {
                        if r >= 1.0
                            || r.powi((NEWTON_MAXITER_BDF - k) as i32) / (1.0 - r) * dy_norm
                                > self.newton_tol
                        {
                            break;
                        }
                    }
                    for m in 0..n {
                        yv[m] += dy[m];
                        dsum[m] += dy[m];
                    }
                    if dy_norm == 0.0
                        || rate.is_some_and(|r| r / (1.0 - r) * dy_norm < self.newton_tol)
                    {
                        converged = true;
                        break;
                    }
                    dy_norm_old = Some(dy_norm);
                    k += 1;
                }
                n_iter = if k >= NEWTON_MAXITER_BDF {
                    NEWTON_MAXITER_BDF
                } else {
                    k + 1
                };
                y_new = yv;
                dd = dsum;
                if !converged {
                    if current_jac {
                        break;
                    }
                    let f_here = (self.c.fun)(t_new, &y_predict);
                    self.jac = num_jac(
                        &mut *self.c.fun,
                        t_new,
                        &y_predict,
                        &f_here,
                        atol,
                        &mut self.jac_factor,
                    );
                    lu = None;
                    current_jac = true;
                }
            }
            if !converged {
                let factor = 0.5;
                h_abs *= factor;
                change_d(&mut self.d, order, factor);
                self.n_equal_steps = 0;
                lu = None;
                continue;
            }
            let safety = 0.9 * (2 * NEWTON_MAXITER_BDF + 1) as f64
                / (2 * NEWTON_MAXITER_BDF + n_iter) as f64;
            scale = y_new.iter().map(|v| atol + rtol * v.abs()).collect();
            let error: Vec<f64> = dd.iter().map(|v| self.error_const[order] * v).collect();
            error_norm = rms(&(0..n).map(|m| error[m] / scale[m]).collect::<Vec<_>>());
            if error_norm > 1.0 {
                let factor = MIN_FACTOR.max(safety * error_norm.powf(-1.0 / (order as f64 + 1.0)));
                h_abs *= factor;
                change_d(&mut self.d, order, factor);
                self.n_equal_steps = 0;
            } else {
                step_accepted = true;
                // keep `safety` for the order selection below
                self.safety = safety;
            }
        }
        self.n_equal_steps += 1;
        self.c.t_old = t;
        self.c.t = t_new;
        self.c.y = y_new;
        self.h_abs = h_abs;
        self.lu = lu;
        self.d[order + 2] = (0..n).map(|m| dd[m] - self.d[order + 1][m]).collect();
        self.d[order + 1] = dd;
        for i in (0..=order).rev() {
            for m in 0..n {
                let add = self.d[i + 1][m];
                self.d[i][m] += add;
            }
        }
        if self.n_equal_steps < order + 1 {
            return true;
        }
        let rms_of = |v: &[f64], k: f64, sc: &[f64]| -> f64 {
            rms(&v.iter().zip(sc).map(|(a, s)| k * a / s).collect::<Vec<_>>())
        };
        let error_m_norm = if order > 1 {
            rms_of(&self.d[order], self.error_const[order - 1], &scale)
        } else {
            f64::INFINITY
        };
        let error_p_norm = if order < MAX_ORDER {
            rms_of(&self.d[order + 2], self.error_const[order + 1], &scale)
        } else {
            f64::INFINITY
        };
        let norms = [error_m_norm, error_norm, error_p_norm];
        let factors: Vec<f64> = norms
            .iter()
            .enumerate()
            .map(|(i, e)| e.powf(-1.0 / (order + i) as f64))
            .collect();
        let mut best = 0;
        for i in 1..3 {
            if factors[i] > factors[best] {
                best = i;
            }
        }
        let new_order = order + best - 1;
        self.order = new_order;
        let fmax = factors[best];
        let factor = MAX_FACTOR.min(self.safety * fmax);
        self.h_abs *= factor;
        change_d(&mut self.d, new_order, factor);
        self.n_equal_steps = 0;
        self.lu = None;
        true
    }
}

impl Stepper for Bdf<'_> {
    fn step(&mut self) {
        if self.c.n == 0 || self.c.t == self.c.t_bound {
            self.c.t_old = self.c.t;
            self.c.t = self.c.t_bound;
            self.c.running = false;
            return;
        }
        if self.step_impl() {
            if self.c.direction * (self.c.t - self.c.t_bound) >= 0.0 {
                self.c.running = false;
            }
        } else {
            self.c.running = false;
            self.c.failed = true;
        }
    }
    fn failed(&self) -> bool {
        self.c.failed
    }
    fn running(&self) -> bool {
        self.c.running
    }
    fn t(&self) -> f64 {
        self.c.t
    }
    fn y(&self) -> Vec<f64> {
        self.c.y.clone()
    }
    fn direction(&self) -> f64 {
        self.c.direction
    }
    fn nfev(&self) -> usize {
        self.c.nfev
    }
    fn dense_output(&mut self) -> Dense {
        let h = self.h_abs * self.c.direction;
        let order = self.order;
        Dense::Bdf {
            t_shift: (0..order).map(|i| self.c.t - h * i as f64).collect(),
            denom: (0..order).map(|i| h * (1.0 + i as f64)).collect(),
            d: self.d[..=order].to_vec(),
        }
    }
}
