//! `scipy.signal.place_poles`: robust pole placement by state feedback (Kautsky, Nichols and Van Dooren; the YT variant of
//! Tits and Yang), for real poles. SciPy's complex poles are handled with complex eigenvectors, which are not ported.

#![allow(clippy::needless_range_loop, clippy::many_single_char_names)]

use num_core::Complex;
use num_rs::ndarray::NdArray;

use crate::linalg::{AssumeA, QrMode, det, eig, lstsq, qr, solve, svd};
use crate::{ErrorKind, NumError, Result};

type Mat = Vec<Vec<f64>>;

fn value_error(m: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, m)
}

fn nd(a: &Mat) -> Result<NdArray<f64>> {
    NdArray::from_vec(
        a.iter().flatten().copied().collect(),
        &[a.len(), a.first().map_or(0, Vec::len)],
    )
}

fn from_nd(a: &NdArray<f64>) -> Mat {
    let (r, c) = (a.shape()[0], a.shape()[1]);
    let v = a.to_vec();
    (0..r).map(|i| v[i * c..(i + 1) * c].to_vec()).collect()
}

fn matmul(a: &Mat, b: &Mat) -> Mat {
    let (n, k, m) = (a.len(), b.len(), b[0].len());
    (0..n)
        .map(|i| {
            (0..m)
                .map(|j| (0..k).map(|l| a[i][l] * b[l][j]).sum())
                .collect()
        })
        .collect()
}

fn t(a: &Mat) -> Mat {
    (0..a[0].len())
        .map(|j| a.iter().map(|r| r[j]).collect())
        .collect()
}

fn col(a: &Mat, j: usize) -> Vec<f64> {
    a.iter().map(|r| r[j]).collect()
}

fn norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn set_col(a: &mut Mat, j: usize, v: &[f64]) {
    for (r, x) in a.iter_mut().zip(v) {
        r[j] = *x;
    }
}

fn allclose_zero(v: &[f64]) -> bool {
    v.iter().all(|x| x.abs() <= 1e-8)
}

/// Full QR: the orthogonal factor as rows.
fn qr_full(a: &Mat) -> Result<(Mat, Mat)> {
    let (q, r) = qr(&nd(a)?, QrMode::Full)?;
    Ok((from_nd(&q.ok_or_else(|| value_error("no q"))?), from_nd(&r)))
}

fn delete_cols(a: &Mat, drop: &[usize]) -> Mat {
    a.iter()
        .map(|r| {
            r.iter()
                .enumerate()
                .filter(|(j, _)| !drop.contains(j))
                .map(|(_, v)| *v)
                .collect()
        })
        .collect()
}

fn knv0(ker_pole: &[Mat], tm: &mut Mat, j: usize) -> Result<()> {
    let (q, _) = qr_full(&delete_cols(tm, &[j]))?;
    let last = col(&q, q[0].len() - 1);
    let kp = &ker_pole[j];
    let mat = matmul(kp, &t(kp));
    let yj: Vec<f64> = mat
        .iter()
        .map(|r| r.iter().zip(&last).map(|(a, b)| a * b).sum())
        .collect();
    if !allclose_zero(&yj) {
        let nrm = norm(&yj);
        let xj: Vec<f64> = yj.iter().map(|v| v / nrm).collect();
        set_col(tm, j, &xj);
    }
    Ok(())
}

fn yt_real(ker_pole: &[Mat], q: &Mat, tm: &mut Mat, i: usize, j: usize) -> Result<()> {
    let nq = q[0].len();
    let u = col(q, nq - 2);
    let v = col(q, nq - 1);
    let n = tm.len();
    let mut uv_vu = vec![vec![0.0; n]; n];
    for a in 0..n {
        for b in 0..n {
            uv_vu[a][b] = u[a] * v[b] - v[a] * u[b];
        }
    }
    let m = matmul(&matmul(&t(&ker_pole[i]), &uv_vu), &ker_pole[j]);
    let sv = svd(&nd(&m)?, true, true)?;
    let um = from_nd(&sv.u.ok_or_else(|| value_error("no u"))?);
    let vm = from_nd(&sv.vh.ok_or_else(|| value_error("no vh"))?);
    let sm = sv.s.to_vec();
    let (mu1, mu2) = (col(&um, 0), col(&um, 1));
    let (nu1, nu2) = (vm[0].clone(), vm[1].clone());
    let mut tmij_old = col(tm, i);
    tmij_old.extend(col(tm, j));
    let (ci, cj) = (ker_pole[i][0].len(), ker_pole[j][0].len());
    let apply = |k: &Mat, v: &[f64]| -> Vec<f64> {
        k.iter()
            .map(|r| r.iter().zip(v).map(|(a, b)| a * b).sum())
            .collect()
    };
    let close = (sm[0] - sm[1]).abs() <= 1e-8 + 1e-5 * sm[1].abs();
    // columns of ker_pole_mu_nu (each of length 2n)
    let cols: Vec<Vec<f64>> = if close {
        let mut c1 = apply(&ker_pole[i], &mu1);
        c1.extend(apply(&ker_pole[j], &nu1));
        let mut c2 = apply(&ker_pole[i], &mu2);
        c2.extend(apply(&ker_pole[j], &nu2));
        let _ = (ci, cj);
        vec![c1, c2]
    } else {
        let mut c1 = apply(&ker_pole[i], &mu1);
        c1.extend(apply(&ker_pole[j], &nu1));
        vec![c1]
    };
    // tmij = K K^T tm
    let mut tmij = vec![0.0; 2 * n];
    for c in &cols {
        let proj: f64 = c.iter().zip(&tmij_old).map(|(a, b)| a * b).sum();
        for (o, a) in tmij.iter_mut().zip(c) {
            *o += a * proj;
        }
    }
    if allclose_zero(&tmij) {
        set_col(tm, i, &cols[0][..n]);
        set_col(tm, j, &cols[0][n..]);
    } else {
        let nrm = norm(&tmij);
        let s2 = 2.0_f64.sqrt();
        let scaled: Vec<f64> = tmij.iter().map(|v| s2 * v / nrm).collect();
        set_col(tm, i, &scaled[..n]);
        set_col(tm, j, &scaled[n..]);
    }
    Ok(())
}

fn yt_update_order(nb_real: usize, n_poles: usize) -> Vec<(usize, usize)> {
    let hnb = nb_real / 2;
    let mut a: Vec<usize> = Vec::new();
    let mut b: Vec<usize> = Vec::new();
    if nb_real > 0 {
        a.push(nb_real);
        b.push(1);
    }
    let r_comp: Vec<usize> = (nb_real + 1..=n_poles).step_by(2).collect();
    let comp = |a: &mut Vec<usize>, b: &mut Vec<usize>| {
        for &r in &r_comp {
            a.push(r);
            b.push(r + 1);
        }
    };
    let single = |a: &mut Vec<usize>, b: &mut Vec<usize>| {
        if hnb == 0 {
            a.push(1);
            b.push(1);
        }
    };
    for r in 1..(hnb + nb_real % 2) {
        a.push(2 * r);
        b.push(2 * r + 1);
    }
    comp(&mut a, &mut b);
    for r in 1..=hnb {
        a.push(2 * r - 1);
        b.push(2 * r);
    }
    single(&mut a, &mut b);
    comp(&mut a, &mut b);
    for j in 2..(hnb + nb_real % 2) {
        for i in 1..=hnb {
            a.push(i);
            b.push(i + j);
        }
    }
    single(&mut a, &mut b);
    comp(&mut a, &mut b);
    for j in 2..(hnb + nb_real % 2) {
        for i in hnb + 1..=nb_real {
            let mut idx = i + j;
            if idx > nb_real {
                idx = i + j - nb_real;
            }
            a.push(i);
            b.push(idx);
        }
    }
    single(&mut a, &mut b);
    comp(&mut a, &mut b);
    for i in 1..=hnb {
        a.push(i);
        b.push(i + hnb);
    }
    single(&mut a, &mut b);
    comp(&mut a, &mut b);
    a.into_iter().zip(b).map(|(x, y)| (x - 1, y - 1)).collect()
}

/// The result of [`place_poles`].
#[derive(Clone, Debug)]
pub struct PolePlacement {
    /// The gain `K` with `A - B K` having the requested poles.
    pub gain_matrix: Vec<Vec<f64>>,
    /// The poles obtained, ordered as SciPy does.
    pub computed_poles: Vec<Complex<f64>>,
    /// The poles asked for, sorted.
    pub requested_poles: Vec<f64>,
    /// The transfer matrix.
    pub x: Vec<Vec<f64>>,
    /// The relative tolerance reached (`NaN` when no iteration was needed).
    pub rtol: f64,
    /// The number of iterations (`None` when none were needed).
    pub nb_iter: Option<usize>,
    /// Whether the iteration converged (`true` when none were needed).
    pub converged: bool,
}

/// The method of [`place_poles`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaceMethod {
    /// Tits and Yang (the default).
    Yt,
    /// Kautsky, Nichols and Van Dooren, algorithm 0.
    Knv0,
}

/// `scipy.signal.place_poles(A, B, poles, method, rtol, maxiter)` for real poles.
///
/// # Errors
/// `ValueError` for inconsistent shapes, a pole repeated more than `rank(B)` times, complex poles, or poles that cannot
/// be placed.
pub fn place_poles(
    a: &[Vec<f64>],
    b: &[Vec<f64>],
    poles: &[f64],
    method: PlaceMethod,
    rtol: f64,
    maxiter: usize,
) -> Result<PolePlacement> {
    let n = a.len();
    if a.iter().any(|r| r.len() != n) || b.len() != n || b.is_empty() {
        return Err(value_error(
            "A must be square and B must have as many rows as A",
        ));
    }
    if poles.len() > n {
        return Err(value_error(format!(
            "maximum number of poles is {n} but you asked for {}",
            poles.len()
        )));
    }
    if poles.len() < n {
        return Err(value_error(format!(
            "number of poles is {} but you should provide {n}",
            poles.len()
        )));
    }
    if maxiter < 1 {
        return Err(value_error("maxiter must be at least equal to 1"));
    }
    if rtol > 1.0 {
        return Err(value_error("rtol can not be greater than 1"));
    }
    let mut poles = poles.to_vec();
    poles.sort_by(f64::total_cmp);
    let (a, b): (Mat, Mat) = (a.to_vec(), b.to_vec());
    let sb = svd(&nd(&b)?, false, true)?.s.to_vec();
    let smax = sb.iter().copied().fold(0.0_f64, f64::max);
    let rank_b = sb
        .iter()
        .filter(|&&s| s > smax * (n.max(b[0].len()) as f64) * f64::EPSILON)
        .count();
    for &p in &poles {
        if poles.iter().filter(|&&q| q == p).count() > rank_b {
            return Err(value_error(
                "at least one of the requested pole is repeated more than rank(B) times",
            ));
        }
    }
    let (u, z_full) = qr_full(&b)?;
    let u0: Mat = u.iter().map(|r| r[..rank_b].to_vec()).collect();
    let u1: Mat = u.iter().map(|r| r[rank_b..].to_vec()).collect();
    let z: Mat = z_full[..rank_b].to_vec();
    let (mut cur_rtol, mut nb_iter, mut converged) = (0.0, None, true);
    let (gain, tm): (Mat, Mat);
    if n == rank_b {
        let diag: Mat = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| if i == j { poles[i] } else { 0.0 })
                    .zip(&a[i])
                    .map(|(d, av)| d - av)
                    .collect()
            })
            .collect();
        gain = from_nd(&lstsq(&nd(&b)?, &nd(&diag)?, None)?.solution);
        tm = (0..n)
            .map(|i| (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect())
            .collect();
        cur_rtol = f64::NAN;
    } else {
        let mut ker_pole: Vec<Mat> = Vec::new();
        let mut tmat: Mat = vec![Vec::new(); n];
        for j in 0..n {
            let shifted: Mat = (0..n)
                .map(|i| {
                    (0..n)
                        .map(|l| a[i][l] - if i == l { poles[j] } else { 0.0 })
                        .collect()
                })
                .collect();
            let pole_space = t(&matmul(&t(&u1), &shifted));
            let (q, _) = qr_full(&pole_space)?;
            let ker: Mat = q
                .iter()
                .map(|r| r[pole_space[0].len()..].to_vec())
                .collect();
            let mut tj: Vec<f64> = ker.iter().map(|r| r.iter().sum()).collect();
            let nrm = norm(&tj);
            for v in &mut tj {
                *v /= nrm;
            }
            for (row, v) in tmat.iter_mut().zip(&tj) {
                row.push(*v);
            }
            ker_pole.push(ker);
        }
        if rank_b > 1 {
            let order = if method == PlaceMethod::Yt {
                yt_update_order(poles.len(), poles.len())
            } else {
                Vec::new()
            };
            let (mut stop, mut tries) = (false, 0);
            while tries < maxiter && !stop {
                let det_b = det(&nd(&tmat)?)?.abs();
                if method == PlaceMethod::Knv0 {
                    for j in 0..b.len() {
                        knv0(&ker_pole, &mut tmat, j)?;
                    }
                } else {
                    for &(i, j) in &order {
                        if i == j {
                            knv0(&ker_pole, &mut tmat, i)?;
                        } else {
                            let (q, _) = qr_full(&delete_cols(&tmat, &[i, j]))?;
                            yt_real(&ker_pole, &q, &mut tmat, i, j)?;
                        }
                    }
                }
                let det_new = det(&nd(&tmat)?)?.abs().max(f64::EPSILON.sqrt());
                cur_rtol = ((det_new - det_b) / det_new).abs();
                if cur_rtol < rtol && det_new > f64::EPSILON.sqrt() {
                    stop = true;
                }
                tries += 1;
            }
            nb_iter = Some(tries);
            converged = stop || rtol <= 0.0;
        }
        // m = solve(X^T, diag(poles) X^T)^T ; gain = solve(z, u0^T (m - A))
        let xt = t(&tmat);
        let dxt: Mat = (0..n)
            .map(|i| xt[i].iter().map(|v| v * poles[i]).collect())
            .collect();
        let msol = solve(&nd(&xt)?, &nd(&dxt)?, AssumeA::General, false, false)
            .map_err(|_| value_error("The poles you've chosen can't be placed. Check the controllability matrix and try another set of poles"))?;
        let m = t(&from_nd(&msol));
        let diff: Mat = (0..n)
            .map(|i| (0..n).map(|j| m[i][j] - a[i][j]).collect())
            .collect();
        let rhs = matmul(&t(&u0), &diff);
        if z.len() != z.first().map_or(0, Vec::len) {
            return Err(value_error(
                "The poles you've chosen can't be placed. Check the controllability matrix and try another set of poles",
            ));
        }
        gain = from_nd(
            &solve(&nd(&z)?, &nd(&rhs)?, AssumeA::General, false, false)
                .map_err(|_| value_error("The poles you've chosen can't be placed. Check the controllability matrix and try another set of poles"))?,
        );
        tm = tmat;
    }
    let gain: Mat = gain
        .iter()
        .map(|r| r.iter().map(|v| -v).collect())
        .collect();
    let closed: Mat = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| a[i][j] - (0..gain.len()).map(|l| b[i][l] * gain[l][j]).sum::<f64>())
                .collect()
        })
        .collect();
    let ev = eig(&nd(&closed)?)?.values.to_vec();
    let mut real: Vec<Complex<f64>> = ev.iter().copied().filter(|c| c.im == 0.0).collect();
    real.sort_by(|x, y| x.re.total_cmp(&y.re));
    let mut neg: Vec<Complex<f64>> = ev.iter().copied().filter(|c| c.im < 0.0).collect();
    neg.sort_by(|x, y| x.re.total_cmp(&y.re).then(x.im.total_cmp(&y.im)));
    for c in neg {
        real.push(c);
        real.push(Complex::new(c.re, -c.im));
    }
    Ok(PolePlacement {
        gain_matrix: gain,
        computed_poles: real,
        requested_poles: poles,
        x: tm,
        rtol: cur_rtol,
        nb_iter,
        converged,
    })
}
