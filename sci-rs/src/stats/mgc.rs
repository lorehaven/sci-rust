//! `scipy.stats.multiscale_graphcorr`: the multiscale graph correlation independence test, following
//! `scipy/stats/_mgc.py` and the local-correlation routines of `_stats.pyx`.

use num_rs::ndarray::NdArray;
use num_rs::random::RandomState;

use crate::ndimage::label;
use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(m: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, m)
}

type Mat = Vec<Vec<f64>>;

/// What [`multiscale_graphcorr`] returns.
#[derive(Clone, Debug)]
pub struct MgcResult {
    /// The MGC statistic.
    pub statistic: f64,
    /// The permutation p-value.
    pub pvalue: f64,
    /// The MGC map of the local correlations.
    pub mgc_map: Mat,
    /// The optimal scale: `[k, l]`, or the single value `m n` when the map has one row or column.
    pub opt_scale: Vec<usize>,
    /// The statistic of every permutation.
    pub null_dist: Vec<f64>,
}

fn cdist(x: &[Vec<f64>]) -> Mat {
    x.iter()
        .map(|a| {
            x.iter()
                .map(|b| {
                    a.iter()
                        .zip(b)
                        .map(|(p, q)| (p - q).powi(2))
                        .sum::<f64>()
                        .sqrt()
                })
                .collect()
        })
        .collect()
}

/// The dense rank (starting at 1, ties equal) of every column.
fn rank_columns(d: &Mat) -> Vec<Vec<usize>> {
    let n = d.len();
    let mut out = vec![vec![0; n]; n];
    for j in 0..n {
        let mut vals: Vec<f64> = (0..n).map(|i| d[i][j]).collect();
        vals.sort_by(f64::total_cmp);
        vals.dedup();
        for i in 0..n {
            out[i][j] = vals.partition_point(|&v| v < d[i][j]) + 1;
        }
    }
    out
}

/// Column centring by `n / (n - 1)` times the column mean, with a zero diagonal.
fn center(d: &Mat) -> Mat {
    let n = d.len();
    let mut out = d.clone();
    for j in 0..n {
        let mean = (0..n).map(|i| d[i][j]).sum::<f64>() / n as f64 * n as f64 / (n - 1) as f64;
        for row in &mut out {
            row[j] -= mean;
        }
    }
    for (i, row) in out.iter_mut().enumerate() {
        row[i] = 0.0;
    }
    out
}

/// `_local_covariance(a, b, rank_a, rank_b)`: `b` and `rank_b` are indexed as they are passed (already transposed).
fn local_covariance(a: &Mat, b: &Mat, ra: &[Vec<usize>], rb: &[Vec<usize>]) -> Mat {
    let n = a.len();
    let nx = ra.iter().flatten().copied().max().unwrap_or(1);
    let ny = rb.iter().flatten().copied().max().unwrap_or(1);
    let mut cov = vec![vec![0.0; ny]; nx];
    let (mut ex, mut ey) = (vec![0.0; nx], vec![0.0; ny]);
    for i in 0..n {
        for j in 0..n {
            let (x, y) = (a[i][j], b[i][j]);
            let (k, l) = (ra[i][j] - 1, rb[i][j] - 1);
            cov[k][l] += x * y;
            ex[k] += x;
            ey[l] += y;
        }
    }
    for k in 1..nx {
        cov[k][0] += cov[k - 1][0];
        ex[k] += ex[k - 1];
    }
    for l in 1..ny {
        cov[0][l] += cov[0][l - 1];
        ey[l] += ey[l - 1];
    }
    for k in 0..nx.saturating_sub(1) {
        for l in 0..ny.saturating_sub(1) {
            let add = cov[k + 1][l] + cov[k][l + 1] - cov[k][l];
            cov[k + 1][l + 1] += add;
        }
    }
    let n2 = (n * n) as f64;
    for k in 0..nx {
        for l in 0..ny {
            cov[k][l] -= ex[k] * ey[l] / n2;
        }
    }
    cov
}

fn transpose<T: Copy>(m: &[Vec<T>]) -> Vec<Vec<T>> {
    (0..m[0].len())
        .map(|j| m.iter().map(|r| r[j]).collect())
        .collect()
}

/// `_local_correlations(distx, disty, 'mgc')`.
fn local_correlations(distx: &Mat, disty: &Mat) -> Mat {
    let (rx, ry) = (rank_columns(distx), rank_columns(disty));
    let (cx, cy) = (center(distx), center(disty));
    let (cyt, ryt) = (transpose(&cy), transpose(&ry));
    let (cxt, rxt) = (transpose(&cx), transpose(&rx));
    let cov = local_covariance(&cx, &cyt, &rx, &ryt);
    let varx_full = local_covariance(&cx, &cxt, &rx, &rxt);
    let vary_full = local_covariance(&cy, &transpose(&cy), &ry, &transpose(&ry));
    let varx: Vec<f64> = (0..varx_full.len()).map(|i| varx_full[i][i]).collect();
    let vary: Vec<f64> = (0..vary_full.len()).map(|i| vary_full[i][i]).collect();
    let mut corr = vec![vec![0.0; vary.len()]; varx.len()];
    for k in 0..varx.len() {
        for l in 0..vary.len() {
            let mut c = cov[k][l] / (varx[k] * vary[l]).sqrt();
            if c > 1.0 {
                c = 1.0;
            }
            if varx[k] <= 0.0 || vary[l] <= 0.0 {
                c = 0.0;
            }
            corr[k][l] = c;
        }
    }
    corr
}

fn threshold_mgc_map(map: &Mat, samp_size: usize) -> Result<Vec<Vec<bool>>> {
    let (m, n) = (map.len(), map[0].len());
    let s = samp_size as f64;
    let per_sig = 1.0 - 0.02 / s;
    let t = s * (s - 3.0) / 4.0 - 0.5;
    let threshold = (sp::betaincinv(t, t, per_sig) * 2.0 - 1.0).max(map[m - 1][n - 1]);
    let sig: Vec<Vec<bool>> = map
        .iter()
        .map(|r| r.iter().map(|&v| v > threshold).collect())
        .collect();
    if !sig.iter().flatten().any(|&b| b) {
        return Ok(vec![vec![false]]);
    }
    let flat: Vec<f64> = sig
        .iter()
        .flatten()
        .map(|&b| if b { 1.0 } else { 0.0 })
        .collect();
    let (lab, count) = label(&NdArray::from_vec(flat, &[m, n])?, 1)?;
    let lab = lab.to_vec();
    let mut counts = vec![0_usize; count + 1];
    for &v in &lab {
        counts[v as usize] += 1;
    }
    // the first label with the largest count, skipping the background
    let mut best = 1;
    for l in 1..=count {
        if counts[l] > counts[best] {
            best = l;
        }
    }
    Ok((0..m)
        .map(|i| (0..n).map(|j| lab[i * n + j] as usize == best).collect())
        .collect())
}

fn smooth_mgc_map(sig: &[Vec<bool>], map: &Mat) -> (f64, Vec<usize>) {
    let (m, n) = (map.len(), map[0].len());
    let mut stat = map[m - 1][n - 1];
    let mut opt = vec![m, n];
    let area = sig.iter().flatten().filter(|&&b| b).count();
    if area > 0 && sig.len() == m && sig[0].len() == n {
        let need = ((0.02 * m.max(n) as f64).ceil() as usize) * m.min(n);
        if area >= need {
            let max_corr = (0..m)
                .flat_map(|i| (0..n).map(move |j| (i, j)))
                .filter(|&(i, j)| sig[i][j])
                .map(|(i, j)| map[i][j])
                .fold(f64::NEG_INFINITY, f64::max);
            if max_corr >= stat {
                stat = max_corr;
                let mut best = 0;
                for i in 0..m {
                    for j in 0..n {
                        if map[i][j] >= max_corr && sig[i][j] {
                            best = best.max(i * n + j);
                        }
                    }
                }
                opt = vec![best / n + 1, best % n + 1];
            }
        }
    }
    (stat, opt)
}

fn mgc_stat(distx: &Mat, disty: &Mat) -> Result<(f64, Mat, Vec<usize>)> {
    let map = local_correlations(distx, disty);
    let (m, n) = (map.len(), map[0].len());
    if m == 1 || n == 1 {
        return Ok((map[m - 1][n - 1], map, vec![m * n]));
    }
    let sig = threshold_mgc_map(&map, distx.len() - 1)?;
    let (stat, opt) = smooth_mgc_map(&sig, &map);
    Ok((stat, map, opt))
}

fn two_sample(u: &[Vec<f64>], v: &[Vec<f64>]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let x: Vec<Vec<f64>> = u.iter().chain(v).cloned().collect();
    let y = (0..x.len())
        .map(|i| vec![if i < u.len() { 0.0 } else { 1.0 }])
        .collect();
    (x, y)
}

/// `scipy.stats.multiscale_graphcorr(x, y, reps=reps, random_state=seed)` with Euclidean distances. With samples of
/// different sizes (and equal dimension) the two-sample test is run. `seed` seeds the legacy `RandomState` that SciPy
/// builds from an integer; `None` uses operating-system entropy.
///
/// # Errors
/// `ValueError` for fewer than five observations, mismatched shapes, or non-finite values.
pub fn multiscale_graphcorr(
    x: &[Vec<f64>],
    y: &[Vec<f64>],
    reps: usize,
    seed: Option<u64>,
) -> Result<MgcResult> {
    if x.iter().chain(y).flatten().any(|v| !v.is_finite()) {
        return Err(value_error("Inputs contain NaNs or infinities"));
    }
    let (nx, ny) = (x.len(), y.len());
    let (px, py) = (x.first().map_or(0, Vec::len), y.first().map_or(0, Vec::len));
    let mut twosamp = false;
    if nx != ny {
        if px == py {
            twosamp = true;
        } else {
            return Err(value_error(
                "Shape mismatch, x and y must have shape [n, p] and [n, q] or have shape [n, p] and [m, p].",
            ));
        }
    }
    if nx < 5 || ny < 5 {
        return Err(value_error(
            "MGC requires at least 5 samples to give reasonable results.",
        ));
    }
    let (xx, yy) = if twosamp {
        two_sample(x, y)
    } else {
        (x.to_vec(), y.to_vec())
    };
    mgc_from_distances(&cdist(&xx), &cdist(&yy), reps, seed)
}

/// The test on given distance matrices (`compute_distance=None`).
///
/// # Errors
/// `ValueError` for non-square or mismatched matrices, or fewer than five observations.
pub fn mgc_from_distances(
    distx: &Mat,
    disty: &Mat,
    reps: usize,
    seed: Option<u64>,
) -> Result<MgcResult> {
    let n = distx.len();
    if n < 5 || disty.len() != n || distx.iter().chain(disty).any(|r| r.len() != n) {
        return Err(value_error(
            "MGC needs square distance matrices of at least five observations.",
        ));
    }
    let (statistic, mgc_map, opt_scale) = mgc_stat(distx, disty)?;
    let mut rng = match seed {
        Some(s) => RandomState::new(s)?,
        None => RandomState::from_os_entropy(),
    };
    let mut null_dist = Vec::with_capacity(reps);
    let seeds: Vec<Vec<u32>> = (0..reps)
        .map(|_| Ok(rng.randint::<u32>(0, 1_i128 << 32, &[4])?.to_vec()))
        .collect::<Result<_>>()?;
    for s in &seeds {
        let mut st = RandomState::from_array(s)?;
        let order: Vec<usize> = st.permutation(n).into_iter().map(|v| v as usize).collect();
        let permy: Mat = order
            .iter()
            .map(|&i| order.iter().map(|&j| disty[i][j]).collect())
            .collect();
        null_dist.push(mgc_stat(distx, &permy)?.0);
    }
    let count = null_dist.iter().filter(|&&v| v >= statistic).count();
    Ok(MgcResult {
        statistic,
        pvalue: (1 + count) as f64 / (1 + reps) as f64,
        mgc_map,
        opt_scale,
        null_dist,
    })
}
