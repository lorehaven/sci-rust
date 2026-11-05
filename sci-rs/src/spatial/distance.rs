//! `scipy.spatial.distance`: the distance functions between two vectors, `pdist`, `cdist`, `squareform`, `distance_matrix`.

use crate::special as sp;
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn check(u: &[f64], v: &[f64]) -> Result<()> {
    if u.len() != v.len() {
        return Err(value_error("Input vector should have the same length."));
    }
    Ok(())
}

/// `scipy.spatial.distance.minkowski(u, v, p, w)`.
///
/// # Errors
/// `ValueError` for `p < 1`, negative weights, or vectors of different lengths.
pub fn minkowski(u: &[f64], v: &[f64], p: f64, w: Option<&[f64]>) -> Result<f64> {
    check(u, v)?;
    if p < 1.0 {
        return Err(value_error("p must be at least 1"));
    }
    if w.is_some_and(|w| w.iter().any(|x| *x < 0.0) || w.len() != u.len()) {
        return Err(value_error(
            "weights must be non-negative and as long as the vectors",
        ));
    }
    let wt = |i: usize| w.map_or(1.0, |w| w[i]);
    if p == 1.0 {
        return Ok(u
            .iter()
            .zip(v)
            .enumerate()
            .map(|(i, (a, b))| wt(i) * (a - b).abs())
            .sum());
    }
    if p == 2.0 {
        return Ok(u
            .iter()
            .zip(v)
            .enumerate()
            .map(|(i, (a, b))| wt(i) * (a - b) * (a - b))
            .sum::<f64>()
            .sqrt());
    }
    if p.is_infinite() {
        return Ok(u
            .iter()
            .zip(v)
            .enumerate()
            .filter(|(i, _)| wt(*i) > 0.0)
            .map(|(_, (a, b))| (a - b).abs())
            .fold(0.0, f64::max));
    }
    Ok(u.iter()
        .zip(v)
        .enumerate()
        .map(|(i, (a, b))| wt(i) * (a - b).abs().powf(p))
        .sum::<f64>()
        .powf(1.0 / p))
}

/// `euclidean(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn euclidean(u: &[f64], v: &[f64]) -> Result<f64> {
    minkowski(u, v, 2.0, None)
}

/// `sqeuclidean(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn sqeuclidean(u: &[f64], v: &[f64]) -> Result<f64> {
    check(u, v)?;
    Ok(u.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum())
}

/// `cityblock(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn cityblock(u: &[f64], v: &[f64]) -> Result<f64> {
    minkowski(u, v, 1.0, None)
}

/// `chebyshev(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn chebyshev(u: &[f64], v: &[f64]) -> Result<f64> {
    minkowski(u, v, f64::INFINITY, None)
}

/// `braycurtis(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn braycurtis(u: &[f64], v: &[f64]) -> Result<f64> {
    check(u, v)?;
    let num: f64 = u.iter().zip(v).map(|(a, b)| (a - b).abs()).sum();
    let den: f64 = u.iter().zip(v).map(|(a, b)| (a + b).abs()).sum();
    Ok(num / den)
}

/// `canberra(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn canberra(u: &[f64], v: &[f64]) -> Result<f64> {
    check(u, v)?;
    Ok(u.iter()
        .zip(v)
        .map(|(a, b)| {
            let d = a.abs() + b.abs();
            if d == 0.0 { 0.0 } else { (a - b).abs() / d }
        })
        .sum())
}

fn mean(a: &[f64]) -> f64 {
    a.iter().sum::<f64>() / a.len() as f64
}

/// `correlation(u, v)`: one minus the Pearson correlation.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn correlation(u: &[f64], v: &[f64]) -> Result<f64> {
    check(u, v)?;
    let (mu, mv) = (mean(u), mean(v));
    let um: Vec<f64> = u.iter().map(|x| x - mu).collect();
    let vm: Vec<f64> = v.iter().map(|x| x - mv).collect();
    let uv: f64 = um.iter().zip(&vm).map(|(a, b)| a * b).sum();
    let uu: f64 = um.iter().map(|a| a * a).sum();
    let vv: f64 = vm.iter().map(|a| a * a).sum();
    Ok(1.0 - uv / (uu * vv).sqrt())
}

/// `cosine(u, v)`: one minus the cosine similarity.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn cosine(u: &[f64], v: &[f64]) -> Result<f64> {
    check(u, v)?;
    let uv: f64 = u.iter().zip(v).map(|(a, b)| a * b).sum();
    let uu: f64 = u.iter().map(|a| a * a).sum();
    let vv: f64 = v.iter().map(|a| a * a).sum();
    Ok((1.0 - uv / (uu * vv).sqrt()).clamp(0.0, 2.0))
}

/// `hamming(u, v, w)`: the (weighted) fraction of positions in which the vectors differ.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn hamming(u: &[f64], v: &[f64], w: Option<&[f64]>) -> Result<f64> {
    check(u, v)?;
    let wt = |i: usize| w.map_or(1.0, |w| w[i]);
    let total: f64 = (0..u.len()).map(wt).sum();
    let diff: f64 = u
        .iter()
        .zip(v)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, _)| wt(i))
        .sum();
    Ok(diff / total)
}

/// The counts of a pair of boolean vectors: `(ntt, ntf, nft, nff)`.
fn bool_counts(u: &[f64], v: &[f64]) -> Result<(f64, f64, f64, f64)> {
    check(u, v)?;
    let (mut tt, mut tf, mut ft, mut ff) = (0.0, 0.0, 0.0, 0.0);
    for (a, b) in u.iter().zip(v) {
        match (*a != 0.0, *b != 0.0) {
            (true, true) => tt += 1.0,
            (true, false) => tf += 1.0,
            (false, true) => ft += 1.0,
            (false, false) => ff += 1.0,
        }
    }
    Ok((tt, tf, ft, ff))
}

/// `jaccard(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn jaccard(u: &[f64], v: &[f64]) -> Result<f64> {
    let (tt, tf, ft, _) = bool_counts(u, v)?;
    let denom = tt + tf + ft;
    Ok(if denom == 0.0 { 0.0 } else { (tf + ft) / denom })
}

/// `dice(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn dice(u: &[f64], v: &[f64]) -> Result<f64> {
    let (tt, tf, ft, _) = bool_counts(u, v)?;
    Ok((tf + ft) / (2.0 * tt + tf + ft))
}

/// `kulczynski1(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn kulczynski1(u: &[f64], v: &[f64]) -> Result<f64> {
    let (tt, tf, ft, _) = bool_counts(u, v)?;
    Ok(tt / (tf + ft))
}

/// `rogerstanimoto(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn rogerstanimoto(u: &[f64], v: &[f64]) -> Result<f64> {
    let (tt, tf, ft, ff) = bool_counts(u, v)?;
    let r = 2.0 * (tf + ft);
    Ok(r / (tt + ff + r))
}

/// `russellrao(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn russellrao(u: &[f64], v: &[f64]) -> Result<f64> {
    let (tt, ..) = bool_counts(u, v)?;
    let n = u.len() as f64;
    Ok((n - tt) / n)
}

/// `sokalmichener(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn sokalmichener(u: &[f64], v: &[f64]) -> Result<f64> {
    rogerstanimoto(u, v)
}

/// `sokalsneath(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn sokalsneath(u: &[f64], v: &[f64]) -> Result<f64> {
    let (tt, tf, ft, _) = bool_counts(u, v)?;
    let r = 2.0 * (tf + ft);
    Ok(r / (tt + r))
}

/// `yule(u, v)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn yule(u: &[f64], v: &[f64]) -> Result<f64> {
    let (tt, tf, ft, ff) = bool_counts(u, v)?;
    let half = tf * ft;
    Ok(if half == 0.0 {
        0.0
    } else {
        2.0 * half / (tt * ff + half)
    })
}

/// `jensenshannon(p, q, base)`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn jensenshannon(p: &[f64], q: &[f64], base: Option<f64>) -> Result<f64> {
    check(p, q)?;
    let (sp_, sq) = (p.iter().sum::<f64>(), q.iter().sum::<f64>());
    let p: Vec<f64> = p.iter().map(|v| v / sp_).collect();
    let q: Vec<f64> = q.iter().map(|v| v / sq).collect();
    let m: Vec<f64> = p.iter().zip(&q).map(|(a, b)| (a + b) / 2.0).collect();
    let left: f64 = p.iter().zip(&m).map(|(a, b)| sp::rel_entr(*a, *b)).sum();
    let right: f64 = q.iter().zip(&m).map(|(a, b)| sp::rel_entr(*a, *b)).sum();
    let mut js = (left + right) / 2.0;
    if let Some(b) = base {
        js /= b.ln();
    }
    Ok(js.sqrt())
}

/// `mahalanobis(u, v, VI)` with `VI` the inverse covariance matrix (row-major, square).
///
/// # Errors
/// `ValueError` for shapes that do not fit.
pub fn mahalanobis(u: &[f64], v: &[f64], vi: &[Vec<f64>]) -> Result<f64> {
    check(u, v)?;
    if vi.len() != u.len() || vi.iter().any(|r| r.len() != u.len()) {
        return Err(value_error(
            "VI must be a square matrix as large as the vectors",
        ));
    }
    let d: Vec<f64> = u.iter().zip(v).map(|(a, b)| a - b).collect();
    let m: f64 = (0..d.len())
        .map(|i| d[i] * (0..d.len()).map(|j| vi[i][j] * d[j]).sum::<f64>())
        .sum();
    Ok(m.sqrt())
}

/// `seuclidean(u, v, V)`: the standardised Euclidean distance with the variances `V`.
///
/// # Errors
/// `ValueError` for vectors of different lengths.
pub fn seuclidean(u: &[f64], v: &[f64], var: &[f64]) -> Result<f64> {
    check(u, v)?;
    check(u, var)?;
    Ok(u.iter()
        .zip(v)
        .zip(var)
        .map(|((a, b), s)| (a - b) * (a - b) / s)
        .sum::<f64>()
        .sqrt())
}

/// A metric for [`pdist`] and [`cdist`].
#[derive(Clone, Debug, PartialEq)]
pub enum Metric {
    /// Braycurtis.
    BrayCurtis,
    /// Canberra.
    Canberra,
    /// Chebyshev.
    Chebyshev,
    /// City block.
    CityBlock,
    /// Correlation.
    Correlation,
    /// Cosine.
    Cosine,
    /// Dice.
    Dice,
    /// Euclidean.
    Euclidean,
    /// Hamming.
    Hamming,
    /// Jaccard.
    Jaccard,
    /// Jensen-Shannon.
    JensenShannon,
    /// Kulczynski 1.
    Kulczynski1,
    /// Mahalanobis with the inverse covariance.
    Mahalanobis(Vec<Vec<f64>>),
    /// Minkowski of order `p`.
    Minkowski(f64),
    /// Rogers-Tanimoto.
    RogersTanimoto,
    /// Russell-Rao.
    RussellRao,
    /// Standardised Euclidean with the variances.
    SEuclidean(Vec<f64>),
    /// Sokal-Michener.
    SokalMichener,
    /// Sokal-Sneath.
    SokalSneath,
    /// Squared Euclidean.
    SqEuclidean,
    /// Yule.
    Yule,
}

impl Metric {
    /// The distance between two vectors.
    ///
    /// # Errors
    /// `ValueError` for vectors of different lengths or invalid parameters.
    pub fn distance(&self, u: &[f64], v: &[f64]) -> Result<f64> {
        match self {
            Metric::BrayCurtis => braycurtis(u, v),
            Metric::Canberra => canberra(u, v),
            Metric::Chebyshev => chebyshev(u, v),
            Metric::CityBlock => cityblock(u, v),
            Metric::Correlation => correlation(u, v),
            Metric::Cosine => cosine(u, v),
            Metric::Dice => dice(u, v),
            Metric::Euclidean => euclidean(u, v),
            Metric::Hamming => hamming(u, v, None),
            Metric::Jaccard => jaccard(u, v),
            Metric::JensenShannon => jensenshannon(u, v, None),
            Metric::Kulczynski1 => kulczynski1(u, v),
            Metric::Mahalanobis(vi) => mahalanobis(u, v, vi),
            Metric::Minkowski(p) => minkowski(u, v, *p, None),
            Metric::RogersTanimoto => rogerstanimoto(u, v),
            Metric::RussellRao => russellrao(u, v),
            Metric::SEuclidean(var) => seuclidean(u, v, var),
            Metric::SokalMichener => sokalmichener(u, v),
            Metric::SokalSneath => sokalsneath(u, v),
            Metric::SqEuclidean => sqeuclidean(u, v),
            Metric::Yule => yule(u, v),
        }
    }
}

/// `scipy.spatial.distance.pdist(X, metric)`: the condensed distance matrix of the rows of `x`.
///
/// # Errors
/// `ValueError` for rows of different lengths.
pub fn pdist(x: &[Vec<f64>], metric: &Metric) -> Result<Vec<f64>> {
    let n = x.len();
    let mut out = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            out.push(metric.distance(&x[i], &x[j])?);
        }
    }
    Ok(out)
}

/// `scipy.spatial.distance.cdist(XA, XB, metric)`.
///
/// # Errors
/// `ValueError` for rows of different lengths.
pub fn cdist(xa: &[Vec<f64>], xb: &[Vec<f64>], metric: &Metric) -> Result<Vec<Vec<f64>>> {
    xa.iter()
        .map(|a| xb.iter().map(|b| metric.distance(a, b)).collect())
        .collect()
}

/// `scipy.spatial.distance.squareform` from a condensed vector to a square matrix.
///
/// # Errors
/// `ValueError` if the length is not a triangular number.
pub fn squareform(condensed: &[f64]) -> Result<Vec<Vec<f64>>> {
    let len = condensed.len();
    let d = ((1.0 + (1.0 + 8.0 * len as f64).sqrt()) / 2.0).ceil() as usize;
    if d * (d - 1) / 2 != len {
        return Err(value_error(
            "Incompatible vector size. It must be a binomial coefficient n choose 2 for some integer n >= 2.",
        ));
    }
    let mut flat = vec![0.0; d * d];
    let mut k = 0;
    for i in 0..d {
        for j in i + 1..d {
            flat[i * d + j] = condensed[k];
            flat[j * d + i] = condensed[k];
            k += 1;
        }
    }
    let m: Vec<Vec<f64>> = flat.chunks(d).map(<[f64]>::to_vec).collect();
    Ok(m)
}

/// `scipy.spatial.distance.squareform` from a square symmetric matrix with zero diagonal to a condensed vector.
///
/// # Errors
/// `ValueError` for a matrix that is not square, symmetric and zero on the diagonal.
pub fn squareform_to_condensed(m: &[Vec<f64>]) -> Result<Vec<f64>> {
    let d = m.len();
    if m.iter().any(|r| r.len() != d) {
        return Err(value_error("The matrix argument must be square."));
    }
    if (0..d).any(|i| m[i][i] != 0.0) {
        return Err(value_error("Distance matrix 'X' diagonal must be zero."));
    }
    if (0..d).any(|i| (0..d).any(|j| m[i][j] != m[j][i])) {
        return Err(value_error("Distance matrix 'X' must be symmetric."));
    }
    Ok((0..d)
        .flat_map(|i| (i + 1..d).map(move |j| (i, j)))
        .map(|(i, j)| m[i][j])
        .collect())
}

/// `scipy.spatial.distance_matrix(x, y, p)`: the Minkowski distances between the rows.
///
/// # Errors
/// `ValueError` for rows of different lengths or `p < 1`.
pub fn distance_matrix(x: &[Vec<f64>], y: &[Vec<f64>], p: f64) -> Result<Vec<Vec<f64>>> {
    x.iter()
        .map(|a| y.iter().map(|b| minkowski(a, b, p, None)).collect())
        .collect()
}
