//! `scipy.spatial.distance`: the distance functions between two vectors, `pdist`, `cdist`, `squareform`, `distance_matrix`.

use crate::special as sp;
use crate::widest::widened;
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
    let width = x.first().map(Vec::len);
    if x.iter().all(|r| Some(r.len()) == width)
        && let Some(direct) = Direct::of(metric)
    {
        let columns = Columns::of(x);
        for (i, row) in x.iter().enumerate() {
            direct.row(row, &columns, i + 1..n, &mut out);
        }
        return Ok(out);
    }
    if x.iter().all(|r| Some(r.len()) == width)
        && let Some(p) = Prepared::new(x, metric)
    {
        let columns = Columns::of(&p.rows);
        for i in 0..n {
            p.row(&p, &columns, i, i + 1..n, &mut out);
        }
        return Ok(out);
    }
    for i in 0..n {
        for j in i + 1..n {
            out.push(metric.distance(&x[i], &x[j])?);
        }
    }
    Ok(out)
}

/// The metrics that are one pass over the coordinates of a pair, computed for several pairs side by side.
#[derive(Clone, Copy)]
enum Direct {
    CityBlock,
    Euclidean,
    SqEuclidean,
    Chebyshev,
}

impl Direct {
    fn of(metric: &Metric) -> Option<Self> {
        match metric {
            Metric::CityBlock => Some(Self::CityBlock),
            Metric::Euclidean => Some(Self::Euclidean),
            Metric::SqEuclidean => Some(Self::SqEuclidean),
            Metric::Chebyshev => Some(Self::Chebyshev),
            _ => None,
        }
    }

    /// The distances of `a` to the rows `js` of `columns` (all as long as `a`), appended to `out`, each summed (or maximised)
    /// in the order of the coordinates as the functions of one pair do.
    fn row(self, a: &[f64], columns: &Columns, js: std::ops::Range<usize>, out: &mut Vec<f64>) {
        // the sum of an empty iterator, where the sums of the functions of one pair start
        let zero: f64 = std::iter::empty::<f64>().sum();
        let same = |_, _: &mut [f64]| {};
        let root = |_, s: &mut [f64]| {
            for v in s {
                *v = v.sqrt();
            }
        };
        match self {
            Self::CityBlock => columns.row(a, js, zero, |s, x, y| s + (x - y).abs(), same, out),
            Self::Euclidean => columns.row(a, js, zero, |s, x, y| s + (x - y) * (x - y), root, out),
            Self::SqEuclidean => {
                columns.row(a, js, zero, |s, x, y| s + (x - y) * (x - y), same, out)
            }
            Self::Chebyshev => columns.row(a, js, 0.0, |s, x, y| s.max((x - y).abs()), same, out),
        }
    }
}

widened! {
    /// The work of [`Columns::row`]: sixteen vectors at a time, then four, then one.
    fn columns_row(
        columns: &Columns,
        a: &[f64],
        js: std::ops::Range<usize>,
        init: f64,
        step: impl Fn(f64, f64, f64) -> f64 + Copy,
        finish: impl Fn(usize, &mut [f64]) + Copy,
        out: &mut Vec<f64>,
    ) {
        let mut j = js.start;
        while j + 16 <= js.end {
            columns.lanes::<16>(a, j, init, step, finish, out);
            j += 16;
        }
        while j + 4 <= js.end {
            columns.lanes::<4>(a, j, init, step, finish, out);
            j += 4;
        }
        while j < js.end {
            columns.lanes::<1>(a, j, init, step, finish, out);
            j += 1;
        }
    }
}

/// Vectors of one length stored coordinate by coordinate (`data[k * n + j]` is coordinate `k` of vector `j`), so that the
/// accumulations of one vector against many run side by side in vector registers.
pub(crate) struct Columns {
    data: Vec<f64>,
    n: usize,
}

impl Columns {
    pub(crate) fn of(rows: &[Vec<f64>]) -> Self {
        let n = rows.len();
        let d = rows.first().map_or(0, Vec::len);
        let mut data = vec![0.0; n * d];
        for (j, r) in rows.iter().enumerate() {
            for (k, &v) in r.iter().enumerate() {
                data[k * n + j] = v;
            }
        }
        Self { data, n }
    }

    /// Appends to `out`, for each vector `j` of `js`, `init` taken through `step(s, a[k], vector_j[k])` for every coordinate `k`
    /// in order, then through `finish`, which is given the values of consecutive vectors and the index of the first of them.
    #[inline(always)]
    pub(crate) fn row(
        &self,
        a: &[f64],
        js: std::ops::Range<usize>,
        init: f64,
        step: impl Fn(f64, f64, f64) -> f64 + Copy,
        finish: impl Fn(usize, &mut [f64]) + Copy,
        out: &mut Vec<f64>,
    ) {
        columns_row(self, a, js, init, step, finish, out);
    }

    /// [`Self::row`] for the `L` vectors from `j`.
    #[inline(always)]
    fn lanes<const L: usize>(
        &self,
        a: &[f64],
        j: usize,
        init: f64,
        step: impl Fn(f64, f64, f64) -> f64,
        finish: impl Fn(usize, &mut [f64]),
        out: &mut Vec<f64>,
    ) {
        let mut s = [init; L];
        for (k, &x) in a.iter().enumerate() {
            let column: &[f64; L] = self.data[k * self.n + j..]
                .first_chunk()
                .expect("the vectors j..j + L exist");
            for (s, &y) in s.iter_mut().zip(column) {
                *s = step(*s, x, y);
            }
        }
        finish(j, &mut s);
        out.extend_from_slice(&s);
    }
}

/// The rows of a set of vectors with what `correlation` and `cosine` compute from one vector alone (the centred values and the sum of
/// their squares), done once per row instead of once per pair; the arithmetic is that of the functions, in the same order.
struct Prepared {
    rows: Vec<Vec<f64>>,
    squares: Vec<f64>,
    centred: bool,
}

impl Prepared {
    fn new(x: &[Vec<f64>], metric: &Metric) -> Option<Self> {
        let centred = match metric {
            Metric::Correlation => true,
            Metric::Cosine => false,
            _ => return None,
        };
        let rows: Vec<Vec<f64>> = x
            .iter()
            .map(|u| {
                if centred {
                    let m = mean(u);
                    u.iter().map(|v| v - m).collect()
                } else {
                    u.clone()
                }
            })
            .collect();
        let squares = rows.iter().map(|r| r.iter().map(|a| a * a).sum()).collect();
        Some(Self {
            rows,
            squares,
            centred,
        })
    }

    /// The distances of row `i` of `self` to the rows `js` of `other` (whose coordinates are `columns`), appended to `out`;
    /// all rows must have the same length.
    fn row(
        &self,
        other: &Self,
        columns: &Columns,
        i: usize,
        js: std::ops::Range<usize>,
        out: &mut Vec<f64>,
    ) {
        let square = self.squares[i];
        let squares = &other.squares[..];
        // the start of the sum of an iterator of f64 is -0.0
        let (a, step) = (&self.rows[i][..], |s, x, y| s + x * y);
        let distance = |j: usize, uv: &mut [f64]| {
            for (uv, &other) in uv.iter_mut().zip(&squares[j..]) {
                *uv = 1.0 - *uv / (square * other).sqrt();
            }
        };
        if self.centred {
            columns.row(a, js, -0.0, step, distance, out);
        } else {
            let clamped = |j, uv: &mut [f64]| {
                distance(j, uv);
                for d in uv {
                    *d = d.clamp(0.0, 2.0);
                }
            };
            columns.row(a, js, -0.0, step, clamped, out);
        }
    }
}

/// `scipy.spatial.distance.cdist(XA, XB, metric)`.
///
/// # Errors
/// `ValueError` for rows of different lengths.
pub fn cdist(xa: &[Vec<f64>], xb: &[Vec<f64>], metric: &Metric) -> Result<Vec<Vec<f64>>> {
    let width = xa.first().map(Vec::len);
    if xa.iter().chain(xb).all(|r| Some(r.len()) == width)
        && let Some(direct) = Direct::of(metric)
    {
        let columns = Columns::of(xb);
        return Ok(xa
            .iter()
            .map(|a| {
                let mut r = Vec::with_capacity(xb.len());
                direct.row(a, &columns, 0..xb.len(), &mut r);
                r
            })
            .collect());
    }
    if xa.iter().chain(xb).all(|r| Some(r.len()) == width)
        && let (Some(pa), Some(pb)) = (Prepared::new(xa, metric), Prepared::new(xb, metric))
    {
        let columns = Columns::of(&pb.rows);
        return Ok((0..xa.len())
            .map(|i| {
                let mut r = Vec::with_capacity(xb.len());
                pa.row(&pb, &columns, i, 0..xb.len(), &mut r);
                r
            })
            .collect());
    }
    xa.iter()
        .map(|a| xb.iter().map(|b| metric.distance(a, b)).collect())
        .collect()
}

/// `scipy.spatial.distance.squareform` from a condensed vector to a square matrix.
///
/// # Errors
/// `ValueError` if the length is not a triangular number.
#[allow(clippy::needless_range_loop)]
pub fn squareform(condensed: &[f64]) -> Result<Vec<Vec<f64>>> {
    let len = condensed.len();
    let d = ((1.0 + (1.0 + 8.0 * len as f64).sqrt()) / 2.0).ceil() as usize;
    if d * (d - 1) / 2 != len {
        return Err(value_error(
            "Incompatible vector size. It must be a binomial coefficient n choose 2 for some integer n >= 2.",
        ));
    }
    // the upper triangle row by row (whole slices of the condensed vector), then mirrored in blocks of 8 columns so that the strided
    // writes of the lower triangle reuse the same few cache lines
    let mut m: Vec<Vec<f64>> = vec![vec![0.0; d]; d];
    let mut k = 0;
    for (i, row) in m.iter_mut().enumerate() {
        let w = d - i - 1;
        row[i + 1..].copy_from_slice(&condensed[k..k + w]);
        k += w;
    }
    const B: usize = 8;
    for bi in (0..d).step_by(B) {
        let ie = (bi + B).min(d);
        for bj in (bi..d).step_by(B) {
            let je = (bj + B).min(d);
            for i in bi..ie {
                for j in bj.max(i + 1)..je {
                    let v = m[i][j];
                    m[j][i] = v;
                }
            }
        }
    }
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

#[cfg(test)]
mod squareform_tests {
    use super::*;

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn square_matrix_is_symmetric_with_the_condensed_values() {
        for d in [1_usize, 2, 3, 8, 9, 17, 50] {
            let len = d * (d - 1) / 2;
            let c: Vec<f64> = (0..len).map(|k| k as f64 + 1.0).collect();
            let m = squareform(&c).unwrap();
            assert_eq!(m.len(), d);
            let mut k = 0;
            for i in 0..d {
                assert_eq!(m[i][i], 0.0);
                for j in i + 1..d {
                    assert_eq!(m[i][j], c[k]);
                    assert_eq!(m[j][i], c[k]);
                    k += 1;
                }
            }
            assert_eq!(squareform_to_condensed(&m).unwrap(), c);
        }
        assert!(squareform(&[1.0, 2.0]).is_err());
        let nan = squareform(&[f64::NAN]).unwrap();
        assert!(nan[0][1].is_nan() && nan[1][0].is_nan());
    }
}

#[cfg(test)]
mod column_tests {
    use super::*;

    #[test]
    fn pairs_side_by_side_have_the_bits_of_single_pairs() {
        let x: Vec<Vec<f64>> = (0..43)
            .map(|i| {
                (0..7)
                    .map(|k| f64::from(i * 13 + k * k * 5).sin() * 10.0)
                    .collect()
            })
            .collect();
        for metric in [
            Metric::CityBlock,
            Metric::Euclidean,
            Metric::SqEuclidean,
            Metric::Chebyshev,
            Metric::Cosine,
            Metric::Correlation,
        ] {
            let all = pdist(&x, &metric).unwrap();
            let pairs = (0..x.len()).flat_map(|i| (i + 1..x.len()).map(move |j| (i, j)));
            for (d, (i, j)) in all.iter().zip(pairs) {
                let one = metric.distance(&x[i], &x[j]).unwrap();
                assert_eq!(d.to_bits(), one.to_bits(), "{metric:?} {i} {j}");
            }
        }
    }
}
