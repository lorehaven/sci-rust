//! Peak finding: `find_peaks`, `peak_prominences`, `peak_widths`, `argrelextrema`-style helpers.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The local maxima (plateaus count as one, at the middle): `(midpoints, left_edges, right_edges)`.
fn local_maxima_1d(x: &[f64]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    // room for a peak every fourth sample, so that the lists of a noisy signal are not moved while they grow
    let room = x.len() / 4;
    let (mut mid, mut left, mut right) = (
        Vec::with_capacity(room),
        Vec::with_capacity(room),
        Vec::with_capacity(room),
    );
    if x.len() < 3 {
        return (mid, left, right);
    }
    let mut i = 1;
    let i_max = x.len() - 1;
    while i < i_max {
        if x[i - 1] < x[i] {
            let mut ahead = i + 1;
            while ahead < i_max && x[ahead] == x[i] {
                ahead += 1;
            }
            if x[ahead] < x[i] {
                left.push(i);
                right.push(ahead - 1);
                mid.push((i + ahead - 1) / 2);
                i = ahead;
            }
        }
        i += 1;
    }
    (mid, left, right)
}

/// The result of [`peak_prominences`].
#[derive(Clone, Debug, PartialEq)]
pub struct Prominences {
    /// The prominences.
    pub prominences: Vec<f64>,
    /// The left bases.
    pub left_bases: Vec<usize>,
    /// The right bases.
    pub right_bases: Vec<usize>,
}

/// `scipy.signal.peak_prominences(x, peaks, wlen)`.
///
/// # Errors
/// `ValueError` for a peak index outside `x`.
pub fn peak_prominences(x: &[f64], peaks: &[usize], wlen: Option<usize>) -> Result<Prominences> {
    let n = x.len();
    let mut out = Prominences {
        prominences: Vec::new(),
        left_bases: Vec::new(),
        right_bases: Vec::new(),
    };
    for &peak in peaks {
        if peak >= n {
            return Err(value_error(format!(
                "peak {peak} is not a valid index for `x`"
            )));
        }
        let (mut i_min, mut i_max) = (0usize, n - 1);
        if let Some(w) = wlen.filter(|w| *w >= 2) {
            i_min = peak.saturating_sub(w / 2).max(i_min);
            i_max = (peak + w / 2).min(i_max);
        }
        let mut i = peak as isize;
        let (mut left_min, mut left_base) = (x[peak], peak);
        while i_min as isize <= i && x[i as usize] <= x[peak] {
            if x[i as usize] < left_min {
                left_min = x[i as usize];
                left_base = i as usize;
            }
            i -= 1;
        }
        let mut i = peak;
        let (mut right_min, mut right_base) = (x[peak], peak);
        while i <= i_max && x[i] <= x[peak] {
            if x[i] < right_min {
                right_min = x[i];
                right_base = i;
            }
            i += 1;
        }
        out.prominences.push(x[peak] - left_min.max(right_min));
        out.left_bases.push(left_base);
        out.right_bases.push(right_base);
    }
    Ok(out)
}

/// The result of [`peak_widths`].
#[derive(Clone, Debug, PartialEq)]
pub struct Widths {
    /// The widths.
    pub widths: Vec<f64>,
    /// The heights at which the widths are measured.
    pub width_heights: Vec<f64>,
    /// The interpolated left positions.
    pub left_ips: Vec<f64>,
    /// The interpolated right positions.
    pub right_ips: Vec<f64>,
}

/// `scipy.signal.peak_widths(x, peaks, rel_height, prominence_data)`.
///
/// # Errors
/// `ValueError` for a negative `rel_height` or an invalid peak.
pub fn peak_widths(
    x: &[f64],
    peaks: &[usize],
    rel_height: f64,
    prominence_data: Option<&Prominences>,
    wlen: Option<usize>,
) -> Result<Widths> {
    if rel_height < 0.0 {
        return Err(value_error("`rel_height` must be greater or equal to 0.0"));
    }
    let computed;
    let pd = match prominence_data {
        Some(p) => p,
        None => {
            computed = peak_prominences(x, peaks, wlen)?;
            &computed
        }
    };
    let mut out = Widths {
        widths: Vec::new(),
        width_heights: Vec::new(),
        left_ips: Vec::new(),
        right_ips: Vec::new(),
    };
    for (p, &peak) in peaks.iter().enumerate() {
        let (i_min, i_max) = (pd.left_bases[p], pd.right_bases[p]);
        if peak >= x.len() || i_min > peak || peak > i_max {
            return Err(value_error(format!(
                "prominence data is invalid for peak {peak}"
            )));
        }
        let height = x[peak] - pd.prominences[p] * rel_height;
        let mut i = peak;
        while i_min < i && height < x[i] {
            i -= 1;
        }
        let mut left_ip = i as f64;
        if x[i] < height {
            left_ip += (height - x[i]) / (x[i + 1] - x[i]);
        }
        let mut i = peak;
        while i < i_max && height < x[i] {
            i += 1;
        }
        let mut right_ip = i as f64;
        if x[i] < height {
            right_ip -= (height - x[i]) / (x[i - 1] - x[i]);
        }
        out.widths.push(right_ip - left_ip);
        out.width_heights.push(height);
        out.left_ips.push(left_ip);
        out.right_ips.push(right_ip);
    }
    Ok(out)
}

/// An interval condition: `(minimum, maximum)`, either optional.
pub type Bounds = (Option<f64>, Option<f64>);

/// The conditions of [`find_peaks`].
#[derive(Clone, Debug, Default)]
pub struct PeakConditions {
    /// Required height of peaks.
    pub height: Option<Bounds>,
    /// Required vertical distance to the neighbours.
    pub threshold: Option<Bounds>,
    /// Required minimal horizontal distance between peaks.
    pub distance: Option<f64>,
    /// Required prominence.
    pub prominence: Option<Bounds>,
    /// Required width.
    pub width: Option<Bounds>,
    /// Window length for the prominence.
    pub wlen: Option<usize>,
    /// Relative height at which the width is measured (`0.5`).
    pub rel_height: Option<f64>,
    /// Required size of the flat top.
    pub plateau_size: Option<Bounds>,
}

/// The peaks found and their properties (as far as the conditions asked for them).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Peaks {
    /// The indices of the peaks.
    pub peaks: Vec<usize>,
    /// Heights of the peaks.
    pub peak_heights: Vec<f64>,
    /// Distances to the left neighbour.
    pub left_thresholds: Vec<f64>,
    /// Distances to the right neighbour.
    pub right_thresholds: Vec<f64>,
    /// Prominences.
    pub prominences: Vec<f64>,
    /// Left bases.
    pub left_bases: Vec<usize>,
    /// Right bases.
    pub right_bases: Vec<usize>,
    /// Widths.
    pub widths: Vec<f64>,
    /// Heights at which the widths were measured.
    pub width_heights: Vec<f64>,
    /// Left interpolated positions.
    pub left_ips: Vec<f64>,
    /// Right interpolated positions.
    pub right_ips: Vec<f64>,
    /// Sizes of the flat tops.
    pub plateau_sizes: Vec<usize>,
    /// Left edges of the flat tops.
    pub left_edges: Vec<usize>,
    /// Right edges of the flat tops.
    pub right_edges: Vec<usize>,
}

fn keep_by(values: &[f64], bounds: Bounds) -> Vec<bool> {
    values
        .iter()
        .map(|&v| bounds.0.is_none_or(|lo| v >= lo) && bounds.1.is_none_or(|hi| v <= hi))
        .collect()
}

fn select<T: Copy>(v: &[T], keep: &[bool]) -> Vec<T> {
    // every element is written and the write position advances only for a kept one: no branch to mispredict where the flags
    // are mixed
    let Some(&first) = v.first() else {
        return Vec::new();
    };
    let mut out = vec![first; v.len()];
    let mut at = 0;
    for (&x, &k) in v.iter().zip(keep) {
        out[at] = x;
        at += usize::from(k);
    }
    out.truncate(at);
    out
}

fn select_by_distance(peaks: &[usize], priority: &[f64], distance: f64) -> Vec<bool> {
    let n = peaks.len();
    let dist = distance.ceil();
    let mut keep = vec![true; n];
    // the priorities are sorted with their indices beside them, so that a comparison does not have to look them up
    let key = |v: f64| {
        let bits = (v + 0.0).to_bits();
        if bits >> 63 == 1 {
            !bits
        } else {
            bits | 1 << 63
        }
    };
    let mut order: Vec<(u64, usize)> = priority.iter().map(|&v| key(v)).zip(0..n).collect();
    order.sort_unstable();
    for i in (0..n).rev() {
        let j = order[i].1;
        if !keep[j] {
            continue;
        }
        let mut k = j as isize - 1;
        while k >= 0 && ((peaks[j] - peaks[k as usize]) as f64) < dist {
            keep[k as usize] = false;
            k -= 1;
        }
        let mut k = j + 1;
        while k < n && ((peaks[k] - peaks[j]) as f64) < dist {
            keep[k] = false;
            k += 1;
        }
    }
    keep
}

/// `scipy.signal.find_peaks(x, height, threshold, distance, prominence, width, wlen, rel_height, plateau_size)`.
///
/// # Errors
/// `ValueError` for a negative `distance` below 1 or invalid conditions.
pub fn find_peaks(x: &[f64], cond: &PeakConditions) -> Result<Peaks> {
    if cond.distance.is_some_and(|d| d < 1.0) {
        return Err(value_error("`distance` must be greater or equal to 1"));
    }
    let (mut peaks, mut left_edges, mut right_edges) = local_maxima_1d(x);
    let mut out = Peaks::default();
    let apply = |keep: Vec<bool>,
                 peaks: &mut Vec<usize>,
                 out: &mut Peaks,
                 le: &mut Vec<usize>,
                 re: &mut Vec<usize>| {
        *peaks = select(peaks, &keep);
        *le = select(le, &keep);
        *re = select(re, &keep);
        macro_rules! trim_f {
            ($f:ident) => {
                if !out.$f.is_empty() {
                    out.$f = select(&out.$f, &keep);
                }
            };
        }
        trim_f!(peak_heights);
        trim_f!(left_thresholds);
        trim_f!(right_thresholds);
        trim_f!(prominences);
        trim_f!(widths);
        trim_f!(width_heights);
        trim_f!(left_ips);
        trim_f!(right_ips);
        if !out.left_bases.is_empty() {
            out.left_bases = select(&out.left_bases, &keep);
            out.right_bases = select(&out.right_bases, &keep);
        }
        if !out.plateau_sizes.is_empty() {
            out.plateau_sizes = select(&out.plateau_sizes, &keep);
        }
    };
    if let Some(pl) = cond.plateau_size {
        let sizes: Vec<usize> = left_edges
            .iter()
            .zip(&right_edges)
            .map(|(l, r)| r + 1 - l)
            .collect();
        let keep = keep_by(&sizes.iter().map(|&s| s as f64).collect::<Vec<_>>(), pl);
        out.plateau_sizes = sizes;
        apply(
            keep,
            &mut peaks,
            &mut out,
            &mut left_edges,
            &mut right_edges,
        );
    }
    if let Some(h) = cond.height {
        let heights: Vec<f64> = peaks.iter().map(|&p| x[p]).collect();
        let keep = keep_by(&heights, h);
        out.peak_heights = heights;
        apply(
            keep,
            &mut peaks,
            &mut out,
            &mut left_edges,
            &mut right_edges,
        );
    }
    if let Some(t) = cond.threshold {
        let lt: Vec<f64> = peaks.iter().map(|&p| x[p] - x[p - 1]).collect();
        let rt: Vec<f64> = peaks.iter().map(|&p| x[p] - x[p + 1]).collect();
        let mut keep = keep_by(&lt, t);
        for (k, r) in keep.iter_mut().zip(keep_by(&rt, t)) {
            *k = *k && r;
        }
        out.left_thresholds = lt;
        out.right_thresholds = rt;
        apply(
            keep,
            &mut peaks,
            &mut out,
            &mut left_edges,
            &mut right_edges,
        );
    }
    if let Some(d) = cond.distance {
        let prio: Vec<f64> = peaks.iter().map(|&p| x[p]).collect();
        let keep = select_by_distance(&peaks, &prio, d);
        apply(
            keep,
            &mut peaks,
            &mut out,
            &mut left_edges,
            &mut right_edges,
        );
    }
    if cond.prominence.is_some() || cond.width.is_some() {
        let pd = peak_prominences(x, &peaks, cond.wlen)?;
        out.prominences = pd.prominences.clone();
        out.left_bases = pd.left_bases.clone();
        out.right_bases = pd.right_bases.clone();
        if let Some(pr) = cond.prominence {
            let keep = keep_by(&pd.prominences, pr);
            apply(
                keep,
                &mut peaks,
                &mut out,
                &mut left_edges,
                &mut right_edges,
            );
        }
    }
    if let Some(w) = cond.width {
        let pd = Prominences {
            prominences: out.prominences.clone(),
            left_bases: out.left_bases.clone(),
            right_bases: out.right_bases.clone(),
        };
        let wd = peak_widths(
            x,
            &peaks,
            cond.rel_height.unwrap_or(0.5),
            Some(&pd),
            cond.wlen,
        )?;
        out.widths = wd.widths.clone();
        out.width_heights = wd.width_heights;
        out.left_ips = wd.left_ips;
        out.right_ips = wd.right_ips;
        let keep = keep_by(&wd.widths, w);
        apply(
            keep,
            &mut peaks,
            &mut out,
            &mut left_edges,
            &mut right_edges,
        );
    }
    if cond.plateau_size.is_none() {
        // the edges are reported only when asked for through the plateau size
    } else {
        out.left_edges = left_edges;
        out.right_edges = right_edges;
    }
    out.peaks = peaks;
    Ok(out)
}

/// The Ricker ("Mexican hat") wavelet of `points` samples and width `a` used by [`find_peaks_cwt`].
fn ricker_wavelet(points: usize, a: f64) -> Vec<f64> {
    let amp = 2.0 / ((3.0 * a).sqrt() * std::f64::consts::PI.powf(0.25));
    let wsq = a * a;
    (0..points)
        .map(|i| {
            let v = i as f64 - (points as f64 - 1.0) / 2.0;
            let xsq = v * v;
            amp * (1.0 - xsq / wsq) * (-xsq / (2.0 * wsq)).exp()
        })
        .collect()
}

/// `scipy.signal.find_peaks_cwt(vector, widths, max_distances=, gap_thresh=, min_length=, min_snr=1, noise_perc=10, window_size=)`:
/// peaks found as ridge lines of the continuous wavelet transform with the Ricker wavelet. Returns the sorted peak indices.
///
/// # Errors
/// `ValueError` for an empty `vector` or `widths`, or fewer `max_distances` than widths.
#[allow(clippy::too_many_arguments, clippy::cast_precision_loss)]
pub fn find_peaks_cwt(
    vector: &[f64],
    widths: &[f64],
    max_distances: Option<&[f64]>,
    gap_thresh: Option<f64>,
    min_length: Option<f64>,
    min_snr: f64,
    noise_perc: f64,
    window_size: Option<usize>,
) -> Result<Vec<usize>> {
    use super::filter::{Mode, convolve};
    if vector.is_empty() || widths.is_empty() {
        return Err(value_error("`vector` and `widths` must not be empty"));
    }
    let gap_thresh = gap_thresh.unwrap_or_else(|| widths[0].ceil());
    let max_distances: Vec<f64> =
        max_distances.map_or_else(|| widths.iter().map(|w| w / 4.0).collect(), <[f64]>::to_vec);
    if max_distances.len() < widths.len() {
        return Err(value_error(
            "Max_distances must have at least as many rows as matr",
        ));
    }
    let n = vector.len();
    // continuous wavelet transform: one row per width
    let mut cwt: Vec<Vec<f64>> = Vec::with_capacity(widths.len());
    for &w in widths {
        let pts = ((10.0 * w) as usize).min(n).max(1);
        cwt.push(convolve(vector, &ricker_wavelet(pts, w), Mode::Same)?);
    }
    // relative maxima along each row (clip mode)
    let rel_max: Vec<Vec<bool>> = cwt
        .iter()
        .map(|row| {
            (0..n)
                .map(|i| {
                    let prev = row[i.saturating_sub(1)];
                    let next = row[(i + 1).min(n - 1)];
                    row[i] > prev && row[i] > next
                })
                .collect()
        })
        .collect();
    let Some(start_row) = (0..cwt.len())
        .rev()
        .find(|&r| rel_max[r].iter().any(|&b| b))
    else {
        return Ok(Vec::new());
    };
    struct Line {
        rows: Vec<usize>,
        cols: Vec<usize>,
        gap: f64,
    }
    let mut lines: Vec<Line> = (0..n)
        .filter(|&c| rel_max[start_row][c])
        .map(|c| Line {
            rows: vec![start_row],
            cols: vec![c],
            gap: 0.0,
        })
        .collect();
    let mut finals: Vec<Line> = Vec::new();
    for row in (0..start_row).rev() {
        let this_max: Vec<usize> = (0..n).filter(|&c| rel_max[row][c]).collect();
        for l in &mut lines {
            l.gap += 1.0;
        }
        let prev_cols: Vec<usize> = lines.iter().map(|l| l.cols[l.cols.len() - 1]).collect();
        for &col in &this_max {
            let mut target = None;
            if !prev_cols.is_empty() {
                let (closest, diff) = prev_cols
                    .iter()
                    .enumerate()
                    .map(|(i, &p)| (i, col.abs_diff(p)))
                    .min_by_key(|&(_, d)| d)
                    .unwrap_or((0, usize::MAX));
                if diff as f64 <= max_distances[row] {
                    target = Some(closest);
                }
            }
            if let Some(i) = target {
                lines[i].cols.push(col);
                lines[i].rows.push(row);
                lines[i].gap = 0.0;
            } else {
                lines.push(Line {
                    rows: vec![row],
                    cols: vec![col],
                    gap: 0.0,
                });
            }
        }
        for i in (0..lines.len()).rev() {
            if lines[i].gap > gap_thresh {
                finals.push(lines.remove(i));
            }
        }
    }
    finals.extend(lines);
    // filter by length and signal-to-noise
    let min_length = min_length.unwrap_or_else(|| (cwt.len() as f64 / 4.0).ceil());
    let window = window_size.unwrap_or_else(|| (n as f64 / 20.0).ceil() as usize);
    let (hf, odd) = (window / 2, window % 2);
    let row_one = &cwt[0];
    let noise_at = |ind: usize| -> Result<f64> {
        let lo = ind.saturating_sub(hf);
        let hi = (ind + hf + odd).min(n);
        crate::stats::scoreatpercentile(
            &row_one[lo..hi],
            noise_perc,
            crate::stats::PercentileInterpolation::Fraction,
        )
    };
    let mut locs = Vec::new();
    for l in finals {
        // the lines are reported with rows ascending
        let mut order: Vec<usize> = (0..l.rows.len()).collect();
        order.sort_by_key(|&i| l.rows[i]);
        let rows: Vec<usize> = order.iter().map(|&i| l.rows[i]).collect();
        let cols: Vec<usize> = order.iter().map(|&i| l.cols[i]).collect();
        if (rows.len() as f64) < min_length {
            continue;
        }
        let snr = (cwt[rows[0]][cols[0]] / noise_at(cols[0])?).abs();
        if snr < min_snr {
            continue;
        }
        locs.push(cols[0]);
    }
    locs.sort_unstable();
    Ok(locs)
}
