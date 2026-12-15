//! `scipy.cluster.vq`.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// `scipy.cluster.vq.whiten(obs)`: divides every column by its standard deviation.
#[must_use]
pub fn whiten(obs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = obs.len();
    let d = obs.first().map_or(0, Vec::len);
    let sds: Vec<f64> = (0..d)
        .map(|j| {
            let m = obs.iter().map(|r| r[j]).sum::<f64>() / n as f64;
            (obs.iter().map(|r| (r[j] - m) * (r[j] - m)).sum::<f64>() / n as f64).sqrt()
        })
        .collect();
    obs.iter()
        .map(|r| {
            r.iter()
                .zip(&sds)
                .map(|(v, s)| if *s == 0.0 { *v } else { v / s })
                .collect()
        })
        .collect()
}

fn dist_sq(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f64>()
}

#[cfg(test)]
fn dist(a: &[f64], b: &[f64]) -> f64 {
    dist_sq(a, b).sqrt()
}

/// `scipy.cluster.vq.vq(obs, code_book)`: the index of the nearest code and its distance for every observation.
///
/// # Errors
/// `ValueError` for observations and codes of different dimensions.
pub fn vq(obs: &[Vec<f64>], code_book: &[Vec<f64>]) -> Result<(Vec<usize>, Vec<f64>)> {
    if obs.first().map(Vec::len) != code_book.first().map(Vec::len) {
        return Err(value_error(
            "Observation and code_book should have the same rank",
        ));
    }
    let mut codes = Vec::with_capacity(obs.len());
    let mut dists = Vec::with_capacity(obs.len());
    // with rows of one width, the squared distances to all the codes are computed side by side
    let width = code_book.first().map_or(0, Vec::len);
    let columns = (obs.iter().chain(code_book).all(|r| r.len() == width))
        .then(|| crate::spatial::Columns::of(code_book));
    // the start of the sum of an iterator of f64, as in `dist_sq`
    let zero: f64 = std::iter::empty::<f64>().sum();
    let mut squares = Vec::with_capacity(code_book.len());
    for o in obs {
        squares.clear();
        match &columns {
            Some(columns) => columns.row(
                o,
                0..code_book.len(),
                zero,
                |s, x, y| s + (x - y) * (x - y),
                |_, _| {},
                &mut squares,
            ),
            None => squares.extend(code_book.iter().map(|c| dist_sq(o, c))),
        }
        let mut best = (f64::INFINITY, 0usize);
        // the square root is taken only for a code whose squared distance is below the best one so far (the root is monotone, so any
        // other code cannot be accepted); the codes accepted are those of comparing the roots
        let mut best_sq = f64::INFINITY;
        for (i, &sq) in squares.iter().enumerate() {
            if sq < best_sq {
                let d = sq.sqrt();
                if d < best.0 {
                    best = (d, i);
                    best_sq = sq;
                }
            }
        }
        codes.push(best.1);
        dists.push(best.0);
    }
    Ok((codes, dists))
}

fn update_means(obs: &[Vec<f64>], labels: &[usize], nc: usize) -> (Vec<Vec<f64>>, Vec<bool>) {
    let d = obs.first().map_or(0, Vec::len);
    let mut sums = vec![vec![0.0; d]; nc];
    let mut counts = vec![0usize; nc];
    for (o, &l) in obs.iter().zip(labels) {
        counts[l] += 1;
        for (s, v) in sums[l].iter_mut().zip(o) {
            *s += v;
        }
    }
    let has = counts.iter().map(|c| *c > 0).collect();
    for (s, c) in sums.iter_mut().zip(&counts) {
        if *c > 0 {
            s.iter_mut().for_each(|v| *v /= *c as f64);
        }
    }
    (sums, has)
}

/// `scipy.cluster.vq.kmeans(obs, k_or_guess, thresh)` starting from the given codebook: Lloyd's iteration until the mean distortion
/// changes by no more than `thresh`. Returns the codebook and the mean distortion.
///
/// # Errors
/// `ValueError` for dimensions that do not match.
pub fn kmeans(obs: &[Vec<f64>], guess: &[Vec<f64>], thresh: f64) -> Result<(Vec<Vec<f64>>, f64)> {
    let mut code = guess.to_vec();
    let mut prev = [f64::INFINITY, f64::INFINITY];
    let mut diff = f64::INFINITY;
    let mut first = true;
    while diff > thresh {
        let (labels, dists) = vq(obs, &code)?;
        let avg = dists.iter().sum::<f64>() / dists.len() as f64;
        prev = [prev[1], avg];
        if first {
            prev[0] = f64::INFINITY;
            first = false;
        }
        let (means, has) = update_means(obs, &labels, code.len());
        code = means
            .into_iter()
            .zip(has)
            .filter(|(_, h)| *h)
            .map(|(m, _)| m)
            .collect();
        diff = (prev[0] - prev[1]).abs();
    }
    Ok((code, prev[1]))
}

/// `scipy.cluster.vq.kmeans2(data, k, iter, minit='matrix')` from the given centroids: returns the centroids and the labels.
///
/// # Errors
/// `ValueError` for dimensions that do not match.
pub fn kmeans2(
    data: &[Vec<f64>],
    centroids: &[Vec<f64>],
    iter: usize,
) -> Result<(Vec<Vec<f64>>, Vec<usize>)> {
    let mut code = centroids.to_vec();
    let mut label = vec![0usize; data.len()];
    for _ in 0..iter {
        label = vq(data, &code)?.0;
        let (mut new_code, has) = update_means(data, &label, code.len());
        for (i, h) in has.iter().enumerate() {
            if !h {
                new_code[i].clone_from(&code[i]);
            }
        }
        code = new_code;
    }
    Ok((code, label))
}

#[cfg(test)]
mod vq_tests {
    use super::*;

    #[test]
    fn nearest_code_matches_a_plain_scan() {
        let obs: Vec<Vec<f64>> = (0..200)
            .map(|i| vec![(i * 7 % 13) as f64 * 0.3, (i * 5 % 11) as f64 * 0.7])
            .collect();
        let book: Vec<Vec<f64>> = (0..6)
            .map(|i| vec![i as f64 * 0.9, (i * i % 5) as f64])
            .collect();
        let (codes, dists) = vq(&obs, &book).unwrap();
        for (o, (&c, &d)) in obs.iter().zip(codes.iter().zip(&dists)) {
            let mut best = (f64::INFINITY, 0);
            for (i, b) in book.iter().enumerate() {
                let x = dist(o, b);
                if x < best.0 {
                    best = (x, i);
                }
            }
            assert_eq!((c, d), (best.1, best.0));
        }
        // ties go to the first code; NaN and infinity give code 0
        let (c, d) = vq(&[vec![0.0]], &[vec![1.0], vec![-1.0]]).unwrap();
        assert_eq!((c[0], d[0]), (0, 1.0));
        let (c, d) = vq(&[vec![f64::NAN]], &[vec![1.0]]).unwrap();
        assert_eq!(c[0], 0);
        assert!(d[0].is_infinite());
    }
}
