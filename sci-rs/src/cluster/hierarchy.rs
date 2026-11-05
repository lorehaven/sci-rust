//! `scipy.cluster.hierarchy`: `linkage`, `fcluster`, `cut_tree`, `leaves_list`, `cophenet`.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The linkage method.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Linkage {
    /// Nearest point.
    Single,
    /// Farthest point.
    Complete,
    /// Average of the distances (UPGMA).
    Average,
    /// Weighted average (WPGMA).
    Weighted,
    /// Distance between the centroids (UPGMC).
    Centroid,
    /// Distance between the weighted centroids (WPGMC).
    Median,
    /// Ward's minimum variance.
    Ward,
}

/// `scipy.cluster.hierarchy.linkage(y, method)` for a condensed distance matrix `y`: the `(n - 1) x 4` linkage matrix.
///
/// # Errors
/// `ValueError` if `y` is not a condensed distance matrix.
#[allow(clippy::needless_range_loop)]
pub fn linkage(y: &[f64], method: Linkage) -> Result<Vec<[f64; 4]>> {
    let len = y.len();
    let n = ((1.0 + (1.0 + 8.0 * len as f64).sqrt()) / 2.0).ceil() as usize;
    if n * (n - 1) / 2 != len || n < 2 {
        return Err(value_error(
            "The condensed distance matrix must contain at least two observations.",
        ));
    }
    // dense symmetric distances between active clusters; labels and sizes of clusters
    let mut d = vec![vec![f64::INFINITY; n]; n];
    let mut k = 0;
    for i in 0..n {
        for j in i + 1..n {
            d[i][j] = y[k];
            d[j][i] = y[k];
            k += 1;
        }
    }
    let mut id: Vec<usize> = (0..n).collect();
    let mut size = vec![1.0_f64; n];
    let mut active = vec![true; n];
    let mut z: Vec<[f64; 4]> = Vec::with_capacity(n - 1);
    // the nearest active neighbour of every active cluster (the smallest index among ties)
    let scan = |d: &Vec<Vec<f64>>, active: &[bool], i: usize| -> (f64, usize) {
        let mut best = (f64::INFINITY, usize::MAX);
        for k in 0..n {
            if k != i && active[k] && d[i][k] < best.0 {
                best = (d[i][k], k);
            }
        }
        best
    };
    let mut nn: Vec<(f64, usize)> = (0..n).map(|i| scan(&d, &active, i)).collect();
    for step in 0..n - 1 {
        // the closest pair: the active cluster with the smallest neighbour distance (smallest index among ties)
        let mut first = usize::MAX;
        for k in 0..n {
            if active[k] && (first == usize::MAX || nn[k].0 < nn[first].0) {
                first = k;
            }
        }
        let (dij, other) = nn[first];
        let (i, j) = if first < other {
            (first, other)
        } else {
            (other, first)
        };
        let (a, b) = if id[i] < id[j] {
            (id[i], id[j])
        } else {
            (id[j], id[i])
        };
        let (ni, nj) = (size[i], size[j]);
        z.push([a as f64, b as f64, dij, ni + nj]);
        // update distances to the merged cluster, stored at index j; i is retired
        for k in 0..n {
            if !active[k] || k == i || k == j {
                continue;
            }
            let (dik, djk, nk) = (d[i][k], d[j][k], size[k]);
            let nd = match method {
                Linkage::Single => dik.min(djk),
                Linkage::Complete => dik.max(djk),
                Linkage::Average => (ni * dik + nj * djk) / (ni + nj),
                Linkage::Weighted => (dik + djk) / 2.0,
                Linkage::Centroid => ((ni * dik * dik + nj * djk * djk) / (ni + nj)
                    - ni * nj * dij * dij / ((ni + nj) * (ni + nj)))
                    .sqrt(),
                Linkage::Median => (0.5 * dik * dik + 0.5 * djk * djk - 0.25 * dij * dij).sqrt(),
                Linkage::Ward => (((ni + nk) * dik * dik + (nj + nk) * djk * djk - nk * dij * dij)
                    / (ni + nj + nk))
                    .sqrt(),
            };
            d[j][k] = nd;
            d[k][j] = nd;
        }
        active[i] = false;
        size[j] = ni + nj;
        id[j] = n + step;
        // refresh the neighbour caches
        nn[j] = scan(&d, &active, j);
        for k in 0..n {
            if !active[k] || k == j {
                continue;
            }
            if nn[k].1 == i || nn[k].1 == j {
                nn[k] = scan(&d, &active, k);
            } else if d[k][j] < nn[k].0 || (d[k][j] == nn[k].0 && j < nn[k].1) {
                nn[k] = (d[k][j], j);
            }
        }
    }
    // the merges are reported in order of increasing distance only for monotone methods; SciPy sorts these by distance
    if matches!(
        method,
        Linkage::Single | Linkage::Complete | Linkage::Average | Linkage::Weighted | Linkage::Ward
    ) {
        z = relabel_sorted(z, n);
    }
    Ok(z)
}

/// Sorts the merges by distance (stably) and renumbers the clusters accordingly.
fn relabel_sorted(z: Vec<[f64; 4]>, n: usize) -> Vec<[f64; 4]> {
    let mut order: Vec<usize> = (0..z.len()).collect();
    order.sort_by(|&a, &b| {
        z[a][2]
            .partial_cmp(&z[b][2])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut new_id = vec![0usize; z.len()];
    for (new, &old) in order.iter().enumerate() {
        new_id[old] = new;
    }
    let map = |v: f64| -> f64 {
        let v = v as usize;
        if v < n {
            v as f64
        } else {
            (n + new_id[v - n]) as f64
        }
    };
    order
        .iter()
        .map(|&old| {
            let (a, b) = (map(z[old][0]), map(z[old][1]));
            let (a, b) = if a < b { (a, b) } else { (b, a) };
            [a, b, z[old][2], z[old][3]]
        })
        .collect()
}

/// The leaves of the dendrogram in left-to-right order (`leaves_list(Z)`).
#[must_use]
pub fn leaves_list(z: &[[f64; 4]]) -> Vec<usize> {
    let n = z.len() + 1;
    let mut out = Vec::with_capacity(n);
    fn walk(z: &[[f64; 4]], n: usize, node: usize, out: &mut Vec<usize>) {
        if node < n {
            out.push(node);
        } else {
            let row = z[node - n];
            walk(z, n, row[0] as usize, out);
            walk(z, n, row[1] as usize, out);
        }
    }
    if n >= 2 {
        walk(z, n, 2 * n - 2, &mut out);
    }
    out
}

/// The maximum merge distance in the subtree of every merge.
fn max_dist_per_node(z: &[[f64; 4]]) -> Vec<f64> {
    let n = z.len() + 1;
    let mut md = vec![0.0; z.len()];
    for (i, row) in z.iter().enumerate() {
        let mut m = row[2];
        for c in [row[0] as usize, row[1] as usize] {
            if c >= n {
                m = m.max(md[c - n]);
            }
        }
        md[i] = m;
    }
    md
}

/// SciPy's traversal `cluster_monocrit`: flat clusters numbered from 1, the leaves of a node being numbered after its internal
/// children.
fn cluster_monocrit(z: &[[f64; 4]], mc: &[f64], cutoff: f64) -> Vec<usize> {
    let n = z.len() + 1;
    let mut t = vec![0usize; n];
    let mut visited = vec![false; z.len()];
    let mut stack = vec![2 * n - 2];
    let mut leader: Option<usize> = None;
    let mut n_cluster = 0usize;
    while let Some(&top) = stack.last() {
        let root = top - n;
        let (lc, rc) = (z[root][0] as usize, z[root][1] as usize);
        if leader.is_none() && mc[root] <= cutoff {
            leader = Some(root);
            n_cluster += 1;
        }
        if lc >= n && !visited[lc - n] {
            visited[lc - n] = true;
            stack.push(lc);
            continue;
        }
        if rc >= n && !visited[rc - n] {
            visited[rc - n] = true;
            stack.push(rc);
            continue;
        }
        if lc < n {
            if leader.is_none() {
                n_cluster += 1;
            }
            t[lc] = n_cluster;
        }
        if rc < n {
            if leader.is_none() {
                n_cluster += 1;
            }
            t[rc] = n_cluster;
        }
        if leader == Some(root) {
            leader = None;
        }
        stack.pop();
    }
    t
}

/// `scipy.cluster.hierarchy.fcluster(Z, t, criterion='distance')`: flat clusters (numbered from 1) such that the merge distances in
/// each are no greater than `t`.
#[must_use]
pub fn fcluster_distance(z: &[[f64; 4]], t: f64) -> Vec<usize> {
    cluster_monocrit(z, &max_dist_per_node(z), t)
}

/// `scipy.cluster.hierarchy.fcluster(Z, t, criterion='maxclust')`: at most `t` flat clusters.
#[must_use]
pub fn fcluster_maxclust(z: &[[f64; 4]], t: usize) -> Vec<usize> {
    let n = z.len() + 1;
    // the smallest threshold giving at most t clusters
    let mut heights: Vec<f64> = z.iter().map(|r| r[2]).collect();
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mut best = heights.last().copied().unwrap_or(0.0);
    for &h in &heights {
        let labels = fcluster_distance(z, h);
        let k = labels.iter().copied().max().unwrap_or(0);
        if k <= t {
            best = h;
            break;
        }
    }
    let _ = n;
    fcluster_distance(z, best)
}

/// `scipy.cluster.hierarchy.cut_tree(Z, n_clusters)`: the cluster of each observation when the tree is cut to `n_clusters`
/// clusters (numbered by the order of the first appearance of the leaves of the merge order).
#[must_use]
pub fn cut_tree(z: &[[f64; 4]], n_clusters: usize) -> Vec<usize> {
    let n = z.len() + 1;
    let mut cluster: Vec<usize> = (0..n).collect();
    // apply the first n - n_clusters merges; cluster ids are those of the node numbers
    let mut owner: Vec<usize> = (0..n).collect();
    for (step, row) in z.iter().enumerate().take(n.saturating_sub(n_clusters)) {
        let (a, b) = (row[0] as usize, row[1] as usize);
        for c in &mut owner {
            if *c == a || *c == b {
                *c = n + step;
            }
        }
    }
    // renumber in order of first appearance
    let mut seen: Vec<usize> = Vec::new();
    for (i, o) in owner.iter().enumerate() {
        let id = if let Some(p) = seen.iter().position(|s| s == o) {
            p
        } else {
            seen.push(*o);
            seen.len() - 1
        };
        cluster[i] = id;
    }
    cluster
}

/// `scipy.cluster.hierarchy.cophenet(Z)`: the cophenetic distances (condensed).
#[must_use]
pub fn cophenet(z: &[[f64; 4]]) -> Vec<f64> {
    let n = z.len() + 1;
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut dist = vec![vec![0.0; n]; n];
    for row in z {
        let (a, b) = (
            members[row[0] as usize].clone(),
            members[row[1] as usize].clone(),
        );
        for &i in &a {
            for &j in &b {
                dist[i][j] = row[2];
                dist[j][i] = row[2];
            }
        }
        let mut merged = a;
        merged.extend(b);
        members.push(merged);
    }
    (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .map(|(i, j)| dist[i][j])
        .collect()
}
