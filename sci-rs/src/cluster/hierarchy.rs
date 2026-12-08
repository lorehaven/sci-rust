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
    if method == Linkage::Single {
        return Ok(mst_single_linkage(y, n));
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
    // the active clusters, in increasing order of index: the loops below visit these only
    let mut active: Vec<usize> = (0..n).collect();
    let mut z: Vec<[f64; 4]> = Vec::with_capacity(n - 1);
    // the nearest active neighbour of every active cluster (the smallest index among ties)
    let scan = |d: &Vec<Vec<f64>>, active: &[usize], i: usize| -> (f64, usize) {
        let row = &d[i][..n];
        let mut best = (f64::INFINITY, usize::MAX);
        for &k in active {
            if k != i && row[k] < best.0 {
                best = (row[k], k);
            }
        }
        best
    };
    let mut nn: Vec<(f64, usize)> = (0..n).map(|i| scan(&d, &active, i)).collect();
    for step in 0..n - 1 {
        // the closest pair: the active cluster with the smallest neighbour distance (smallest index among ties)
        let mut first = usize::MAX;
        for &k in &active {
            if first == usize::MAX || nn[k].0 < nn[first].0 {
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
        for &k in &active {
            if k == i || k == j {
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
        if let Ok(at) = active.binary_search(&i) {
            active.remove(at);
        }
        size[j] = ni + nj;
        id[j] = n + step;
        // refresh the neighbour caches
        nn[j] = scan(&d, &active, j);
        // the distances to the merged cluster: its row, which equals its column
        let dj = &d[j];
        for &k in &active {
            if k == j {
                continue;
            }
            if nn[k].1 == i || nn[k].1 == j {
                nn[k] = scan(&d, &active, k);
            } else if dj[k] < nn[k].0 || (dj[k] == nn[k].0 && j < nn[k].1) {
                nn[k] = (dj[k], j);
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

/// `scipy.cluster.hierarchy`'s single linkage (`_hierarchy.mst_single_linkage`): the nearest unmerged observation to the growing tree
/// is added in turn (`O(n^2)`), the edges are sorted by length (stably), and the clusters are labelled by a union-find over them.
/// The edge recorded for each step joins the observation added last to the new one, as SciPy records it.
fn mst_single_linkage(y: &[f64], n: usize) -> Vec<[f64; 4]> {
    let mut z = vec![[0.0_f64; 4]; n - 1];
    let mut merged = vec![false; n];
    let mut nearest = vec![f64::INFINITY; n];
    let (mut x, mut next) = (0usize, 0usize);
    for step in z.iter_mut() {
        merged[x] = true;
        let mut current_min = f64::INFINITY;
        // the condensed index of (x, i): the row of `x` for i > x is contiguous, the column of `x` for i < x is strided
        let row = n * x - x * (x + 1) / 2;
        for i in 0..n {
            if merged[i] {
                continue;
            }
            let dist = if i > x {
                y[row + i - x - 1]
            } else {
                y[n * i - i * (i + 1) / 2 + (x - i - 1)]
            };
            if nearest[i] > dist {
                nearest[i] = dist;
            }
            if nearest[i] < current_min {
                next = i;
                current_min = nearest[i];
            }
        }
        *step = [x as f64, next as f64, current_min, 0.0];
        x = next;
    }
    z.sort_by(|a, b| {
        a[2].partial_cmp(&b[2])
            .unwrap_or_else(|| a[2].is_nan().cmp(&b[2].is_nan()))
    });
    // label the clusters: the merged clusters get the numbers n, n+1, ...
    let mut parent: Vec<usize> = (0..2 * n - 1).collect();
    let mut size = vec![1.0_f64; 2 * n - 1];
    let mut next_label = n;
    let find = |parent: &mut Vec<usize>, mut v: usize| -> usize {
        let start = v;
        while parent[v] != v {
            v = parent[v];
        }
        let root = v;
        let mut p = start;
        while parent[p] != root && p != root {
            let up = parent[p];
            parent[p] = root;
            p = up;
        }
        root
    };
    for row in z.iter_mut() {
        let (a, b) = (
            find(&mut parent, row[0] as usize),
            find(&mut parent, row[1] as usize),
        );
        let (lo, hi) = if a < b { (a, b) } else { (b, a) };
        row[0] = lo as f64;
        row[1] = hi as f64;
        parent[a] = next_label;
        parent[b] = next_label;
        size[next_label] = size[a] + size[b];
        row[3] = size[next_label];
        next_label += 1;
    }
    z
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
    if t >= n {
        return (1..=n).collect();
    }
    // the smallest threshold giving at most t clusters
    let mut heights: Vec<f64> = z.iter().map(|r| r[2]).collect();
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    heights.insert(0, f64::NEG_INFINITY);
    // the number of clusters only falls as the threshold rises: the first threshold with at most `t` of them, by bisection
    let at =
        heights.partition_point(|&h| fcluster_distance(z, h).into_iter().max().unwrap_or(0) > t);
    let best = heights.get(at).or(heights.last()).copied().unwrap_or(0.0);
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
    // written straight into the condensed vector: the pair `i < j` is at `n i - i (i + 1) / 2 + j - i - 1`
    let mut out = vec![0.0; n * (n - 1) / 2];
    let mut members: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    for row in z {
        // each cluster is merged once, so its members can be moved out
        let (a, b) = (
            std::mem::take(&mut members[row[0] as usize]),
            std::mem::take(&mut members[row[1] as usize]),
        );
        for &i in &a {
            for &j in &b {
                let (lo, hi) = if i < j { (i, j) } else { (j, i) };
                out[n * lo - lo * (lo + 1) / 2 + hi - lo - 1] = row[2];
            }
        }
        let mut merged = a;
        merged.extend(b);
        members.push(merged);
    }
    out
}

/// `scipy.cluster.hierarchy.single(y)`.
///
/// # Errors
/// As [`linkage`].
pub fn single(y: &[f64]) -> Result<Vec<[f64; 4]>> {
    linkage(y, Linkage::Single)
}

/// `scipy.cluster.hierarchy.complete(y)`.
///
/// # Errors
/// As [`linkage`].
pub fn complete(y: &[f64]) -> Result<Vec<[f64; 4]>> {
    linkage(y, Linkage::Complete)
}

/// `scipy.cluster.hierarchy.average(y)`.
///
/// # Errors
/// As [`linkage`].
pub fn average(y: &[f64]) -> Result<Vec<[f64; 4]>> {
    linkage(y, Linkage::Average)
}

/// `scipy.cluster.hierarchy.weighted(y)`.
///
/// # Errors
/// As [`linkage`].
pub fn weighted(y: &[f64]) -> Result<Vec<[f64; 4]>> {
    linkage(y, Linkage::Weighted)
}

/// `scipy.cluster.hierarchy.centroid(y)`.
///
/// # Errors
/// As [`linkage`].
pub fn centroid(y: &[f64]) -> Result<Vec<[f64; 4]>> {
    linkage(y, Linkage::Centroid)
}

/// `scipy.cluster.hierarchy.median(y)`.
///
/// # Errors
/// As [`linkage`].
pub fn median(y: &[f64]) -> Result<Vec<[f64; 4]>> {
    linkage(y, Linkage::Median)
}

/// `scipy.cluster.hierarchy.ward(y)`.
///
/// # Errors
/// As [`linkage`].
pub fn ward(y: &[f64]) -> Result<Vec<[f64; 4]>> {
    linkage(y, Linkage::Ward)
}

/// `scipy.cluster.hierarchy.num_obs_linkage(Z)`.
#[must_use]
pub fn num_obs_linkage(z: &[[f64; 4]]) -> usize {
    z.len() + 1
}

/// `scipy.cluster.hierarchy.inconsistent(Z, d)`: for every merge the mean, standard deviation (with `n - 1`), number of the link
/// heights within `d` levels below it (itself included), and the inconsistency coefficient.
///
/// # Errors
/// `ValueError` for `d < 0` or an empty `Z`.
pub fn inconsistent(z: &[[f64; 4]], d: usize) -> Result<Vec<[f64; 4]>> {
    if z.is_empty() {
        return Err(value_error("Z must have at least one merge"));
    }
    let n = z.len() + 1;
    let mut out = Vec::with_capacity(z.len());
    for i in 0..z.len() {
        let mut heights = Vec::new();
        let mut stack = vec![(i, 0usize)];
        while let Some((node, depth)) = stack.pop() {
            heights.push(z[node][2]);
            if depth + 1 < d.max(1) {
                for c in [z[node][0] as usize, z[node][1] as usize] {
                    if c >= n {
                        stack.push((c - n, depth + 1));
                    }
                }
            }
        }
        let cnt = heights.len() as f64;
        let mean = heights.iter().sum::<f64>() / cnt;
        let std = if heights.len() > 1 {
            (heights.iter().map(|h| (h - mean).powi(2)).sum::<f64>() / (cnt - 1.0)).sqrt()
        } else {
            0.0
        };
        let coef = if std > 0.0 {
            (z[i][2] - mean) / std
        } else {
            0.0
        };
        out.push([mean, std, cnt, coef]);
    }
    Ok(out)
}

fn subtree_max(z: &[[f64; 4]], values: &[f64]) -> Vec<f64> {
    let n = z.len() + 1;
    let mut md = vec![0.0; z.len()];
    for (i, row) in z.iter().enumerate() {
        let mut m = values[i];
        for c in [row[0] as usize, row[1] as usize] {
            if c >= n {
                m = m.max(md[c - n]);
            }
        }
        md[i] = m;
    }
    md
}

/// `scipy.cluster.hierarchy.maxdists(Z)`: the maximum distance in the subtree of each merge.
#[must_use]
pub fn maxdists(z: &[[f64; 4]]) -> Vec<f64> {
    max_dist_per_node(z)
}

/// `scipy.cluster.hierarchy.maxinconsts(Z, R)`: the maximum inconsistency coefficient in the subtree of each merge.
///
/// # Errors
/// `ValueError` if `R` does not match `Z`.
pub fn maxinconsts(z: &[[f64; 4]], r: &[[f64; 4]]) -> Result<Vec<f64>> {
    if z.len() != r.len() {
        return Err(value_error("Z and R must have the same number of rows"));
    }
    Ok(subtree_max(
        z,
        &r.iter().map(|row| row[3]).collect::<Vec<_>>(),
    ))
}

/// `scipy.cluster.hierarchy.maxRstat(Z, R, i)`: the maximum of column `i` of `R` in the subtree of each merge.
///
/// # Errors
/// `ValueError` for a column outside 0 to 3 or `R` not matching `Z`.
pub fn max_rstat(z: &[[f64; 4]], r: &[[f64; 4]], i: usize) -> Result<Vec<f64>> {
    if i > 3 {
        return Err(value_error(
            "i must be an integer between 0 and 3 inclusive.",
        ));
    }
    if z.len() != r.len() {
        return Err(value_error("Z and R must have the same number of rows"));
    }
    Ok(subtree_max(
        z,
        &r.iter().map(|row| row[i]).collect::<Vec<_>>(),
    ))
}

/// The criterion of [`fcluster`].
#[derive(Clone, Debug, PartialEq)]
pub enum Criterion<'a> {
    /// A cluster's links are no more inconsistent than `t` (looking `depth` levels down).
    Inconsistent {
        /// The depth.
        depth: usize,
    },
    /// The merge distances in a cluster are at most `t`.
    Distance,
    /// At most `t` clusters.
    MaxClust,
    /// The monotonic criterion `monocrit[i]` of every merge is at most `t`.
    Monocrit(&'a [f64]),
    /// At most `t` clusters, by a monotonic criterion.
    MaxClustMonocrit(&'a [f64]),
}

/// `scipy.cluster.hierarchy.fcluster(Z, t, criterion)`: flat clusters, numbered from 1.
///
/// # Errors
/// `ValueError` for a `Z` that is not a linkage matrix, or a criterion vector of the wrong length.
pub fn fcluster(z: &[[f64; 4]], t: f64, criterion: &Criterion<'_>) -> Result<Vec<usize>> {
    if !is_valid_linkage(z) {
        return Err(value_error("Z is not a valid linkage matrix"));
    }
    Ok(match criterion {
        Criterion::Distance => fcluster_distance(z, t),
        Criterion::MaxClust => fcluster_maxclust(z, t as usize),
        Criterion::Inconsistent { depth } => {
            let r = inconsistent(z, *depth)?;
            cluster_monocrit(z, &maxinconsts(z, &r)?, t)
        }
        Criterion::Monocrit(mc) => {
            if mc.len() != z.len() {
                return Err(value_error("monocrit must have one value per merge"));
            }
            cluster_monocrit(z, mc, t)
        }
        Criterion::MaxClustMonocrit(mc) => {
            if mc.len() != z.len() {
                return Err(value_error("monocrit must have one value per merge"));
            }
            let mx = mc.to_vec();
            let mut thresholds = mx.clone();
            thresholds.sort_by(f64::total_cmp);
            let want = t as usize;
            if want > z.len() {
                return Ok((1..=z.len() + 1).collect());
            }
            thresholds.insert(0, f64::NEG_INFINITY);
            let at = thresholds.partition_point(|&h| {
                cluster_monocrit(z, &mx, h).into_iter().max().unwrap_or(0) > want
            });
            let best = thresholds
                .get(at)
                .or(thresholds.last())
                .copied()
                .unwrap_or(0.0);
            cluster_monocrit(z, &mx, best)
        }
    })
}

/// `scipy.cluster.hierarchy.is_valid_linkage(Z)`: whether `Z` is a consistent linkage matrix (SciPy's checks: no negative index,
/// distance or count, no excessive count, no cluster used before it is formed, none used twice).
#[must_use]
pub fn is_valid_linkage(z: &[[f64; 4]]) -> bool {
    if z.is_empty() {
        return false;
    }
    let n = z.len();
    if n < 2 {
        return true;
    }
    if z.iter()
        .any(|r| r[0] < 0.0 || r[1] < 0.0 || r[2] < 0.0 || r[3] < 0.0 || r[3] > (n + 1) as f64)
    {
        return false;
    }
    if z.iter()
        .enumerate()
        .any(|(i, r)| r[0].max(r[1]) >= (n + 1 + i) as f64)
    {
        return false;
    }
    let mut ids: Vec<u64> = z.iter().flat_map(|r| [r[0] as u64, r[1] as u64]).collect();
    ids.sort_unstable();
    ids.dedup();
    ids.len() >= n * 2
}

/// `scipy.cluster.hierarchy.is_valid_im(R)`: whether `R` is a valid inconsistency matrix (no negative mean, deviation or count).
#[must_use]
pub fn is_valid_im(r: &[[f64; 4]]) -> bool {
    !r.is_empty()
        && !r
            .iter()
            .any(|row| row[0] < 0.0 || row[1] < 0.0 || row[2] < 0.0)
}

/// `scipy.cluster.hierarchy.is_monotonic(Z)`: whether the merge distances never decrease up the tree.
#[must_use]
pub fn is_monotonic(z: &[[f64; 4]]) -> bool {
    let n = z.len() + 1;
    z.iter().all(|row| {
        [row[0] as usize, row[1] as usize]
            .iter()
            .all(|&c| c < n || z[c - n][2] <= row[2])
    })
}

/// `scipy.cluster.hierarchy.correspond(Z, Y)`: whether `Z` is the linkage of the condensed distance matrix `Y`'s observations.
#[must_use]
pub fn correspond(z: &[[f64; 4]], y: &[f64]) -> bool {
    let n = num_obs_linkage(z);
    n * (n - 1) / 2 == y.len()
}

/// `scipy.cluster.hierarchy.from_mlab_linkage(Z)`: from MATLAB's three-column, one-based form.
///
/// # Errors
/// `ValueError` for indices below one.
pub fn from_mlab_linkage(zm: &[[f64; 3]]) -> Result<Vec<[f64; 4]>> {
    if zm.iter().any(|r| r[0] < 1.0 || r[1] < 1.0) {
        return Err(value_error("MATLAB linkage indices are one-based"));
    }
    let n = zm.len() + 1;
    let mut counts: Vec<f64> = vec![1.0; n];
    let mut out = Vec::with_capacity(zm.len());
    for r in zm {
        let (a, b) = (r[0] as usize - 1, r[1] as usize - 1);
        let total = counts[a] + counts[b];
        counts.push(total);
        out.push([r[0] - 1.0, r[1] - 1.0, r[2], total]);
    }
    Ok(out)
}

/// `scipy.cluster.hierarchy.to_mlab_linkage(Z)`: to MATLAB's three-column, one-based form.
#[must_use]
pub fn to_mlab_linkage(z: &[[f64; 4]]) -> Vec<[f64; 3]> {
    z.iter().map(|r| [r[0] + 1.0, r[1] + 1.0, r[2]]).collect()
}

/// `scipy.cluster.hierarchy.is_isomorphic(T1, T2)`: whether two flat clusterings are the same up to renaming the labels.
#[must_use]
pub fn is_isomorphic(t1: &[usize], t2: &[usize]) -> bool {
    if t1.len() != t2.len() {
        return false;
    }
    let mut map12 = std::collections::BTreeMap::new();
    let mut map21 = std::collections::BTreeMap::new();
    t1.iter()
        .zip(t2)
        .all(|(a, b)| *map12.entry(*a).or_insert(*b) == *b && *map21.entry(*b).or_insert(*a) == *a)
}

/// `scipy.cluster.hierarchy.leaders(Z, T)`: the root node of each flat cluster, and the cluster numbers (ascending).
///
/// # Errors
/// `ValueError` if `T` does not give one label per observation, or does not correspond to a cut of `Z`.
pub fn leaders(z: &[[f64; 4]], t: &[usize]) -> Result<(Vec<usize>, Vec<usize>)> {
    let n = z.len() + 1;
    if t.len() != n {
        return Err(value_error("T must have one label per observation"));
    }
    // the set of labels in each subtree, and whether the subtree is pure
    let mut label: Vec<Option<usize>> = t.iter().map(|&v| Some(v)).collect();
    label.resize(2 * n - 1, None);
    let mut pure = vec![true; 2 * n - 1];
    for (i, row) in z.iter().enumerate() {
        let (a, b) = (row[0] as usize, row[1] as usize);
        let ok = pure[a] && pure[b] && label[a] == label[b];
        pure[n + i] = ok;
        label[n + i] = if ok { label[a] } else { None };
    }
    // SciPy visits the tree in post-order and, when it has finished an impure node, lists that node's pure children
    let mut roots: Vec<(usize, usize)> = Vec::new();
    fn walk(
        z: &[[f64; 4]],
        n: usize,
        node: usize,
        pure: &[bool],
        label: &[Option<usize>],
        out: &mut Vec<(usize, usize)>,
    ) {
        if pure[node] {
            return;
        }
        let row = z[node - n];
        let (l, r) = (row[0] as usize, row[1] as usize);
        walk(z, n, l, pure, label, out);
        walk(z, n, r, pure, label, out);
        for c in [l, r] {
            if pure[c] {
                out.push((label[c].unwrap_or(0), c));
            }
        }
    }
    if pure[2 * n - 2] {
        roots.push((label[2 * n - 2].unwrap_or(0), 2 * n - 2));
    } else {
        walk(z, n, 2 * n - 2, &pure, &label, &mut roots);
    }
    let labels: Vec<usize> = roots.iter().map(|r| r.0).collect();
    let mut dedup = labels.clone();
    dedup.sort_unstable();
    dedup.dedup();
    if dedup.len() != labels.len() {
        return Err(value_error(
            "T is not a valid assignment vector: a label occurs in separate subtrees",
        ));
    }
    Ok((roots.iter().map(|r| r.1).collect(), labels))
}

/// A node of the tree of [`to_tree`].
#[derive(Clone, Debug, PartialEq)]
pub struct ClusterNode {
    /// The node number (leaves are `0..n`).
    pub id: usize,
    /// The distance at which the children merge (0 for a leaf).
    pub dist: f64,
    /// The number of leaves below.
    pub count: usize,
    /// The left child.
    pub left: Option<Box<ClusterNode>>,
    /// The right child.
    pub right: Option<Box<ClusterNode>>,
}

impl ClusterNode {
    /// Whether this is a leaf.
    #[must_use]
    pub fn is_leaf(&self) -> bool {
        self.left.is_none()
    }

    /// The leaf ids in pre-order.
    #[must_use]
    pub fn pre_order(&self) -> Vec<usize> {
        match (&self.left, &self.right) {
            (Some(l), Some(r)) => {
                let mut v = l.pre_order();
                v.extend(r.pre_order());
                v
            }
            _ => vec![self.id],
        }
    }
}

/// `scipy.cluster.hierarchy.to_tree(Z)`: the root of the tree of the merges.
///
/// # Errors
/// `ValueError` if `Z` is not a valid linkage matrix.
pub fn to_tree(z: &[[f64; 4]]) -> Result<ClusterNode> {
    if !is_valid_linkage(z) {
        return Err(value_error("Z is not a valid linkage matrix"));
    }
    let n = z.len() + 1;
    fn build(z: &[[f64; 4]], n: usize, id: usize) -> ClusterNode {
        if id < n {
            return ClusterNode {
                id,
                dist: 0.0,
                count: 1,
                left: None,
                right: None,
            };
        }
        let row = z[id - n];
        ClusterNode {
            id,
            dist: row[2],
            count: row[3] as usize,
            left: Some(Box::new(build(z, n, row[0] as usize))),
            right: Some(Box::new(build(z, n, row[1] as usize))),
        }
    }
    Ok(build(z, n, 2 * n - 2))
}

/// `scipy.cluster.hierarchy.DisjointSet`: a partition of elements into disjoint subsets, with union and find.
#[derive(Clone, Debug)]
pub struct DisjointSet {
    parent: Vec<usize>,
    size: Vec<usize>,
    subsets: usize,
}

impl DisjointSet {
    /// A set of `n` singletons `0..n`.
    #[must_use]
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            subsets: n,
        }
    }

    /// The representative of the subset of `x`.
    pub fn find(&mut self, x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        let mut cur = x;
        while self.parent[cur] != root {
            let next = self.parent[cur];
            self.parent[cur] = root;
            cur = next;
        }
        root
    }

    /// Merges the subsets of `x` and `y`; whether they were different.
    pub fn merge(&mut self, x: usize, y: usize) -> bool {
        let (mut a, mut b) = (self.find(x), self.find(y));
        if a == b {
            return false;
        }
        if self.size[a] < self.size[b] {
            std::mem::swap(&mut a, &mut b);
        }
        self.parent[b] = a;
        self.size[a] += self.size[b];
        self.subsets -= 1;
        true
    }

    /// Whether `x` and `y` are in the same subset.
    pub fn connected(&mut self, x: usize, y: usize) -> bool {
        self.find(x) == self.find(y)
    }

    /// The size of the subset of `x`.
    pub fn subset_size(&mut self, x: usize) -> usize {
        let r = self.find(x);
        self.size[r]
    }

    /// The number of subsets.
    #[must_use]
    pub fn n_subsets(&self) -> usize {
        self.subsets
    }

    /// The subsets, each ascending, ordered by their smallest element.
    pub fn subsets(&mut self) -> Vec<Vec<usize>> {
        let n = self.parent.len();
        let mut groups: std::collections::BTreeMap<usize, Vec<usize>> =
            std::collections::BTreeMap::new();
        for i in 0..n {
            let r = self.find(i);
            groups.entry(r).or_default().push(i);
        }
        let mut out: Vec<Vec<usize>> = groups.into_values().collect();
        out.sort_by_key(|g| g[0]);
        out
    }
}

/// `scipy.cluster.hierarchy.fclusterdata(X, t, criterion, metric='euclidean', method)`: flat clusters of the rows of `x`, by
/// Euclidean distance and the given linkage.
///
/// # Errors
/// As [`linkage`] and [`fcluster`].
pub fn fclusterdata(
    x: &[Vec<f64>],
    t: f64,
    criterion: &Criterion<'_>,
    method: Linkage,
) -> Result<Vec<usize>> {
    let n = x.len();
    let mut y = Vec::with_capacity(n * n.saturating_sub(1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            y.push(
                x[i].iter()
                    .zip(&x[j])
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt(),
            );
        }
    }
    let z = linkage(&y, method)?;
    fcluster(&z, t, criterion)
}

/// How `dendrogram` orders the two children of a node.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinkOrder {
    /// The order of the linkage matrix.
    Natural,
    /// The child with fewer leaves on the left.
    CountAscending,
    /// The child with more leaves on the left.
    CountDescending,
    /// The child merged at the smaller distance on the left.
    DistanceAscending,
    /// The child merged at the larger distance on the left.
    DistanceDescending,
}

/// The layout computed by [`dendrogram`] (`no_plot=True`).
#[derive(Clone, Debug, PartialEq)]
pub struct Dendrogram {
    /// The x coordinates of the four corners of each U-shaped link.
    pub icoord: Vec<[f64; 4]>,
    /// The y coordinates of the four corners of each link.
    pub dcoord: Vec<[f64; 4]>,
    /// The labels of the leaves, left to right.
    pub ivl: Vec<String>,
    /// The leaf indices, left to right.
    pub leaves: Vec<usize>,
}

/// `scipy.cluster.hierarchy.dendrogram(Z, no_plot=True, count_sort, distance_sort)` without truncation or colours.
#[must_use]
pub fn dendrogram(z: &[[f64; 4]], order: LinkOrder) -> Dendrogram {
    let n = z.len() + 1;
    let mut out = Dendrogram {
        icoord: Vec::new(),
        dcoord: Vec::new(),
        ivl: Vec::new(),
        leaves: Vec::new(),
    };
    if n < 2 {
        return out;
    }
    // returns (x of the node, distance of the node)
    fn walk(
        z: &[[f64; 4]],
        n: usize,
        node: usize,
        order: LinkOrder,
        out: &mut Dendrogram,
    ) -> (f64, f64) {
        if node < n {
            let x = 5.0 + 10.0 * out.leaves.len() as f64;
            out.leaves.push(node);
            out.ivl.push(node.to_string());
            return (x, 0.0);
        }
        let row = z[node - n];
        let (mut a, mut b) = (row[0] as usize, row[1] as usize);
        let info = |c: usize| {
            if c >= n {
                (z[c - n][3], z[c - n][2])
            } else {
                (1.0, 0.0)
            }
        };
        let ((mut na, mut da), (mut nb, mut db)) = (info(a), info(b));
        let swap = match order {
            LinkOrder::Natural => false,
            LinkOrder::CountAscending => na > nb,
            LinkOrder::CountDescending => na <= nb,
            LinkOrder::DistanceAscending => da > db,
            LinkOrder::DistanceDescending => da <= db,
        };
        if swap {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut na, &mut nb);
            std::mem::swap(&mut da, &mut db);
        }
        let _ = (na, nb);
        let (xl, yl) = walk(z, n, a, order, out);
        let (xr, yr) = walk(z, n, b, order, out);
        out.icoord.push([xl, xl, xr, xr]);
        out.dcoord.push([yl, row[2], row[2], yr]);
        (0.5 * (xl + xr), row[2])
    }
    walk(z, n, 2 * n - 2, order, &mut out);
    out
}

/// `optimal_leaf_ordering(Z, y)`: the linkage with its children swapped so that the sum of the
/// distances between neighbouring leaves is minimal (Bar-Joseph, Gifford and Jaakkola).
///
/// The ordering returned is the true optimum. SciPy 1.18.1 returns the same one for single linkage but
/// not always for complete, average or Ward trees, where its ordering can cost more.
///
/// # Errors
/// `ValueError` if `y` does not match `Z` or holds a non-finite value.
#[allow(clippy::needless_range_loop)]
pub fn optimal_leaf_ordering(z: &[[f64; 4]], y: &[f64]) -> Result<Vec<[f64; 4]>> {
    let n = z.len() + 1;
    if y.len() != n * (n - 1) / 2 {
        return Err(value_error(
            "Linkage `Z` and condensed distance matrix `y` must be consistent.",
        ));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(value_error(
            "The condensed distance matrix must contain only finite values.",
        ));
    }
    let dist = |i: usize, j: usize| -> f64 {
        if i == j {
            return 0.0;
        }
        let (a, b) = if i < j { (i, j) } else { (j, i) };
        y[n * a - a * (a + 1) / 2 + (b - a - 1)]
    };
    // For every node: its leaves, the place of each leaf among them, and the cost of the best ordering with leaves (i, j) at its
    // ends (`INFINITY` where there is none: two leaves of the same child, except a single leaf, which is at both ends).
    struct Node {
        leaves: Vec<usize>,
        loc: Vec<usize>,
        cost: Vec<f64>,
    }
    impl Node {
        fn at(&self, i: usize, j: usize) -> f64 {
            self.cost[self.loc[i] * self.leaves.len() + self.loc[j]]
        }
    }
    let mut nodes: Vec<Node> = (0..n)
        .map(|i| {
            let mut loc = vec![usize::MAX; n];
            loc[i] = 0;
            Node {
                leaves: vec![i],
                loc,
                cost: vec![0.0],
            }
        })
        .collect();
    for row in z {
        let (a, b) = (row[0] as usize, row[1] as usize);
        let (na, nb) = (&nodes[a], &nodes[b]);
        let (sa, sb) = (na.leaves.len(), nb.leaves.len());
        // t[x][y]: the best cost of A from leaf la[x] to a leaf k, plus the step from k to leaf lb[y]
        let mut t = vec![f64::INFINITY; sa * sb];
        for (x, &i) in na.leaves.iter().enumerate() {
            for (y, &l) in nb.leaves.iter().enumerate() {
                let mut best = f64::INFINITY;
                for &k in &na.leaves {
                    best = best.min(na.at(i, k) + dist(k, l));
                }
                t[x * sb + y] = best;
            }
        }
        let size = sa + sb;
        let mut cost = vec![f64::INFINITY; size * size];
        for (x, _) in na.leaves.iter().enumerate() {
            for (y, &j) in nb.leaves.iter().enumerate() {
                let mut best = f64::INFINITY;
                for (yl, &l) in nb.leaves.iter().enumerate() {
                    best = best.min(t[x * sb + yl] + nb.at(l, j));
                }
                cost[x * size + sa + y] = best;
                cost[(sa + y) * size + x] = best;
            }
        }
        let mut leaves = na.leaves.clone();
        leaves.extend(&nb.leaves);
        let mut loc = vec![usize::MAX; n];
        for (p, &leaf) in leaves.iter().enumerate() {
            loc[leaf] = p;
        }
        nodes.push(Node { leaves, loc, cost });
    }
    let mut out = z.to_vec();
    // backtrack from the best ends of the root
    #[allow(clippy::too_many_arguments)]
    fn place(
        node: usize,
        i: usize,
        j: usize,
        n: usize,
        z: &[[f64; 4]],
        out: &mut [[f64; 4]],
        nodes: &[Node],
        dist: &dyn Fn(usize, usize) -> f64,
    ) {
        if node < n {
            return;
        }
        let row = z[node - n];
        let (mut a, mut b) = (row[0] as usize, row[1] as usize);
        if nodes[a].loc[i] == usize::MAX {
            std::mem::swap(&mut a, &mut b);
        }
        out[node - n][0] = a as f64;
        out[node - n][1] = b as f64;
        let mut best = (f64::INFINITY, 0, 0);
        for &k in &nodes[a].leaves {
            let ca = nodes[a].at(i, k);
            if ca == f64::INFINITY {
                continue;
            }
            for &l in &nodes[b].leaves {
                let cb = nodes[b].at(l, j);
                if cb == f64::INFINITY {
                    continue;
                }
                let c = ca + dist(k, l) + cb;
                if c < best.0 {
                    best = (c, k, l);
                }
            }
        }
        place(a, i, best.1, n, z, out, nodes, dist);
        place(b, best.2, j, n, z, out, nodes, dist);
    }
    if n >= 2 {
        let root = 2 * n - 2;
        let mut best = (f64::INFINITY, 0, 0);
        // the ends in increasing order, as the first of equal costs wins
        let mut ends: Vec<(usize, usize)> = Vec::new();
        for &i in &nodes[root].leaves {
            for &j in &nodes[root].leaves {
                if nodes[root].at(i, j) < f64::INFINITY {
                    ends.push((i, j));
                }
            }
        }
        ends.sort_unstable();
        for (i, j) in ends {
            let c = nodes[root].at(i, j);
            if c < best.0 {
                best = (c, i, j);
            }
        }
        place(root, best.1, best.2, n, z, &mut out, &nodes, &dist);
    }
    Ok(out)
}

#[cfg(test)]
mod cophenet_tests {
    use super::*;

    #[test]
    fn cophenetic_distances_of_a_small_tree() {
        // ((0, 1) at 1, 2 at 2), 3 at 5
        let z = [
            [0.0, 1.0, 1.0, 2.0],
            [2.0, 4.0, 2.0, 3.0],
            [3.0, 5.0, 5.0, 4.0],
        ];
        // pairs (0,1) (0,2) (0,3) (1,2) (1,3) (2,3)
        assert_eq!(cophenet(&z), vec![1.0, 2.0, 5.0, 2.0, 5.0, 5.0]);
        assert!(cophenet(&[]).is_empty());
        assert_eq!(
            cophenet(&[[0.0, 1.0, f64::INFINITY, 2.0]]),
            vec![f64::INFINITY]
        );
    }
}
