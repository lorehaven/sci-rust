//! `scipy.spatial.KDTree`: nearest-neighbour queries in Minkowski norms, by a balanced k-d tree; ties are ordered by index.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

const LEAF_SIZE: usize = 16;

#[derive(Clone, Debug)]
enum Node {
    Leaf {
        start: usize,
        end: usize,
    },
    Split {
        dim: usize,
        value: f64,
        left: usize,
        right: usize,
    },
}

/// A set of points with nearest-neighbour queries.
#[derive(Clone)]
pub struct KdTree {
    data: Vec<Vec<f64>>,
    order: Vec<usize>,
    nodes: Vec<Node>,
}

impl std::fmt::Debug for KdTree {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("KdTree")
            .field("n", &self.data.len())
            .finish()
    }
}

fn minkowski(a: &[f64], b: &[f64], p: f64) -> f64 {
    if p == 2.0 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    } else if p == 1.0 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
    } else if p.is_infinite() {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    } else {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs().powf(p))
            .sum::<f64>()
            .powf(1.0 / p)
    }
}

/// The nearest neighbours of a point: distances and indices (`inf` and `n` where there are fewer than asked for).
#[derive(Clone, Debug, PartialEq)]
pub struct Neighbors {
    /// The distances, increasing.
    pub distances: Vec<f64>,
    /// The indices of the points.
    pub indices: Vec<usize>,
}

impl KdTree {
    /// Builds the tree from the rows of `data`.
    ///
    /// # Errors
    /// `ValueError` for rows of different lengths.
    pub fn new(data: Vec<Vec<f64>>) -> Result<Self> {
        if data.windows(2).any(|w| w[0].len() != w[1].len()) {
            return Err(value_error("data must be a rectangular array"));
        }
        let mut tree = Self {
            order: (0..data.len()).collect(),
            data,
            nodes: Vec::new(),
        };
        let n = tree.data.len();
        if n > 0 {
            tree.build(0, n);
        }
        Ok(tree)
    }

    fn build(&mut self, start: usize, end: usize) -> usize {
        let id = self.nodes.len();
        if end - start <= LEAF_SIZE {
            self.nodes.push(Node::Leaf { start, end });
            return id;
        }
        let dims = self.data[0].len();
        // split along the dimension of widest spread
        let mut best = (0usize, -1.0_f64);
        for d in 0..dims {
            let (lo, hi) = self.order[start..end]
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &i| {
                    (lo.min(self.data[i][d]), hi.max(self.data[i][d]))
                });
            if hi - lo > best.1 {
                best = (d, hi - lo);
            }
        }
        let dim = best.0;
        if best.1 <= 0.0 {
            self.nodes.push(Node::Leaf { start, end });
            return id;
        }
        let data = &self.data;
        let mid = (start + end) / 2;
        // only the median is needed: everything before it is not above it, everything after it not below
        self.order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            data[a][dim]
                .partial_cmp(&data[b][dim])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let value = self.data[self.order[mid]][dim];
        self.nodes.push(Node::Leaf { start, end });
        let left = self.build(start, mid);
        let right = self.build(mid, end);
        self.nodes[id] = Node::Split {
            dim,
            value,
            left,
            right,
        };
        id
    }

    /// The number of points.
    #[must_use]
    pub fn n(&self) -> usize {
        self.data.len()
    }

    fn search(
        &self,
        node: usize,
        x: &[f64],
        k: usize,
        p: f64,
        bound: f64,
        best: &mut Vec<(f64, usize)>,
    ) {
        match &self.nodes[node] {
            Node::Leaf { start, end } => {
                for &i in &self.order[*start..*end] {
                    let d = minkowski(x, &self.data[i], p);
                    if d > bound {
                        continue;
                    }
                    if best.len() < k {
                        best.push((d, i));
                        best.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    } else if (d, i) < best[k - 1] {
                        best[k - 1] = (d, i);
                        best.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                    }
                }
            }
            Node::Split {
                dim,
                value,
                left,
                right,
            } => {
                let diff = x[*dim] - value;
                let (near, far) = if diff < 0.0 {
                    (*left, *right)
                } else {
                    (*right, *left)
                };
                self.search(near, x, k, p, bound, best);
                let worst = if best.len() < k {
                    bound
                } else {
                    best[k - 1].0.min(bound)
                };
                if diff.abs() <= worst {
                    self.search(far, x, k, p, bound, best);
                }
            }
        }
    }

    /// `query(x, k, p, distance_upper_bound)`.
    ///
    /// # Errors
    /// `ValueError` for a point of the wrong dimension or `p < 1`.
    pub fn query(
        &self,
        x: &[f64],
        k: usize,
        p: f64,
        distance_upper_bound: f64,
    ) -> Result<Neighbors> {
        if self.data.first().is_some_and(|r| r.len() != x.len()) {
            return Err(value_error("x must consist of vectors of length m"));
        }
        if p < 1.0 {
            return Err(value_error("Only p-norms with 1<=p<=infinity permitted"));
        }
        let n = self.data.len();
        let mut best: Vec<(f64, usize)> = Vec::new();
        if n > 0 && k > 0 {
            self.search(0, x, k, p, distance_upper_bound, &mut best);
        }
        let mut distances: Vec<f64> = best.iter().map(|b| b.0).collect();
        let mut indices: Vec<usize> = best.iter().map(|b| b.1).collect();
        while distances.len() < k {
            distances.push(f64::INFINITY);
            indices.push(n);
        }
        Ok(Neighbors { distances, indices })
    }

    /// Calls `visit(i)` for every point `i` within `r` of `x` (in the tree's order). A subtree is skipped when the plane that bounds
    /// it is farther than `r`: any p-norm distance is at least the distance along one coordinate.
    fn ball(&self, node: usize, x: &[f64], r: f64, p: f64, visit: &mut impl FnMut(usize)) {
        match &self.nodes[node] {
            Node::Leaf { start, end } => {
                for &i in &self.order[*start..*end] {
                    if minkowski(x, &self.data[i], p) <= r {
                        visit(i);
                    }
                }
            }
            Node::Split {
                dim,
                value,
                left,
                right,
            } => {
                let diff = x[*dim] - value;
                let (near, far) = if diff < 0.0 {
                    (*left, *right)
                } else {
                    (*right, *left)
                };
                self.ball(near, x, r, p, visit);
                // a few units in the last place of slack: the distance is computed with rounding
                if diff.abs() <= r * (1.0 + 8.0 * f64::EPSILON) {
                    self.ball(far, x, r, p, visit);
                }
            }
        }
    }

    /// Looks for the point nearest to `x` in the squared Euclidean distance (summed in the order of the coordinates), the lowest index among
    /// equal distances; `best` is the (squared distance, index) so far. A far subtree is skipped only if its plane is farther than the best
    /// distance (squares and sums of squares do not shrink with rounding, so no slack is needed).
    fn nearest_search(&self, node: usize, x: &[f64], best: &mut (f64, usize)) {
        match &self.nodes[node] {
            Node::Leaf { start, end } => {
                for &i in &self.order[*start..*end] {
                    let d2: f64 = x
                        .iter()
                        .zip(&self.data[i])
                        .map(|(a, b)| (a - b) * (a - b))
                        .sum();
                    if d2 < best.0 || (d2 == best.0 && i < best.1) {
                        *best = (d2, i);
                    }
                }
            }
            Node::Split {
                dim,
                value,
                left,
                right,
            } => {
                let diff = x[*dim] - value;
                let (near, far) = if diff < 0.0 {
                    (*left, *right)
                } else {
                    (*right, *left)
                };
                self.nearest_search(near, x, best);
                if diff * diff <= best.0 {
                    self.nearest_search(far, x, best);
                }
            }
        }
    }

    /// The index of the point nearest to `x` (squared Euclidean distance, lowest index among equals); `None` for an empty tree or if
    /// every distance is NaN.
    pub(crate) fn nearest_index(&self, x: &[f64]) -> Option<usize> {
        if self.data.is_empty() || x.len() != self.data[0].len() {
            return None;
        }
        let mut best = (f64::INFINITY, usize::MAX);
        self.nearest_search(0, x, &mut best);
        (best.1 != usize::MAX).then_some(best.1)
    }

    /// `query_ball_point(x, r, p)`: the indices of the points within `r` of `x`, sorted.
    ///
    /// # Errors
    /// `ValueError` for a point of the wrong dimension.
    pub fn query_ball_point(&self, x: &[f64], r: f64, p: f64) -> Result<Vec<usize>> {
        if self.data.first().is_some_and(|row| row.len() != x.len()) {
            return Err(value_error("x must consist of vectors of length m"));
        }
        let mut out = Vec::new();
        if !self.data.is_empty() {
            self.ball(0, x, r, p, &mut |i| out.push(i));
        }
        out.sort_unstable();
        Ok(out)
    }

    /// `query_pairs(r, p)`: the pairs `(i, j)`, `i < j`, of points within `r` of each other, sorted.
    #[must_use]
    pub fn query_pairs(&self, r: f64, p: f64) -> Vec<(usize, usize)> {
        let n = self.data.len();
        let mut out = Vec::new();
        let mut near = Vec::new();
        for i in 0..n {
            near.clear();
            self.ball(0, &self.data[i], r, p, &mut |j| {
                if j > i {
                    near.push(j);
                }
            });
            near.sort_unstable();
            out.extend(near.iter().map(|&j| (i, j)));
        }
        out
    }

    /// `count_neighbors(other, r, p)`: the number of pairs (one point from each tree) within `r`.
    #[must_use]
    pub fn count_neighbors(&self, other: &KdTree, r: f64, p: f64) -> usize {
        if other.data.is_empty() {
            return 0;
        }
        let mut count = 0;
        for a in &self.data {
            if other.data[0].len() == a.len() {
                other.ball(0, a, r, p, &mut |_| count += 1);
            } else {
                // trees of another dimension: the distance compares the coordinates they share, point by point
                count += other
                    .data
                    .iter()
                    .filter(|b| minkowski(a, b, p) <= r)
                    .count();
            }
        }
        count
    }
}
