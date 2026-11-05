//! Two-dimensional `ConvexHull` and `Delaunay` triangulation (the planar cases of `scipy.spatial`'s Qhull wrappers).
//!
//! The hull is Andrew's monotone chain; the triangulation is Bowyer-Watson with a distant bounding triangle. Neither orders its
//! output as Qhull does: the vertices of the hull run counter-clockwise from the lowest point, and the simplices are sorted.

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

fn xy(points: &[Vec<f64>]) -> Result<Vec<[f64; 2]>> {
    if points.iter().any(|p| p.len() != 2) {
        return Err(value_error("only two-dimensional points are supported"));
    }
    Ok(points.iter().map(|p| [p[0], p[1]]).collect())
}

fn cross(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// The convex hull of planar points (`scipy.spatial.ConvexHull`).
#[derive(Clone, Debug)]
pub struct ConvexHull {
    /// The indices of the points on the hull, counter-clockwise.
    pub vertices: Vec<usize>,
    /// The edges of the hull, as pairs of point indices.
    pub simplices: Vec<[usize; 2]>,
    /// The perimeter (SciPy's `area` of a planar hull).
    pub area: f64,
    /// The enclosed area (SciPy's `volume` of a planar hull).
    pub volume: f64,
}

impl ConvexHull {
    /// The hull of `points`.
    ///
    /// # Errors
    /// `ValueError` unless the points are planar, at least three, and not all on a line.
    pub fn new(points: &[Vec<f64>]) -> Result<Self> {
        let p = xy(points)?;
        if p.len() < 3 {
            return Err(value_error("need at least three points"));
        }
        let mut idx: Vec<usize> = (0..p.len()).collect();
        idx.sort_by(|&a, &b| {
            p[a][0]
                .total_cmp(&p[b][0])
                .then(p[a][1].total_cmp(&p[b][1]))
        });
        let mut hull: Vec<usize> = Vec::new();
        for pass in 0..2 {
            let start = hull.len();
            let order: Vec<usize> = if pass == 0 {
                idx.clone()
            } else {
                idx.iter().rev().copied().collect()
            };
            for &i in &order {
                while hull.len() >= start + 2
                    && cross(p[hull[hull.len() - 2]], p[hull[hull.len() - 1]], p[i]) <= 0.0
                {
                    hull.pop();
                }
                hull.push(i);
            }
            hull.pop();
        }
        if hull.len() < 3 {
            return Err(value_error("the points are collinear"));
        }
        let n = hull.len();
        let (mut area, mut volume) = (0.0, 0.0);
        let mut simplices = Vec::with_capacity(n);
        for k in 0..n {
            let (a, b) = (hull[k], hull[(k + 1) % n]);
            simplices.push([a, b]);
            area += ((p[b][0] - p[a][0]).powi(2) + (p[b][1] - p[a][1]).powi(2)).sqrt();
            volume += p[a][0] * p[b][1] - p[b][0] * p[a][1];
        }
        Ok(Self {
            vertices: hull,
            simplices,
            area,
            volume: volume / 2.0,
        })
    }
}

/// The Delaunay triangulation of planar points (`scipy.spatial.Delaunay`).
#[derive(Clone, Debug)]
pub struct Delaunay {
    points: Vec<[f64; 2]>,
    /// The triangles, as counter-clockwise triples of point indices, sorted.
    pub simplices: Vec<[usize; 3]>,
}

fn in_circle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let (ax, ay) = (a[0] - d[0], a[1] - d[1]);
    let (bx, by) = (b[0] - d[0], b[1] - d[1]);
    let (cx, cy) = (c[0] - d[0], c[1] - d[1]);
    (ax * ax + ay * ay) * (bx * cy - cx * by) - (bx * bx + by * by) * (ax * cy - cx * ay)
        + (cx * cx + cy * cy) * (ax * by - bx * ay)
}

impl Delaunay {
    /// The triangulation of `points`.
    ///
    /// # Errors
    /// `ValueError` unless the points are planar and at least three.
    pub fn new(points: &[Vec<f64>]) -> Result<Self> {
        let pts = xy(points)?;
        let n = pts.len();
        if n < 3 {
            return Err(value_error("need at least three points"));
        }
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for q in &pts {
            for d in 0..2 {
                lo[d] = lo[d].min(q[d]);
                hi[d] = hi[d].max(q[d]);
            }
        }
        let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-300);
        let mid = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
        let big = span * 1e7;
        let mut all = pts.clone();
        all.push([mid[0] - big, mid[1] - big]);
        all.push([mid[0] + big, mid[1] - big]);
        all.push([mid[0], mid[1] + big]);
        let mut tris: Vec<[usize; 3]> = vec![[n, n + 1, n + 2]];
        for i in 0..n {
            let q = all[i];
            let mut bad = Vec::new();
            for (t, tri) in tris.iter().enumerate() {
                if in_circle(all[tri[0]], all[tri[1]], all[tri[2]], q) > 0.0 {
                    bad.push(t);
                }
            }
            let mut edges: Vec<[usize; 2]> = Vec::new();
            for &t in &bad {
                let tri = tris[t];
                for k in 0..3 {
                    let e = [tri[k], tri[(k + 1) % 3]];
                    if let Some(pos) = edges.iter().position(|f| f[0] == e[1] && f[1] == e[0]) {
                        edges.swap_remove(pos);
                    } else {
                        edges.push(e);
                    }
                }
            }
            for &t in bad.iter().rev() {
                tris.swap_remove(t);
            }
            for e in edges {
                tris.push([e[0], e[1], i]);
            }
        }
        let mut simplices: Vec<[usize; 3]> = tris
            .into_iter()
            .filter(|t| t.iter().all(|&v| v < n))
            .map(|mut t| {
                if cross(pts[t[0]], pts[t[1]], pts[t[2]]) < 0.0 {
                    t.swap(1, 2);
                }
                // rotate the smallest index first, keeping the orientation
                let m = (0..3).min_by_key(|&k| t[k]).unwrap_or(0);
                [t[m], t[(m + 1) % 3], t[(m + 2) % 3]]
            })
            .collect();
        simplices.sort_unstable();
        Ok(Self {
            points: pts,
            simplices,
        })
    }

    /// The index of the triangle that contains `point`, or `None` outside the hull.
    #[must_use]
    pub fn find_simplex(&self, point: [f64; 2]) -> Option<usize> {
        let eps = 1e-12;
        self.simplices.iter().position(|t| {
            let (a, b, c) = (self.points[t[0]], self.points[t[1]], self.points[t[2]]);
            cross(a, b, point) >= -eps && cross(b, c, point) >= -eps && cross(c, a, point) >= -eps
        })
    }
}

/// The Voronoi diagram of planar points (`scipy.spatial.Voronoi`), from the Delaunay triangulation: the vertices are the
/// circumcentres of the triangles. The order of vertices, ridges and regions follows the triangulation, not Qhull's.
#[derive(Clone, Debug)]
pub struct Voronoi {
    /// The input points.
    pub points: Vec<[f64; 2]>,
    /// The Voronoi vertices, one per Delaunay triangle.
    pub vertices: Vec<[f64; 2]>,
    /// The pairs of input points whose cells share a ridge.
    pub ridge_points: Vec<[usize; 2]>,
    /// The vertex indices at the ends of each ridge; `-1` for a ridge that goes to infinity.
    pub ridge_vertices: Vec<[i64; 2]>,
    /// The vertex indices of each region (`-1` marks an unbounded region), ordered around the point.
    pub regions: Vec<Vec<i64>>,
    /// The region of each input point.
    pub point_region: Vec<usize>,
}

fn circumcentre(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> [f64; 2] {
    let d = 2.0 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    let (a2, b2, c2) = (
        a[0] * a[0] + a[1] * a[1],
        b[0] * b[0] + b[1] * b[1],
        c[0] * c[0] + c[1] * c[1],
    );
    [
        (a2 * (b[1] - c[1]) + b2 * (c[1] - a[1]) + c2 * (a[1] - b[1])) / d,
        (a2 * (c[0] - b[0]) + b2 * (a[0] - c[0]) + c2 * (b[0] - a[0])) / d,
    ]
}

impl Voronoi {
    /// The diagram of `points`.
    ///
    /// # Errors
    /// `ValueError` unless the points are planar and at least three.
    #[allow(clippy::needless_range_loop)]
    pub fn new(points: &[Vec<f64>]) -> Result<Self> {
        let tri = Delaunay::new(points)?;
        let pts = tri.points.clone();
        let vertices: Vec<[f64; 2]> = tri
            .simplices
            .iter()
            .map(|t| circumcentre(pts[t[0]], pts[t[1]], pts[t[2]]))
            .collect();
        let mut edges: std::collections::BTreeMap<(usize, usize), Vec<usize>> =
            std::collections::BTreeMap::new();
        for (ti, t) in tri.simplices.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                edges.entry((a.min(b), a.max(b))).or_default().push(ti);
            }
        }
        let (mut ridge_points, mut ridge_vertices) = (Vec::new(), Vec::new());
        for (&(a, b), ts) in &edges {
            ridge_points.push([a, b]);
            ridge_vertices.push(match ts.as_slice() {
                [t] => [-1, *t as i64],
                [t, u, ..] => [*t as i64, *u as i64],
                [] => [-1, -1],
            });
        }
        let mut regions = Vec::with_capacity(pts.len());
        for i in 0..pts.len() {
            let mut around: Vec<usize> = (0..tri.simplices.len())
                .filter(|&t| tri.simplices[t].contains(&i))
                .collect();
            around.sort_by(|&t, &u| {
                let ang = |w: usize| (vertices[w][1] - pts[i][1]).atan2(vertices[w][0] - pts[i][0]);
                ang(t).total_cmp(&ang(u))
            });
            let on_hull = edges
                .iter()
                .any(|(&(a, b), ts)| ts.len() == 1 && (a == i || b == i));
            let mut region: Vec<i64> = around.iter().map(|&t| t as i64).collect();
            if on_hull {
                region.push(-1);
            }
            regions.push(region);
        }
        let point_region = (0..pts.len()).collect();
        Ok(Self {
            points: pts,
            vertices,
            ridge_points,
            ridge_vertices,
            regions,
            point_region,
        })
    }
}

/// `scipy.spatial.tsearch(tri, xi)`: for each point the index of the triangle that contains it, or `None` outside the hull.
///
/// # Errors
/// `ValueError` unless the points are planar.
pub fn tsearch(tri: &Delaunay, xi: &[Vec<f64>]) -> Result<Vec<Option<usize>>> {
    Ok(xy(xi)?.into_iter().map(|p| tri.find_simplex(p)).collect())
}
