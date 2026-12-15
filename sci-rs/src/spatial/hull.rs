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
        // The triangles by number: their vertices (counter-clockwise), the triangle across each edge (`nb[t][k]` shares the edge from
        // `v[t][k]` to `v[t][k + 1]`), and whether they are alive. A new point is located by walking from the last triangle made, and
        // the triangles whose circumcircle holds it (a connected set) are found from there through the neighbours; the cavity they
        // leave is joined to the point.
        const NONE: usize = usize::MAX;
        let mut tv: Vec<[usize; 3]> = Vec::with_capacity(2 * n + 8);
        let mut nb: Vec<[usize; 3]> = Vec::with_capacity(2 * n + 8);
        let mut alive: Vec<bool> = Vec::with_capacity(2 * n + 8);
        let mut bad_stamp: Vec<usize> = Vec::with_capacity(2 * n + 8);
        let mut good_stamp: Vec<usize> = Vec::with_capacity(2 * n + 8);
        let mut free: Vec<usize> = Vec::new();
        tv.push([n, n + 1, n + 2]);
        nb.push([NONE; 3]);
        alive.push(true);
        bad_stamp.push(0);
        good_stamp.push(0);
        let mut hint = 0usize;
        let mut start_of = vec![NONE; n + 3];
        let circle = |tv: &[[usize; 3]], t: usize, q: [f64; 2]| -> f64 {
            in_circle(all[tv[t][0]], all[tv[t][1]], all[tv[t][2]], q)
        };
        for i in 0..n {
            let q = all[i];
            let stamp = i + 1;
            if !alive[hint] {
                hint = (0..tv.len()).rev().find(|&t| alive[t]).unwrap_or(0);
            }
            // walk towards the triangle that holds the point
            let mut t = hint;
            let mut located = false;
            let mut steps = 0usize;
            'walk: loop {
                steps += 1;
                if steps > 4 * tv.len() + 16 {
                    break;
                }
                for k in 0..3 {
                    let (a, b) = (tv[t][k], tv[t][(k + 1) % 3]);
                    if cross(all[a], all[b], q) < 0.0 {
                        let next = nb[t][k];
                        if next == NONE {
                            break 'walk;
                        }
                        t = next;
                        continue 'walk;
                    }
                }
                located = true;
                break;
            }
            let mut start = t;
            if !located || circle(&tv, t, q) <= 0.0 {
                // not found by the walk (or the point repeats a vertex): any triangle whose circle holds it, by a scan
                match (0..tv.len()).find(|&u| alive[u] && circle(&tv, u, q) > 0.0) {
                    Some(u) => start = u,
                    None => continue,
                }
            }
            // the triangles whose circumcircle holds the point, and the edges that bound them
            let mut bad = vec![start];
            bad_stamp[start] = stamp;
            let mut boundary: Vec<(usize, usize, usize)> = Vec::new();
            let mut head = 0;
            while head < bad.len() {
                let u = bad[head];
                head += 1;
                for k in 0..3 {
                    let next = nb[u][k];
                    if next != NONE {
                        if bad_stamp[next] == stamp {
                            continue;
                        }
                        if good_stamp[next] != stamp && circle(&tv, next, q) > 0.0 {
                            bad_stamp[next] = stamp;
                            bad.push(next);
                            continue;
                        }
                        good_stamp[next] = stamp;
                    }
                    boundary.push((tv[u][k], tv[u][(k + 1) % 3], next));
                }
            }
            for &u in &bad {
                alive[u] = false;
                free.push(u);
            }
            // one new triangle on each boundary edge, joined to the triangle outside and to the new triangles on both sides
            let mut created: Vec<usize> = Vec::with_capacity(boundary.len());
            for &(a, b, outside) in &boundary {
                let id = if let Some(f) = free.pop() {
                    f
                } else {
                    tv.push([0; 3]);
                    nb.push([NONE; 3]);
                    alive.push(false);
                    bad_stamp.push(0);
                    good_stamp.push(0);
                    tv.len() - 1
                };
                tv[id] = [a, b, i];
                nb[id] = [outside, NONE, NONE];
                alive[id] = true;
                bad_stamp[id] = 0;
                good_stamp[id] = 0;
                if outside != NONE {
                    for k in 0..3 {
                        if tv[outside][k] == b && tv[outside][(k + 1) % 3] == a {
                            nb[outside][k] = id;
                        }
                    }
                }
                start_of[a] = id;
                created.push(id);
            }
            for &id in &created {
                let next = start_of[tv[id][1]];
                if next != NONE {
                    nb[id][1] = next;
                    nb[next][2] = id;
                }
            }
            for &id in &created {
                start_of[tv[id][0]] = NONE;
            }
            if let Some(&last) = created.last() {
                hint = last;
            }
        }
        let tris: Vec<[usize; 3]> = tv
            .into_iter()
            .zip(alive)
            .filter_map(|(t, live)| live.then_some(t))
            .collect();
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

/// A uniform grid over the bounding boxes of the triangles of a triangulation, to find the triangles that can contain a point
/// without looking at all of them. The boxes are widened by a margin far larger than the tolerance of the containment test, so
/// every triangle that passes the test for a point is among its candidates; the candidates are in increasing order, so the first
/// of them that passes is the first of all.
pub(crate) struct TriGrid {
    lo: [f64; 2],
    inv: [f64; 2],
    n: usize,
    margin: f64,
    cells: Vec<Vec<u32>>,
}

impl TriGrid {
    pub(crate) fn new(points: &[Vec<f64>], simplices: &[[usize; 3]]) -> Self {
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for p in points {
            for d in 0..2 {
                lo[d] = lo[d].min(p[d]);
                hi[d] = hi[d].max(p[d]);
            }
        }
        let extent = (hi[0] - lo[0]).max(hi[1] - lo[1]);
        let margin = 1e-9 * extent + 1e-300;
        let n = ((simplices.len() as f64).sqrt().ceil() as usize).clamp(1, 1024);
        let width = if extent > 0.0 { extent } else { 1.0 };
        let inv = [n as f64 / width; 2];
        let mut grid = Self {
            lo: [lo[0] - margin, lo[1] - margin],
            inv,
            n,
            margin,
            cells: vec![Vec::new(); n * n],
        };
        let cell = |g: &Self, v: f64, d: usize| -> usize {
            (((v - g.lo[d]) * g.inv[d]).floor().max(0.0) as usize).min(g.n - 1)
        };
        for (t, tri) in simplices.iter().enumerate() {
            let (mut tlo, mut thi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
            for &v in tri {
                for d in 0..2 {
                    tlo[d] = tlo[d].min(points[v][d]);
                    thi[d] = thi[d].max(points[v][d]);
                }
            }
            let (x0, x1) = (
                cell(&grid, tlo[0] - margin, 0),
                cell(&grid, thi[0] + margin, 0),
            );
            let (y0, y1) = (
                cell(&grid, tlo[1] - margin, 1),
                cell(&grid, thi[1] + margin, 1),
            );
            for cx in x0..=x1 {
                for cy in y0..=y1 {
                    grid.cells[cx * n + cy].push(t as u32);
                }
            }
        }
        grid
    }

    /// The triangles that can contain `q`, in increasing order (none for a point outside the widened box or not finite).
    pub(crate) fn candidates(&self, q: [f64; 2]) -> &[u32] {
        let top = |d: usize| self.lo[d] + self.n as f64 / self.inv[d] + 2.0 * self.margin;
        if !(q[0].is_finite() && q[1].is_finite())
            || q[0] < self.lo[0]
            || q[1] < self.lo[1]
            || q[0] > top(0)
            || q[1] > top(1)
        {
            return &[];
        }
        let cell = |v: f64, d: usize| {
            (((v - self.lo[d]) * self.inv[d]).floor().max(0.0) as usize).min(self.n - 1)
        };
        &self.cells[cell(q[0], 0) * self.n + cell(q[1], 1)]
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
    pub fn new(points: &[Vec<f64>]) -> Result<Self> {
        let tri = Delaunay::new(points)?;
        let pts = tri.points.clone();
        let vertices: Vec<[f64; 2]> = tri
            .simplices
            .iter()
            .map(|t| circumcentre(pts[t[0]], pts[t[1]], pts[t[2]]))
            .collect();
        // the edges of the triangles with their triangle, sorted by the edge and then by the triangle
        let mut edges: Vec<(usize, usize, usize)> = Vec::with_capacity(3 * tri.simplices.len());
        for (ti, t) in tri.simplices.iter().enumerate() {
            for k in 0..3 {
                let (a, b) = (t[k], t[(k + 1) % 3]);
                edges.push((a.min(b), a.max(b), ti));
            }
        }
        edges.sort_unstable();
        let (mut ridge_points, mut ridge_vertices) = (Vec::new(), Vec::new());
        let mut on_hull = vec![false; pts.len()];
        for ts in edges.chunk_by(|x, y| (x.0, x.1) == (y.0, y.1)) {
            let (a, b) = (ts[0].0, ts[0].1);
            ridge_points.push([a, b]);
            ridge_vertices.push(match ts {
                [t] => [-1, t.2 as i64],
                [t, u, ..] => [t.2 as i64, u.2 as i64],
                [] => [-1, -1],
            });
            if ts.len() == 1 {
                on_hull[a] = true;
                on_hull[b] = true;
            }
        }
        // the triangles of each point, in ascending order, with the angle of each vertex as seen from the point
        let mut around: Vec<Vec<(f64, usize)>> = vec![Vec::with_capacity(8); pts.len()];
        for (ti, t) in tri.simplices.iter().enumerate() {
            for (k, &i) in t.iter().enumerate() {
                if !t[..k].contains(&i) {
                    let v = vertices[ti];
                    around[i].push(((v[1] - pts[i][1]).atan2(v[0] - pts[i][0]), ti));
                }
            }
        }
        let regions = around
            .into_iter()
            .zip(on_hull)
            .map(|(mut around, on_hull)| {
                around.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut region: Vec<i64> = Vec::with_capacity(around.len() + usize::from(on_hull));
                region.extend(around.iter().map(|&(_, t)| t as i64));
                if on_hull {
                    region.push(-1);
                }
                region
            })
            .collect();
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
