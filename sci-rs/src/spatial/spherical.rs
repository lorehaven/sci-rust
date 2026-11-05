//! `scipy.spatial.SphericalVoronoi`: the Voronoi diagram of points on a sphere (2D circle or 3D sphere).

use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

/// The Voronoi diagram of generators on a circle or sphere (`scipy.spatial.SphericalVoronoi`).
///
/// The convex hull of the generators is found by testing every triple of points (3D) or sorting by angle (2D), so it is meant for
/// moderate numbers of generators in general position; the order of the vertices is not Qhull's.
#[derive(Clone, Debug)]
pub struct SphericalVoronoi {
    /// The generators.
    pub points: Vec<Vec<f64>>,
    /// The radius of the sphere.
    pub radius: f64,
    /// The centre of the sphere.
    pub center: Vec<f64>,
    /// The Voronoi vertices: the circumcentres of the hull facets projected onto the sphere.
    pub vertices: Vec<Vec<f64>>,
    /// For each generator, the indices of the vertices of its region.
    pub regions: Vec<Vec<usize>>,
    simplices: Vec<Vec<usize>>,
    dim: usize,
}

type V = Vec<f64>;

fn sub(a: &[f64], b: &[f64]) -> V {
    a.iter().zip(b).map(|(x, y)| x - y).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn cross(a: &[f64], b: &[f64]) -> V {
    vec![
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

impl SphericalVoronoi {
    /// The diagram for `points` on the sphere of `radius` about `center` (the origin if `None`); `threshold` is the relative
    /// tolerance for duplicates and for the points lying on the sphere.
    ///
    /// # Errors
    /// `ValueError` for fewer than 2 dimensions or a dimension other than 2 or 3, degenerate (low-rank) input, duplicate generators
    /// or points off the sphere.
    pub fn new(
        points: &[Vec<f64>],
        radius: f64,
        center: Option<&[f64]>,
        threshold: f64,
    ) -> Result<Self> {
        let dim = points.first().map_or(0, Vec::len);
        if (dim != 2 && dim != 3) || points.iter().any(|p| p.len() != dim) {
            return Err(value_error("Only supported for 2D and 3D point sets"));
        }
        let center: V = center.map_or_else(|| vec![0.0; dim], <[f64]>::to_vec);
        if points.len() <= dim {
            return Err(value_error(format!(
                "Rank of input points must be at least {dim}"
            )));
        }
        for i in 0..points.len() {
            for j in i + 1..points.len() {
                if norm(&sub(&points[i], &points[j])) <= threshold * radius {
                    return Err(value_error("Duplicate generators present."));
                }
            }
        }
        let worst = points
            .iter()
            .map(|p| (norm(&sub(p, &center)) - radius).abs())
            .fold(0.0, f64::max);
        if worst >= threshold * radius {
            return Err(value_error("Radius inconsistent with generators."));
        }
        let (normals, simplices) = if dim == 3 {
            hull3(points, &center)?
        } else {
            hull2(points, &center)?
        };
        let vertices: Vec<V> = normals
            .iter()
            .map(|n| n.iter().zip(&center).map(|(a, c)| radius * a + c).collect())
            .collect();
        let mut regions: Vec<Vec<usize>> = vec![Vec::new(); points.len()];
        for (f, s) in simplices.iter().enumerate() {
            for &p in s {
                regions[p].push(f);
            }
        }
        Ok(Self {
            points: points.to_vec(),
            radius,
            center,
            vertices,
            regions,
            simplices,
            dim,
        })
    }

    /// `sort_vertices_of_regions()` (3D): orders the vertices of each region around its generator.
    ///
    /// # Errors
    /// `TypeError`-style `ValueError` for 2D input.
    pub fn sort_vertices_of_regions(&mut self) -> Result<()> {
        if self.dim != 3 {
            return Err(value_error(
                "Only supported for three-dimensional point sets",
            ));
        }
        for (g, region) in self.regions.iter_mut().enumerate() {
            if region.len() < 3 {
                continue;
            }
            let others = |f: usize| -> [usize; 2] {
                let s = &self.simplices[f];
                let mut o = s.iter().copied().filter(|&p| p != g);
                [o.next().unwrap_or(0), o.next().unwrap_or(0)]
            };
            let mut order = vec![region[0]];
            let mut remaining: Vec<usize> = region[1..].to_vec();
            while !remaining.is_empty() {
                let last = *order.last().unwrap_or(&region[0]);
                let lo = others(last);
                let next = remaining.iter().position(|&f| {
                    let o = others(f);
                    o.iter().any(|p| lo.contains(p))
                });
                let Some(k) = next else { break };
                order.push(remaining.remove(k));
            }
            *region = order;
        }
        Ok(())
    }

    /// `calculate_areas()`: the area of each region (the arc length on a circle).
    ///
    /// # Errors
    /// As [`SphericalVoronoi::sort_vertices_of_regions`].
    pub fn calculate_areas(&mut self) -> Result<Vec<f64>> {
        if self.dim == 2 {
            return Ok(self.areas_2d());
        }
        self.sort_vertices_of_regions()?;
        let r = self.radius;
        let unit = |v: &[f64]| -> V {
            v.iter()
                .zip(&self.center)
                .map(|(a, c)| (a - c) / r)
                .collect()
        };
        let mut areas = Vec::with_capacity(self.points.len());
        for (g, region) in self.regions.iter().enumerate() {
            let p = unit(&self.points[g]);
            let mut omega = 0.0;
            for k in 0..region.len() {
                let a = unit(&self.vertices[region[k]]);
                let b = unit(&self.vertices[region[(k + region.len() - 1) % region.len()]]);
                let num = dot(&p, &cross(&a, &b));
                let den = 1.0 + dot(&p, &a) + dot(&a, &b) + dot(&b, &p);
                omega += (2.0 * num.atan2(den)).abs();
            }
            areas.push(omega * r * r);
        }
        Ok(areas)
    }

    /// The arc length belonging to each hull edge, as SciPy computes it (indexed like the vertices).
    fn areas_2d(&self) -> Vec<f64> {
        let r = self.radius;
        self.simplices
            .iter()
            .zip(&self.vertices)
            .map(|(s, v)| {
                let (a, b) = (
                    sub(&self.points[s[0]], &self.center),
                    sub(&self.points[s[1]], &self.center),
                );
                let d: f64 = sub(&b, &a).iter().map(|x| x * x).sum();
                let theta = (1.0 - d / (2.0 * r * r)).clamp(-1.0, 1.0).acos();
                let area = r * theta;
                if dot(&a, &sub(v, &self.center)) < 0.0 {
                    2.0 * std::f64::consts::PI * r - area
                } else {
                    area
                }
            })
            .collect()
    }
}

/// Facets of the convex hull of points on a sphere: the outward unit normals and the vertex triples.
fn hull3(points: &[V], center: &[f64]) -> Result<(Vec<V>, Vec<Vec<usize>>)> {
    let n = points.len();
    let mut normals = Vec::new();
    let mut simplices = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            for k in j + 1..n {
                let mut nv = cross(&sub(&points[j], &points[i]), &sub(&points[k], &points[i]));
                let len = norm(&nv);
                if len < 1e-12 {
                    continue;
                }
                nv.iter_mut().for_each(|x| *x /= len);
                // outward: away from the centre
                if dot(&nv, &sub(&points[i], center)) < 0.0 {
                    nv.iter_mut().for_each(|x| *x = -*x);
                }
                let offset = dot(&nv, &points[i]);
                let tol = 1e-9 * (1.0 + offset.abs());
                if (0..n)
                    .all(|m| m == i || m == j || m == k || dot(&nv, &points[m]) <= offset + tol)
                {
                    normals.push(nv);
                    simplices.push(vec![i, j, k]);
                }
            }
        }
    }
    if simplices.is_empty() {
        return Err(value_error("could not form the convex hull"));
    }
    Ok((normals, simplices))
}

/// Edges of the hull of points on a circle: the outward unit normals and the point pairs, in order of angle.
fn hull2(points: &[V], center: &[f64]) -> Result<(Vec<V>, Vec<Vec<usize>>)> {
    let n = points.len();
    let mut order: Vec<usize> = (0..n).collect();
    let angle = |p: &V| (p[1] - center[1]).atan2(p[0] - center[0]);
    order.sort_by(|&a, &b| angle(&points[a]).total_cmp(&angle(&points[b])));
    let mut normals = Vec::with_capacity(n);
    let mut simplices = Vec::with_capacity(n);
    for k in 0..n {
        let (a, b) = (order[k], order[(k + 1) % n]);
        let mid = [
            points[a][0] + points[b][0] - 2.0 * center[0],
            points[a][1] + points[b][1] - 2.0 * center[1],
        ];
        let len = norm(&mid);
        if len < 1e-12 {
            return Err(value_error("could not form the convex hull"));
        }
        // the bisector lies on the arc between the neighbours: opposite the chord midpoint when that arc is longer than half a circle
        let gap = (angle(&points[b]) - angle(&points[a])).rem_euclid(2.0 * std::f64::consts::PI);
        let flip = if gap > std::f64::consts::PI {
            -1.0
        } else {
            1.0
        };
        normals.push(vec![flip * mid[0] / len, flip * mid[1] / len]);
        simplices.push(vec![a, b]);
    }
    Ok((normals, simplices))
}
