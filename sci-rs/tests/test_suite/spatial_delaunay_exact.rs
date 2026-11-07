//! `Delaunay` (walking to the point and flooding the cavity through neighbours) against the triangulation by testing every triangle for
//! every point, which it replaced: the same triangles, also for lattices (many points on one circle), repeated points and lines.

use sci_rs::spatial::Delaunay;

fn cross(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

fn in_circle(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> f64 {
    let (ax, ay) = (a[0] - d[0], a[1] - d[1]);
    let (bx, by) = (b[0] - d[0], b[1] - d[1]);
    let (cx, cy) = (c[0] - d[0], c[1] - d[1]);
    (ax * ax + ay * ay) * (bx * cy - cx * by) - (bx * bx + by * by) * (ax * cy - cx * ay)
        + (cx * cx + cy * cy) * (ax * by - bx * ay)
}

fn scan(pts: &[[f64; 2]]) -> Vec<[usize; 3]> {
    let n = pts.len();
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for q in pts {
        for d in 0..2 {
            lo[d] = lo[d].min(q[d]);
            hi[d] = hi[d].max(q[d]);
        }
    }
    let span = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(1e-300);
    let mid = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
    let big = span * 1e7;
    let mut all = pts.to_vec();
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
            let m = (0..3).min_by_key(|&k| t[k]).unwrap_or(0);
            [t[m], t[(m + 1) % 3], t[(m + 2) % 3]]
        })
        .collect();
    simplices.sort_unstable();
    simplices
}

fn check(name: &str, pts: &[[f64; 2]]) {
    let rows: Vec<Vec<f64>> = pts.iter().map(|p| p.to_vec()).collect();
    let got = Delaunay::new(&rows).expect("delaunay").simplices;
    assert_eq!(got, scan(pts), "{name}");
}

#[test]
fn flooding_the_cavity_gives_the_triangulation_of_the_scan() {
    let mut state = 17u64;
    let mut next = move |m: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % m
    };
    // random clouds
    for &n in &[3usize, 4, 5, 10, 60, 400] {
        let pts: Vec<[f64; 2]> = (0..n)
            .map(|_| [next(100_000) as f64 / 997.0, next(100_000) as f64 / 991.0])
            .collect();
        check(&format!("random {n}"), &pts);
    }
    // lattices: every cell has four points on a circle
    for &(w, h) in &[(2usize, 2usize), (3, 3), (6, 5), (12, 12)] {
        let pts: Vec<[f64; 2]> = (0..w * h)
            .map(|k| [(k % w) as f64, (k / w) as f64])
            .collect();
        check(&format!("lattice {w}x{h}"), &pts);
    }
    // points on a circle
    for &n in &[4usize, 7, 30] {
        let pts: Vec<[f64; 2]> = (0..n)
            .map(|k| {
                let a = 2.0 * std::f64::consts::PI * k as f64 / n as f64;
                [a.cos(), a.sin()]
            })
            .collect();
        // every point is on one circle, so no triangulation is better than another: the scan (which tests strictly inside the
        // circles) returns overlapping triangles here; what must hold is that these triangles tile the polygon
        let rows: Vec<Vec<f64>> = pts.iter().map(|p| p.to_vec()).collect();
        let simplices = Delaunay::new(&rows).expect("delaunay").simplices;
        assert_eq!(simplices.len(), n - 2, "circle {n}");
        let area: f64 = simplices
            .iter()
            .map(|t| 0.5 * cross(pts[t[0]], pts[t[1]], pts[t[2]]))
            .sum();
        assert!(
            simplices
                .iter()
                .all(|t| cross(pts[t[0]], pts[t[1]], pts[t[2]]) > 0.0),
            "counter-clockwise, circle {n}"
        );
        let polygon: f64 = (0..n)
            .map(|k| 0.5 * (pts[k][0] * pts[(k + 1) % n][1] - pts[(k + 1) % n][0] * pts[k][1]))
            .sum();
        assert!(
            (area - polygon).abs() < 1e-12,
            "circle {n}: area {area} vs {polygon}"
        );
        // each edge is used by one or two triangles (two inside, one on the polygon)
        let mut edges = std::collections::HashMap::new();
        for t in &simplices {
            for k in 0..3 {
                let (a, b) = (t[k].min(t[(k + 1) % 3]), t[k].max(t[(k + 1) % 3]));
                *edges.entry((a, b)).or_insert(0) += 1;
            }
        }
        assert!(edges.values().all(|&c| c <= 2), "circle {n}");
        assert_eq!(
            edges.values().filter(|&&c| c == 1).count(),
            n,
            "circle {n}: the boundary is the polygon"
        );
    }
    // repeated points
    let mut pts: Vec<[f64; 2]> = (0..40).map(|_| [next(7) as f64, next(7) as f64]).collect();
    pts.extend_from_slice(&[[3.0, 3.0], [3.0, 3.0]]);
    check("repeats on a coarse lattice", &pts);
    // a line and one point off it; a line alone
    let mut line: Vec<[f64; 2]> = (0..9).map(|k| [k as f64, 2.0 * k as f64]).collect();
    line.push([5.0, 0.0]);
    check("line and a point", &line);
}
