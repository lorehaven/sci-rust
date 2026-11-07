//! `griddata(method = linear)` finds the triangle of a point through a grid of bounding boxes; this checks it against a scan of all
//! the triangles in order (the first that contains the point wins), on points inside, outside, on the data and on triangle edges.

use sci_rs::interpolate::{GridDataMethod, griddata};
use sci_rs::spatial::Delaunay;

fn scan(points: &[Vec<f64>], values: &[f64], xi: &[Vec<f64>], fill: f64) -> Vec<f64> {
    let tri = Delaunay::new(points).unwrap();
    xi.iter()
        .map(|q| {
            for t in &tri.simplices {
                let (a, b, c) = (&points[t[0]], &points[t[1]], &points[t[2]]);
                let det = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1]);
                let l1 = ((b[1] - c[1]) * (q[0] - c[0]) + (c[0] - b[0]) * (q[1] - c[1])) / det;
                let l2 = ((c[1] - a[1]) * (q[0] - c[0]) + (a[0] - c[0]) * (q[1] - c[1])) / det;
                let l3 = 1.0 - l1 - l2;
                let eps = 1e-12;
                if l1 >= -eps && l2 >= -eps && l3 >= -eps {
                    return l1 * values[t[0]] + l2 * values[t[1]] + l3 * values[t[2]];
                }
            }
            fill
        })
        .collect()
}

#[test]
fn grid_lookup_equals_the_scan_of_every_triangle() {
    let mut seed = 0x1234_5678_9abc_def1_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1_u64 << 53) as f64
    };
    for n in [4_usize, 9, 60, 300] {
        let points: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![next() * 3.0 - 1.0, next() * 2.0])
            .collect();
        let values: Vec<f64> = points.iter().map(|p| (p[0] * 2.0).sin() + p[1]).collect();
        let tri = Delaunay::new(&points).unwrap();
        let mut xi: Vec<Vec<f64>> = (0..1500)
            .map(|_| vec![next() * 4.5 - 1.75, next() * 3.0 - 0.5])
            .collect();
        xi.extend(points.iter().cloned());
        for t in &tri.simplices {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                xi.push(vec![
                    0.5 * (points[a][0] + points[b][0]),
                    0.5 * (points[a][1] + points[b][1]),
                ]);
            }
        }
        xi.push(vec![f64::NAN, 0.0]);
        let got = griddata(&points, &values, &xi, GridDataMethod::Linear, -7.0).unwrap();
        let want = scan(&points, &values, &xi, -7.0);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                g.to_bits() == w.to_bits(),
                "n = {n}, query {i} {:?}: {g} against {w}",
                xi[i]
            );
        }
    }
}

#[test]
fn nearest_equals_the_scan_with_ties() {
    use sci_rs::interpolate::{GridDataMethod, griddata};
    let mut state = 77u64;
    let mut next = move |m: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % m
    };
    for &(n, lattice) in &[(1usize, 4u64), (5, 3), (60, 5), (300, 9), (500, 1000)] {
        // points on a coarse lattice (many equal distances, some duplicates), queries on its half steps
        let points: Vec<Vec<f64>> = (0..n)
            .map(|_| vec![next(lattice) as f64, next(lattice) as f64])
            .collect();
        let values: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let xi: Vec<Vec<f64>> = (0..400)
            .map(|_| {
                vec![
                    next(2 * lattice + 3) as f64 * 0.5 - 0.5,
                    next(2 * lattice + 3) as f64 * 0.5 - 0.5,
                ]
            })
            .collect();
        let got =
            griddata(&points, &values, &xi, GridDataMethod::Nearest, f64::NAN).expect("griddata");
        for (q, g) in xi.iter().zip(&got) {
            let mut best = (f64::INFINITY, 0);
            for (i, p) in points.iter().enumerate() {
                let d = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
                if d < best.0 {
                    best = (d, i);
                }
            }
            assert_eq!(*g, values[best.1], "n={n} lattice={lattice} query {q:?}");
        }
    }
}
