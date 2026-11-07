//! `KdTree::query_ball_point`, `query_pairs` and `count_neighbors` (pruned searches) against the scan of every point.

use sci_rs::spatial::KdTree;

fn points(n: usize, dim: usize, salt: u64, spread: u64) -> Vec<Vec<f64>> {
    let mut state = salt;
    (0..n)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 33) % spread) as f64 / 7.0
                })
                .collect()
        })
        .collect()
}

fn distance(a: &[f64], b: &[f64], p: f64) -> f64 {
    if p.is_infinite() {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    } else if p == 1.0 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum()
    } else if p == 2.0 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt()
    } else {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs().powf(p))
            .sum::<f64>()
            .powf(1.0 / p)
    }
}

#[test]
fn pruned_searches_equal_the_full_scan() {
    // spreads that give many duplicate coordinates (ties across the split planes) and few
    for &(n, dim, spread) in &[
        (1usize, 2usize, 50u64),
        (7, 3, 50),
        (200, 2, 40),
        (500, 3, 1000),
        (300, 5, 12),
        (900, 1, 100000),
    ] {
        let data = points(n, dim, 3 + n as u64, spread);
        let tree = KdTree::new(data.clone()).expect("tree");
        let other_data = points(120, dim, 91, spread);
        let other = KdTree::new(other_data.clone()).expect("tree");
        for p in [1.0, 2.0, 3.0, f64::INFINITY] {
            for r in [0.0, 0.5, 2.0, 6.0, 1e9] {
                // balls around some of the points and some other points
                for q in data.iter().step_by(17).chain(other_data.iter().step_by(23)) {
                    let want: Vec<usize> =
                        (0..n).filter(|&i| distance(q, &data[i], p) <= r).collect();
                    assert_eq!(
                        tree.query_ball_point(q, r, p).expect("ball"),
                        want,
                        "ball n={n} dim={dim} p={p} r={r}"
                    );
                }
                let mut pairs = Vec::new();
                for i in 0..n {
                    for j in i + 1..n {
                        if distance(&data[i], &data[j], p) <= r {
                            pairs.push((i, j));
                        }
                    }
                }
                assert_eq!(
                    tree.query_pairs(r, p),
                    pairs,
                    "pairs n={n} dim={dim} p={p} r={r}"
                );
                let count = data
                    .iter()
                    .map(|a| other_data.iter().filter(|b| distance(a, b, p) <= r).count())
                    .sum::<usize>();
                assert_eq!(
                    tree.count_neighbors(&other, r, p),
                    count,
                    "count n={n} dim={dim} p={p} r={r}"
                );
            }
        }
    }
    // an empty tree
    let empty = KdTree::new(Vec::new()).expect("tree");
    assert_eq!(empty.query_pairs(1.0, 2.0), Vec::<(usize, usize)>::new());
}
