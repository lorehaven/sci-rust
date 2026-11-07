//! Single linkage (SciPy's minimum-spanning-tree procedure) against the minimax path distances: the cophenetic distance of two points
//! in a single-linkage dendrogram is the smallest possible largest edge on a path between them.

// loops over positions that index several arrays are the plainest way to write a check against the definition
#![allow(clippy::needless_range_loop)]

use sci_rs::cluster::{Linkage, cophenet, is_valid_linkage, linkage};

fn condensed(points: &[Vec<f64>]) -> Vec<f64> {
    let n = points.len();
    let mut y = Vec::with_capacity(n * (n - 1) / 2);
    for i in 0..n {
        for j in i + 1..n {
            y.push(
                points[i]
                    .iter()
                    .zip(&points[j])
                    .map(|(a, b)| (a - b) * (a - b))
                    .sum::<f64>()
                    .sqrt(),
            );
        }
    }
    y
}

#[test]
fn single_linkage_cophenetic_distances_are_the_minimax_path_distances() {
    for &(n, levels) in &[
        (2usize, 5u64),
        (3, 5),
        (10, 4),
        (45, 1000),
        (45, 3),
        (80, 9),
    ] {
        let mut state = 11 + n as u64;
        // few levels make many equal distances and duplicate points
        let points: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                (0..3)
                    .map(|_| {
                        state = state
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        ((state >> 33) % levels) as f64
                    })
                    .collect()
            })
            .collect();
        let y = condensed(&points);
        let z = linkage(&y, Linkage::Single).expect("linkage");
        assert!(is_valid_linkage(&z), "n={n}");
        assert!(
            z.windows(2).all(|w| w[0][2] <= w[1][2]),
            "heights increase, n={n}"
        );
        assert_eq!(z.last().expect("rows")[3], n as f64);
        // minimax distances
        let mut d = vec![vec![0.0; n]; n];
        let mut k = 0;
        for i in 0..n {
            for j in i + 1..n {
                d[i][j] = y[k];
                d[j][i] = y[k];
                k += 1;
            }
        }
        for m in 0..n {
            for i in 0..n {
                for j in 0..n {
                    let via = d[i][m].max(d[m][j]);
                    if via < d[i][j] {
                        d[i][j] = via;
                    }
                }
            }
        }
        let coph = cophenet(&z);
        let mut k = 0;
        for i in 0..n {
            for j in i + 1..n {
                assert_eq!(coph[k], d[i][j], "n={n} levels={levels} pair ({i},{j})");
                k += 1;
            }
        }
    }
}
