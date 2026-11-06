//! `optimal_leaf_ordering` takes the two-step minimisation over dense matrices; this checks it against the plain
//! four-index dynamic programme (kept here as the reference), on random data and every linkage method: the same ordering.

use sci_rs::cluster::{Linkage, linkage, optimal_leaf_ordering};
use sci_rs::spatial::{Metric, pdist};

fn sci_err(m: &str) -> String {
    m.to_string()
}

#[allow(
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::type_complexity
)]
fn reference(z: &[[f64; 4]], y: &[f64]) -> Result<Vec<[f64; 4]>, String> {
    let n = z.len() + 1;
    if y.len() != n * (n - 1) / 2 {
        return Err(sci_err(
            "Linkage `Z` and condensed distance matrix `y` must be consistent.",
        ));
    }
    if y.iter().any(|v| !v.is_finite()) {
        return Err(sci_err(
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
    // the leaves below every node, and the cost of the best ordering with leaves (i, j) at its ends
    let mut leaves: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();
    let mut cost: Vec<std::collections::HashMap<(usize, usize), f64>> = (0..n)
        .map(|i| std::collections::HashMap::from([((i, i), 0.0)]))
        .collect();
    for row in z {
        let (a, b) = (row[0] as usize, row[1] as usize);
        let (la, lb) = (leaves[a].clone(), leaves[b].clone());
        let mut m = std::collections::HashMap::new();
        for &i in &la {
            // best cost of A ending in k, then the step to l: m1[l] = min_k M(A,i,k) + D(k,l)
            for &j in &lb {
                let mut best = f64::INFINITY;
                for &k in &la {
                    let Some(&ca) = cost[a].get(&(i, k)) else {
                        continue;
                    };
                    for &l in &lb {
                        let Some(&cb) = cost[b].get(&(l, j)) else {
                            continue;
                        };
                        best = best.min(ca + dist(k, l) + cb);
                    }
                }
                m.insert((i, j), best);
                m.insert((j, i), best);
            }
        }
        let mut all = la;
        all.extend(lb);
        leaves.push(all);
        cost.push(m);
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
        leaves: &[Vec<usize>],
        cost: &[std::collections::HashMap<(usize, usize), f64>],
        dist: &dyn Fn(usize, usize) -> f64,
    ) {
        if node < n {
            return;
        }
        let row = z[node - n];
        let (mut a, mut b) = (row[0] as usize, row[1] as usize);
        if !leaves[a].contains(&i) {
            std::mem::swap(&mut a, &mut b);
        }
        out[node - n][0] = a as f64;
        out[node - n][1] = b as f64;
        let mut best = (f64::INFINITY, 0, 0);
        for &k in &leaves[a] {
            let Some(&ca) = cost[a].get(&(i, k)) else {
                continue;
            };
            for &l in &leaves[b] {
                let Some(&cb) = cost[b].get(&(l, j)) else {
                    continue;
                };
                let c = ca + dist(k, l) + cb;
                if c < best.0 {
                    best = (c, k, l);
                }
            }
        }
        place(a, i, best.1, n, z, out, leaves, cost, dist);
        place(b, best.2, j, n, z, out, leaves, cost, dist);
    }
    if n >= 2 {
        let root = 2 * n - 2;
        let mut best = (f64::INFINITY, 0, 0);
        let mut keys: Vec<(usize, usize)> = cost[root].keys().copied().collect();
        keys.sort_unstable();
        for (i, j) in keys {
            let c = cost[root][&(i, j)];
            if c < best.0 {
                best = (c, i, j);
            }
        }
        place(root, best.1, best.2, n, z, &mut out, &leaves, &cost, &dist);
    }
    Ok(out)
}

#[test]
fn dense_two_step_equals_the_four_index_programme() {
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 11) as f64 / (1_u64 << 53) as f64
    };
    for n in [3_usize, 4, 7, 12, 25] {
        let pts: Vec<Vec<f64>> = (0..n).map(|_| vec![next(), next(), next()]).collect();
        let y = pdist(&pts, &Metric::Euclidean).unwrap();
        for method in [
            Linkage::Single,
            Linkage::Complete,
            Linkage::Average,
            Linkage::Weighted,
            Linkage::Ward,
        ] {
            let z = linkage(&y, method).unwrap();
            let want = reference(&z, &y).unwrap();
            let got = optimal_leaf_ordering(&z, &y).unwrap();
            assert_eq!(got, want, "n = {n}, {method:?}");
        }
    }
}
