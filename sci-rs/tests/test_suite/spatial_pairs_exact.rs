//! `pdist` and `cdist` for correlation and cosine (rows prepared once, four pairs per loop) against the function of one pair, to the bit.

use sci_rs::spatial::{self as sd, Metric};

fn rows(n: usize, dim: usize, salt: u64) -> Vec<Vec<f64>> {
    let mut state = salt;
    (0..n)
        .map(|_| {
            (0..dim)
                .map(|_| {
                    state = state
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((state >> 33) % 1000) as f64 / 37.0 - 8.0
                })
                .collect()
        })
        .collect()
}

#[test]
fn prepared_rows_give_the_pair_functions_bit_for_bit() {
    for &(n, dim) in &[(2usize, 3usize), (5, 1), (6, 7), (11, 10), (14, 4)] {
        let x = rows(n, dim, 7 + n as u64);
        let y = rows(n + 3, dim, 99);
        for (metric, f) in [
            (
                Metric::Correlation,
                sd::correlation as fn(&[f64], &[f64]) -> sci_rs::Result<f64>,
            ),
            (Metric::Cosine, sd::cosine),
            (Metric::CityBlock, sd::cityblock),
            (Metric::Euclidean, sd::euclidean),
            (Metric::SqEuclidean, sd::sqeuclidean),
            (Metric::Chebyshev, sd::chebyshev),
        ] {
            let p = sd::pdist(&x, &metric).expect("pdist");
            let mut k = 0;
            for i in 0..n {
                for j in i + 1..n {
                    assert_eq!(
                        p[k].to_bits(),
                        f(&x[i], &x[j]).expect("pair").to_bits(),
                        "n={n} dim={dim} ({i},{j})"
                    );
                    k += 1;
                }
            }
            let c = sd::cdist(&x, &y, &metric).expect("cdist");
            for (i, r) in c.iter().enumerate() {
                for (j, v) in r.iter().enumerate() {
                    assert_eq!(v.to_bits(), f(&x[i], &y[j]).expect("pair").to_bits());
                }
            }
        }
    }
    // rows of different lengths are still an error
    let ragged = vec![vec![1.0, 2.0], vec![1.0]];
    assert!(sd::pdist(&ragged, &Metric::Correlation).is_err());
}
