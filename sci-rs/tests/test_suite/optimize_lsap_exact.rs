//! `linear_sum_assignment` against the best of all assignments, for small matrices: square and rectangular, with equal costs, infinite
//! entries and both directions.

use sci_rs::optimize::linear_sum_assignment;

/// The best total cost of assigning `k = min(rows, cols)` distinct columns to distinct rows (`None` if every assignment uses an infinity).
fn best(cost: &[Vec<f64>], maximize: bool) -> Option<f64> {
    let (nr, nc) = (cost.len(), cost[0].len());
    // rows to columns when rows <= columns, otherwise columns to rows
    let (small, large) = if nr <= nc { (nr, nc) } else { (nc, nr) };
    let at = |s: usize, l: usize| if nr <= nc { cost[s][l] } else { cost[l][s] };
    fn go(
        s: usize,
        small: usize,
        large: usize,
        used: &mut Vec<bool>,
        at: &dyn Fn(usize, usize) -> f64,
        maximize: bool,
    ) -> Option<f64> {
        if s == small {
            return Some(0.0);
        }
        let mut result: Option<f64> = None;
        for l in 0..large {
            if used[l] || at(s, l).is_infinite() {
                continue;
            }
            used[l] = true;
            if let Some(rest) = go(s + 1, small, large, used, at, maximize) {
                let total = at(s, l) + rest;
                result = Some(match result {
                    None => total,
                    Some(r) if maximize => r.max(total),
                    Some(r) => r.min(total),
                });
            }
            used[l] = false;
        }
        result
    }
    go(0, small, large, &mut vec![false; large], &at, maximize)
}

#[test]
fn assignment_is_valid_and_optimal() {
    let mut state = 2024u64;
    let mut next = move |m: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % m
    };
    for round in 0..400 {
        let nr = 1 + next(6) as usize;
        let nc = 1 + next(6) as usize;
        let levels = [3u64, 5, 50][round % 3];
        let maximize = round % 2 == 1;
        let with_inf = round % 5 == 0;
        let cost: Vec<Vec<f64>> = (0..nr)
            .map(|_| {
                (0..nc)
                    .map(|_| {
                        if with_inf && next(4) == 0 {
                            if maximize {
                                f64::NEG_INFINITY
                            } else {
                                f64::INFINITY
                            }
                        } else {
                            next(levels) as f64 - 2.0
                        }
                    })
                    .collect()
            })
            .collect();
        let want = best(&cost, maximize);
        match linear_sum_assignment(&cost, maximize) {
            Ok((rows, cols)) => {
                let want = want
                    .unwrap_or_else(|| panic!("round {round}: a result for an infeasible matrix"));
                assert_eq!(rows.len(), nr.min(nc));
                assert_eq!(cols.len(), rows.len());
                assert!(
                    rows.windows(2).all(|w| w[0] < w[1]),
                    "rows increase, round {round}"
                );
                let mut seen = vec![false; nc];
                for &c in &cols {
                    assert!(!seen[c], "column used twice, round {round}");
                    seen[c] = true;
                }
                let total: f64 = rows.iter().zip(&cols).map(|(&r, &c)| cost[r][c]).sum();
                assert!(
                    (total - want).abs() < 1e-9,
                    "round {round}: {total} vs {want} for {cost:?} maximize={maximize}"
                );
            }
            Err(_) => {
                // an error: the matrix is infeasible, or (for maximise) holds a -inf that SciPy rejects as invalid
                let invalid = cost
                    .iter()
                    .flatten()
                    .any(|v| (if maximize { -v } else { *v }) == f64::NEG_INFINITY);
                assert!(
                    want.is_none() || invalid,
                    "round {round}: error for a feasible matrix {cost:?}"
                );
            }
        }
    }
}
