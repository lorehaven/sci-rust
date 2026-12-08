//! `make_interp_spline` and `splrep` (the banded collocation solve) by the interpolation property: the spline takes the data values
//! at the data points, and satisfies the boundary conditions it was given; and the errors for bad `x`, `t` and conditions.

use sci_rs::interpolate::{BSpline, SplineBc, make_interp_spline, splev, splrep};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) % 1_000_001) as f64 / 1_000_000.0
    }
}

fn data(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut r = Lcg(seed);
    let mut x = Vec::with_capacity(n);
    let mut at = -1.0;
    for _ in 0..n {
        at += 0.5 + r.next(); // steps from 0.5 to 1.5
        x.push(at);
    }
    let y = x.iter().map(|v| (v * 0.7).sin() * 3.0 + r.next()).collect();
    (x, y)
}

fn check_interpolates(s: &BSpline, x: &[f64], y: &[f64], what: &str) {
    let scale = y.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
    for (i, (&xi, &yi)) in x.iter().zip(y).enumerate() {
        let got = s.eval(xi);
        assert!(
            (got - yi).abs() <= 1e-9 * scale,
            "{what}: at x[{i}] = {xi}: {got} against {yi}"
        );
    }
    let all = s.eval_all(x);
    for (g, w) in all.iter().zip(y) {
        assert!((g - w).abs() <= 1e-9 * scale, "{what}: eval_all");
    }
}

#[test]
fn not_a_knot_splines_of_degrees_one_to_five_take_the_data_values() {
    for n in [6usize, 7, 12, 40, 150, 600] {
        let (x, y) = data(n, n as u64);
        for k in 1..=5 {
            if n <= k {
                continue;
            }
            let s = make_interp_spline(&x, &y, k, None, (&SplineBc::NotAKnot, &SplineBc::NotAKnot))
                .unwrap_or_else(|e| panic!("n={n} k={k}: {e}"));
            check_interpolates(&s, &x, &y, &format!("make_interp_spline n={n} k={k}"));
            assert_eq!(s.k, k);
            let tck = splrep(&x, &y, k, 0.0).expect("splrep");
            let v = splev(&x, &tck, 0).expect("splev");
            let scale = y.iter().fold(1.0_f64, |m, v| m.max(v.abs()));
            for (g, w) in v.iter().zip(&y) {
                assert!((g - w).abs() <= 1e-9 * scale, "splrep n={n} k={k}");
            }
        }
    }
}

#[test]
fn splines_with_boundary_conditions_take_the_data_and_the_derivatives() {
    for n in [8usize, 30, 200] {
        let (x, y) = data(n, 3 * n as u64);
        let (a, b) = (x[0], x[n - 1]);
        // cubic: natural, clamped, mixed, given first and second derivatives
        let cubic: Vec<(SplineBc, SplineBc)> = vec![
            (SplineBc::Natural, SplineBc::Natural),
            (SplineBc::Clamped, SplineBc::Clamped),
            (SplineBc::Natural, SplineBc::Clamped),
            (
                SplineBc::Derivatives(vec![(1, 0.7)]),
                SplineBc::Derivatives(vec![(1, -1.3)]),
            ),
            (
                SplineBc::Derivatives(vec![(2, 0.25)]),
                SplineBc::Derivatives(vec![(2, -0.5)]),
            ),
        ];
        for (l, r) in &cubic {
            let what = format!("cubic n={n} {l:?} {r:?}");
            let s = make_interp_spline(&x, &y, 3, None, (l, r)).expect("spline");
            check_interpolates(&s, &x, &y, &what);
            for (bc, at) in [(l, a), (r, b)] {
                let given: Vec<(usize, f64)> = match bc {
                    SplineBc::Natural => vec![(2, 0.0)],
                    SplineBc::Clamped => vec![(1, 0.0)],
                    SplineBc::Derivatives(d) => d.clone(),
                    SplineBc::NotAKnot => vec![],
                };
                for (order, value) in given {
                    let got = s.eval_nu(at, order);
                    assert!(
                        (got - value).abs() < 1e-8,
                        "{what}: derivative {order} at {at}: {got}"
                    );
                }
            }
        }
        // degree five with two conditions at each end, degree two and four with one at the start (the knots are not-a-knot-free)
        let both = |d: Vec<(usize, f64)>| SplineBc::Derivatives(d);
        let s = make_interp_spline(
            &x,
            &y,
            5,
            None,
            (
                &both(vec![(1, 0.5), (2, 0.0)]),
                &both(vec![(1, -0.5), (2, 1.0)]),
            ),
        )
        .expect("quintic");
        check_interpolates(&s, &x, &y, &format!("quintic n={n}"));
        assert!((s.eval_nu(a, 1) - 0.5).abs() < 1e-7 && s.eval_nu(a, 2).abs() < 1e-6);
        assert!((s.eval_nu(b, 1) + 0.5).abs() < 1e-7 && (s.eval_nu(b, 2) - 1.0).abs() < 1e-6);
        let s = make_interp_spline(&x, &y, 2, None, (&SplineBc::Natural, &SplineBc::NotAKnot));
        // one condition on one side only: the knots are augmented and the count must fit; the outcome is an interpolant or an error,
        // never a spline that misses the data
        if let Ok(s) = s {
            check_interpolates(&s, &x, &y, &format!("quadratic natural n={n}"));
        }
    }
}

#[test]
fn explicit_knots_are_used() {
    let (x, y) = data(20, 1);
    // the not-a-knot knots written out
    let auto = make_interp_spline(&x, &y, 3, None, (&SplineBc::NotAKnot, &SplineBc::NotAKnot))
        .expect("spline");
    let own = make_interp_spline(
        &x,
        &y,
        3,
        Some(&auto.t),
        (&SplineBc::NotAKnot, &SplineBc::NotAKnot),
    )
    .expect("spline");
    check_interpolates(&own, &x, &y, "explicit knots");
    for (p, q) in auto.c.iter().zip(&own.c) {
        assert!((p - q).abs() < 1e-9);
    }
}

#[test]
fn bad_input_is_a_value_error() {
    let nak = SplineBc::NotAKnot;
    let (x, y) = data(10, 5);
    let name = |r: sci_rs::Result<BSpline>| r.map(|_| ()).map_err(|e| e.kind().name());
    // repeated x, descending x, a repeated pair anywhere
    let mut rep = x.clone();
    rep[4] = rep[3];
    assert_eq!(
        name(make_interp_spline(&rep, &y, 3, None, (&nak, &nak))),
        Err("ValueError")
    );
    let mut rep = x.clone();
    rep[9] = rep[8];
    for k in 1..=5 {
        assert_eq!(
            name(make_interp_spline(&rep, &y, k, None, (&nak, &nak))),
            Err("ValueError"),
            "k={k}"
        );
        assert!(splrep(&rep, &y, k, 0.0).is_err());
    }
    let rev: Vec<f64> = x.iter().rev().copied().collect();
    assert_eq!(
        name(make_interp_spline(&rev, &y, 3, None, (&nak, &nak))),
        Err("ValueError")
    );
    // all x equal
    let same = vec![2.0; 10];
    assert_eq!(
        name(make_interp_spline(&same, &y, 3, None, (&nak, &nak))),
        Err("ValueError")
    );
    // lengths
    assert_eq!(
        name(make_interp_spline(&x, &y[..9], 3, None, (&nak, &nak))),
        Err("ValueError")
    );
    // k = 0 with a condition
    assert!(make_interp_spline(&x, &y, 0, None, (&SplineBc::Natural, &nak)).is_err());
    // too few points for the degree
    assert!(make_interp_spline(&x[..3], &y[..3], 5, None, (&nak, &nak)).is_err());
    assert!(splrep(&x[..3], &y[..3], 3, 0.0).is_err());
    assert!(splrep(&x, &y, 6, 0.0).is_err());
    assert!(splrep(&x, &y, 0, 0.0).is_err());
    assert!(splrep(&x, &y, 3, 1.0).is_err());
    // conditions that do not fit the knots: three on one side for a cubic
    let too_many = SplineBc::Derivatives(vec![(1, 0.0), (2, 0.0), (3, 0.0)]);
    assert!(make_interp_spline(&x, &y, 3, None, (&too_many, &nak)).is_err());
    // knots that break the Schoenberg-Whitney conditions (all interior knots at one place) make the system singular
    let mut t = vec![x[0]; 4];
    t.extend(std::iter::repeat_n(x[1] + 1e-3, 6));
    t.extend(std::iter::repeat_n(x[9], 4));
    assert!(make_interp_spline(&x, &y, 3, Some(&t), (&nak, &nak)).is_err());
}
