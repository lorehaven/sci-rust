//! `RectSphereBivariateSpline` with continuous poles. SciPy's compiled `spgrid` reads past the end of its data for these
//! options (its result is NaN or depends on the heap), so there is no golden case; the properties of a surface on the
//! sphere are checked instead.

use std::f64::consts::PI;

use sci_rs::interpolate::{RectSphereBivariateSpline, RectSphereOptions};

fn data() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let u: Vec<f64> = (0..9)
        .map(|i| 0.15 + (PI - 0.3) * f64::from(i) / 8.0)
        .collect();
    let v: Vec<f64> = (0..14)
        .map(|i| (-PI + 0.1) + ((PI - 0.3) - (-PI + 0.1)) * f64::from(i) / 13.0)
        .collect();
    let mut r = Vec::new();
    for &a in &u {
        for &b in &v {
            r.push(
                1.0 + 0.3 * a.cos()
                    + 0.2 * a.sin() * b.cos()
                    + 0.1 * (2.0 * a).sin() * (2.0 * b).sin(),
            );
        }
    }
    (u, v, r)
}

#[test]
fn continuous_poles_are_single_valued_with_a_dipole_gradient() {
    let (u, v, r) = data();
    for s in [0.0, 1e-4] {
        let opts = RectSphereOptions {
            s,
            pole_continuity: (true, true),
            ..RectSphereOptions::default()
        };
        let sp = RectSphereBivariateSpline::new(&u, &v, &r, &opts).expect("fit");
        for pole in [0.0, PI] {
            let values: Vec<f64> = (0..6)
                .map(|k| sp.ev(pole, -PI + 0.5 * f64::from(k), 0, 0).expect("ev"))
                .collect();
            assert!(
                values.iter().all(|x| (x - values[0]).abs() < 1e-12),
                "{values:?}"
            );
            // the derivative along the colatitude at a pole is a cos(phi) + b sin(phi), the trigonometric functions
            // being FITPACK's cubic periodic spline interpolants of them (good to about 1e-5)
            let d = |phi: f64| sp.ev(pole, phi, 1, 0).expect("ev");
            let (a, b) = (d(0.0), d(PI / 2.0));
            for phi in [-2.0_f64, 0.7, 2.5] {
                let want = a * phi.cos() + b * phi.sin();
                assert!((d(phi) - want).abs() < 1e-4, "{pole}: {} vs {want}", d(phi));
            }
        }
    }
}

#[test]
fn continuous_poles_still_fit_a_dipole_exactly() {
    let (u, v, r) = data();
    let opts = RectSphereOptions {
        s: 0.0,
        pole_continuity: (true, true),
        ..RectSphereOptions::default()
    };
    let sp = RectSphereBivariateSpline::new(&u, &v, &r, &opts).expect("fit");
    let mut worst = 0.0_f64;
    for (i, &a) in u.iter().enumerate() {
        for (j, &b) in v.iter().enumerate() {
            worst = worst.max((sp.ev(a, b, 0, 0).expect("ev") - r[i * v.len() + j]).abs());
        }
    }
    assert!(worst < 1e-9, "interpolation error {worst}");
}
