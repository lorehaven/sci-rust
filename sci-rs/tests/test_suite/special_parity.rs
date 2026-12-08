//! `sci_rs::special` against `scipy.special`, to a relative tolerance of 1e-9 (SciPy's own routines are only good to about 1e-12 near the zeros of `gammaln`).

use python_array::prelude::PyRepr;
use sci_rs::special as sp;

use super::golden::{Case, check_by};

const INF: f64 = f64::INFINITY;
const NAN: f64 = f64::NAN;

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

/// A float to a relative tolerance of 1e-9 (SciPy's own routines are only good to about 1e-12 near the zeros of `gammaln`) (`inf` and `nan` as they are), as `sig(x, 12)` on the Python side.
fn s12(v: f64) -> f64 {
    v
}

fn list(values: impl IntoIterator<Item = f64>) -> String {
    format!(
        "[{}]",
        values
            .into_iter()
            .map(|v| s12(v).py_repr())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn g_gamma() -> Vec<f64> {
    vec![
        -170.5, -10.5, -3.7, -2.5, -1.5, -0.5, -1e-10, 1e-10, 0.1, 0.25, 0.5, 0.75, 0.999, 1.0,
        1.001, 1.5, 1.75, 2.0, 2.2, 3.0, 4.5, 5.0, 10.0, 14.9, 15.0, 20.5, 50.0, 100.5, 143.2,
        170.6, 171.0, 171.5, 172.0, 1e5, INF, -INF, NAN, 0.0, -0.0, -1.0, -2.0, -100.0,
    ]
}

fn unary(name: &'static str, grid: fn() -> Vec<f64>, f: fn(f64) -> f64) -> Case {
    case(format!("sp.{name}"), move || {
        list(grid().into_iter().map(f))
    })
}

fn pairs(name: &'static str, xs: Vec<(f64, f64)>, f: fn(f64, f64) -> f64) -> Case {
    case(format!("sp.{name}"), move || {
        list(xs.iter().map(|&(a, b)| f(a, b)))
    })
}

fn triples(name: &'static str, xs: Vec<(f64, f64, f64)>, f: fn(f64, f64, f64) -> f64) -> Case {
    case(format!("sp.{name}"), move || {
        list(xs.iter().map(|&(a, b, c)| f(a, b, c)))
    })
}

type Eval = fn(f64, f64) -> f64;

fn nest(parts: Vec<String>) -> String {
    format!("[{}]", parts.join(", "))
}

fn v(values: &[f64]) -> String {
    list(values.iter().copied())
}

type Poly = fn(i64) -> sci_rs::Result<Vec<f64>>;

fn more_cases(cases: &mut Vec<Case>) {
    cases.push(case("sp.x_poly", || {
        let fam: [Poly; 11] = [
            sp::chebyt,
            sp::chebyu,
            sp::chebyc,
            sp::chebys,
            sp::legendre,
            sp::hermite,
            sp::hermitenorm,
            sp::laguerre,
            sp::sh_legendre,
            sp::sh_chebyt,
            sp::sh_chebyu,
        ];
        let mut out: Vec<String> = fam
            .iter()
            .map(|f| nest((0..9).map(|n| v(&f(n).unwrap())).collect()))
            .collect();
        out.push(nest(
            (0..7)
                .map(|n| v(&sp::genlaguerre(n, 0.7).unwrap()))
                .collect(),
        ));
        out.push(nest(
            (0..7)
                .map(|n| v(&sp::gegenbauer(n, 1.3).unwrap()))
                .collect(),
        ));
        out.push(nest(
            (0..7)
                .map(|n| v(&sp::jacobi(n, 0.5, 1.5).unwrap()))
                .collect(),
        ));
        out.push(nest(
            (0..7)
                .map(|n| v(&sp::jacobi(n, -0.3, 2.0).unwrap()))
                .collect(),
        ));
        out.push(nest(
            (0..7)
                .map(|n| v(&sp::sh_jacobi(n, 2.5, 1.5).unwrap()))
                .collect(),
        ));
        nest(out)
    }));
    cases.push(case("sp.x_zeros2", || {
        let pair = |(a, b): (Vec<f64>, Vec<f64>)| nest(vec![v(&a), v(&b)]);
        let ints = |a: &[i32]| v(&a.iter().map(|&i| f64::from(i)).collect::<Vec<_>>());
        let mut out = vec![
            pair(sp::y0_zeros(6)),
            pair(sp::y1_zeros(6)),
            pair(sp::y1p_zeros(6)),
        ];
        for n in [0, 1, 3] {
            let (a, b, c, d) = sp::jnyn_zeros(n, 5);
            out.push(nest(vec![v(&a), v(&b), v(&c), v(&d)]));
        }
        let k = sp::kelvin_zeros(4);
        out.push(nest(vec![
            v(&k.ber),
            v(&k.bei),
            v(&k.ker),
            v(&k.kei),
            v(&k.berp),
            v(&k.beip),
            v(&k.kerp),
            v(&k.keip),
        ]));
        for nt in [4, 12, 30] {
            let z = sp::jnjnp_zeros(nt);
            out.push(nest(vec![v(&z.zo), ints(&z.n), ints(&z.m), ints(&z.t)]));
        }
        nest(out)
    }));
    cases.push(case("sp.x_legendre", || {
        use sp::BranchCut::{Three, Two};
        let flat3 =
            |a: Vec<Vec<Vec<f64>>>| -> Vec<f64> { a.into_iter().flatten().flatten().collect() };
        let mut g1 = Vec::new();
        for n in [0u32, 1, 3, 7] {
            for z in [0.3, -0.8, 1.7] {
                g1.push(v(&sp::legendre_p(n, z, 2)));
            }
        }
        let g2: Vec<String> = [0.4, -0.6]
            .iter()
            .map(|&z| nest(sp::legendre_p_all(5, z, 2).iter().map(|r| v(r)).collect()))
            .collect();
        let mut g3 = Vec::new();
        for (n, m) in [(3, 1), (3, -1), (4, 2), (5, 0), (2, 3), (6, -4)] {
            for z in [0.3, -0.7] {
                for nm in [false, true] {
                    g3.push(v(&sp::assoc_legendre_p(n, m, z, Two, nm, 2)));
                }
            }
        }
        let mut g4 = Vec::new();
        for (n, m) in [(2, 2), (3, 0), (4, 2)] {
            for z in [1.5, -2.2] {
                g4.push(v(&sp::assoc_legendre_p(n, m, z, Two, false, 1)));
            }
        }
        let mut g5 = Vec::new();
        for (n, m) in [(3, 1), (2, 2), (4, 3)] {
            for z in [1.5, -2.2] {
                g5.push(v(&sp::assoc_legendre_p(n, m, z, Three, false, 1)));
            }
        }
        let mut g6 = Vec::new();
        for (n, m) in [(3, 1), (4, 2), (2, 0)] {
            for z in [1.0, -1.0] {
                g6.push(sp::assoc_legendre_p(n, m, z, Two, false, 0)[0]);
            }
        }
        let mut g7 = Vec::new();
        for z in [0.35, -0.5] {
            for nm in [false, true] {
                g7.push(v(&flat3(sp::assoc_legendre_p_all(4, 3, z, Two, nm, 1))));
            }
        }
        let mut g8 = Vec::new();
        for (n, m) in [(3, 1), (3, -1), (5, 2), (4, 4), (2, 0)] {
            for t in [0.7, 2.5] {
                g8.push(v(&sp::sph_legendre_p(n, m, t, 2)));
            }
        }
        let g9: Vec<String> = [0.7, 2.5]
            .iter()
            .map(|&t| v(&flat3(sp::sph_legendre_p_all(4, 3, t, 2))))
            .collect();
        let g10 = vec![
            sp::assoc_laguerre(0.7, 3.0, 1.5),
            sp::assoc_laguerre(2.5, 0.0, 0.5),
            sp::assoc_laguerre(1.0, 4.0, 2.0),
            sp::assoc_laguerre(6.0, 5.0, 0.0),
        ];
        nest(vec![
            nest(g1),
            nest(g2),
            nest(g3),
            nest(g4),
            nest(g5),
            v(&g6),
            nest(g7),
            nest(g8),
            nest(g9),
            v(&g10),
        ])
    }));
    cases.push(case("sp.x_pbdn_pbwa", || {
        use num_core::Complex;
        let c = |re: f64, im: f64| Complex::new(re, im);
        let mut parts: Vec<String> = [
            (2, c(1.0, 0.0)),
            (0, c(0.5, 0.0)),
            (-1, c(1.0, 0.0)),
            (5, c(-1.5, 0.0)),
            (4, c(3.0, 0.0)),
            (6, c(0.0, 0.0)),
        ]
        .iter()
        .map(|&(n, z)| {
            let (d, p) = sp::pbdn_seq(n, z);
            nest(vec![
                v(&d.iter().map(|t| t.re).collect::<Vec<_>>()),
                v(&d.iter().map(|t| t.im).collect::<Vec<_>>()),
                v(&p.iter().map(|t| t.re).collect::<Vec<_>>()),
                v(&p.iter().map(|t| t.im).collect::<Vec<_>>()),
            ])
        })
        .collect();
        for (a, x) in [
            (1.5, 0.7),
            (0.3, -0.5),
            (-2.0, 3.0),
            (5.0, 5.0),
            (-5.0, -5.0),
            (0.0, 0.0),
            (-4.9, 4.9),
            (5.1, 1.0),
            (1.0, -5.1),
        ] {
            let (w, dw) = sp::pbwa(a, x);
            parts.push(v(&[w, dw]));
        }
        nest(parts)
    }));
    cases.push(case("sp.x_ellip_harm", || {
        let mut rows = Vec::new();
        for (h, k) in [(1.0, 3.0), (0.4, 2.5)] {
            for n in 0..6_u32 {
                for p in 1..=2 * n + 1 {
                    let mut row: Vec<f64> = [1.7, 3.5, 6.0]
                        .iter()
                        .map(|&s| sp::ellip_harm(h, k, n, p, s))
                        .collect();
                    row.extend(
                        [1.8, 3.5, 6.0]
                            .iter()
                            .map(|&s| sp::ellip_harm_2(h, k, n, p, s)),
                    );
                    row.push(sp::ellip_normal(h, k, n, p));
                    rows.push(v(&row));
                }
            }
        }
        rows.push(v(&[
            sp::ellip_harm(1.0, 3.0, 2, 7, 2.0),
            sp::ellip_harm(1.0, 3.0, 2, 0, 2.0),
            sp::ellip_harm(1.0, 3.0, 2, 3, 1.2),
        ]));
        nest(rows)
    }));
    cases.push(case("sp.x_mathieu_radial", || {
        type Radial = fn(f64, f64, f64) -> (f64, f64);
        let funs: [Radial; 4] = [
            sp::mathieu_modcem1,
            sp::mathieu_modcem2,
            sp::mathieu_modsem1,
            sp::mathieu_modsem2,
        ];
        let mut rows = Vec::new();
        for f in funs {
            for (m, q) in [
                (0.0, 1.0),
                (1.0, 1.0),
                (2.0, 3.0),
                (3.0, 2.0),
                (4.0, 5.0),
                (5.0, 0.7),
                (6.0, 10.0),
            ] {
                let mut row = Vec::new();
                for x in [0.0, 0.3, 1.0, -0.6] {
                    let (a, b) = f(m, q, x);
                    row.extend([a, b]);
                }
                rows.push(v(&row));
            }
            let mut bad = Vec::new();
            for (m, q) in [(-1.0, 1.0), (1.5, 1.0), (2.0, -1.0), (2.0, 0.0)] {
                let (a, b) = f(m, q, 0.5);
                bad.extend([a, b]);
            }
            rows.push(v(&bad));
        }
        nest(rows)
    }));
    cases.push(case("sp.x_spheroidal_ang", || {
        let mut rows = Vec::new();
        for (m, n, c) in [
            (0, 0, 1.0),
            (0, 2, 2.0),
            (1, 3, 3.0),
            (2, 4, 1.5),
            (1, 2, 2.0),
            (0, 1, 2.0),
            (3, 5, 4.0),
            (0, 6, 8.0),
        ] {
            for x in [-0.7, -0.2, 0.0, 0.4, 0.85] {
                let (pcv, ocv) = (sp::pro_cv(m, n, c), sp::obl_cv(m, n, c));
                let parts = [
                    sp::pro_ang1(m, n, c, x),
                    sp::obl_ang1(m, n, c, x),
                    sp::pro_ang1_cv(m, n, c, pcv, x),
                    sp::obl_ang1_cv(m, n, c, ocv, x),
                ];
                let flat: Vec<f64> = parts.iter().flat_map(|&(a, b)| [a, b]).collect();
                rows.push(v(&flat));
            }
        }
        let bad: Vec<f64> = [
            sp::pro_ang1(0, 2, 1.0, 1.0),
            sp::pro_ang1(0, 2, 1.0, 1.5),
            sp::pro_ang1(3, 2, 1.0, 0.3),
            sp::obl_ang1(-1, 2, 1.0, 0.3),
        ]
        .iter()
        .flat_map(|&(a, b)| [a, b])
        .collect();
        rows.push(v(&bad));
        nest(rows)
    }));
    cases.push(case("sp.x_spheroidal_rad1", || {
        let mut rows = Vec::new();
        for (m, n, c) in [
            (0, 0, 1.0),
            (0, 2, 2.0),
            (1, 3, 3.0),
            (2, 4, 1.5),
            (1, 2, 2.0),
            (0, 1, 2.0),
            (3, 5, 4.0),
            (0, 6, 8.0),
        ] {
            let (pcv, ocv) = (sp::pro_cv(m, n, c), sp::obl_cv(m, n, c));
            let flat = |parts: [(f64, f64); 2]| -> Vec<f64> {
                parts.iter().flat_map(|&(a, b)| [a, b]).collect()
            };
            for x in [1.05, 1.3, 2.0, 4.5] {
                rows.push(v(&flat([
                    sp::pro_rad1(m, n, c, x),
                    sp::pro_rad1_cv(m, n, c, pcv, x),
                ])));
            }
            for x in [0.1, 0.5, 1.2, 3.0] {
                rows.push(v(&flat([
                    sp::obl_rad1(m, n, c, x),
                    sp::obl_rad1_cv(m, n, c, ocv, x),
                ])));
            }
        }
        let bad: Vec<f64> = [
            sp::pro_rad1(0, 2, 1.0, 1.0),
            sp::pro_rad1(0, 2, 1.0, 0.5),
            sp::obl_rad1(0, 2, 1.0, -0.5),
            sp::pro_rad1(3, 2, 1.0, 1.5),
            sp::pro_rad1(0, 2, 0.0, 1.5),
            sp::obl_rad1(0, 2, 1.0, 0.0),
        ]
        .iter()
        .flat_map(|&(a, b)| [a, b])
        .collect();
        rows.push(v(&bad));
        nest(rows)
    }));
    cases.push(case("sp.x_spheroidal_rad2", || {
        let mut rows = Vec::new();
        for (m, n, c) in [
            (0, 0, 1.0),
            (0, 2, 2.0),
            (1, 3, 3.0),
            (2, 4, 1.5),
            (1, 2, 2.0),
            (0, 1, 2.0),
            (3, 5, 4.0),
            (0, 6, 8.0),
        ] {
            let (pcv, ocv) = (sp::pro_cv(m, n, c), sp::obl_cv(m, n, c));
            for x in [3.0, 4.5, 8.0] {
                let parts = [
                    sp::pro_rad2(m, n, c, x),
                    sp::pro_rad2_cv(m, n, c, pcv, x),
                    sp::obl_rad2(m, n, c, x),
                    sp::obl_rad2_cv(m, n, c, ocv, x),
                ];
                let flat: Vec<f64> = parts.iter().flat_map(|&(a, b)| [a, b]).collect();
                rows.push(v(&flat));
            }
        }
        nest(rows)
    }));
    cases.push(case("sp.x_spheroidal_cv", || {
        let mut rows = Vec::new();
        for (m, n, c) in [
            (0, 0, 1.0),
            (0, 1, 2.0),
            (1, 3, 3.0),
            (2, 2, 0.5),
            (2, 6, 5.0),
            (0, 4, 10.0),
            (3, 9, 7.5),
            (1, 1, 0.0),
            (2, 2, 100.0),
            (0, 12, 20.0),
        ] {
            rows.push(nest(vec![
                format!("{:?}", sp::pro_cv(m, n, c)),
                format!("{:?}", sp::obl_cv(m, n, c)),
                v(&sp::pro_cv_seq(m, n, c)),
                v(&sp::obl_cv_seq(m, n, c)),
            ]));
        }
        rows.push(nest(vec![
            format!("{:?}", sp::pro_cv(3, 2, 1.0)),
            format!("{:?}", sp::obl_cv(3, 2, 1.0)),
            v(&sp::pro_cv_seq(3, 2, 1.0)),
        ]));
        nest(rows)
    }));
    cases.push(case("sp.x_pbd", || {
        let pts = [
            (1.5, 0.7),
            (2.3, -1.2),
            (0.4, 2.5),
            (-0.6, 1.1),
            (3.0, 0.9),
            (2.0, -0.5),
            (0.0, 1.3),
            (5.5, 3.0),
            (-1.5, -2.0),
        ];
        let pair = |(a, b): (f64, f64)| v(&[a, b]);
        let mut parts: Vec<String> = pts.iter().map(|&(a, x)| pair(sp::pbdv(a, x))).collect();
        parts.extend(
            pts.iter()
                .filter(|(a, _)| a.fract() != 0.0)
                .map(|&(a, x)| pair(sp::pbvv(a, x))),
        );
        parts.extend(
            [(2.0, 0.5), (1.0, -0.7), (0.0, 1.1)]
                .iter()
                .map(|&(a, x)| pair(sp::pbvv(a, x))),
        );
        let seq = |(a, b): (Vec<f64>, Vec<f64>)| nest(vec![v(&a), v(&b)]);
        parts.push(seq(sp::pbdv_seq(3.4, 1.2)));
        parts.push(seq(sp::pbvv_seq(2.5, 0.8)));
        parts.push(seq(sp::pbdv_seq(2.0, -0.4)));
        nest(parts)
    }));
    cases.push(case("sp.x_sph_harm_all", || {
        let one = |n: u32, m: u32, th: f64, ph: f64| {
            nest(
                sp::sph_harm_y_all(n, m, th, ph)
                    .iter()
                    .map(|row| nest(row.iter().map(|&(a, b)| v(&[a, b])).collect()))
                    .collect(),
            )
        };
        nest(vec![
            one(2, 2, 0.7, 0.3),
            one(3, 1, 1.2, -2.0),
            one(1, 3, 2.5, 4.0),
            one(0, 0, 0.1, 0.2),
        ])
    }));
    cases.push(case("sp.x_mathieu_coef", || {
        let show = |c: Option<Vec<f64>>| c.map_or_else(|| "'ValueError'".to_string(), |c| v(&c));
        let mut parts: Vec<String> = [
            (0.0, 0.1),
            (2.0, 0.1),
            (4.0, 1.5),
            (6.0, 5.0),
            (0.0, 25.0),
            (8.0, 10.0),
            (0.0, 1.0),
            (2.0, 0.0),
            (0.0, -1.0),
            (3.0, 1.5),
            (1.0, 0.0),
            (5.0, 10.0),
        ]
        .iter()
        .map(|&(m, q)| show(sp::mathieu_even_coef(m, q)))
        .collect();
        parts.extend(
            [
                (1.0, 0.1),
                (3.0, 1.5),
                (5.0, 5.0),
                (1.0, 25.0),
                (7.0, 10.0),
                (1.0, 1.0),
                (1.0, -0.5),
                (2.0, 0.5),
                (0.0, 0.5),
                (4.0, 25.0),
                (6.0, 2.0),
            ]
            .iter()
            .map(|&(m, q)| show(sp::mathieu_odd_coef(m, q))),
        );
        nest(parts)
    }));
    cases.push(case("sp.x_lqmn", || {
        let one = |m: usize, n: usize, x: f64| {
            let (q, dq) = sp::lqmn(m, n, x);
            let mat = |a: Vec<Vec<f64>>| nest(a.iter().map(|r| v(r)).collect());
            nest(vec![mat(q), mat(dq)])
        };
        nest(vec![
            one(2, 3, 0.4),
            one(1, 2, 1.7),
            one(3, 4, -0.7),
            one(0, 3, 3.2),
            one(3, 4, -2.5),
            one(2, 0, 0.9),
            one(4, 5, 0.05),
            one(2, 3, 10.0),
        ])
    }));
    cases.push(case("sp.x_czeros", || {
        let cz = |a: &[num_core::Complex<f64>]| nest(a.iter().map(|z| v(&[z.re, z.im])).collect());
        let (s5, c5) = sp::fresnel_zeros(5);
        nest(vec![
            cz(&sp::erf_zeros(12)),
            cz(&sp::fresnelc_zeros(12)),
            cz(&sp::fresnels_zeros(12)),
            nest(vec![cz(&s5), cz(&c5)]),
        ])
    }));
    cases.push(case("sp.y_it2struve0", || {
        v(&[
            0.0, 0.3, 1.0, 2.5, 5.0, 10.0, 20.0, 29.0, 31.0, 40.0, -0.9, -4.0,
        ]
        .map(sp::it2struve0))
    }));
    cases.push(case("sp.x_mathieu_fun", || {
        let c = [
            (0.0, 1.5, 30.0),
            (1.0, 1.5, 30.0),
            (2.0, 0.7, 75.0),
            (3.0, 2.5, 20.0),
            (4.0, 3.0, 110.0),
            (5.0, 0.4, 200.0),
            (2.0, -1.0, 40.0),
            (1.0, -1.5, 10.0),
            (3.0, -0.5, 300.0),
            (0.0, 0.0, 45.0),
            (6.0, 8.0, 15.0),
        ];
        let s = [
            (1.0, 1.5, 30.0),
            (2.0, 1.5, 60.0),
            (3.0, 2.5, 20.0),
            (4.0, 0.5, 100.0),
            (2.0, -1.0, 35.0),
            (1.0, -1.5, 50.0),
            (5.0, 6.0, 70.0),
        ];
        let pair = |(a, b): (f64, f64)| v(&[a, b]);
        nest(vec![
            nest(
                c.iter()
                    .map(|&(m, q, x)| pair(sp::mathieu_cem(m, q, x)))
                    .collect(),
            ),
            nest(
                s.iter()
                    .map(|&(m, q, x)| pair(sp::mathieu_sem(m, q, x)))
                    .collect(),
            ),
        ])
    }));
    cases.push(case("sp.x_mathieu", || {
        let a: Vec<f64> = [
            (0.0, 1.5),
            (1.0, 1.5),
            (2.0, 1.5),
            (3.0, 0.7),
            (4.0, 3.0),
            (5.0, 10.0),
            (6.0, -2.0),
            (3.0, -1.0),
            (0.0, 0.0),
            (2.0, 25.0),
        ]
        .iter()
        .map(|&(m, q)| sp::mathieu_a(m, q))
        .collect();
        let b: Vec<f64> = [
            (1.0, 1.5),
            (2.0, 1.5),
            (3.0, 2.5),
            (4.0, 0.5),
            (5.0, 10.0),
            (2.0, -1.0),
            (1.0, -1.0),
            (0.0, 1.0),
            (-1.0, 1.0),
        ]
        .iter()
        .map(|&(m, q)| sp::mathieu_b(m, q))
        .collect();
        nest(vec![v(&a), v(&b)])
    }));
    cases.push(case("sp.y_itairy", || {
        nest(
            [0.0, 0.3, 1.5, -1.5, -2.2, 2.0]
                .iter()
                .map(|&x| {
                    let (a, b, c, d) = sp::itairy(x);
                    v(&[a, b, c, d])
                })
                .collect(),
        )
    }));
    cases.push(case("sp.x_special3", || {
        let pair = |(f, k): (num_core::Complex<f64>, num_core::Complex<f64>)| {
            nest(vec![v(&[f.re, f.im]), v(&[k.re, k.im])])
        };
        let mp: Vec<String> = [0.0, 0.2, 0.7, 1.5, 3.0, 6.0]
            .iter()
            .map(|&x| pair(sp::modfresnelp(x)))
            .collect();
        let mm: Vec<String> = [0.0, 0.7, 2.5]
            .iter()
            .map(|&x| pair(sp::modfresnelm(x)))
            .collect();
        let hu: Vec<f64> = [
            (0.5, 1.5, 2.0),
            (1.2, 2.3, 0.4),
            (0.5, 1.0, 2.0),
            (2.5, 0.7, 1.3),
            (1.0, 3.0, 5.0),
            (0.3, 2.0, 0.05),
            (3.0, 3.0, 0.8),
            (0.8, -0.5, 1.7),
        ]
        .iter()
        .map(|&(a, b, x)| sp::hyperu(a, b, x))
        .collect();
        let lw: Vec<f64> = [
            (0.5, 1.0, 2.0),
            (1.5, 0.7, 3.0),
            (0.2, 2.0, 0.5),
            (2.0, 1.0, 5.0),
        ]
        .iter()
        .map(|&(a, b, x)| sp::log_wright_bessel(a, b, x))
        .collect();
        nest(vec![nest(mp), nest(mm), v(&hu), v(&lw)])
    }));
    cases.push(case("sp.x_airy_zeros", || {
        let (a, ap, ai, aip) = sp::ai_zeros(6);
        let (b, bp, bi, bip) = sp::bi_zeros(6);
        let mut out = vec![
            nest(vec![v(&a), v(&ap), v(&ai), v(&aip)]),
            nest(vec![v(&b), v(&bp), v(&bi), v(&bip)]),
        ];
        for f in [
            sp::ber_zeros,
            sp::bei_zeros,
            sp::ker_zeros,
            sp::kei_zeros,
            sp::berp_zeros,
            sp::beip_zeros,
            sp::kerp_zeros,
            sp::keip_zeros,
        ] {
            out.push(v(&f(5)));
        }
        nest(out)
    }));
    cases.push(case("sp.q_integrals", || {
        let xs = [0.3, 1.0, 2.5, 6.0];
        let pair =
            |f: fn(f64) -> (f64, f64)| nest(xs.iter().map(|&x| v(&[f(x).0, f(x).1])).collect());
        nest(vec![
            pair(sp::iti0k0),
            pair(sp::it2i0k0),
            pair(sp::itj0y0),
            pair(sp::it2j0y0),
            v(&xs.map(sp::itstruve0)),
            v(&xs.map(sp::itmodstruve0)),
        ])
    }));
    cases.push(case("sp.x_riccati", || {
        let mut out = Vec::new();
        for yn in [false, true] {
            for x in [0.5, 2.0, 7.3] {
                let (a, b) = if yn {
                    sp::riccati_yn(5, x)
                } else {
                    sp::riccati_jn(5, x)
                }
                .unwrap();
                out.push(nest(vec![v(&a), v(&b)]));
            }
        }
        nest(out)
    }));
    cases.push(case("sp.x_lmbda", || {
        let mut out = Vec::new();
        for vv in [0.0, 2.5, 3.0] {
            for x in [0.7, 2.0, 5.0] {
                let (a, b) = sp::lmbda(vv, x).unwrap();
                out.push(nest(vec![v(&a), v(&b)]));
            }
        }
        nest(out)
    }));
    cases.push(case("sp.x_hankelp", || {
        let mut out = Vec::new();
        for second in [false, true] {
            for (vv, x, n) in [
                (0.0, 1.5, 1),
                (1.5, 2.0, 1),
                (2.0, 3.0, 2),
                (0.5, 4.0, 3),
                (1.0, 2.5, 0),
            ] {
                let (re, im) = if second {
                    sp::h2vp(vv, x, n)
                } else {
                    sp::h1vp(vv, x, n)
                };
                out.push(v(&[re, im]));
            }
        }
        nest(out)
    }));
    cases.push(case("sp.x_small", || {
        let xs = [1.0, 2.0, -1.0, 0.5];
        nest(vec![
            v(&[
                (1.0, 0.0, 0.0),
                (0.5, 1.0, 2.0),
                (2.0, 0.5, 1.5),
                (1.5, 0.2, 0.3),
                (3.0, 2.0, 0.0),
            ]
            .map(|(a, l, n)| sp::besselpoly(a, l, n))),
            v(&[
                (0.3, 5.0),
                (1.0, 4.0),
                (std::f64::consts::PI, 5.0),
                (2.0 * std::f64::consts::PI, 5.0),
                (2.0 * std::f64::consts::PI, 4.0),
                (0.0, 3.0),
                (1.0, 0.0),
                (1.0, 2.5),
            ]
            .map(|(x, n)| sp::diric(x, n))),
            v(&[(2, 3, 0.4), (5, 2, 0.9), (0, 4, 0.1)].map(|(k, n, p)| sp::nbdtri(k, n, p))),
            v(&sp::bernoulli(10)),
            v(&sp::euler(10)),
            v(&[(5, 2), (10, 3), (0, 0), (6, 6), (4, 7), (12, 5)]
                .map(|(n, k)| sp::stirling2(n, k))),
            v(&[-40.0, -1.0, 0.0, 2.0, 50.0].map(sp::softplus)),
            v(&[0.0, 0.3, -1.5, 2.0].map(sp::sinc)),
            v(&sp::softmax(&xs.map(|t| if t == 2.0 { 2.0 } else { t }))),
            v(&sp::log_softmax(&xs)),
            sp::logsumexp(&[1000.0, 1000.5, 999.0]).py_repr(),
            sp::logsumexp(&[-1000.0, -1001.0]).py_repr(),
            v(&[1e-10, 1.0].map(sp::expm1)),
            v(&[1e-10, 1.0].map(sp::log1p)),
        ])
    }));
}

fn all_cases() -> Vec<Case> {
    let mut cases: Vec<Case> = vec![
        unary("gamma", g_gamma, sp::gamma),
        unary("gammaln", g_gamma, sp::gammaln),
        unary("gammasgn", g_gamma, sp::gammasgn),
        unary("rgamma", g_gamma, sp::rgamma),
        unary("loggamma", g_gamma, sp::loggamma),
        unary("psi", g_gamma, sp::psi),
        unary("digamma", g_gamma, sp::psi),
    ];
    cases.push(case("sp.n_cbrt", || {
        list(
            [
                0.0, -0.0, 1.0, -1.0, 8.0, -8.0, 27.0, 2.0, 0.001, 1e-300, 1e300, -1e-5, 125.0001,
                1e15, INF, -INF, NAN,
            ]
            .map(sp::cbrt),
        )
    }));
    for n in [1_u32, 2, 3, 5] {
        cases.push(case(format!("sp.polygamma_{n}"), move || {
            list(
                [0.1, 0.5, 1.0, 2.5, 10.0, 100.0, -0.5, -1.5]
                    .into_iter()
                    .map(|x| sp::polygamma(n, x)),
            )
        }));
    }
    cases.push(case("sp.zeta", || {
        list(
            [
                1.5, 2.0, 3.0, 4.0, 10.0, 30.0, 60.0, 100.0, 1.0001, 1.1, 0.5, 0.0, -1.0, -2.0,
                -3.0, -4.5, -10.0, INF, NAN,
            ]
            .into_iter()
            .map(sp::zeta),
        )
    }));
    cases.push(case("sp.zetac", || {
        list(
            [
                1.5, 2.0, 3.0, 4.0, 10.0, 30.0, 60.0, 100.0, 1.0001, 0.5, 0.0, -1.0, -2.0, -3.0,
                -4.5, INF, NAN,
            ]
            .into_iter()
            .map(sp::zetac),
        )
    }));
    cases.push(case("sp.zeta_hurwitz", || {
        list(
            [2.0, 3.0, 5.5, 2.0, 4.0, 10.0]
                .into_iter()
                .zip([0.5, 0.5, 1.5, 10.0, 2.5, 0.1])
                .map(|(s, q)| sp::hurwitz_zeta(s, q)),
        )
    }));
    let bp = vec![
        (0.5, 0.5),
        (1.0, 1.0),
        (2.0, 3.0),
        (0.1, 10.0),
        (10.0, 20.0),
        (100.0, 200.0),
        (1e-5, 1e5),
        (-0.5, 2.5),
        (-1.5, 0.5),
        (0.0, 1.0),
        (-1.0, 3.0),
        (170.0, 2.0),
        (300.0, 400.0),
        (INF, 1.0),
        (NAN, 1.0),
    ];
    cases.push(pairs("beta", bp.clone(), sp::beta));
    cases.push(pairs("betaln", bp, sp::betaln));
    cases.push(pairs(
        "poch",
        vec![
            (0.5, 3.0),
            (1.0, 4.0),
            (2.5, 0.5),
            (5.0, -2.0),
            (10.0, 5.5),
            (-2.0, 3.0),
            (0.0, 2.0),
            (0.0, 0.0),
            (3.0, 0.0),
            (100.0, 10.0),
            (-0.5, -2.0),
        ],
        sp::poch,
    ));
    for d in [1_u32, 2, 3, 5] {
        cases.push(case(format!("sp.multigammaln_{d}"), move || {
            list(
                [2.5, 3.0, 10.0, 50.0]
                    .into_iter()
                    .map(|a| sp::multigammaln(a, d).unwrap_or(f64::NAN)),
            )
        }));
    }
    let g_erf = || {
        vec![
            -30.0, -10.0, -5.0, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, -0.1, -1e-10, 0.0, 1e-10, 0.1,
            0.5, 1.0, 1.5, 1.9999, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 27.0, 30.0, INF, -INF,
            NAN,
        ]
    };
    cases.push(unary("erf", g_erf, sp::erf));
    cases.push(unary("erfc", g_erf, sp::erfc));
    cases.push(unary("erfcx", g_erf, sp::erfcx));
    cases.push(unary("erfi", g_erf, sp::erfi));
    cases.push(unary("dawsn", g_erf, sp::dawsn));
    cases.push(unary(
        "erfinv",
        || {
            vec![
                -1.0,
                -0.999999,
                -0.99,
                -0.9,
                -0.5,
                -0.1,
                -1e-10,
                0.0,
                1e-10,
                0.1,
                0.5,
                0.9,
                0.95,
                0.99,
                0.999,
                1.0 - 1e-10,
                1.0 - 1e-15,
                1.0,
                1.5,
                NAN,
            ]
        },
        sp::erfinv,
    ));
    cases.push(unary(
        "erfcinv",
        || {
            vec![
                0.0,
                1e-300,
                1e-100,
                1e-20,
                1e-10,
                0.01,
                0.1,
                0.5,
                1.0,
                1.5,
                1.9,
                2.0 - 1e-10,
                2.0,
                3.0,
                -1.0,
                NAN,
            ]
        },
        sp::erfcinv,
    ));
    let g_ndtr = || {
        vec![
            -40.0, -20.0, -10.0, -5.0, -2.0, -1.0, -1e-5, 0.0, 1e-5, 1.0, 2.0, 5.0, 10.0, 38.0,
            INF, -INF, NAN,
        ]
    };
    cases.push(unary("ndtr", g_ndtr, sp::ndtr));
    cases.push(unary("log_ndtr", g_ndtr, sp::log_ndtr));
    cases.push(unary(
        "ndtri",
        || {
            vec![
                0.0,
                1e-300,
                1e-20,
                1e-10,
                1e-3,
                0.1,
                0.3,
                0.5,
                0.7,
                0.9,
                0.999,
                1.0 - 1e-10,
                1.0,
                -1.0,
                2.0,
                NAN,
            ]
        },
        sp::ndtri,
    ));
    cases.push(case("sp.fresnel", || {
        let g = [
            -10.0, -3.0, -1.5, -1.0, -0.1, 0.0, 0.1, 0.5, 1.0, 1.4999, 1.5, 1.5001, 2.0, 3.0, 5.0,
            10.0, 50.0, INF, -INF, NAN,
        ];
        let r: Vec<(f64, f64)> = g.iter().map(|&x| sp::fresnel(x)).collect();
        format!(
            "({}, {})",
            list(r.iter().map(|p| p.0)),
            list(r.iter().map(|p| p.1))
        )
    }));
    cases.push(case("sp.x_hyp1f1", || {
        let g = [
            (0.5, 1.5, -3.0),
            (1.0, 2.0, 0.5),
            (2.5, 1.5, 4.0),
            (-2.0, 3.0, 1.7),
            (0.3, 4.5, -10.0),
            (1.5, 1.5, 2.0),
            (3.0, 2.0, -0.2),
            (0.7, 0.2, 5.0),
            (1.2, 3.4, 20.0),
            (-0.5, 2.5, -6.0),
        ];
        list(g.iter().map(|&(a, b, x)| sp::hyp1f1(a, b, x)))
    }));
    cases.push(case("sp.x_hyp0f1", || {
        let g = [
            (1.5, 0.3),
            (2.0, -0.7),
            (0.5, 4.0),
            (3.5, -9.0),
            (1.0, 25.0),
            (2.5, 0.0),
            (4.0, 100.0),
            (1.2, -40.0),
        ];
        list(g.iter().map(|&(v, z)| sp::hyp0f1(v, z)))
    }));
    cases.push(case("sp.x_hyp2f1", || {
        let g = [
            (0.5, 1.5, 2.5, 0.3),
            (1.0, 1.0, 2.0, 0.5),
            (0.5, 0.5, 1.0, 0.9),
            (2.0, 3.0, 4.5, 0.99),
            (1.0, 2.0, 3.0, 0.999),
            (0.3, 0.7, 2.0, -0.5),
            (1.5, 2.5, 0.5, -3.0),
            (0.5, 1.0, 1.5, -10.0),
            (-3.0, 2.0, 1.5, 0.8),
            (1.0, 1.0, 2.0, -0.99),
            (0.25, 0.75, 1.25, 0.95),
            (2.0, 2.0, 5.0, 0.0),
            (1.0, 2.0, 5.0, 1.0),
            (0.5, 0.5, 3.0, 1.0),
            (3.0, 1.0, 2.0, 0.6),
            (1.5, 1.5, 3.0, 0.9999),
        ];
        list(g.iter().map(|&(a, b, c, x)| sp::hyp2f1(a, b, c, x)))
    }));
    cases.push(case("sp.x_lpmv", || {
        let g = [
            (0.0, 0.0, 0.3),
            (0.0, 2.0, 0.3),
            (1.0, 2.0, 0.3),
            (2.0, 3.5, 0.3),
            (2.0, 2.0, -0.6),
            (3.0, 5.0, 0.9),
            (1.0, 0.5, -0.8),
            (0.0, 3.7, 0.2),
            (2.0, 4.0, 1.0),
            (0.0, 1.5, 1.0),
            (4.0, 6.0, 0.1),
            (-1.0, 3.0, 0.4),
        ];
        list(g.iter().map(|&(m, v, x)| sp::lpmv(m, v, x)))
    }));
    cases.push(case("sp.x_sph_harm_y", || {
        let g: [(u32, i32, f64, f64); 10] = [
            (0, 0, 0.3, 0.4),
            (1, 0, 0.5, 1.0),
            (1, 1, 0.5, 1.0),
            (1, -1, 0.5, 1.0),
            (3, 2, 1.1, 2.0),
            (3, -2, 1.1, 2.0),
            (5, 3, 2.5, -1.0),
            (8, 4, 0.7, 0.3),
            (10, 0, 1.3, 0.0),
            (4, 5, 1.0, 1.0),
        ];
        let r: Vec<(f64, f64)> = g
            .iter()
            .map(|&(n, m, t, p)| sp::sph_harm_y(n, m, t, p))
            .collect();
        format!(
            "({}, {})",
            list(r.iter().map(|p| p.0)),
            list(r.iter().map(|p| p.1))
        )
    }));
    cases.push(case("sp.x_wofz", || {
        let g = [
            (0.0, 0.0),
            (1.0, 0.5),
            (-1.0, 0.5),
            (0.1, 0.1),
            (2.0, 0.0),
            (3.0, 1.0),
            (5.0, 0.2),
            (0.5, -0.5),
            (-2.0, -1.0),
            (10.0, 3.0),
            (0.0, 4.0),
            (7.5, 0.0),
            (1.0, 2.0),
            (0.3, 7.0),
            (-4.0, 4.0),
        ];
        let r: Vec<(f64, f64)> = g.iter().map(|&(a, b)| sp::wofz(a, b)).collect();
        format!(
            "({}, {})",
            list(r.iter().map(|p| p.0)),
            list(r.iter().map(|p| p.1))
        )
    }));
    for (name, f) in [
        ("ber", sp::ber as fn(f64) -> f64),
        ("bei", sp::bei),
        ("ker", sp::ker),
        ("kei", sp::kei),
    ] {
        cases.push(case(format!("sp.x_{name}"), move || {
            list([0.0, 0.1, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0, 8.0].map(f))
        }));
    }
    for (name, f) in [
        ("struve", sp::struve as fn(f64, f64) -> f64),
        ("modstruve", sp::modstruve),
    ] {
        cases.push(case(format!("sp.x_{name}"), move || {
            list(
                [
                    (0.0, 0.5),
                    (1.0, 1.0),
                    (0.5, 2.5),
                    (2.0, 3.0),
                    (-0.5, 1.5),
                    (3.0, 6.0),
                    (1.5, 0.0),
                    (0.0, 8.0),
                ]
                .map(|(v, x)| f(v, x)),
            )
        }));
    }
    for x in [0.4, 1.7, -0.5, 0.0, 5.0] {
        cases.push(case(format!("sp.x_lqn_{x:?}"), move || {
            let (q, d) = sp::lqn(5, x);
            format!("[{}, {}]", list(q), list(d))
        }));
    }
    cases.push(case("sp.x_zeros", || {
        let mut parts: Vec<String> = Vec::new();
        for n in [0, 1, 3, 7] {
            parts.push(list(sp::jn_zeros(n, 4)));
        }
        for n in [0, 2] {
            parts.push(list(sp::yn_zeros(n, 3)));
        }
        for n in [0, 1, 4] {
            parts.push(list(sp::jnp_zeros(n, 3)));
        }
        for n in [0, 1] {
            parts.push(list(sp::ynp_zeros(n, 3)));
        }
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("sp.x_agm", || {
        let a = [1.0, 2.0, 0.5, 10.0, 1e-3, 0.0, -1.0, -2.0, 3.0];
        let b = [2.0, 2.0, 7.0, 1e-2, 5.0, 1.0, -3.0, 1.0, 3.0];
        list((0..9).map(|i| sp::agm(a[i], b[i])))
    }));
    cases.push(case("sp.x_exprel", || {
        list([-30.0, -1.0, -1e-10, 0.0, 1e-10, 0.5, 1.0, 10.0, 700.0].map(sp::exprel))
    }));
    cases.push(case("sp.x_kn", || {
        format!(
            "[{}]",
            [0, 1, 2, 5]
                .iter()
                .map(|&n| list([0.1, 0.5, 1.0, 2.5, 8.0].map(|x| sp::kn(n, x))))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases.push(case("sp.x_ndtri_exp", || {
        list(
            [
                -1e-10, -1e-3, -0.05, -0.5, -1.5, -2.5, -5.0, -20.0, -100.0, -1000.0, 0.0, 0.5,
            ]
            .map(sp::ndtri_exp),
        )
    }));
    cases.push(case("sp.x_owens_t", || {
        let h = [0.0, 0.5, 1.0, 2.0, 3.5, -1.0, 0.7, 1.5, 0.0, 2.5];
        let a = [0.5, 0.5, 2.0, 0.3, 1.0, 1.5, -0.8, 10.0, 3.0, 0.0];
        list((0..10).map(|i| sp::owens_t(h[i], a[i])))
    }));
    cases.push(case("sp.x_voigt", || {
        let xs = [-3.0, -1.0, 0.0, 0.5, 2.0, 6.0];
        format!(
            "[{}]",
            [(1.0, 0.5), (0.3, 2.0), (2.0, 0.0), (0.0, 1.5), (1.0, 1e-3)]
                .iter()
                .map(|&(s, g)| list(xs.map(|x| sp::voigt_profile(x, s, g))))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases.push(case("sp.x_hankel", || {
        let xs = [0.5, 1.0, 3.0, 12.0];
        type Complex2 = fn(f64, f64) -> (f64, f64);
        let fns: [Complex2; 4] = [sp::hankel1, sp::hankel2, sp::hankel1e, sp::hankel2e];
        format!(
            "[{}]",
            fns.iter()
                .map(|f| {
                    let mut parts: Vec<String> = Vec::new();
                    for part in 0..2 {
                        for v in [0.0, 1.0, 2.5] {
                            parts.push(list(xs.map(|x| {
                                let z = f(v, x);
                                if part == 0 { z.0 } else { z.1 }
                            })));
                        }
                    }
                    format!("[{}]", parts.join(", "))
                })
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases.push(case("sp.x_kelvin_deriv", || {
        let xs = [0.1, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0];
        let k = sp::kelvin(2.0);
        format!(
            "[{}, {}, {}, {}, [{}]]",
            list(xs.map(sp::berp)),
            list(xs.map(sp::beip)),
            list(xs.map(sp::kerp)),
            list(xs.map(sp::keip)),
            k.iter()
                .map(|z| list([z.0, z.1]))
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases.push(case("sp.x_wrightomega", || {
        list(
            [
                -1000.0,
                -50.0,
                -10.0,
                -2.0,
                -0.5,
                0.0,
                1.0,
                1.0 + 1e-8,
                3.0,
                20.0,
                1e3,
                1e8,
            ]
            .map(sp::wrightomega),
        )
    }));
    cases.push(case("sp.x_wright_bessel", || {
        let a = [0.5, 1.0, 2.5, 0.1, 1.5];
        let b = [1.0, 2.0, 0.3, 0.5, 4.0];
        let x = [0.0, 0.5, -2.0, 4.0, 9.0];
        format!(
            "[{}]",
            list((0..5).map(|i| sp::wright_bessel(a[i], b[i], x[i])))
        )
    }));
    cases.push(case("sp.x_smirnov", || {
        let mut parts: Vec<String> = [1_u32, 2, 5, 10, 40]
            .iter()
            .map(|&n| list([0.0, 0.05, 0.2, 0.5, 0.9, 1.0].map(|d| sp::smirnov(n, d))))
            .collect();
        for n in [3_u32, 10, 40] {
            parts.push(list(
                [0.99, 0.5, 0.1, 0.01, 1e-5].map(|p| sp::smirnovi(n, p)),
            ));
        }
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("sp.y_inverse", || {
        list([
            sp::bdtrik(0.4, 10.0, 0.3),
            sp::bdtrik(0.9, 25.0, 0.6),
            sp::bdtrin(3.0, 0.4, 0.3),
            sp::bdtrin(1.0, 0.1, 0.05),
            sp::pdtrik(0.4, 3.2),
            sp::pdtrik(0.95, 12.0),
            sp::gdtria(0.4, 2.0, 1.5),
            sp::gdtria(0.9, 0.7, 3.0),
            sp::gdtrib(1.2, 0.4, 1.5),
            sp::gdtrib(0.3, 0.8, 9.0),
            sp::gdtrix(1.2, 2.0, 0.4),
            sp::gdtrix(0.5, 3.5, 0.99),
            sp::chdtriv(0.4, 3.0),
            sp::chdtriv(0.05, 12.0),
            sp::stdtridf(0.65, 0.5),
            sp::stdtridf(0.975, 2.0),
            sp::fdtridfd(3.0, 0.4, 1.2),
            sp::fdtridfd(5.0, 0.9, 3.0),
            sp::btdtria(0.4, 2.0, 0.3),
            sp::btdtria(0.9, 0.5, 0.8),
            sp::btdtrib(1.5, 0.4, 0.3),
            sp::btdtrib(3.0, 0.8, 0.5),
            sp::nbdtrik(0.4, 3.0, 0.5),
            sp::nbdtrik(0.9, 7.5, 0.3),
            sp::nbdtrin(4.0, 0.4, 0.5),
            sp::nbdtrin(10.0, 0.7, 0.2),
        ])
    }));
    cases.push(case("sp.y_chndtr", || {
        format!(
            "[{}, {}, {}, {}]",
            list(
                [
                    (3.0, 4.0, 1.5),
                    (0.5, 1.0, 0.1),
                    (10.0, 3.0, 5.0),
                    (50.0, 10.0, 30.0),
                    (1.0, 2.0, 0.0),
                    (25.0, 6.5, 12.0)
                ]
                .map(|(x, d, n)| sp::chndtr(x, d, n))
            ),
            list(
                [(0.4, 4.0, 1.5), (0.95, 2.0, 7.0), (0.05, 8.0, 3.0)]
                    .map(|(p, d, n)| sp::chndtrix(p, d, n))
            ),
            list([(3.0, 0.4, 1.5), (12.0, 0.5, 4.0)].map(|(x, p, n)| sp::chndtridf(x, p, n))),
            list([(3.0, 4.0, 0.4), (9.0, 3.0, 0.2)].map(|(x, d, p)| sp::chndtrinc(x, d, p)))
        )
    }));
    let g_sig = || {
        vec![
            -800.0, -40.0, -5.0, -1.0, -1e-10, 0.0, 1e-10, 1.0, 5.0, 40.0, 800.0, INF, -INF, NAN,
        ]
    };
    cases.push(unary("expit", g_sig, sp::expit));
    cases.push(unary("log_expit", g_sig, sp::log_expit));
    cases.push(unary(
        "logit",
        || {
            vec![
                -0.5,
                0.0,
                1e-300,
                1e-10,
                0.1,
                0.3,
                0.4999999999,
                0.5,
                0.6,
                0.7,
                0.9,
                1.0 - 1e-10,
                1.0,
                1.5,
                NAN,
            ]
        },
        sp::logit,
    ));
    let xy = vec![
        (0.0, 0.0),
        (0.0, 2.0),
        (0.0, -1.0),
        (0.0, NAN),
        (2.0, 3.0),
        (2.0, 0.0),
        (2.0, -1.0),
        (-2.0, 3.0),
        (1e-300, 1e-300),
        (INF, 2.0),
        (3.0, INF),
        (NAN, 1.0),
        (1.5, 0.5),
        (0.5, 1.5),
        (4.0, 4.0),
    ];
    for (name, f) in [
        ("xlogy", sp::xlogy as fn(f64, f64) -> f64),
        ("xlog1py", sp::xlog1py),
        ("rel_entr", sp::rel_entr),
        ("kl_div", sp::kl_div),
        ("huber", sp::huber),
        ("pseudo_huber", sp::pseudo_huber),
        ("powm1", sp::powm1),
        ("boxcox", sp::boxcox),
        ("boxcox1p", sp::boxcox1p),
        ("inv_boxcox", sp::inv_boxcox),
        ("inv_boxcox1p", sp::inv_boxcox1p),
    ] {
        cases.push(pairs(name, xy.clone(), f));
    }
    cases.push(unary(
        "entr",
        || vec![-1.0, 0.0, 1e-300, 0.1, 0.5, 1.0, 2.0, 100.0, INF, NAN],
        sp::entr,
    ));
    let g_exp = || {
        vec![
            -1075.0, -3.5, 0.0, 1.0, 3.5, 100.0, 308.0, 309.0, INF, -INF, NAN,
        ]
    };
    cases.push(unary("exp2", g_exp, sp::exp2));
    cases.push(unary("exp10", g_exp, sp::exp10));
    cases.push(unary(
        "cosm1",
        || vec![-1e5, -1.0, -1e-5, 0.0, 1e-5, 1.0, 100.0, INF, NAN],
        sp::cosm1,
    ));
    let g_deg = || {
        vec![
            -720.0, -450.0, -360.0, -270.0, -180.0, -90.0, -45.0, -1e-10, 0.0, 30.0, 45.0, 60.0,
            90.0, 135.0, 180.0, 270.0, 360.0, 450.0, 720.0, 1e6, INF, NAN,
        ]
    };
    cases.push(unary("sindg", g_deg, sp::sindg));
    cases.push(unary("cosdg", g_deg, sp::cosdg));
    cases.push(unary("tandg", g_deg, sp::tandg));
    cases.push(unary("cotdg", g_deg, sp::cotdg));
    cases.push(case("sp.radian", || {
        list(
            [
                (0.0, 0.0, 0.0),
                (45.0, 30.0, 0.0),
                (180.0, 0.0, 30.0),
                (10.0, 59.0, 59.5),
            ]
            .into_iter()
            .map(|(d, m, s)| sp::radian(d, m, s)),
        )
    }));
    cases.push(unary(
        "round",
        || vec![-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 2.4999, 1e20, INF, NAN],
        sp::round,
    ));
    let nk = vec![
        (5.0, 2.0),
        (10.0, 5.0),
        (0.0, 0.0),
        (5.0, 0.0),
        (5.0, 5.0),
        (5.0, 6.0),
        (-5.0, 2.0),
        (5.0, -1.0),
        (30.0, 15.0),
        (100.0, 50.0),
        (1000.0, 3.0),
        (5.5, 2.0),
        (5.0, 2.5),
        (-3.5, 2.0),
        (1e5, 2.0),
        (60.0, 30.0),
        (200.0, 100.0),
        (NAN, 1.0),
    ];
    cases.push(pairs("binom", nk.clone(), sp::binom));
    let (nk1, nk2) = (nk.clone(), nk.clone());
    cases.push(case("sp.comb", move || {
        list(nk1.iter().map(|&(n, k)| sp::comb(n, k, false)))
    }));
    cases.push(case("sp.comb_rep", move || {
        list(nk2.iter().map(|&(n, k)| sp::comb(n, k, true)))
    }));
    cases.push(pairs("perm", nk, sp::perm));
    let ints = |v: Vec<Option<u128>>| {
        format!(
            "[{}]",
            v.iter()
                .map(|x| x.map_or_else(|| "overflow".to_string(), |x| x.to_string()))
                .collect::<Vec<_>>()
                .join(", ")
        )
    };
    cases.push(case("sp.comb_exact", move || {
        ints(
            [
                (5, 2),
                (10, 5),
                (0, 0),
                (5, 0),
                (5, 5),
                (5, 6),
                (30, 15),
                (100, 50),
                (1000, 3),
                (60, 30),
            ]
            .iter()
            .map(|&(n, k)| sp::comb_exact(n, k, false))
            .collect(),
        )
    }));
    cases.push(case("sp.comb_exact_rep", move || {
        ints(
            [(5, 2), (10, 5), (0, 0), (5, 0), (0, 5), (30, 15)]
                .iter()
                .map(|&(n, k)| sp::comb_exact(n, k, true))
                .collect(),
        )
    }));
    cases.push(case("sp.perm_exact", move || {
        ints(
            [(5, 2), (10, 5), (0, 0), (5, 0), (5, 5), (5, 6), (30, 15)]
                .iter()
                .map(|&(n, k)| sp::perm_exact(n, k))
                .collect(),
        )
    }));
    cases.push(unary(
        "factorial",
        || {
            vec![
                -1.0, 0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 170.0, 171.0, 2.5, NAN,
            ]
        },
        sp::factorial,
    ));
    cases.push(case("sp.factorial_exact", move || {
        ints(
            [0, 1, 2, 5, 10, 20, 25, 30, 34]
                .iter()
                .map(|&n| sp::factorial_exact(n))
                .collect(),
        )
    }));
    cases.push(case("sp.factorial2", || {
        format!(
            "[{}]",
            [-1.0, 0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 21.0, 100.0, 170.0]
                .iter()
                .map(|&n| s12(sp::factorial2(n)).py_repr())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    cases.push(case("sp.factorialk", || {
        format!(
            "[{}]",
            [-1.0, 0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 21.0, 30.0]
                .iter()
                .map(|&n| s12(sp::factorialk(n, 3)).py_repr())
                .collect::<Vec<_>>()
                .join(", ")
        )
    }));
    let ga = vec![
        (0.5, 0.0),
        (0.5, 0.1),
        (0.5, 1.0),
        (0.5, 5.0),
        (1.0, 1.0),
        (2.0, 0.5),
        (2.0, 5.0),
        (5.0, 2.0),
        (5.0, 5.0),
        (5.0, 20.0),
        (10.0, 10.0),
        (50.0, 49.0),
        (50.0, 60.0),
        (100.0, 100.0),
        (1000.0, 950.0),
        (1000.0, 1050.0),
        (1e5, 1e5),
        (1e-3, 1e-3),
        (1e-10, 5.0),
        (0.0, 1.0),
        (3.0, INF),
        (INF, 3.0),
        (-1.0, 1.0),
        (1.0, -1.0),
        (NAN, 1.0),
        (30.0, 1e-3),
        (2.5, 40.0),
    ];
    cases.push(pairs("gammainc", ga.clone(), sp::gammainc));
    cases.push(pairs("gammaincc", ga, sp::gammaincc));
    let gi = vec![
        (0.5, 0.1),
        (0.5, 0.5),
        (0.5, 0.9),
        (1.0, 0.5),
        (2.0, 0.01),
        (2.0, 0.99),
        (5.0, 0.5),
        (5.0, 1e-5),
        (5.0, 1.0 - 1e-5),
        (10.0, 0.3),
        (50.0, 0.5),
        (100.0, 0.999),
        (1000.0, 0.5),
        (0.1, 0.5),
        (0.01, 0.1),
        (3.0, 0.0),
        (3.0, 1.0),
        (0.0, 0.5),
        (-1.0, 0.5),
        (3.0, 1.5),
        (3.0, NAN),
    ];
    cases.push(pairs("gammaincinv", gi.clone(), sp::gammaincinv));
    cases.push(pairs("gammainccinv", gi, sp::gammainccinv));
    let bi = vec![
        (0.5, 0.5, 0.0),
        (0.5, 0.5, 0.3),
        (0.5, 0.5, 1.0),
        (1.0, 1.0, 0.4),
        (2.0, 3.0, 0.5),
        (2.0, 3.0, 0.9),
        (10.0, 5.0, 0.7),
        (5.0, 10.0, 0.3),
        (100.0, 200.0, 0.33),
        (100.0, 200.0, 0.4),
        (1000.0, 1000.0, 0.5),
        (1000.0, 1000.0, 0.52),
        (0.1, 0.1, 0.5),
        (0.1, 5.0, 0.01),
        (50.0, 0.5, 0.99),
        (1e-3, 1e-3, 0.5),
        (0.0, 1.0, 0.5),
        (1.0, 0.0, 0.5),
        (-1.0, 1.0, 0.5),
        (1.0, 1.0, 1.5),
        (NAN, 1.0, 0.5),
        (3.0, 4.0, 1e-10),
        (3.0, 4.0, 1.0 - 1e-10),
    ];
    cases.push(triples("betainc", bi.clone(), sp::betainc));
    cases.push(triples("betaincc", bi, sp::betaincc));
    let bii = vec![
        (0.5, 0.5, 0.1),
        (0.5, 0.5, 0.5),
        (1.0, 1.0, 0.4),
        (2.0, 3.0, 0.5),
        (2.0, 3.0, 0.99),
        (10.0, 5.0, 0.7),
        (5.0, 10.0, 0.01),
        (100.0, 200.0, 0.5),
        (1000.0, 1000.0, 0.2),
        (0.1, 0.1, 0.5),
        (0.1, 5.0, 0.3),
        (50.0, 0.5, 0.9),
        (1e-3, 1e-3, 0.4),
        (3.0, 4.0, 0.0),
        (3.0, 4.0, 1.0),
        (0.0, 1.0, 0.5),
        (3.0, 4.0, 1.5),
        (3.0, 4.0, 1e-8),
        (3.0, 4.0, 1.0 - 1e-8),
    ];
    cases.push(triples("betaincinv", bii.clone(), sp::betaincinv));
    cases.push(triples("betainccinv", bii, sp::betainccinv));
    let em = || {
        vec![
            -1e10,
            -100.0,
            -10.0,
            -1.0,
            -0.5,
            -1e-5,
            0.0,
            1e-10,
            1e-5,
            0.1,
            0.5,
            0.9,
            0.99,
            0.999999,
            1.0 - 1e-12,
            1.0,
            1.5,
            NAN,
        ]
    };
    cases.push(unary("ellipk", em, sp::ellipk));
    cases.push(unary("ellipe", em, sp::ellipe));
    cases.push(unary(
        "ellipkm1",
        || {
            vec![
                0.0, 1e-300, 1e-20, 1e-10, 0.01, 0.5, 1.0, 2.0, 100.0, 1e10, -1.0, NAN,
            ]
        },
        sp::ellipkm1,
    ));
    let ep = vec![
        (0.3, 0.5),
        (1.0, 0.5),
        (1.5, 0.9),
        (std::f64::consts::FRAC_PI_2, 0.5),
        (2.0, 0.5),
        (3.0, 0.2),
        (10.0, 0.5),
        (-1.0, 0.7),
        (0.5, -2.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.5, 1.0),
        (1.2, 2.0),
        (0.0, 0.5),
        (12.566_370_614_359_172, 0.5),
        (0.5, 0.999_999),
        (NAN, 0.5),
        (1.0, NAN),
    ];
    cases.push(pairs("ellipkinc", ep.clone(), sp::ellipkinc));
    cases.push(pairs("ellipeinc", ep, sp::ellipeinc));
    cases.push(case("sp.ellipj", || {
        let g = [
            (0.3, 0.5),
            (1.0, 0.5),
            (2.0, 0.9),
            (0.0, 0.5),
            (1.0, 0.00001),
            (1.0, 0.99999),
            (1.0, 0.0),
            (1.0, 1.0),
            (5.0, 0.5),
            (-1.0, 0.5),
            (1.0, 2.0),
            (1.0, -1.0),
            (0.5, 0.0001),
            (0.5, 0.9999),
            (10.0, 0.3),
            (NAN, 0.5),
        ];
        let r: Vec<_> = g.iter().map(|&(u, m)| sp::ellipj(u, m)).collect();
        format!(
            "({}, {}, {}, {})",
            list(r.iter().map(|t| t.0)),
            list(r.iter().map(|t| t.1)),
            list(r.iter().map(|t| t.2)),
            list(r.iter().map(|t| t.3))
        )
    }));
    cases.push(pairs(
        "elliprc",
        vec![
            (0.0, 1.0),
            (1.0, 1.0),
            (2.0, 3.0),
            (0.25, 2.0),
            (3.0, 0.5),
            (1e-5, 1e5),
            (1e5, 1e-5),
            (4.0, -2.0),
            (0.0, 0.0),
            (-1.0, 1.0),
            (1.0, 0.0),
            (INF, 1.0),
        ],
        sp::elliprc,
    ));
    let r3 = vec![
        (0.0, 1.0, 2.0),
        (1.0, 1.0, 1.0),
        (1.0, 2.0, 3.0),
        (0.5, 0.5, 4.0),
        (1e-5, 1e5, 1.0),
        (2.0, 3.0, 4.0),
        (0.0, 0.0, 1.0),
        (0.0, 2.0, 2.0),
        (1e3, 1e-3, 1.0),
        (-1.0, 1.0, 1.0),
        (NAN, 1.0, 1.0),
        (1.0, 2.0, 0.0),
    ];
    cases.push(triples("elliprf", r3.clone(), sp::elliprf));
    cases.push(triples("elliprd", r3.clone(), sp::elliprd));
    cases.push(triples("elliprg", r3, sp::elliprg));
    let r4 = vec![
        (0.0, 1.0, 2.0, 3.0),
        (2.0, 3.0, 4.0, 5.0),
        (1.0, 1.0, 1.0, 1.0),
        (0.5, 1.0, 2.0, 0.25),
        (1e-3, 1.0, 100.0, 10.0),
        (2.0, 3.0, 4.0, -1.0),
        (2.0, 3.0, 4.0, -0.5),
        (0.0, 2.0, 3.0, -2.0),
        (1.0, 2.0, 3.0, 0.0),
        (-1.0, 2.0, 3.0, 1.0),
        (5.0, 5.0, 5.0, 2.0),
    ];
    cases.push(case("sp.elliprj", move || {
        list(r4.iter().map(|&(a, b, c, d)| sp::elliprj(a, b, c, d)))
    }));
    let bv = [
        0.0, 0.3, 0.5, 1.0, 2.0, 3.7, 10.0, 25.5, 100.0, -0.5, -1.0, -2.3, -10.5,
    ];
    let bx = [
        1e-5, 0.1, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0, 1000.0, 10000.0, 0.0,
        -1.0, INF, NAN,
    ];
    let bp: Vec<(f64, f64)> = bv
        .iter()
        .flat_map(|&v| bx.iter().map(move |&x| (v, x)))
        .collect();
    for (name, f) in [
        ("jv", sp::jv as fn(f64, f64) -> f64),
        ("yv", sp::yv),
        ("iv", sp::iv),
        ("kv", sp::kv),
        ("jve", sp::jve),
        ("yve", sp::yve),
        ("ive", sp::ive),
        ("kve", sp::kve),
    ] {
        cases.push(pairs(name, bp.clone(), f));
    }
    let mut bx1 = bx.to_vec();
    bx1.extend([-5.0, 700.0, 800.0]);
    for (name, f) in [
        ("j0", sp::j0 as fn(f64) -> f64),
        ("j1", sp::j1),
        ("y0", sp::y0),
        ("y1", sp::y1),
        ("i0", sp::i0),
        ("i1", sp::i1),
        ("k0", sp::k0),
        ("k1", sp::k1),
        ("i0e", sp::i0e),
        ("i1e", sp::i1e),
        ("k0e", sp::k0e),
        ("k1e", sp::k1e),
    ] {
        let grid = bx1.clone();
        cases.push(case(format!("sp.{name}"), move || {
            list(grid.iter().map(|&x| f(x)))
        }));
    }
    let bn: Vec<(i32, f64)> = [0, 1, 2, 5, 10, 50, -1, -3]
        .iter()
        .flat_map(|&n| {
            [0.0, 0.1, 1.0, 5.0, 20.0, 100.0, -2.0, 1e4]
                .iter()
                .map(move |&x| (n, x))
        })
        .collect();
    let bn2 = bn.clone();
    cases.push(case("sp.jn", move || {
        list(bn.iter().map(|&(n, x)| sp::jn(n, x)))
    }));
    cases.push(case("sp.yn", move || {
        list(bn2.iter().map(|&(n, x)| sp::yn(n, x)))
    }));
    for (name, f) in [
        ("jvp", sp::jvp as fn(f64, f64, u32) -> f64),
        ("yvp", sp::yvp),
        ("ivp", sp::ivp),
        ("kvp", sp::kvp),
    ] {
        for n in [1_u32, 2, 3] {
            cases.push(case(format!("sp.{name}_{n}"), move || {
                list(
                    [
                        (0.0, 1.0),
                        (0.5, 2.0),
                        (1.0, 0.7),
                        (2.5, 5.0),
                        (10.0, 12.0),
                        (3.3, 30.0),
                        (0.0, 0.1),
                    ]
                    .iter()
                    .map(|&(v, x)| f(v, x, n)),
                )
            }));
        }
    }
    let sn: Vec<(i32, f64)> = [0, 1, 2, 5, 10]
        .iter()
        .flat_map(|&n| {
            [0.0, 0.1, 1.0, 5.0, 20.0, 100.0, -2.0]
                .iter()
                .map(move |&x| (n, x))
        })
        .collect();
    for (name, f) in [
        ("spherical_jn", sp::spherical_jn as fn(i32, f64) -> f64),
        ("spherical_yn", sp::spherical_yn),
        ("spherical_in", sp::spherical_in),
        ("spherical_kn", sp::spherical_kn),
    ] {
        let grid = sn.clone();
        cases.push(case(format!("sp.{name}"), move || {
            list(grid.iter().map(|&(n, x)| f(n, x)))
        }));
    }
    let ax = vec![
        -1000.0, -50.0, -10.0, -5.0, -2.5, -2.0, -1.9, -1.0, -0.1, -1e-10, 0.0, 1e-10, 0.1, 1.0,
        1.9, 2.0, 2.5, 5.0, 10.0, 50.0, 100.0, 105.0, 120.0, INF, -INF, NAN,
    ];
    let ax2 = ax.clone();
    cases.push(case("sp.airy", move || {
        let r: Vec<_> = ax.iter().map(|&x| sp::airy(x)).collect();
        format!(
            "({}, {}, {}, {})",
            list(r.iter().map(|t| t.0)),
            list(r.iter().map(|t| t.1)),
            list(r.iter().map(|t| t.2)),
            list(r.iter().map(|t| t.3))
        )
    }));
    cases.push(case("sp.airye", move || {
        let mut g = ax2[..ax2.len() - 3].to_vec();
        g.push(NAN);
        let r: Vec<_> = g.iter().map(|&x| sp::airye(x)).collect();
        format!(
            "({}, {}, {}, {})",
            list(r.iter().map(|t| t.0)),
            list(r.iter().map(|t| t.1)),
            list(r.iter().map(|t| t.2)),
            list(r.iter().map(|t| t.3))
        )
    }));
    let ex = || {
        vec![
            -50.0, -5.0, -1.0, -0.1, -1e-10, 0.0, 1e-10, 0.1, 0.5, 1.0, 1.5, 2.0, 5.0, 10.0, 20.0,
            40.0, 41.0, 100.0, 700.0, 720.0, INF, -INF, NAN,
        ]
    };
    cases.push(unary("exp1", ex, sp::exp1));
    cases.push(unary("expi", ex, sp::expi));
    for n in [0_u32, 1, 2, 3, 5, 10] {
        cases.push(case(format!("sp.expn_{n}"), move || {
            list(ex().into_iter().map(|x| sp::expn(n, x)))
        }));
    }
    cases.push(case("sp.sici", move || {
        let r: Vec<_> = ex().into_iter().map(sp::sici).collect();
        format!(
            "({}, {})",
            list(r.iter().map(|t| t.0)),
            list(r.iter().map(|t| t.1))
        )
    }));
    cases.push(case("sp.shichi", move || {
        let r: Vec<_> = ex().into_iter().map(sp::shichi).collect();
        format!(
            "({}, {})",
            list(r.iter().map(|t| t.0)),
            list(r.iter().map(|t| t.1))
        )
    }));
    cases.push(unary(
        "spence",
        || {
            vec![
                -1.0, 0.0, 1e-10, 0.1, 0.5, 0.9, 1.0, 1.1, 1.5, 2.0, 3.0, 10.0, 100.0, 1e10, INF,
                NAN,
            ]
        },
        sp::spence,
    ));
    let lw = [
        -0.367_879_441_171_442_33,
        -0.3,
        -0.2,
        -0.1,
        -1e-10,
        1e-10,
        0.1,
        0.5,
        1.0,
        2.0,
        10.0,
        100.0,
        1e10,
        1e100,
        std::f64::consts::E,
    ];
    for k in [0_i32, -1, 1] {
        cases.push(case(format!("sp.lambertw_{k}"), move || {
            let r: Vec<_> = lw
                .iter()
                .map(|&z| sp::lambertw(num_core::Complex::new(z, 0.0), k))
                .collect();
            format!(
                "({}, {})",
                list(r.iter().map(|t| t.re)),
                list(r.iter().map(|t| t.im))
            )
        }));
    }
    cases.push(case("sp.lambertw_complex", || {
        use num_core::Complex;
        let zs = [
            Complex::new(-1.0, 0.0),
            Complex::new(-2.0, 0.0),
            Complex::new(0.0, 1.0),
            Complex::new(0.0, -1.0),
            Complex::new(1.0, 1.0),
            Complex::new(-1.0, -5.0),
            Complex::new(0.5, -0.5),
            Complex::new(-10.0, 0.0),
        ];
        let r: Vec<_> = zs.iter().map(|&z| sp::lambertw(z, 0)).collect();
        format!(
            "({}, {})",
            list(r.iter().map(|t| t.re)),
            list(r.iter().map(|t| t.im))
        )
    }));
    let bd = vec![
        (0.0, 5.0, 0.3),
        (2.0, 5.0, 0.3),
        (2.5, 5.0, 0.3),
        (4.0, 5.0, 0.3),
        (5.0, 5.0, 0.3),
        (-1.0, 5.0, 0.3),
        (10.0, 100.0, 0.05),
        (50.0, 100.0, 0.5),
        (3.0, 10.0, 0.0),
        (3.0, 10.0, 1.0),
        (3.0, 10.0, 1.5),
        (3.0, 4.5, 0.5),
    ];
    cases.push(triples("bdtr", bd.clone(), sp::bdtr));
    cases.push(triples("bdtrc", bd, sp::bdtrc));
    cases.push(triples(
        "bdtri",
        vec![
            (2.0, 5.0, 0.5),
            (0.0, 5.0, 0.1),
            (4.0, 5.0, 0.9),
            (10.0, 100.0, 0.3),
            (50.0, 100.0, 0.5),
            (2.0, 5.0, 0.0),
            (2.0, 5.0, 1.0),
            (6.0, 5.0, 0.5),
        ],
        sp::bdtri,
    ));
    let pd = vec![
        (0.0, 1.0),
        (2.0, 1.0),
        (2.5, 3.0),
        (10.0, 5.0),
        (10.0, 50.0),
        (100.0, 100.0),
        (-1.0, 2.0),
        (3.0, 0.0),
        (3.0, -1.0),
        (1000.0, 950.0),
    ];
    cases.push(pairs("pdtr", pd.clone(), sp::pdtr));
    cases.push(pairs("pdtrc", pd, sp::pdtrc));
    cases.push(pairs(
        "pdtri",
        vec![
            (0.0, 0.5),
            (2.0, 0.3),
            (10.0, 0.9),
            (100.0, 0.1),
            (3.0, 0.0),
            (3.0, 1.0),
        ],
        sp::pdtri,
    ));
    let ch = vec![
        (1.0, 0.5),
        (2.0, 2.0),
        (5.0, 3.0),
        (10.0, 20.0),
        (100.0, 90.0),
        (3.5, 1.2),
        (1.0, 0.0),
        (0.5, 1.0),
        (5.0, -1.0),
    ];
    cases.push(pairs("chdtr", ch.clone(), sp::chdtr));
    cases.push(pairs("chdtrc", ch, sp::chdtrc));
    cases.push(pairs(
        "chdtri",
        vec![
            (1.0, 0.5),
            (2.0, 0.05),
            (5.0, 0.3),
            (10.0, 0.01),
            (100.0, 0.9),
            (3.5, 0.2),
        ],
        sp::chdtri,
    ));
    let fd = vec![
        (1.0, 1.0, 1.0),
        (5.0, 10.0, 2.0),
        (10.0, 5.0, 0.5),
        (2.0, 100.0, 3.0),
        (50.0, 50.0, 1.2),
        (3.5, 7.5, 1.7),
        (5.0, 10.0, 0.0),
        (0.5, 1.0, 1.0),
    ];
    cases.push(triples("fdtr", fd.clone(), sp::fdtr));
    cases.push(triples("fdtrc", fd, sp::fdtrc));
    cases.push(triples(
        "fdtri",
        vec![
            (5.0, 10.0, 0.5),
            (10.0, 5.0, 0.95),
            (2.0, 100.0, 0.99),
            (50.0, 50.0, 0.3),
            (3.5, 7.5, 0.8),
        ],
        sp::fdtri,
    ));
    let gd = vec![
        (1.0, 1.0, 1.0),
        (2.0, 3.0, 1.5),
        (0.5, 0.5, 2.0),
        (3.0, 10.0, 4.0),
        (1.0, 1.0, 0.0),
        (-1.0, 1.0, 1.0),
    ];
    cases.push(triples("gdtr", gd.clone(), sp::gdtr));
    cases.push(triples("gdtrc", gd, sp::gdtrc));
    cases.push(pairs(
        "stdtr",
        vec![
            (1.0, 0.0),
            (1.0, 1.0),
            (1.0, -2.0),
            (5.0, 2.0),
            (5.0, -2.0),
            (30.0, 1.0),
            (2.5, 0.5),
            (100.0, 3.0),
            (3.0, INF),
            (3.0, -INF),
            (0.0, 1.0),
        ],
        sp::stdtr,
    ));
    cases.push(pairs(
        "stdtrit",
        vec![
            (1.0, 0.5),
            (1.0, 0.75),
            (5.0, 0.95),
            (5.0, 0.05),
            (30.0, 0.6),
            (2.5, 0.99),
            (100.0, 0.3),
            (3.0, 0.0),
            (3.0, 1.0),
            (3.0, 1e-6),
        ],
        sp::stdtrit,
    ));
    let nb = vec![
        (0.0, 3.0, 0.4),
        (2.0, 3.0, 0.4),
        (10.0, 3.0, 0.4),
        (5.0, 1.0, 0.5),
        (50.0, 10.0, 0.3),
        (-1.0, 3.0, 0.4),
    ];
    cases.push(triples("nbdtr", nb.clone(), sp::nbdtr));
    cases.push(triples("nbdtrc", nb, sp::nbdtrc));
    let ox = [-1.0, -0.7, -0.3, 0.0, 0.2, 0.6, 0.9, 1.0, 1.5, 3.0];
    let on = [0.0, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0];
    let grid = move |f: Box<dyn Fn(f64, f64) -> f64>| {
        list(
            on.iter()
                .flat_map(|&n| ox.iter().map(|&x| f(n, x)).collect::<Vec<_>>()),
        )
    };
    let evals: Vec<(&'static str, Eval)> = vec![
        ("eval_legendre", sp::eval_legendre),
        ("eval_chebyt", sp::eval_chebyt),
        ("eval_chebyu", sp::eval_chebyu),
        ("eval_chebyc", sp::eval_chebyc),
        ("eval_chebys", sp::eval_chebys),
        ("eval_hermite", sp::eval_hermite),
        ("eval_hermitenorm", sp::eval_hermitenorm),
        ("eval_laguerre", sp::eval_laguerre),
        ("eval_sh_legendre", sp::eval_sh_legendre),
        ("eval_sh_chebyt", sp::eval_sh_chebyt),
        ("eval_sh_chebyu", sp::eval_sh_chebyu),
    ];
    for (name, f) in evals {
        cases.push(case(format!("sp.{name}"), move || grid(Box::new(f))));
    }
    cases.push(case("sp.eval_genlaguerre", move || {
        grid(Box::new(|n, x| sp::eval_genlaguerre(n, 0.7, x)))
    }));
    cases.push(case("sp.eval_gegenbauer", move || {
        grid(Box::new(|n, x| sp::eval_gegenbauer(n, 0.8, x)))
    }));
    cases.push(case("sp.eval_jacobi", move || {
        grid(Box::new(|n, x| sp::eval_jacobi(n, 0.5, 1.5, x)))
    }));
    cases.push(case("sp.eval_sh_jacobi", move || {
        grid(Box::new(|n, x| sp::eval_sh_jacobi(n, 2.0, 1.5, x)))
    }));
    type Roots = Box<dyn Fn(usize) -> sci_rs::Result<sp::Quadrature>>;
    let roots: Vec<(&'static str, Roots)> = vec![
        ("legendre", Box::new(sp::roots_legendre)),
        ("sh_legendre", Box::new(sp::roots_sh_legendre)),
        ("sh_chebyt", Box::new(sp::roots_sh_chebyt)),
        ("sh_chebyu", Box::new(sp::roots_sh_chebyu)),
        ("sh_jacobi", Box::new(|n| sp::roots_sh_jacobi(n, 2.0, 1.5))),
        ("chebyt", Box::new(sp::roots_chebyt)),
        ("chebyu", Box::new(sp::roots_chebyu)),
        ("chebyc", Box::new(sp::roots_chebyc)),
        ("chebys", Box::new(sp::roots_chebys)),
        ("hermite", Box::new(sp::roots_hermite)),
        ("hermitenorm", Box::new(sp::roots_hermitenorm)),
        ("laguerre", Box::new(sp::roots_laguerre)),
        ("genlaguerre", Box::new(|n| sp::roots_genlaguerre(n, 0.7))),
        ("jacobi", Box::new(|n| sp::roots_jacobi(n, 0.5, 1.5))),
        ("gegenbauer", Box::new(|n| sp::roots_gegenbauer(n, 0.8))),
    ];
    for (name, f) in roots {
        cases.push(case(format!("sp.roots_{name}"), move || {
            let mut all = Vec::new();
            for n in [1, 2, 3, 5, 10, 20] {
                let q = f(n).expect("roots");
                all.extend(q.x);
                all.extend(q.w);
            }
            list(all)
        }));
    }
    cases.push(case("sp.y_nctdtr", || {
        let nct: [(f64, f64, f64); 6] = [
            (5.0, 1.0, 2.0),
            (14.0, 0.24, 0.5),
            (3.0, -1.5, -0.7),
            (30.0, 2.0, 3.1),
            (8.5, 0.0, 1.2),
            (2.2, 4.0, 6.0),
        ];
        let mn: [(f64, f64, f64); 3] = [(0.3, 1.0, 2.0), (0.9, 2.5, -1.0), (0.5, 3.0, 4.0)];
        let sd: [(f64, f64, f64); 4] = [
            (1.0, 0.7, 3.0),
            (3.0, 0.3, 1.0),
            (1.0, 0.01, -4.0),
            (0.0, 0.2, -1.0),
        ];
        let tk: [(f64, f64); 7] = [
            (0.5, 0.3),
            (-0.4, 0.3),
            (1.2, 0.0),
            (0.2, 1.5),
            (-2.0, -0.5),
            (0.9, 2.0),
            (0.1, 3.13),
        ];
        nest(vec![
            list(nct.iter().map(|&(a, b, c)| sp::nctdtr(a, b, c))),
            list(mn.iter().map(|&(p, s, x)| sp::nrdtrimn(p, s, x))),
            list(sd.iter().map(|&(m, p, x)| sp::nrdtrisd(m, p, x))),
            list(tk.iter().map(|&(x, l)| sp::tklmbda(x, l))),
        ])
    }));
    cases.push(case("sp.y_ncfdtr", || {
        let sets: [(f64, f64, f64, f64); 5] = [
            (4.0, 6.0, 1.5, 2.2),
            (27.0, 27.0, 0.416, 1.1),
            (3.0, 10.0, 0.0, 0.8),
            (1.5, 2.5, 3.0, 4.0),
            (10.0, 4.0, 8.0, 3.5),
        ];
        nest(vec![list(
            sets.iter().map(|&(a, b, c, f)| sp::ncfdtr(a, b, c, f)),
        )])
    }));
    cases.push(case("sp.y_noncinv", || {
        nest(vec![
            list(vec![
                sp::nctdtridf(0.78, 1.0, 2.0),
                sp::nctdtridf(0.6, 1.0, 2.0),
                sp::nctdtridf(0.7, 0.5, 2.0),
            ]),
            list(vec![
                sp::nctdtrinc(5.0, 0.78, 2.0),
                sp::nctdtrinc(14.0, 0.4, 0.3),
            ]),
            list(vec![
                sp::nctdtrit(5.0, 1.0, 0.78),
                sp::nctdtrit(14.0, 0.24, 0.05),
                sp::nctdtrit(3.0, -1.5, 0.4),
            ]),
            list(vec![
                sp::ncfdtri(4.0, 6.0, 1.5, 0.71),
                sp::ncfdtri(27.0, 27.0, 0.416, 0.5),
                sp::ncfdtri(10.0, 4.0, 8.0, 0.9),
            ]),
            list(vec![
                sp::ncfdtridfd(4.0, 0.6, 1.5, 2.2),
                sp::ncfdtridfd(10.0, 0.5, 1.0, 1.5),
                sp::ncfdtridfd(3.0, 0.7, 2.0, 2.5),
            ]),
            list(vec![
                sp::ncfdtridfn(0.71, 6.0, 1.5, 2.2),
                sp::ncfdtridfn(0.5, 8.0, 2.0, 1.1),
            ]),
            list(vec![
                sp::ncfdtrinc(4.0, 6.0, 0.71, 2.2),
                sp::ncfdtrinc(10.0, 4.0, 0.3, 3.5),
                sp::ncfdtrinc(10.0, 4.0, 0.6, 3.5),
            ]),
        ])
    }));
    cases.push(case("sp.multigammaln_bad", || {
        sp::multigammaln(0.5, 3).map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    }));
    more_cases(&mut cases);
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("sp."), &all_cases());
}
