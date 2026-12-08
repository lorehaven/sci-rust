//! `sci_rs::sparse` against `scipy.sparse`.

use python_array::prelude::PyRepr;
use sci_rs::sparse::{self as sx, CooMatrix, CsrMatrix};

use super::golden::{Case, check_by};

fn case(name: impl Into<String>, run: impl Fn() -> String + 'static) -> Case {
    (name.into(), Box::new(run))
}

fn list(values: &[f64]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(PyRepr::py_repr)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn ints(v: &[usize]) -> String {
    format!(
        "[{}]",
        v.iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn nested(parts: &[String]) -> String {
    format!("[{}]", parts.join(", "))
}

fn matrix(m: &[Vec<f64>]) -> String {
    nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>())
}

fn rows(r: &[[f64; 6]; 6]) -> Vec<Vec<f64>> {
    r.iter().map(|x| x.to_vec()).collect()
}

fn spd() -> Vec<Vec<f64>> {
    rows(&[
        [4.0, 0.0, 1.0, 0.0, 0.0, 2.0],
        [0.0, 5.0, 0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 6.0, 0.0, 2.0, 0.0],
        [0.0, 1.0, 0.0, 7.0, 0.0, 1.0],
        [0.0, 0.0, 2.0, 0.0, 8.0, 0.0],
        [2.0, 0.0, 0.0, 1.0, 0.0, 9.0],
    ])
}

fn general() -> Vec<Vec<f64>> {
    rows(&[
        [4.0, -1.0, 0.0, 0.0, 2.0, 0.0],
        [1.0, 5.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 3.0, 6.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, -2.0, 7.0, 0.0, 1.0],
        [1.0, 0.0, 0.0, 1.0, 8.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 3.0, 9.0],
    ])
}

fn rect() -> Vec<Vec<f64>> {
    [
        [1.0, 0.0, 2.0, 0.0],
        [0.0, 3.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 4.0],
        [5.0, 0.0, 1.0, 0.0],
        [0.0, 2.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 3.0],
    ]
    .iter()
    .map(|r| r.to_vec())
    .collect()
}

const V: [f64; 6] = [1.0, -2.0, 3.0, 0.5, -1.5, 2.5];

fn csr(m: &[Vec<f64>]) -> CsrMatrix {
    CsrMatrix::from_dense(m)
}

fn graph(edges: &[(usize, usize, f64)], n: usize) -> CsrMatrix {
    let mut dense = vec![vec![0.0; n]; n];
    for &(i, j, w) in edges {
        dense[i][j] = w;
    }
    CsrMatrix::from_dense(&dense)
}

const GE: [(usize, usize, f64); 13] = [
    (0, 1, 4.0),
    (0, 2, 1.5),
    (1, 3, 2.5),
    (2, 1, 0.5),
    (2, 3, 6.0),
    (3, 4, 1.0),
    (4, 5, 3.0),
    (5, 3, 2.0),
    (6, 7, 1.0),
    (7, 8, 2.0),
    (8, 6, 4.0),
    (4, 8, 7.5),
    (1, 5, 9.0),
];
const GN: [(usize, usize, f64); 6] = [
    (0, 1, 2.0),
    (1, 2, -1.0),
    (0, 2, 4.0),
    (2, 3, 2.5),
    (3, 4, -0.5),
    (1, 4, 5.0),
];
const GS: [(usize, usize, f64); 12] = [
    (0, 1, 2.0),
    (1, 0, 2.0),
    (1, 2, 3.5),
    (2, 1, 3.5),
    (0, 2, 1.25),
    (2, 0, 1.25),
    (2, 3, 0.75),
    (3, 2, 0.75),
    (3, 4, 6.0),
    (4, 3, 6.0),
    (1, 4, 4.5),
    (4, 1, 4.5),
];
const GF: [(usize, usize, f64); 10] = [
    (0, 1, 16.0),
    (0, 2, 13.0),
    (1, 2, 10.0),
    (2, 1, 4.0),
    (1, 3, 12.0),
    (3, 2, 9.0),
    (2, 4, 14.0),
    (4, 3, 7.0),
    (3, 5, 20.0),
    (4, 5, 4.0),
];

fn preds(p: &[Vec<Option<usize>>]) -> String {
    nested(
        &p.iter()
            .map(|row| {
                format!(
                    "[{}]",
                    row.iter()
                        .map(|v| v.map_or(-9999, |x| x as i64).to_string())
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            })
            .collect::<Vec<_>>(),
    )
}

fn matrix_text(m: &[Vec<f64>]) -> String {
    nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>())
}

fn csgraph(cases: &mut Vec<Case>) {
    use sx::csgraph as cg;
    cases.push(case("sx.cg_components", || {
        let g = graph(&GE, 10);
        let one = |directed, strong| {
            let (n, lab) = cg::connected_components(&g, directed, strong).expect("cc");
            let labs: Vec<String> = std::iter::once(n.to_string())
                .chain(lab.iter().map(ToString::to_string))
                .collect();
            format!("[{}]", labs.join(", "))
        };
        nested(&[one(true, false), one(true, true), one(false, false)])
    }));
    cases.push(case("sx.cg_paths", || {
        let g = graph(&GE, 10);
        let mut parts = Vec::new();
        for m in [
            cg::PathMethod::Dijkstra,
            cg::PathMethod::FloydWarshall,
            cg::PathMethod::BellmanFord,
            cg::PathMethod::Johnson,
        ] {
            for d in [true, false] {
                parts.push(matrix_text(
                    &cg::shortest_path(&g, m, d, false).expect("sp").0,
                ));
            }
        }
        parts.push(matrix_text(
            &cg::shortest_path(&g, cg::PathMethod::Dijkstra, true, true)
                .expect("sp")
                .0,
        ));
        for m in [
            cg::PathMethod::Dijkstra,
            cg::PathMethod::FloydWarshall,
            cg::PathMethod::BellmanFord,
        ] {
            parts.push(preds(&cg::shortest_path(&g, m, true, false).expect("sp").1));
        }
        nested(&parts)
    }));
    cases.push(case("sx.cg_negative", || {
        let g = graph(&GN, 5);
        let mut parts: Vec<String> = [
            cg::PathMethod::FloydWarshall,
            cg::PathMethod::BellmanFord,
            cg::PathMethod::Johnson,
        ]
        .iter()
        .map(|&m| matrix_text(&cg::shortest_path(&g, m, true, false).expect("sp").0))
        .collect();
        parts.push(preds(
            &cg::shortest_path(&g, cg::PathMethod::BellmanFord, true, false)
                .expect("sp")
                .1,
        ));
        nested(&parts)
    }));
    cases.push(case("sx.cg_mst", || {
        let t = cg::minimum_spanning_tree(&graph(&GE, 10)).expect("mst");
        nested(
            &t.iter()
                .map(|&(i, j, w)| format!("[{i}, {j}, {}]", w.py_repr()))
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("sx.cg_laplacian", || {
        let g = graph(&GS, 5);
        nested(&[
            matrix_text(&cg::laplacian(&g, false).expect("lap")),
            matrix_text(&cg::laplacian(&g, true).expect("lap")),
        ])
    }));
    cases.push(case("sx.cg_flow", || {
        let g = graph(&GF, 6);
        format!(
            "[{}, {}, {}]",
            cg::maximum_flow(&g, 0, 5).expect("flow") as i64,
            cg::maximum_flow(&g, 0, 4).expect("flow") as i64,
            cg::maximum_flow(&g, 1, 3).expect("flow") as i64
        )
    }));
    cases.push(case("sx.cg_wrappers", || {
        let g = graph(&GE, 10);
        let pair = |r: (Vec<Vec<f64>>, Vec<Vec<Option<usize>>>)| (matrix_text(&r.0), preds(&r.1));
        let (d, p) = pair(cg::dijkstra(&g, true, Some(&[0, 3]), false, f64::INFINITY).expect("d"));
        let (d2, p2) = pair(cg::dijkstra(&g, false, None, false, f64::INFINITY).expect("d"));
        let (d3, p3) = pair(cg::bellman_ford(&g, true, Some(&[1]), false).expect("b"));
        let (d4, _p4) = pair(cg::floyd_warshall(&g, false, false).expect("f"));
        let d5 = matrix_text(&cg::johnson(&g, true, Some(&[2, 6]), false).expect("j").0);
        nested(&[
            d,
            p,
            d2,
            p2,
            d3,
            p3,
            d4,
            d5,
            list(&cg::dijkstra(&g, true, Some(&[0]), false, 4.0).expect("d").0[0]),
            matrix_text(
                &cg::dijkstra(&g, true, Some(&[0]), true, f64::INFINITY)
                    .expect("d")
                    .0,
            ),
        ])
    }));
    cases.push(case("sx.cg_trees", || {
        let g = graph(&GE, 10);
        let mut parts = Vec::new();
        for s in [0, 6] {
            for d in [true, false] {
                parts.push(matrix_text(
                    &cg::breadth_first_tree(&g, s, d).expect("t").to_dense(),
                ));
            }
        }
        for s in [0, 6] {
            for d in [true, false] {
                parts.push(matrix_text(
                    &cg::depth_first_tree(&g, s, d).expect("t").to_dense(),
                ));
            }
        }
        nested(&parts)
    }));
    cases.push(case("sx.cg_dense", || {
        let g = graph(&GE, 10);
        let (_, p) = cg::shortest_path(&g, cg::PathMethod::Dijkstra, true, false).expect("sp");
        let inf = f64::INFINITY;
        nested(&[
            matrix_text(&cg::csgraph_to_dense(&g, inf)),
            matrix_text(&cg::csgraph_to_dense(&g, 0.0)),
            matrix_text(
                &cg::csgraph_from_dense(
                    &[
                        vec![0.0, 2.0, inf],
                        vec![f64::NAN, 0.0, 1.0],
                        vec![3.0, 0.0, 0.0],
                    ],
                    0.0,
                    true,
                    true,
                )
                .to_dense(),
            ),
            matrix_text(
                &cg::csgraph_from_dense(&[vec![inf, 2.0], vec![5.0, 0.0]], inf, true, false)
                    .to_dense(),
            ),
            matrix_text(&cg::construct_dist_matrix(&g, &p, true, inf).expect("c")),
            matrix_text(&cg::construct_dist_matrix(&g, &p, true, -1.0).expect("c")),
            matrix_text(&cg::reconstruct_path(&g, &p[0], true).expect("r").to_dense()),
            matrix_text(
                &cg::reconstruct_path(&g, &p[6], false)
                    .expect("r")
                    .to_dense(),
            ),
        ])
    }));
    cases.push(case("sx.cg_rank", || {
        let ones: Vec<Vec<f64>> = vec![vec![1.0; 5]; 3];
        format!(
            "[{}, {}, {}, {}]",
            cg::structural_rank(&graph(&GE, 10)),
            cg::structural_rank(&graph(&GS, 5)),
            cg::structural_rank(&CsrMatrix::from_dense(&[
                vec![1.0, 1.0, 0.0],
                vec![1.0, 1.0, 0.0],
                vec![0.0, 0.0, 0.0]
            ])),
            cg::structural_rank(&CsrMatrix::from_dense(&ones))
        )
    }));
    cases.push(case("sx.cg_orders", || {
        let g = graph(&GE, 10);
        let s = graph(&GS, 5);
        let show = |r: (Vec<usize>, Vec<Option<usize>>)| {
            let p: Vec<String> =
                r.1.iter()
                    .map(|v| v.map_or(-9999, |x| x as i64).to_string())
                    .collect();
            format!(
                "[[{}], [{}]]",
                r.0.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", "),
                p.join(", ")
            )
        };
        let mut parts = Vec::new();
        for start in [0, 6] {
            for d in [true, false] {
                parts.push(show(cg::breadth_first_order(&g, start, d).expect("bfs")));
            }
        }
        for start in [0, 6] {
            for d in [true, false] {
                parts.push(show(cg::depth_first_order(&g, start, d).expect("dfs")));
            }
        }
        parts.push(show(cg::depth_first_order(&s, 0, true).expect("dfs")));
        nested(&parts)
    }));
}

fn extras_cases(cases: &mut Vec<Case>) {
    use sx::SpNorm;
    let dense_of = |m: &CsrMatrix| matrix(&m.to_dense());
    cases.push(case("sx.block", move || {
        let (a, b) = (csr(&general()), csr(&rect()));
        let c = csr(&[vec![1.0, 2.0], vec![0.0, 3.0]]);
        let k = csr(&[
            vec![0.0, 1.0, 0.0],
            vec![2.0, 0.0, 1.0],
            vec![0.0, 3.0, 4.0],
        ]);
        let sd = sx::spdiags(
            &[
                vec![1.0, 2.0, 3.0, 4.0],
                vec![5.0, 6.0, 7.0, 8.0],
                vec![9.0, 10.0, 11.0, 12.0],
            ],
            &[0, 1, -2],
            4,
            5,
        )
        .expect("spdiags");
        let sd2 = sx::spdiags(&[vec![1.0, 2.0, 3.0, 4.0, 5.0]], &[2], 4, 5).expect("spdiags");
        nested(&[
            dense_of(&sx::block_diag(&[a.clone(), b.clone(), c.clone()])),
            dense_of(
                &sx::bmat(&[
                    vec![Some(c.clone()), None, Some(c.clone())],
                    vec![None, Some(c.clone()), None],
                ])
                .expect("bmat"),
            ),
            dense_of(&sx::bmat(&[vec![Some(a), Some(b)]]).expect("bmat")),
            dense_of(&sx::identity(4)),
            dense_of(&sx::kronsum(&c, &k).expect("kronsum")),
            dense_of(&sd),
            dense_of(&sd2),
        ])
    }));
    cases.push(case("sx.find", || {
        let (r, c, v) = sx::find(&csr(&general()));
        let mut t: Vec<(usize, usize, f64)> = r
            .into_iter()
            .zip(c)
            .zip(v)
            .map(|((a, b), c)| (a, b, c))
            .collect();
        t.sort_by_key(|&(a, b, _)| (a, b));
        nested(
            &t.iter()
                .map(|(a, b, c)| format!("[{a}, {b}, {}]", c.py_repr()))
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("sx.linalg_misc", move || {
        let a = csr(&general());
        let s = csr(&spd());
        let lo: Vec<Vec<f64>> = general()
            .iter()
            .enumerate()
            .map(|(i, r)| {
                r.iter()
                    .enumerate()
                    .map(|(j, v)| if j <= i { *v } else { 0.0 })
                    .collect()
            })
            .collect();
        let l = csr(&lo);
        let lt = l.transpose();
        let bools = |p: (bool, bool)| {
            format!(
                "[{}, {}]",
                if p.0 { "True" } else { "False" },
                if p.1 { "True" } else { "False" }
            )
        };
        let band = |p: (usize, usize)| format!("[{}, {}]", p.0, p.1);
        let lu = sx::splu(&a).expect("splu");
        nested(&[
            dense_of(&sx::inv(&a).expect("inv")),
            dense_of(&sx::matrix_power(&a, 0).expect("mp")),
            dense_of(&sx::matrix_power(&a, 1).expect("mp")),
            dense_of(&sx::matrix_power(&a, 5).expect("mp")),
            dense_of(&sx::expm(&s.scale(0.1)).expect("expm")),
            list(&sx::expm_multiply(&s.scale(0.1), &V, 1.0).expect("em")),
            list(&sx::expm_multiply(&a.scale(0.05), &V, 1.0).expect("em")),
            list(&sx::spsolve_triangular(&l, &V, true).expect("tri")),
            list(&sx::spsolve_triangular(&lt, &V, false).expect("tri")),
            bools(sx::is_sptriangular(&l)),
            bools(sx::is_sptriangular(&lt)),
            bools(sx::is_sptriangular(&a)),
            band(sx::spbandwidth(&a)),
            band(sx::spbandwidth(&l)),
            list(
                &[
                    SpNorm::Fro,
                    SpNorm::One,
                    SpNorm::MinusOne,
                    SpNorm::Inf,
                    SpNorm::MinusInf,
                ]
                .map(|o| sx::norm(&a, o)),
            ),
            list(&lu.solve(&V).expect("solve")),
            list(&sx::factorized(&a).expect("fact").solve(&V).expect("solve")),
        ])
    }));
    cases.push(case("sx.krylov2", || {
        let (s, n) = (csr(&spd()), csr(&general()));
        nested(&[
            list(&sx::tfqmr(&n, &V, None, 1e-12, 0.0, None).expect("tfqmr").x),
            list(&sx::tfqmr(&s, &V, None, 1e-12, 0.0, None).expect("tfqmr").x),
            list(&sx::qmr(&n, &V, None, 1e-12, 0.0, None).expect("qmr").x),
            list(&sx::qmr(&s, &V, None, 1e-12, 0.0, None).expect("qmr").x),
            list(
                &sx::lgmres(&n, &V, None, 1e-12, 0.0, 200, (30, 3))
                    .expect("lgmres")
                    .x,
            ),
            list(
                &sx::lgmres(&s, &V, None, 1e-12, 0.0, 200, (3, 2))
                    .expect("lgmres")
                    .x,
            ),
        ])
    }));
    cases.push(case("sx.linearoperator", || {
        let (s, n) = (csr(&spd()), csr(&general()));
        let rc = csr(&[
            vec![1.0, 0.0, 2.0, 0.0, 0.0, 1.0],
            vec![0.0, 3.0, 0.0, 1.0, 0.0, 0.0],
            vec![2.0, 0.0, 0.0, 0.0, 4.0, 0.0],
            vec![0.0, 0.0, 1.0, 0.0, 0.0, 5.0],
        ]);
        let (ls, ln, lr) = (
            sx::aslinearoperator(&s),
            sx::aslinearoperator(&n),
            sx::aslinearoperator(&rc),
        );
        let ld = sx::aslinearoperator_dense(&general()).unwrap();
        let x = [
            vec![1.0, 0.0, 2.0, 0.5, 1.0, -1.0],
            vec![0.5, 1.0, -1.0, 0.0, 1.0, 2.0],
        ];
        let c = sx::LinearOperator::new(
            (6, 6),
            |x| x.iter().map(|v| 2.0 * v).collect(),
            Some(Box::new(|x| x.iter().map(|v| 2.0 * v).collect())),
        );
        let lrs = lr.dot(&ls).unwrap();
        let shape = |o: &sx::LinearOperator| format!("[{}, {}]", o.shape().0, o.shape().1);
        let cols = ln.matmat(&x).unwrap();
        // the result of matmat as the rows of the product
        let rows: Vec<Vec<f64>> = (0..6)
            .map(|i| cols.iter().map(|c| c[i]).collect())
            .collect();
        nested(&[
            shape(&ls),
            list(&ls.matvec(&V).unwrap()),
            list(&ln.rmatvec(&V).unwrap()),
            list(&lr.matvec(&V).unwrap()),
            list(&lr.rmatvec(&[1.0, -1.0, 2.0, 0.5]).unwrap()),
            matrix(&rows),
            list(&ln.transpose().unwrap().matvec(&V).unwrap()),
            list(&ls.dot(&ln).unwrap().matvec(&V).unwrap()),
            list(&ls.add(&ln).unwrap().matvec(&V).unwrap()),
            list(&ls.scale(3.0).matvec(&V).unwrap()),
            list(&ls.dot(&c).unwrap().rmatvec(&V).unwrap()),
            list(&ld.matvec(&V).unwrap()),
            list(&ld.rmatvec(&V).unwrap()),
            list(&lrs.matvec(&V).unwrap()),
            shape(&lrs),
        ])
    }));
    cases.push(case("sx.krylov3", || {
        let (s, n) = (csr(&spd()), csr(&general()));
        let t = csr(&[vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]]);
        let tb = [1.0, 2.0, 3.0];
        let mut out = vec![
            list(&sx::lsmr(&t, &tb, 0.0, 1e-14, 1e-14, None).unwrap().x),
            list(&sx::lsmr(&t, &tb, 0.5, 1e-14, 1e-14, None).unwrap().x),
            list(&sx::lsmr(&n, &V, 0.0, 1e-14, 1e-14, None).unwrap().x),
            list(
                &sx::gcrotmk(&n, &V, None, 1e-12, 0.0, 200, (20, 3))
                    .unwrap()
                    .x,
            ),
            list(
                &sx::gcrotmk(&s, &V, None, 1e-12, 0.0, 200, (4, 2))
                    .unwrap()
                    .x,
            ),
            list(&sx::spilu(&n).unwrap().solve(&V).unwrap()),
            list(&sx::splu(&n).unwrap().solve(&V).unwrap()),
        ];
        let (w1, _) = sx::lobpcg(&s, 2, true).unwrap();
        let (w2, _) = sx::lobpcg(&s, 3, false).unwrap();
        out.push(nested(&[list(&w1), list(&w2)]));
        out.push(nested(&[
            list(&sx::funm_multiply_krylov(f64::exp, &s, &V, 1.0).unwrap()),
            list(&sx::funm_multiply_krylov(f64::sqrt, &s, &V, 1.0).unwrap()),
            list(&sx::funm_multiply_krylov(f64::exp, &s, &V, -0.3).unwrap()),
        ]));
        use sx::LaplacianBc::{Dirichlet, Neumann, Periodic};
        let grids: [(&[usize], sx::LaplacianBc); 6] = [
            (&[3, 4], Neumann),
            (&[3, 4], Dirichlet),
            (&[3, 4], Periodic),
            (&[3, 3, 4], Neumann),
            (&[5], Dirichlet),
            (&[4, 5], Periodic),
        ];
        for (g, bc) in grids {
            let l = sx::LaplacianNd::new(g, bc).unwrap();
            out.push(nested(&[
                matrix(&l.toarray()),
                list(&l.eigenvalues(None)),
                list(&l.eigenvalues(Some(3))),
            ]));
        }
        nested(&out)
    }));
    cases.push(case("sx.krylov", || {
        let (s, n) = (csr(&spd()), csr(&general()));
        let ind: Vec<Vec<f64>> = spd()
            .iter()
            .enumerate()
            .map(|(i, r)| {
                r.iter()
                    .enumerate()
                    .map(|(j, v)| if i == j { v - 5.5 } else { *v })
                    .collect()
            })
            .collect();
        let (i, r) = (csr(&ind), csr(&rect()));
        let rt = r.transpose();
        nested(&[
            list(&sx::bicg(&n, &V, None, 1e-12, 0.0, None).expect("bicg").x),
            list(&sx::bicg(&s, &V, None, 1e-12, 0.0, None).expect("bicg").x),
            list(&sx::cgs(&n, &V, None, 1e-12, 0.0, None).expect("cgs").x),
            list(&sx::minres(&s, &V, None, 1e-12, None).expect("minres").x),
            list(&sx::minres(&i, &V, None, 1e-12, None).expect("minres").x),
            list(&sx::lsqr(&n, &V, 1e-14, 1e-14, Some(60)).expect("lsqr").x),
            list(&sx::lsqr(&r, &V, 1e-14, 1e-14, Some(60)).expect("lsqr").x),
            list(
                &sx::lsqr(&rt, &V[..4], 1e-14, 1e-14, Some(60))
                    .expect("lsqr")
                    .x,
            ),
        ])
    }));
}

fn mats() -> Vec<Vec<Vec<f64>>> {
    let bsp = vec![
        vec![1.0, 2.0, 0.0, 0.0, 0.0, 0.0],
        vec![3.0, 4.0, 0.0, 0.0, 0.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 5.0, 0.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 6.0],
        vec![0.0; 6],
        vec![0.0; 6],
    ];
    vec![spd(), general(), rect(), bsp]
}

fn int_rows(rows: &[Vec<usize>]) -> String {
    nested(&rows.iter().map(|r| ints(r)).collect::<Vec<_>>())
}

type Dense = Vec<Vec<f64>>;

fn formats_cases(cases: &mut Vec<Case>) {
    use sx::{BsrMatrix, DiaMatrix, DokMatrix, LilMatrix};
    cases.push(case("sx.dia", || {
        nested(&[nested(
            &mats()
                .iter()
                .map(|a| {
                    let d = DiaMatrix::from_dense(a);
                    nested(&[
                        format!(
                            "[{}]",
                            d.offsets
                                .iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        matrix(&d.data),
                        d.nnz().to_string(),
                        matrix(&d.to_dense()),
                        matrix(&d.tocsr().to_dense()),
                    ])
                })
                .collect::<Vec<_>>(),
        )])
    }));
    cases.push(case("sx.lil", || {
        let mut out: Vec<String> = mats()
            .iter()
            .map(|a| {
                let l = LilMatrix::from_dense(a);
                nested(&[
                    int_rows(&l.rows),
                    matrix(&l.data),
                    l.nnz().to_string(),
                    matrix(&l.to_dense()),
                ])
            })
            .collect();
        let mut l = LilMatrix::from_dense(&general());
        l.set(0, 1, 7.5).unwrap();
        l.set(2, 2, 0.0).unwrap();
        l.set(5, 0, -1.0).unwrap();
        l.set(3, 3, 0.0).unwrap();
        out.push(nested(&[
            int_rows(&l.rows),
            matrix(&l.data),
            l.nnz().to_string(),
            list(&[
                l.get(0, 1).unwrap(),
                l.get(2, 2).unwrap(),
                l.get(5, 5).unwrap(),
                l.get(1, 0).unwrap(),
            ]),
        ]));
        nested(&out)
    }));
    cases.push(case("sx.dok", || {
        let triples = |k: &DokMatrix| {
            nested(
                &k.items
                    .iter()
                    .map(|(&(i, j), v)| format!("[{i}, {j}, {}]", v.py_repr()))
                    .collect::<Vec<_>>(),
            )
        };
        let mut out: Vec<String> = mats()
            .iter()
            .map(|a| {
                let k = DokMatrix::from_dense(a);
                nested(&[triples(&k), k.nnz().to_string(), matrix(&k.to_dense())])
            })
            .collect();
        let mut k = DokMatrix::from_dense(&general());
        k.set(0, 1, 7.5).unwrap();
        k.set(2, 2, 0.0).unwrap();
        k.set(5, 0, -1.0).unwrap();
        out.push(nested(&[
            triples(&k),
            k.nnz().to_string(),
            list(&[
                k.get(0, 1).unwrap(),
                k.get(2, 2).unwrap(),
                k.get(5, 5).unwrap(),
                k.get(1, 0).unwrap(),
            ]),
        ]));
        nested(&out)
    }));
    cases.push(case("sx.bsr", || {
        let m = mats();
        let jobs: [(&Dense, (usize, usize)); 6] = [
            (&m[1], (2, 3)),
            (&m[1], (3, 3)),
            (&m[0], (1, 1)),
            (&m[2], (3, 2)),
            (&m[3], (2, 2)),
            (&m[3], (3, 2)),
        ];
        nested(&[nested(
            &jobs
                .iter()
                .map(|(a, bs)| {
                    let b = BsrMatrix::from_dense(a, *bs).unwrap();
                    nested(&[
                        ints(&b.indptr),
                        ints(&b.indices),
                        nested(&b.data.iter().map(|blk| matrix(blk)).collect::<Vec<_>>()),
                        b.nnz().to_string(),
                        matrix(&b.to_dense()),
                    ])
                })
                .collect::<Vec<_>>(),
        )])
    }));
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    extras_cases(&mut cases);
    formats_cases(&mut cases);
    cases.push(case("sx.yen", || {
        let g = vec![
            vec![0.0, 3.0, 2.2, 0.0, 0.0, 0.0],
            vec![0.0, 0.0, 0.0, 4.1, 2.3, 0.0],
            vec![0.0, 1.3, 0.0, 2.7, 3.5, 0.0],
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 2.9],
            vec![0.0, 0.0, 0.0, 1.1, 0.0, 5.4],
            vec![0.0; 6],
        ];
        let h = vec![
            vec![0.0, 7.1, 9.3, 0.0, 0.0, 14.7],
            vec![7.1, 0.0, 10.2, 15.4, 0.0, 0.0],
            vec![9.3, 10.2, 0.0, 11.6, 2.5, 0.0],
            vec![0.0, 15.4, 11.6, 0.0, 6.3, 0.0],
            vec![0.0, 0.0, 2.5, 6.3, 0.0, 9.1],
            vec![14.7, 0.0, 0.0, 0.0, 9.1, 0.0],
        ];
        type YenRun<'a> = (&'a Vec<Vec<f64>>, usize, usize, usize, bool);
        let runs: [YenRun; 6] = [
            (&g, 0, 5, 4, true),
            (&g, 0, 5, 3, false),
            (&g, 0, 5, 10, true),
            (&h, 0, 4, 5, false),
            (&h, 0, 4, 3, true),
            (&g, 5, 0, 2, true),
        ];
        let out: Vec<String> = runs
            .iter()
            .map(|&(m, s, t, k, d)| {
                let (dist, preds) = sx::csgraph::yen(&csr(m), s, t, k, d, false).unwrap();
                let rows: Vec<String> = preds
                    .iter()
                    .map(|r| {
                        format!(
                            "[{}]",
                            r.iter()
                                .map(ToString::to_string)
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })
                    .collect();
                format!("[{}, [{}]]", list(&dist), rows.join(", "))
            })
            .collect();
        format!("[{}]", out.join(", "))
    }));
    cases.push(case("sx.csgraph_masked", || {
        use sci_rs::sparse::csgraph as cg;
        let inf = f64::INFINITY;
        let d = vec![
            vec![0.0, 1.0, inf],
            vec![f64::NAN, 0.0, 2.0],
            vec![3.0, 0.0, 0.0],
        ];
        let bools = |m: &[Vec<bool>]| {
            format!(
                "[{}]",
                m.iter()
                    .map(|r| {
                        format!(
                            "[{}]",
                            r.iter()
                                .map(|&b| if b { "True" } else { "False" })
                                .collect::<Vec<_>>()
                                .join(", ")
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let mat = |m: &[Vec<f64>]| {
            format!(
                "[{}]",
                m.iter().map(|r| list(r)).collect::<Vec<_>>().join(", ")
            )
        };
        let m1 = cg::csgraph_masked_from_dense(&d, 0.0, true, true).expect("m1");
        let m2 = cg::csgraph_masked_from_dense(&d, 3.0, false, false).expect("m2");
        let m3 = cg::csgraph_to_masked(&CsrMatrix::from_dense(&[vec![0.0, 2.0], vec![1.0, 0.0]]));
        let c = cg::csgraph_from_masked(&m1).expect("c");
        format!(
            "[{}, {}, {}, {}, {}]",
            bools(&m1.mask),
            bools(&m2.mask),
            bools(&m3.mask),
            mat(&m3.data),
            mat(&c.to_dense())
        )
    }));
    cases.push(case("sx.npz", || {
        let dense = [
            vec![1.0, 0.0, 2.0],
            vec![0.0, 0.0, 3.0],
            vec![4.5, 0.0, 0.0],
            vec![0.0, -1.0, 0.0],
        ];
        let mat = |m: &CsrMatrix| {
            format!(
                "[{}]",
                m.to_dense()
                    .iter()
                    .map(|r| list(r))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        };
        let a = CsrMatrix::from_dense(&dense);
        // an archive written here reads back the same, compressed or not
        for compressed in [false, true] {
            let back = sx::load_npz(&sx::save_npz(&a, compressed)).expect("round trip");
            assert_eq!(back, a);
        }
        let fixture = sx::load_npz(include_bytes!("../golden/sparse_fixture.npz")).expect("stored");
        let packed =
            sx::load_npz(include_bytes!("../golden/sparse_fixture_z.npz")).expect("compressed");
        let trips: Vec<String> = [false, true]
            .iter()
            .map(|&c| mat(&sx::load_npz(&sx::save_npz(&a, c)).expect("round trip")))
            .collect();
        format!(
            "[{}, {}, {}, {}, {}]",
            mat(&a),
            mat(&fixture),
            mat(&packed),
            trips[0],
            trips[1]
        )
    }));
    cases.push(case("sx.random", || {
        let rng = || num_rs::random::default_rng(Some(5));
        let show =
            |m: &CooMatrix| format!("[{}, {}, {}]", ints(&m.row), ints(&m.col), list(&m.data));
        let a = sx::random_array((4, 5), 0.3, &mut rng()).expect("a");
        let b = sx::random(7, 3, 0.5, &mut rng()).expect("b");
        let c = sx::rand(6, 6, 0.25, &mut rng()).expect("c");
        let d = sx::random_array((3, 4), 0.0, &mut rng()).expect("d");
        format!("[{}, {}, {}, {}]", show(&a), show(&b), show(&c), show(&d))
    }));
    cases.push(case("sx.expand_dims", || {
        let a = sx::CooNd::from(
            &CooMatrix::new((2, 3), vec![0, 1, 1], vec![1, 0, 2], vec![2.0, 1.5, 3.0])
                .expect("coo"),
        );
        let show = |x: &sx::CooNd| {
            format!(
                "[{}, [{}], {}]",
                ints(&x.shape),
                x.coords
                    .iter()
                    .map(|c| ints(c))
                    .collect::<Vec<_>>()
                    .join(", "),
                list(&x.data)
            )
        };
        let mut parts: Vec<String> = [0, 1, 2, -1, -2, -3]
            .iter()
            .map(|&ax| show(&sx::expand_dims(&a, ax).expect("ed")))
            .collect();
        let twice = sx::expand_dims(&sx::expand_dims(&a, 0).expect("e1"), -1).expect("e2");
        parts.push(show(&twice));
        format!("[{}]", parts.join(", "))
    }));
    cases.push(case("sx.onenormest", || {
        let n = |a: &[Vec<f64>]| sx::onenormest(&CsrMatrix::from_dense(a));
        list(&[
            n(&[
                vec![1.0, -2.0, 0.0],
                vec![0.0, 3.0, 4.0],
                vec![5.0, 0.0, -6.0],
            ]),
            n(&[vec![0.5, 0.0], vec![0.0, 0.25]]),
        ])
    }));
    cases.push(case("sx.graph_orders", || {
        let graphs: [Vec<Vec<f64>>; 4] = [
            vec![
                vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
                vec![1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
                vec![0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
                vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            ],
            vec![
                vec![0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0],
                vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                vec![0.0; 7],
                vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                vec![0.0; 7],
            ],
            vec![
                vec![1.0, 0.0, 0.0, 1.0],
                vec![0.0, 1.0, 0.0, 0.0],
                vec![1.0, 0.0, 1.0, 0.0],
                vec![0.0, 1.0, 0.0, 1.0],
            ],
            vec![
                vec![0.0, 0.0, 2.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0, 0.0, 1.0],
                vec![2.0, 0.0, 0.0, 3.0, 0.0],
                vec![0.0, 0.0, 3.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0, 0.0, 0.0],
            ],
        ];
        let sym = |g: &[Vec<f64>]| -> Vec<Vec<f64>> {
            (0..g.len())
                .map(|i| (0..g.len()).map(|j| g[i][j] + g[j][i]).collect())
                .collect()
        };
        let mut out = Vec::new();
        for g in &graphs {
            let a = sx::reverse_cuthill_mckee(&csr(g), false).unwrap();
            let b = sx::reverse_cuthill_mckee(&csr(&sym(g)), true).unwrap();
            out.push(nested(&[ints(&a), ints(&b)]));
        }
        let bip: [Vec<Vec<f64>>; 4] = [
            vec![
                vec![1.0, 1.0, 0.0, 0.0],
                vec![1.0, 0.0, 1.0, 0.0],
                vec![0.0, 1.0, 1.0, 1.0],
                vec![0.0, 0.0, 0.0, 1.0],
                vec![0.0, 0.0, 0.0, 0.0],
            ],
            vec![
                vec![1.0, 0.0, 0.0],
                vec![1.0, 1.0, 0.0],
                vec![0.0, 1.0, 1.0],
                vec![0.0, 0.0, 1.0],
            ],
            vec![
                vec![0.0, 0.0, 1.0, 0.0, 1.0],
                vec![1.0, 0.0, 0.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0, 1.0, 0.0],
            ],
            vec![vec![1.0, 1.0], vec![1.0, 1.0]],
        ];
        let card = |p: &[i64]| p.iter().filter(|&&v| v >= 0).count().to_string();
        out.push(nested(
            &bip.iter()
                .map(|b| {
                    let m = csr(b);
                    nested(&[
                        card(&sx::maximum_bipartite_matching(&m, sx::PermType::Row)),
                        card(&sx::maximum_bipartite_matching(&m, sx::PermType::Column)),
                    ])
                })
                .collect::<Vec<_>>(),
        ));
        let weights: [Vec<Vec<f64>>; 4] = [
            vec![
                vec![3.0, 1.0, 0.0, 0.0],
                vec![2.0, 0.0, 5.0, 0.0],
                vec![0.0, 4.0, 1.0, 2.0],
                vec![0.0, 0.0, 0.0, 7.0],
            ],
            vec![
                vec![5.0, 2.5, 0.0],
                vec![1.0, 0.0, 4.5],
                vec![0.0, 3.5, 2.0],
            ],
            vec![
                vec![1.5, 0.0, 0.0, 2.5, 9.0],
                vec![0.0, 3.0, 4.25, 0.0, 1.0],
                vec![6.0, 0.0, 0.0, 1.75, 2.0],
            ],
            vec![vec![2.5, 0.0], vec![0.0, 4.0], vec![1.5, 3.5]],
        ];
        for w in &weights {
            for mx in [false, true] {
                let (a, b) = sx::min_weight_full_bipartite_matching(&csr(w), mx).unwrap();
                out.push(nested(&[ints(&a), ints(&b)]));
            }
        }
        let q = csr(&[vec![1.0, 0.0, 2.0], vec![0.0, 3.0, 0.0]]);
        out.push(nested(&[
            matrix(&sx::matrix_transpose(&q).to_dense()),
            matrix(&sx::swapaxes(&q, 0, 1).unwrap().to_dense()),
            matrix(&sx::permute_dims(&q, [1, 0]).unwrap().to_dense()),
            matrix(&sx::permute_dims(&q, [0, 1]).unwrap().to_dense()),
        ]));
        nested(&out)
    }));
    cases.push(case("sx.csr_arrays", || {
        let m = csr(&general());
        let c = m.tocsc();
        nested(&[
            ints(&m.indptr),
            ints(&m.indices),
            list(&m.data),
            ints(&c.indptr),
            ints(&c.indices),
            list(&c.data),
            m.nnz().to_string(),
            matrix(&m.to_dense()),
        ])
    }));
    cases.push(case("sx.coo_duplicates", || {
        let m = CooMatrix::new(
            (3, 3),
            vec![0, 1, 0, 2, 1],
            vec![1, 2, 1, 0, 2],
            vec![1.0, 2.0, 3.0, 4.0, -1.0],
        )
        .expect("coo")
        .tocsr();
        nested(&[
            ints(&m.indptr),
            ints(&m.indices),
            list(&m.data),
            matrix(&m.to_dense()),
        ])
    }));
    cases.push(case("sx.ops", || {
        let a = csr(&general());
        let b = csr(&spd());
        let d = rect();
        nested(&[
            matrix(&a.transpose().to_dense()),
            list(&a.matvec(&V).expect("matvec")),
            matrix(&a.matmul_dense(&d).expect("matmul")),
            matrix(&a.matmul(&b).expect("matmul").to_dense()),
            matrix(&a.add_scaled(&b, 1.0).expect("add").to_dense()),
            matrix(&a.add_scaled(&b, -1.0).expect("sub").to_dense()),
            matrix(&a.multiply(&b).expect("multiply").to_dense()),
            matrix(&a.scale(2.5).to_dense()),
            nested(&[0isize, 1, -2, 5].map(|k| list(&a.diagonal(k)))),
            list(&a.sum(Some(0))),
            list(&a.sum(Some(1))),
            a.sum(None)[0].py_repr(),
            list(&a.rmatvec(&V).expect("rmatvec")),
        ])
    }));
    cases.push(case("sx.n_arrays", || {
        let d = vec![
            vec![1.0, 0.0, 2.0, 0.0],
            vec![0.0, 3.0, 0.0, 0.0],
            vec![4.0, 0.0, 5.0, 6.0],
        ];
        let csr_d = |m: &CsrMatrix| matrix(&m.to_dense());
        let a = csr(&[vec![1.0, 2.0], vec![0.0, 3.0]]);
        let b = csr(&[vec![0.0, 1.0], vec![1.0, 1.0]]);
        let diag = sx::diags(
            &[vec![1.0, 2.0, 3.0], vec![4.0, 5.0], vec![6.0, 7.0]],
            &[0, 1, -1],
            (3, 3),
        )
        .expect("diags");
        nested(&[
            matrix(&sx::CscMatrix::from_dense(&d).to_dense()),
            matrix(
                &sx::BsrMatrix::from_dense(&d, (1, 2))
                    .expect("bsr")
                    .to_dense(),
            ),
            matrix(&sx::DiaMatrix::from_dense(&d).to_dense()),
            matrix(&sx::DokMatrix::from_dense(&d).to_dense()),
            matrix(&sx::LilMatrix::from_dense(&d).to_dense()),
            csr_d(&sx::eye(3, 4, 1)),
            csr_d(&sx::eye(4, 4, 0)),
            csr_d(&diag),
            csr_d(
                &sx::bmat(&[vec![Some(a.clone()), None], vec![None, Some(b.clone())]])
                    .expect("bmat"),
            ),
            csr_d(&sx::bmat(&[vec![Some(a), Some(b.clone())], vec![Some(b), None]]).expect("bmat")),
        ])
    }));
    cases.push(case("sx.constructors", || {
        let a = csr(&general());
        let d = |m: &CsrMatrix| matrix(&m.to_dense());
        let left = csr(&[vec![1.0, 2.0], vec![0.0, 3.0]]);
        let right = csr(&[vec![0.0, 1.0], vec![1.0, 1.0]]);
        let diag = sx::diags(
            &[vec![1.0, 2.0, 3.0], vec![4.0, 5.0], vec![6.0, 7.0]],
            &[0, 1, -1],
            (3, 3),
        )
        .expect("diags");
        let top2: Vec<Vec<f64>> = general()[..2].to_vec();
        nested(&[
            d(&sx::eye(4, 5, 1)),
            d(&sx::eye(3, 3, 0)),
            d(&diag),
            d(&sx::kron(&left, &right)),
            d(&sx::hstack(&[a.clone(), csr(&rect())]).expect("hstack")),
            d(&sx::vstack(&[a.clone(), csr(&top2)]).expect("vstack")),
            d(&sx::tril(&a, -1)),
            d(&sx::triu(&a, 1)),
            d(&sx::tril(&a, 0)),
        ])
    }));
    cases.push(case("sx.eigsh", || {
        let n: usize = 30;
        let dense: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            2.0 + 0.3 * i as f64
                        } else if i.abs_diff(j) == 1 {
                            1.0
                        } else if i.abs_diff(j) == 5 {
                            0.5
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let a = csr(&dense);
        let run = |k, w| list(&sx::eigsh(&a, k, w, 1e-12).expect("eigsh").values);
        nested(&[
            run(3, sx::Which::LargestAlgebraic),
            run(3, sx::Which::SmallestAlgebraic),
            run(3, sx::Which::LargestMagnitude),
            run(5, sx::Which::LargestAlgebraic),
        ])
    }));
    cases.push(case("sx.eigs", || {
        let n: usize = 30;
        let dense: Vec<Vec<f64>> = (0..n)
            .map(|i| {
                (0..n)
                    .map(|j| {
                        if i == j {
                            0.5 * (i + 1) as f64
                        } else if j == i + 1 {
                            1.0
                        } else if j + 1 == i {
                            -0.7
                        } else if (i * 5 + j) % 11 == 0 {
                            0.3
                        } else {
                            0.0
                        }
                    })
                    .collect()
            })
            .collect();
        let a = csr(&dense);
        let run = |w| {
            let mut v: Vec<(f64, f64)> = sx::eigs(&a, 3, w, 1e-12)
                .expect("eigs")
                .into_iter()
                .map(|(r, i)| ((r * 1e7).round() / 1e7 + 0.0, (i * 1e7).round() / 1e7 + 0.0))
                .collect();
            v.sort_by(|x, y| x.partial_cmp(y).expect("finite"));
            nested(&v.iter().map(|p| list(&[p.0, p.1])).collect::<Vec<_>>())
        };
        nested(&[
            run(sx::WhichEigs::LargestMagnitude),
            run(sx::WhichEigs::LargestReal),
            run(sx::WhichEigs::SmallestReal),
        ])
    }));
    cases.push(case("sx.svds", || {
        let dense: Vec<Vec<f64>> = (0..12)
            .map(|i| {
                (0..8)
                    .map(|j| {
                        if (i + 2 * j) % 3 == 0 {
                            0.0
                        } else {
                            f64::from((i * 3 + j * 5) % 7 - 3)
                        }
                    })
                    .collect()
            })
            .collect();
        list(&sx::svds(&csr(&dense), 3, 1e-12).expect("svds"))
    }));
    cases.push(case("sx.spsolve", || {
        nested(&[
            list(&sx::spsolve(&csr(&general()), &V).expect("spsolve")),
            list(&sx::spsolve(&csr(&spd()), &V).expect("spsolve")),
        ])
    }));
    cases.push(case("sx.iterative", || {
        let (s, n) = (csr(&spd()), csr(&general()));
        let c = sx::cg(&s, &V, None, 1e-12, 0.0, None).expect("cg");
        let b = sx::bicgstab(&n, &V, None, 1e-12, 0.0, None).expect("bicgstab");
        let g = sx::gmres(&n, &V, None, 1e-12, 0.0, 6, 10).expect("gmres");
        nested(&[
            list(&c.x),
            list(&b.x),
            list(&g.x),
            c.info.to_string(),
            b.info.to_string(),
        ])
    }));
    cases.push(case("sx.spsolve_banded", || {
        let n = 60usize;
        let main: Vec<f64> = (0..n).map(|i| 4.0 + 0.01 * i as f64).collect();
        let a = sx::diags(
            &[vec![-1.0; n - 1], main, vec![-1.5; n - 2], vec![0.5; n - 1]],
            &[-1, 0, 2, 1],
            (n, n),
        )
        .expect("diags");
        let b: Vec<f64> = (0..n)
            .map(|i| f64::from(((i * 7) % 5) as i32) - 2.0)
            .collect();
        list(&sx::spsolve(&a, &b).expect("spsolve"))
    }));
    cases.push(case("sx.norms", || {
        let n = csr(&general());
        list(&[sx::norm_fro(&n), sx::norm_one(&n)])
    }));
    csgraph(&mut cases);
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("sx."), &all_cases());
}
