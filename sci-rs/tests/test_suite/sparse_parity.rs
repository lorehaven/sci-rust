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

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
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
    cases
}

#[test]
fn matches_scipy() {
    check_by(|n| n.starts_with("sx."), &all_cases());
}
