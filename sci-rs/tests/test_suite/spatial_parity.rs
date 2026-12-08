//! `sci_rs::spatial` and `sci_rs::cluster` against SciPy.

use python_array::prelude::PyRepr;
use sci_rs::cluster::{self as sc, Linkage};
use sci_rs::spatial::{self as sd, KdTree, Metric};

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

const DU: [f64; 5] = [1.0, 0.0, 3.5, 2.0, 0.5];
const DV: [f64; 5] = [0.5, 1.5, 3.0, 0.0, 2.0];
const BU: [f64; 8] = [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0];
const BV: [f64; 8] = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0];

fn real_vectors() -> Vec<Vec<f64>> {
    vec![
        vec![1.0, 0.0, 3.5, 2.0],
        vec![0.5, 1.5, 3.0, 0.1],
        vec![2.0, 2.5, 0.5, 1.0],
        vec![0.1, 0.2, 0.3, 4.0],
        vec![3.0, 1.0, 1.0, 1.0],
        vec![1.5, 2.0, 2.5, 0.5],
    ]
}

fn bool_vectors() -> Vec<Vec<f64>> {
    [
        [1, 0, 1, 1, 0, 1],
        [0, 1, 1, 0, 0, 1],
        [1, 1, 0, 1, 1, 0],
        [0, 0, 1, 1, 0, 1],
        [1, 0, 0, 0, 1, 1],
    ]
    .iter()
    .map(|r| r.iter().map(|&v| f64::from(v)).collect())
    .collect()
}

fn pair_text(
    f: impl Fn(&[f64], &[f64]) -> sci_rs::Result<f64>,
    u: &[f64],
    v: &[f64],
    with_self: bool,
) -> String {
    let mut vals = vec![f(u, v).expect("distance"), f(v, u).expect("distance")];
    if with_self {
        vals.push(f(u, u).expect("distance"));
    }
    list(&vals)
}

fn distances(cases: &mut Vec<Case>) {
    type DistFn = fn(&[f64], &[f64]) -> sci_rs::Result<f64>;
    let real: Vec<(&str, DistFn, Metric)> = vec![
        ("braycurtis", sd::braycurtis, Metric::BrayCurtis),
        ("canberra", sd::canberra, Metric::Canberra),
        ("chebyshev", sd::chebyshev, Metric::Chebyshev),
        ("cityblock", sd::cityblock, Metric::CityBlock),
        ("correlation", sd::correlation, Metric::Correlation),
        ("cosine", sd::cosine, Metric::Cosine),
        ("euclidean", sd::euclidean, Metric::Euclidean),
        ("sqeuclidean", sd::sqeuclidean, Metric::SqEuclidean),
    ];
    for (name, f, metric) in real {
        cases.push(case(format!("sd.{name}"), move || {
            pair_text(f, &DU, &DV, true)
        }));
        cases.push(case(format!("sd.pdist_{name}"), move || {
            let x = real_vectors();
            let other: Vec<Vec<f64>> = x.iter().rev().take(4).cloned().collect();
            nested(&[
                list(&sd::pdist(&x, &metric).expect("pdist")),
                matrix(&sd::cdist(&x, &other, &metric).expect("cdist")),
            ])
        }));
    }
    let boolean: Vec<(&str, DistFn, Metric)> = vec![
        ("dice", sd::dice, Metric::Dice),
        ("jaccard", sd::jaccard, Metric::Jaccard),
        ("rogerstanimoto", sd::rogerstanimoto, Metric::RogersTanimoto),
        ("russellrao", sd::russellrao, Metric::RussellRao),
        ("sokalsneath", sd::sokalsneath, Metric::SokalSneath),
        ("yule", sd::yule, Metric::Yule),
        ("hamming", |u, v| sd::hamming(u, v, None), Metric::Hamming),
    ];
    for (name, f, metric) in boolean {
        cases.push(case(format!("sd.{name}"), move || {
            pair_text(f, &BU, &BV, false)
        }));
        cases.push(case(format!("sd.pdist_{name}"), move || {
            let x = bool_vectors();
            let other: Vec<Vec<f64>> = x.iter().rev().take(3).cloned().collect();
            nested(&[
                list(&sd::pdist(&x, &metric).expect("pdist")),
                matrix(&sd::cdist(&x, &other, &metric).expect("cdist")),
            ])
        }));
    }
    cases.push(case("sd.minkowski", || {
        let mut v: Vec<f64> = [1.0, 1.5, 2.0, 3.0, 7.5]
            .iter()
            .map(|&p| sd::minkowski(&DU, &DV, p, None).expect("minkowski"))
            .collect();
        v.push(sd::minkowski(&DU, &DV, 3.0, Some(&[1.0, 2.0, 0.5, 1.0, 3.0])).expect("minkowski"));
        list(&v)
    }));
    cases.push(case("sd.hamming_w", || {
        sd::hamming(&DU, &DV, Some(&[1.0, 2.0, 0.5, 1.0, 3.0]))
            .expect("hamming")
            .py_repr()
    }));
    cases.push(case("sd.jensenshannon", || {
        list(&[
            sd::jensenshannon(&[0.1, 0.4, 0.5], &[0.3, 0.3, 0.4], None).expect("js"),
            sd::jensenshannon(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0], Some(2.0)).expect("js"),
        ])
    }));
    cases.push(case("sd.mahalanobis", || {
        let vi = vec![
            vec![2.0, 0.5, 0.0, 0.1, 0.0],
            vec![0.5, 1.5, 0.2, 0.0, 0.0],
            vec![0.0, 0.2, 1.0, 0.3, 0.0],
            vec![0.1, 0.0, 0.3, 1.2, 0.4],
            vec![0.0, 0.0, 0.0, 0.4, 0.8],
        ];
        sd::mahalanobis(&DU, &DV, &vi)
            .expect("mahalanobis")
            .py_repr()
    }));
    cases.push(case("sd.seuclidean", || {
        sd::seuclidean(&DU, &DV, &[1.0, 2.0, 0.5, 4.0, 1.5])
            .expect("seuclidean")
            .py_repr()
    }));
    cases.push(case("sd.pdist_minkowski", || {
        let x = real_vectors();
        nested(&[1.5, 3.0].map(|p| list(&sd::pdist(&x, &Metric::Minkowski(p)).expect("pdist"))))
    }));
    cases.push(case("sd.squareform", || {
        let x = real_vectors();
        let c = sd::pdist(&x, &Metric::Euclidean).expect("pdist");
        let m = sd::squareform(&c).expect("squareform");
        nested(&[
            matrix(&m),
            list(&sd::squareform_to_condensed(&m).expect("condensed")),
        ])
    }));
    cases.push(case("sd.squareform_bad", || {
        sd::squareform(&[1.0, 2.0]).map_or_else(|e| e.kind().name().to_string(), |_| String::new())
    }));
    cases.push(case("sd.distance_matrix", || {
        let x = real_vectors();
        let rev: Vec<Vec<f64>> = x.iter().rev().take(3).cloned().collect();
        nested(&[
            matrix(&sd::distance_matrix(&x, &rev, 2.0).expect("dm")),
            matrix(&sd::distance_matrix(&x, &x[..2], 1.0).expect("dm")),
        ])
    }));
}

fn kd_data() -> Vec<Vec<f64>> {
    [
        [0.12, 0.83, 0.45],
        [0.91, 0.27, 0.66],
        [0.38, 0.52, 0.10],
        [0.77, 0.94, 0.31],
        [0.05, 0.14, 0.88],
        [0.62, 0.41, 0.57],
        [0.29, 0.68, 0.73],
        [0.84, 0.05, 0.19],
        [0.47, 0.36, 0.95],
        [0.96, 0.79, 0.52],
        [0.21, 0.97, 0.64],
        [0.58, 0.11, 0.42],
    ]
    .iter()
    .map(|r| r.to_vec())
    .collect()
}

fn kd_queries() -> Vec<Vec<f64>> {
    vec![
        vec![0.5, 0.5, 0.5],
        vec![0.1, 0.9, 0.2],
        vec![1.2, 0.3, 0.7],
    ]
}

fn kdtree(cases: &mut Vec<Case>) {
    cases.push(case("sd.kdtree_query", || {
        let t = KdTree::new(kd_data()).expect("tree");
        let configs = [
            (1usize, 2.0),
            (3, 2.0),
            (4, 1.0),
            (5, f64::INFINITY),
            (20, 3.0),
        ];
        nested(&configs.map(|(k, p)| {
            nested(
                &kd_queries()
                    .iter()
                    .map(|q| {
                        let r = t.query(q, k, p, f64::INFINITY).expect("query");
                        nested(&[list(&r.distances), ints(&r.indices)])
                    })
                    .collect::<Vec<_>>(),
            )
        }))
    }));
    cases.push(case("sd.kdtree_bound", || {
        let t = KdTree::new(kd_data()).expect("tree");
        nested(
            &kd_queries()
                .iter()
                .map(|q| {
                    let r = t.query(q, 4, 2.0, 0.5).expect("query");
                    nested(&[list(&r.distances), ints(&r.indices)])
                })
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("sd.kdtree_ball", || {
        let t = KdTree::new(kd_data()).expect("tree");
        nested(
            &[(0.3, 2.0), (0.6, 2.0), (0.6, 1.0), (0.5, f64::INFINITY)].map(|(r, p)| {
                nested(
                    &kd_queries()
                        .iter()
                        .map(|q| ints(&t.query_ball_point(q, r, p).expect("ball")))
                        .collect::<Vec<_>>(),
                )
            }),
        )
    }));
    cases.push(case("sd.kdtree_pairs", || {
        let t = KdTree::new(kd_data()).expect("tree");
        nested(&[0.3, 0.5].map(|r| {
            nested(
                &t.query_pairs(r, 2.0)
                    .iter()
                    .map(|(i, j)| ints(&[*i, *j]))
                    .collect::<Vec<_>>(),
            )
        }))
    }));
    cases.push(case("sd.kdtree_count", || {
        let t = KdTree::new(kd_data()).expect("tree");
        let u = KdTree::new(kd_queries()).expect("tree");
        ints(&[0.2, 0.5, 0.9].map(|r| t.count_neighbors(&u, r, 2.0)))
    }));
}

fn points() -> Vec<Vec<f64>> {
    [
        [0.1, 0.2],
        [0.35, 0.3],
        [0.9, 0.85],
        [1.2, 0.9],
        [0.15, 1.4],
        [0.5, 1.1],
        [1.6, 0.2],
        [1.55, 0.55],
        [0.75, 0.05],
    ]
    .iter()
    .map(|r| r.to_vec())
    .collect()
}

fn clusters(cases: &mut Vec<Case>) {
    let methods = [
        ("single", Linkage::Single),
        ("complete", Linkage::Complete),
        ("average", Linkage::Average),
        ("weighted", Linkage::Weighted),
        ("centroid", Linkage::Centroid),
        ("median", Linkage::Median),
        ("ward", Linkage::Ward),
    ];
    for (name, m) in methods {
        cases.push(case(format!("sc.linkage_{name}"), move || {
            let y = sd::pdist(&points(), &Metric::Euclidean).expect("pdist");
            let z = sc::linkage(&y, m).expect("linkage");
            let zt = nested(&z.iter().map(|r| list(r)).collect::<Vec<_>>());
            nested(&[
                zt,
                ints(&sc::leaves_list(&z)),
                ints(&sc::fcluster_distance(&z, 0.6)),
                ints(&sc::fcluster_maxclust(&z, 3)),
                ints(&sc::cut_tree(&z, 3)),
                list(&sc::cophenet(&z)),
            ])
        }));
    }
    cases.push(case("sc.n_wrappers", || {
        let second: Vec<Vec<f64>> = [
            [0.0, 0.0],
            [1.0, 0.2],
            [0.4, 1.3],
            [2.2, 1.1],
            [1.9, 2.4],
            [0.1, 2.0],
            [3.1, 0.3],
        ]
        .iter()
        .map(|r| r.to_vec())
        .collect();
        let rows: Vec<String> = [points(), second]
            .iter()
            .map(|pts| {
                let y = sd::pdist(pts, &Metric::Euclidean).expect("pdist");
                let table =
                    |z: Vec<[f64; 4]>| nested(&z.iter().map(|r| list(r)).collect::<Vec<_>>());
                nested(&[
                    table(sc::single(&y).expect("single")),
                    table(sc::complete(&y).expect("complete")),
                    table(sc::average(&y).expect("average")),
                    table(sc::weighted(&y).expect("weighted")),
                    table(sc::centroid(&y).expect("centroid")),
                    table(sc::median(&y).expect("median")),
                    table(sc::ward(&y).expect("ward")),
                ])
            })
            .collect();
        nested(&rows)
    }));
    cases.push(case("sc.n_clusternode", || {
        let y = sd::pdist(&points(), &Metric::Euclidean).expect("pdist");
        let t = sc::to_tree(&sc::average(&y).expect("average")).expect("tree");
        let (l, r) = (
            t.left.as_ref().expect("left"),
            t.right.as_ref().expect("right"),
        );
        let b = |v: bool| if v { "True" } else { "False" }.to_string();
        nested(&[
            b(true),
            b(true),
            b(t.is_leaf()),
            b(l.is_leaf()),
            t.count.to_string(),
            l.count.to_string(),
            r.count.to_string(),
            t.dist.py_repr(),
            ints(&t.pre_order()),
            ints(&l.pre_order()),
            ints(&r.pre_order()),
            t.id.to_string(),
            l.id.to_string(),
            r.id.to_string(),
        ])
    }));
    cases.push(case("sc.optimal_order", || {
        let y = sd::pdist(&points(), &Metric::Euclidean).expect("pdist");
        // SciPy 1.18.1 returns orderings that are not minimal for many complete, average and Ward
        // trees, so only single linkage (where it attains the optimum) is compared
        let rows: Vec<String> = [Linkage::Single]
            .iter()
            .map(|&m| {
                let z = sc::linkage(&y, m).expect("linkage");
                let o = sc::optimal_leaf_ordering(&z, &y).expect("olo");
                nested(&[
                    nested(&o.iter().map(|r| list(r)).collect::<Vec<_>>()),
                    ints(&sc::leaves_list(&o)),
                ])
            })
            .collect();
        nested(&rows)
    }));
    cases.push(case("sc.dendro", || {
        let mut out = Vec::new();
        for m in [
            Linkage::Average,
            Linkage::Single,
            Linkage::Complete,
            Linkage::Ward,
        ] {
            let y = sd::pdist(&points(), &Metric::Euclidean).expect("pdist");
            let z = sc::linkage(&y, m).expect("linkage");
            for ord in [
                sc::LinkOrder::Natural,
                sc::LinkOrder::CountAscending,
                sc::LinkOrder::CountDescending,
                sc::LinkOrder::DistanceAscending,
                sc::LinkOrder::DistanceDescending,
            ] {
                let d = sc::dendrogram(&z, ord);
                let strs: Vec<String> = d.ivl.iter().map(|s| format!("'{s}'")).collect();
                out.push(nested(&[
                    nested(&d.icoord.iter().map(|r| list(r)).collect::<Vec<_>>()),
                    nested(&d.dcoord.iter().map(|r| list(r)).collect::<Vec<_>>()),
                    format!("[{}]", strs.join(", ")),
                    ints(&d.leaves),
                ]));
            }
        }
        nested(&out)
    }));
    let zr = || {
        let y = sd::pdist(&points(), &Metric::Euclidean).expect("pdist");
        let z = sc::linkage(&y, Linkage::Average).expect("linkage");
        let r = sc::inconsistent(&z, 2).expect("inconsistent");
        (y, z, r)
    };
    let rows = |m: &[[f64; 4]]| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
    let yes = |b: bool| if b { "True" } else { "False" }.to_string();
    cases.push(case("sc.h_wrappers", move || {
        let y = sd::pdist(&points(), &Metric::Euclidean).expect("pdist");
        nested(&[
            rows(&sc::single(&y).expect("l")),
            rows(&sc::complete(&y).expect("l")),
            rows(&sc::average(&y).expect("l")),
            rows(&sc::weighted(&y).expect("l")),
            rows(&sc::centroid(&y).expect("l")),
            rows(&sc::median(&y).expect("l")),
            rows(&sc::ward(&y).expect("l")),
        ])
    }));
    cases.push(case("sc.h_inconsistent", move || {
        let (_, z, r) = zr();
        let mut parts: Vec<String> = (1..=4)
            .map(|d| rows(&sc::inconsistent(&z, d).expect("i")))
            .collect();
        parts.push(list(&sc::maxdists(&z)));
        parts.push(list(&sc::maxinconsts(&z, &r).expect("m")));
        for i in 0..4 {
            parts.push(list(&sc::max_rstat(&z, &r, i).expect("m")));
        }
        nested(&parts)
    }));
    cases.push(case("sc.h_fcluster", move || {
        use sc::Criterion;
        let (_, z, r) = zr();
        let mc: Vec<f64> = r.iter().map(|row| row[3]).collect();
        let f = |t: f64, c: Criterion<'_>| ints(&sc::fcluster(&z, t, &c).expect("f"));
        let mut parts = vec![
            f(0.8, Criterion::Inconsistent { depth: 2 }),
            f(1.1, Criterion::Inconsistent { depth: 3 }),
            f(0.5, Criterion::Inconsistent { depth: 1 }),
            f(2.0, Criterion::Inconsistent { depth: 4 }),
        ];
        parts.extend([0.2, 0.5, 5.0].map(|t| f(t, Criterion::Distance)));
        parts.extend([1.0, 2.0, 4.0, 9.0].map(|k| f(k, Criterion::MaxClust)));
        parts.extend([0.5, 1.0].map(|t| f(t, Criterion::Monocrit(&mc))));
        parts.extend([2.0, 3.0].map(|k| f(k, Criterion::MaxClustMonocrit(&mc))));
        nested(&parts)
    }));
    cases.push(case("sc.h_valid", move || {
        let (y, z, r) = zr();
        let mut bad = z.clone();
        bad[2][0] = -1.0;
        let mut bad2 = z.clone();
        bad2[3][1] = bad2[3][0];
        let mut bad3 = z.clone();
        bad3[1][0] = 15.0;
        let c = sc::centroid(&y).expect("l");
        let neg: Vec<[f64; 4]> = r
            .iter()
            .map(|row| [-row[0], -row[1], -row[2], -row[3]])
            .collect();
        let med = sc::median(&y).expect("l");
        format!(
            "[{}]",
            [
                yes(sc::is_valid_linkage(&z)),
                yes(sc::is_valid_linkage(&bad)),
                yes(sc::is_valid_linkage(&bad2)),
                yes(sc::is_valid_linkage(&bad3)),
                yes(sc::is_valid_im(&r)),
                yes(sc::is_valid_im(&neg)),
                yes(sc::is_monotonic(&z)),
                yes(sc::is_monotonic(&med)),
                yes(sc::is_monotonic(&c)),
                sc::num_obs_linkage(&z).to_string(),
                yes(sc::correspond(&z, &y)),
            ]
            .join(", ")
        )
    }));
    cases.push(case("sc.h_mlab", move || {
        let (_, z, _) = zr();
        let m = sc::to_mlab_linkage(&z);
        let back = sc::from_mlab_linkage(&m).expect("mlab");
        nested(&[
            nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>()),
            rows(&back),
        ])
    }));
    cases.push(case("sc.h_isomorphic", move || {
        format!(
            "[{}]",
            [
                (vec![1, 1, 2, 2], vec![3, 3, 1, 1]),
                (vec![1, 1, 2, 2], vec![1, 2, 1, 2]),
                (vec![1, 2, 3], vec![3, 1, 2]),
                (vec![1, 1, 2], vec![1, 2, 2]),
                (vec![5, 5, 5], vec![1, 1, 1]),
                (vec![1, 2, 1, 2], vec![4, 3, 4, 3]),
            ]
            .iter()
            .map(|(a, b)| yes(sc::is_isomorphic(a, b)))
            .collect::<Vec<_>>()
            .join(", ")
        )
    }));
    cases.push(case("sc.h_leaders", move || {
        let (_, z, _) = zr();
        nested(
            &[2.0, 3.0, 4.0, 9.0]
                .iter()
                .map(|&k| {
                    let t = sc::fcluster(&z, k, &sc::Criterion::MaxClust).expect("f");
                    let (l, m) = sc::leaders(&z, &t).expect("leaders");
                    nested(&[ints(&l), ints(&m)])
                })
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("sc.h_tree", move || {
        let (_, z, _) = zr();
        let t = sc::to_tree(&z).expect("tree");
        let (l, r) = (t.left.as_ref().expect("l"), t.right.as_ref().expect("r"));
        format!(
            "[{}, {}, {}, {}, {}, {}, {}, {}, {}]",
            t.id,
            t.count,
            t.dist.py_repr(),
            ints(&t.pre_order()),
            ints(&l.pre_order()),
            ints(&r.pre_order()),
            l.count,
            yes(l.is_leaf()),
            r.right.as_ref().expect("rr").id
        )
    }));
    cases.push(case("sc.h_fclusterdata", move || {
        use sc::Criterion;
        let x = points();
        let f =
            |t, c: Criterion<'_>, m| ints(&sc::fclusterdata(&x, t, &c, m).expect("fclusterdata"));
        nested(&[
            f(0.4, Criterion::Inconsistent { depth: 2 }, Linkage::Single),
            f(0.8, Criterion::Distance, Linkage::Single),
            f(3.0, Criterion::MaxClust, Linkage::Ward),
            f(1.0, Criterion::Inconsistent { depth: 3 }, Linkage::Average),
        ])
    }));
    cases.push(case("sc.h_disjoint", move || {
        let mut d = sc::DisjointSet::new(8);
        let ops = [(0, 1), (2, 3), (1, 0), (4, 5), (3, 1), (6, 7)].map(|(a, b)| yes(d.merge(a, b)));
        let subsets = d.subsets();
        format!(
            "[[{}], {}, {}, {}, {}, {}, {}]",
            ops.join(", "),
            d.n_subsets(),
            yes(d.connected(0, 3)),
            yes(d.connected(0, 4)),
            d.subset_size(2),
            d.subset_size(6),
            nested(&subsets.iter().map(|s| ints(s)).collect::<Vec<_>>())
        )
    }));
    let obs = || -> Vec<Vec<f64>> {
        [
            [0.5, 1.2],
            [1.5, 0.3],
            [0.2, 0.9],
            [2.0, 1.8],
            [1.1, 1.6],
            [0.9, 0.1],
            [1.9, 0.4],
        ]
        .iter()
        .map(|r| r.to_vec())
        .collect()
    };
    let codes = || -> Vec<Vec<f64>> {
        [[0.4, 1.0], [1.8, 0.5], [1.5, 1.7]]
            .iter()
            .map(|r| r.to_vec())
            .collect()
    };
    cases.push(case("sc.vq", move || {
        let (c, d) = sc::vq(&obs(), &codes()).expect("vq");
        nested(&[ints(&c), list(&d)])
    }));
    cases.push(case("sc.whiten", move || matrix(&sc::whiten(&obs()))));
    cases.push(case("sc.kmeans", move || {
        let (cb, d) = sc::kmeans(&obs(), &codes(), 1e-5).expect("kmeans");
        nested(&[matrix(&cb), d.py_repr()])
    }));
    cases.push(case("sc.kmeans2", move || {
        let (cb, l) = sc::kmeans2(&obs(), &codes(), 5).expect("kmeans2");
        nested(&[matrix(&cb), ints(&l)])
    }));
}

fn hulls(cases: &mut Vec<Case>) {
    let hp: Vec<Vec<f64>> = [
        [0.12, 0.83],
        [0.91, 0.27],
        [0.38, 0.52],
        [0.77, 0.94],
        [0.05, 0.14],
        [0.62, 0.41],
        [0.29, 0.68],
        [0.84, 0.05],
        [0.47, 0.36],
        [0.96, 0.79],
        [0.21, 0.97],
        [0.58, 0.11],
        [0.33, 0.21],
        [0.71, 0.63],
        [0.52, 0.88],
        [0.15, 0.49],
    ]
    .iter()
    .map(|r| r.to_vec())
    .collect();
    let h2 = hp.clone();
    cases.push(case("sd.hull", move || {
        let h = sd::ConvexHull::new(&h2).expect("hull");
        let mut v = h.vertices.clone();
        v.sort_unstable();
        let mut e: Vec<[usize; 2]> = h
            .simplices
            .iter()
            .map(|s| if s[0] < s[1] { *s } else { [s[1], s[0]] })
            .collect();
        e.sort_unstable();
        nested(&[
            ints(&v),
            h.area.py_repr(),
            h.volume.py_repr(),
            nested(&e.iter().map(|s| ints(s)).collect::<Vec<_>>()),
        ])
    }));
    cases.push(case("sd.hull_sq", || {
        let sq: Vec<Vec<f64>> = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.5],
            [0.2, 0.7],
        ]
        .iter()
        .map(|r| r.to_vec())
        .collect();
        let h = sd::ConvexHull::new(&sq).expect("hull");
        let mut v = h.vertices.clone();
        v.sort_unstable();
        nested(&[ints(&v), h.area.py_repr(), h.volume.py_repr()])
    }));
    cases.push(case("sd.delaunay", move || {
        let d = sd::Delaunay::new(&hp).expect("delaunay");
        let mut s: Vec<[usize; 3]> = d
            .simplices
            .iter()
            .map(|t| {
                let mut t = *t;
                t.sort_unstable();
                t
            })
            .collect();
        s.sort_unstable();
        let inside = [
            [0.5, 0.5],
            [0.1, 0.1],
            [0.9, 0.9],
            [0.3, 0.3],
            [2.0, 2.0],
            [0.97, 0.5],
        ]
        .map(|q| usize::from(d.find_simplex(q).is_some()));
        nested(&[
            nested(&s.iter().map(|t| ints(t)).collect::<Vec<_>>()),
            ints(&inside),
        ])
    }));
}

fn extras(cases: &mut Vec<Case>) {
    let pa: Vec<Vec<f64>> = [
        [1.0, 3.0],
        [1.5, 4.2],
        [2.7, 3.8],
        [3.1, 1.2],
        [0.4, 0.9],
        [2.0, 2.0],
    ]
    .iter()
    .map(|r| r.to_vec())
    .collect();
    let pb: Vec<Vec<f64>> = [
        [2.1, 1.0],
        [3.3, 1.7],
        [2.8, 3.1],
        [0.7, 3.4],
        [0.2, 0.3],
        [1.5, 1.8],
    ]
    .iter()
    .map(|r| r.to_vec())
    .collect();
    let hp: Vec<Vec<f64>> = [
        [0.12, 0.83],
        [0.91, 0.27],
        [0.38, 0.52],
        [0.77, 0.94],
        [0.05, 0.14],
        [0.62, 0.41],
        [0.29, 0.68],
        [0.84, 0.05],
        [0.47, 0.36],
        [0.96, 0.79],
        [0.21, 0.97],
        [0.58, 0.11],
    ]
    .iter()
    .map(|r| r.to_vec())
    .collect();
    let (pa2, pb2) = (pa.clone(), pb.clone());
    cases.push(case("sd.procrustes", move || {
        let r = sd::procrustes(&pa2, &pb2).expect("procrustes");
        let second: Vec<Vec<f64>> = hp[4..12]
            .iter()
            .map(|p| vec![p[1] * 2.5 + 1.0, p[0] * 2.5 + 1.0])
            .collect();
        let r2 = sd::procrustes(&hp[..8], &second).expect("procrustes");
        nested(&[
            matrix(&r.mtx1),
            matrix(&r.mtx2),
            r.disparity.py_repr(),
            r2.disparity.py_repr(),
        ])
    }));
    let (pa3, pb3) = (pa.clone(), pb.clone());
    cases.push(case("sd.halfspace", || {
        let sets: Vec<(Vec<Vec<f64>>, Vec<f64>)> = vec![
            (
                vec![
                    vec![-1.0, 0.0, 0.0],
                    vec![0.0, -1.0, 0.0],
                    vec![1.0, 0.0, -2.0],
                    vec![0.0, 1.0, -3.0],
                    vec![1.0, 1.0, -4.0],
                ],
                vec![0.5, 0.5],
            ),
            (
                vec![
                    vec![-1.0, 0.0, 0.0, 0.0],
                    vec![0.0, -1.0, 0.0, 0.0],
                    vec![0.0, 0.0, -1.0, 0.0],
                    vec![1.0, 1.0, 1.0, -1.0],
                ],
                vec![0.1, 0.1, 0.1],
            ),
            (
                vec![
                    vec![1.0, 0.0, -1.0],
                    vec![-1.0, 0.0, -1.0],
                    vec![0.0, 1.0, -1.0],
                    vec![0.0, -1.0, -1.0],
                    vec![1.0, 1.0, -1.5],
                ],
                vec![0.0, 0.0],
            ),
            (
                vec![
                    vec![1.0, 0.0, 0.0, -1.0],
                    vec![-1.0, 0.0, 0.0, -1.0],
                    vec![0.0, 1.0, 0.0, -2.0],
                    vec![0.0, -1.0, 0.0, -2.0],
                    vec![0.0, 0.0, 1.0, -0.5],
                    vec![0.0, 0.0, -1.0, -0.5],
                ],
                vec![0.0, 0.0, 0.0],
            ),
        ];
        let out: Vec<String> = sets
            .iter()
            .map(|(h, ip)| {
                let mut v: Vec<Vec<f64>> = sd::HalfspaceIntersection::new(h, ip)
                    .unwrap()
                    .intersections
                    .iter()
                    .map(|r| r.iter().map(|x| (x * 1e8).round() / 1e8 + 0.0).collect())
                    .collect();
                v.sort_by(|a, b| {
                    a.iter()
                        .zip(b)
                        .map(|(p, q)| p.total_cmp(q))
                        .find(|o| o.is_ne())
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
                format!(
                    "[{}]",
                    v.iter().map(|r| list(r)).collect::<Vec<_>>().join(", ")
                )
            })
            .collect();
        format!("[{}]", out.join(", "))
    }));
    cases.push(case("sd.valid_dm", || {
        let d1 = vec![
            vec![0.0, 1.5, 2.0],
            vec![1.5, 0.0, 0.7],
            vec![2.0, 0.7, 0.0],
        ];
        let d2 = vec![
            vec![0.0, 1.5, 2.0],
            vec![1.4, 0.0, 0.7],
            vec![2.0, 0.7, 0.0],
        ];
        let d3 = vec![vec![1e-9, 1.5], vec![1.5, 0.0]];
        let d4 = vec![vec![0.0, 1.5], vec![1.5 + 1e-9, 0.0]];
        let bad = vec![vec![0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0]];
        let b = |v: bool| if v { "True" } else { "False" };
        let bl =
            |v: Vec<bool>| format!("[{}]", v.into_iter().map(b).collect::<Vec<_>>().join(", "));
        let ys: Vec<Vec<f64>> = vec![
            vec![1.0, 2.0, 3.0],
            vec![1.0, 2.0],
            vec![],
            vec![1.0],
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            vec![0.5; 10],
            vec![0.5; 7],
        ];
        let nys: Vec<usize> = [0, 3, 4, 5]
            .iter()
            .map(|&i| sd::num_obs_y(&ys[i]).unwrap())
            .collect();
        format!(
            "[{}, {}, {}, [{}, {}], {}]",
            bl([&d1, &d2, &d3, &d4, &bad]
                .iter()
                .map(|d| sd::is_valid_dm(d, 0.0))
                .collect()),
            bl([&d1, &d2, &d3, &d4]
                .iter()
                .map(|d| sd::is_valid_dm(d, 1e-6))
                .collect()),
            bl(ys.iter().map(|y| sd::is_valid_y(y)).collect()),
            sd::num_obs_dm(&d1).unwrap(),
            sd::num_obs_dm(&d3).unwrap(),
            ints(&nys),
        )
    }));
    cases.push(case("sd.hausdorff", move || {
        let one = |u: &[Vec<f64>], v: &[Vec<f64>]| {
            let (d, i, j) = sd::directed_hausdorff(u, v).expect("hausdorff");
            format!("[{}, {i}, {j}]", d.py_repr())
        };
        nested(&[one(&pa3, &pb3), one(&pb3, &pa3)])
    }));
    cases.push(case("sd.slerp", || {
        let s = [1.0, 0.0, 0.0];
        let e = [0.0, 0.6, 0.8];
        let lin: Vec<f64> = (0..6).map(|i| f64::from(i) / 5.0).collect();
        nested(&[
            matrix(&sd::geometric_slerp(&s, &e, &lin).expect("slerp")),
            matrix(&sd::geometric_slerp(&s, &e, &[-0.5, 0.25, 1.5]).expect("slerp")),
            matrix(
                &sd::geometric_slerp(&[1.0, 0.0], &[0.0, 1.0], &[0.0, 0.3, 0.5, 1.0])
                    .expect("slerp"),
            ),
            matrix(&sd::geometric_slerp(&s, &s, &[0.1, 0.9]).expect("slerp")),
        ])
    }));
}

fn more_spatial(cases: &mut Vec<Case>) {
    let vp: Vec<Vec<f64>> = [
        [0.12, 0.83],
        [0.91, 0.27],
        [0.38, 0.52],
        [0.77, 0.94],
        [0.05, 0.14],
        [0.62, 0.41],
        [0.29, 0.68],
        [0.84, 0.05],
        [0.47, 0.36],
        [0.96, 0.79],
        [0.21, 0.97],
        [0.58, 0.11],
        [0.33, 0.21],
        [0.71, 0.66],
    ]
    .iter()
    .map(|r| r.to_vec())
    .collect();
    cases.push(case("sd.minkowski_distance", || {
        let x = vec![
            vec![1.0, 2.0, 3.0],
            vec![0.0, -1.0, 4.5],
            vec![2.5, 2.5, 2.5],
            vec![-1.0, 0.5, 0.0],
        ];
        let y = vec![
            vec![0.5, 2.5, 1.0],
            vec![1.0, 1.0, 1.0],
            vec![2.5, 0.0, 2.5],
            vec![3.0, -0.5, 0.25],
        ];
        nested(&[1.0, 2.0, 3.0, 0.5, 1.5, f64::INFINITY].map(|p| {
            nested(&[
                list(&sd::minkowski_distance(&x, &y, p).unwrap()),
                list(&sd::minkowski_distance_p(&x, &y, p).unwrap()),
            ])
        }))
    }));
    cases.push(case("sd.rectangle", || {
        let a = sd::Rectangle::new(&[2.0, 1.0, 3.0], &[0.0, 0.5, -1.0]).unwrap();
        let b = sd::Rectangle::new(&[5.0, 0.0, 1.0], &[3.5, 2.0, 0.0]).unwrap();
        let x = [1.0, 3.0, -2.0];
        let (lo, hi) = a.split(1, 0.8);
        nested(&[
            a.volume().py_repr(),
            nested(&[1.0, 2.0, 3.0, f64::INFINITY].map(|p| {
                list(&[
                    a.min_distance_point(&x, p),
                    a.max_distance_point(&x, p),
                    a.min_distance_rectangle(&b, p),
                    a.max_distance_rectangle(&b, p),
                ])
            })),
            nested(&[&lo, &hi].map(|r| nested(&[list(&r.maxes), list(&r.mins)]))),
            list(&[a.min_distance_point(&[1.0, 0.7, 0.0], 2.0)]),
        ])
    }));
    let vp1 = vp.clone();
    cases.push(case("sd.tsearch", move || {
        let t = sd::Delaunay::new(&vp1).unwrap();
        let q: Vec<Vec<f64>> = [
            [0.5, 0.5],
            [0.1, 0.1],
            [0.9, 0.9],
            [0.3, 0.3],
            [2.0, 2.0],
            [0.97, 0.5],
            [0.6, 0.55],
            [0.2, 0.9],
            [-0.5, 0.5],
        ]
        .iter()
        .map(|r| r.to_vec())
        .collect();
        nested(
            &sd::tsearch(&t, &q)
                .unwrap()
                .iter()
                .map(|k| {
                    k.map_or("None".to_string(), |i| {
                        let mut tri = t.simplices[i];
                        tri.sort_unstable();
                        ints(&tri)
                    })
                })
                .collect::<Vec<_>>(),
        )
    }));
    cases.push(case("sd.voronoi", move || {
        let v = sd::Voronoi::new(&vp).unwrap();
        let key = |c: &[f64; 2]| ((c[0] * 1e8).round() as i64, (c[1] * 1e8).round() as i64);
        let coord = |i: i64| {
            if i < 0 {
                [f64::INFINITY, f64::INFINITY]
            } else {
                v.vertices[i as usize]
            }
        };
        let sorted_coords = |ids: &[i64]| {
            let mut c: Vec<[f64; 2]> = ids.iter().map(|&i| coord(i)).collect();
            c.sort_by_key(key);
            nested(&c.iter().map(|p| list(p)).collect::<Vec<_>>())
        };
        let mut verts = v.vertices.clone();
        verts.sort_by_key(key);
        let mut ridges: Vec<([usize; 2], String)> = v
            .ridge_points
            .iter()
            .zip(&v.ridge_vertices)
            .map(|(rp, rv)| {
                let mut p = *rp;
                p.sort_unstable();
                (p, sorted_coords(rv))
            })
            .collect();
        ridges.sort_by_key(|r| r.0);
        nested(&[
            nested(&verts.iter().map(|p| list(p)).collect::<Vec<_>>()),
            nested(
                &ridges
                    .iter()
                    .map(|(p, c)| nested(&[ints(p), c.clone()]))
                    .collect::<Vec<_>>(),
            ),
            nested(
                &(0..v.points.len())
                    .map(|j| sorted_coords(&v.regions[v.point_region[j]]))
                    .collect::<Vec<_>>(),
            ),
        ])
    }));
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    distances(&mut cases);
    kdtree(&mut cases);
    clusters(&mut cases);
    rotations(&mut cases);
    hulls(&mut cases);
    extras(&mut cases);
    more_spatial(&mut cases);
    cases
}

#[test]
fn matches_scipy() {
    check_by(
        |n| n.starts_with("sd.") || n.starts_with("sc."),
        &all_cases(),
    );
}

fn rotation_quats() -> Vec<[f64; 4]> {
    vec![
        [0.1, 0.2, 0.3, 0.9],
        [-0.5, 0.4, 0.1, 0.7],
        [0.0, 0.0, 0.0, 1.0],
        [1e-4, -2e-4, 3e-4, 1.0],
        [0.6, -0.3, 0.2, -0.4],
        [0.0, 0.0, 1.0, 0.0],
    ]
}

fn rots(q: &[[f64; 4]]) -> Vec<sd::Rotation> {
    q.iter()
        .map(|&v| sd::Rotation::from_quat(v).expect("quat"))
        .collect()
}

fn mat3(m: &[Vec<f64>]) -> String {
    matrix(m)
}

fn rotations(cases: &mut Vec<Case>) {
    cases.push(case("sd.spherical_voronoi", || {
        let mut g = num_rs::random::default_rng(Some(12));
        let unit = |v: Vec<f64>, d: usize, r: f64, c: &[f64]| -> Vec<Vec<f64>> {
            v.chunks(d)
                .map(|p| {
                    let n = p.iter().map(|x| x * x).sum::<f64>().sqrt();
                    p.iter().zip(c).map(|(x, ci)| r * x / n + ci).collect()
                })
                .collect()
        };
        let p = unit(g.standard_normal(&[42]).to_vec(), 3, 1.0, &[0.0; 3]);
        let q = unit(g.standard_normal(&[27]).to_vec(), 3, 2.5, &[1.0, -2.0, 0.5]);
        let mut t = g
            .uniform(0.0, 2.0 * std::f64::consts::PI, &[7])
            .expect("t")
            .to_vec();
        t.sort_by(f64::total_cmp);
        let c: Vec<Vec<f64>> = t.iter().map(|a| vec![a.cos(), a.sin()]).collect();
        let mut t2 = g.uniform(0.0, 2.5, &[6]).expect("t2").to_vec();
        t2.sort_by(f64::total_cmp);
        let c2: Vec<Vec<f64>> = t2
            .iter()
            .map(|a| vec![3.0 * a.cos() + 0.5, 3.0 * a.sin() + 0.5])
            .collect();
        let round = |x: f64| (x * 1e9).round() / 1e9;
        let rows = |m: &[Vec<f64>]| -> Vec<Vec<f64>> {
            let mut r: Vec<Vec<f64>> = m
                .iter()
                .map(|row| row.iter().map(|&v| round(v)).collect())
                .collect();
            r.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            r
        };
        let show_rows = |m: &[Vec<f64>]| nested(&m.iter().map(|r| list(r)).collect::<Vec<_>>());
        let one = |pts: &[Vec<f64>], rad: f64, cen: Option<&[f64]>| {
            let mut v = sd::SphericalVoronoi::new(pts, rad, cen, 1e-6).expect("sv");
            let mut areas = v.calculate_areas().expect("areas");
            if pts[0].len() == 2 {
                areas.sort_by(f64::total_cmp);
            }
            let verts = v.vertices.clone();
            let reg: Vec<String> = v
                .regions
                .iter()
                .map(|r| {
                    show_rows(&rows(
                        &r.iter().map(|&i| verts[i].clone()).collect::<Vec<_>>(),
                    ))
                })
                .collect();
            nested(&[show_rows(&rows(&verts)), nested(&reg), list(&areas)])
        };
        nested(&[
            one(&p, 1.0, None),
            one(&q, 2.5, Some(&[1.0, -2.0, 0.5])),
            one(&c, 1.0, None),
            one(&c2, 3.0, Some(&[0.5, 0.5])),
        ])
    }));
    cases.push(case("rot.rigid", || {
        use sd::{RigidTransform as T, Rotation as R};
        let deg = |a: f64| a.to_radians();
        let a = T::from_components(
            [1.0, 2.0, 3.0],
            R::from_euler("xyz", &[10.0, 20.0, 30.0], true).expect("a"),
        );
        let b = T::from_components(
            [-0.5, 0.25, 2.0],
            R::from_euler("zyx", &[-40.0, 5.0, 100.0], true).expect("b"),
        );
        let c = T::from_translation([0.1, 0.2, 0.3]);
        let d = T::from_rotation(R::from_rotvec([0.0, 0.0, std::f64::consts::PI]));
        let _ = deg;
        nested(&[
            matrix(&a.as_matrix()),
            list(&a.apply([1.0, -2.0, 0.5])),
            matrix(&a.inv().as_matrix()),
            matrix(&a.compose(&b).as_matrix()),
            list(&a.as_exp_coords()),
            matrix(&T::from_exp_coords([0.1, 0.2, 0.3, 1.0, 2.0, 3.0]).as_matrix()),
            list(&a.as_dual_quat()),
            matrix(&T::from_dual_quat(b.as_dual_quat()).expect("dq").as_matrix()),
            matrix(&a.pow(0.5).as_matrix()),
            matrix(&b.pow(-1.5).as_matrix()),
            matrix(&c.as_matrix()),
            list(&d.as_exp_coords()),
            matrix(&T::from_matrix(&a.as_matrix()).expect("m").as_matrix()),
            matrix(&T::identity().as_matrix()),
            list(&d.as_dual_quat()),
        ])
    }));
    cases.push(case("rot.spline", || {
        use sd::{Rotation as R, RotationSpline as RS};
        let angles: [[f64; 3]; 5] = [
            [0.0, 0.0, 0.0],
            [30.0, 10.0, -20.0],
            [80.0, -40.0, 15.0],
            [100.0, 60.0, 70.0],
            [10.0, 170.0, -120.0],
        ];
        let rs: Vec<R> = angles
            .iter()
            .map(|a| R::from_euler("xyz", a, true).expect("e"))
            .collect();
        let sp = RS::new(&[0.0, 1.0, 2.5, 3.0, 5.0], &rs).expect("sp");
        let sp2 = RS::new(&[0.0, 2.0], &rs[..2]).expect("sp2");
        let sp3 = RS::new(&[0.0, 1.0, 3.0], &[rs[0], rs[2], rs[4]]).expect("sp3");
        let ts = [0.0, 0.4, 1.0, 1.7, 2.5, 2.9, 4.0, 5.0, 5.5, -0.5];
        let q = |r: R| list(&r.as_quat(false));
        let group = |v: Vec<String>| nested(&v);
        nested(&[
            group(ts.iter().map(|&t| q(sp.rotation(t))).collect()),
            group(ts.iter().map(|&t| list(&sp.angular_rate(t))).collect()),
            group(
                ts.iter()
                    .map(|&t| list(&sp.angular_acceleration(t)))
                    .collect(),
            ),
            group(
                [0.0, 0.5, 2.0, 3.0]
                    .iter()
                    .map(|&t| q(sp2.rotation(t)))
                    .collect(),
            ),
            group(
                [0.5, 1.5]
                    .iter()
                    .map(|&t| list(&sp2.angular_rate(t)))
                    .collect(),
            ),
            group(
                [0.0, 0.7, 2.0, 3.0]
                    .iter()
                    .map(|&t| q(sp3.rotation(t)))
                    .collect(),
            ),
            group(
                [0.7, 2.0]
                    .iter()
                    .map(|&t| list(&sp3.angular_acceleration(t)))
                    .collect(),
            ),
        ])
    }));
    cases.push(case("rot.basic", || {
        let r = rots(&rotation_quats());
        nested(&[
            nested(&r.iter().map(|x| list(&x.as_quat(true))).collect::<Vec<_>>()),
            nested(&r.iter().map(|x| mat3(&x.as_matrix())).collect::<Vec<_>>()),
            nested(&r.iter().map(|x| list(&x.as_rotvec())).collect::<Vec<_>>()),
            list(&r.iter().map(sd::Rotation::magnitude).collect::<Vec<_>>()),
            nested(
                &r.iter()
                    .map(|x| list(&x.inv().as_quat(true)))
                    .collect::<Vec<_>>(),
            ),
        ])
    }));
    let seqs = [
        "xyz", "zyx", "XYZ", "ZYX", "zxz", "ZXZ", "xyx", "yxy", "XYX", "YZY", "yzx", "ZXY",
    ];
    for sq in seqs {
        cases.push(case(format!("rot.euler_{sq}"), move || {
            let q = rotation_quats();
            let r = rots(&[q[0], q[1], q[3], q[4]]);
            let rad: Vec<String> = r
                .iter()
                .map(|x| list(&x.as_euler(sq, false).expect("euler")))
                .collect();
            let deg: Vec<String> = r
                .iter()
                .map(|x| list(&x.as_euler(sq, true).expect("euler")))
                .collect();
            nested(&[nested(&rad), nested(&deg)])
        }));
        cases.push(case(format!("rot.from_euler_{sq}"), move || {
            let angles = [[0.3, -0.7, 1.1], [1.5, 0.2, -2.4], [-0.9, 0.6, 0.4]];
            let r: Vec<sd::Rotation> = angles
                .iter()
                .map(|a| sd::Rotation::from_euler(sq, a, false).expect("euler"))
                .collect();
            let single = sd::Rotation::from_euler(sq, &[20.0, 40.0, -60.0], true).expect("euler");
            nested(&[
                nested(&r.iter().map(|x| list(&x.as_quat(true))).collect::<Vec<_>>()),
                nested(&r.iter().map(|x| mat3(&x.as_matrix())).collect::<Vec<_>>()),
                list(&single.as_quat(true)),
            ])
        }));
    }
    cases.push(case("rot.matrix", || {
        let r = rots(&rotation_quats());
        nested(&[nested(
            &r.iter()
                .map(|x| {
                    list(
                        &sd::Rotation::from_matrix(&x.as_matrix())
                            .expect("matrix")
                            .as_quat(true),
                    )
                })
                .collect::<Vec<_>>(),
        )])
    }));
    cases.push(case("rot.rotvec", || {
        let vs = [
            [0.1, 0.2, 0.3],
            [1e-4, 0.0, -2e-4],
            [0.0, 0.0, 0.0],
            [2.0, -1.0, 0.5],
            [0.0, 3.0, 0.0],
        ];
        let mut parts: Vec<String> = vs
            .iter()
            .map(|&v| list(&sd::Rotation::from_rotvec(v).as_quat(true)))
            .collect();
        parts.push(list(
            &sd::Rotation::from_rotvec([2.0, -1.0, 0.5]).as_rotvec(),
        ));
        nested(&parts)
    }));
    cases.push(case("rot.apply", || {
        let r = rots(&rotation_quats()[..2]);
        let one: Vec<String> = r.iter().map(|x| list(&x.apply([1.0, 2.0, 3.0]))).collect();
        let pair: Vec<String> = r
            .iter()
            .zip([[0.5, -1.0, 2.0], [0.0, 0.0, 1.0]])
            .map(|(x, v)| list(&x.apply(v)))
            .collect();
        let inv: Vec<String> = r
            .iter()
            .map(|x| list(&x.inv().apply([1.0, 2.0, 3.0])))
            .collect();
        nested(&[nested(&one), nested(&pair), nested(&inv)])
    }));
    cases.push(case("rot.mul", || {
        let q = rotation_quats();
        let (a, b) = (rots(&q[..1])[0], rots(&q[1..2])[0]);
        nested(&[
            list(&a.mul(&b).as_quat(true)),
            list(&b.mul(&a).as_quat(true)),
            a.mul(&a.inv()).magnitude().py_repr(),
        ])
    }));
    cases.push(case("rot.mean", || {
        let q = rotation_quats();
        let r = rots(&[q[0], q[1], q[4]]);
        list(&sd::Rotation::mean(&r).expect("mean").as_quat(true))
    }));
    cases.push(case("rot.slerp", || {
        let q = rotation_quats();
        let r = rots(&[q[0], q[1], q[4]]);
        let s = sd::Slerp::new(&[0.0, 1.0, 2.5], &r).expect("slerp");
        nested(&[0.0, 0.3, 1.0, 1.7, 2.5].map(|t| list(&s.at(t).expect("at").as_quat(true))))
    }));
}
