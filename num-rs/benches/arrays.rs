//! Timings of the operations that matter most for speed: products, solves, decompositions, sums.
//!
//! `cargo bench -p scirust-num`; `benches/numpy_baseline.py` times the same operations in NumPy on the same inputs.

use criterion::{Criterion, black_box, criterion_group, criterion_main};
use num_rs::linalg;
use num_rs::prelude::*;

/// A matrix with a spread of values that is safely invertible (diagonally dominant).
fn matrix(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n, n], |ix| {
        let (i, j) = (ix[0], ix[1]);
        let base = ((i * 31 + j * 17) % 23) as f64 / 23.0 - 0.5;
        if i == j { base + n as f64 } else { base }
    })
}

fn symmetric(n: usize) -> NdArray<f64> {
    let m = matrix(n);
    &m + &m.t()
}

fn vector(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n], |ix| ((ix[0] * 7) % 13) as f64 - 6.0)
}

fn benches(c: &mut Criterion) {
    let mut g = c.benchmark_group("num-rs");
    g.sample_size(10);
    for n in [64, 256, 512] {
        let (a, b) = (matrix(n), matrix(n));
        g.bench_function(format!("matmul {n}"), |bench| {
            bench.iter(|| matmul(black_box(&a), black_box(&b)).unwrap())
        });
    }
    for n in [128, 512] {
        let (a, b) = (matrix(n), vector(n));
        g.bench_function(format!("solve {n}"), |bench| {
            bench.iter(|| linalg::solve(black_box(&a), black_box(&b)).unwrap())
        });
    }
    let a = matrix(256);
    g.bench_function("inv 256", |bench| {
        bench.iter(|| linalg::inv(black_box(&a)).unwrap())
    });
    g.bench_function("det 256", |bench| {
        bench.iter(|| linalg::det(black_box(&a)).unwrap())
    });
    let a = matrix(128);
    g.bench_function("svd 128", |bench| {
        bench.iter(|| linalg::svd(black_box(&a), false, true, false).unwrap())
    });
    g.bench_function("eig 128", |bench| {
        bench.iter(|| linalg::eig(black_box(&a)).unwrap())
    });
    g.bench_function("qr 256", |bench| {
        let m = matrix(256);
        bench.iter(|| linalg::qr(black_box(&m), linalg::QrMode::Reduced).unwrap());
    });
    let s = symmetric(256);
    g.bench_function("eigh 256", |bench| {
        bench.iter(|| linalg::eigh(black_box(&s), 'L').unwrap())
    });
    let a = matrix(256);
    let v = vector(1_000_000);
    g.bench_function("sum 1e6", |bench| {
        bench.iter(|| black_box(&v).sum(None).unwrap())
    });
    g.bench_function("mean 1e6", |bench| {
        bench.iter(|| black_box(&v).mean(None).unwrap())
    });
    g.bench_function("cumsum 1e6", |bench| {
        bench.iter(|| black_box(&v).cumsum(None).unwrap())
    });
    g.bench_function("sort 1e6", |bench| {
        bench.iter(|| black_box(&v).sorted(0).unwrap())
    });
    g.bench_function("add 1e6", |bench| {
        bench.iter(|| black_box(&v) + black_box(&v))
    });
    g.bench_function("sin 1e6", |bench| bench.iter(|| sin(black_box(&v))));
    g.bench_function("transpose copy 256", |bench| {
        bench.iter(|| black_box(&a).t().copy())
    });
    g.bench_function("sum axis0 256", |bench| {
        bench.iter(|| black_box(&a).sum(Some(0)).unwrap())
    });
    let (x, y) = (matrix(128), matrix(128));
    g.bench_function("einsum ij,jk->ik 128", |bench| {
        bench.iter(|| einsum("ij,jk->ik", &[black_box(&x), black_box(&y)]).unwrap())
    });
    g.bench_function("dot vectors 1e6", |bench| {
        bench.iter(|| dot(black_box(&v), black_box(&v)).unwrap())
    });
    g.finish();
}

criterion_group!(arrays, benches);
criterion_main!(arrays);
