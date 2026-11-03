#!/usr/bin/env python3
"""Writes benches/catalog.rs and benches/catalog.py from one list of cases, so that the two sides time the same thing under the
same name: `python3 tools/gen_catalog.py` from num-rs/.

A case is (group, name, size, python expression, rust expression). The expressions use the inputs both files build
(deterministically, from the same formulas): v3 v5 v6 (vectors of 1e3, 1e5, 1e6 floats in -6..6), u3 u5 u6 (positive),
s3 s5 s6 (small), i5 i6 (integers), sorted6, A64 A128 A256 A512 (diagonally dominant matrices), S128 S256 (symmetric
positive definite), T200 (200x50), M1k (1000x1000), nan6 (1e6 floats, a tenth NaN), mk6 (a mask of 1e6, every 7th set), and
r6 (1e6 floats in [0, 1) from a multiplicative hash: all different), and the strings words5 (1e5 words).
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))

C = []


def case(group, name, size, py, rs):
    C.append((group, name, size, py, rs))


for n, tag in ((1000, "3"), (100_000, "5"), (1_000_000, "6")):
    sz = f"{n}"
    case("elementwise", f"add {sz}", n, f"v{tag} + v{tag}", f"&v{tag} + &v{tag}")
    case("elementwise", f"multiply {sz}", n, f"v{tag} * v{tag}", f"&v{tag} * &v{tag}")
    case("elementwise", f"divide {sz}", n, f"v{tag} / u{tag}", f"&v{tag} / &u{tag}")
    case("elementwise", f"sqrt {sz}", n, f"np.sqrt(u{tag})", f"sqrt_f(&u{tag})")
    case("elementwise", f"exp {sz}", n, f"np.exp(s{tag})", f"exp(&s{tag})")
    case("elementwise", f"sin {sz}", n, f"np.sin(v{tag})", f"sin(&v{tag})")
    case("elementwise", f"power {sz}", n, f"np.power(u{tag}, 2.5)", f"power(&u{tag}, &half_pow).unwrap()")
    case("elementwise", f"absolute {sz}", n, f"np.abs(v{tag})", f"absolute(&v{tag})")
    case("elementwise", f"maximum {sz}", n, f"np.maximum(v{tag}, u{tag})", f"maximum(&v{tag}, &u{tag}).unwrap()")
    case("elementwise", f"clip {sz}", n, f"np.clip(v{tag}, -3.0, 3.0)", f"clip(&v{tag}, &-3.0, &3.0)")
case("elementwise", "power arrays 1000000", 1_000_000, "np.power(u6, s6)", "power(&u6, &s6).unwrap()")
case("elementwise", "add astype f32 1000000", 1_000_000, "v6.astype(np.float32)", "v6.astype::<f32>().unwrap()")
case("elementwise", "isnan 1000000", 1_000_000, "np.isnan(nan6)", "isnan(&nan6)")
case("broadcast", "add (1000,1000)+(1000,) ", 1_000_000, "M1k + v3", "&M1k + &v3")
case("broadcast", "multiply (1000,1)*(1,1000)", 1_000_000, "v3[:, None] * v3[None, :]",
     "&v3.reshape(&[1000, 1]).unwrap() * &v3.reshape(&[1, 1000]).unwrap()")

for n, tag in ((100_000, "5"), (1_000_000, "6")):
    case("reductions", f"sum {n}", n, f"v{tag}.sum()", f"v{tag}.sum(None).unwrap()")
    case("reductions", f"mean {n}", n, f"v{tag}.mean()", f"v{tag}.mean(None).unwrap()")
    case("reductions", f"var {n}", n, f"v{tag}.var()", f"v{tag}.var(None).unwrap()")
    case("reductions", f"std {n}", n, f"v{tag}.std()", f"std(&v{tag}, None, 0).unwrap()")
    case("reductions", f"min {n}", n, f"v{tag}.min()", f"v{tag}.min(None).unwrap()")
    case("reductions", f"max {n}", n, f"v{tag}.max()", f"v{tag}.max(None).unwrap()")
    case("reductions", f"argmax {n}", n, f"v{tag}.argmax()", f"v{tag}.argmax(None).unwrap()")
    case("reductions", f"cumsum {n}", n, f"v{tag}.cumsum()", f"v{tag}.cumsum(None).unwrap()")
    case("reductions", f"any {n}", n, f"(v{tag} > 100).any()", f"greater(&v{tag}, &hundred).unwrap().any(None).unwrap()")
case("reductions", "sum axis0 1000x1000", 1_000_000, "M1k.sum(axis=0)", "M1k.sum(Some(0)).unwrap()")
case("reductions", "sum axis1 1000x1000", 1_000_000, "M1k.sum(axis=1)", "M1k.sum(Some(1)).unwrap()")
case("reductions", "mean axis0 1000x1000", 1_000_000, "M1k.mean(axis=0)", "M1k.mean(Some(0)).unwrap()")
case("reductions", "max axis1 1000x1000", 1_000_000, "M1k.max(axis=1)", "M1k.max(Some(1)).unwrap()")

for n, tag in ((100_000, "5"), (1_000_000, "6")):
    case("sorting", f"sort {n}", n, f"np.sort(v{tag})", f"v{tag}.sorted(0).unwrap()")
    case("sorting", f"argsort {n}", n, f"np.argsort(v{tag})", f"v{tag}.argsort(0).unwrap()")
case("sorting", "sort random 1000000", 1_000_000, "np.sort(r6)", "r6.sorted(0).unwrap()")
case("sorting", "unique 100000 ints", 100_000, "np.unique(i5)", "unique(&i5)")
case("sorting", "searchsorted 100000 in 1000000", 100_000, "np.searchsorted(sorted6, v5)", "sorted6.searchsorted(&v5, false).unwrap()")
case("sorting", "partition 1000000", 1_000_000, "np.partition(v6, 500000)", "v6.partition(500_000, 0).unwrap()")

for n in (64, 256, 512):
    case("linalg", f"matmul {n}", n, f"A{n} @ A{n}", f"matmul(&A{n}, &A{n}).unwrap()")
case("linalg", "dot vectors 1000000", 1_000_000, "np.dot(v6, v6)", "dot(&v6, &v6).unwrap()")
for n in (128, 512):
    case("linalg", f"solve {n}", n, f"np.linalg.solve(A{n}, b{n})", f"linalg::solve(&A{n}, &b{n}).unwrap()")
for n in (128, 256):
    case("linalg", f"inv {n}", n, f"np.linalg.inv(A{n})", f"linalg::inv(&A{n}).unwrap()")
case("linalg", "det 256", 256, "np.linalg.det(A256)", "linalg::det(&A256).unwrap()")
case("linalg", "svd 128", 128, "np.linalg.svd(A128, full_matrices=False)", "linalg::svd(&A128, false, true, false).unwrap()")
case("linalg", "eig 128", 128, "np.linalg.eig(A128)", "linalg::eig(&A128).unwrap()")
case("linalg", "qr 256", 256, "np.linalg.qr(A256)", "linalg::qr(&A256, linalg::QrMode::Reduced).unwrap()")
case("linalg", "eigh 256", 256, "np.linalg.eigh(S256)", "linalg::eigh(&S256, 'L').unwrap()")
case("linalg", "cholesky 256", 256, "np.linalg.cholesky(S256)", "linalg::cholesky(&S256, false).unwrap()")
case("linalg", "lstsq 200x50", 200, "np.linalg.lstsq(T200, bT, rcond=None)", "linalg::lstsq(&T200, &bT, None).unwrap()")
case("linalg", "pinv 128", 128, "np.linalg.pinv(A128)", "linalg::pinv(&A128, None, false).unwrap()")
case("linalg", "norm 1000000", 1_000_000, "np.linalg.norm(v6)", "linalg::norm(&v6, None, None, false).unwrap()")
case("linalg", "einsum ij,jk->ik 128", 128, "np.einsum('ij,jk->ik', A128, A128)", "einsum(\"ij,jk->ik\", &[&A128, &A128]).unwrap()")
case("linalg", "einsum trace ii 1000", 1000, "np.einsum('ii', M1k)", "einsum(\"ii\", &[&M1k]).unwrap()")

case("fft", "fft 1024", 1024, "np.fft.fft(v3[:1024] if False else v5[:1024])", "fft::fft(&v5.slice(&[Idx::range(0, 1024)]).unwrap().copy(), None, -1, fft::Norm::Backward).unwrap()")
case("fft", "fft 65536", 65_536, "np.fft.fft(v5[:65536])", "fft::fft(&v5.slice(&[Idx::range(0, 65_536)]).unwrap().copy(), None, -1, fft::Norm::Backward).unwrap()")
case("fft", "fft 1048576", 1_048_576, "np.fft.fft(v7)", "fft::fft(&v7, None, -1, fft::Norm::Backward).unwrap()")
case("fft", "rfft 1048576", 1_048_576, "np.fft.rfft(v7)", "fft::rfft(&v7, None, -1, fft::Norm::Backward).unwrap()")
case("fft", "fft2 256x256", 65_536, "np.fft.fft2(A256)", "fft::fft2(&A256, None, None, fft::Norm::Backward).unwrap()")
case("fft", "fft 1000 (not a power of two)", 1000, "np.fft.fft(v3)", "fft::fft(&v3, None, -1, fft::Norm::Backward).unwrap()")

case("manipulation", "transpose copy 1000x1000", 1_000_000, "M1k.T.copy()", "M1k.t().copy()")
case("manipulation", "concatenate 2x1000000", 2_000_000, "np.concatenate([v6, v6])", "concatenate(&[&v6, &v6], 0).unwrap()")
case("manipulation", "stack 2x1000000", 2_000_000, "np.stack([v6, v6])", "stack(&[&v6, &v6], 0).unwrap()")
case("manipulation", "tile 1000 x 100", 100_000, "np.tile(v3, 100)", "tile(&v3, &[100])")
case("manipulation", "repeat 100000 x 5", 500_000, "np.repeat(v5, 5)", "repeat(&v5, 5, None).unwrap()")
case("manipulation", "flip 1000000", 1_000_000, "np.flip(v6).copy()", "flip(&v6, None).unwrap().copy()")
case("manipulation", "roll 1000000", 1_000_000, "np.roll(v6, 1234)", "roll(&v6, 1234, None).unwrap()")
case("manipulation", "take 100000 of 1000000", 100_000, "np.take(v6, idx5)", "v6.take(&idx5, None).unwrap()")
case("manipulation", "boolean mask 1000000", 1_000_000, "v6[mk6]", "v6.compress(&mk6, None).unwrap()")
case("manipulation", "where 1000000", 1_000_000, "np.where(v6 > 0, v6, 0.0)", "r#where(&greater(&v6, &zero).unwrap(), &v6, &zero).unwrap()")
case("manipulation", "reshape copy 1000x1000 -> 500x2000", 1_000_000, "M1k.T.reshape(500, 2000)", "M1k.t().reshape(&[500, 2000]).unwrap()")

case("statistics", "median 1000000", 1_000_000, "np.median(v6)", "median(&v6, None).unwrap()")
case("statistics", "percentile 1000000", 1_000_000, "np.percentile(v6, 90)", "percentile(&v6, &q90, None, QuantileMethod::Linear).unwrap()")
case("statistics", "cov 100x10000", 1_000_000, "np.cov(R100)", "cov(&R100, None, true, false, None, None, None).unwrap()")
case("statistics", "corrcoef 100x10000", 1_000_000, "np.corrcoef(R100)", "corrcoef(&R100, None, true).unwrap()")
case("statistics", "histogram 1000000 100 bins", 1_000_000, "np.histogram(v6, bins=100)", "histogram(&v6, &Bins::Count(100), None).unwrap()")
case("statistics", "bincount 1000000", 1_000_000, "np.bincount(i6)", "bincount(&i6, 0).unwrap()")

case("random", "default_rng random 1000000", 1_000_000, "rng.random(1_000_000)", "rng.random(&[1_000_000])")
case("random", "default_rng standard_normal 1000000", 1_000_000, "rng.standard_normal(1_000_000)", "rng.standard_normal(&[1_000_000])")
case("random", "default_rng integers 1000000", 1_000_000, "rng.integers(0, 1000, 1_000_000)", "rng.integers::<i64>(0, 1000, &[1_000_000], false).unwrap()")
case("random", "RandomState rand 1000000", 1_000_000, "rs.random_sample(1_000_000)", "rs.random_sample(&[1_000_000])")
case("random", "RandomState randn 1000000", 1_000_000, "rs.standard_normal(1_000_000)", "rs.standard_normal(&[1_000_000])")
case("random", "default_rng permutation 100000", 100_000, "rng.permutation(100_000)", "rng.permutation(100_000)")

case("polynomial", "polyval deg 5, 1000000", 1_000_000, "np.polyval(c5, v6)", "polyval(&c5, &v6)")
case("polynomial", "polyfit deg 5, 10000", 10_000, "np.polyfit(x4, y4, 5)", "polyfit(&x4, &y4, 5, None, None, None).unwrap()")

case("nanfuncs", "nansum 1000000", 1_000_000, "np.nansum(nan6)", "nansum(&nan6, None).unwrap()")
case("nanfuncs", "nanmean 1000000", 1_000_000, "np.nanmean(nan6)", "nanmean(&nan6, None).unwrap()")
case("nanfuncs", "nanmax 1000000", 1_000_000, "np.nanmax(nan6)", "nanmax(&nan6, None).unwrap()")

case("ma", "sum 1000000 masked", 1_000_000, "ma6.sum()", "ma6.sum(None).unwrap()")
case("ma", "mean 1000000 masked", 1_000_000, "ma6.mean()", "ma6.mean(None).unwrap()")
case("ma", "add 1000000 masked", 1_000_000, "ma6 + ma6", "(&ma6 + &ma6).unwrap()")
case("ma", "sqrt 1000000 masked", 1_000_000, "np.ma.sqrt(ma6)", "ma::sqrt(&ma6).unwrap()")
case("ma", "divide 1000000 masked", 1_000_000, "ma6 / ma6", "(&ma6 / &ma6).unwrap()")
case("ma", "filled 1000000 masked", 1_000_000, "ma6.filled(0.0)", "ma6.filled(Some(0.0))")

case("strings", "strings.upper 100000", 100_000, "np.strings.upper(words5)", "words5p.upper()")
case("strings", "strings.find 100000", 100_000, "np.strings.find(words5, 'ab')", "words5p.find(\"ab\", 0, None)")
case("strings", "strings.add 100000", 100_000, "np.strings.add(words5, words5)", "words5p.add(&words5p).unwrap()")

case("strings", "strings.strip 100000", 100_000, "np.strings.strip(words5)", "words5p.strip(None)")
case("strings", "strings.replace 100000", 100_000, "np.strings.replace(words5, 'Xy', 'Z')", "words5p.replace(\"Xy\", \"Z\", -1)")
case("strings", "strings.isalpha 100000", 100_000, "np.strings.isalpha(words5)", "words5p.isalpha()")
case("strings", "strings.count 100000", 100_000, "np.strings.count(words5, '1')", "words5p.count(\"1\", 0, None)")
case("strings", "strings.center 100000", 100_000, "np.strings.center(words5, 12, '*')", "words5p.center(12, \"*\").unwrap()")
case("strings", "strings.startswith 100000", 100_000, "np.strings.startswith(words5, 'ab')", "words5p.startswith(\"ab\")")

assert len({c[1] for c in C}) == len(C), "case names must be unique"

# ----------------------------------------------------------------------------------------------------------- python

PY_HEAD = '''#!/usr/bin/env python3
"""The NumPy side of the catalog: times the cases of benches/catalog.rs (generated by tools/gen_catalog.py - do not edit) on
the same inputs and writes `case<TAB>group<TAB>size<TAB>numpy_ns` (nanoseconds per call, the median of the samples).

    python3 benches/catalog.py [--filter a/b/c] [--out catalog_numpy.tsv]
"""
import argparse
import sys
import time

import numpy as np

SAMPLES = 9
TARGET_NS = 2_000_000  # a sample runs the case for at least this long


def vector(n):
    return ((np.arange(n) * 7) % 13).astype(float) - 6.0


def matrix(n):
    i, j = np.indices((n, n))
    base = ((i * 31 + j * 17) % 23) / 23.0 - 0.5
    return np.where(i == j, base + n, base)


def sym(n):
    m = matrix(n)
    return m + m.T


v3, v5, v6, v7 = vector(1000), vector(100_000), vector(1_000_000), vector(1 << 20)
u3, u5, u6 = v3 + 10.0, v5 + 10.0, v6 + 10.0
s3, s5, s6 = v3 / 10.0, v5 / 10.0, v6 / 10.0
i5 = (np.arange(100_000) * 7919) % 1000
i6 = (np.arange(1_000_000) * 7919) % 1000
sorted6 = np.sort(v6)
r6 = ((np.arange(1_000_000, dtype=np.uint64) * np.uint64(2654435761)) % np.uint64(4294967296)).astype(float) / 4294967296.0
A64, A128, A256, A512 = matrix(64), matrix(128), matrix(256), matrix(512)
S128, S256 = sym(128), sym(256)
b128, b512 = vector(128), vector(512)
T200 = matrix(200)[:, :50].copy()
bT = vector(200)
M1k = matrix(1000)
nan6 = v6.copy()
nan6[::10] = np.nan
mk6 = (np.arange(1_000_000) % 7) == 0
hundred = 100.0
R100 = (matrix(1000)[:100, :].copy() if False else np.tile(matrix(100), (1, 100)) + np.arange(10_000).reshape(1, -1) % 5)
idx5 = (np.arange(100_000) * 31) % 1_000_000
c5 = np.array([0.5, -1.0, 2.0, 0.25, -0.75, 1.0])
x4 = np.linspace(-1.0, 1.0, 10_000)
y4 = np.sin(3.0 * x4) + 0.1 * np.cos(17.0 * x4)
words5 = np.array([("ab" if k % 3 == 0 else "Xy") + str(k % 97) for k in range(100_000)])
ma6 = np.ma.array(v6, mask=mk6)
rng = np.random.default_rng(1)
rs = np.random.RandomState(1)
'''

PY_TAIL = '''

def median_ns(fn):
    fn()
    t0 = time.perf_counter_ns()
    fn()
    est = max(time.perf_counter_ns() - t0, 1)
    iters = max(1, min(1000, TARGET_NS // est))
    samples = []
    for _ in range(SAMPLES):
        t0 = time.perf_counter_ns()
        for _ in range(iters):
            fn()
        samples.append((time.perf_counter_ns() - t0) / iters)
    return sorted(samples)[len(samples) // 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--filter", default="")
    ap.add_argument("--out", default="-")
    args = ap.parse_args()
    wanted = [f for f in args.filter.split("/") if f]
    out = sys.stdout if args.out == "-" else open(args.out, "w")
    for group, name, size, fn in CASES:
        if wanted and not any(w in name or w == group for w in wanted):
            continue
        try:
            ns = median_ns(fn)
            out.write(f"{name}\\t{group}\\t{size}\\t{ns:.1f}\\n")
        except Exception as e:  # noqa: BLE001 - a case that NumPy cannot run is reported, not fatal
            out.write(f"{name}\\t{group}\\t{size}\\tfailed: {type(e).__name__}\\n")
        out.flush()


if __name__ == "__main__":
    main()
'''

with open(os.path.join(HERE, "..", "benches", "catalog.py"), "w") as f:
    f.write(PY_HEAD)
    f.write("\nCASES = [\n")
    for group, name, size, py, rs_ in C:
        f.write(f"    ({group!r}, {name!r}, {size}, lambda: {py}),\n")
    f.write("]\n")
    f.write(PY_TAIL)

# ------------------------------------------------------------------------------------------------------------ rust

RS_HEAD = '''//! The Rust side of the catalog: times the cases of benches/catalog.py (generated by tools/gen_catalog.py - do not edit) on
//! the same inputs and writes `case<TAB>group<TAB>size<TAB>rust_ns` (nanoseconds per call, the median of the samples).
//!
//! `cargo bench -p num-rs --bench catalog -- [--filter a/b/c] [--out catalog_rust.tsv]`

#![allow(non_snake_case, unused_variables, clippy::all)]

use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

use num_rs::fft;
use num_rs::ma;
use num_rs::prelude::*;
use num_rs::random::{RandomState, default_rng};
use num_rs::strings;
use num_rs::{QuantileMethod, einsum, linalg};

const SAMPLES: usize = 9;
const TARGET_NS: f64 = 2_000_000.0;

fn vector(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n], |ix| ((ix[0] * 7) % 13) as f64 - 6.0)
}

fn matrix(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n, n], |ix| {
        let (i, j) = (ix[0], ix[1]);
        let base = ((i * 31 + j * 17) % 23) as f64 / 23.0 - 0.5;
        if i == j { base + n as f64 } else { base }
    })
}

fn sym(n: usize) -> NdArray<f64> {
    let m = matrix(n);
    &m + &m.t()
}

fn sqrt_f(x: &NdArray<f64>) -> NdArray<f64> {
    x.map(|v| v.sqrt())
}

fn median_ns(mut f: impl FnMut()) -> f64 {
    f();
    let t0 = Instant::now();
    f();
    let est = (t0.elapsed().as_nanos() as f64).max(1.0);
    let iters = ((TARGET_NS / est) as usize).clamp(1, 1000);
    let mut samples = Vec::with_capacity(SAMPLES);
    for _ in 0..SAMPLES {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        samples.push(t0.elapsed().as_nanos() as f64 / iters as f64);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    samples[SAMPLES / 2]
}

fn main() {
    let mut filter = String::new();
    let mut out_path = String::from("-");
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--filter" => filter = args.next().unwrap_or_default(),
            "--out" => out_path = args.next().unwrap_or_default(),
            _ => {}
        }
    }
    let wanted: Vec<&str> = filter.split('/').filter(|s| !s.is_empty()).collect();
    let mut out: Box<dyn Write> = if out_path == "-" {
        Box::new(std::io::stdout())
    } else {
        Box::new(std::fs::File::create(&out_path).expect("cannot create the output file"))
    };
    let selected = |name: &str, group: &str| wanted.is_empty() || wanted.iter().any(|w| name.contains(w) || *w == group);

    let (v3, v5, v6, v7) = (vector(1000), vector(100_000), vector(1_000_000), vector(1 << 20));
    let (u3, u5, u6) = (v3.map(|v| v + 10.0), v5.map(|v| v + 10.0), v6.map(|v| v + 10.0));
    let (s3, s5, s6) = (v3.map(|v| v / 10.0), v5.map(|v| v / 10.0), v6.map(|v| v / 10.0));
    let i5 = NdArray::from_fn(&[100_000], |ix| ((ix[0] * 7919) % 1000) as i64);
    let i6 = NdArray::from_fn(&[1_000_000], |ix| ((ix[0] * 7919) % 1000) as i64);
    let sorted6 = v6.sorted(0).unwrap();
    let r6 = NdArray::from_fn(&[1_000_000], |ix| ((ix[0] as u64 * 2_654_435_761) % 4_294_967_296) as f64 / 4_294_967_296.0);
    let (A64, A128, A256, A512) = (matrix(64), matrix(128), matrix(256), matrix(512));
    let (S128, S256) = (sym(128), sym(256));
    let (b128, b512) = (vector(128), vector(512));
    let T200 = matrix(200).slice(&[Idx::all(), Idx::range(0, 50)]).unwrap().copy();
    let bT = vector(200);
    let M1k = matrix(1000);
    let nan6 = NdArray::from_fn(&[1_000_000], |ix| if ix[0] % 10 == 0 { f64::NAN } else { ((ix[0] * 7) % 13) as f64 - 6.0 });
    let mk6: Vec<bool> = (0..1_000_000).map(|i| i % 7 == 0).collect();
    let q90 = NdArray::from_vec(vec![90.0], &[]).unwrap();
    let hundred = NdArray::from_vec(vec![100.0], &[]).unwrap();
    let zero = NdArray::from_vec(vec![0.0], &[]).unwrap();
    let half_pow = NdArray::from_vec(vec![2.5], &[]).unwrap();
    let R100 = NdArray::from_fn(&[100, 10_000], |ix| {
        let (i, j) = (ix[0], ix[1]);
        let base = ((i * 31 + (j % 100) * 17) % 23) as f64 / 23.0 - 0.5;
        (if i == j % 100 { base + 100.0 } else { base }) + (j % 5) as f64
    });
    let idx5: Vec<isize> = (0..100_000).map(|i| ((i * 31) % 1_000_000) as isize).collect();
    let c5 = NdArray::from_values(vec![0.5, -1.0, 2.0, 0.25, -0.75, 1.0]);
    let x4 = NdArray::from_fn(&[10_000], |ix| -1.0 + 2.0 * ix[0] as f64 / 9_999.0);
    let y4 = x4.map(|&x| (3.0 * x).sin() + 0.1 * (17.0 * x).cos());
    let words: Vec<String> = (0..100_000).map(|k| format!("{}{}", if k % 3 == 0 { "ab" } else { "Xy" }, k % 97)).collect();
    let words5 = strings::str_array(&words);
    let words5p = strings::StringArray::from_array(&words5);
    let ma6 = ma::MaskedArray::new(v6.copy(), Some(NdArray::from_vec(mk6.clone(), &[1_000_000]).unwrap())).unwrap();
    let mut rng = default_rng(Some(1));
    let mut rs = RandomState::new(1).unwrap();

    macro_rules! run {
        ($group:expr, $name:expr, $size:expr, $e:expr) => {
            if selected($name, $group) {
                let ns = median_ns(|| {
                    black_box($e);
                });
                writeln!(out, "{}\\t{}\\t{}\\t{:.1}", $name, $group, $size, ns).unwrap();
                out.flush().unwrap();
            }
        };
    }

'''

with open(os.path.join(HERE, "..", "benches", "catalog.rs"), "w") as f:
    f.write(RS_HEAD)
    for group, name, size, py, rs_ in C:
        f.write(f'    run!("{group}", "{name}", {size}, {rs_});\n')
    f.write("}\n")
print(len(C), "cases")
