---
title: The unsafe feature
parent: Performance
nav_order: 6
---

# The `unsafe` feature, measured

The committed timings of the other pages are the **default** build: stable Rust, `#![forbid(unsafe_code)]`. This page is the same catalogs run with the opt-in `unsafe` feature of [Workspace and features](../guides/workspace-and-features.md) (`--features num-core/unsafe,lapack-rs/unsafe,num-rs/unsafe,sci-rs/unsafe`) on the same machine, an idle Ryzen 9 9950X (16 cores, AVX-512), one after the other. The raw timings are `lapack-rs/perf/unsafe_raw.tsv`, `num-rs/perf/unsafe_catalog_rust.tsv` and `sci-rs/perf/unsafe_catalog_rust.tsv`.

What the feature does: kernels also compiled for AVX-512 and picked at run time (`num_core::simd::wide`), a pool of parked worker threads with lower size thresholds for threading (`num-rs`), a transposed copy that does not zero its output first, and a prefetch hint in `gbmv`. It changes nothing where a call is too small, too serial or too memory-bound to gain: **the gain is several times for the elementwise transcendental functions on 100 000 values and up, and nothing for most of the rest.**

How to read the tables: *gain* is the default build's time divided by the `unsafe` build's, so above 1 `unsafe` is faster. Cases under 20 ns are left out.

* The gains on the elementwise kernels, the sorts and the medians are the feature's: the AVX-512 copies and the threads.
* The cases listed as slower are, with few exceptions, code that the feature does not touch at all (`cluster.whiten`, `procrustes`, `solve_toeplitz`, `strings.upper`, the `add` of two large arrays). Their timings move by 20 to 40% between two builds of the same source, because the compiler lays the code and the data out differently; a case that is the same instructions in both builds (checked with `valgrind --tool=callgrind` on `clauu2`: 337.7 and 328.1 million) can still differ by that much. Treat a ratio inside 0.75 to 1.3 on these as no change.
* The `lapack-rs` column compares the final default build with an `unsafe` build made earlier in the same session, before one small change to the default build (`axpy_sub` no longer inlined). In `lapack-rs` the feature touches the matrix products (`gemm`) and `gbmv` only: the other large gains in that table (`chetri_rook`, `chptri`, `clatm5`, and so on) are the default build's slower layout of those routines against an `unsafe` build that happens to be laid out like the baseline, and are not a gain of the feature.

## lapack-rs

2154 cases timed in both builds (those under 20 ns are left out, as their ratio only measures the timing loop). Geometric mean of the gain: **1.02x**; 208 cases are more than 10% faster with `unsafe`, 33 more than 10% slower.

| case | default | `unsafe` | gain |
|---|---:|---:|---:|
| cgemm (n=200) | 857 µs | 391 µs | 2.19x |
| clatm5 (n=128) | 1.1 ms | 535 µs | 2.05x |
| zpbequ (n=128) | 843 ns | 500 ns | 1.68x |
| clarzb (n=128) | 800 µs | 479 µs | 1.67x |
| cgemqrt (n=128) | 336 µs | 212 µs | 1.59x |
| clamtsqr (n=128) | 330 µs | 213 µs | 1.55x |
| cgemqr (n=128) | 333 µs | 218 µs | 1.53x |
| cungtsqr (n=128) | 338 µs | 221 µs | 1.53x |
| chetri_rook (n=128) | 311 µs | 204 µs | 1.52x |
| cgemlq (n=128) | 340 µs | 224 µs | 1.51x |
| chptri (n=128) | 303 µs | 206 µs | 1.47x |
| cunmrz (n=128) | 217 µs | 148 µs | 1.46x |

The cases that are slower with `unsafe` (mostly code the feature does not touch, where the two builds are laid out differently):

| case | default | `unsafe` | gain |
|---|---:|---:|---:|
| zlar1v (n=128) | 64.8 ns | 94.4 ns | 0.69x |
| zlange (n=128) | 67.2 µs | 88.1 µs | 0.76x |
| dtbmv (n=1000) | 9.34 µs | 12.1 µs | 0.77x |
| ctgevc (n=64) | 66 µs | 85.2 µs | 0.78x |
| zuncsd2by1 (n=128) | 261 ns | 331 ns | 0.79x |
| spftrs (n=128) | 21.7 µs | 26.6 µs | 0.82x |

## num-rs

806 cases timed in both builds (those under 20 ns are left out, as their ratio only measures the timing loop). Geometric mean of the gain: **1.10x**; 151 cases are more than 10% faster with `unsafe`, 39 more than 10% slower.

| case | default | `unsafe` | gain |
|---|---:|---:|---:|
| sin f32 1000000 | 403 µs | 53.8 µs | 7.49x |
| log f32 1000000 | 365 µs | 54.8 µs | 6.66x |
| arctan 100000 | 108 µs | 18.1 µs | 5.96x |
| angle c128 100000 | 163 µs | 29.4 µs | 5.55x |
| log10 100000 | 147 µs | 26.8 µs | 5.49x |
| cos 100000 | 143 µs | 26.7 µs | 5.36x |
| tan 100000 | 145 µs | 27.9 µs | 5.22x |
| log2 100000 | 139 µs | 26.7 µs | 5.21x |
| cbrt 1000000 | 686 µs | 137 µs | 5.01x |
| log1p 100000 | 128 µs | 26.8 µs | 4.79x |
| expm1 100000 | 104 µs | 22.2 µs | 4.67x |
| median axis1 1000x1000 | 1.06 ms | 233 µs | 4.55x |

The cases that are slower with `unsafe` (mostly code the feature does not touch, where the two builds are laid out differently):

| case | default | `unsafe` | gain |
|---|---:|---:|---:|
| nanmin 1000 | 68.6 ns | 89.1 ns | 0.77x |
| nanmax 1000 | 69.6 ns | 89.1 ns | 0.78x |
| add 1000000 | 99.3 µs | 124 µs | 0.80x |
| multiply 1000000 | 99.6 µs | 124 µs | 0.80x |
| nonzero 1000000 | 378 µs | 469 µs | 0.81x |
| flatnonzero 1000000 | 379 µs | 469 µs | 0.81x |

## sci-rs

447 cases timed in both builds (those under 20 ns are left out, as their ratio only measures the timing loop). Geometric mean of the gain: **1.01x**; 23 cases are more than 10% faster with `unsafe`, 18 more than 10% slower.

| case | default | `unsafe` | gain |
|---|---:|---:|---:|
| stats.norm.ppf 1e5 | 1.38 ms | 707 µs | 1.95x |
| special.softmax 1e5 | 94.4 µs | 54.1 µs | 1.75x |
| spatial.pdist 500x3 | 46.9 µs | 27.6 µs | 1.70x |
| spatial.pdist euclidean 2000x3 | 733 µs | 446 µs | 1.64x |
| spatial.cdist euclidean 500x400 | 80 µs | 55.9 µs | 1.43x |
| spatial.pdist chebyshev 1000x10 | 394 µs | 291 µs | 1.35x |
| linalg.lu_factor 500 | 1.96 ms | 1.58 ms | 1.24x |
| linalg.det 500 | 1.98 ms | 1.61 ms | 1.23x |
| special.softmax 1e6 | 1 ms | 828 µs | 1.21x |
| linalg.solve 500 | 1.99 ms | 1.66 ms | 1.20x |
| spatial.ConvexHull 1e4 | 219 µs | 184 µs | 1.19x |
| stats.f_oneway 1e4 | 28 µs | 24.2 µs | 1.16x |

The cases that are slower with `unsafe` (mostly code the feature does not touch, where the two builds are laid out differently):

| case | default | `unsafe` | gain |
|---|---:|---:|---:|
| cluster.whiten 1e5 | 1.65 ms | 2.63 ms | 0.63x |
| spatial.pdist correlation 1000x10 | 606 µs | 957 µs | 0.63x |
| spatial.procrustes 1000x3 | 65.4 µs | 93.6 µs | 0.70x |
| spatial.pdist cosine 1000x10 | 904 µs | 1.2 ms | 0.76x |
| linalg.solve_toeplitz 5000 | 17.5 ms | 22 ms | 0.79x |
| linalg.solve_toeplitz 1000 | 703 µs | 875 µs | 0.80x |

