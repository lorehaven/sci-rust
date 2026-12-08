---
title: Workspace and features
parent: Guides
nav_order: 1
---

# Workspace and features

## The crates

```text
num-core  <-- base-array <-- fortran-array <-- lapack-rs <-- num-rs
                                   ^                           |
                                   +---------------------------+
python-array  (standalone)
```

| Crate | Depends on |
|---|---|
| `num-core` | nothing |
| `base-array` | `num-core` |
| `fortran-array` | `base-array` |
| `python-array` | nothing |
| `lapack-rs` | `fortran-array`, `num-core` |
| `num-rs` | `fortran-array`, `lapack-rs`, `num-core` |

All six are version 0.1.0, edition 2024, MIT. The only external dependencies are dev-only: `rstest` for tests and `criterion` for the `lapack-rs` benchmarks. The libraries themselves have none, which is what "pure Rust" means here: `cargo build` needs only `rustc`.

## Features

The workspace has no Cargo features. There is no explicit SIMD either: `std::simd` and the `std::arch` intrinsics are nightly-only or need `unsafe`, and the crates are stable, safe Rust (`#![forbid(unsafe_code)]`). Speed comes from loops shaped for the compiler's own vectoriser (see x86-64-v3 below) and from algorithms.

## x86-64-v3

`.cargo/config.toml` builds the whole workspace for `x86-64-v3`:

```toml
[target.x86_64-unknown-linux-gnu]
rustflags = ["-C", "target-cpu=x86-64-v3"]
```

x86-64-v3 is AVX2, FMA and BMI2, present in every x86-64 CPU since about 2015 (Haswell, Excavator and later). The default Rust target is the baseline x86-64, which has only 128-bit SSE2; with v3 the loops the compiler auto-vectorises use 256-bit vectors, and `lzcnt`, `tzcnt` and `bextr` become single instructions.

What it does **not** do is change a result. Rust never fuses a multiply and an add into an FMA on its own (it would change rounding), so floating-point output is identical to the baseline build. This is why the setting is safe for `lapack-rs`, whose contract is bit-for-bit agreement with Fortran: see [Rationale](../performance/rationale.md).

To build for another machine set `RUSTFLAGS` (it replaces the config's setting). `RUSTFLAGS=""` builds for the baseline; `RUSTFLAGS="-C target-cpu=native"` for the local CPU. A binary built for v3 fails with an illegal instruction on an older CPU.

## Build, test, lint

```sh
cargo build --workspace
cargo test --workspace
cargo +nightly fmt -p num-rs -p python-array
cargo clippy --workspace --all-targets -- -D warnings
anvil lint --all-targets --deny-warnings
anvil docs check
```

Some tests need external material that is not in the repository (`external/` is ignored): the reference Fortran sources for the LAPACK parity suites, and Python with NumPy for the golden-file generator. They are skipped or driven by the CI scripts in `scripts/`; see [Parity and testing](parity-and-testing.md).

## CI stages

`.conveyor.toml` defines the pipeline. The scripts it calls are in `scripts/`:

| Script | Does |
|---|---|
| `ci-lapack-reference.sh` | builds the reference Fortran LAPACK |
| `ci-lapack-parity.sh` | runs the lapack-rs tests against it |
| `ci-lapack-bench.sh` | runs the Rust-vs-Fortran catalog |
| `ci-numpy-parity.sh` | regenerates and checks the NumPy golden files |
| `ci-numpy-bench.sh` | runs the NumPy-vs-num-rs catalog |
| `ci-python-parity.sh` | checks `python-array` against Python lists |
