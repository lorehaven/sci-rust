---
title: Rationale
parent: Performance
nav_order: 4
---

# Rationale

Why the code is the way it is, and why the numbers are what they are. The constraint behind everything: **safe Rust only, no C, no Fortran, no assembly** (`#![forbid(unsafe_code)]`), and, for `lapack-rs`, results identical to the last bit.

## x86-64-v3 for the whole workspace

The default Rust target is baseline x86-64: 128-bit SSE2 vectors and no `lzcnt`/`tzcnt`/`bextr`. Setting `target-cpu=x86-64-v3` in `.cargo/config.toml` lets the auto-vectoriser use 256-bit AVX2 on every `f64`/`f32`/integer loop in the workspace, at no cost in source and with no unsafe code. Rust does not contract `a*b+c` into an FMA by itself, so **floating-point results do not change**; that is what makes it safe for both crates, including the bit-exact one. The price is that the binary does not run on a CPU older than about 2015. This setting is why most elementwise, reduction and broadcast cases are at or above NumPy's speed without any hand-written vector code.

## The `simd` feature

Explicit `std::simd` kernels (nightly only) exist for loops the auto-vectoriser leaves alone, mostly those with a data-dependent pattern. They are behind a feature, and compiled out on stable by `build.rs`, because the committed baseline must be reproducible on the stable compiler CI uses. They change only speed, never results; `tests/test_suite/fastpaths.rs` asserts that.

## Where num-rs wins, and why

| Group | Factor | Reason |
|---|---:|---|
| linalg: `matmul` | up to 12 | a cache-blocked kernel (blocks of `b` stay in cache while rows of `a` stream past) split across threads; the sum for each element is in a fixed order, so the result does not depend on blocking or thread count |
| broadcast | 3 | the broadcast operand is read through stride 0 and not materialised |
| strings | up to 21 | `StringArray` packs the text in one buffer, so `upper`, `add` and the like allocate once per call rather than per element |
| masked arrays | 1.4 (`filled` 2.5) | reductions fill and run on the data slice directly |
| statistics, nanfuncs, random | 1.4 to 1.6 | single pass kernels; the random generators are NumPy's (same bit generators, same ziggurat), written for speed |

## Where it is behind, and why

| Case | Factor | Reason |
|---|---:|---|
| `exp`, `power` | 0.2 to 0.4 | NumPy ships hand-vectorised, runtime-dispatched kernels for these. `num-rs` calls the platform `exp`/`pow` per element, apart from the fast `pow`/`sin`/`cos` in `fastmath.rs`; a vectorised `exp` in safe Rust is the open item |
| `sort`, `partition`, `searchsorted` | 0.3 to 0.4 | NumPy dispatches to a vectorised sort. `num-rs` sorts `f64` by radix sort on the bits (about twice a comparison sort on varied data, threaded for large inputs), with the standard comparison sort when there are few distinct values; both stay behind a vectorised sort, and `partition` and `searchsorted` have no radix path |
| `min`, `max` | 0.33 | NumPy's `min`/`max` reductions are hand-vectorised. NaN must propagate, and the loop that tests it in each element is not turned by the auto-vectoriser into code as tight |
| `take` | 0.31 | a gather through an index array with a bounds check per element |
| FFT of a non-power-of-two length | 0.55 | lengths that are not a power of two go through the recursive mixed-radix transform (primes above 64 through Bluestein); only powers of two use the Stockham autosort FFT, and those are level with NumPy or ahead |
| `polyfit` | 0.52 | a least squares solve through `linalg::lstsq` and so `lapack-rs`; the copies into and out of Fortran layout count at this size |

The honest reading is "level on average, ahead on dense linear algebra and strings, behind on a short list of kernels where NumPy has dedicated SIMD code".

## Threads

The machine in the committed run has 32 hardware threads. `matmul` and the radix sort use scoped threads inside one call, and small inputs stay on the calling thread. NumPy's sort is single-threaded and its `matmul` threads only if its BLAS does, so the comparison favours `num-rs` on a many-core machine and the table should be read with that in mind.

## lapack-rs: bit-exactness first

`lapack-rs` is a line-for-line port, and its contract is that outputs are identical to reference LAPACK to the last bit. That rules out several usual optimisations:

- **Reordering a floating-point sum** (to vectorise it across the reduction, or to block it) changes rounding. `xDOT`, `xNRM2`, `xGEMV` and the factorisations therefore keep the reference's order of operations.
- **FMA** changes rounding; Rust does not contract, and nothing here calls `mul_add` where the reference does not.
- **Threads** are not used: the reference is single-threaded and the Rust must match it.

What remains is what the compiler can do without changing results, and that is the x86-64-v3 setting (wider vectors for loops that are elementwise, such as `xAXPY`, `xSCAL`, `xCOPY`, `xROT`) and ordinary compiler work. The shape of the result follows: BLAS level 1 is faster than Fortran (geometric mean 0.88) and levels 2 and 3 are level with it (1.03, 0.97), while most LAPACK families sit between 1.1 and 1.45. These are the same arithmetic in the same order; the remaining difference was not attributed to a single cause, and the per-routine numbers are in [lapack-rs against Fortran LAPACK](lapack-rs.md).

**Is SIMD applicable to lapack-rs?** The x86-64-v3 build flag: yes, applies and is already in effect. Explicit SIMD: only to loops whose result does not depend on the order of summation (AXPY-like updates, scaling, swaps, copies, rotations). Reductions and the recurrences inside the factorisations cannot be vectorised without breaking the bit-for-bit contract, so a faster `lapack-rs` is a decision to relax that contract for chosen routines, not a missing implementation.
