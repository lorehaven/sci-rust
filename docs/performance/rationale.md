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

**Status.** Measured on the same machine, the feature builds and passes every test, but it is no faster than the stable build any more: the plain loops of the stable kernels (`min`/`max`, the table `exp`, `power` in two loops, the batched `searchsorted`) compile to the same 256-bit code, and the older explicit kernels for `exp`, `pow` and `min`/`max` measured the same or slightly slower (`min`/`max` 0.85 against 1.0, `take` and `power` of two arrays within noise). It is kept for kernels that the auto-vectoriser cannot produce, such as a vectorised sort, and is not part of the committed baseline.

## Where num-rs wins, and why

| Group | Factor | Reason |
|---|---:|---|
| linalg: `matmul` | up to 12 | a cache-blocked kernel (blocks of `b` stay in cache while rows of `a` stream past) split across threads; the sum for each element is in a fixed order, so the result does not depend on blocking or thread count |
| broadcast | 3 | the broadcast operand is read through stride 0 and not materialised |
| strings | 0.9 to 24 | `StringArray` packs the text in one buffer, so `upper`, `add` and the like allocate once per call rather than per element |
| masked arrays | 2.0 (`add` 4.5, `filled` 2.3) | reductions fill and run on the data slice directly |
| statistics, nanfuncs, random | 1.5 to 1.7 | single pass kernels; the random generators are NumPy's (same bit generators, same ziggurat), written for speed |

## Where it is behind, and why

| Case | Factor | Reason |
|---|---:|---|
| `exp` | 0.65 to 1.0 (0.73 for a million values) | NumPy ships a hand-vectorised, runtime-dispatched kernel. `num-rs` has a table kernel (`fastmath::exp_into`: reduction to 1/32 of an octave, a lookup of 2^(j/32), a polynomial of degree six, fused multiply-adds where the build has them) that the compiler vectorises over blocks of 256 values with AVX2 gathers, after a first loop that only looks for an argument outside the series' range (such a block goes to the C library), and converts the input block by block so that the result is the only large allocation. `exp` from 0.21 to 0.63 came from this, the block-wise conversion and the removal of two copies of the input |
| `power` of 1000 or 100,000 values | 0.69 to 0.97 | the logarithm as two doubles (a division in it), then the exponential by table, in two vectorised loops over blocks, on the calling thread: the arithmetic costs more than NumPy's hand-vectorised kernel, and a thread does not pay for itself on so little work |
| `sort`, `partition` of random values | 0.76 (data with a handful of distinct values: 1.3 to 6) | NumPy dispatches to a vectorised sort (about 0.75 ms for a million values, with the copy). `num-rs` sorts `f64` by three radix passes on the top 33 bits and a short sort of the runs that tie, dealt to up to 16 threads in ranges cut at sampled quantiles, with the scratch arrays kept in a pool; data with a handful of distinct values are counted in one pass by a collision-free hash, on several threads for large arrays, straight into the new array (the sample that finds them is taken at pseudo-random places: a fixed stride saw one value of data that repeats with a period dividing it). The threads are the limit, see below. `partition` is a full sort |
| FFT of a length that is not a power of two | 1.4 for 1000 (smooth lengths); lengths with a large prime factor go through Bluestein or the recursive transform and were not remeasured | lengths that are not a power of two go through the recursive mixed-radix transform (primes above 64 through Bluestein); only powers of two use the Stockham autosort FFT, and those are level with NumPy or ahead |
| `cumsum` of a million values | 0.8 | a running sum is a chain of dependent additions, which NumPy and `num-rs` both run one element at a time; the remaining difference is the 8 MB result array |

## Where threads help, and where they cannot

The kernels whose arithmetic is heavy are split among threads (`parallel::fill_parallel`; the output is cut into disjoint parts, so no `unsafe`): `power` of a million values goes from 2.8 ms on one thread to 0.85 ms on sixteen, which is where it passes NumPy (1.6 ms). Two things keep the same trick from helping the lighter kernels, and from taking sorting further:

- **Wider vectors.** A build for `x86-64-v4` (AVX-512) was measured: `isnan` and `any` gain (0.7 to 0.96 and 0.87 to 1.25), `exp`, `sort` and `power` do not, because the compiler keeps 256-bit vectors. Choosing it would make the crates fail on CPUs without AVX-512, so the workspace stays at `x86-64-v3`; a runtime choice between kernels needs `unsafe`.
- **Fresh memory.** The first touch of every page of a new 8 MB array costs about 0.3 ms on one thread and about 0.5 to 0.6 ms when several threads fault at once (measured: filling a new array takes 325 µs on one thread, 644 µs on eight). `exp` of a million values is at that floor, and NumPy's own result array pays the same.
- **Starting threads.** A scoped thread costs about ten microseconds to start, 135 µs for sixteen, and the cores of a machine that is not busy are idle and slow to reach full clock, so a burst of 100 µs to 1 ms of work on many cores does not run at the speed of one core that is already warm. A sort has two such bursts (deal, then sort). A pool of waiting threads would remove the starts, but it needs `unsafe` to lend borrowed slices to threads that outlive the call.

Since the first baseline of this book: `einsum` of a trace from 0.50 to 1.9 (the strided sum of the diagonal is kept out of line: inlined into the general loop nest the compiler made it six times slower, 2.2 µs for 1000 elements against 0.4 µs); `polyfit` from 0.50 to 2.4 (the Vandermonde matrix and its scaling on plain slices, not element lookups), FFT of length 1000 from 0.55 to 1.4 (radix 2, 3 and 5 stages on whole runs, as the radix 4 stage already was), `histogram` of a million values into equal bins from 0.77 to 1.8 (the bin is computed and settled against the edges instead of searched); `mean` from 0.75 to 1.65 (no second pass through a closure), `add astype f32` from 0.55 to 1.24 (no copy before the conversion), masked `divide` and `sqrt` from 0.58 and 0.66 to 1.1 and 1.4 (one pass for data and mask), `maximum` from 0.78 to 1.1 (one select), `exp` from 0.5 to 0.65–1.0 (a first loop only looks for a value outside the series' range, and the series loop has no clamps; threads no longer help it and are not used); the string functions that were at 0.46 to 0.65 are at 0.9 to 4 (`count` 1.2, `find` 1.1, `isalpha` 4, `replace` 1.2, `strip` 1.05) by testing ASCII characters before the Unicode tables, scanning short ASCII strings with a plain loop instead of the library's substring searcher (whose set-up costs more than the whole scan of four characters), and building results as bytes checked once at the end; `max` along the last axis from 0.61 to 1.46 (one vector reduction per row); `repeat` from 0.60 to 1.25; masked `add` from 0.49 to 4.5 (one pass over the data and the mask, with no intermediate arrays); `median` of a million values from 0.63 to 1.5 (one conversion into the array that is sorted, then the parallel sort); `min`, `max` and `argmax`/`argmin` on `f64` went from 0.33 to about 1.0 and 1.3 (a loop of sixteen independent lanes that compiles to `vminpd`/`vmaxpd` with an unordered compare for NaN); `searchsorted` from 0.38 to 1.3 (eight searches advanced level by level, so their cache misses overlap); `take` from 0.31 to 0.95 (the indices are checked in one pass, the copy in a second); `exp` from 0.21 to 0.63; `sort` of a million values from 0.40 to 0.42–0.5; the copy of a transposed or reshaped-after-transposed 1000×1000 matrix from 0.55 to about 1.1 (it is done in tiles of 32×32, so that the source lines one row of the result touches are still in the cache for the next row).

The honest reading is "ahead on average (1.18 over 806 cases), ahead on dense linear algebra, broadcasting, masked arrays, strings and NaN functions, behind where NumPy has dedicated SIMD code: the transcendental functions (`log`, `exp` and their relatives, `tan`, `tanh`), sorting, `pad`, set operations and datetime".

## Threads

The machine in the committed run has 32 hardware threads. `matmul` and the radix sort use scoped threads inside one call, and small inputs stay on the calling thread. NumPy's sort is single-threaded and its `matmul` threads only if its BLAS does, so the comparison favours `num-rs` on a many-core machine and the table should be read with that in mind.

## lapack-rs: bit-exactness first

`lapack-rs` is a line-for-line port, and its contract is that outputs are identical to reference LAPACK to the last bit. That rules out several usual optimisations:

- **Reordering a floating-point sum** (to vectorise it across the reduction, or to block it) changes rounding. `xDOT`, `xNRM2`, `xGEMV` and the factorisations therefore keep the reference's order of operations.
- **FMA** changes rounding; Rust does not contract, and nothing here calls `mul_add` where the reference does not.
- **Threads** are not used: the reference is single-threaded and the Rust must match it.

What remains is what the compiler can do without changing results, and that is the x86-64-v3 setting (wider vectors for loops that are elementwise, such as `xAXPY`, `xSCAL`, `xCOPY`, `xROT`) and ordinary compiler work. The shape of the result follows: BLAS level 1 is faster than Fortran (geometric mean 0.88) and levels 2 and 3 are level with it (1.03, 0.97), while most LAPACK families sit between 1.1 and 1.45. These are the same arithmetic in the same order; the remaining difference was not attributed to a single cause, and the per-routine numbers are in [lapack-rs against Fortran LAPACK](lapack-rs.md).

**Is SIMD applicable to lapack-rs?** The x86-64-v3 build flag: yes, applies and is already in effect. Explicit SIMD: only to loops whose result does not depend on the order of summation (AXPY-like updates, scaling, swaps, copies, rotations). Reductions and the recurrences inside the factorisations cannot be vectorised without breaking the bit-for-bit contract, so a faster `lapack-rs` is a decision to relax that contract for chosen routines, not a missing implementation.
