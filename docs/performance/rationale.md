---
title: Rationale
parent: Performance
nav_order: 5
---

# Rationale

Why the code is the way it is, and why the numbers are what they are. The constraint behind everything: **safe Rust only, no C, no Fortran, no assembly** (`#![forbid(unsafe_code)]`; the opt-in [`unsafe` feature](../guides/workspace-and-features.md) is the one exception, and the committed timings are without it), and, for `lapack-rs`, results identical to the last bit.

## x86-64-v3 for the whole workspace

The default Rust target is baseline x86-64: 128-bit SSE2 vectors and no `lzcnt`/`tzcnt`/`bextr`. Setting `target-cpu=x86-64-v3` in `.cargo/config.toml` lets the auto-vectoriser use 256-bit AVX2 on every `f64`/`f32`/integer loop in the workspace, at no cost in source and with no unsafe code. Rust does not contract `a*b+c` into an FMA by itself, so **floating-point results do not change**; that is what makes it safe for both crates, including the bit-exact one. The price is that the binary does not run on a CPU older than about 2015. This setting is why most elementwise, reduction and broadcast cases are at or above NumPy's speed without any hand-written vector code.

## Vectorisation without SIMD code

There is no explicit SIMD: `std::simd` is nightly-only, and the default build is stable, safe Rust. The loops that matter are shaped for the auto-vectoriser instead: separate non-inlined functions with direct slice parameters (so the compiler knows the slices do not alias), re-slicing to a known length to drop bounds checks, struct-of-arrays layouts, and several independent accumulators. An earlier nightly `simd` feature measured the same or slower than these loops and was removed. The remaining gap to NumPy is where its kernels pick AVX2 or AVX-512 at run time (`log`, `exp`, `tan`, sorting): stable safe Rust cannot close that one.

## Where num-rs wins, and why

| Group | Factor | Reason |
|---|---:|---|
| linalg: `matmul` | up to 15 | a cache-blocked kernel (blocks of `b` stay in cache while rows of `a` stream past) split across threads; the sum for each element is in a fixed order, so the result does not depend on blocking or thread count |
| broadcast | 1.8 (up to 5) | the broadcast operand is read through stride 0 and not materialised |
| strings | 1.9 (case conversion 20 to 29) | `StringArray` packs the text in one buffer, so `upper`, `add` and the like allocate once per call rather than per element |
| masked arrays | 1.9 (`add` 4.2 to 4.5, `filled` 2.0) | reductions fill and run on the data slice directly |
| statistics, nanfuncs, random | 1.4 to 2.5 | single pass kernels; the random generators are NumPy's (same bit generators, same ziggurat), written for speed |

## Where it is behind, and why

| Case | Factor | Reason |
|---|---:|---|
| `log`, `log2`, `log10`, `log1p`, `tan`, `tanh` | 0.30 to 0.94 (masked `log` 1.1) | NumPy has dedicated SIMD kernels chosen at run time |
| `exp` | 0.80 to 1.1 (0.80 for a million values) | NumPy ships a hand-vectorised, runtime-dispatched kernel. `num-rs` has a table kernel (`fastmath::exp_into`: reduction to 1/32 of an octave, a lookup of 2^(j/32), a polynomial of degree six, fused multiply-adds where the build has them) that the compiler vectorises over blocks of 256 values with AVX2 gathers, after a first loop that only looks for an argument outside the series' range (such a block goes to the C library), and converts the input block by block so that the result is the only large allocation. `exp` from 0.21 to 0.63 came from this, the block-wise conversion and the removal of two copies of the input |
| `power` of 1000 values | 0.56 | the logarithm as two doubles (a division in it), then the exponential by table, in two vectorised loops over blocks, on the calling thread: the arithmetic costs more than NumPy's hand-vectorised kernel, and a thread does not pay for itself on so little work |
| `sort` of random values or along an axis, `f32` | 0.59 to 0.87 (data with a handful of distinct values, 100,000 and more: 1.3 to 5) | NumPy dispatches to a vectorised sort (about 1.2 ms for a million random values, with the copy). `num-rs` sorts `f64` by three radix passes on the top 33 bits and a short sort of the runs that tie, dealt to up to 16 threads in ranges cut at sampled quantiles, with the scratch arrays kept in a pool; data with a handful of distinct values are counted in one pass by a collision-free hash, on several threads for large arrays, straight into the new array (the sample that finds them is taken at pseudo-random places: a fixed stride saw one value of data that repeats with a period dividing it). The threads are the limit, see below |

## Where threads help, and where they cannot

The kernels whose arithmetic is heavy are split among threads (`parallel::fill_parallel`; the output is cut into disjoint parts, so no `unsafe`): `power` of a million values goes from 2.8 ms on one thread to 0.85 ms on sixteen, which is where it passes NumPy (1.6 ms). Two things keep the same trick from helping the lighter kernels, and from taking sorting further:

- **Wider vectors.** A build for `x86-64-v4` (AVX-512) was measured: `isnan` and `any` gain (0.7 to 0.96 and 0.87 to 1.25), `exp`, `sort` and `power` do not, because the compiler keeps 256-bit vectors. Choosing it would make the crates fail on CPUs without AVX-512, so the workspace stays at `x86-64-v3`; a runtime choice between kernels needs `unsafe`.
- **Fresh memory.** The first touch of every page of a new 8 MB array costs about 0.3 ms on one thread and about 0.5 to 0.6 ms when several threads fault at once (measured: filling a new array takes 325 µs on one thread, 644 µs on eight). `exp` of a million values is at that floor, and NumPy's own result array pays the same.
- **Starting threads.** A scoped thread costs about ten microseconds to start, 135 µs for sixteen, and the cores of a machine that is not busy are idle and slow to reach full clock, so a burst of 100 µs to 1 ms of work on many cores does not run at the speed of one core that is already warm. A sort has two such bursts (deal, then sort). A pool of waiting threads would remove the starts, but it needs `unsafe` to lend borrowed slices to threads that outlive the call.

Since the first baseline of this book (the second figure is the committed run's): `einsum` of a trace from 0.50 to 1.8 (the strided sum of the diagonal is kept out of line: inlined into the general loop nest the compiler made it six times slower, 2.2 µs for 1000 elements against 0.4 µs); `polyfit` from 0.50 to 2.4 (the Vandermonde matrix and its scaling on plain slices, not element lookups), FFT of length 1000 from 0.55 to 1.6 (radix 2, 3 and 5 stages on whole runs, as the radix 4 stage already was), `histogram` of a million values into equal bins from 0.77 to 2.0 (the bin is computed and settled against the edges instead of searched); `mean` from 0.75 to 2.1 (no second pass through a closure), `add astype f32` from 0.55 to 1.2 (no copy before the conversion), masked `divide` and `sqrt` from 0.58 and 0.66 to 1.5 and 1.4 (one pass for data and mask), `exp` from 0.5 to 0.8–1.1 (a first loop only looks for a value outside the series' range, and the series loop has no clamps; threads no longer help it and are not used); the string functions that were at 0.46 to 0.65 are at 0.9 to 4.3 (`count` 0.9, `find` 1.0, `isalpha` 4.3, `replace` 1.1, `strip` 1.0) by testing ASCII characters before the Unicode tables, scanning short ASCII strings with a plain loop instead of the library's substring searcher (whose set-up costs more than the whole scan of four characters), and building results as bytes checked once at the end; `max` along the last axis from 0.61 to 1.2–2.5 (one vector reduction per row); `repeat` from 0.60 to 0.95; masked `add` from 0.49 to 4.2 (one pass over the data and the mask, with no intermediate arrays); `median` of a million values from 0.63 to 2.3 (one conversion into the array that is sorted, then the parallel sort); `min`, `max` and `argmax`/`argmin` on `f64` went from 0.33 to about 0.8 and 0.95 for a million values (a loop of sixteen independent lanes that compiles to `vminpd`/`vmaxpd` with an unordered compare for NaN); `searchsorted` from 0.38 to 1.3 (eight searches advanced level by level, so their cache misses overlap); `take` from 0.31 to 0.70 (the indices are checked in one pass, the copy in a second); `sort` of a million random values from 0.40 to 0.65; the copy of a transposed or reshaped-after-transposed 1000×1000 matrix from 0.55 to about 0.9 (it is done in tiles of 32×32, so that the source lines one row of the result touches are still in the cache for the next row).

The honest reading is "ahead on average (1.79 over 806 cases), ahead on dense linear algebra, broadcasting, masked arrays, strings, NaN functions and set operations, behind where NumPy has dedicated SIMD code (the logarithms, `tan`, `tanh`, `exp`, `exp2`, sorting of random values), and in `pad`, `average`, `argmax` along the last axis, `fftshift`, long `convolve`/`correlate` and some datetime arithmetic".

## Threads

The machine in the committed run has 32 hardware threads. `matmul` and the radix sort use scoped threads inside one call, and small inputs stay on the calling thread. NumPy's sort is single-threaded and its `matmul` threads only if its BLAS does, so the comparison favours `num-rs` on a many-core machine and the table should be read with that in mind.

## lapack-rs: bit-exactness first

`lapack-rs` is a line-for-line port, and its contract is that outputs are identical to reference LAPACK to the last bit. That rules out several usual optimisations:

- **Reordering a floating-point sum** (to vectorise it across the reduction, or to block it) changes rounding. `xDOT`, `xNRM2`, `xGEMV` and the factorisations therefore keep the reference's order of operations.
- **FMA** changes rounding; Rust does not contract, and nothing here calls `mul_add` where the reference does not.
- **Threads** are not used: the reference is single-threaded and the Rust must match it.

What remains is what the compiler can do without changing results, and that is the x86-64-v3 setting (wider vectors for loops that are elementwise, such as `xAXPY`, `xSCAL`, `xCOPY`, `xROT`) and ordinary compiler work. The shape of the result follows (speed-up, Fortran's time over Rust's): BLAS levels 1 and 2 are slightly faster than Fortran (geometric mean 1.07 each) and level 3 clearly faster (1.45), while most LAPACK families sit between 0.9 and 1.15; the banded and SPD tridiagonal ones are behind (general band and SPD tridiagonal 0.78). These are the same arithmetic in the same order; the differences were not attributed to a single cause, and the per-routine numbers are in [lapack-rs against Fortran LAPACK](lapack-rs.md).

**Is SIMD applicable to lapack-rs?** The x86-64-v3 build flag: yes, applies and is already in effect. Explicit SIMD: only to loops whose result does not depend on the order of summation (AXPY-like updates, scaling, swaps, copies, rotations). Reductions and the recurrences inside the factorisations cannot be vectorised without breaking the bit-for-bit contract, so a faster `lapack-rs` is a decision to relax that contract for chosen routines, not a missing implementation.
