# Changelog

All notable changes to `lapack-rs`, `num-rs` and `sci-rs`, newest first. The three crates are not published yet (all are
`0.1.0`), so there are no release tags: entries are grouped under *Unreleased*, by crate, and dated by the commit that
brought them. Performance numbers are the time ratios the benchmark catalogs report (the port's time over
the reference library's time, below 1 is faster; entries written before 2026-12-15 had the inverse and are converted) and are single runs; the committed baselines under `<crate>/perf` are what to
compare against.

## Versioning

- Until a crate is published to a registry it stays at `0.1.0` and its public API may change between commits.
- From the first publication on, the crates follow semantic versioning with the pre-1.0 convention: a breaking
  change to the public API raises the minor number, a compatible addition or fix raises the patch number.
- Before every release, `cargo semver-checks check-release -p <crate>` must pass against the previous release; it needs a
  published baseline, which is why it is not a pipeline stage yet.
- The reference versions each crate follows are part of its contract and change only deliberately: `lapack-rs`
  the LAPACK commit named in its README, `num-rs` NumPy 2.5.x, `sci-rs` SciPy 1.18.x (`machine.txt` in each `perf`
  directory records what the baselines were measured against).

## Unreleased

- **Release preparation (crates.io)**: the packages are named `scirust-core`, `scirust-base-array`, `scirust-fortran-array`,
  `scirust-python-array`, `scirust-lapack`, `scirust-num` and `scirust-sci` (`num-rs` and `sci-rs` are taken on crates.io);
  directories and library names (`num_rs`, `sci_rs`, ...) are unchanged. License is `BSD-3-Clause`, matching the LICENSE files
  (it said `MIT` in the manifests). Path dependencies carry versions, every crate has its own README and LICENSE, and
  `cargo package --workspace` verifies all seven.

- **Removed** the opt-in `unsafe` feature again (AVX-512 copies, worker pool, uninitialised transposed copy, prefetch): the
  gain was 1.11 times for num-rs, 1.01 for sci-rs and 0.99 for lapack-rs on the catalogs, for four `unsafe` surfaces. All
  four crates are `#![forbid(unsafe_code)]` with no cargo features.

### Faster and changed (2026-12-15, default build)

- **lapack-rs** register-tiled `gemm`, `syrk`, left `trsm` and `skewsymm`; `lasr`, `pttrs`, `laqr5`, `gbmv`, `latbs`.
  Results are unchanged bit for bit. `gemm`, `syrk`, `trsm` and `skewsymm` allocate small temporary buffers in some paths.
- **num-rs** padding, `tril`/`triu`, shifts and rolls, joins, polynomial evaluation and fitting, strings, masked
  arrays, set differences, reductions and statistics along axes, `correlate`, `convolve`, `digitize`, `bincount`,
  binomial draws, real FFTs.
  - `sort`, `argsort` along an axis put NaN last (they compared NaN equal to everything); `sort`, `argsort` and `median`
    along an axis use several threads for large arrays.
  - Rounding differs from before for `angle`, `logspace`, `geomspace`, `ma.exp` (now the vector kernels, a few ulp from
    libm) and for two-axis real transforms of 2^12 to 2^18 values. An out-of-bounds `take_along_axis` names the first
    bad index.
- **sci-rs** spline construction, `spectrogram` and friends, Voronoi, `spline_filter`, `zoom`, `medfilt`, `upfirdn`,
  `lfilter`, Floyd-Warshall, distances, Gauss-Legendre and -Laguerre rules, `softmax` and friends.
  - `softmax`, `logsumexp`, `log_softmax` sum pairwise as NumPy does, and `spectrogram`, `csd`, `coherence`, `stft`
    use the batched real transform: last bits differ from before.
- **Benchmarks** (idle Ryzen 9 9950X, committed in `*/perf`, against the run of the commit before): lapack-rs 0.95 to 0.93
  Rust over Fortran, num-rs 0.66 to 0.56 over NumPy (640 cases faster, from 567), sci-rs 0.44 to 0.39 over SciPy (371
  cases faster, from 339).
  Several single-precision complex routines of lapack-rs time 30 to 45% slower than in the last run with the same
  instruction counts (code and data layout; checked with callgrind on `clauu2`). Aligning loops (`-C llvm-args=-align-loops=32`)
  fixes some and breaks others (geometric mean 3% worse), so it is not used.
- **Faster** (num-rs): `rfft` 1.2 to 1.3 times and `irfft` 6 to 7% on a single vector (the two halves of the symmetric
  post-processing are made in one pass, bit for bit the same values: `rfft 1024` 3.2 to 2.5 µs, `rfft 65536` 236 to 188 µs,
  `rfft 1e6` 4.85 to 4.17 ms, all now ahead of NumPy), and `rfft` along an inner axis of a large array goes through
  the batched row kernel (a transposed copy first).
- **Faster** (num-rs, sci-rs): `mean` along the last axis of `f64` data 3 to 4 times (no conversion buffer), `cumsum`/`cumprod`
  of a one-dimensional array 15 to 40% (no copy first), `find_peaks` with `distance` 20% (branch-free selection, integer sort
  keys).
- **Fixed** two `fortran-array` tests that expect the debug-only subscript check now run in debug builds only.
- **Fixed** two num-rs unit tests that compared `tanh` against the system's libm and failed with the CI image's glibc
  (the nightly `coverage` stage).

### Pipeline

- New `lapack-parity-quick` stage for pull requests (`scripts/ci-lapack-parity-quick.sh`): the Fortran parity tests of the
  routines whose files the branch changed, a sample of core kernels when shared code changed, nothing when lapack-rs
  is untouched. The full run of every routine stays the nightly `lapack-parity`.
- `scripts/ci-numpy-bench.sh` lost the `NUMPY_BENCH_SIMD` option (see num-rs).

### lapack-rs

- Lint debt: the 43 blanket `allow(clippy::all, clippy::pedantic, clippy::nursery, dead_code, ...)` blocks are replaced
  by the lints each file really triggers, the 319 `#[allow(dead_code)]` lines and 245 dead helper items are gone.
- `csd.rs` (75k lines) and `gesvdq.rs` (28k) are directory modules (`csd/`, `gesvdq/`); the public paths
  `lapack_rs::csd::*` and `lapack_rs::gesvdq::*` are unchanged.
- Results are unchanged: the 902 Fortran parity tests and the 18 matgen tests pass bit for bit.

### num-rs

- **Removed** the nightly `simd` Cargo feature, `build.rs` and `std::simd` kernels: the workspace is stable, safe Rust, and
  the feature measured no faster than the compiler's own vectorisation. The stable code paths are unchanged.
- **Added** `keepdims`, `where=` and `initial=` for the reductions (`kwargs` module: `Reduce` builder with `sum_with`,
  `prod_with`, `min_with`, `max_with`, `any_with`, `all_with`, `mean_with`, `var_with`, `std_with` and the `nan*`
  forms; `*_keepdims` for `argmin`, `argmax`, `ptp`, `median`, `quantile`, `percentile`, `average`, `count_nonzero`
  and the `nan*` forms), and `sum_into`, `prod_into`, `min_into`, `max_into`, `mean_into`. `dtype=` is not offered (the
  element type is a Rust type). `where=` sums add the selected elements in order, not pairwise, so floats can differ
  from NumPy in the last bit.
- **Added** `set_num_threads`, `num_threads` and the `NUM_RS_THREADS` environment variable for the threaded kernels (matrix
  products, sorting, heavy elementwise functions); results do not depend on the count. Matrix products no longer ask the
  system for the core count on every call.
- **Added** `ArrayData<T>`, a `Send` owned array (`NdArray::into_data`, `to_data`, `ArrayData::into_array`); an array that
  owns its whole buffer is handed over without a copy. `NdArray` itself stays `!Send` (views share a buffer).
- **Changed (NumPy parity)**
  - `NdArray::resize` behaves like `ndarray.resize`: it truncates when shrinking and pads with zeros when growing (it
    needs `T: Zero` now); the free `resize` still repeats the data like `np.resize`.
  - `MaskedArray::resize` returns NumPy's `ValueError`; `ma::resize` is the working form. `MaskedArray::base()` returns
    the data array instead of `None`.
  - `vdot` and `vecdot` conjugate their first argument (new `Arith::conj_`, identity for reals); `inner` and `dot` do not.
  - `argsort` of 1-D arrays of 1024 or more elements puts NaN last and keeps equal values in position order (a radix
    path); before, NaN comparisons counted as equal.
- **Changed (bounds)** the transcendental functions (`sin` ... `cbrt`, `exp`, `arctan`) need `T: Promote + Sync + 'static`;
  `arctan2`, the `unique*` family, `argsort` and `argpartition` need `'static`.
- **Changed (rounding)** `sin`, `cos`, `exp` and `log` of f32 arrays are computed in f32 (within 2 f32 ulp) instead of
  as the rounded f64 result; the f64 transcendental kernels are blockwise polynomials within about 1.5 ulp of the true
  value (libm results can differ in the last bits), and run on several threads for large arrays; the results do not
  depend on the thread count.
- **Faster** (second round, time ratio over NumPy, below 1 is faster): `tan` 3.4 -> 1.1, `tanh` 3.8 -> 1.3, `arctan` 2.6 -> 1.4,
  `arctan2` 2 -> 0.71, f32 `sin` 5.3 -> 1.7, `sort`/`argsort`/`unique` of integers through a radix path, datetime
  `astype` to months or years 2.9 -> 0.25, `nonzero` 9.7 -> 0.45 ms, `kaiser`, `kron`, `vander`, `cumsum`, `array_equal`.
  Single runs on a noisy machine; the baselines under `num-rs/perf` have not been refreshed yet.
- **Changed** `isin` bound: `T::Out: PartialEq` became `PartialOrd + ToPrimitive` (sorted-search implementation).
- Faster (before -> after, time ratio over NumPy, below 1 is faster): `isin` 17 -> 0.37, `identity`/`eye`/`diag` 14 -> 1, `pad edge`
  12 -> 0.77, `meshgrid` 8.3 -> 0.67, datetime subtraction 8.3 -> 0.91, `cbrt` 14 -> 4, `einsum i,i->` 20 -> 1.1,
  `i,j->ij` 12 -> 0.25, `ij,j->i` 3.3 -> 1.1, `ij->j` 2 -> 0.38, `inner` and `vdot` of vectors 3.8 / 1.9 -> 0.62.
  `einsum i,i->`, `inner` and `vdot` of vectors sum in eight partial sums (as `dot` does), so floats can differ from the
  old index-order sum in the last digits.

### sci-rs

- Faster (before -> after): `linalg.solve_triangular` 500: 218 -> 66 us; `reverse_cuthill_mckee` 1e4: 423 -> 71 us;
  `connected_components` 1e4: 107 -> 67 us; `eigsh` 6.0 ms and `svds` 6.6 ms (16-17 ms before); `stats.trim_mean` 1e5:
  2.57 -> 0.56 ms; `signal.medfilt` 1e5: 1.71 -> 1.17 ms; 5x5 rank filters on 256x256: 5.0 -> 3.6 ms;
  `splrep` / `make_interp_spline` 1000: about 195 -> 115 us; `cluster.linkage` 1000 (complete, average, ward,
  centroid): 5.8 -> 3.5-4.1 ms.
- **Behaviour changes**
  - Rank, median and percentile filters order NaN and signed zeros by the IEEE total order (NaN above everything,
    `-0.0` below `+0.0`); before, a NaN gave an arbitrary tie-break. The minimum and maximum shortcut of
    `rank_filter` now also steps aside for a `-0.0` in the data or the constant, so those ranks agree too.
  - `stats` functions that sort (`trim_mean`, medians, quantiles, ...) use a radix sort for samples of 1024 or more
    without NaN or `-0.0`; the order of equal values is unchanged.
  - `eigsh` / `svds` reorthogonalise with eight partial sums, which changes rounding at the ulp level; the other
    solvers keep the sequential dot.
- **Fixed** `stats::mode` and `tiecorrect` hung on a sample containing NaN; `fftpack::rfftfreq` returns SciPy's packed
  frequencies; `fftpack::idct`, `idst`, `idctn` and `idstn` are unscaled without `norm` as in SciPy (`ortho` is
  unchanged); `fft::next_fast_len(0)` is 0.
- Trackers: `external/scipy-tracker` now reads the golden cases (`sci-rs/tests/golden/generate.py`) and reports
  which implemented names have one (1526 of 1529 now).
