# num-rs

On crates.io: `scirust-num` (`cargo add scirust-num`), imported as `num_rs`. Part of [sci-rust](https://github.com/lorehaven/sci-rust); documentation: <https://lorehaven.github.io/sci-rust/>.

NumPy in Rust. The layout is NumPy's: `numpy.zeros` is `num_rs::zeros`, `numpy.ndarray` is `num_rs::ndarray::NdArray`,
`numpy.concatenate` is `num_rs::concatenate`, so a NumPy name is found under the same name (the
[numpy-tracker](../external/numpy-tracker) reads it that way and says what is still missing).

```rust
use num_rs::prelude::*;

let a = arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap();   // np.arange(6).reshape(2, 3)
let t = a.t();                                                    // a view, as in NumPy
a.slice(&[Idx::at(0), Idx::all()]).unwrap().fill(9).unwrap();      // a[0, :] = 9
assert_eq!(t.get(&[2, 0]).unwrap(), 9);                           // seen through the view
assert_eq!(a.sum(Some(0)).unwrap().to_vec(), [12, 13, 14]);
```

## What is there

`NdArray<T>` is a shape, strides and an offset over a shared buffer (safe Rust: `Rc<RefCell<Vec<T>>>`). Basic slicing,
`reshape` of a contiguous array, `transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`, `broadcast_to`, `diagonal`,
`flip`, `split` give views, and writing through a view changes the array it came from. `clone()` copies.

| area | routines |
|---|---|
| input and output | `frombuffer`, `fromstring`, `fromfile`, `loadtxt` (path or text), `tobytes`, `tofile`, `byteswap`, `getfield`, `base`, `data`, `setflags` (read-only arrays); `save`, `load`, `Npz` / `NpzFile` (`savez`, stored `.npz`), `save_bytes`, `load_bytes`; `savetxt` (C-style `%` formats, header, footer, per-column formats), `genfromtxt` (missing and filling values) |
| printing | `array2string`, `array_str`, `array_repr`, `a.repr()`, `a.to_str()`, `set_printoptions` / `get_printoptions` / `printoptions` (precision, threshold, edgeitems, linewidth, suppress, nanstr, infstr, sign, floatmode), `format_float_positional`, `format_float_scientific`, `base_repr` |
| attributes | `shape`, `ndim`, `size`, `strides` (bytes), `itemsize`, `nbytes`, `dtype`, `T`, `len`, `flags`, `real`, `imag`, `tolist` |
| creation | `array`, `zeros`, `ones`, `full`, `empty`, `*_like`, `eye`, `identity`, `arange`, `linspace`, `logspace`, `geomspace`, `diag`, `diagflat`, `tri`, `tril`, `triu`, `vander`, `meshgrid`, `fromfunction`, `fromiter`, `asfortranarray`, `asarray_chkfinite`, `require` |
| shape | `reshape`, `ravel`, `flatten`, `transpose`, `swapaxes`, `moveaxis`, `squeeze`, `expand_dims`, `broadcast_to`, `broadcast_arrays`, `broadcast_shapes`, `atleast_1d/2d/3d` |
| joining and splitting | `concatenate`, `stack`, `hstack`, `vstack`, `dstack`, `column_stack`, `append`, `split`, `array_split`, `hsplit`, `vsplit`, `dsplit` |
| rearranging | `tile`, `repeat`, `flip`, `fliplr`, `flipud`, `roll`, `rot90`, `rollaxis`, `resize`, `delete`, `insert`, `pad`, `block`, `trim_zeros`, `unstack`, `matrix_transpose`, `copyto` |
| indexing | integer, slice, `newaxis` and `...` indexing; `get`, `set`, `assign`, `take`, `take_along_axis`, `put`, `putmask`, `place`, `put_along_axis`, `fill_diagonal`, `diagonal`, `compress`, `choose`, `select`, `extract`, `ix_`, `mask_indices`, `nonzero`, `argwhere`, `where`, `indices`, `tril_indices`, `triu_indices`, `diag_indices`, `unravel_index`, `ravel_multi_index` |
| reductions | `sum`, `prod`, `min`, `max`, `argmin`, `argmax`, `mean`, `var`, `std`, `any`, `all`, `cumsum`, `cumprod`, `trace`, `clip` (all with an axis where NumPy has one) |
| sorting and searching | `sort`, `argsort`, `partition`, `argpartition`, `lexsort`, `searchsorted`, `unique`, `top_k`, `sort_complex`, `argmax`, `argmin`, `count_nonzero`, `flatnonzero` |
| math: ufuncs | `sin cos tan arcsin ... arctanh`, `exp exp2 expm1 log log2 log10 log1p`, `sqrt cbrt square reciprocal absolute sign`, `floor ceil trunc rint around`, `degrees radians`, `sinc i0 nan_to_num`, `modf frexp ldexp nextafter spacing`, `add subtract multiply divide floor_divide remainder divmod fmod power float_power`, `maximum minimum fmax fmin`, `hypot arctan2 copysign heaviside logaddexp logaddexp2 gcd lcm`, `conjugate real imag angle real_if_close` |
| math: routines | `diff`, `ediff1d`, `gradient` (uniform or coordinate spacing, edge order 1 and 2), `convolve`, `cross`, `interp`, `trapezoid`, `unwrap`, `cumulative_sum`, `cumulative_prod`, `amax`, `amin`, `sum`, `prod`, `clip` |
| logic | `equal not_equal less less_equal greater greater_equal`, `logical_and/or/xor/not`, `isnan isinf isfinite isposinf isneginf`, `isclose allclose array_equal array_equiv`, `any all`, `iscomplex isreal iscomplexobj isrealobj isscalar isfortran` |
| bit-wise | `bitwise_and/or/xor`, `invert`, `left_shift right_shift` (and the `bitwise_` names), `bitwise_count`, `binary_repr`, `packbits unpackbits` |
| sets | `unique` and `unique_all/counts/inverse/values`, `union1d intersect1d setdiff1d setxor1d isin` |
| statistics | `mean var std ptp median`, `quantile percentile` (all 13 methods), `average`, `bincount`, `digitize`, `histogram histogram_bin_edges histogram2d histogramdd`, `cov corrcoef correlate` |
| ufuncs | `Ufunc<T>` with `reduce`, `accumulate`, `outer`, `at`, `reduceat`, `identity`, `nin`/`nout`/`nargs`: `Ufunc::<f64>::add()`, `multiply`, `subtract`, `maximum`, `minimum`, `logical_and/or/xor` |
| products | `dot`, `matmul`, `inner`, `outer`, `vdot`, `vecdot`, `matvec`, `vecmat`, `kron`, `tensordot`, `trace`, `einsum` (implicit and explicit output, `...`), `einsum_path` |
| `linalg` | `solve`, `inv`, `det`, `slogdet`, `cholesky`, `qr` (all modes), `eig`, `eigvals`, `eigh`, `eigvalsh`, `svd`, `svdvals`, `lstsq`, `pinv`, `matrix_rank`, `cond`, `norm`, `vector_norm`, `matrix_norm`, `matrix_power`, `multi_dot`, `tensorinv`, `tensorsolve`, plus `trace`, `diagonal`, `cross`, `matmul`, `outer`, `tensordot`, `vecdot`, `matrix_transpose` |
| `fft` | `fft ifft rfft irfft hfft ihfft`, `fft2 ifft2 fftn ifftn rfft2 irfft2 rfftn irfftn`, `fftfreq rfftfreq fftshift ifftshift`, with `n`/`s`, `axis`/`axes` and `norm` |
| windows | `bartlett blackman hamming hanning kaiser` |
| `emath` | `sqrt log log2 log10 logn power arccos arcsin arctanh` (results turn complex where the real function would give NaN) |
| `random` | `SeedSequence` (`generate_state`, `spawn`), the bit generators `PCG64`, `PCG64DXSM`, `MT19937`, `Philox` and `SFC64` (`advance`, `jumped`), `Generator` / `default_rng` (`random`, `uniform`, `integers` for every integer type and bool, `standard_normal`, `normal`, the exponential, gamma, beta, chi-square, F, t, Cauchy, Pareto, Weibull, power, Laplace, Gumbel, logistic, log-normal, Rayleigh, von Mises, Wald, triangular and non-central families, `binomial`, `hypergeometric`, `poisson`, `negative_binomial`, `geometric`, `logseries`, `zipf`, `multinomial`, `multivariate_hypergeometric`, `multivariate_normal` (svd, eigh, cholesky), `dirichlet`, `shuffle`, `permutation`, `permuted`, `choice`, `bytes`) and the legacy `RandomState` with its own algorithms (`random_sample`, `randn`, `randint`, `random_integers`, `binomial`, `choice`, `get_state` / `set_state`, ...). The streams are NumPy's bit for bit |
| `ma` | `MaskedArray` (data, mask or `nomask`, fill value, hard mask) for floats, with integer and bool arrays for logic and bit operations. Construction (`masked_where`, `masked_equal`, `masked_values`, `masked_inside`, `masked_outside`, `masked_invalid`, `fix_invalid`, `masked_all`), the masked ufuncs with NumPy's domains (`sqrt log divide remainder arcsin ...`: masked where the domain fails, the data kept), comparisons and logic, the operators (`+ - * / %` with scalars on either side, in-place `iadd ...`, `pow`, `divmod`), reductions (`sum prod mean var std min max ptp median average anom cumsum cumprod`, with NumPy's pairwise sums), shape functions, `sort`/`argsort` with `endwith`, the set functions (`unique union1d intersect1d setdiff1d setxor1d in1d isin`), `convolve`/`correlate` with `propagate_mask`, `cov`/`corrcoef`/`polyfit`, `clump_*`/`notmasked_*`/`flatnotmasked_*`, `compress_*`/`mask_*` rows and columns, `repr`/`str` |
| `polynomial` | the six bases (`polynomial`, `chebyshev`, `legendre`, `laguerre`, `hermite`, `hermite_e`) under NumPy's function names (`chebadd`, `legval`, `hermfit`, `lagroots`, `hermegauss`, ...: line, add, sub, mulx, mul, div, pow, val, vander, der, int, fromroots, companion, roots, fit, weight, gauss, conversions, `chebpts1/2`, `chebinterpolate`) and the `Series` class with domain and window (`call`, arithmetic, `deriv`, `integ`, `roots`, `convert`, `fit`, `fromroots`, `identity`, `basis`, `trim`, `truncate`); real coefficients, one-dimensional |
| polynomials | `poly1d`, `polyval polyadd polysub polymul polydiv polyder polyint polyfit polyroots roots poly` |
| functional | `apply_along_axis`, `apply_over_axes`, `piecewise`, `vectorize`, `frompyfunc` |
| `matlib` | `empty zeros ones eye identity repmat` returning matrices |
| dtypes | `DType` (`name kind itemsize char num byteorder str alignment ...`), `promote_types`, `can_cast`, `result_type` (with NEP 50 weak scalars), `min_scalar_type`, `issubdtype`, `isdtype`, `common_type`, `mintypecode`, `typename`, `finfo`, `iinfo` |
| error handling | `seterr geterr errstate seterrcall geterrcall setbufsize getbufsize` (per thread; `divide` consults them), `shares_memory`, `may_share_memory` |
| elementwise | `+ - * / %` and unary `-` with broadcasting (arrays and scalars), `equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal`, `map`, `zip_with`, `astype` |
| threads | `set_num_threads` / `num_threads` and the environment variable `NUM_RS_THREADS` (how many threads the matrix products, sorting and the heavy elementwise functions may use; results do not depend on it), and `ArrayData` (`a.into_data()`, `a.to_data()`, `into_array`, `as_slice`, `as_mut_slice`, `into_parts`): the `Send` form of an array, to hand it to a worker thread and take it back |

## How it differs from NumPy

- The element type is a Rust type (`NdArray<f64>`), not a runtime `dtype`; mixed-type arithmetic is a compile error.
- Float functions follow NumPy's type rules through the `Promote` trait: `f32` stays `f32`, `i32`/`i64`/`u32`/`u64` become `f64`, `i16`/`u16` become `f32` (and 8-bit types too, where NumPy has `float16`). `sin(&NdArray<i32>)` is an `NdArray<f64>`. `floor`, `ceil`, `trunc` and `fix` leave integers alone, as NumPy 2 does. Binary functions and the operators take two arrays of any two number types and give NumPy's `result_type` (`ResultType`): `i32 + f64` is `f64`, `u8 * i8` is `i16`; integers wrap around on overflow as in NumPy, `/` divides as floats and `%` has the sign of the divisor. A few (`modf`, `frexp`, `ldexp`, `nextafter`, `spacing`, `logaddexp`) work on bits or constants of `f64` and take `f64`-promoting inputs only (integers of 32 or 64 bits, `f64`). Integer-only functions (`gcd`, `lcm`, `power_int`) take `i64`. `sin`, `exp`, `power` and the like are compared with NumPy to 12 significant digits (6 for `f32`), because NumPy's SIMD versions and libm differ in the last bit; everything else is compared exactly.
- `num_rs::linalg` runs the same LAPACK routines NumPy calls, on the Rust port in `lapack-rs` (`gesv`, `getrf`, `potrf`, `geqrf`/`orgqr`, `geev`, `syevd`, `gesdd`, `gelsd`), so signs and ordering of eigen- and singular vectors are LAPACK's and agree with NumPy's. Arrays are `f64` (or integers that become `f64`). Stacks of matrices (`... x M x N`) work everywhere NumPy takes them (all but `lstsq`, which NumPy also restricts to one matrix); `svd`, `pinv` and `matrix_rank` have `hermitian`. `eig` returns complex arrays, as NumPy 2 does. The `la_` cases are compared to 10 significant digits (values below 1e-12 as zero), because BLAS adds products in blocks.
- `sum`, `mean`, `var` and `std` add floats the way NumPy does (pairwise along the fastest axis, one after the other along outer axes), bit for bit. Products (`dot`, `matmul`, `tensordot`) add in index order with a blocked, threaded kernel: deterministic, and equal to NumPy's to rounding, but not bit for bit (OpenBLAS's order depends on the CPU).
- `einsum_path` is NumPy's greedy and optimal search with its text report; `einsum_optimized` runs the contractions pairwise in that order.
- Operators panic on shapes that do not broadcast (`zip_with` gives the `ValueError`); everything else returns a `Result` whose
  `NumError` has NumPy's exception name (`kind().name()`) and message.
- Keyword arguments are separate functions, since Rust has none. The reductions that take `where=` and `initial=` in NumPy (`sum`, `prod`, `min`, `max`, `any`, `all`, `mean`, `var`, `std`, `nansum`, `nanprod`, `nanmin`, `nanmax`, `nanmean`, `nanvar`, `nanstd`) have a `*_with` variant taking a `Reduce` builder (`a.sum_with(&Reduce::new().axis(1).keepdims(true).where_(&mask).initial(0.0))`; `mean_with`, `var_with`, `std_with` are free functions). The ones that only gain `keepdims` (`argmin`, `argmax`, `ptp`, `median`, `quantile`, `percentile`, `average`, `count_nonzero`, `nanargmin`, `nanargmax`, `nanmedian`, `nanquantile`, `nanpercentile`) have a `*_keepdims(..., axis, keepdims)` variant, as `linalg::norm` takes `keepdims`. As in NumPy, `min`/`max` with `where_` need `initial`, and `any`/`all`/`mean`/`var`/`std` refuse `initial` (`TypeError`). Sums with `where_` add the selected elements in order, not pairwise. `out=` is `sum_into`, `prod_into`, `min_into`, `max_into` and `mean_into` (they compute and then copy into the array or view you give, so they save no allocation). `dtype=` is not offered: the element type is a Rust type, so convert with `astype` before reducing. `cumsum` and the other functions that do not reduce have no `keepdims` in NumPy either.
- An `NdArray` is not `Send` (views share one buffer), so it cannot be moved to another thread: turn it into an `ArrayData` with `into_data()` (no copy when nothing else holds the buffer, a copy when a view is alive) or `to_data()`, send that, and rebuild with `into_array()`.
- **Per-thread settings.** `errstate` / `seterr`, the print options (`set_printoptions`, `printoptions`) and the global random generator (`random::seed`, `random::standard_normal`, ...) are thread-local, where NumPy's are per process or per interpreter. A worker thread starts with the defaults (floating-point errors warn, NumPy's print options, a generator seeded from the operating system's entropy) and sees none of what the thread that spawned it set; set what it needs inside the thread, and seed it there (or give each worker its own `Generator`). The thread count (`set_num_threads`, `NUM_RS_THREADS`) is the one setting that is process-wide.
- `diagonal` and the other views are writable (NumPy makes `diagonal` read-only); `partition` sorts, which satisfies its contract.
- `strings::StringArray` packs the text of a whole array into one buffer, as NumPy lays out a `U` array; its `add`, `multiply`, `upper`, `lower`, `capitalize`, `title`, `swapcase`, `strip` (and `lstrip`/`rstrip`), `zfill`, `center`/`ljust`/`rjust`, `replace`, `find`/`rfind`/`index`/`rindex`, `count`, `str_len`, `startswith`, `endswith`, the comparisons and the `is…` tests give the results of the functions on `NdArray<String>` (tested against them on Unicode text) without a heap string per element, and are what the benchmark times.
- Not here: pickling (`dump`, `dumps`), `ctypes`, DLPack, structured dtypes and everything built on them (`numpy.rec`, `numpy.void`, `numpy.lib.recfunctions`, masked structured arrays: a Rust struct plays that part, checked at compile time), `nditer` (`nested_iters`) and `iterable` (Rust knows at compile time what can be iterated). The tracker lists each such name as not applicable, with the reason.
- `numpy.ma` here is `MaskedArray<F>` for `f32`/`f64` (the element types `MaElem`: also bool and the integers, for the parts that need no arithmetic on floats) and not a class that wraps any ndarray; `a % b`, `divmod` and the bit operators are the ufuncs, so the data under the mask is computed, as in NumPy, while `ma.remainder` and `ma.bitwise_and` keep the first operand's data there.
- `empty` gives zeros (safe Rust has no uninitialised memory); `a == b` compares whole arrays, `a.equal(&b)` is NumPy's `==`.

## Speed

`cargo bench -p scirust-num` times the hot operations; `benches/numpy_baseline.py` times the same inputs in NumPy. The figures
below are from the committed run of the catalog (see below; `perf/results.csv`, NumPy 2.5.5, Ryzen 9 9950X). Microseconds,
median; num-rs over NumPy is the time ratio (below 1: num-rs is faster):

| case | NumPy | num-rs | time ratio |
|---|---|---|---|
| matmul 64 | 52 | 21 | 0.40 |
| matmul 256 | 3,413 | 372 | 0.11 |
| matmul 512 | 26,811 | 1,896 | 0.07 |
| solve 128 / 512 | 188 / 10,063 | 133 / 4,461 | 0.71 / 0.44 |
| inv 256 | 5,204 | 2,486 | 0.48 |
| det 256 | 1,339 | 658 | 0.49 |
| svd 128 | 2,026 | 1,267 | 0.63 |
| eig 128 | 2,083 | 1,750 | 0.84 |
| qr 256 | 6,680 | 3,574 | 0.54 |
| eigh 256 | 7,629 | 4,522 | 0.59 |
| sum 1e6 | 108 | 56 | 0.52 |
| mean 1e6 | 109 | 51 | 0.47 |
| add 1e6 | 124 | 122 | 0.98 |
| sin 1e6 | 6,264 | 739 | 0.12 |
| cumsum 1e6 | 2,159 | 475 | 0.22 |
| sort 1e6 (13 distinct values) | 1,031 | 231 | 0.22 |
| sort 1e6 (random values) | 1,157 | 1,776 | 1.5 |
| dot of two 1e6 vectors | 364 | 186 | 0.51 |
| einsum ij,jk->ik 128 | 311 | 144 | 0.46 |
| sum axis 0, 256 x 256 | 7.6 | 4.6 | 0.61 |

The decompositions are `lapack-rs` (pure Rust) against OpenBLAS; matrix products use a blocked kernel split over threads
for large sizes. Of these cases NumPy is clearly ahead only in the sort of random values (it sorts floats with vectorised
kernels).

### Vectorisation

The workspace builds for `x86-64-v3` (`.cargo/config.toml`: AVX2 and FMA, every x86-64 CPU since about 2015), which lets the compiler vectorise the loops with 256-bit vectors; the code stays safe Rust and the results do not change. `RUSTFLAGS=""` builds for the baseline.

`power` is a logarithm carried in two doubles followed by the exponential, accurate to a few ulps, in plain block loops the compiler vectorises; the minimum and maximum of an `f64` array use a loop of sixteen independent lanes (`src/vector.rs`); `sort` of `f64` is a radix sort shared among up to sixteen threads (data with few different values is counted instead). Everything is stable Rust: there is no `unsafe` code, no `std::simd`, no intrinsics, no nightly feature and no runtime CPU detection.

### The catalog

`benches/catalog.rs` and `benches/catalog.py` (generated from one list by `tools/gen_catalog.py`) time 806 cases in num-rs
and in NumPy on the same inputs: element-wise functions, broadcasting, reductions, sorting, linear algebra, FFTs, array
manipulation, statistics, random numbers, polynomials, NaN functions, masked arrays and strings. `scripts/ci-numpy-bench.sh`
runs both, `tools/bench_report.py` joins them (`perf/report.md`, `perf/results.csv`) and `tools/perf_compare.py` compares a run
with the committed baseline in `perf/`; the pipeline's `numpy-bench` stage does it nightly. The time ratio is num-rs's time over
NumPy's, so below 1 num-rs is faster; the committed run's geometric mean is 0.56.

Where num-rs is behind (on a Ryzen 9 9950X, built for x86-64-v3): the logarithms, `exp` and `exp2`, `tan`, `tanh` and `cbrt`, where
NumPy runs AVX2/AVX-512 kernels chosen at run time, which safe Rust without `-C target-cpu` does not reach; sorting random
values or along an axis; `argmax` along the last axis, `average`, constant and reflect `pad`, `fftshift`, long `convolve` and
`correlate`, and some Unicode string functions (`str_len`, `rfind`, `zfill`, comparisons). On average, matrix products, solves,
decompositions, random numbers, broadcasting and masked arrays are faster.

## Tests

`tests/golden/generate.py` (with the files in `tests/golden/cases/`) runs about 3,800 small cases through NumPy and writes `tests/golden/ndarray_cases.tsv`;
`tests/test_suite/numpy_parity.rs` runs the same cases, by name, through `num-rs` and fails on any difference in a result,
in its type, or in the name of the exception. To add a case, add it to both and run `python3 tests/golden/generate.py` from
this directory. The pipeline's `numpy-parity` stage (nightly or by name) regenerates the file with the image's NumPy and
fails if it changed.
