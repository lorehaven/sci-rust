# num-rs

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
| input and output | `frombuffer`, `fromstring`, `fromfile`, `loadtxt` (path or text), `tobytes`, `tofile`, `byteswap`, `getfield`, `base`, `data`, `setflags` (read-only arrays) |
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
| elementwise | `+ - * / %` and unary `-` with broadcasting (arrays and scalars), `equal`, `not_equal`, `less`, `less_equal`, `greater`, `greater_equal`, `map`, `zip_with`, `astype` |

## How it differs from NumPy

- The element type is a Rust type (`NdArray<f64>`), not a runtime `dtype`; mixed-type arithmetic is a compile error.
- Float functions follow NumPy's type rules through the `Promote` trait: `f32` stays `f32`, `i32`/`i64`/`u32`/`u64` become `f64`, `i16`/`u16` become `f32` (and 8-bit types too, where NumPy has `float16`). `sin(&NdArray<i32>)` is an `NdArray<f64>`. `floor`, `ceil`, `trunc` and `fix` leave integers alone, as NumPy 2 does. Binary functions and the operators take two arrays of any two number types and give NumPy's `result_type` (`ResultType`): `i32 + f64` is `f64`, `u8 * i8` is `i16`; integers wrap around on overflow as in NumPy, `/` divides as floats and `%` has the sign of the divisor. A few (`modf`, `frexp`, `ldexp`, `nextafter`, `spacing`, `logaddexp`) work on bits or constants of `f64` and take `f64`-promoting inputs only (integers of 32 or 64 bits, `f64`). Integer-only functions (`gcd`, `lcm`, `power_int`) take `i64`. `sin`, `exp`, `power` and the like are compared with NumPy to 12 significant digits (6 for `f32`), because NumPy's SIMD versions and libm differ in the last bit; everything else is compared exactly.
- `num_rs::linalg` runs the same LAPACK routines NumPy calls, on the Rust port in `lapack-rs` (`gesv`, `getrf`, `potrf`, `geqrf`/`orgqr`, `geev`, `syevd`, `gesdd`, `gelsd`), so signs and ordering of eigen- and singular vectors are LAPACK's and agree with NumPy's. Arrays are `f64` (or integers that become `f64`); stacks of matrices work for `solve`, `inv`, `det`, `slogdet`, `cholesky`, `eigh`, `eigvalsh`, `svd`, `pinv`, `matrix_rank`, `matrix_norm`; `eig`, `eigvals`, `qr` and `lstsq` take one matrix. `eig` returns complex arrays, as NumPy 2 does. Products add in index order where NumPy's BLAS adds in blocks, so the `la_` cases are compared to 10 significant digits (values below 1e-12 as zero).
- Operators panic on shapes that do not broadcast (`zip_with` gives the `ValueError`); everything else returns a `Result` whose
  `NumError` has NumPy's exception name (`kind().name()`) and message.
- `keepdims`, `out=`, `where=`, `dtype=` and the other keyword arguments are not there yet.
- `diagonal` and the other views are writable (NumPy makes `diagonal` read-only); `partition` sorts, which satisfies its contract.
- Not here: pickling (`dump`, `dumps`), `ctypes`, DLPack, record arrays (`numpy.rec`), `nditer` (`nested_iters`) and `iterable` (Rust knows at compile time what can be iterated).
- `empty` gives zeros (safe Rust has no uninitialised memory); `a == b` compares whole arrays, `a.equal(&b)` is NumPy's `==`.

## Tests

`tests/golden/generate.py` runs 1,390 small cases through NumPy and writes `tests/golden/ndarray_cases.tsv`;
`tests/test_suite/numpy_parity.rs` runs the same cases, by name, through `num-rs` and fails on any difference in a result,
in its type, or in the name of the exception. To add a case, add it to both and run `python3 tests/golden/generate.py` from
this directory. The pipeline's `numpy-parity` stage (nightly or by name) regenerates the file with the image's NumPy and
fails if it changed.
