---
title: Arrays
parent: Guides
nav_order: 2
---

# Arrays

Five array types live in the workspace. They do different jobs and share only the vocabulary of shape and element type.

| Type | Crate | Shape | Indexing | Layout | For |
|---|---|---|---|---|---|
| `FortranArray<T>` | fortran-array | n-dimensional | 1-based | column-major | LAPACK and BLAS arguments |
| `PythonArray<T>` | python-array | one dimension | 0-based, negative from the end | `Vec<T>` | Python `list` semantics |
| `NdArray<T>` | num-rs | n-dimensional, strided | 0-based | C-order by default | NumPy semantics |
| `StringArray` | num-rs | n-dimensional | 0-based | strings packed in one buffer | whole-array string operations |
| `MaskedArray<T>` | num-rs | as its data | 0-based | data plus a mask | `numpy.ma` |

## `BaseArray` (base-array)

`base-array` defines the trait the array crates implement, plus the small pieces they share: element, scalar (real and complex capabilities), element-wise and range indexing, slices and slicing, and masking by logical conditions. It depends on `num-core` only for the numeric traits. See its [API reference](../crates/base-array/api.md).

## `FortranArray` (fortran-array)

A flat `Vec<N>` plus a shape. Element `(i, j)` of an `m` by `n` array is at flat position `(i-1) + (j-1)*m`: column-major, one-based, exactly what Fortran code and the LAPACK documentation assume. This is what lets `lapack-rs` keep Fortran's indexing arithmetic line for line, and is the reason it, not `NdArray`, is the argument type of every LAPACK routine. `get_data` exposes the flat storage; `MatRef` and `MatMut` are views of a matrix with a leading dimension, the `lda` of the Fortran signature; the `get!`, `slice!` and `slice_index!` macros index it.

```rust
use fortran_array::prelude::*;

// the matrix [[0, 1], [2, 3]]: data is listed column by column
let a = FortranArray::new(&[0.0, 2.0, 1.0, 3.0], &[2, 2]);
```

## `PythonArray` (python-array)

A Python `list` in Rust: `append`, `insert`, `remove`, `pop`, `sort`, `reverse`, slicing with steps (`a[::-1]`), slice assignment and deletion, comparison, `repr`, and the built-ins that take a list. Where Python raises, the method returns a `ListError` carrying the exception's name and message. Its behaviour is held to CPython's by golden files (`scripts/ci-python-parity.sh`); `num-rs` uses it only in tests.

## `NdArray` (num-rs)

```text
NdArray<T> { shape, strides (in elements), offset, data: Rc<RefCell<Vec<T>>> }
```

- **Views share the buffer.** `slice`, `t`, `transpose`, `broadcast_to`, and `reshape` of contiguous data return a new `NdArray` with its own shape, strides and offset over the same `Rc<RefCell<Vec<T>>>`. Writing through a view changes the array it came from, as in NumPy. Anything that cannot be a view (`reshape` of a non-contiguous array, fancy indexing, arithmetic) copies.
- **Strides count elements**, not bytes; a broadcast dimension has stride 0.
- **C-order**, as NumPy's default.
- **The element type is a Rust type** (`f64`, `i32`, `bool`, `Complex<f64>`, `String`, ...). NumPy's promotion table is implemented by the `ResultType` and `Number` traits, so `i32 + f64` is `f64` as in NumPy.
- **Single-threaded objects.** `Rc<RefCell<..>>` makes `NdArray` neither `Send` nor `Sync`. Kernels that use threads (sort, large reductions) work on slices borrowed from the buffer inside one call.
- **Linear algebra** goes through `lapack-rs`: `linalg` copies the data into a `FortranArray` (row-major to column-major), runs the routine and copies the result back.

## `StringArray` (num-rs)

An `NdArray<String>` owns one heap string per element, so a function that builds a new string per element (`add`, `upper`) allocates once per element. `StringArray` keeps the text of all elements in one `String` plus a vector of end offsets, the way NumPy lays out a `U` array, and its functions write results into one buffer. Results are the same as the `NdArray<String>` functions; ASCII text takes a byte-wise path and other text the character-wise code. This is where the largest speed-ups in [num-rs against NumPy](../performance/num-rs.md) come from (`strings.upper` 100000: 21 times).

## `MaskedArray` (num-rs)

Data plus a boolean mask (`true` = masked); the mask is absent for `numpy.ma.nomask`. Following `numpy/ma/core.py`, a result is masked where any operand is masked or where the operation leaves its domain (`sqrt` of a negative, division by zero); there the data keeps the first operand's value. Reductions fill masked entries with the identity of the operation and run the ordinary reduction, so they add in NumPy's order, bit for bit.

## Other array-likes in num-rs

`DatetimeArray` holds `datetime64` / `timedelta64` values with units, and `polynomial` has the series classes; both are described in the [num-rs API reference](../crates/num-rs/api.md).
