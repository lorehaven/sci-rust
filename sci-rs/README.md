# sci-rs

SciPy in Rust, on [num-rs](../num-rs) (NumPy) and [lapack-rs](../lapack-rs) (LAPACK). The layout is SciPy's:
`scipy.constants.c` is `sci_rs::constants::c`, `scipy.linalg.toeplitz` is `sci_rs::linalg::toeplitz`, so a SciPy name is found under
the same name (the [scipy-tracker](../external/scipy-tracker) reads it that way and says what is still missing).

```rust
use sci_rs::constants;

assert_eq!(constants::c, 299_792_458.0);
assert_eq!(constants::value("Boltzmann constant").unwrap(), 1.380649e-23);
```

## What is there

| module | routines |
|---|---|
| `constants` | every constant of `scipy.constants` (the same doubles, derived with SciPy's arithmetic), `physical_constants` with all 445 entries of CODATA 2002 to 2022, `value`, `unit`, `precision`, `find`, `convert_temperature`, `lambda2nu`, `nu2lambda` |
| `linalg` | the special matrices: `toeplitz`, `circulant`, `hankel`, `hadamard`, `leslie`, `block_diag`, `companion`, `helmert`, `hilbert`, `invhilbert`, `pascal`, `invpascal`, `dft`, `fiedler`, `fiedler_companion`, `convolution_matrix` |

Each routine is checked against SciPy by `tests/golden/generate.py` (SciPy's results for each case, as Python prints them) and
`tests/test_suite/*_parity.rs` (the same case in Rust): the doubles must be the same bit for bit, signed zeros included.
`python3 tests/golden/generate.py` rewrites `scipy_cases.tsv` (with the SciPy named in its first line);
`tools/gen_codata.py` rewrites `src/constants/codata.rs` from SciPy's table. The nightly stage `scipy-parity` regenerates the cases
and runs the tests.

No `unsafe`, no C or Fortran: the linear algebra will run on `lapack-rs`.
