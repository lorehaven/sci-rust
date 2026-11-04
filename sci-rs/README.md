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
| `linalg` | the special matrices (`toeplitz`, `circulant`, `hankel`, `hadamard`, `leslie`, `block_diag`, `companion`, `helmert`, `hilbert`, `invhilbert`, `pascal`, `invpascal`, `dft`, `fiedler`, `fiedler_companion`, `convolution_matrix`); LU and Cholesky (`lu`, `lu_factor`, `lu_solve`, `cholesky`, `cho_factor`, `cho_solve`), `solve` (general, symmetric, positive definite), `solve_triangular`, `inv`, `det`; `svd`, `svdvals`, `diagsvd`, `orth`, `null_space`, `pinv`, `lstsq`, `eig`, `eigvals`, `eigh`, `eigvalsh`, `qr` (also with pivoting), `rq`, `polar`, `norm`; `schur`, `rsf2csf`, `hessenberg`; the matrix functions `expm`, `cosm`, `sinm`, `tanm`, `coshm`, `sinhm`, `tanhm`, `sqrtm`, `funm`, `signm`; `logm`, `fractional_matrix_power`, `expm_frechet`, `expm_cond`; `qz`, `ordqz`; the equations `solve_sylvester`, `solve_continuous_lyapunov`, `solve_discrete_lyapunov`, `solve_continuous_are`, `solve_discrete_are`; the banded and tridiagonal routines `solve_banded`, `solveh_banded`, `cholesky_banded`, `cho_solve_banded`, `eig_banded`, `eigvals_banded`, `eigh_tridiagonal`, `eigvalsh_tridiagonal`; `solve_toeplitz`, `solve_circulant`, `matmul_toeplitz`, `matrix_balance`, `ldl`, `pinvh`, `cdf2rdf`, `ishermitian`, `subspace_angles`, `orthogonal_procrustes`, `khatri_rao`, `issymmetric`, `bandwidth` |

Each routine is checked against SciPy by `tests/golden/generate.py` (SciPy's results for each case, as Python prints them) and
`tests/test_suite/*_parity.rs` (the same case in Rust): the construction-only routines (constants, special matrices) must give the same doubles bit for bit, signed zeros included; the LAPACK-backed ones are compared to ten significant digits, as `num-rs` does for `linalg` (the last digits depend on the BLAS).
`python3 tests/golden/generate.py` rewrites `scipy_cases.tsv` (with the SciPy named in its first line);
`tools/gen_codata.py` rewrites `src/constants/codata.rs` from SciPy's table. The nightly stage `scipy-parity` regenerates the cases
and runs the tests.

No `unsafe`, no C or Fortran: the linear algebra runs on `lapack-rs`.
