# lapack-rs

LAPACK reimplementation in Rust

## Reference version

Every routine is checked bit-for-bit against the reference Fortran LAPACK
(`tests/fortran_parity.rs`, built from `external/lapack`). The current code
matches:

- upstream <https://github.com/Reference-LAPACK/lapack>, commit
  `472b3a0fcbc5e90bf30a41b13ead24e40fff54ce` (2026-10-30, `v3.12.1-949-g472b3a0fc`)

The parity tests compare against whatever is checked out in `external/lapack`,
so moving that tree to another commit makes tests fail wherever upstream changed
behaviour. Treat a bump as a deliberate step: check out the new commit, run
`cargo test --test fortran_parity`, port what changed, and update the hash above.

### XBLAS

`*rfsx`/`*svxx` parity runs against a quad-precision shim by default; with
`XBLAS_DIR=<dir containing libxblas.a>` (netlib xblas-1.0.248) the real
library is linked instead. Both pass bit-for-bit. See `tools/translate/README.md`.
