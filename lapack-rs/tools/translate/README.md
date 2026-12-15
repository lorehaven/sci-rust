# Translation tooling

Scripts that produced most of the routine modules in `src/` from the Fortran
in `external/lapack`, and the parity tests that go with them. They are kept so
a reference bump (see the top-level README, "Reference version") can be
ported the same way. Everything the scripts emit is a *starting point*: the
result must pass `cargo test --test fortran_parity`, which is the only
authority on correctness.

## Setup

The scripts expect

- the repository at `/mnt/extdrive/projects/lorehaven/sci-rust` (edit the path
  or symlink it; it is hard-coded in a handful of scripts),
- a scratch directory `/tmp/lapack-rs-translate` — run `./setup.sh` to create
  it (it also copies `split/`, see below),
- `python3` and, for `sigs.py`, a built `cargo doc --no-deps -p scirust-lapack`.

## Pipeline

| script | role |
| --- | --- |
| `f2rs.py` | Fortran 77 → Rust statement translator |
| `gen_fn.py` | Builds one Rust function from a Fortran routine (uses `f2rs.py`; looks in `split/` first for routines that live inside another reference file) |
| `autocall.py` | Rewrites `CALL`s to the crate's own signatures |
| `sigs.py` | Extracts crate signatures from rustdoc (`--build` refreshes them) |
| `asm_generic.py`, `asm_rcond.py`, `assemble_*.py` | Assemble the four precisions of a routine family into one module |
| `ffigen.py` | Generates the `extern "C"` declarations and `build.rs` `SOURCES` entries for the parity harness. **Review its output**: it adds bogus `SRC/<x>.f` entries for routines that live inside other files — delete those, a listed-but-missing file silently disables the whole parity suite (always check the test count) |
| `gen_*_test.py` | Parity-test generators for particular families (gels*, svxx, rfsx, trsyl3, ...) |
| `gen_xblas_shim.py` | Generates `tests/shared/xblas_shim.f90` (see XBLAS below) |
| `run_matgen.py`, `matgen_spec.py` | The `TESTING/MATGEN` generators: `python3 run_matgen.py latms latmr ...` writes `src/<root>.rs` for the precisions listed in `matgen_spec.py` (option characters as `char`, `INFO` as `Result`/`Ok(info)`); copy `external/lapack/TESTING/MATGEN/*.f` into `/tmp/lapack-rs-translate/split/` first. `lahilb_cplx.rs`, `laran.rs`, `larnd.rs` and `larot.rs` are hand-written |
| `run_*.py`, `post_*.py` | One-off drivers/post-processing for individual modules (`run_stebr.py`, `post_tgk.py`, ...) — read them as worked examples |
| `split/` | Routines that sit inside a larger reference file (`DBSORT`, `DLARRB_TGK`, ...), extracted by hand so `gen_fn.py` can find them |

Typical flow for a new routine: `setup.sh`, `python3 sigs.py --build`, run the
relevant `run_*.py`/`gen_fn.py`, hand-fix what the translator cannot express, add the module to `src/lib.rs`, run
`ffigen.py` for the harness, then iterate on the parity test.

## XBLAS

By default `build.rs` links `tests/shared/xblas_shim.f90`, a quad-precision
stand-in for the XBLAS kernels the `*rfsx`/`*svxx` routines call. To check
against the real library instead, build netlib `xblas-1.0.248`
(`./configure && make`, C) and run the tests with
`XBLAS_DIR=<dir containing libxblas.a>`; `build.rs` then links it in place
of the shim and sets `cfg(real_xblas)`, which skips the few direct-kernel
shapes the real library rejects (empty problems, `kl >= m`/`ku >= n`, and
`gemv2` with `lda < n`). Both modes pass bit-for-bit.
