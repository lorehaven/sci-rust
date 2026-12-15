# lapack-rs

On crates.io: `scirust-lapack` (`cargo add scirust-lapack`), imported as `lapack_rs`. Part of [sci-rust](https://github.com/lorehaven/sci-rust); documentation: <https://lorehaven.github.io/sci-rust/>.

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

## Coverage

Every routine in the reference `SRC/`, `BLAS/SRC/` and `INSTALL/`, plus the
test-matrix generators in `TESTING/MATGEN/` (`lagge`, `lagsy`, `laghe`,
`large`, `laror`, `larot`, `latm1`..`latm7`, `latme`, `latmr`, `latms`,
`latmt`, `lahilb`, `lakf2`, `laran`, `larnd`), is implemented in each
precision it exists in: 2389 routines, tracked in `external/lapack-tracker`.
Not included: the `SRC/DEPRECATED/` routines and the C interfaces
(`LAPACKE`, `CBLAS`).

Each routine is checked bit for bit against the reference Fortran, built
with `-O0 -ffp-contract=off`, by `tests/fortran_parity.rs` (LAPACK, BLAS) and
`tests/matgen_parity.rs` (MATGEN).

## Differences from the reference

- **Errors.** An illegal argument is returned as
  `Err(LapackError::invalid_argument(i, ..))` with `i` the position the
  reference passes to `XERBLA`; nothing is printed and nothing stops.
  Positive `INFO` values are returned as `Ok(info)` where the routine reports
  them.
- **Workspace.** `LWORK` is the length of `work`. There is no `LWORK = -1`
  query; a `*_work_size` function returns the optimal length, and `WORK(1)`
  is written on exit as the reference does. The reference sometimes
  documents too small a workspace (`laed1`); `laed1_work_size` gives a bound
  that suffices.
- **Arrays.** `FortranArray` with 1-based indexing; sub-arrays passed to a
  callee are copied in and out, so a routine that relies on a callee
  reading or writing *beyond* the array it was handed (as `larot` does for
  the corner elements of a band) needs the caller to allocate that room.

## Where bit-exactness is established

Finite data across all routines, plus infinities, NaNs, signed zeros and
denormals for BLAS levels 1-3 (a representative subset), the scalar helpers
(`lapy2`, `lapy3`, `ladiv`, `lartg`, `lartgp`, `las2`, `lasv2`, `lassq`,
`larfg`), `lange`, `lansy`, `getrf` and `potrf`
(`parity_blas_non_finite`, `parity_lapack_non_finite`,
`parity_nan_inf_rotations`).

Elsewhere NaN results can differ: gfortran compiles `MAX`/`MIN` so that
which operand wins a NaN (or a tie between `0` and `-0`) depends on how the
operands were generated, so it cannot be reproduced by one rule. `lasq1` and
`las2` follow the reference's observed behaviour; other routines use
`f64::max`/`f64::min` (a NaN operand is ignored).

## Reference quirks the port does not reproduce

- `zlatmt`/`clatmt` call the *real* `DLARND( 5, ISEED )` (an undefined
  distribution), so the reference stores whatever the stack held in `DUMMY`,
  which can end up in elements outside the band. The port returns `0` there;
  `tests/matgen_parity.rs` skips only those elements.
- `dlagsy` with `K = 0` and `N > 1` makes the reference call `DGEMV` with a
  negative dimension (`XERBLA`); the port returns an error for `k` outside
  `1..=n-1` when `n > 1`.

## Performance

`perf/report.html` (summary in `perf/report.md`, data in `perf/results.csv`
and `perf/raw.tsv`) compares every routine a call could be generated for
against the reference built with `gfortran -O3`: 2284 of 2284 cases timed on
both sides with agreeing results (geometric mean Rust/Fortran 0.927, i.e. 1.08 times as fast; BLAS 0.84,
single precision 1.02, double 0.97, complex 0.89 and 0.83; the slowest
routines of more than a microsecond are about 2-3.2x slower: `slatm6`, `sgbcon`,
`slansf`, `sgbrfsx`, `ssytrf_aa`). The numbers are in the book's performance pages.

Reproduce:

```sh
python3 lapack-rs/tools/translate/sigs.py --build      # after `cargo doc --no-deps -p scirust-lapack`
python3 lapack-rs/tools/prune_bench_catalog.py         # regenerate benches/catalog/generated.rs
LAPACK_BENCH=1 cargo bench -p scirust-lapack --bench catalog -- --out target/catalog.tsv
python3 lapack-rs/tools/catalog_report.py target/catalog.tsv
```

Each (routine, side) runs in its own child process, so a case that stops in
`XERBLA` or crashes costs only its row; `benches/catalog/skipped.txt` and
`compile_skips.txt` list the routines the generator could not build a call
for. Timings under 50 ns are reported but not used. The older criterion
benchmark (`benches/fortran_vs_rust.rs`, `tools/bench_report.py`) is kept for
a fixed set of kernels at several sizes.

To see why a routine is slower than the reference, count what the CPU does per call with
`python3 lapack-rs/tools/counters.py dgebal ssytri_3 ...`. The catalog harness reads the hardware
counters through `perf_event_open` (user space only, no root: `perf_event_paranoid` of 2 or less) and the
script prints cycles, IPC and, as Rust/Fortran, instructions, branch misses, L1D and dTLB read misses,
front-end stalls and page faults for both sides. (Valgrind instruction totals include the harness's input
copies, so they mislead for short calls; these counters cover only the timed batches.)

### Sub-array windows

The translated routines pass a callee the sub-array it would have received as
a Fortran address by copying it (`helpers/win.rs`). Two passes keep that from
dominating:

- `tools/tighten_windows.py` sizes each copy from the callee's documented
  dimensions and gathers strided vectors compactly instead of copying the gaps;
- `tools/view_windows.py` goes further for the plane-rotation kernels of
  `gbbrd` and the `?larot` calls of `latms`/`latmt` (`?largv`, `?lartv`, `?rot`, `larot`): they run on in-place views of the
  parent array (`helpers/cells.rs`) with no copy at all.

The reasons the port is where it is, in one paragraph: sub-array copies were the dominant cost of the literal translation, so
the work was removing them (compact windows, in-place views, slice-level `gemv`/`ger`/`trsv` kernels, packed routines that stop
copying the triangle), then running four dot products side by side in the transposed `gemm`-family kernels (same operations,
same order, so the results stay bit for bit). Every such step is checked by the parity tests; none changes an operation or its
order. The committed run (`perf/`) has a geometric mean of 0.927 Rust time over Fortran time (1.08 times as fast), a median
of 0.98, BLAS 0.84, single precision 1.02, double 0.97; no routine is above 10x and 22 are 2x or more slower (of the
routines that take more than a microsecond the slowest are `slatm6`, `sgbcon`, `slansf`, `sgbrfsx` and `ssytrf_aa`, about 2-3.2x; the
slowest overall also include short calls such as `sorcsd2by1`, `?lagtm` and `?laqp3rk`).
The step-by-step history, with the figures of each commit, is in
[`PERFORMANCE_HISTORY.md`](PERFORMANCE_HISTORY.md).
