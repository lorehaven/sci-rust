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
both sides with agreeing results (geometric mean Rust/Fortran 0.975, i.e. 1.03 times as fast; BLAS 0.86,
single precision 1.13, double 1.04, complex 0.96 and 0.81; the slowest
routines of more than a microsecond are about 2.2-3.4x slower: `zlasr`, `sgbmv`,
`slatm6`, `sgbcon`). The numbers are in the book's performance pages.

Reproduce:

```sh
python3 lapack-rs/tools/translate/sigs.py --build      # after `cargo doc --no-deps -p lapack-rs`
python3 lapack-rs/tools/prune_bench_catalog.py         # regenerate benches/catalog/generated.rs
LAPACK_BENCH=1 cargo bench -p lapack-rs --bench catalog -- --out target/catalog.tsv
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

Together with inline array indexing and an allocation-free shape in
`fortran_array`, `dgbbrd` went from about 17,000x to 2.4x the reference time
(`zgbbrd` 1.3x), `dlalsd` from about 380x to 3.4x, and the 61 routines of the
affected families from a geometric mean of 55x to 3.7x. `perf/` holds the full run after these
changes: 2284 of 2284 cases compared (the catalog's inputs were corrected and its generator now covers
mixed-precision, fixed-size-array, selection-callback and integer-coded-option signatures, so 676 more
routines are timed), geometric mean 1.20x (was 2.5x), no routine above 10x (was 100). The slowest are
`?lapmr`/`?lapmt` (3-3.5x, but 100 ns calls) and `?latmr`, `bdsvdmr3`, `?lalsd`, `?sb2st_kernels` (3-3.8x).

Applying reflectors and the triangular solves in place (slice-level `gemv`, `ger`,
`larf1f`/`larf1l`; column-slice `trsm`), running four dot products side by side in the
transposed `gemm`/`syrk`/`herk`/`trmm`/`trsm` kernels (same operations, same order), and
updating in place instead of copying blocks around `syr`, `gemv` and `gemm` brought the
QR family to about 1.1x (`dgeqr2` 1.08x, `dorgqr` 1.08x), `dgemm`/`sgemm` to 0.9x,
`dpotrf2` to 1.3x, `dlauum` to 1.4x, `dormqr` to 1.35x and `dsptrf` to 1.5x. `dsygst` (1.5x), `dgbtrf` (2.2x), `dlarft` (1.4x) and `dtpqrt2` (2.2x)
followed, then the packed routines (`?pptrf` 1.1x, `?tptri` 0.95x, `?tfttp`/`?tpttf` 0.8-1.8x,
`dsycon` 1.3x, `dspcon` 1.5x) once they stopped copying the packed triangle at every step.
`?gesc2` (0.8-1.0x for the real routines), `?gghrd` (about 1.1x) and `?lall2` (complex 0.9x, real 2-3x)
stopped copying vectors and trailing blocks. Packed `?sptrd`/`?hptrd`, `?laror`/`?large` and `?pocon` (through `trsv` on views) followed. `?lagge`/`?lagsy`/`?laghe` (now 1.0-1.7x) and `?lalsd` (2.5-3.5x, down from 3-4.5x) followed. Four-column `gemv` and `gemm_w` on views, `lasr` on column slices, direct rotation kernels in the band reductions and `lar1v` on views followed (`?sbev` 1.2-1.5x, `?sbgv` 2-2.5x, `?lall2` about 1.1x). Giving the catalog valid arguments (`tools/gen_bench_catalog.py` now carries each routine's documented
contract) exposed routines that had never been timed: `?bdsvdmr3` was 57-136x (windows copied
to the end of `work` on every call, now clamped) and is 3x; `?tgsyl`, `?larzt`, `?tplqt2`,
`?tpqrt2` and `?sygs2` stopped copying whole arrays; `?gbtf2`, `?getf2`, `?geqrt2`, `?trti2`,
`?lauu2`, `?getri`, `?sytrd` and `?gehrd` work in place; the packed and triangular BLAS-2
kernels sweep memory in the reference's order (a cold sawtooth read cost `?tpmv` 3x); complex
division no longer branches on data. The median is now 1.19x. 22 cases are calls under 3 ns (flagged: the ratio is mostly loop overhead); 13 get
the same positive `INFO` from both sides on the generated input (non-convergence, a singular pivot)
and are compared on that path. Along the way the catalog found `?gtts2`, which treated `ITRANS` above 2 as
a plain transpose where the reference conjugates (fixed), and `?tgex2` copying its whole workspace. Rotating two vectors of one array in place (`?tgsja`, `?lals`) took `?ggsvd3` from 4.8-5.2x to 2.2-3.0x (complex 1.3-2.0x), and slice loops in `?gbequ`/`?gbequb` took them from 2-3.7x to 1.1-1.8x. `?lar1v_tgk` on views, work windows clamped to what the callee touches, and the `Z` matrix window limited to its `n + 1` columns took `?bdsvdmr3` from 3.1-3.7x to 1.7x (`_work` form 2.3-2.7x to 1.2-1.3x) and `?gesvdmr3` from 2.5-2.9x to 1.9-2.1x. Further window work: workspace windows of `?gebrd`/`?ormbr`/`?geqrf`/`?gemqrt`/`?orgqr`/`?bbcsd` and similar blocked routines are now fresh buffers bounded by what the callee can use (`tools/scratch_win.py`, `tools/scratch_generic.py`); read-only offset-0 windows are the parent array itself (`tools/direct_win.py`); BLAS-1 kernels, `?lange`, `?lassq`, `?laswp` and `?lacgv` take views and get in-place views of the caller's arrays (`tools/views_generic.py`). `?latmr` went from 2.9-3.5x to 1.0-1.5x, `?gelsy` from 2.2-3.6x to 1.3-1.8x, `?trevc` from 2.0-3.1x to 1.5-1.6x, `?gelst` from 1.9-2.7x to 1.4-1.9x, `?gesvdmr3` to 1.3-1.6x. About 4,100 of the 9,600 window copies are gone (5,500 left); `?lals0`/`?lalsa`/`?gemv`/`?ger` and the window helpers themselves now take views (`?lalsd` went from 2.0-3.3x to 1.8-2.3x); the rest feed LAPACK drivers that still take `FortranArray`, mostly `?lasda`, `?gesvd`, `?bbcsd`, `?gebrd`, `?orgqr` and their kits. For the last four the copies are no longer what costs: their instruction counts are at or below Fortran's. `?tgevc` went from 3.3x to 1.5x (slice loops for its dot products and updates, `?laln2` on views of stack arrays), `?trevc` from 1.6x to 1.2x; `vget` copies contiguous runs with `to_vec`; the dot products of `?trevc3` run over slices (`?trevc3` from 2.3-2.5x to 1.4x). Catalog: geometric mean 1.16x, median 1.16x, nothing above 4x, 94 routines between 2x and 4x (the slowest are 5-350 ns calls and `?slarrv`). Windows of blocks that share one array with a written block of the same call (the recursive and blocked algorithms: `?lallm`, `?trsyl3`, ...) stay copies for the read operands and are written in place for the result: safe Rust cannot lend two interleaved column blocks of one array at once. Wrappers that handed a callee the whole caller workspace (`?hgeqz` inside `?laqz`, `?gejsv`, `?larfb_gett`, `?tprfb`, `?ggevx`, `?tgsna`) now pass only what it uses; the `?geev`/`?gees`/`?ggev` families cap their workspace windows at `300 n + 4160` entries, which is past where any callee's blocking changes. `?laqz2/3` went from 3.4-5.0x to 1.3-1.6x. `?dgehd2` applies its reflectors in place (1.8x to 1.0x) and the Francis sweeps of `?lahqr` and `?hgeqz` update three adjacent rows or columns through slices: `?hseqr` 1.7-2.0x to 1.05x, `?gees` 1.8-2.0x to 1.15-1.3x, `?geev` 2.0-2.4x to 1.6-1.8x. `?lasda` takes views and its callers in `?lalsd` cut the workspace partitions out of `work`/`iwork` in place (`split_ranges`), taking `?lalsd` from 1.8-2.2x to 1.3-1.8x. `?larfb` applies its reflectors through views of `C` (no block copies around `gemm`/`trmm`): `?geqr` 1.5-2.0x to 1.2-1.5x, `?getsls` 1.4-1.9x to 1.1-1.4x, `?gelq` 1.7-2.9x to 1.4-2.2x; `?latsqr`/`?laswlq` update the big block in place; `?lantp` reads the packed triangle where it lies instead of unpacking it (2.2x to 1.0x). `?gebal` runs its norms, pivot searches and scalings over strided views instead of copies (1.8-1.9x to 1.5x), `?sytri_3` writes its `trmm`/`gemm` blocks in place (2.0x to 1.5x), the `gemm` operands of `?gelqt3`/`?geqrt3` are views (`?gelqt` 1.8-1.9x to 1.6x), `?potf2` and `dot_buf` work on slices (`?lauu2` 1.5-2.2x to 1.1-1.8x). Hardware counters showed the rest of the long tail (`?sbgv`, `?gbmv`) to be extra instructions per call, not copies. The biggest of those was `rot_cells`: a unit-stride rotation of two vectors in one array now runs over two slices that the compiler vectorizes (`?sbgv*` 2.1-2.7x to 1.5-1.7x, `?ggsvd3` 2.2-3.0x to 1.5-1.6x, `?gbbrd` 2.2-2.7x to 1.5-1.7x with the `?gbbrd` rotation kernels on the checked cell paths, `tools/cells_calls.py`). The `?posvxx` growth-factor call got a window of `2 n` entries instead of the whole workspace (`?posvxx` 2.2-2.9x to 1.0-1.2x). Of the 29 routines more than 2x slower than Fortran with a Fortran time of 100 µs or more, 17 are now below 2x: `?her2k` runs its update over column slices (`cher2k` 2.3x to 0.8x), the two-stage band drivers apply their reflectors through views (`larf`, `larfx`, `larfy` take views; `?sb2st_kernels` no longer copies windows) and no longer zero-fill and copy the caller's whole workspace (`?hbev*_2stage` 2.4-2.6x to 1.0x, `?sbev*_2stage` 2.1-2.3x to 1.2-1.4x), `?gghd3` rotates and updates over column slices (`sgghd3` 2.3x to 2.0x), and `?syevd`/`?spevd`/`?sbgvd`/`?sbevd` pass their callees workspaces of the optimal length instead of the caller's whole `work`. `?skewsyr2` has a unit-stride slice path (2.2x to 1.1x), `?gemm` with `op(B)` takes four values of `l` per pass over a column of `C` like the `A*B` form (`?gelq`/`?gelqt` 1.1-1.2x faster, `dgelq` 2.1x to 1.9x), and `?ggbal` counts the non-zeros once. `?orcsd`/`?uncsd` stopped handing their recursive call the caller's whole workspace (`dorcsd` 2.5x to 1.2x, `zuncsd` 2.7x to 1.5x), the QR / LQ wrappers of `helpers/jsv.rs` copy only the part of the workspace a blocked callee can use, and the back-transformation of `?tgevc` runs over column slices (`?ggev3` 2.2-2.4x to 1.8x). `?laqp2` applies each reflector to the trailing columns in place (it copied the whole block every step) and `?ggsvp3` hands its callees windows of the size they use: `?geqp3` 1.6x to 1.2x, `?ggsvp3` 1.7-2.2x to 1.2-1.3x. Left above 2x with a Fortran time of 100 µs or more: `sgelq`, `clauu2`, `sgghd3` and `dlarft_lvl2`.
