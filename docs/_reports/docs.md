# Documentation report

Findings made while writing the book. `_reports/` is excluded from the site (`_config.yml`).

## Found stale or wrong

- `lapack-rs/README.md` is a one-line description plus the reference-version note; it does not mention the module layout (`lapack_rs::<routine>::{s,d,c,z}<routine>`), the `Result<i32>` convention for `INFO` or the `*_work_size` functions. The book states them; the README could point to the book.
- `array/base/src/lib.rs` and `array/fortran/src/lib.rs` document the crates with a heading only. The crate pages here describe them from the code; the crates' own documentation should carry the same text.

## Not documented in the code (so thin in the API reference)

- Most `num-rs` functions have a one-line doc comment. Purpose is therefore a sentence, and input and output come from the generated parameter and return tables; NumPy's own parameter descriptions (defaults, `axis`, `out`, `keepdims`) are not repeated. A pass over the doc comments of the highest-traffic functions (`sum`, `mean`, `sort`, `concatenate`, `linalg::*`, `fft::*`) would improve the book most.
- `lapack-rs` module docs (Purpose, Arguments, Errors, Returns) exist for the routines where someone wrote them; modules with only a signature show only that.
- Dtype promotion (`ResultType`, `Number`) has no prose in the code beyond the trait docs.

## Open questions

- `lapack-rs/perf` was measured before the x86-64-v3 build setting. Re-run `ci-lapack-bench.sh` to refresh it; the page `performance/lapack-rs.md` then updates by regenerating.
- The `simd` feature has no committed baseline: the numbers in the book are the stable build. A nightly run of `NUMPY_BENCH_SIMD=1 scripts/ci-numpy-bench.sh` would give one.
- Whether to publish the book: `anvil docs build` produces the site; no CI job builds it yet.

## Generated, not hand-written

`crates/*/api*.md`, `performance/num-rs.md`, `performance/lapack-rs.md`: `python3 scripts/gen-docs.py`. Counts of the last run are in `stats.json`.
