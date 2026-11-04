---
title: Performance
nav_order: 4
has_children: true
---

# Performance

Two questions, two catalogs, both committed with their raw results so any change can be compared with the last run.

| Question | Catalog | Baseline | Page |
|---|---|---|---|
| Is `num-rs` as fast as NumPy? | `num-rs/benches/catalog.rs` against `catalog.py` | NumPy 2.5.4 | [num-rs against NumPy](num-rs.md) |
| Is `lapack-rs` as fast as Fortran LAPACK? | `lapack-rs/benches/catalog.rs` | reference LAPACK, gfortran `-O3 -funroll-loops` | [lapack-rs against Fortran LAPACK](lapack-rs.md) |

## Result in one paragraph

Across 133 compared cases `num-rs` is, by geometric mean, 1.54 times as fast as NumPy (faster in 110 cases). It is well ahead on matrix products, broadcasting, strings (1.7 on average), masked arrays (2.1) and statistics (2.0), level with NumPy on `min`/`max`, `argmax`, `take`, `searchsorted`, copies and FFTs of powers of two, ahead on `power` of a million values (1.85 with a scalar exponent, 1.17 with two arrays), sorting of data with few distinct values (3 to 4 for a million), and behind on sorting random data (0.76), `exp` (0.65 to 0.73), `polyfit`, `einsum` of a trace and FFTs of lengths that are not a power of two (about 0.5). `lapack-rs` is, over 2284 cases, 1.13 times Fortran's time by geometric mean: 509 are faster than Fortran, 339 within 5%, and none is more than four times slower. The numbers, and what was done and not done for each group, are in the pages below; [Rationale](rationale.md) says why.

## Pages

- [Methodology](methodology.md): what is timed, how, and what the factor means.
- [num-rs against NumPy](num-rs.md): every case.
- [lapack-rs against Fortran LAPACK](lapack-rs.md): every group, the extremes.
- [Rationale](rationale.md): the design decisions behind the numbers.

## Caveats

- One machine (see the page of each), one run per commit, nine samples per num-rs case. A shared CI runner moves timings by a few percent from night to night, which is why the CI job reports differences rather than failing on them by default.
- `num-rs/perf` was measured with the workspace build (x86-64-v3, no `simd` feature). `lapack-rs/perf` (committed 2026-11-03) was measured before the x86-64-v3 setting was added to the workspace (2026-11-04) and has not been re-measured.
- The `simd` feature was timed separately while it was developed and is not part of the committed baseline.
