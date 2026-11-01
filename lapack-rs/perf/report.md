# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1608** of 2073 cases (336 failed, 14 mismatch, 115 untimed)
- geometric mean of rust/fortran time: **1.31x**, median **1.27x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 202 |
| within 5% | 244 |
| 1.05-2x | 962 |
| 2-4x | 199 |
| 4-10x | 1 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.99x | 1.00x | 0.71x | 1.28x |
| BLAS level 2 | 54 | 1.15x | 1.02x | 0.61x | 2.85x |
| BLAS level 3 | 38 | 1.02x | 0.96x | 0.57x | 2.15x |
| LAPACK Hermitian (he) | 94 | 1.34x | 1.29x | 0.82x | 2.16x |
| LAPACK Hermitian band (hb) | 18 | 1.86x | 1.72x | 1.24x | 3.40x |
| LAPACK Hermitian packed (hp) | 30 | 1.30x | 1.29x | 0.96x | 2.24x |
| LAPACK Hessenberg (hs) | 4 | 1.42x | 1.54x | 0.83x | 2.12x |
| LAPACK RFP (hf) | 2 | 0.98x | 0.98x | 0.96x | 1.00x |
| LAPACK RFP (pf) | 8 | 1.28x | 1.26x | 0.96x | 1.82x |
| LAPACK RFP (tf) | 14 | 1.09x | 1.11x | 0.76x | 1.55x |
| LAPACK SPD band (pb) | 36 | 1.26x | 1.24x | 0.81x | 2.22x |
| LAPACK SPD packed (pp) | 28 | 1.16x | 1.12x | 0.79x | 2.92x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.53x | 1.49x | 0.98x | 2.89x |
| LAPACK SPD/HPD (po) | 44 | 1.27x | 1.27x | 0.65x | 2.85x |
| LAPACK auxiliary | 415 | 1.21x | 1.18x | 0.14x | 4.24x |
| LAPACK bidiagonal (bd) | 2 | 1.78x | 1.78x | 1.75x | 1.81x |
| LAPACK general (ge) | 176 | 1.44x | 1.42x | 0.71x | 2.78x |
| LAPACK general band (gb) | 40 | 1.67x | 1.74x | 0.88x | 3.06x |
| LAPACK general tridiagonal (gt) | 26 | 1.20x | 1.22x | 0.88x | 1.97x |
| LAPACK generalized (gg) | 36 | 1.61x | 1.44x | 1.00x | 3.57x |
| LAPACK generalized (pencil) (tg) | 1 | 1.11x | 1.11x | 1.11x | 1.11x |
| LAPACK orthogonal (or) | 55 | 1.35x | 1.27x | 0.68x | 2.99x |
| LAPACK orthogonal packed (op) | 2 | 1.15x | 1.15x | 1.10x | 1.20x |
| LAPACK other | 20 | 1.42x | 1.27x | 0.93x | 3.10x |
| LAPACK symmetric (sy) | 156 | 1.49x | 1.44x | 0.59x | 2.95x |
| LAPACK symmetric band (sb) | 18 | 2.60x | 2.66x | 1.82x | 3.23x |
| LAPACK symmetric packed (sp) | 44 | 1.59x | 1.54x | 1.01x | 2.34x |
| LAPACK symmetric tridiagonal (st) | 26 | 1.54x | 1.41x | 0.96x | 2.79x |
| LAPACK triangular (tr) | 34 | 1.20x | 1.20x | 0.52x | 2.08x |
| LAPACK triangular band (tb) | 12 | 1.18x | 1.27x | 0.74x | 1.43x |
| LAPACK triangular packed (tp) | 48 | 1.24x | 1.15x | 0.71x | 2.70x |
| LAPACK unitary (un) | 56 | 1.07x | 0.99x | 0.68x | 2.38x |
| LAPACK unitary packed (up) | 2 | 1.06x | 1.07x | 0.93x | 1.20x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| sla_gerpvgrw | 128 | 3.74 µs | 15.84 µs | 4.24x |
| slarrv | 128 | 687 ns | 2.48 µs | 3.61x |
| sgghd3 | 64 | 190.52 µs | 680.00 µs | 3.57x |
| clalsd | 128 | 104.49 µs | 369.83 µs | 3.54x |
| sggev3 | 64 | 387.91 µs | 1.35 ms | 3.47x |
| sla_gbrpvgrw | 128 | 476 ns | 1.62 µs | 3.41x |
| zhbevd_2stage | 128 | 641.78 µs | 2.18 ms | 3.40x |
| slahr2 | 128 | 59.76 µs | 201.00 µs | 3.36x |
| ssbgvx | 64 | 221.27 µs | 714.95 µs | 3.23x |
| zhbev_2stage | 128 | 678.45 µs | 2.19 ms | 3.23x |
| clarrv | 128 | 719 ns | 2.31 µs | 3.21x |
| zlalsd | 128 | 186.73 µs | 596.84 µs | 3.20x |
| slall2 | 128 | 22.65 µs | 71.93 µs | 3.18x |
| ssbgv | 64 | 224.92 µs | 710.62 µs | 3.16x |
| sla_syrpvgrw | 128 | 13.66 µs | 43.05 µs | 3.15x |
| dlatmr | 128 | 48.77 µs | 151.94 µs | 3.12x |
| zhbevx_2stage | 128 | 671.76 µs | 2.09 ms | 3.11x |
| sggevx | 64 | 337.24 µs | 1.05 ms | 3.11x |
| spstf2 | 128 | 40.92 µs | 127.04 µs | 3.10x |
| dggev3 | 64 | 472.05 µs | 1.46 ms | 3.09x |
| dlahr2 | 128 | 86.56 µs | 266.47 µs | 3.08x |
| slatmr | 128 | 49.33 µs | 151.53 µs | 3.07x |
| sgbbrd | 64 | 111.46 µs | 341.54 µs | 3.06x |
| ssbev | 64 | 161.49 µs | 494.48 µs | 3.06x |
| dorcsd | 128 | 165.33 µs | 494.63 µs | 2.99x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zla_porfsx_extended | 128 | 40.00 ms | 5.71 ms | 0.14x |
| zla_herfsx_extended | 128 | 37.89 ms | 5.61 ms | 0.15x |
| zla_syrfsx_extended | 128 | 37.95 ms | 5.65 ms | 0.15x |
| cla_porfsx_extended | 128 | 26.97 ms | 4.53 ms | 0.17x |
| cla_syrfsx_extended | 128 | 24.35 ms | 4.37 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.56 ms | 4.51 ms | 0.18x |
| dla_porfsx_extended | 128 | 12.70 ms | 5.46 ms | 0.43x |
| dlasdq | 128 | 9.84 ms | 4.25 ms | 0.43x |
| slanst | 128 | 208 ns | 93 ns | 0.45x |
| dlanst | 128 | 207 ns | 93 ns | 0.45x |
| sla_porfsx_extended | 128 | 8.85 ms | 3.99 ms | 0.45x |
| dlangt | 128 | 215 ns | 98 ns | 0.45x |
| slangt | 128 | 215 ns | 99 ns | 0.46x |
| dla_syrfsx_extended | 128 | 11.45 ms | 5.44 ms | 0.47x |
| zlarscl2 | 128 | 24.72 µs | 12.36 µs | 0.50x |
| clatm5 | 128 | 2.80 ms | 1.40 ms | 0.50x |
| sla_syrfsx_extended | 128 | 7.70 ms | 3.99 ms | 0.52x |
| dtrtrs | 128 | 28.63 µs | 15.02 µs | 0.52x |
| cgemm | 200 | 2.21 ms | 1.27 ms | 0.57x |
| dsytrs2 | 128 | 71.71 µs | 42.55 µs | 0.59x |
| ctrsyl | 128 | 2.85 ms | 1.72 ms | 0.60x |
| dsytrs_3 | 128 | 36.20 µs | 21.98 µs | 0.61x |
| zgemv | 1000 | 871.97 µs | 534.87 µs | 0.61x |
| zgemm | 200 | 3.99 ms | 2.46 ms | 0.62x |
| clarscl2 | 128 | 8.48 µs | 5.27 µs | 0.62x |

## Not compared

- **failed** — Fortran crash#: 176 (cbbcsd, cgebak, cgebal, cgelq, cgemlq, cgemqr, cgeqr, cgesdd, ...)
- **untimed** — under # ns (# / # ns): below timer resolution: 115 (chb2st_kernels, cla_wwaddw, clacgv, cladiv, claesy, claev2, clags2, clagtm, ...)
- **failed** — info Fortran=# Rust=#: 46 (cgelsy, cgsvj0, cgsvj1, cpftrf, ctgsy2, ctgsyl, dgelsy, dgsvj1, ...)
- **failed** — Fortran crash(signal): 46 (chpmv, chpr, chpr2, claed7, claed8, clapmt, cspmv, cspr, ...)
- **mismatch** — checksums differ (Fortran #, Rust #): 14 (cgtts2, clacn2, clarot, dbdsdc, dlacn2, dlarot, dlasy2, sbdsdc, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laed#.rs:#:#:: 13 (claed0, dlaed0, dlaed7, dlaed7_br, dlaed8, slaed0, slaed1, slaed7, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/helpers/blocks.: 10 (cunmr3, cunmrz, cupmtr, dormr3, dormrz, sopmtr, sormr3, sormrz, ...)
- **failed** — Fortran timeout: 9 (clapmr, dlapmr, dlarrb, dlarrj, slapmr, slapmt, slarrb, slarrj, ...)
- **failed** — Fortran crash(signal): corrupted size vs. prev_size: 6 (dbdtgk, dlaed8_br, slaed2, slakf2, ssfrk, zlaed7)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/latm#.rs:#:#:: 4 (clatm2, dlatm2, slatm2, zlatm2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/lasq#.rs:#:#:: 4 (dlasq3, dlasq4, slasq3, slasq4)
- **failed** — Fortran crash(signal): double free or corruption (!prev): 3 (clahef_aa, dtrttf, zlahef_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laset.rs:#:#:: 3 (clakf2, dlakf2, zlakf2)
- **failed** — Fortran crash(signal): free(): invalid next size (normal): 3 (clasyf_aa, dsfrk, zlasyf_aa)
- **failed** — Fortran crash(signal): *** stack smashing detected ***: terminated: 3 (clatdf, dlatdf, slatdf)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/tgex#.rs:#:#:: 2 (ctgex2, ztgex2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/stebr.rs:#:#:: 2 (dlaed0_merge_pair, slaed0_merge_pair)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/bdsvdmr#.rs:#:#: 2 (dlarrb_tgk, slarrb_tgk)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/opmtr.rs:#:#:: 1 (dopmtr)
- **failed** — Fortran crash(signal): free(): invalid size: 1 (sbdtgk)
- **failed** — Fortran crash(signal): Fatal glibc error: malloc.c:# (sysmalloc): asse: 1 (ssteqr_boundary_br)
- **failed** — Fortran crash(signal): malloc(): corrupted top size: 1 (strttf)
