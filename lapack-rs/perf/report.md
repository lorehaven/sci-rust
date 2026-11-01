# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1608** of 2073 cases (336 failed, 14 mismatch, 115 untimed)
- geometric mean of rust/fortran time: **1.25x**, median **1.22x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 294 |
| within 5% | 239 |
| 1.05-2x | 940 |
| 2-4x | 134 |
| 4-10x | 1 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.98x | 0.99x | 0.69x | 1.40x |
| BLAS level 2 | 54 | 1.14x | 1.03x | 0.50x | 4.05x |
| BLAS level 3 | 38 | 1.02x | 0.98x | 0.56x | 2.12x |
| LAPACK Hermitian (he) | 94 | 1.31x | 1.29x | 0.80x | 2.23x |
| LAPACK Hermitian band (hb) | 18 | 1.51x | 1.58x | 0.90x | 2.64x |
| LAPACK Hermitian packed (hp) | 30 | 1.26x | 1.25x | 0.86x | 2.27x |
| LAPACK Hessenberg (hs) | 4 | 1.44x | 1.57x | 0.83x | 2.15x |
| LAPACK RFP (hf) | 2 | 0.97x | 0.97x | 0.96x | 0.97x |
| LAPACK RFP (pf) | 8 | 1.25x | 1.15x | 0.96x | 1.74x |
| LAPACK RFP (tf) | 14 | 1.07x | 1.06x | 0.78x | 1.53x |
| LAPACK SPD band (pb) | 36 | 1.25x | 1.22x | 0.82x | 2.14x |
| LAPACK SPD packed (pp) | 28 | 1.19x | 1.13x | 0.80x | 3.22x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.43x | 1.45x | 0.86x | 2.03x |
| LAPACK SPD/HPD (po) | 44 | 1.28x | 1.37x | 0.51x | 2.95x |
| LAPACK auxiliary | 415 | 1.20x | 1.20x | 0.14x | 3.52x |
| LAPACK bidiagonal (bd) | 2 | 1.06x | 1.06x | 1.04x | 1.08x |
| LAPACK general (ge) | 176 | 1.30x | 1.28x | 0.70x | 2.87x |
| LAPACK general band (gb) | 40 | 1.66x | 1.66x | 1.01x | 2.57x |
| LAPACK general tridiagonal (gt) | 26 | 1.18x | 1.24x | 0.91x | 1.91x |
| LAPACK generalized (gg) | 36 | 1.40x | 1.26x | 0.90x | 2.86x |
| LAPACK orthogonal (or) | 55 | 1.21x | 1.19x | 0.65x | 2.58x |
| LAPACK orthogonal packed (op) | 2 | 1.12x | 1.12x | 1.09x | 1.16x |
| LAPACK other | 21 | 1.22x | 1.05x | 0.80x | 2.43x |
| LAPACK symmetric (sy) | 156 | 1.37x | 1.34x | 0.54x | 2.99x |
| LAPACK symmetric band (sb) | 18 | 1.94x | 2.09x | 1.19x | 2.63x |
| LAPACK symmetric packed (sp) | 44 | 1.47x | 1.51x | 1.01x | 2.34x |
| LAPACK symmetric tridiagonal (st) | 26 | 1.16x | 1.14x | 0.86x | 1.57x |
| LAPACK triangular (tr) | 34 | 1.22x | 1.18x | 0.66x | 2.15x |
| LAPACK triangular band (tb) | 12 | 1.16x | 1.16x | 0.75x | 1.42x |
| LAPACK triangular packed (tp) | 48 | 1.24x | 1.16x | 0.69x | 2.60x |
| LAPACK unitary (un) | 56 | 0.94x | 0.92x | 0.67x | 2.29x |
| LAPACK unitary packed (up) | 2 | 0.88x | 0.88x | 0.83x | 0.93x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| ztbsv | 1000 | 24.21 µs | 97.97 µs | 4.05x |
| slatmr | 128 | 72.84 µs | 256.32 µs | 3.52x |
| slarrv | 128 | 740 ns | 2.58 µs | 3.50x |
| clalsd | 128 | 106.70 µs | 351.66 µs | 3.30x |
| dppequ | 128 | 257 ns | 827 ns | 3.22x |
| clarrv | 128 | 749 ns | 2.40 µs | 3.20x |
| dlatmr | 128 | 82.83 µs | 262.10 µs | 3.16x |
| zlalsd | 128 | 183.58 µs | 568.61 µs | 3.10x |
| ssygs2 | 128 | 88.77 µs | 265.54 µs | 2.99x |
| dposvxx | 128 | 117.13 µs | 345.61 µs | 2.95x |
| ztbmv | 1000 | 24.91 µs | 73.33 µs | 2.94x |
| dla_syrpvgrw | 128 | 16.28 µs | 47.57 µs | 2.92x |
| dsygs2 | 128 | 126.73 µs | 365.51 µs | 2.88x |
| cgetf2 | 128 | 194.41 µs | 557.10 µs | 2.87x |
| sggev3 | 64 | 399.43 µs | 1.14 ms | 2.86x |
| sla_syrpvgrw | 128 | 15.15 µs | 42.61 µs | 2.81x |
| sgeevx | 64 | 333.74 µs | 934.00 µs | 2.80x |
| dgelsd | 64 | 249.38 µs | 695.36 µs | 2.79x |
| dgbmv | 1000 | 10.99 µs | 30.37 µs | 2.76x |
| sgeev | 64 | 342.38 µs | 935.07 µs | 2.73x |
| cla_herpvgrw | 128 | 17.58 µs | 47.29 µs | 2.69x |
| dgelst | 128 | 334.83 µs | 896.29 µs | 2.68x |
| zhbev_2stage | 128 | 496.08 µs | 1.31 ms | 2.64x |
| zlatmr | 128 | 142.40 µs | 374.65 µs | 2.63x |
| zhbevd_2stage | 128 | 495.39 µs | 1.30 ms | 2.63x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zla_porfsx_extended | 128 | 39.64 ms | 5.74 ms | 0.14x |
| zla_herfsx_extended | 128 | 37.48 ms | 5.62 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.89 ms | 5.64 ms | 0.15x |
| cla_porfsx_extended | 128 | 27.08 ms | 4.56 ms | 0.17x |
| cla_syrfsx_extended | 128 | 24.39 ms | 4.42 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.54 ms | 4.54 ms | 0.19x |
| dlasdq | 128 | 9.60 ms | 3.82 ms | 0.40x |
| dla_porfsx_extended | 128 | 12.71 ms | 5.49 ms | 0.43x |
| dlangt | 128 | 216 ns | 95 ns | 0.44x |
| dlanst | 128 | 217 ns | 96 ns | 0.44x |
| sla_porfsx_extended | 128 | 8.88 ms | 4.03 ms | 0.45x |
| slanst | 128 | 212 ns | 98 ns | 0.46x |
| slangt | 128 | 207 ns | 98 ns | 0.47x |
| dla_syrfsx_extended | 128 | 11.44 ms | 5.47 ms | 0.48x |
| zgemv | 1000 | 1.01 ms | 503.37 µs | 0.50x |
| zlarscl2 | 128 | 24.05 µs | 12.28 µs | 0.51x |
| spotrs | 128 | 36.74 µs | 18.90 µs | 0.51x |
| sla_syrfsx_extended | 128 | 7.77 ms | 4.02 ms | 0.52x |
| clatm5 | 128 | 3.76 ms | 2.01 ms | 0.54x |
| ssytrs_3 | 128 | 34.51 µs | 18.76 µs | 0.54x |
| cgemm | 200 | 2.21 ms | 1.24 ms | 0.56x |
| dsytrs2 | 128 | 72.33 µs | 40.88 µs | 0.57x |
| dpotrs | 128 | 39.38 µs | 22.93 µs | 0.58x |
| cgemv | 1000 | 463.12 µs | 281.03 µs | 0.61x |
| zlatm5 | 128 | 6.13 ms | 3.76 ms | 0.61x |

## Not compared

- **failed** — Fortran crash#: 176 (cbbcsd, cgebak, cgebal, cgelq, cgemlq, cgemqr, cgeqr, cgesdd, ...)
- **untimed** — under # ns (# / # ns): below timer resolution: 115 (chb2st_kernels, cla_wwaddw, clacgv, cladiv, claesy, claev2, clags2, clagtm, ...)
- **failed** — info Fortran=# Rust=#: 46 (cgelsy, cgsvj0, cgsvj1, cpftrf, ctgsy2, ctgsyl, dgelsy, dgsvj1, ...)
- **failed** — Fortran crash(signal): 44 (chpmv, chpr, chpr2, claed7, clapmt, cspmv, cspr, ctpmv, ...)
- **mismatch** — checksums differ (Fortran #, Rust #): 14 (cgtts2, clacn2, clarot, dbdsdc, dlacn2, dlarot, dlasy2, sbdsdc, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laed#.rs:#:#:: 14 (claed0, claed8, dlaed0, dlaed7, dlaed7_br, dlaed8, slaed0, slaed1, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/helpers/blocks.: 10 (cunmr3, cunmrz, cupmtr, dormr3, dormrz, sopmtr, sormr3, sormrz, ...)
- **failed** — Fortran timeout: 9 (clapmr, dlapmr, dlarrb, dlarrj, slapmr, slapmt, slarrb, slarrj, ...)
- **failed** — Fortran crash(signal): corrupted size vs. prev_size: 6 (dbdtgk, dlaed8_br, slaed2, slakf2, ssfrk, zlaed7)
- **failed** — Fortran crash(signal): double free or corruption (!prev): 4 (clahef_aa, dlasyf_aa, dtrttf, zlahef_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/latm#.rs:#:#:: 4 (clatm2, dlatm2, slatm2, zlatm2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/lasq#.rs:#:#:: 4 (dlasq3, dlasq4, slasq3, slasq4)
- **failed** — Fortran crash(signal): free(): invalid next size (normal): 3 (clasyf_aa, dsfrk, zlasyf_aa)
- **failed** — Fortran crash(signal): *** stack smashing detected ***: terminated: 3 (clatdf, dlatdf, slatdf)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/tgex#.rs:#:#:: 2 (ctgex2, ztgex2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/stebr.rs:#:#:: 2 (dlaed0_merge_pair, slaed0_merge_pair)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laset.rs:#:#:: 2 (dlakf2, zlakf2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/bdsvdmr#.rs:#:#: 2 (dlarrb_tgk, slarrb_tgk)
- **failed** — Fortran crash(signal): double free or corruption (out): 1 (clakf2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/opmtr.rs:#:#:: 1 (dopmtr)
- **failed** — Fortran crash(signal): free(): invalid size: 1 (sbdtgk)
- **failed** — Fortran crash(signal): Fatal glibc error: malloc.c:# (sysmalloc): asse: 1 (ssteqr_boundary_br)
- **failed** — Fortran crash(signal): malloc(): corrupted top size: 1 (strttf)
