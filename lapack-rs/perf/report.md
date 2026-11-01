# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1607** of 2073 cases (336 failed, 14 mismatch, 116 untimed)
- geometric mean of rust/fortran time: **1.42x**, median **1.35x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 192 |
| within 5% | 208 |
| 1.05-2x | 883 |
| 2-4x | 302 |
| 4-10x | 22 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.98x | 0.99x | 0.68x | 1.31x |
| BLAS level 2 | 54 | 1.14x | 1.03x | 0.62x | 2.82x |
| BLAS level 3 | 38 | 1.02x | 0.97x | 0.56x | 2.99x |
| LAPACK Hermitian (he) | 94 | 1.49x | 1.54x | 0.84x | 2.52x |
| LAPACK Hermitian band (hb) | 18 | 1.80x | 1.82x | 1.24x | 2.62x |
| LAPACK Hermitian packed (hp) | 30 | 1.73x | 1.63x | 1.01x | 3.00x |
| LAPACK Hessenberg (hs) | 4 | 1.41x | 1.51x | 0.84x | 2.11x |
| LAPACK RFP (hf) | 2 | 0.94x | 0.94x | 0.92x | 0.97x |
| LAPACK RFP (pf) | 8 | 1.21x | 1.14x | 0.88x | 1.73x |
| LAPACK RFP (tf) | 14 | 1.46x | 1.28x | 0.75x | 6.69x |
| LAPACK SPD band (pb) | 36 | 1.28x | 1.25x | 0.82x | 1.98x |
| LAPACK SPD packed (pp) | 28 | 2.02x | 1.84x | 1.18x | 5.14x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.54x | 1.50x | 0.97x | 2.80x |
| LAPACK SPD/HPD (po) | 44 | 1.41x | 1.43x | 0.51x | 3.53x |
| LAPACK auxiliary | 415 | 1.30x | 1.22x | 0.14x | 8.82x |
| LAPACK bidiagonal (bd) | 2 | 1.92x | 1.92x | 1.86x | 1.98x |
| LAPACK general (ge) | 176 | 1.47x | 1.45x | 0.77x | 4.59x |
| LAPACK general band (gb) | 40 | 1.67x | 1.66x | 1.03x | 2.86x |
| LAPACK general tridiagonal (gt) | 26 | 1.18x | 1.23x | 0.85x | 1.89x |
| LAPACK generalized (gg) | 36 | 1.88x | 1.56x | 0.98x | 5.47x |
| LAPACK orthogonal (or) | 55 | 1.43x | 1.20x | 0.64x | 7.38x |
| LAPACK orthogonal packed (op) | 2 | 1.16x | 1.17x | 1.09x | 1.24x |
| LAPACK other | 20 | 1.40x | 1.26x | 0.89x | 3.31x |
| LAPACK symmetric (sy) | 156 | 1.62x | 1.71x | 0.57x | 3.42x |
| LAPACK symmetric band (sb) | 18 | 2.58x | 2.54x | 1.88x | 3.40x |
| LAPACK symmetric packed (sp) | 44 | 2.14x | 2.28x | 1.01x | 3.82x |
| LAPACK symmetric tridiagonal (st) | 26 | 1.55x | 1.43x | 0.99x | 2.75x |
| LAPACK triangular (tr) | 34 | 1.36x | 1.28x | 0.66x | 2.84x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.19x | 0.76x | 1.40x |
| LAPACK triangular packed (tp) | 48 | 1.50x | 1.40x | 0.81x | 5.54x |
| LAPACK unitary (un) | 56 | 1.21x | 1.14x | 0.66x | 3.54x |
| LAPACK unitary packed (up) | 2 | 1.18x | 1.18x | 1.16x | 1.21x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| sla_porpvgrw | 128 | 4.80 µs | 42.39 µs | 8.82x |
| sorbdb4 | 128 | 94.89 µs | 700.44 µs | 7.38x |
| stfttp | 128 | 1.37 µs | 9.19 µs | 6.69x |
| sorcsd | 128 | 91.65 µs | 613.20 µs | 6.69x |
| zlaror | 128 | 1.23 ms | 7.24 ms | 5.89x |
| stpttf | 128 | 1.66 µs | 9.18 µs | 5.54x |
| sgghrd | 64 | 147.55 µs | 807.53 µs | 5.47x |
| slall2 | 128 | 22.25 µs | 118.59 µs | 5.33x |
| dorcsd | 128 | 168.60 µs | 883.77 µs | 5.24x |
| dorbdb4 | 128 | 176.64 µs | 911.90 µs | 5.16x |
| dpptri | 128 | 120.52 µs | 619.20 µs | 5.14x |
| dgghrd | 64 | 189.68 µs | 972.05 µs | 5.12x |
| dla_porpvgrw | 128 | 9.02 µs | 44.16 µs | 4.89x |
| sla_gerpvgrw | 128 | 3.35 µs | 15.64 µs | 4.67x |
| sgesc2 | 128 | 5.40 µs | 24.81 µs | 4.59x |
| cla_porpvgrw | 128 | 9.82 µs | 44.39 µs | 4.52x |
| dlall2 | 128 | 36.51 µs | 164.54 µs | 4.51x |
| clalsd | 128 | 105.50 µs | 464.50 µs | 4.40x |
| sggev | 64 | 340.76 µs | 1.46 ms | 4.28x |
| zlalsd | 128 | 186.45 µs | 789.97 µs | 4.24x |
| sggevx | 64 | 349.07 µs | 1.42 ms | 4.07x |
| dggevx | 64 | 419.92 µs | 1.68 ms | 4.01x |
| dggev | 64 | 417.44 µs | 1.66 ms | 3.98x |
| dsptrd | 128 | 161.44 µs | 616.66 µs | 3.82x |
| dlagsy | 128 | 400.54 µs | 1.53 ms | 3.82x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zla_porfsx_extended | 128 | 39.72 ms | 5.73 ms | 0.14x |
| zla_herfsx_extended | 128 | 37.22 ms | 5.99 ms | 0.16x |
| zla_syrfsx_extended | 128 | 37.10 ms | 5.98 ms | 0.16x |
| cla_porfsx_extended | 128 | 27.05 ms | 4.54 ms | 0.17x |
| cla_syrfsx_extended | 128 | 24.74 ms | 4.54 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.40 ms | 4.64 ms | 0.19x |
| dla_porfsx_extended | 128 | 12.76 ms | 5.49 ms | 0.43x |
| slanst | 128 | 218 ns | 96 ns | 0.44x |
| sla_porfsx_extended | 128 | 8.82 ms | 3.98 ms | 0.45x |
| dlangt | 128 | 215 ns | 98 ns | 0.46x |
| slangt | 128 | 207 ns | 98 ns | 0.47x |
| dlanst | 128 | 216 ns | 103 ns | 0.48x |
| dla_syrfsx_extended | 128 | 11.45 ms | 5.65 ms | 0.49x |
| clatm5 | 128 | 2.82 ms | 1.41 ms | 0.50x |
| zlarscl2 | 128 | 23.95 µs | 12.05 µs | 0.50x |
| spotrs | 128 | 36.26 µs | 18.47 µs | 0.51x |
| sla_syrfsx_extended | 128 | 7.65 ms | 4.14 ms | 0.54x |
| dlasdq | 128 | 9.92 ms | 5.46 ms | 0.55x |
| cgemm | 200 | 2.20 ms | 1.24 ms | 0.56x |
| ssytrs_3 | 128 | 33.11 µs | 19.01 µs | 0.57x |
| dsytrs2 | 128 | 71.97 µs | 42.62 µs | 0.59x |
| zgemv | 1000 | 867.38 µs | 534.39 µs | 0.62x |
| zgemm | 200 | 3.97 ms | 2.51 ms | 0.63x |
| dsytrs_3 | 128 | 36.65 µs | 23.17 µs | 0.63x |
| dormr2 | 128 | 994.59 µs | 637.05 µs | 0.64x |

## Not compared

- **failed** — Fortran crash#: 176 (cbbcsd, cgebak, cgebal, cgelq, cgemlq, cgemqr, cgeqr, cgesdd, ...)
- **untimed** — under # ns (# / # ns): below timer resolution: 116 (chb2st_kernels, cla_wwaddw, clacgv, cladiv, claesy, claev2, clags2, clagtm, ...)
- **failed** — info Fortran=# Rust=#: 46 (cgelsy, cgsvj0, cgsvj1, cpftrf, ctgsy2, ctgsyl, dgelsy, dgsvj1, ...)
- **failed** — Fortran crash(signal): 44 (chpmv, chpr, chpr2, claed7, clapmt, cspmv, cspr, ctpmv, ...)
- **mismatch** — checksums differ (Fortran #, Rust #): 14 (cgtts2, clacn2, clarot, dbdsdc, dlacn2, dlarot, dlasy2, sbdsdc, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laed#.rs:#:#:: 14 (claed0, claed8, dlaed0, dlaed7, dlaed7_br, dlaed8, slaed0, slaed1, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/helpers/blocks.: 10 (cunmr3, cunmrz, cupmtr, dormr3, dormrz, sopmtr, sormr3, sormrz, ...)
- **failed** — Fortran timeout: 9 (clapmr, dlapmr, dlarrb, dlarrj, slapmr, slapmt, slarrb, slarrj, ...)
- **failed** — Fortran crash(signal): corrupted size vs. prev_size: 6 (dbdtgk, dlaed8_br, slaed2, slakf2, ssfrk, zlaed7)
- **failed** — Fortran crash(signal): double free or corruption (!prev): 5 (clahef_aa, clasyf_aa, dtrttf, zlahef_aa, zlasyf_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/latm#.rs:#:#:: 4 (clatm2, dlatm2, slatm2, zlatm2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/lasq#.rs:#:#:: 4 (dlasq3, dlasq4, slasq3, slasq4)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laset.rs:#:#:: 3 (clakf2, dlakf2, zlakf2)
- **failed** — Fortran crash(signal): *** stack smashing detected ***: terminated: 3 (clatdf, dlatdf, slatdf)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/tgex#.rs:#:#:: 2 (ctgex2, ztgex2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/stebr.rs:#:#:: 2 (dlaed0_merge_pair, slaed0_merge_pair)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/bdsvdmr#.rs:#:#: 2 (dlarrb_tgk, slarrb_tgk)
- **failed** — Fortran crash(signal): free(): invalid next size (normal): 2 (dlasyf_aa, dsfrk)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/opmtr.rs:#:#:: 1 (dopmtr)
- **failed** — Fortran crash(signal): free(): invalid size: 1 (sbdtgk)
- **failed** — Fortran crash(signal): Fatal glibc error: malloc.c:# (sysmalloc): asse: 1 (ssteqr_boundary_br)
- **failed** — Fortran crash(signal): malloc(): corrupted top size: 1 (strttf)
