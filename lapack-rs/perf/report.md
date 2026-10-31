# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1607** of 2073 cases (336 failed, 14 mismatch, 116 untimed)
- geometric mean of rust/fortran time: **1.67x**, median **1.65x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 134 |
| within 5% | 153 |
| 1.05-2x | 767 |
| 2-4x | 494 |
| 4-10x | 59 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.99x | 1.00x | 0.67x | 1.29x |
| BLAS level 2 | 54 | 1.13x | 1.01x | 0.57x | 2.84x |
| BLAS level 3 | 38 | 1.17x | 1.07x | 0.75x | 2.12x |
| LAPACK Hermitian (he) | 94 | 1.80x | 1.78x | 1.00x | 3.84x |
| LAPACK Hermitian band (hb) | 18 | 1.84x | 1.84x | 1.25x | 2.64x |
| LAPACK Hermitian packed (hp) | 30 | 2.05x | 2.08x | 1.14x | 4.02x |
| LAPACK Hessenberg (hs) | 4 | 1.42x | 1.52x | 0.86x | 2.13x |
| LAPACK RFP (hf) | 2 | 1.56x | 1.57x | 1.35x | 1.80x |
| LAPACK RFP (pf) | 8 | 1.93x | 1.97x | 1.40x | 2.63x |
| LAPACK RFP (tf) | 14 | 1.64x | 1.43x | 0.99x | 6.44x |
| LAPACK SPD band (pb) | 36 | 1.68x | 1.42x | 0.81x | 4.26x |
| LAPACK SPD packed (pp) | 28 | 2.05x | 1.96x | 1.17x | 5.17x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.56x | 1.50x | 1.09x | 2.77x |
| LAPACK SPD/HPD (po) | 44 | 2.07x | 1.83x | 0.78x | 5.23x |
| LAPACK auxiliary | 415 | 1.43x | 1.38x | 0.14x | 8.50x |
| LAPACK bidiagonal (bd) | 2 | 2.01x | 2.01x | 1.99x | 2.04x |
| LAPACK general (ge) | 176 | 1.73x | 1.63x | 0.80x | 7.25x |
| LAPACK general band (gb) | 40 | 2.28x | 2.25x | 1.13x | 5.06x |
| LAPACK general tridiagonal (gt) | 26 | 1.19x | 1.24x | 0.92x | 1.95x |
| LAPACK generalized (gg) | 36 | 2.37x | 2.24x | 1.27x | 5.58x |
| LAPACK orthogonal (or) | 55 | 2.16x | 2.39x | 0.65x | 6.80x |
| LAPACK orthogonal packed (op) | 2 | 1.14x | 1.14x | 1.09x | 1.19x |
| LAPACK other | 20 | 1.34x | 1.21x | 0.85x | 2.46x |
| LAPACK symmetric (sy) | 156 | 2.24x | 2.21x | 0.99x | 4.96x |
| LAPACK symmetric band (sb) | 18 | 2.57x | 2.50x | 1.95x | 3.30x |
| LAPACK symmetric packed (sp) | 44 | 2.83x | 2.73x | 1.58x | 4.55x |
| LAPACK symmetric tridiagonal (st) | 26 | 1.56x | 1.46x | 1.03x | 2.73x |
| LAPACK triangular (tr) | 34 | 1.45x | 1.27x | 0.62x | 3.45x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.19x | 0.75x | 1.46x |
| LAPACK triangular packed (tp) | 48 | 1.78x | 1.73x | 0.89x | 5.71x |
| LAPACK unitary (un) | 56 | 1.52x | 1.45x | 0.83x | 3.57x |
| LAPACK unitary packed (up) | 2 | 1.05x | 1.06x | 0.92x | 1.19x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| sla_porpvgrw | 128 | 5.12 µs | 43.51 µs | 8.50x |
| sgetri | 128 | 85.14 µs | 617.25 µs | 7.25x |
| sorbdb4 | 128 | 96.75 µs | 657.72 µs | 6.80x |
| stfttp | 128 | 1.45 µs | 9.33 µs | 6.44x |
| sorcsd | 128 | 90.79 µs | 538.36 µs | 5.93x |
| zlaror | 128 | 1.24 ms | 7.21 ms | 5.82x |
| stpttf | 128 | 1.67 µs | 9.51 µs | 5.71x |
| sgghrd | 64 | 150.16 µs | 838.04 µs | 5.58x |
| dtpqrt2 | 128 | 237.00 µs | 1.32 ms | 5.57x |
| sgelst | 128 | 283.34 µs | 1.56 ms | 5.50x |
| dgelst | 128 | 342.80 µs | 1.82 ms | 5.31x |
| spotrf | 128 | 36.03 µs | 188.60 µs | 5.23x |
| spotrf2 | 128 | 35.97 µs | 187.06 µs | 5.20x |
| dpptri | 128 | 123.40 µs | 637.62 µs | 5.17x |
| sgbtrf | 128 | 2.35 µs | 11.90 µs | 5.06x |
| dla_porpvgrw | 128 | 9.02 µs | 45.55 µs | 5.05x |
| sgetsls | 128 | 281.93 µs | 1.42 ms | 5.04x |
| sposvxx | 128 | 93.80 µs | 471.46 µs | 5.03x |
| dorcsd | 128 | 166.66 µs | 835.45 µs | 5.01x |
| slamtsqr | 128 | 257.04 µs | 1.29 ms | 5.00x |
| dposvxx | 128 | 121.44 µs | 604.29 µs | 4.98x |
| ssygst | 128 | 128.44 µs | 636.79 µs | 4.96x |
| sgemqrt | 128 | 259.91 µs | 1.28 ms | 4.92x |
| dorbdb4 | 128 | 178.32 µs | 876.86 µs | 4.92x |
| clalsd | 128 | 107.11 µs | 520.43 µs | 4.86x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zla_porfsx_extended | 128 | 41.22 ms | 5.84 ms | 0.14x |
| zla_herfsx_extended | 128 | 38.52 ms | 6.30 ms | 0.16x |
| zla_syrfsx_extended | 128 | 38.30 ms | 6.34 ms | 0.17x |
| cla_porfsx_extended | 128 | 27.54 ms | 4.61 ms | 0.17x |
| cla_syrfsx_extended | 128 | 24.85 ms | 4.70 ms | 0.19x |
| cla_herfsx_extended | 128 | 25.17 ms | 4.89 ms | 0.19x |
| dla_porfsx_extended | 128 | 13.01 ms | 5.69 ms | 0.44x |
| slanst | 128 | 218 ns | 96 ns | 0.44x |
| dlanst | 128 | 221 ns | 98 ns | 0.44x |
| sla_porfsx_extended | 128 | 9.11 ms | 4.15 ms | 0.46x |
| dlangt | 128 | 222 ns | 105 ns | 0.47x |
| dla_syrfsx_extended | 128 | 11.77 ms | 5.98 ms | 0.51x |
| zlarscl2 | 128 | 24.71 µs | 12.59 µs | 0.51x |
| slangt | 128 | 211 ns | 109 ns | 0.52x |
| sla_syrfsx_extended | 128 | 7.89 ms | 4.34 ms | 0.55x |
| dlasdq | 128 | 10.17 ms | 5.79 ms | 0.57x |
| sgemv | 1000 | 174.24 µs | 100.06 µs | 0.57x |
| zgemv | 1000 | 852.17 µs | 515.28 µs | 0.60x |
| clarscl2 | 128 | 8.65 µs | 5.28 µs | 0.61x |
| ctrsyl | 128 | 2.83 ms | 1.75 ms | 0.62x |
| dgemv | 1000 | 329.68 µs | 209.20 µs | 0.63x |
| dlaeda | 128 | 121 ns | 78 ns | 0.65x |
| clarnv | 128 | 1.23 µs | 801 ns | 0.65x |
| dormr2 | 128 | 995.45 µs | 650.43 µs | 0.65x |
| slarnv | 128 | 608 ns | 405 ns | 0.67x |

## Not compared

- **failed** — Fortran crash#: 176 (cbbcsd, cgebak, cgebal, cgelq, cgemlq, cgemqr, cgeqr, cgesdd, ...)
- **untimed** — under # ns (# / # ns): below timer resolution: 116 (chb2st_kernels, cla_wwaddw, clacgv, cladiv, claesy, claev2, clags2, clagtm, ...)
- **failed** — info Fortran=# Rust=#: 46 (cgelsy, cgsvj0, cgsvj1, cpftrf, ctgsy2, ctgsyl, dgelsy, dgsvj1, ...)
- **failed** — Fortran crash(signal): 43 (chpmv, chpr, chpr2, clapmt, cspmv, cspr, ctpmv, ctpsv, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laed#.rs:#:#:: 15 (claed0, claed7, claed8, dlaed0, dlaed7, dlaed7_br, dlaed8, slaed0, ...)
- **mismatch** — checksums differ (Fortran #, Rust #): 14 (cgtts2, clacn2, clarot, dbdsdc, dlacn2, dlarot, dlasy2, sbdsdc, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/helpers/blocks.: 10 (cunmr3, cunmrz, cupmtr, dormr3, dormrz, sopmtr, sormr3, sormrz, ...)
- **failed** — Fortran timeout: 9 (clapmr, dlapmr, dlarrb, dlarrj, slapmr, slapmt, slarrb, slarrj, ...)
- **failed** — Fortran crash(signal): corrupted size vs. prev_size: 6 (dbdtgk, dlaed8_br, slaed2, slakf2, ssfrk, zlaed7)
- **failed** — Fortran crash(signal): double free or corruption (!prev): 5 (clahef_aa, clasyf_aa, dlasyf_aa, dtrttf, zlahef_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/latm#.rs:#:#:: 4 (clatm2, dlatm2, slatm2, zlatm2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/lasq#.rs:#:#:: 4 (dlasq3, dlasq4, slasq3, slasq4)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laset.rs:#:#:: 3 (clakf2, dlakf2, zlakf2)
- **failed** — Fortran crash(signal): *** stack smashing detected ***: terminated: 3 (clatdf, dlatdf, slatdf)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/tgex#.rs:#:#:: 2 (ctgex2, ztgex2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/stebr.rs:#:#:: 2 (dlaed0_merge_pair, slaed0_merge_pair)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/bdsvdmr#.rs:#:#: 2 (dlarrb_tgk, slarrb_tgk)
- **failed** — Fortran crash(signal): free(): invalid next size (normal): 2 (dsfrk, zlasyf_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/opmtr.rs:#:#:: 1 (dopmtr)
- **failed** — Fortran crash(signal): free(): invalid size: 1 (sbdtgk)
- **failed** — Fortran crash(signal): Fatal glibc error: malloc.c:# (sysmalloc): asse: 1 (ssteqr_boundary_br)
- **failed** — Fortran crash(signal): malloc(): corrupted top size: 1 (strttf)
