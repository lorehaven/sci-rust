# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1607** of 2073 cases (336 failed, 14 mismatch, 116 untimed)
- geometric mean of rust/fortran time: **1.66x**, median **1.62x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 154 |
| within 5% | 146 |
| 1.05-2x | 750 |
| 2-4x | 488 |
| 4-10x | 69 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.98x | 1.00x | 0.73x | 1.26x |
| BLAS level 2 | 54 | 1.13x | 1.01x | 0.66x | 2.83x |
| BLAS level 3 | 38 | 1.23x | 1.08x | 0.75x | 5.04x |
| LAPACK Hermitian (he) | 94 | 1.75x | 1.79x | 0.83x | 3.68x |
| LAPACK Hermitian band (hb) | 18 | 1.86x | 1.88x | 1.25x | 2.78x |
| LAPACK Hermitian packed (hp) | 30 | 2.04x | 2.09x | 1.14x | 3.96x |
| LAPACK Hessenberg (hs) | 4 | 1.44x | 1.53x | 0.89x | 2.07x |
| LAPACK RFP (hf) | 2 | 1.59x | 1.61x | 1.38x | 1.83x |
| LAPACK RFP (pf) | 8 | 1.81x | 1.90x | 1.20x | 2.61x |
| LAPACK RFP (tf) | 14 | 1.63x | 1.37x | 0.95x | 6.21x |
| LAPACK SPD band (pb) | 36 | 1.68x | 1.45x | 0.81x | 4.44x |
| LAPACK SPD packed (pp) | 28 | 2.04x | 1.91x | 1.14x | 5.20x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.56x | 1.49x | 1.06x | 2.82x |
| LAPACK SPD/HPD (po) | 44 | 1.50x | 1.46x | 0.51x | 3.69x |
| LAPACK auxiliary | 415 | 1.45x | 1.36x | 0.14x | 7.87x |
| LAPACK bidiagonal (bd) | 2 | 1.97x | 1.97x | 1.92x | 2.01x |
| LAPACK general (ge) | 176 | 1.78x | 1.71x | 0.77x | 5.55x |
| LAPACK general band (gb) | 40 | 2.32x | 2.35x | 1.15x | 4.90x |
| LAPACK general tridiagonal (gt) | 26 | 1.18x | 1.23x | 0.90x | 1.89x |
| LAPACK generalized (gg) | 36 | 2.42x | 2.26x | 1.29x | 5.47x |
| LAPACK orthogonal (or) | 55 | 2.30x | 2.47x | 0.67x | 7.50x |
| LAPACK orthogonal packed (op) | 2 | 1.14x | 1.14x | 1.10x | 1.19x |
| LAPACK other | 20 | 1.42x | 1.27x | 0.95x | 3.25x |
| LAPACK symmetric (sy) | 156 | 2.07x | 2.22x | 0.54x | 4.33x |
| LAPACK symmetric band (sb) | 18 | 2.69x | 2.68x | 2.23x | 3.36x |
| LAPACK symmetric packed (sp) | 44 | 2.87x | 2.73x | 1.59x | 4.54x |
| LAPACK symmetric tridiagonal (st) | 26 | 1.57x | 1.48x | 1.01x | 2.87x |
| LAPACK triangular (tr) | 34 | 1.40x | 1.30x | 0.66x | 2.88x |
| LAPACK triangular band (tb) | 12 | 1.16x | 1.19x | 0.75x | 1.43x |
| LAPACK triangular packed (tp) | 48 | 1.83x | 1.75x | 0.91x | 5.40x |
| LAPACK unitary (un) | 56 | 1.54x | 1.52x | 0.83x | 3.61x |
| LAPACK unitary packed (up) | 2 | 1.05x | 1.06x | 0.92x | 1.20x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| sla_porpvgrw | 128 | 5.47 µs | 43.02 µs | 7.87x |
| sorbdb4 | 128 | 98.07 µs | 735.29 µs | 7.50x |
| sorcsd | 128 | 90.67 µs | 618.51 µs | 6.82x |
| stfttp | 128 | 1.50 µs | 9.34 µs | 6.21x |
| dorbdb4 | 128 | 177.47 µs | 1.03 ms | 5.80x |
| zlaror | 128 | 1.25 ms | 7.00 ms | 5.61x |
| sgelst | 128 | 275.03 µs | 1.53 ms | 5.55x |
| dorcsd | 128 | 169.49 µs | 931.59 µs | 5.50x |
| sgghrd | 64 | 148.84 µs | 813.97 µs | 5.47x |
| clacrm | 128 | 185.60 µs | 1.01 ms | 5.45x |
| dtpqrt2 | 128 | 234.68 µs | 1.27 ms | 5.40x |
| clarcm | 128 | 189.80 µs | 1.02 ms | 5.35x |
| dgelst | 128 | 335.35 µs | 1.79 ms | 5.32x |
| dpptri | 128 | 121.48 µs | 631.28 µs | 5.20x |
| clalsd | 128 | 106.09 µs | 547.70 µs | 5.16x |
| sgemqrt | 128 | 249.49 µs | 1.28 ms | 5.15x |
| slamtsqr | 128 | 250.95 µs | 1.29 ms | 5.13x |
| sgetsls | 128 | 277.29 µs | 1.42 ms | 5.10x |
| slall2 | 128 | 23.02 µs | 117.31 µs | 5.10x |
| sgemm | 200 | 327.46 µs | 1.65 ms | 5.04x |
| stpttf | 128 | 1.87 µs | 9.36 µs | 5.02x |
| sgbtf2 | 128 | 2.30 µs | 11.28 µs | 4.90x |
| sgbtrf | 128 | 2.34 µs | 11.36 µs | 4.86x |
| slaswlq | 128 | 232.29 µs | 1.12 ms | 4.81x |
| sgeqrt | 128 | 213.90 µs | 1.03 ms | 4.81x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zla_porfsx_extended | 128 | 40.00 ms | 5.71 ms | 0.14x |
| zla_syrfsx_extended | 128 | 37.54 ms | 6.24 ms | 0.17x |
| zla_herfsx_extended | 128 | 37.26 ms | 6.21 ms | 0.17x |
| cla_porfsx_extended | 128 | 26.76 ms | 4.51 ms | 0.17x |
| cla_syrfsx_extended | 128 | 24.61 ms | 4.63 ms | 0.19x |
| cla_herfsx_extended | 128 | 24.23 ms | 4.73 ms | 0.20x |
| dla_porfsx_extended | 128 | 12.80 ms | 5.45 ms | 0.43x |
| dlangt | 128 | 208 ns | 93 ns | 0.45x |
| dlanst | 128 | 212 ns | 95 ns | 0.45x |
| sla_porfsx_extended | 128 | 9.24 ms | 4.21 ms | 0.46x |
| slanst | 128 | 210 ns | 100 ns | 0.47x |
| slangt | 128 | 219 ns | 106 ns | 0.48x |
| dla_syrfsx_extended | 128 | 11.45 ms | 5.80 ms | 0.51x |
| spotrs | 128 | 36.65 µs | 18.61 µs | 0.51x |
| zlarscl2 | 128 | 24.02 µs | 12.37 µs | 0.52x |
| ssytrs_3 | 128 | 33.38 µs | 18.11 µs | 0.54x |
| dsytrs2 | 128 | 72.11 µs | 39.15 µs | 0.54x |
| sla_syrfsx_extended | 128 | 7.95 ms | 4.41 ms | 0.55x |
| dlasdq | 128 | 9.88 ms | 5.75 ms | 0.58x |
| dsytrs_3 | 128 | 36.20 µs | 23.30 µs | 0.64x |
| clarnv | 128 | 1.19 µs | 778 ns | 0.65x |
| slaqtr | 128 | 33.29 µs | 21.86 µs | 0.66x |
| clatm6 | 128 | 73.63 µs | 48.38 µs | 0.66x |
| ctrsyl | 128 | 2.78 ms | 1.84 ms | 0.66x |
| zgemv | 1000 | 904.54 µs | 600.04 µs | 0.66x |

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
- **failed** — Fortran crash(signal): double free or corruption (!prev): 4 (clahef_aa, dtrttf, zlahef_aa, zlasyf_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/latm#.rs:#:#:: 4 (clatm2, dlatm2, slatm2, zlatm2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/lasq#.rs:#:#:: 4 (dlasq3, dlasq4, slasq3, slasq4)
- **failed** — Fortran crash(signal): free(): invalid next size (normal): 3 (clasyf_aa, dlasyf_aa, dsfrk)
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
