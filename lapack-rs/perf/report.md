# lapack-rs vs reference LAPACK (gfortran -O3)

Rust 1.98.1 release vs 16.2.1 20260810 gfortran -O3 -funroll-loops; AMD Ryzen 9 9950X 16-Core Processor; one core, median of up to 40 samples (400 ms budget) per routine and side; sizes: BLAS1 n=100000, BLAS2 n=1000, BLAS3 n=200, drivers n=64, others n=128.

- routines timed on both sides with agreeing results: **1608** of 2073 cases (338 failed, 12 mismatch, 115 untimed)
- geometric mean of rust/fortran time: **2.54x**, median **2.15x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 101 |
| within 5% | 109 |
| 1.05-2x | 526 |
| 2-4x | 522 |
| 4-10x | 250 |
| >10x | 100 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 1.02x | 1.02x | 0.70x | 1.31x |
| BLAS level 2 | 54 | 1.18x | 1.06x | 0.62x | 2.81x |
| BLAS level 3 | 38 | 1.34x | 1.07x | 0.75x | 7.49x |
| LAPACK Hermitian (he) | 94 | 2.36x | 2.25x | 1.17x | 11.61x |
| LAPACK Hermitian band (hb) | 18 | 2.29x | 2.45x | 1.72x | 2.99x |
| LAPACK Hermitian packed (hp) | 30 | 2.62x | 2.53x | 1.14x | 6.30x |
| LAPACK Hessenberg (hs) | 4 | 1.46x | 1.54x | 0.87x | 2.22x |
| LAPACK RFP (hf) | 2 | 1.84x | 1.86x | 1.58x | 2.13x |
| LAPACK RFP (pf) | 8 | 2.31x | 2.31x | 1.38x | 4.18x |
| LAPACK RFP (tf) | 14 | 1.81x | 1.77x | 1.05x | 6.91x |
| LAPACK SPD band (pb) | 36 | 1.81x | 1.47x | 0.84x | 4.72x |
| LAPACK SPD packed (pp) | 28 | 2.01x | 1.92x | 0.72x | 5.17x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.60x | 1.50x | 1.03x | 4.03x |
| LAPACK SPD/HPD (po) | 44 | 3.07x | 2.40x | 0.77x | 18.92x |
| LAPACK auxiliary | 415 | 2.66x | 1.77x | 0.15x | 1275.98x |
| LAPACK bidiagonal (bd) | 2 | 2.71x | 2.71x | 2.64x | 2.78x |
| LAPACK general (ge) | 176 | 3.02x | 2.61x | 0.83x | 90.64x |
| LAPACK general band (gb) | 40 | 9.79x | 3.37x | 1.08x | 17631.45x |
| LAPACK general tridiagonal (gt) | 26 | 1.18x | 1.23x | 0.86x | 1.94x |
| LAPACK generalized (gg) | 36 | 3.17x | 3.05x | 1.35x | 6.32x |
| LAPACK orthogonal (or) | 55 | 4.54x | 4.34x | 1.25x | 25.18x |
| LAPACK orthogonal packed (op) | 2 | 4.24x | 4.25x | 4.09x | 4.41x |
| LAPACK other | 21 | 1.47x | 1.31x | 0.83x | 3.07x |
| LAPACK symmetric (sy) | 156 | 3.02x | 2.88x | 1.13x | 22.36x |
| LAPACK symmetric band (sb) | 18 | 5.07x | 4.45x | 2.50x | 11.44x |
| LAPACK symmetric packed (sp) | 44 | 3.90x | 3.91x | 1.65x | 6.20x |
| LAPACK symmetric tridiagonal (st) | 26 | 2.84x | 1.67x | 1.03x | 579.83x |
| LAPACK triangular (tr) | 34 | 1.82x | 1.73x | 0.62x | 6.25x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.18x | 0.75x | 1.46x |
| LAPACK triangular packed (tp) | 48 | 2.06x | 1.84x | 0.97x | 6.85x |
| LAPACK unitary (un) | 56 | 2.47x | 2.39x | 1.04x | 13.77x |
| LAPACK unitary packed (up) | 2 | 2.50x | 2.50x | 2.37x | 2.63x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| dgbbrd | 64 | 132.36 µs | 2.33 s | 17631.45x |
| sgbbrd | 64 | 110.95 µs | 1.05 s | 9437.90x |
| zgbbrd | 64 | 354.79 µs | 2.72 s | 7660.29x |
| cgbbrd | 64 | 275.67 µs | 1.25 s | 4530.11x |
| clalsd | 128 | 106.89 µs | 136.39 ms | 1275.98x |
| zlalsd | 128 | 187.75 µs | 225.25 ms | 1199.75x |
| slaed0_br | 128 | 38.75 µs | 23.56 ms | 607.93x |
| dlaed0_br | 128 | 78.17 µs | 45.50 ms | 582.00x |
| sstebr | 128 | 40.53 µs | 23.50 ms | 579.83x |
| dstebr | 128 | 79.52 µs | 44.29 ms | 556.99x |
| dlalsd | 128 | 161.62 µs | 61.97 ms | 383.42x |
| slalsd | 128 | 94.03 µs | 33.40 ms | 355.17x |
| dlatms | 128 | 620.54 µs | 168.17 ms | 271.01x |
| dlatmt | 128 | 624.93 µs | 168.11 ms | 269.00x |
| slatmt | 128 | 596.19 µs | 127.95 ms | 214.62x |
| slatms | 128 | 592.75 µs | 126.72 ms | 213.78x |
| dlagsy | 128 | 402.47 µs | 79.46 ms | 197.43x |
| zlatmt | 128 | 1.73 ms | 276.95 ms | 160.21x |
| zlatms | 128 | 1.73 ms | 277.23 ms | 160.13x |
| dlarge | 128 | 605.61 µs | 79.42 ms | 131.15x |
| dlagge | 128 | 860.61 µs | 107.36 ms | 124.75x |
| slagsy | 128 | 348.48 µs | 38.58 ms | 110.72x |
| zlaghe | 128 | 1.51 ms | 155.04 ms | 102.43x |
| dlall2 | 128 | 36.98 µs | 3.43 ms | 92.79x |
| zgelsd | 64 | 510.89 µs | 46.31 ms | 90.64x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| cla_porfsx_extended | 128 | 28.02 ms | 4.30 ms | 0.15x |
| zla_herfsx_extended | 128 | 37.86 ms | 6.93 ms | 0.18x |
| cla_syrfsx_extended | 128 | 24.73 ms | 4.54 ms | 0.18x |
| zla_syrfsx_extended | 128 | 38.18 ms | 7.06 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.95 ms | 4.64 ms | 0.19x |
| zla_porfsx_extended | 128 | 40.50 ms | 7.91 ms | 0.20x |
| dla_porfsx_extended | 128 | 12.91 ms | 5.62 ms | 0.44x |
| slanst | 128 | 212 ns | 94 ns | 0.44x |
| sla_porfsx_extended | 128 | 9.05 ms | 4.10 ms | 0.45x |
| dlanst | 128 | 211 ns | 97 ns | 0.46x |
| slangt | 128 | 212 ns | 103 ns | 0.49x |
| dlangt | 128 | 212 ns | 105 ns | 0.50x |
| zlarscl2 | 128 | 24.70 µs | 12.42 µs | 0.50x |
| slarfg | 128 | 158 ns | 80 ns | 0.51x |
| dla_syrfsx_extended | 128 | 11.69 ms | 6.17 ms | 0.53x |
| sla_syrfsx_extended | 128 | 7.80 ms | 4.43 ms | 0.57x |
| clarscl2 | 128 | 8.60 µs | 5.07 µs | 0.59x |
| dlaeda | 128 | 118 ns | 73 ns | 0.62x |
| ctrsyl | 128 | 2.82 ms | 1.74 ms | 0.62x |
| zgemv | 1000 | 850.71 µs | 527.15 µs | 0.62x |
| sgemv | 1000 | 172.75 µs | 110.21 µs | 0.64x |
| dgemv | 1000 | 326.92 µs | 227.54 µs | 0.70x |
| csrot | 100000 | 83.18 µs | 57.93 µs | 0.70x |
| slarnv | 128 | 625 ns | 435 ns | 0.70x |
| slaqtr | 128 | 34.00 µs | 24.00 µs | 0.71x |

## Not compared

- **failed** — Fortran crash#: 176 (cbbcsd, cgebak, cgebal, cgelq, cgemlq, cgemqr, cgeqr, cgesdd, ...)
- **untimed** — under # ns (# / # ns): below timer resolution: 115 (chb2st_kernels, cla_wwaddw, clacgv, cladiv, claesy, claev2, clags2, clagtm, ...)
- **failed** — info Fortran=# Rust=#: 46 (cgelsy, cgsvj0, cgsvj1, cpftrf, ctgsy2, ctgsyl, dgelsy, dgsvj1, ...)
- **failed** — Fortran crash(signal): 46 (chpmv, chpr, chpr2, claed7, claed8, clapmt, clatdf, cspmv, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laed#.rs:#:#:: 13 (claed0, dlaed0, dlaed7, dlaed7_br, dlaed8, slaed0, slaed1, slaed7, ...)
- **mismatch** — checksums differ (Fortran #, Rust #): 12 (cgtts2, clacn2, dbdsdc, dlacn2, dlarot, dlasy2, sbdsdc, slacn2, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/helpers/blocks.: 10 (cunmr3, cunmrz, cupmtr, dormr3, dormrz, sopmtr, sormr3, sormrz, ...)
- **failed** — Fortran timeout: 9 (clapmr, dlapmr, dlarrb, dlarrj, slapmr, slapmt, slarrb, slarrj, ...)
- **failed** — Fortran crash(signal): corrupted size vs. prev_size: 6 (dbdtgk, dlaed8_br, slaed2, slakf2, ssfrk, zlaed7)
- **failed** — Fortran crash(signal): free(): invalid next size (normal): 5 (clahef_aa, dlasyf_aa, dsfrk, zlahef_aa, zlasyf_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/latm#.rs:#:#:: 4 (clatm2, dlatm2, slatm2, zlatm2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/lasq#.rs:#:#:: 4 (dlasq3, dlasq4, slasq3, slasq4)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/larot.rs:#:#:: 2 (clarot, zlarot)
- **failed** — Fortran crash(signal): double free or corruption (!prev): 2 (clasyf_aa, dtrttf)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/tgex#.rs:#:#:: 2 (ctgex2, ztgex2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/stebr.rs:#:#:: 2 (dlaed0_merge_pair, slaed0_merge_pair)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laset.rs:#:#:: 2 (dlakf2, zlakf2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/bdsvdmr#.rs:#:#: 2 (dlarrb_tgk, slarrb_tgk)
- **failed** — Fortran crash(signal): *** stack smashing detected ***: terminated: 2 (dlatdf, slatdf)
- **failed** — Fortran crash(signal): munmap_chunk(): invalid pointer: 1 (clakf2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/opmtr.rs:#:#:: 1 (dopmtr)
- **failed** — Fortran crash(signal): free(): invalid size: 1 (sbdtgk)
- **failed** — Fortran crash(signal): Fatal glibc error: malloc.c:# (sysmalloc): asse: 1 (ssteqr_boundary_br)
- **failed** — Fortran crash(signal): malloc(): corrupted top size: 1 (strttf)
