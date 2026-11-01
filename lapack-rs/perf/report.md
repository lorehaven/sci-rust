# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1607** of 2073 cases (336 failed, 14 mismatch, 116 untimed)
- geometric mean of rust/fortran time: **1.36x**, median **1.29x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 210 |
| within 5% | 222 |
| 1.05-2x | 917 |
| 2-4x | 242 |
| 4-10x | 16 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.98x | 1.00x | 0.67x | 1.29x |
| BLAS level 2 | 54 | 1.14x | 1.01x | 0.63x | 3.08x |
| BLAS level 3 | 38 | 1.03x | 0.99x | 0.57x | 2.07x |
| LAPACK Hermitian (he) | 94 | 1.36x | 1.32x | 0.84x | 2.23x |
| LAPACK Hermitian band (hb) | 18 | 1.79x | 1.78x | 1.25x | 2.62x |
| LAPACK Hermitian packed (hp) | 30 | 1.48x | 1.41x | 1.02x | 2.89x |
| LAPACK Hessenberg (hs) | 4 | 1.41x | 1.52x | 0.84x | 2.08x |
| LAPACK RFP (hf) | 2 | 1.01x | 1.01x | 0.99x | 1.03x |
| LAPACK RFP (pf) | 8 | 1.23x | 1.16x | 0.97x | 1.75x |
| LAPACK RFP (tf) | 14 | 1.08x | 1.10x | 0.77x | 1.73x |
| LAPACK SPD band (pb) | 36 | 1.27x | 1.23x | 0.81x | 2.54x |
| LAPACK SPD packed (pp) | 28 | 1.61x | 1.41x | 0.88x | 3.12x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.55x | 1.49x | 1.05x | 2.83x |
| LAPACK SPD/HPD (po) | 44 | 1.39x | 1.42x | 0.50x | 3.42x |
| LAPACK auxiliary | 415 | 1.29x | 1.21x | 0.14x | 8.33x |
| LAPACK bidiagonal (bd) | 2 | 2.03x | 2.03x | 2.03x | 2.03x |
| LAPACK general (ge) | 176 | 1.46x | 1.41x | 0.75x | 4.91x |
| LAPACK general band (gb) | 40 | 1.65x | 1.65x | 0.99x | 2.57x |
| LAPACK general tridiagonal (gt) | 26 | 1.18x | 1.24x | 0.89x | 1.86x |
| LAPACK generalized (gg) | 36 | 1.87x | 1.62x | 0.91x | 5.55x |
| LAPACK orthogonal (or) | 55 | 1.32x | 1.20x | 0.65x | 3.08x |
| LAPACK orthogonal packed (op) | 2 | 1.17x | 1.17x | 1.09x | 1.25x |
| LAPACK other | 20 | 1.41x | 1.22x | 0.94x | 3.43x |
| LAPACK symmetric (sy) | 156 | 1.47x | 1.38x | 0.56x | 3.46x |
| LAPACK symmetric band (sb) | 18 | 2.49x | 2.51x | 1.78x | 3.00x |
| LAPACK symmetric packed (sp) | 44 | 1.78x | 1.62x | 0.98x | 4.21x |
| LAPACK symmetric tridiagonal (st) | 26 | 1.56x | 1.46x | 0.99x | 2.78x |
| LAPACK triangular (tr) | 34 | 1.35x | 1.22x | 0.61x | 2.92x |
| LAPACK triangular band (tb) | 12 | 1.16x | 1.19x | 0.75x | 1.45x |
| LAPACK triangular packed (tp) | 48 | 1.28x | 1.11x | 0.71x | 2.92x |
| LAPACK unitary (un) | 56 | 1.06x | 0.98x | 0.67x | 2.33x |
| LAPACK unitary packed (up) | 2 | 1.06x | 1.07x | 0.93x | 1.20x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| sla_porpvgrw | 128 | 4.91 µs | 40.93 µs | 8.33x |
| zlaror | 128 | 1.22 ms | 6.98 ms | 5.72x |
| sgghrd | 64 | 145.84 µs | 809.69 µs | 5.55x |
| slall2 | 128 | 22.02 µs | 114.16 µs | 5.19x |
| dgghrd | 64 | 185.56 µs | 929.27 µs | 5.01x |
| sgesc2 | 128 | 5.17 µs | 25.41 µs | 4.91x |
| dla_porpvgrw | 128 | 9.09 µs | 42.90 µs | 4.72x |
| clalsd | 128 | 102.42 µs | 468.20 µs | 4.57x |
| dlall2 | 128 | 36.14 µs | 162.91 µs | 4.51x |
| zlalsd | 128 | 182.91 µs | 812.09 µs | 4.44x |
| sla_gerpvgrw | 128 | 3.42 µs | 14.62 µs | 4.28x |
| sggevx | 64 | 332.03 µs | 1.42 ms | 4.27x |
| ssptrd | 128 | 126.73 µs | 533.30 µs | 4.21x |
| sggev | 64 | 333.35 µs | 1.40 ms | 4.20x |
| cla_porpvgrw | 128 | 10.23 µs | 42.43 µs | 4.15x |
| dlagsy | 128 | 392.01 µs | 1.59 ms | 4.05x |
| dggev | 64 | 413.00 µs | 1.62 ms | 3.93x |
| dggevx | 64 | 427.48 µs | 1.63 ms | 3.82x |
| dlagge | 128 | 844.38 µs | 3.10 ms | 3.67x |
| sgghd3 | 64 | 185.01 µs | 668.82 µs | 3.62x |
| dsptrd | 128 | 165.49 µs | 597.19 µs | 3.61x |
| slarge | 128 | 452.43 µs | 1.62 ms | 3.57x |
| dlarge | 128 | 585.70 µs | 2.08 ms | 3.55x |
| slagsy | 128 | 349.78 µs | 1.22 ms | 3.50x |
| sggev3 | 64 | 384.24 µs | 1.33 ms | 3.47x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zla_porfsx_extended | 128 | 39.02 ms | 5.59 ms | 0.14x |
| zla_herfsx_extended | 128 | 36.48 ms | 5.46 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.34 ms | 5.50 ms | 0.15x |
| cla_porfsx_extended | 128 | 26.44 ms | 4.45 ms | 0.17x |
| cla_syrfsx_extended | 128 | 23.88 ms | 4.30 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.03 ms | 4.43 ms | 0.18x |
| dla_porfsx_extended | 128 | 12.57 ms | 5.57 ms | 0.44x |
| dlanst | 128 | 213 ns | 95 ns | 0.45x |
| sla_porfsx_extended | 128 | 8.68 ms | 3.91 ms | 0.45x |
| slanst | 128 | 209 ns | 97 ns | 0.47x |
| dla_syrfsx_extended | 128 | 11.29 ms | 5.34 ms | 0.47x |
| dlangt | 128 | 213 ns | 103 ns | 0.49x |
| slangt | 128 | 204 ns | 100 ns | 0.49x |
| spotrs | 128 | 37.16 µs | 18.49 µs | 0.50x |
| zlarscl2 | 128 | 23.61 µs | 11.81 µs | 0.50x |
| clatm5 | 128 | 2.76 ms | 1.38 ms | 0.50x |
| sla_syrfsx_extended | 128 | 7.54 ms | 3.92 ms | 0.52x |
| ssytrs_3 | 128 | 32.98 µs | 18.39 µs | 0.56x |
| cgemm | 200 | 2.18 ms | 1.23 ms | 0.57x |
| dsytrs2 | 128 | 69.98 µs | 39.82 µs | 0.57x |
| dlasdq | 128 | 9.56 ms | 5.61 ms | 0.59x |
| clar1v | 128 | 104 ns | 63 ns | 0.60x |
| clarscl2 | 128 | 8.28 µs | 5.00 µs | 0.60x |
| ctrsyl | 128 | 2.74 ms | 1.68 ms | 0.61x |
| dsytrs_3 | 128 | 35.43 µs | 21.79 µs | 0.62x |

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
- **failed** — Fortran crash(signal): double free or corruption (!prev): 4 (clahef_aa, dlasyf_aa, dtrttf, zlahef_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/latm#.rs:#:#:: 4 (clatm2, dlatm2, slatm2, zlatm2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/lasq#.rs:#:#:: 4 (dlasq3, dlasq4, slasq3, slasq4)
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
