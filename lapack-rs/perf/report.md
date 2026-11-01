# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1608** of 2073 cases (336 failed, 14 mismatch, 115 untimed)
- geometric mean of rust/fortran time: **1.34x**, median **1.29x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 222 |
| within 5% | 221 |
| 1.05-2x | 914 |
| 2-4x | 247 |
| 4-10x | 4 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.98x | 0.99x | 0.70x | 1.32x |
| BLAS level 2 | 54 | 1.14x | 1.02x | 0.62x | 2.69x |
| BLAS level 3 | 38 | 1.02x | 0.97x | 0.56x | 2.12x |
| LAPACK Hermitian (he) | 94 | 1.35x | 1.31x | 0.84x | 2.21x |
| LAPACK Hermitian band (hb) | 18 | 1.77x | 1.77x | 1.25x | 2.67x |
| LAPACK Hermitian packed (hp) | 30 | 1.48x | 1.39x | 1.02x | 2.96x |
| LAPACK Hessenberg (hs) | 4 | 1.43x | 1.55x | 0.85x | 2.11x |
| LAPACK RFP (hf) | 2 | 0.96x | 0.96x | 0.92x | 0.99x |
| LAPACK RFP (pf) | 8 | 1.31x | 1.23x | 0.92x | 1.85x |
| LAPACK RFP (tf) | 14 | 1.06x | 1.02x | 0.76x | 1.63x |
| LAPACK SPD band (pb) | 36 | 1.26x | 1.21x | 0.79x | 2.26x |
| LAPACK SPD packed (pp) | 28 | 1.64x | 1.40x | 0.88x | 3.02x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.55x | 1.49x | 1.02x | 2.72x |
| LAPACK SPD/HPD (po) | 44 | 1.40x | 1.43x | 0.51x | 3.27x |
| LAPACK auxiliary | 415 | 1.26x | 1.21x | 0.14x | 5.70x |
| LAPACK bidiagonal (bd) | 2 | 1.93x | 1.93x | 1.90x | 1.97x |
| LAPACK general (ge) | 176 | 1.43x | 1.42x | 0.54x | 2.94x |
| LAPACK general band (gb) | 40 | 1.59x | 1.59x | 0.99x | 2.40x |
| LAPACK general tridiagonal (gt) | 26 | 1.18x | 1.23x | 0.92x | 1.93x |
| LAPACK generalized (gg) | 36 | 1.55x | 1.46x | 0.92x | 3.44x |
| LAPACK orthogonal (or) | 55 | 1.36x | 1.28x | 0.68x | 3.07x |
| LAPACK orthogonal packed (op) | 2 | 1.14x | 1.14x | 1.09x | 1.19x |
| LAPACK other | 21 | 1.36x | 1.19x | 0.81x | 3.20x |
| LAPACK symmetric (sy) | 156 | 1.47x | 1.35x | 0.55x | 3.35x |
| LAPACK symmetric band (sb) | 18 | 2.58x | 2.51x | 1.82x | 3.30x |
| LAPACK symmetric packed (sp) | 44 | 1.77x | 1.62x | 1.01x | 4.22x |
| LAPACK symmetric tridiagonal (st) | 26 | 1.55x | 1.42x | 1.00x | 2.77x |
| LAPACK triangular (tr) | 34 | 1.34x | 1.26x | 0.61x | 2.93x |
| LAPACK triangular band (tb) | 12 | 1.16x | 1.20x | 0.75x | 1.40x |
| LAPACK triangular packed (tp) | 48 | 1.30x | 1.18x | 0.70x | 2.76x |
| LAPACK unitary (un) | 56 | 1.09x | 1.01x | 0.67x | 2.42x |
| LAPACK unitary packed (up) | 2 | 1.05x | 1.06x | 0.92x | 1.20x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zlaror | 128 | 1.25 ms | 7.11 ms | 5.70x |
| clalsd | 128 | 106.78 µs | 472.34 µs | 4.42x |
| zlalsd | 128 | 182.30 µs | 794.06 µs | 4.36x |
| dsptrd | 128 | 162.57 µs | 686.75 µs | 4.22x |
| sla_gerpvgrw | 128 | 3.78 µs | 15.10 µs | 4.00x |
| dlagsy | 128 | 399.23 µs | 1.55 ms | 3.89x |
| dlagge | 128 | 856.59 µs | 3.14 ms | 3.66x |
| dlarge | 128 | 593.24 µs | 2.14 ms | 3.61x |
| slarge | 128 | 462.04 µs | 1.64 ms | 3.55x |
| slagsy | 128 | 347.16 µs | 1.22 ms | 3.53x |
| sla_gbrpvgrw | 128 | 470 ns | 1.63 µs | 3.48x |
| ssptrd | 128 | 129.41 µs | 447.10 µs | 3.45x |
| sgghd3 | 64 | 187.19 µs | 644.85 µs | 3.44x |
| sggev3 | 64 | 391.96 µs | 1.34 ms | 3.43x |
| ssytrf_aa | 128 | 40.99 µs | 137.28 µs | 3.35x |
| slagge | 128 | 695.06 µs | 2.33 ms | 3.35x |
| ssbgv | 64 | 126.41 µs | 417.60 µs | 3.30x |
| slalsd | 128 | 96.84 µs | 319.64 µs | 3.30x |
| ssbgvx | 64 | 127.16 µs | 418.33 µs | 3.29x |
| dpocon | 128 | 21.32 µs | 69.72 µs | 3.27x |
| slall2 | 128 | 22.60 µs | 73.58 µs | 3.26x |
| dposvxx | 128 | 118.81 µs | 383.07 µs | 3.22x |
| spstf2 | 128 | 35.79 µs | 114.70 µs | 3.20x |
| spocon | 128 | 17.06 µs | 54.56 µs | 3.20x |
| sla_syrpvgrw | 128 | 13.98 µs | 44.49 µs | 3.18x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zla_porfsx_extended | 128 | 39.81 ms | 5.75 ms | 0.14x |
| zla_herfsx_extended | 128 | 37.44 ms | 5.57 ms | 0.15x |
| zla_syrfsx_extended | 128 | 37.09 ms | 5.62 ms | 0.15x |
| cla_porfsx_extended | 128 | 26.78 ms | 4.51 ms | 0.17x |
| cla_syrfsx_extended | 128 | 24.39 ms | 4.39 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.62 ms | 4.51 ms | 0.18x |
| dla_porfsx_extended | 128 | 12.92 ms | 5.57 ms | 0.43x |
| dlanst | 128 | 222 ns | 98 ns | 0.44x |
| slangt | 128 | 222 ns | 100 ns | 0.45x |
| sla_porfsx_extended | 128 | 8.90 ms | 4.07 ms | 0.46x |
| slanst | 128 | 218 ns | 100 ns | 0.46x |
| dlangt | 128 | 212 ns | 100 ns | 0.47x |
| dla_syrfsx_extended | 128 | 11.50 ms | 5.43 ms | 0.47x |
| zlarscl2 | 128 | 24.88 µs | 12.21 µs | 0.49x |
| clatm5 | 128 | 2.79 ms | 1.41 ms | 0.51x |
| spotrs | 128 | 36.71 µs | 18.59 µs | 0.51x |
| sla_syrfsx_extended | 128 | 7.74 ms | 4.04 ms | 0.52x |
| cgesc2 | 128 | 20.36 µs | 10.91 µs | 0.54x |
| ssytrs_3 | 128 | 33.59 µs | 18.35 µs | 0.55x |
| cgemm | 200 | 2.21 ms | 1.25 ms | 0.56x |
| dlasdq | 128 | 9.88 ms | 5.58 ms | 0.56x |
| ctrsyl | 128 | 2.82 ms | 1.71 ms | 0.61x |
| dsytrs2 | 128 | 72.06 µs | 44.45 µs | 0.62x |
| zgemv | 1000 | 880.17 µs | 544.51 µs | 0.62x |
| zgemm | 200 | 3.96 ms | 2.46 ms | 0.62x |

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
- **failed** — Fortran crash(signal): double free or corruption (!prev): 5 (clahef_aa, dlasyf_aa, dtrttf, zlahef_aa, zlasyf_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/latm#.rs:#:#:: 4 (clatm2, dlatm2, slatm2, zlatm2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/lasq#.rs:#:#:: 4 (dlasq3, dlasq4, slasq3, slasq4)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laset.rs:#:#:: 3 (clakf2, dlakf2, zlakf2)
- **failed** — Fortran crash(signal): *** stack smashing detected ***: terminated: 3 (clatdf, dlatdf, slatdf)
- **failed** — Fortran crash(signal): free(): invalid next size (normal): 2 (clasyf_aa, dsfrk)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/tgex#.rs:#:#:: 2 (ctgex2, ztgex2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/stebr.rs:#:#:: 2 (dlaed0_merge_pair, slaed0_merge_pair)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/bdsvdmr#.rs:#:#: 2 (dlarrb_tgk, slarrb_tgk)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/opmtr.rs:#:#:: 1 (dopmtr)
- **failed** — Fortran crash(signal): free(): invalid size: 1 (sbdtgk)
- **failed** — Fortran crash(signal): Fatal glibc error: malloc.c:# (sysmalloc): asse: 1 (ssteqr_boundary_br)
- **failed** — Fortran crash(signal): malloc(): corrupted top size: 1 (strttf)
