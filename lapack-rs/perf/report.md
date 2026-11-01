# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1607** of 2073 cases (336 failed, 14 mismatch, 116 untimed)
- geometric mean of rust/fortran time: **1.32x**, median **1.26x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 201 |
| within 5% | 252 |
| 1.05-2x | 946 |
| 2-4x | 206 |
| 4-10x | 2 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.98x | 1.00x | 0.69x | 1.28x |
| BLAS level 2 | 54 | 1.16x | 1.04x | 0.64x | 3.01x |
| BLAS level 3 | 38 | 1.02x | 0.96x | 0.57x | 2.89x |
| LAPACK Hermitian (he) | 94 | 1.38x | 1.32x | 0.82x | 2.24x |
| LAPACK Hermitian band (hb) | 18 | 1.84x | 1.86x | 1.26x | 2.69x |
| LAPACK Hermitian packed (hp) | 30 | 1.34x | 1.33x | 0.96x | 2.23x |
| LAPACK Hessenberg (hs) | 4 | 1.40x | 1.51x | 0.83x | 2.09x |
| LAPACK RFP (hf) | 2 | 0.97x | 0.97x | 0.95x | 0.99x |
| LAPACK RFP (pf) | 8 | 1.27x | 1.20x | 0.92x | 1.76x |
| LAPACK RFP (tf) | 14 | 1.08x | 1.06x | 0.76x | 1.55x |
| LAPACK SPD band (pb) | 36 | 1.27x | 1.27x | 0.82x | 2.28x |
| LAPACK SPD packed (pp) | 28 | 1.16x | 1.12x | 0.79x | 1.87x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.56x | 1.50x | 1.07x | 2.79x |
| LAPACK SPD/HPD (po) | 44 | 1.29x | 1.38x | 0.51x | 2.86x |
| LAPACK auxiliary | 414 | 1.23x | 1.18x | 0.14x | 4.73x |
| LAPACK bidiagonal (bd) | 2 | 1.97x | 1.97x | 1.97x | 1.97x |
| LAPACK general (ge) | 176 | 1.41x | 1.35x | 0.61x | 3.01x |
| LAPACK general band (gb) | 40 | 1.66x | 1.68x | 0.95x | 2.88x |
| LAPACK general tridiagonal (gt) | 26 | 1.18x | 1.22x | 0.87x | 1.95x |
| LAPACK generalized (gg) | 36 | 1.54x | 1.38x | 0.92x | 3.46x |
| LAPACK orthogonal (or) | 55 | 1.32x | 1.20x | 0.67x | 3.10x |
| LAPACK orthogonal packed (op) | 2 | 1.14x | 1.14x | 1.09x | 1.19x |
| LAPACK other | 21 | 1.37x | 1.24x | 0.81x | 3.35x |
| LAPACK symmetric (sy) | 156 | 1.47x | 1.37x | 0.56x | 3.50x |
| LAPACK symmetric band (sb) | 18 | 2.51x | 2.54x | 1.74x | 3.14x |
| LAPACK symmetric packed (sp) | 44 | 1.58x | 1.56x | 1.05x | 2.35x |
| LAPACK symmetric tridiagonal (st) | 26 | 1.57x | 1.48x | 1.03x | 2.87x |
| LAPACK triangular (tr) | 34 | 1.22x | 1.18x | 0.66x | 2.19x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.17x | 0.74x | 1.46x |
| LAPACK triangular packed (tp) | 48 | 1.23x | 1.09x | 0.71x | 2.62x |
| LAPACK unitary (un) | 56 | 1.09x | 1.00x | 0.67x | 2.53x |
| LAPACK unitary packed (up) | 2 | 1.08x | 1.08x | 0.97x | 1.20x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zlalsd | 128 | 183.07 µs | 866.39 µs | 4.73x |
| clalsd | 128 | 104.75 µs | 469.62 µs | 4.48x |
| dlagsy | 128 | 398.43 µs | 1.55 ms | 3.90x |
| sla_gerpvgrw | 128 | 4.13 µs | 15.74 µs | 3.81x |
| slagsy | 128 | 341.73 µs | 1.25 ms | 3.67x |
| dlagge | 128 | 882.14 µs | 3.09 ms | 3.50x |
| ssytrf_aa | 128 | 39.22 µs | 137.10 µs | 3.50x |
| sgghd3 | 64 | 185.47 µs | 641.21 µs | 3.46x |
| sla_gbrpvgrw | 128 | 471 ns | 1.62 µs | 3.43x |
| sggev3 | 64 | 386.25 µs | 1.32 ms | 3.41x |
| spstf2 | 128 | 34.49 µs | 115.54 µs | 3.35x |
| slagge | 128 | 683.70 µs | 2.28 ms | 3.33x |
| slalsd | 128 | 92.68 µs | 304.90 µs | 3.29x |
| slarrv | 128 | 656 ns | 2.15 µs | 3.28x |
| slall2 | 128 | 22.45 µs | 72.40 µs | 3.23x |
| slahr2 | 128 | 60.82 µs | 195.43 µs | 3.21x |
| dlahr2 | 128 | 84.10 µs | 268.67 µs | 3.19x |
| ssbgv | 64 | 125.60 µs | 394.79 µs | 3.14x |
| slatmr | 128 | 48.80 µs | 152.38 µs | 3.12x |
| dlatmr | 128 | 48.79 µs | 152.30 µs | 3.12x |
| dorcsd | 128 | 162.62 µs | 503.68 µs | 3.10x |
| dggev3 | 64 | 471.04 µs | 1.45 ms | 3.08x |
| sla_syrpvgrw | 128 | 14.08 µs | 43.32 µs | 3.08x |
| ssbgvx | 64 | 126.92 µs | 387.81 µs | 3.06x |
| zlatmr | 128 | 77.97 µs | 235.92 µs | 3.03x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zla_porfsx_extended | 128 | 39.67 ms | 5.63 ms | 0.14x |
| zla_herfsx_extended | 128 | 37.07 ms | 5.58 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.89 ms | 5.59 ms | 0.15x |
| cla_porfsx_extended | 128 | 26.55 ms | 4.50 ms | 0.17x |
| cla_syrfsx_extended | 128 | 24.08 ms | 4.35 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.26 ms | 4.47 ms | 0.18x |
| dla_porfsx_extended | 128 | 12.59 ms | 5.43 ms | 0.43x |
| slanst | 128 | 206 ns | 91 ns | 0.44x |
| sla_porfsx_extended | 128 | 8.97 ms | 4.01 ms | 0.45x |
| slangt | 128 | 215 ns | 96 ns | 0.45x |
| dlanst | 128 | 214 ns | 101 ns | 0.47x |
| dlangt | 128 | 205 ns | 98 ns | 0.48x |
| dla_syrfsx_extended | 128 | 11.32 ms | 5.43 ms | 0.48x |
| clatm5 | 128 | 2.78 ms | 1.41 ms | 0.51x |
| spotrs | 128 | 36.81 µs | 18.87 µs | 0.51x |
| zlarscl2 | 128 | 23.88 µs | 12.28 µs | 0.51x |
| sla_syrfsx_extended | 128 | 7.63 ms | 3.98 ms | 0.52x |
| dlasdq | 128 | 9.88 ms | 5.34 ms | 0.54x |
| ssytrs_3 | 128 | 34.15 µs | 19.10 µs | 0.56x |
| dsytrs2 | 128 | 71.54 µs | 40.38 µs | 0.56x |
| cgemm | 200 | 2.20 ms | 1.24 ms | 0.57x |
| dsytrs_3 | 128 | 36.26 µs | 22.03 µs | 0.61x |
| cgesc2 | 128 | 19.95 µs | 12.15 µs | 0.61x |
| dlaeda | 128 | 122 ns | 75 ns | 0.61x |
| zgemm | 200 | 3.94 ms | 2.44 ms | 0.62x |

## Not compared

- **failed** — Fortran crash#: 176 (cbbcsd, cgebak, cgebal, cgelq, cgemlq, cgemqr, cgeqr, cgesdd, ...)
- **untimed** — under # ns (# / # ns): below timer resolution: 116 (chb2st_kernels, cla_wwaddw, clacgv, cladiv, claesy, claev2, clags2, clagtm, ...)
- **failed** — info Fortran=# Rust=#: 46 (cgelsy, cgsvj0, cgsvj1, cpftrf, ctgsy2, ctgsyl, dgelsy, dgsvj1, ...)
- **failed** — Fortran crash(signal): 44 (chpmv, chpr, chpr2, clapmt, cspmv, cspr, ctpmv, ctpsv, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laed#.rs:#:#:: 15 (claed0, claed7, claed8, dlaed0, dlaed7, dlaed7_br, dlaed8, slaed0, ...)
- **mismatch** — checksums differ (Fortran #, Rust #): 14 (cgtts2, clacn2, clarot, dbdsdc, dlacn2, dlarot, dlasy2, sbdsdc, ...)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/helpers/blocks.: 10 (cunmr3, cunmrz, cupmtr, dormr3, dormrz, sopmtr, sormr3, sormrz, ...)
- **failed** — Fortran timeout: 9 (clapmr, dlapmr, dlarrb, dlarrj, slapmr, slapmt, slarrb, slarrj, ...)
- **failed** — Fortran crash(signal): corrupted size vs. prev_size: 6 (dbdtgk, dlaed8_br, slaed2, slakf2, ssfrk, zlaed7)
- **failed** — Fortran crash(signal): double free or corruption (!prev): 4 (clahef_aa, dtrttf, zlahef_aa, zlasyf_aa)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/latm#.rs:#:#:: 4 (clatm2, dlatm2, slatm2, zlatm2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/lasq#.rs:#:#:: 4 (dlasq3, dlasq4, slasq3, slasq4)
- **failed** — Fortran crash(signal): *** stack smashing detected ***: terminated: 3 (clatdf, dlatdf, slatdf)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/laset.rs:#:#:: 2 (clakf2, zlakf2)
- **failed** — Fortran crash(signal): free(): invalid next size (normal): 2 (clasyf_aa, dsfrk)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/tgex#.rs:#:#:: 2 (ctgex2, ztgex2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/stebr.rs:#:#:: 2 (dlaed0_merge_pair, slaed0_merge_pair)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/bdsvdmr#.rs:#:#: 2 (dlarrb_tgk, slarrb_tgk)
- **failed** — Fortran crash(signal): double free or corruption (out): 1 (dlakf2)
- **failed** — Rust crash#: thread 'main' # panicked at lapack-rs/src/opmtr.rs:#:#:: 1 (dopmtr)
- **failed** — Fortran crash(signal): free(): invalid size: 1 (sbdtgk)
- **failed** — Fortran crash(signal): Fatal glibc error: malloc.c:# (sysmalloc): asse: 1 (ssteqr_boundary_br)
- **failed** — Fortran crash(signal): malloc(): corrupted top size: 1 (strttf)
