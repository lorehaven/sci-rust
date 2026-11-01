# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1607** of 2073 cases (336 failed, 14 mismatch, 116 untimed)
- geometric mean of rust/fortran time: **1.45x**, median **1.37x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 194 |
| within 5% | 218 |
| 1.05-2x | 833 |
| 2-4x | 337 |
| 4-10x | 25 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 1.00x | 1.00x | 0.69x | 1.29x |
| BLAS level 2 | 54 | 1.14x | 1.01x | 0.67x | 2.80x |
| BLAS level 3 | 38 | 1.06x | 1.02x | 0.56x | 2.13x |
| LAPACK Hermitian (he) | 94 | 1.46x | 1.53x | 0.84x | 2.43x |
| LAPACK Hermitian band (hb) | 18 | 1.80x | 1.87x | 1.23x | 2.73x |
| LAPACK Hermitian packed (hp) | 30 | 1.66x | 1.65x | 1.06x | 3.18x |
| LAPACK Hessenberg (hs) | 4 | 1.43x | 1.55x | 0.85x | 2.13x |
| LAPACK RFP (hf) | 2 | 0.97x | 0.97x | 0.95x | 1.00x |
| LAPACK RFP (pf) | 8 | 1.23x | 1.16x | 0.92x | 1.76x |
| LAPACK RFP (tf) | 14 | 1.45x | 1.23x | 0.77x | 6.15x |
| LAPACK SPD band (pb) | 36 | 1.26x | 1.24x | 0.82x | 2.50x |
| LAPACK SPD packed (pp) | 28 | 2.05x | 1.93x | 1.17x | 5.04x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.57x | 1.49x | 1.10x | 3.19x |
| LAPACK SPD/HPD (po) | 44 | 1.40x | 1.42x | 0.51x | 3.53x |
| LAPACK auxiliary | 415 | 1.33x | 1.26x | 0.14x | 8.33x |
| LAPACK bidiagonal (bd) | 2 | 2.05x | 2.05x | 1.98x | 2.13x |
| LAPACK general (ge) | 176 | 1.45x | 1.44x | 0.78x | 3.22x |
| LAPACK general band (gb) | 40 | 2.29x | 2.30x | 1.14x | 4.53x |
| LAPACK general tridiagonal (gt) | 26 | 1.18x | 1.22x | 0.85x | 1.94x |
| LAPACK generalized (gg) | 36 | 1.95x | 1.61x | 0.96x | 6.00x |
| LAPACK orthogonal (or) | 55 | 1.52x | 1.33x | 0.66x | 7.67x |
| LAPACK orthogonal packed (op) | 2 | 1.15x | 1.16x | 1.09x | 1.23x |
| LAPACK other | 20 | 1.41x | 1.31x | 0.90x | 3.31x |
| LAPACK symmetric (sy) | 156 | 1.64x | 1.71x | 0.54x | 4.18x |
| LAPACK symmetric band (sb) | 18 | 2.50x | 2.49x | 1.77x | 3.11x |
| LAPACK symmetric packed (sp) | 44 | 2.12x | 2.30x | 1.02x | 3.77x |
| LAPACK symmetric tridiagonal (st) | 26 | 1.56x | 1.44x | 1.02x | 2.76x |
| LAPACK triangular (tr) | 34 | 1.34x | 1.27x | 0.66x | 2.83x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.21x | 0.75x | 1.43x |
| LAPACK triangular packed (tp) | 48 | 1.61x | 1.49x | 0.84x | 5.34x |
| LAPACK unitary (un) | 56 | 1.17x | 1.05x | 0.71x | 3.79x |
| LAPACK unitary packed (up) | 2 | 1.05x | 1.06x | 0.92x | 1.20x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| sla_porpvgrw | 128 | 5.05 µs | 42.10 µs | 8.33x |
| sorbdb4 | 128 | 95.99 µs | 736.50 µs | 7.67x |
| sorcsd | 128 | 91.20 µs | 614.61 µs | 6.74x |
| stfttp | 128 | 1.49 µs | 9.16 µs | 6.15x |
| sgghrd | 64 | 149.14 µs | 894.87 µs | 6.00x |
| zlaror | 128 | 1.23 ms | 7.24 ms | 5.90x |
| dorcsd | 128 | 167.41 µs | 936.25 µs | 5.59x |
| dorbdb4 | 128 | 177.30 µs | 987.00 µs | 5.57x |
| dtpqrt2 | 128 | 235.44 µs | 1.26 ms | 5.34x |
| slall2 | 128 | 22.31 µs | 116.81 µs | 5.24x |
| stpttf | 128 | 1.77 µs | 9.16 µs | 5.17x |
| dpptri | 128 | 123.77 µs | 623.27 µs | 5.04x |
| dla_porpvgrw | 128 | 8.84 µs | 44.18 µs | 5.00x |
| clalsd | 128 | 105.03 µs | 511.92 µs | 4.87x |
| dgghrd | 64 | 189.25 µs | 878.90 µs | 4.64x |
| zlalsd | 128 | 182.22 µs | 839.31 µs | 4.61x |
| sgbtf2 | 128 | 2.38 µs | 10.78 µs | 4.53x |
| sggevx | 64 | 341.69 µs | 1.54 ms | 4.50x |
| dlall2 | 128 | 36.83 µs | 165.09 µs | 4.48x |
| sgbtrf | 128 | 2.39 µs | 10.68 µs | 4.47x |
| sggev | 64 | 344.74 µs | 1.53 ms | 4.43x |
| dgbtrf | 128 | 2.62 µs | 11.41 µs | 4.35x |
| cla_porpvgrw | 128 | 10.26 µs | 44.32 µs | 4.32x |
| dgbtf2 | 128 | 2.60 µs | 11.15 µs | 4.30x |
| ssygst | 128 | 126.82 µs | 529.90 µs | 4.18x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zla_porfsx_extended | 128 | 39.89 ms | 5.72 ms | 0.14x |
| zla_herfsx_extended | 128 | 37.50 ms | 5.85 ms | 0.16x |
| zla_syrfsx_extended | 128 | 36.97 ms | 5.86 ms | 0.16x |
| cla_porfsx_extended | 128 | 27.27 ms | 4.58 ms | 0.17x |
| cla_herfsx_extended | 128 | 24.69 ms | 4.67 ms | 0.19x |
| cla_syrfsx_extended | 128 | 24.33 ms | 4.70 ms | 0.19x |
| dla_porfsx_extended | 128 | 12.75 ms | 5.47 ms | 0.43x |
| sla_porfsx_extended | 128 | 8.92 ms | 4.04 ms | 0.45x |
| slanst | 128 | 204 ns | 94 ns | 0.46x |
| slangt | 128 | 215 ns | 99 ns | 0.46x |
| dlanst | 128 | 218 ns | 102 ns | 0.47x |
| dlangt | 128 | 208 ns | 98 ns | 0.47x |
| dla_syrfsx_extended | 128 | 11.51 ms | 5.65 ms | 0.49x |
| clatm5 | 128 | 2.79 ms | 1.40 ms | 0.50x |
| zlarscl2 | 128 | 23.91 µs | 12.14 µs | 0.51x |
| spotrs | 128 | 36.53 µs | 18.62 µs | 0.51x |
| sla_syrfsx_extended | 128 | 7.69 ms | 4.15 ms | 0.54x |
| dsytrs2 | 128 | 70.42 µs | 38.16 µs | 0.54x |
| ssytrs_3 | 128 | 33.27 µs | 18.30 µs | 0.55x |
| ssytf2_rk | 128 | 85.99 µs | 47.89 µs | 0.56x |
| cgemm | 200 | 2.22 ms | 1.25 ms | 0.56x |
| dlasdq | 128 | 9.82 ms | 5.78 ms | 0.59x |
| clarscl2 | 128 | 8.38 µs | 5.10 µs | 0.61x |
| zgemm | 200 | 3.97 ms | 2.45 ms | 0.62x |
| dsytrs_3 | 128 | 36.19 µs | 22.61 µs | 0.62x |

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
