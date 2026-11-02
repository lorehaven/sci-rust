# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **1864** of 2063 cases (69 failed, 6 mismatch, 124 untimed)
- geometric mean of rust/fortran time: **1.20x**, median **1.17x** (below 1 = Rust faster)

| band | routines |
|---|---:|
| faster | 348 |
| within 5% | 294 |
| 1.05-2x | 1114 |
| 2-4x | 100 |
| 4-10x | 8 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.97x | 1.00x | 0.67x | 1.28x |
| BLAS level 2 | 78 | 1.05x | 1.00x | 0.57x | 2.52x |
| BLAS level 3 | 38 | 1.02x | 0.98x | 0.57x | 2.33x |
| LAPACK Hermitian (he) | 102 | 1.23x | 1.19x | 0.79x | 2.02x |
| LAPACK Hermitian band (hb) | 18 | 1.52x | 1.57x | 0.91x | 2.43x |
| LAPACK Hermitian packed (hp) | 30 | 1.25x | 1.25x | 0.89x | 1.89x |
| LAPACK Hessenberg (hs) | 4 | 1.43x | 1.54x | 0.84x | 2.16x |
| LAPACK RFP (hf) | 2 | 0.92x | 0.92x | 0.89x | 0.96x |
| LAPACK RFP (pf) | 8 | 1.15x | 1.15x | 0.90x | 1.42x |
| LAPACK RFP (sf) | 2 | 1.26x | 1.26x | 1.20x | 1.32x |
| LAPACK RFP (tf) | 14 | 1.02x | 1.00x | 0.72x | 1.78x |
| LAPACK SPD band (pb) | 36 | 1.29x | 1.28x | 0.80x | 2.26x |
| LAPACK SPD packed (pp) | 28 | 1.15x | 1.15x | 0.68x | 2.21x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.44x | 1.46x | 0.85x | 2.10x |
| LAPACK SPD/HPD (po) | 44 | 1.21x | 1.25x | 0.50x | 2.74x |
| LAPACK auxiliary | 501 | 1.14x | 1.15x | 0.09x | 5.19x |
| LAPACK bidiagonal (bd) | 12 | 1.79x | 1.74x | 1.02x | 3.31x |
| LAPACK general (ge) | 224 | 1.27x | 1.22x | 0.50x | 2.93x |
| LAPACK general band (gb) | 40 | 1.55x | 1.53x | 1.02x | 2.62x |
| LAPACK general tridiagonal (gt) | 26 | 1.17x | 1.23x | 0.80x | 1.99x |
| LAPACK generalized (gg) | 44 | 1.41x | 1.25x | 0.88x | 2.89x |
| LAPACK generalized (pencil) (tg) | 2 | 1.67x | 1.67x | 1.66x | 1.68x |
| LAPACK orthogonal (or) | 73 | 1.19x | 1.12x | 0.62x | 2.79x |
| LAPACK orthogonal packed (op) | 4 | 1.18x | 1.20x | 0.91x | 1.55x |
| LAPACK other | 27 | 1.17x | 1.05x | 0.79x | 2.49x |
| LAPACK symmetric (sy) | 170 | 1.30x | 1.30x | 0.54x | 2.42x |
| LAPACK symmetric band (sb) | 18 | 1.95x | 2.18x | 1.24x | 2.40x |
| LAPACK symmetric packed (sp) | 44 | 1.45x | 1.49x | 0.99x | 2.20x |
| LAPACK symmetric tridiagonal (st) | 32 | 1.18x | 1.17x | 0.86x | 1.65x |
| LAPACK triangular (tr) | 36 | 1.12x | 1.14x | 0.66x | 1.66x |
| LAPACK triangular band (tb) | 12 | 1.18x | 1.23x | 0.75x | 1.44x |
| LAPACK triangular packed (tp) | 48 | 1.05x | 1.06x | 0.43x | 1.89x |
| LAPACK unitary (un) | 74 | 1.05x | 1.01x | 0.68x | 2.27x |
| LAPACK unitary packed (up) | 4 | 1.15x | 1.21x | 0.86x | 1.40x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zlapmr | 128 | 63 ns | 329 ns | 5.19x |
| slapmr | 128 | 65 ns | 322 ns | 4.93x |
| zlapmt | 128 | 67 ns | 327 ns | 4.85x |
| slapmt | 128 | 67 ns | 322 ns | 4.81x |
| dlapmt | 128 | 71 ns | 326 ns | 4.57x |
| dlapmr | 128 | 72 ns | 327 ns | 4.54x |
| clapmr | 128 | 75 ns | 323 ns | 4.29x |
| clapmt | 128 | 76 ns | 323 ns | 4.27x |
| dlatmr | 128 | 47.82 µs | 169.64 µs | 3.55x |
| dbdsvdmr3 | 128 | 1.57 ms | 5.20 ms | 3.31x |
| slarrv | 128 | 642 ns | 2.09 µs | 3.26x |
| clalsd | 128 | 103.35 µs | 336.33 µs | 3.25x |
| zlalsd | 128 | 180.03 µs | 568.51 µs | 3.16x |
| slatmr | 128 | 49.30 µs | 147.36 µs | 2.99x |
| sbdsvdmr3 | 128 | 1.07 ms | 3.17 ms | 2.95x |
| sgelq | 128 | 112.90 µs | 331.23 µs | 2.93x |
| clarrv | 128 | 725 ns | 2.09 µs | 2.89x |
| sggev3 | 64 | 386.44 µs | 1.12 ms | 2.89x |
| zlatmr | 128 | 82.32 µs | 237.37 µs | 2.88x |
| sgeevx | 64 | 328.77 µs | 944.84 µs | 2.87x |
| dgelq | 128 | 190.18 µs | 537.21 µs | 2.82x |
| sorcsd | 128 | 88.86 µs | 247.82 µs | 2.79x |
| dposvxx | 128 | 118.60 µs | 324.90 µs | 2.74x |
| sgeev | 64 | 346.41 µs | 930.67 µs | 2.69x |
| dlar2v | 128 | 636 ns | 1.69 µs | 2.66x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| claed7 | 128 | 200.06 µs | 17.82 µs | 0.09x |
| zla_gerfsx_extended | 128 | 36.25 ms | 5.09 ms | 0.14x |
| zla_porfsx_extended | 128 | 38.88 ms | 5.57 ms | 0.14x |
| zla_herfsx_extended | 128 | 36.23 ms | 5.49 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.24 ms | 5.58 ms | 0.15x |
| cla_porfsx_extended | 128 | 26.44 ms | 4.46 ms | 0.17x |
| cla_gerfsx_extended | 128 | 24.15 ms | 4.35 ms | 0.18x |
| cla_syrfsx_extended | 128 | 23.92 ms | 4.36 ms | 0.18x |
| cla_herfsx_extended | 128 | 23.86 ms | 4.51 ms | 0.19x |
| zla_gbrfsx_extended | 128 | 4.98 ms | 1.01 ms | 0.20x |
| dlaed7 | 128 | 6.20 µs | 1.33 µs | 0.22x |
| cla_gbrfsx_extended | 128 | 3.28 ms | 770.45 µs | 0.23x |
| slaed7 | 128 | 4.87 µs | 1.19 µs | 0.24x |
| dlarzb | 128 | 2.69 ms | 935.32 µs | 0.35x |
| dlasdq | 128 | 9.65 ms | 3.44 ms | 0.36x |
| dla_gerfsx_extended | 128 | 11.49 ms | 4.58 ms | 0.40x |
| clatm1 | 128 | 6.80 µs | 2.93 µs | 0.43x |
| sla_gerfsx_extended | 128 | 7.92 ms | 3.42 ms | 0.43x |
| ztplqt | 128 | 3.22 ms | 1.40 ms | 0.43x |
| dla_porfsx_extended | 128 | 12.36 ms | 5.37 ms | 0.43x |
| ztplqt2 | 128 | 3.19 ms | 1.41 ms | 0.44x |
| dlanst | 128 | 214 ns | 95 ns | 0.45x |
| sla_porfsx_extended | 128 | 8.65 ms | 3.92 ms | 0.45x |
| slanst | 128 | 202 ns | 92 ns | 0.46x |
| dlangt | 128 | 208 ns | 97 ns | 0.47x |

## Not compared

- **untimed** — under # ns (# / # ns): below timer resolution: 124 (chb2st_kernels, cla_wwaddw, clacgv, cladiv, claev2, clags2, clagtm, claic1, ...)
- **failed** — info Fortran=# Rust=#: 69 (cgelsy, cgsvj0, cgsvj1, claed8, claqps, cpftrf, ctgsy2, ctgsyl, ...)
- **mismatch** — checksums differ (Fortran #, Rust #): 6 (cgtts2, clacn2, dlacn2, slacn2, zgtts2, zlacn2)
