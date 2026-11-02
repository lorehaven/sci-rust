# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2044** of 2063 cases (19 untimed)
- geometric mean of rust/fortran time: **1.20x**, median **1.16x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...

| band | routines |
|---|---:|
| faster | 403 |
| within 5% | 324 |
| 1.05-2x | 1189 |
| 2-4x | 128 |
| 4-10x | 0 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 39 | 0.98x | 1.00x | 0.69x | 1.26x |
| BLAS level 2 | 78 | 1.04x | 1.00x | 0.60x | 2.51x |
| BLAS level 3 | 38 | 1.02x | 0.97x | 0.56x | 3.00x |
| LAPACK Hermitian (he) | 102 | 1.24x | 1.22x | 0.80x | 1.98x |
| LAPACK Hermitian band (hb) | 20 | 1.52x | 1.60x | 0.90x | 2.53x |
| LAPACK Hermitian packed (hp) | 30 | 1.26x | 1.22x | 0.90x | 1.88x |
| LAPACK Hessenberg (hs) | 4 | 1.44x | 1.50x | 0.91x | 2.17x |
| LAPACK RFP (hf) | 2 | 0.92x | 0.92x | 0.88x | 0.96x |
| LAPACK RFP (pf) | 12 | 1.16x | 1.17x | 0.92x | 1.42x |
| LAPACK RFP (sf) | 2 | 1.55x | 1.58x | 1.29x | 1.86x |
| LAPACK RFP (tf) | 16 | 1.04x | 1.02x | 0.72x | 1.40x |
| LAPACK SPD band (pb) | 36 | 1.26x | 1.26x | 0.83x | 1.85x |
| LAPACK SPD packed (pp) | 28 | 1.13x | 1.13x | 0.80x | 1.47x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.45x | 1.48x | 0.86x | 2.08x |
| LAPACK SPD/HPD (po) | 44 | 1.20x | 1.22x | 0.50x | 2.84x |
| LAPACK auxiliary | 629 | 1.12x | 1.13x | 0.09x | 3.56x |
| LAPACK bidiagonal (bd) | 12 | 1.69x | 1.58x | 1.04x | 3.46x |
| LAPACK general (ge) | 228 | 1.29x | 1.23x | 0.51x | 3.43x |
| LAPACK general band (gb) | 40 | 1.54x | 1.50x | 1.01x | 2.51x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.12x | 0.81x | 1.90x |
| LAPACK generalized (gg) | 44 | 1.41x | 1.28x | 0.86x | 2.95x |
| LAPACK generalized (pencil) (tg) | 16 | 1.15x | 1.16x | 0.78x | 1.59x |
| LAPACK orthogonal (or) | 74 | 1.22x | 1.14x | 0.62x | 3.62x |
| LAPACK orthogonal packed (op) | 4 | 1.21x | 1.22x | 0.94x | 1.62x |
| LAPACK other | 44 | 1.15x | 1.07x | 0.70x | 3.11x |
| LAPACK symmetric (sy) | 170 | 1.30x | 1.30x | 0.51x | 2.39x |
| LAPACK symmetric band (sb) | 20 | 2.10x | 2.17x | 1.48x | 3.77x |
| LAPACK symmetric packed (sp) | 44 | 1.47x | 1.44x | 0.82x | 2.89x |
| LAPACK symmetric tridiagonal (st) | 32 | 1.23x | 1.19x | 0.86x | 1.67x |
| LAPACK triangular (tr) | 40 | 1.09x | 1.11x | 0.63x | 1.67x |
| LAPACK triangular band (tb) | 12 | 1.16x | 1.17x | 0.74x | 1.43x |
| LAPACK triangular packed (tp) | 48 | 1.04x | 1.06x | 0.44x | 1.94x |
| LAPACK unitary (un) | 74 | 1.03x | 1.01x | 0.68x | 2.56x |
| LAPACK unitary packed (up) | 4 | 1.13x | 1.18x | 0.87x | 1.35x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| ssb2st_kernels | 128 | 596 ns | 2.25 µs | 3.77x |
| sorcsd2by1 | 128 | 34 ns | 122 ns | 3.62x |
| slapmr | 128 | 98 ns | 349 ns | 3.56x |
| dlatmr | 128 | 48.76 µs | 173.21 µs | 3.55x |
| slasdt | 128 | 4 ns | 14 ns | 3.54x |
| slapmt | 128 | 98 ns | 346 ns | 3.52x |
| dbdsvdmr3 | 128 | 1.62 ms | 5.59 ms | 3.46x |
| dgelsy | 64 | 66.78 µs | 229.35 µs | 3.43x |
| clalsd | 128 | 104.28 µs | 348.52 µs | 3.34x |
| dlasdt | 128 | 5 ns | 16 ns | 3.31x |
| dlapmt | 128 | 107 ns | 348 ns | 3.25x |
| zlalsd | 128 | 182.33 µs | 588.17 µs | 3.23x |
| zlagtm | 128 | 4 ns | 12 ns | 3.19x |
| slatmr | 128 | 49.01 µs | 152.81 µs | 3.12x |
| idamax | 128 | 33 ns | 101 ns | 3.11x |
| sgelq | 128 | 112.79 µs | 343.83 µs | 3.05x |
| zlapmt | 128 | 113 ns | 344 ns | 3.04x |
| dlapmr | 128 | 118 ns | 353 ns | 3.00x |
| cher2k | 200 | 2.00 ms | 6.01 ms | 3.00x |
| clapmt | 128 | 116 ns | 346 ns | 2.98x |
| sbdsvdmr3 | 128 | 1.10 ms | 3.26 ms | 2.96x |
| sggev3 | 64 | 383.80 µs | 1.13 ms | 2.95x |
| sgeev | 64 | 336.70 µs | 980.81 µs | 2.91x |
| slarrv | 128 | 730 ns | 2.12 µs | 2.90x |
| dgesvdmr3 | 128 | 2.65 ms | 7.68 ms | 2.90x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| claed7 | 128 | 202.08 µs | 18.05 µs | 0.09x |
| zla_gerfsx_extended | 128 | 36.79 ms | 5.18 ms | 0.14x |
| zla_porfsx_extended | 128 | 39.56 ms | 5.62 ms | 0.14x |
| zla_herfsx_extended | 128 | 36.88 ms | 5.55 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.70 ms | 5.57 ms | 0.15x |
| cla_porfsx_extended | 128 | 26.66 ms | 4.50 ms | 0.17x |
| dlartgp | 128 | 21 ns | 4 ns | 0.17x |
| cla_gerfsx_extended | 128 | 24.51 ms | 4.40 ms | 0.18x |
| dlaed7 | 128 | 6.68 µs | 1.22 µs | 0.18x |
| cla_syrfsx_extended | 128 | 24.09 ms | 4.40 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.14 ms | 4.54 ms | 0.19x |
| claic1 | 128 | 29 ns | 6 ns | 0.20x |
| zla_gbrfsx_extended | 128 | 5.02 ms | 1.01 ms | 0.20x |
| slaed7 | 128 | 5.19 µs | 1.07 µs | 0.21x |
| cla_gbrfsx_extended | 128 | 3.33 ms | 745.54 µs | 0.22x |
| cladiv | 128 | 19 ns | 5 ns | 0.26x |
| zladiv | 128 | 20 ns | 5 ns | 0.27x |
| dlapy3 | 128 | 11 ns | 3 ns | 0.28x |
| dlarzb | 128 | 2.74 ms | 963.50 µs | 0.35x |
| dlasdq | 128 | 9.91 ms | 3.67 ms | 0.37x |
| zlaswp | 128 | 69 ns | 26 ns | 0.37x |
| claev2 | 128 | 31 ns | 12 ns | 0.38x |
| dla_gerfsx_extended | 128 | 11.59 ms | 4.61 ms | 0.40x |
| sla_gerfsx_extended | 128 | 8.03 ms | 3.45 ms | 0.43x |
| claesy | 128 | 107 ns | 46 ns | 0.44x |

## Not compared

- **untimed** — under # ns (# / # ns): below timer resolution: 19 (claqr1, dcabs1, dlaic1, dlapy2, dlaqr1, dlarmm, dlartgs, dlasq5, ...)
