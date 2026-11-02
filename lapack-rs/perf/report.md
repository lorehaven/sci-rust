# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.16x**, median **1.16x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 21 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlaic1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, ...

| band | routines |
|---|---:|
| faster | 481 |
| within 5% | 325 |
| 1.05-2x | 1384 |
| 2-4x | 94 |
| 4-10x | 0 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.91x | 1.00x | 0.15x | 1.25x |
| BLAS level 2 | 78 | 1.05x | 1.01x | 0.60x | 2.48x |
| BLAS level 3 | 38 | 1.01x | 0.97x | 0.55x | 2.14x |
| LAPACK Hermitian (he) | 104 | 1.22x | 1.14x | 0.76x | 2.00x |
| LAPACK Hermitian band (hb) | 24 | 1.52x | 1.57x | 0.92x | 2.50x |
| LAPACK Hermitian packed (hp) | 30 | 1.25x | 1.20x | 0.88x | 1.88x |
| LAPACK Hessenberg (hs) | 8 | 0.85x | 0.94x | 0.52x | 1.29x |
| LAPACK RFP (hf) | 2 | 0.95x | 0.96x | 0.89x | 1.03x |
| LAPACK RFP (pf) | 12 | 1.17x | 1.16x | 0.85x | 1.54x |
| LAPACK RFP (sf) | 2 | 1.18x | 1.18x | 1.17x | 1.19x |
| LAPACK RFP (tf) | 16 | 1.04x | 1.02x | 0.73x | 1.42x |
| LAPACK SPD band (pb) | 36 | 1.23x | 1.21x | 0.83x | 2.01x |
| LAPACK SPD packed (pp) | 32 | 1.17x | 1.14x | 0.82x | 1.59x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.46x | 1.47x | 0.86x | 2.06x |
| LAPACK SPD/HPD (po) | 52 | 1.25x | 1.27x | 0.49x | 2.82x |
| LAPACK auxiliary | 730 | 1.06x | 1.10x | 0.06x | 3.73x |
| LAPACK bidiagonal (bd) | 14 | 1.36x | 1.28x | 0.89x | 2.10x |
| LAPACK general (ge) | 248 | 1.20x | 1.21x | 0.50x | 2.24x |
| LAPACK general band (gb) | 48 | 1.46x | 1.45x | 0.98x | 2.73x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.12x | 0.82x | 1.95x |
| LAPACK generalized (gg) | 64 | 1.44x | 1.34x | 0.87x | 2.53x |
| LAPACK generalized (pencil) (tg) | 28 | 1.25x | 1.28x | 0.80x | 2.29x |
| LAPACK orthogonal (or) | 74 | 1.29x | 1.21x | 0.68x | 3.60x |
| LAPACK orthogonal packed (op) | 4 | 1.42x | 1.44x | 1.12x | 1.78x |
| LAPACK other | 53 | 1.11x | 1.09x | 0.68x | 1.99x |
| LAPACK symmetric (sy) | 184 | 1.23x | 1.26x | 0.45x | 2.33x |
| LAPACK symmetric band (sb) | 24 | 1.94x | 2.12x | 1.26x | 2.62x |
| LAPACK symmetric packed (sp) | 45 | 1.42x | 1.39x | 0.84x | 2.17x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.16x | 1.15x | 0.84x | 1.69x |
| LAPACK triangular (tr) | 56 | 1.14x | 1.16x | 0.66x | 1.80x |
| LAPACK triangular band (tb) | 12 | 1.16x | 1.19x | 0.74x | 1.43x |
| LAPACK triangular packed (tp) | 52 | 1.06x | 1.07x | 0.43x | 1.82x |
| LAPACK unitary (un) | 74 | 1.01x | 0.96x | 0.65x | 2.39x |
| LAPACK unitary packed (up) | 4 | 1.12x | 1.16x | 0.88x | 1.34x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| clapmr | 128 | 94 ns | 351 ns | 3.73x |
| slasdt | 128 | 4 ns | 15 ns | 3.67x |
| sorcsd2by1 | 128 | 35 ns | 125 ns | 3.60x |
| slapmt | 128 | 96 ns | 336 ns | 3.52x |
| dlasdt | 128 | 5 ns | 16 ns | 3.51x |
| dlapmr | 128 | 110 ns | 352 ns | 3.18x |
| dlapmt | 128 | 118 ns | 371 ns | 3.15x |
| slapmr | 128 | 110 ns | 346 ns | 3.13x |
| zlapmr | 128 | 116 ns | 352 ns | 3.04x |
| clapmt | 128 | 117 ns | 349 ns | 2.99x |
| dlagtm | 128 | 4 ns | 10 ns | 2.94x |
| zlapmt | 128 | 120 ns | 349 ns | 2.92x |
| zlagtm | 128 | 5 ns | 14 ns | 2.91x |
| slarrv | 128 | 707 ns | 2.04 µs | 2.89x |
| clagtm | 128 | 4 ns | 10 ns | 2.83x |
| dposvxx | 128 | 117.93 µs | 333.13 µs | 2.82x |
| sgbbrd | 64 | 108.20 µs | 294.93 µs | 2.73x |
| dsb2st_kernels | 128 | 1.42 µs | 3.71 µs | 2.62x |
| sorcsd | 128 | 90.55 µs | 233.99 µs | 2.58x |
| clarrv | 128 | 812 ns | 2.06 µs | 2.53x |
| sggsvd3 | 64 | 570.35 µs | 1.44 ms | 2.53x |
| dggsvd3 | 64 | 755.73 µs | 1.91 ms | 2.52x |
| sggev3 | 64 | 385.98 µs | 969.79 µs | 2.51x |
| zhbev_2stage | 128 | 510.17 µs | 1.28 ms | 2.50x |
| zhbevx_2stage | 128 | 508.25 µs | 1.27 ms | 2.50x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slarmm | 128 | 8 ns | 0 ns | 0.06x |
| dlarmm | 128 | 8 ns | 0 ns | 0.06x |
| claed7 | 128 | 203.94 µs | 18.47 µs | 0.09x |
| dlartgp | 128 | 21 ns | 2 ns | 0.12x |
| slapy2 | 128 | 13 ns | 2 ns | 0.13x |
| slartgp | 128 | 17 ns | 2 ns | 0.13x |
| zla_porfsx_extended | 128 | 39.73 ms | 5.68 ms | 0.14x |
| zla_gerfsx_extended | 128 | 36.74 ms | 5.35 ms | 0.15x |
| zla_herfsx_extended | 128 | 37.06 ms | 5.59 ms | 0.15x |
| scabs1 | 100000 | 1 ns | 0 ns | 0.15x |
| zla_syrfsx_extended | 128 | 37.10 ms | 5.77 ms | 0.16x |
| dlapy2 | 128 | 14 ns | 2 ns | 0.16x |
| cla_porfsx_extended | 128 | 26.67 ms | 4.50 ms | 0.17x |
| dlartgs | 128 | 16 ns | 3 ns | 0.17x |
| cla_gerfsx_extended | 128 | 24.57 ms | 4.38 ms | 0.18x |
| dlaed7 | 128 | 6.78 µs | 1.23 µs | 0.18x |
| cla_syrfsx_extended | 128 | 24.25 ms | 4.42 ms | 0.18x |
| claic1 | 128 | 28 ns | 5 ns | 0.19x |
| cla_herfsx_extended | 128 | 24.24 ms | 4.54 ms | 0.19x |
| slapy3 | 128 | 12 ns | 2 ns | 0.20x |
| slaed7 | 128 | 5.29 µs | 1.05 µs | 0.20x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.20x |
| zla_gbrfsx_extended | 128 | 5.08 ms | 1.03 ms | 0.20x |
| cla_gbrfsx_extended | 128 | 3.32 ms | 746.32 µs | 0.22x |
| zladiv | 128 | 20 ns | 5 ns | 0.26x |

## Not compared

