# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.17x**, median **1.18x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 23 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlaic1, dlapy2, dlapy3, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, ...

| band | routines |
|---|---:|
| faster | 459 |
| within 5% | 343 |
| 1.05-2x | 1374 |
| 2-4x | 107 |
| 4-10x | 1 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.90x | 1.00x | 0.08x | 1.28x |
| BLAS level 2 | 78 | 1.05x | 1.00x | 0.57x | 2.54x |
| BLAS level 3 | 38 | 1.01x | 0.99x | 0.56x | 2.08x |
| LAPACK Hermitian (he) | 104 | 1.22x | 1.16x | 0.76x | 2.04x |
| LAPACK Hermitian band (hb) | 24 | 1.48x | 1.56x | 0.91x | 2.59x |
| LAPACK Hermitian packed (hp) | 30 | 1.26x | 1.20x | 0.85x | 1.91x |
| LAPACK Hessenberg (hs) | 8 | 1.00x | 1.02x | 0.51x | 2.03x |
| LAPACK RFP (hf) | 2 | 0.96x | 0.96x | 0.90x | 1.02x |
| LAPACK RFP (pf) | 12 | 1.20x | 1.22x | 0.88x | 1.52x |
| LAPACK RFP (sf) | 2 | 1.17x | 1.17x | 1.16x | 1.18x |
| LAPACK RFP (tf) | 16 | 1.03x | 1.04x | 0.72x | 1.40x |
| LAPACK SPD band (pb) | 36 | 1.24x | 1.21x | 0.84x | 1.90x |
| LAPACK SPD packed (pp) | 32 | 1.13x | 1.10x | 0.77x | 1.54x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.45x | 1.45x | 0.86x | 2.05x |
| LAPACK SPD/HPD (po) | 52 | 1.26x | 1.28x | 0.51x | 2.79x |
| LAPACK auxiliary | 730 | 1.07x | 1.11x | 0.07x | 5.01x |
| LAPACK bidiagonal (bd) | 14 | 1.39x | 1.31x | 0.89x | 2.06x |
| LAPACK general (ge) | 248 | 1.26x | 1.26x | 0.50x | 2.87x |
| LAPACK general band (gb) | 48 | 1.48x | 1.46x | 0.99x | 2.44x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.12x | 0.81x | 1.88x |
| LAPACK generalized (gg) | 64 | 1.45x | 1.33x | 0.88x | 3.00x |
| LAPACK generalized (pencil) (tg) | 28 | 1.23x | 1.26x | 0.78x | 2.29x |
| LAPACK orthogonal (or) | 74 | 1.32x | 1.23x | 0.68x | 3.57x |
| LAPACK orthogonal packed (op) | 4 | 1.42x | 1.46x | 1.11x | 1.77x |
| LAPACK other | 53 | 1.12x | 1.07x | 0.66x | 2.45x |
| LAPACK symmetric (sy) | 184 | 1.23x | 1.24x | 0.44x | 2.21x |
| LAPACK symmetric band (sb) | 24 | 1.91x | 2.06x | 1.20x | 2.59x |
| LAPACK symmetric packed (sp) | 45 | 1.42x | 1.41x | 0.81x | 2.15x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.18x | 1.16x | 0.88x | 1.69x |
| LAPACK triangular (tr) | 56 | 1.14x | 1.14x | 0.62x | 2.08x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.19x | 0.74x | 1.41x |
| LAPACK triangular packed (tp) | 52 | 1.08x | 1.06x | 0.45x | 1.89x |
| LAPACK unitary (un) | 74 | 1.04x | 1.00x | 0.67x | 3.59x |
| LAPACK unitary packed (up) | 4 | 1.14x | 1.20x | 0.88x | 1.36x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zlaqz2 | 128 | 32.81 µs | 164.40 µs | 5.01x |
| slapmt | 128 | 87 ns | 338 ns | 3.89x |
| slapmr | 128 | 93 ns | 340 ns | 3.66x |
| cuncsd2by1 | 128 | 67 ns | 241 ns | 3.59x |
| sorcsd2by1 | 128 | 34 ns | 123 ns | 3.57x |
| dlasdt | 128 | 5 ns | 16 ns | 3.51x |
| claqz2 | 128 | 22.01 µs | 75.39 µs | 3.42x |
| dlaqz3 | 128 | 23.77 µs | 79.58 µs | 3.35x |
| slasdt | 128 | 4 ns | 14 ns | 3.33x |
| zlagtm | 128 | 4 ns | 12 ns | 3.22x |
| dlapmt | 128 | 112 ns | 353 ns | 3.14x |
| dlagtm | 128 | 4 ns | 11 ns | 3.06x |
| slarrv | 128 | 711 ns | 2.14 µs | 3.01x |
| sggsvd3 | 64 | 572.18 µs | 1.72 ms | 3.00x |
| clapmt | 128 | 119 ns | 353 ns | 2.97x |
| clapmr | 128 | 119 ns | 350 ns | 2.93x |
| dlapmr | 128 | 121 ns | 354 ns | 2.93x |
| sgelq | 128 | 113.02 µs | 324.82 µs | 2.87x |
| zlapmr | 128 | 123 ns | 351 ns | 2.85x |
| dgelq | 128 | 187.93 µs | 532.26 µs | 2.83x |
| dorcsd2by1 | 128 | 76 ns | 211 ns | 2.80x |
| dposvxx | 128 | 117.43 µs | 327.23 µs | 2.79x |
| clagtm | 128 | 4 ns | 10 ns | 2.74x |
| zlapmt | 128 | 129 ns | 349 ns | 2.70x |
| clarrv | 128 | 771 ns | 2.08 µs | 2.70x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| dlarmm | 128 | 8 ns | 1 ns | 0.07x |
| slarmm | 128 | 8 ns | 1 ns | 0.07x |
| dcabs1 | 100000 | 3 ns | 0 ns | 0.08x |
| claed7 | 128 | 203.40 µs | 18.34 µs | 0.09x |
| dlartgp | 128 | 21 ns | 2 ns | 0.11x |
| slapy2 | 128 | 13 ns | 2 ns | 0.11x |
| slartgp | 128 | 18 ns | 2 ns | 0.13x |
| zla_gerfsx_extended | 128 | 36.92 ms | 5.21 ms | 0.14x |
| zla_porfsx_extended | 128 | 39.51 ms | 5.76 ms | 0.15x |
| zla_syrfsx_extended | 128 | 37.07 ms | 5.60 ms | 0.15x |
| zla_herfsx_extended | 128 | 36.73 ms | 5.57 ms | 0.15x |
| scabs1 | 100000 | 1 ns | 0 ns | 0.15x |
| dlartgs | 128 | 15 ns | 2 ns | 0.16x |
| slartgs | 128 | 16 ns | 3 ns | 0.17x |
| cla_porfsx_extended | 128 | 26.84 ms | 4.54 ms | 0.17x |
| cla_gerfsx_extended | 128 | 24.36 ms | 4.37 ms | 0.18x |
| claic1 | 128 | 29 ns | 5 ns | 0.18x |
| dlaed7 | 128 | 6.56 µs | 1.19 µs | 0.18x |
| cla_syrfsx_extended | 128 | 24.25 ms | 4.41 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.14 ms | 4.57 ms | 0.19x |
| dlapy2 | 128 | 11 ns | 2 ns | 0.19x |
| slapy3 | 128 | 12 ns | 2 ns | 0.20x |
| zla_gbrfsx_extended | 128 | 5.05 ms | 1.02 ms | 0.20x |
| slaed7 | 128 | 5.29 µs | 1.09 µs | 0.21x |
| cla_gbrfsx_extended | 128 | 3.31 ms | 746.57 µs | 0.23x |

## Not compared

