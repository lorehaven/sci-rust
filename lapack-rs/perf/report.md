# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.15x**, median **1.15x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 21 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlaic1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, ...

| band | routines |
|---|---:|
| faster | 487 |
| within 5% | 355 |
| 1.05-2x | 1353 |
| 2-4x | 89 |
| 4-10x | 0 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.91x | 0.99x | 0.15x | 1.28x |
| BLAS level 2 | 78 | 1.04x | 1.00x | 0.62x | 2.21x |
| BLAS level 3 | 38 | 1.00x | 0.96x | 0.58x | 2.29x |
| LAPACK Hermitian (he) | 104 | 1.22x | 1.17x | 0.77x | 2.04x |
| LAPACK Hermitian band (hb) | 24 | 1.48x | 1.52x | 0.90x | 2.53x |
| LAPACK Hermitian packed (hp) | 30 | 1.26x | 1.20x | 0.89x | 1.88x |
| LAPACK Hessenberg (hs) | 8 | 0.86x | 0.92x | 0.57x | 1.23x |
| LAPACK RFP (hf) | 2 | 0.94x | 0.94x | 0.87x | 1.00x |
| LAPACK RFP (pf) | 12 | 1.16x | 1.20x | 0.90x | 1.41x |
| LAPACK RFP (sf) | 2 | 1.17x | 1.17x | 1.05x | 1.30x |
| LAPACK RFP (tf) | 16 | 1.03x | 1.05x | 0.72x | 1.38x |
| LAPACK SPD band (pb) | 36 | 1.23x | 1.24x | 0.84x | 1.79x |
| LAPACK SPD packed (pp) | 32 | 1.15x | 1.14x | 0.79x | 1.57x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.46x | 1.46x | 0.85x | 2.03x |
| LAPACK SPD/HPD (po) | 52 | 1.25x | 1.33x | 0.51x | 2.94x |
| LAPACK auxiliary | 730 | 1.06x | 1.11x | 0.07x | 3.79x |
| LAPACK bidiagonal (bd) | 14 | 1.31x | 1.20x | 0.89x | 2.16x |
| LAPACK general (ge) | 248 | 1.20x | 1.20x | 0.51x | 2.90x |
| LAPACK general band (gb) | 48 | 1.48x | 1.46x | 0.99x | 2.74x |
| LAPACK general tridiagonal (gt) | 28 | 1.15x | 1.13x | 0.82x | 1.96x |
| LAPACK generalized (gg) | 64 | 1.42x | 1.33x | 0.86x | 2.98x |
| LAPACK generalized (pencil) (tg) | 28 | 1.26x | 1.27x | 0.78x | 2.46x |
| LAPACK orthogonal (or) | 74 | 1.18x | 1.09x | 0.61x | 3.44x |
| LAPACK orthogonal packed (op) | 4 | 1.20x | 1.20x | 0.94x | 1.60x |
| LAPACK other | 53 | 1.10x | 1.07x | 0.65x | 2.05x |
| LAPACK symmetric (sy) | 184 | 1.23x | 1.21x | 0.44x | 2.34x |
| LAPACK symmetric band (sb) | 24 | 1.94x | 2.05x | 1.22x | 2.99x |
| LAPACK symmetric packed (sp) | 45 | 1.41x | 1.37x | 0.81x | 2.11x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.17x | 1.14x | 0.87x | 1.67x |
| LAPACK triangular (tr) | 56 | 1.15x | 1.17x | 0.66x | 1.79x |
| LAPACK triangular band (tb) | 12 | 1.16x | 1.19x | 0.74x | 1.40x |
| LAPACK triangular packed (tp) | 52 | 1.07x | 1.06x | 0.42x | 1.89x |
| LAPACK unitary (un) | 74 | 1.01x | 0.97x | 0.67x | 2.99x |
| LAPACK unitary packed (up) | 4 | 1.13x | 1.16x | 0.89x | 1.36x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slapmt | 128 | 90 ns | 343 ns | 3.79x |
| slasdt | 128 | 4 ns | 16 ns | 3.71x |
| clapmr | 128 | 98 ns | 352 ns | 3.59x |
| dlasdt | 128 | 5 ns | 16 ns | 3.49x |
| slapmr | 128 | 100 ns | 346 ns | 3.46x |
| sorcsd2by1 | 128 | 35 ns | 121 ns | 3.44x |
| slarrv | 128 | 717 ns | 2.19 µs | 3.06x |
| zlapmr | 128 | 119 ns | 359 ns | 3.03x |
| zuncsd2by1 | 128 | 110 ns | 330 ns | 2.99x |
| dlapmt | 128 | 115 ns | 344 ns | 2.99x |
| ssb2st_kernels | 128 | 734 ns | 2.19 µs | 2.99x |
| sggsvd3 | 64 | 572.51 µs | 1.71 ms | 2.98x |
| dlapmr | 128 | 116 ns | 343 ns | 2.97x |
| dposvxx | 128 | 117.60 µs | 345.18 µs | 2.94x |
| sgelq | 128 | 112.77 µs | 326.98 µs | 2.90x |
| dgelq | 128 | 187.23 µs | 531.75 µs | 2.84x |
| zlagtm | 128 | 4 ns | 12 ns | 2.81x |
| clapmt | 128 | 125 ns | 349 ns | 2.79x |
| sgbbrd | 64 | 108.94 µs | 298.15 µs | 2.74x |
| dlagtm | 128 | 4 ns | 10 ns | 2.73x |
| clagtm | 128 | 4 ns | 10 ns | 2.70x |
| clarrv | 128 | 781 ns | 2.10 µs | 2.69x |
| zlapmt | 128 | 136 ns | 360 ns | 2.64x |
| dsb2st_kernels | 128 | 1.41 µs | 3.69 µs | 2.62x |
| ssbgv | 64 | 125.87 µs | 323.57 µs | 2.57x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| dlarmm | 128 | 8 ns | 0 ns | 0.07x |
| slarmm | 128 | 8 ns | 1 ns | 0.07x |
| claed7 | 128 | 203.51 µs | 18.45 µs | 0.09x |
| dlartgp | 128 | 22 ns | 2 ns | 0.11x |
| slapy2 | 128 | 13 ns | 2 ns | 0.12x |
| zla_gerfsx_extended | 128 | 36.80 ms | 5.17 ms | 0.14x |
| zla_porfsx_extended | 128 | 39.99 ms | 5.67 ms | 0.14x |
| zla_herfsx_extended | 128 | 37.25 ms | 5.62 ms | 0.15x |
| zla_syrfsx_extended | 128 | 37.20 ms | 5.62 ms | 0.15x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.15x |
| dlapy2 | 128 | 14 ns | 2 ns | 0.16x |
| slartgs | 128 | 16 ns | 3 ns | 0.17x |
| dlartgs | 128 | 15 ns | 2 ns | 0.17x |
| cla_porfsx_extended | 128 | 26.86 ms | 4.53 ms | 0.17x |
| cla_gerfsx_extended | 128 | 24.70 ms | 4.39 ms | 0.18x |
| dlaed7 | 128 | 6.67 µs | 1.20 µs | 0.18x |
| cla_syrfsx_extended | 128 | 24.41 ms | 4.41 ms | 0.18x |
| claic1 | 128 | 30 ns | 6 ns | 0.19x |
| cla_herfsx_extended | 128 | 24.36 ms | 4.55 ms | 0.19x |
| slapy3 | 128 | 12 ns | 2 ns | 0.19x |
| slaed7 | 128 | 5.31 µs | 1.06 µs | 0.20x |
| zla_gbrfsx_extended | 128 | 5.08 ms | 1.03 ms | 0.20x |
| scabs1 | 100000 | 1 ns | 0 ns | 0.22x |
| cla_gbrfsx_extended | 128 | 3.34 ms | 751.71 µs | 0.23x |
| cladiv | 128 | 22 ns | 5 ns | 0.25x |

## Not compared

