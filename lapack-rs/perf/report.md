# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.19x**, median **1.19x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 22 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlaic1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, ...

| band | routines |
|---|---:|
| faster | 459 |
| within 5% | 324 |
| 1.05-2x | 1371 |
| 2-4x | 129 |
| 4-10x | 1 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.91x | 0.99x | 0.15x | 1.29x |
| BLAS level 2 | 78 | 1.04x | 0.99x | 0.57x | 2.38x |
| BLAS level 3 | 38 | 1.02x | 0.96x | 0.56x | 2.91x |
| LAPACK Hermitian (he) | 104 | 1.25x | 1.19x | 0.79x | 2.08x |
| LAPACK Hermitian band (hb) | 24 | 1.47x | 1.53x | 0.90x | 2.57x |
| LAPACK Hermitian packed (hp) | 30 | 1.34x | 1.25x | 0.95x | 2.35x |
| LAPACK Hessenberg (hs) | 8 | 1.12x | 1.19x | 0.51x | 2.16x |
| LAPACK RFP (hf) | 2 | 1.04x | 1.05x | 0.93x | 1.17x |
| LAPACK RFP (pf) | 12 | 1.21x | 1.25x | 0.89x | 1.57x |
| LAPACK RFP (sf) | 2 | 1.30x | 1.30x | 1.29x | 1.31x |
| LAPACK RFP (tf) | 16 | 1.00x | 0.96x | 0.70x | 1.35x |
| LAPACK SPD band (pb) | 36 | 1.27x | 1.23x | 0.83x | 2.15x |
| LAPACK SPD packed (pp) | 32 | 1.16x | 1.14x | 0.80x | 1.57x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.46x | 1.46x | 0.85x | 2.03x |
| LAPACK SPD/HPD (po) | 52 | 1.26x | 1.28x | 0.50x | 2.87x |
| LAPACK auxiliary | 730 | 1.09x | 1.13x | 0.06x | 4.89x |
| LAPACK bidiagonal (bd) | 14 | 1.35x | 1.23x | 0.89x | 2.22x |
| LAPACK general (ge) | 248 | 1.28x | 1.25x | 0.52x | 3.02x |
| LAPACK general band (gb) | 48 | 1.50x | 1.48x | 1.04x | 2.65x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.13x | 0.80x | 1.90x |
| LAPACK generalized (gg) | 64 | 1.48x | 1.37x | 0.88x | 3.04x |
| LAPACK generalized (pencil) (tg) | 28 | 1.34x | 1.28x | 0.83x | 3.37x |
| LAPACK orthogonal (or) | 74 | 1.33x | 1.25x | 0.68x | 3.53x |
| LAPACK orthogonal packed (op) | 4 | 1.41x | 1.44x | 1.10x | 1.80x |
| LAPACK other | 53 | 1.11x | 1.09x | 0.66x | 2.47x |
| LAPACK symmetric (sy) | 184 | 1.25x | 1.26x | 0.49x | 2.24x |
| LAPACK symmetric band (sb) | 24 | 1.92x | 2.11x | 1.18x | 2.83x |
| LAPACK symmetric packed (sp) | 45 | 1.44x | 1.43x | 0.83x | 2.21x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.18x | 1.16x | 0.86x | 1.64x |
| LAPACK triangular (tr) | 56 | 1.20x | 1.17x | 0.63x | 2.54x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.20x | 0.75x | 1.43x |
| LAPACK triangular packed (tp) | 52 | 1.08x | 1.07x | 0.43x | 2.01x |
| LAPACK unitary (un) | 74 | 1.02x | 1.00x | 0.68x | 2.30x |
| LAPACK unitary packed (up) | 4 | 1.13x | 1.17x | 0.89x | 1.36x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zlagtm | 128 | 11 ns | 56 ns | 4.89x |
| slapmt | 128 | 84 ns | 333 ns | 3.94x |
| clapmr | 128 | 99 ns | 359 ns | 3.62x |
| slasdt | 128 | 4 ns | 15 ns | 3.59x |
| dlaqz3 | 128 | 23.16 µs | 82.93 µs | 3.58x |
| slapmr | 128 | 96 ns | 340 ns | 3.55x |
| sorcsd2by1 | 128 | 35 ns | 124 ns | 3.53x |
| zlaqz2 | 128 | 33.03 µs | 116.34 µs | 3.52x |
| dlasdt | 128 | 5 ns | 16 ns | 3.49x |
| stgevc | 64 | 35.33 µs | 118.97 µs | 3.37x |
| dtgevc | 64 | 36.20 µs | 118.78 µs | 3.28x |
| dlapmt | 128 | 114 ns | 360 ns | 3.16x |
| sggsvd3 | 64 | 576.53 µs | 1.75 ms | 3.04x |
| dlapmr | 128 | 115 ns | 347 ns | 3.03x |
| dlagtm | 128 | 4 ns | 11 ns | 3.03x |
| sgelq | 128 | 111.63 µs | 336.99 µs | 3.02x |
| slarrv | 128 | 727 ns | 2.15 µs | 2.96x |
| sggev3 | 64 | 387.89 µs | 1.14 ms | 2.94x |
| claqz2 | 128 | 22.58 µs | 66.46 µs | 2.94x |
| dgelq | 128 | 188.70 µs | 553.19 µs | 2.93x |
| cher2k | 200 | 2.07 ms | 6.04 ms | 2.91x |
| clapmt | 128 | 119 ns | 343 ns | 2.89x |
| dposvxx | 128 | 116.69 µs | 334.83 µs | 2.87x |
| sgeev | 64 | 337.57 µs | 957.05 µs | 2.84x |
| ssb2st_kernels | 128 | 769 ns | 2.18 µs | 2.83x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| dlarmm | 128 | 8 ns | 0 ns | 0.06x |
| slarmm | 128 | 8 ns | 1 ns | 0.07x |
| claed7 | 128 | 203.46 µs | 18.47 µs | 0.09x |
| dlartgp | 128 | 20 ns | 2 ns | 0.11x |
| slartgp | 128 | 17 ns | 2 ns | 0.13x |
| slapy2 | 128 | 11 ns | 2 ns | 0.13x |
| zla_gerfsx_extended | 128 | 49.68 ms | 7.61 ms | 0.15x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.15x |
| dlartgs | 128 | 16 ns | 2 ns | 0.15x |
| slartgs | 128 | 16 ns | 2 ns | 0.16x |
| zla_syrfsx_extended | 128 | 47.82 ms | 7.93 ms | 0.17x |
| cla_porfsx_extended | 128 | 26.74 ms | 4.56 ms | 0.17x |
| claic1 | 128 | 30 ns | 5 ns | 0.18x |
| cla_gerfsx_extended | 128 | 24.62 ms | 4.40 ms | 0.18x |
| zla_herfsx_extended | 128 | 48.12 ms | 8.59 ms | 0.18x |
| zla_porfsx_extended | 128 | 51.03 ms | 9.13 ms | 0.18x |
| cla_syrfsx_extended | 128 | 24.42 ms | 4.41 ms | 0.18x |
| dlaed7 | 128 | 6.68 µs | 1.23 µs | 0.18x |
| dlapy2 | 128 | 11 ns | 2 ns | 0.19x |
| cla_herfsx_extended | 128 | 24.40 ms | 4.57 ms | 0.19x |
| slapy3 | 128 | 12 ns | 2 ns | 0.19x |
| zladiv | 128 | 36 ns | 8 ns | 0.21x |
| slaed7 | 128 | 5.27 µs | 1.11 µs | 0.21x |
| cla_gbrfsx_extended | 128 | 3.33 ms | 739.66 µs | 0.22x |
| zlacgv | 128 | 109 ns | 24 ns | 0.22x |

## Not compared

