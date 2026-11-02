# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.17x**, median **1.16x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 22 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlaic1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, ...

| band | routines |
|---|---:|
| faster | 469 |
| within 5% | 335 |
| 1.05-2x | 1363 |
| 2-4x | 117 |
| 4-10x | 0 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.90x | 1.00x | 0.07x | 1.28x |
| BLAS level 2 | 78 | 1.04x | 1.00x | 0.55x | 2.46x |
| BLAS level 3 | 38 | 1.01x | 0.97x | 0.56x | 2.30x |
| LAPACK Hermitian (he) | 104 | 1.23x | 1.19x | 0.77x | 2.09x |
| LAPACK Hermitian band (hb) | 24 | 1.46x | 1.54x | 0.90x | 2.55x |
| LAPACK Hermitian packed (hp) | 30 | 1.26x | 1.25x | 0.88x | 1.88x |
| LAPACK Hessenberg (hs) | 8 | 1.01x | 1.03x | 0.53x | 2.04x |
| LAPACK RFP (hf) | 2 | 0.92x | 0.93x | 0.86x | 0.99x |
| LAPACK RFP (pf) | 12 | 1.17x | 1.17x | 0.90x | 1.65x |
| LAPACK RFP (sf) | 2 | 1.28x | 1.28x | 1.27x | 1.30x |
| LAPACK RFP (tf) | 16 | 1.02x | 1.00x | 0.71x | 1.37x |
| LAPACK SPD band (pb) | 36 | 1.23x | 1.20x | 0.81x | 2.17x |
| LAPACK SPD packed (pp) | 32 | 1.16x | 1.15x | 0.80x | 1.56x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.45x | 1.45x | 0.84x | 2.07x |
| LAPACK SPD/HPD (po) | 52 | 1.27x | 1.33x | 0.49x | 2.85x |
| LAPACK auxiliary | 730 | 1.08x | 1.11x | 0.07x | 3.71x |
| LAPACK bidiagonal (bd) | 14 | 1.37x | 1.27x | 0.90x | 2.18x |
| LAPACK general (ge) | 248 | 1.25x | 1.23x | 0.50x | 3.03x |
| LAPACK general band (gb) | 48 | 1.48x | 1.42x | 0.98x | 2.45x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.13x | 0.80x | 1.94x |
| LAPACK generalized (gg) | 64 | 1.44x | 1.34x | 0.87x | 2.99x |
| LAPACK generalized (pencil) (tg) | 28 | 1.25x | 1.27x | 0.83x | 2.44x |
| LAPACK orthogonal (or) | 74 | 1.20x | 1.13x | 0.61x | 3.62x |
| LAPACK orthogonal packed (op) | 4 | 1.21x | 1.20x | 0.94x | 1.65x |
| LAPACK other | 53 | 1.12x | 1.08x | 0.64x | 2.35x |
| LAPACK symmetric (sy) | 184 | 1.24x | 1.23x | 0.44x | 2.35x |
| LAPACK symmetric band (sb) | 24 | 1.93x | 2.07x | 1.20x | 2.65x |
| LAPACK symmetric packed (sp) | 45 | 1.44x | 1.44x | 0.81x | 2.13x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.18x | 1.16x | 0.86x | 1.67x |
| LAPACK triangular (tr) | 56 | 1.16x | 1.14x | 0.66x | 1.90x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.18x | 0.75x | 1.49x |
| LAPACK triangular packed (tp) | 52 | 1.07x | 1.07x | 0.43x | 1.81x |
| LAPACK unitary (un) | 74 | 1.05x | 1.00x | 0.67x | 2.34x |
| LAPACK unitary packed (up) | 4 | 1.16x | 1.19x | 0.88x | 1.43x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| clapmr | 128 | 96 ns | 357 ns | 3.71x |
| slapmt | 128 | 96 ns | 353 ns | 3.68x |
| zlaqz2 | 128 | 33.81 µs | 123.30 µs | 3.65x |
| dlaqz3 | 128 | 23.95 µs | 87.05 µs | 3.63x |
| sorcsd2by1 | 128 | 34 ns | 124 ns | 3.62x |
| dlasdt | 128 | 5 ns | 17 ns | 3.62x |
| slasdt | 128 | 4 ns | 14 ns | 3.44x |
| claqz2 | 128 | 22.47 µs | 73.86 µs | 3.29x |
| zlagtm | 128 | 6 ns | 19 ns | 3.28x |
| dlapmr | 128 | 110 ns | 344 ns | 3.13x |
| slarrv | 128 | 694 ns | 2.13 µs | 3.08x |
| dlapmt | 128 | 117 ns | 359 ns | 3.08x |
| dlagtm | 128 | 4 ns | 11 ns | 3.05x |
| clagtm | 128 | 4 ns | 12 ns | 3.05x |
| zlapmr | 128 | 116 ns | 354 ns | 3.04x |
| sgelq | 128 | 111.94 µs | 339.71 µs | 3.03x |
| slapmr | 128 | 114 ns | 345 ns | 3.02x |
| sggsvd3 | 64 | 575.04 µs | 1.72 ms | 2.99x |
| clapmt | 128 | 118 ns | 350 ns | 2.96x |
| zlapmt | 128 | 121 ns | 356 ns | 2.95x |
| dgelq | 128 | 189.16 µs | 546.84 µs | 2.89x |
| dposvxx | 128 | 119.54 µs | 341.27 µs | 2.85x |
| zlaqp3rk | 128 | 15 ns | 42 ns | 2.75x |
| sorcsd | 128 | 91.37 µs | 248.64 µs | 2.72x |
| clarrv | 128 | 780 ns | 2.11 µs | 2.70x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slarmm | 128 | 8 ns | 1 ns | 0.07x |
| dlarmm | 128 | 8 ns | 1 ns | 0.07x |
| scabs1 | 100000 | 3 ns | 0 ns | 0.07x |
| claed7 | 128 | 204.80 µs | 18.70 µs | 0.09x |
| dlartgp | 128 | 21 ns | 2 ns | 0.11x |
| slapy2 | 128 | 13 ns | 2 ns | 0.13x |
| slartgp | 128 | 17 ns | 2 ns | 0.13x |
| zla_porfsx_extended | 128 | 39.59 ms | 5.72 ms | 0.14x |
| zla_herfsx_extended | 128 | 36.83 ms | 5.63 ms | 0.15x |
| zla_gerfsx_extended | 128 | 37.01 ms | 5.69 ms | 0.15x |
| cla_porfsx_extended | 128 | 27.01 ms | 4.18 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.92 ms | 5.74 ms | 0.16x |
| cla_gerfsx_extended | 128 | 24.62 ms | 4.00 ms | 0.16x |
| dlapy2 | 128 | 13 ns | 2 ns | 0.17x |
| cla_syrfsx_extended | 128 | 24.36 ms | 4.11 ms | 0.17x |
| slartgs | 128 | 15 ns | 3 ns | 0.17x |
| dlartgs | 128 | 15 ns | 2 ns | 0.17x |
| cla_herfsx_extended | 128 | 24.33 ms | 4.20 ms | 0.17x |
| dlaed7 | 128 | 6.47 µs | 1.20 µs | 0.19x |
| claic1 | 128 | 30 ns | 6 ns | 0.19x |
| zla_gbrfsx_extended | 128 | 5.07 ms | 1.01 ms | 0.20x |
| slaed7 | 128 | 5.26 µs | 1.08 µs | 0.21x |
| cla_gbrfsx_extended | 128 | 3.34 ms | 693.96 µs | 0.21x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.22x |
| slapy3 | 128 | 12 ns | 3 ns | 0.25x |

## Not compared

