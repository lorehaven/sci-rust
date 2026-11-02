# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.13x**, median **1.14x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 17 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, scabs1, ...

| band | routines |
|---|---:|
| faster | 503 |
| within 5% | 357 |
| 1.05-2x | 1368 |
| 2-4x | 54 |
| 4-10x | 2 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.90x | 1.00x | 0.11x | 1.28x |
| BLAS level 2 | 78 | 1.04x | 0.99x | 0.58x | 2.44x |
| BLAS level 3 | 38 | 0.96x | 0.91x | 0.56x | 1.73x |
| LAPACK Hermitian (he) | 104 | 1.13x | 1.13x | 0.77x | 1.87x |
| LAPACK Hermitian band (hb) | 24 | 1.16x | 1.04x | 0.88x | 1.92x |
| LAPACK Hermitian packed (hp) | 30 | 1.21x | 1.16x | 0.89x | 1.87x |
| LAPACK Hessenberg (hs) | 8 | 0.86x | 0.94x | 0.52x | 1.29x |
| LAPACK RFP (hf) | 2 | 0.95x | 0.95x | 0.91x | 1.00x |
| LAPACK RFP (pf) | 12 | 1.16x | 1.17x | 0.96x | 1.39x |
| LAPACK RFP (sf) | 2 | 1.24x | 1.24x | 1.16x | 1.33x |
| LAPACK RFP (tf) | 16 | 1.05x | 1.03x | 0.73x | 1.38x |
| LAPACK SPD band (pb) | 36 | 1.24x | 1.20x | 0.85x | 1.95x |
| LAPACK SPD packed (pp) | 32 | 1.14x | 1.14x | 0.80x | 1.55x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.45x | 1.46x | 0.85x | 2.03x |
| LAPACK SPD/HPD (po) | 52 | 1.20x | 1.21x | 0.50x | 1.78x |
| LAPACK auxiliary | 730 | 1.06x | 1.11x | 0.06x | 4.34x |
| LAPACK bidiagonal (bd) | 14 | 1.32x | 1.25x | 0.89x | 2.05x |
| LAPACK general (ge) | 248 | 1.16x | 1.18x | 0.49x | 2.22x |
| LAPACK general band (gb) | 48 | 1.42x | 1.42x | 0.92x | 2.30x |
| LAPACK general tridiagonal (gt) | 28 | 1.15x | 1.13x | 0.81x | 1.97x |
| LAPACK generalized (gg) | 64 | 1.39x | 1.33x | 0.72x | 2.76x |
| LAPACK generalized (pencil) (tg) | 28 | 1.23x | 1.20x | 0.73x | 2.35x |
| LAPACK orthogonal (or) | 74 | 1.18x | 1.11x | 0.62x | 3.68x |
| LAPACK orthogonal packed (op) | 4 | 1.20x | 1.20x | 0.97x | 1.53x |
| LAPACK other | 53 | 1.10x | 1.09x | 0.63x | 2.02x |
| LAPACK symmetric (sy) | 184 | 1.18x | 1.22x | 0.44x | 2.14x |
| LAPACK symmetric band (sb) | 24 | 1.33x | 1.27x | 1.02x | 1.81x |
| LAPACK symmetric packed (sp) | 45 | 1.37x | 1.39x | 0.82x | 1.95x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.17x | 1.16x | 0.86x | 1.64x |
| LAPACK triangular (tr) | 56 | 1.15x | 1.17x | 0.62x | 1.97x |
| LAPACK triangular band (tb) | 12 | 1.16x | 1.21x | 0.75x | 1.41x |
| LAPACK triangular packed (tp) | 52 | 1.05x | 1.06x | 0.44x | 1.79x |
| LAPACK unitary (un) | 74 | 1.02x | 0.99x | 0.65x | 2.22x |
| LAPACK unitary packed (up) | 4 | 1.16x | 1.20x | 0.88x | 1.44x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zlaqp3rk | 128 | 33 ns | 143 ns | 4.34x |
| slapmt | 128 | 79 ns | 332 ns | 4.21x |
| sorcsd2by1 | 128 | 33 ns | 123 ns | 3.68x |
| slasdt | 128 | 4 ns | 15 ns | 3.56x |
| dlasdt | 128 | 5 ns | 17 ns | 3.53x |
| dlagtm | 128 | 4 ns | 13 ns | 3.49x |
| dlapmt | 128 | 118 ns | 359 ns | 3.03x |
| clapmt | 128 | 120 ns | 361 ns | 3.02x |
| dlapmr | 128 | 121 ns | 363 ns | 3.00x |
| zlapmt | 128 | 117 ns | 349 ns | 2.99x |
| slarrv | 128 | 689 ns | 2.04 µs | 2.97x |
| clapmr | 128 | 121 ns | 360 ns | 2.96x |
| slapmr | 128 | 116 ns | 338 ns | 2.90x |
| zlagtm | 128 | 4 ns | 10 ns | 2.78x |
| dggsvp3 | 128 | 1.05 ms | 2.89 ms | 2.76x |
| clarrv | 128 | 759 ns | 2.06 µs | 2.72x |
| zlapmr | 128 | 127 ns | 345 ns | 2.71x |
| claqp3rk | 128 | 15 ns | 40 ns | 2.70x |
| clagtm | 128 | 4 ns | 10 ns | 2.67x |
| sorcsd | 128 | 90.90 µs | 237.40 µs | 2.61x |
| zlarnv | 128 | 569 ns | 1.49 µs | 2.61x |
| dorcsd | 128 | 168.48 µs | 423.56 µs | 2.51x |
| sgbmv | 1000 | 10.00 µs | 24.41 µs | 2.44x |
| slatm6 | 128 | 22.75 µs | 55.33 µs | 2.43x |
| stgsen | 64 | 862 ns | 2.03 µs | 2.35x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| dlarmm | 128 | 8 ns | 0 ns | 0.06x |
| slarmm | 128 | 8 ns | 0 ns | 0.06x |
| claed7 | 128 | 204.70 µs | 19.07 µs | 0.09x |
| dcabs1 | 100000 | 2 ns | 0 ns | 0.11x |
| slartgp | 128 | 18 ns | 2 ns | 0.12x |
| dlartgp | 128 | 21 ns | 3 ns | 0.12x |
| slapy2 | 128 | 12 ns | 2 ns | 0.13x |
| zla_porfsx_extended | 128 | 39.06 ms | 5.70 ms | 0.15x |
| zla_herfsx_extended | 128 | 36.80 ms | 5.54 ms | 0.15x |
| scabs1 | 100000 | 1 ns | 0 ns | 0.15x |
| cla_porfsx_extended | 128 | 27.59 ms | 4.24 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.74 ms | 5.65 ms | 0.15x |
| zla_gerfsx_extended | 128 | 36.48 ms | 5.67 ms | 0.16x |
| cla_gerfsx_extended | 128 | 25.20 ms | 4.06 ms | 0.16x |
| dlartgs | 128 | 16 ns | 3 ns | 0.16x |
| cla_syrfsx_extended | 128 | 25.07 ms | 4.14 ms | 0.16x |
| cla_herfsx_extended | 128 | 25.02 ms | 4.28 ms | 0.17x |
| dlaed7 | 128 | 6.60 µs | 1.22 µs | 0.18x |
| claic1 | 128 | 30 ns | 6 ns | 0.18x |
| dlapy2 | 128 | 12 ns | 2 ns | 0.18x |
| zla_gbrfsx_extended | 128 | 5.01 ms | 964.14 µs | 0.19x |
| slaed7 | 128 | 5.43 µs | 1.06 µs | 0.19x |
| cla_gbrfsx_extended | 128 | 3.39 ms | 710.20 µs | 0.21x |
| slartgs | 128 | 16 ns | 4 ns | 0.23x |
| cladiv | 128 | 20 ns | 5 ns | 0.26x |

## Not compared

