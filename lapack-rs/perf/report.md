# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.13x**, median **1.15x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 20 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, scabs1, slae2, ...

| band | routines |
|---|---:|
| faster | 509 |
| within 5% | 339 |
| 1.05-2x | 1393 |
| 2-4x | 43 |
| 4-10x | 0 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.88x | 0.99x | 0.08x | 1.28x |
| BLAS level 2 | 78 | 1.03x | 1.00x | 0.55x | 2.71x |
| BLAS level 3 | 38 | 0.97x | 0.94x | 0.57x | 1.72x |
| LAPACK Hermitian (he) | 104 | 1.12x | 1.12x | 0.73x | 1.85x |
| LAPACK Hermitian band (hb) | 24 | 1.17x | 1.04x | 0.91x | 2.02x |
| LAPACK Hermitian packed (hp) | 30 | 1.21x | 1.15x | 0.88x | 1.89x |
| LAPACK Hessenberg (hs) | 8 | 0.89x | 0.93x | 0.54x | 1.30x |
| LAPACK RFP (hf) | 2 | 0.85x | 0.85x | 0.83x | 0.87x |
| LAPACK RFP (pf) | 12 | 1.15x | 1.15x | 0.86x | 1.38x |
| LAPACK RFP (sf) | 2 | 0.99x | 0.99x | 0.98x | 1.00x |
| LAPACK RFP (tf) | 16 | 1.02x | 0.99x | 0.72x | 1.35x |
| LAPACK SPD band (pb) | 36 | 1.23x | 1.21x | 0.81x | 1.74x |
| LAPACK SPD packed (pp) | 32 | 1.15x | 1.13x | 0.77x | 1.58x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.45x | 1.46x | 0.85x | 2.05x |
| LAPACK SPD/HPD (po) | 52 | 1.20x | 1.22x | 0.50x | 1.96x |
| LAPACK auxiliary | 730 | 1.06x | 1.10x | 0.07x | 3.81x |
| LAPACK bidiagonal (bd) | 14 | 1.35x | 1.29x | 0.89x | 2.18x |
| LAPACK general (ge) | 248 | 1.17x | 1.18x | 0.47x | 2.21x |
| LAPACK general band (gb) | 48 | 1.43x | 1.45x | 0.92x | 2.21x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.12x | 0.81x | 1.94x |
| LAPACK generalized (gg) | 64 | 1.29x | 1.28x | 0.83x | 2.13x |
| LAPACK generalized (pencil) (tg) | 28 | 1.25x | 1.26x | 0.79x | 2.57x |
| LAPACK orthogonal (or) | 74 | 1.26x | 1.20x | 0.70x | 3.61x |
| LAPACK orthogonal packed (op) | 4 | 1.40x | 1.42x | 1.11x | 1.77x |
| LAPACK other | 53 | 1.11x | 1.09x | 0.59x | 1.93x |
| LAPACK symmetric (sy) | 184 | 1.19x | 1.23x | 0.40x | 2.09x |
| LAPACK symmetric band (sb) | 24 | 1.40x | 1.37x | 1.10x | 1.80x |
| LAPACK symmetric packed (sp) | 45 | 1.40x | 1.39x | 0.83x | 1.92x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.22x | 1.19x | 0.85x | 1.67x |
| LAPACK triangular (tr) | 56 | 1.14x | 1.15x | 0.66x | 1.85x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.21x | 0.76x | 1.47x |
| LAPACK triangular packed (tp) | 52 | 1.06x | 1.06x | 0.43x | 1.83x |
| LAPACK unitary (un) | 74 | 0.98x | 0.95x | 0.65x | 1.79x |
| LAPACK unitary packed (up) | 4 | 1.16x | 1.21x | 0.90x | 1.36x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slapmr | 128 | 88 ns | 334 ns | 3.81x |
| dlasdt | 128 | 5 ns | 17 ns | 3.76x |
| sorcsd2by1 | 128 | 34 ns | 123 ns | 3.61x |
| slasdt | 128 | 4 ns | 14 ns | 3.54x |
| dlagtm | 128 | 3 ns | 11 ns | 3.50x |
| slapmt | 128 | 99 ns | 339 ns | 3.42x |
| zlagtm | 128 | 4 ns | 12 ns | 3.40x |
| dlapmr | 128 | 110 ns | 346 ns | 3.15x |
| clagtm | 128 | 3 ns | 10 ns | 3.12x |
| dlapmt | 128 | 109 ns | 341 ns | 3.12x |
| clapmt | 128 | 116 ns | 344 ns | 2.97x |
| slarrv | 128 | 722 ns | 2.13 µs | 2.94x |
| slagtm | 128 | 3 ns | 8 ns | 2.90x |
| clapmr | 128 | 120 ns | 338 ns | 2.81x |
| zlapmt | 128 | 125 ns | 348 ns | 2.79x |
| sgbmv | 1000 | 9.73 µs | 26.33 µs | 2.71x |
| clarrv | 128 | 802 ns | 2.11 µs | 2.63x |
| zlapmr | 128 | 134 ns | 351 ns | 2.62x |
| claqp3rk | 128 | 16 ns | 40 ns | 2.60x |
| dtgsen | 64 | 901 ns | 2.32 µs | 2.57x |
| stgsen | 64 | 890 ns | 2.19 µs | 2.46x |
| zlaqp3rk | 128 | 14 ns | 34 ns | 2.35x |
| dlaqp3rk | 128 | 16 ns | 36 ns | 2.29x |
| slaed9 | 128 | 14.39 µs | 32.26 µs | 2.24x |
| sgbcon | 128 | 14.22 µs | 31.45 µs | 2.21x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| dlarmm | 128 | 8 ns | 1 ns | 0.07x |
| dcabs1 | 100000 | 3 ns | 0 ns | 0.08x |
| slarmm | 128 | 8 ns | 1 ns | 0.08x |
| claed7 | 128 | 201.81 µs | 18.19 µs | 0.09x |
| slartgp | 128 | 17 ns | 2 ns | 0.13x |
| dlartgp | 128 | 20 ns | 3 ns | 0.13x |
| zla_gerfsx_extended | 128 | 36.87 ms | 5.16 ms | 0.14x |
| zla_porfsx_extended | 128 | 39.66 ms | 5.65 ms | 0.14x |
| slapy2 | 128 | 11 ns | 2 ns | 0.14x |
| zla_herfsx_extended | 128 | 36.71 ms | 5.50 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.84 ms | 5.57 ms | 0.15x |
| scabs1 | 100000 | 1 ns | 0 ns | 0.15x |
| slartgs | 128 | 16 ns | 2 ns | 0.16x |
| dlartgs | 128 | 16 ns | 3 ns | 0.17x |
| cla_porfsx_extended | 128 | 26.59 ms | 4.51 ms | 0.17x |
| cla_gerfsx_extended | 128 | 24.47 ms | 4.35 ms | 0.18x |
| cla_syrfsx_extended | 128 | 24.28 ms | 4.39 ms | 0.18x |
| dlaed7 | 128 | 6.49 µs | 1.21 µs | 0.19x |
| claic1 | 128 | 30 ns | 6 ns | 0.19x |
| cla_herfsx_extended | 128 | 24.01 ms | 4.53 ms | 0.19x |
| zla_gbrfsx_extended | 128 | 5.09 ms | 1.01 ms | 0.20x |
| slaed7 | 128 | 5.33 µs | 1.09 µs | 0.20x |
| cla_gbrfsx_extended | 128 | 3.32 ms | 734.73 µs | 0.22x |
| slapy3 | 128 | 10 ns | 2 ns | 0.23x |
| cladiv | 128 | 22 ns | 5 ns | 0.24x |

## Not compared

