# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **0.93x**, median **0.98x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 22 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, scabs1, ...

| band | routines |
|---|---:|
| faster | 1018 |
| within 5% | 345 |
| 1.05-2x | 899 |
| 2-4x | 22 |
| 4-10x | 0 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.91x | 0.99x | 0.17x | 1.17x |
| BLAS level 2 | 78 | 0.92x | 0.96x | 0.54x | 1.52x |
| BLAS level 3 | 38 | 0.64x | 0.60x | 0.38x | 1.65x |
| LAPACK Hermitian (he) | 104 | 0.88x | 0.88x | 0.57x | 1.49x |
| LAPACK Hermitian band (hb) | 24 | 0.90x | 0.91x | 0.65x | 1.25x |
| LAPACK Hermitian packed (hp) | 30 | 0.95x | 0.93x | 0.64x | 1.51x |
| LAPACK Hessenberg (hs) | 8 | 0.88x | 0.94x | 0.71x | 1.02x |
| LAPACK RFP (hf) | 2 | 0.69x | 0.69x | 0.69x | 0.70x |
| LAPACK RFP (pf) | 12 | 0.94x | 0.97x | 0.72x | 1.18x |
| LAPACK RFP (sf) | 2 | 0.77x | 0.77x | 0.69x | 0.86x |
| LAPACK RFP (tf) | 16 | 0.92x | 1.01x | 0.60x | 1.28x |
| LAPACK SPD band (pb) | 36 | 1.15x | 1.14x | 0.74x | 1.92x |
| LAPACK SPD packed (pp) | 32 | 0.94x | 0.91x | 0.61x | 1.53x |
| LAPACK SPD tridiagonal (pt) | 30 | 0.94x | 1.04x | 0.24x | 1.45x |
| LAPACK SPD/HPD (po) | 52 | 0.98x | 1.00x | 0.42x | 1.64x |
| LAPACK auxiliary | 730 | 0.90x | 1.00x | 0.07x | 3.19x |
| LAPACK bidiagonal (bd) | 14 | 1.19x | 1.13x | 0.65x | 2.05x |
| LAPACK general (ge) | 248 | 0.88x | 0.89x | 0.27x | 2.00x |
| LAPACK general band (gb) | 48 | 1.26x | 1.33x | 0.76x | 2.22x |
| LAPACK general tridiagonal (gt) | 28 | 1.05x | 1.06x | 0.72x | 1.47x |
| LAPACK generalized (gg) | 64 | 0.99x | 0.96x | 0.58x | 1.78x |
| LAPACK generalized (pencil) (tg) | 28 | 1.16x | 1.12x | 0.56x | 2.33x |
| LAPACK orthogonal (or) | 74 | 0.84x | 0.81x | 0.29x | 3.74x |
| LAPACK orthogonal packed (op) | 4 | 1.03x | 1.06x | 0.73x | 1.46x |
| LAPACK other | 53 | 0.91x | 1.01x | 0.45x | 1.58x |
| LAPACK symmetric (sy) | 184 | 1.00x | 1.00x | 0.47x | 2.09x |
| LAPACK symmetric band (sb) | 24 | 1.22x | 1.22x | 0.82x | 1.79x |
| LAPACK symmetric packed (sp) | 45 | 1.15x | 1.19x | 0.66x | 1.63x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.06x | 1.07x | 0.63x | 1.42x |
| LAPACK triangular (tr) | 56 | 1.01x | 1.02x | 0.54x | 1.62x |
| LAPACK triangular band (tb) | 12 | 1.08x | 1.10x | 0.68x | 1.40x |
| LAPACK triangular packed (tp) | 52 | 0.84x | 0.87x | 0.35x | 1.65x |
| LAPACK unitary (un) | 74 | 0.74x | 0.62x | 0.36x | 3.03x |
| LAPACK unitary packed (up) | 4 | 0.98x | 1.05x | 0.58x | 1.47x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| sorcsd2by1 | 128 | 33 ns | 124 ns | 3.74x |
| slatm6 | 128 | 17.70 µs | 56.52 µs | 3.19x |
| zlagtm | 128 | 4 ns | 11 ns | 3.08x |
| zuncsd2by1 | 128 | 86 ns | 261 ns | 3.03x |
| dorcsd2by1 | 128 | 45 ns | 132 ns | 2.90x |
| claqp3rk | 128 | 16 ns | 45 ns | 2.86x |
| clagtm | 128 | 3 ns | 9 ns | 2.76x |
| dlagtm | 128 | 3 ns | 9 ns | 2.69x |
| zlaqp3rk | 128 | 15 ns | 38 ns | 2.61x |
| stgsen | 64 | 883 ns | 2.05 µs | 2.33x |
| dtgsen | 64 | 962 ns | 2.20 µs | 2.28x |
| slaqp3rk | 128 | 16 ns | 37 ns | 2.27x |
| dlaqp3rk | 128 | 16 ns | 37 ns | 2.27x |
| sgbcon | 128 | 14.07 µs | 31.30 µs | 2.22x |
| slansf | 128 | 6.59 µs | 14.14 µs | 2.15x |
| sgbrfsx | 128 | 13.41 µs | 28.63 µs | 2.13x |
| ssytrf_aa | 128 | 39.87 µs | 83.46 µs | 2.09x |
| slagtm | 128 | 3 ns | 6 ns | 2.07x |
| clauu2 | 128 | 152.16 µs | 314.23 µs | 2.07x |
| sbdsdc | 64 | 42.56 µs | 87.22 µs | 2.05x |
| slapmt | 128 | 91 ns | 184 ns | 2.01x |
| sgelq | 128 | 111.66 µs | 223.33 µs | 2.00x |
| zpbequ | 128 | 439 ns | 843 ns | 1.92x |
| cla_gbamv | 128 | 1.43 µs | 2.71 µs | 1.90x |
| dlasdt | 128 | 5 ns | 9 ns | 1.89x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| dlarmm | 128 | 8 ns | 1 ns | 0.07x |
| claed7 | 128 | 200.21 µs | 17.57 µs | 0.09x |
| slarmm | 128 | 8 ns | 1 ns | 0.10x |
| zla_porfsx_extended | 128 | 39.07 ms | 4.01 ms | 0.10x |
| cla_gerfsx_extended | 128 | 24.04 ms | 2.57 ms | 0.11x |
| zla_herfsx_extended | 128 | 36.49 ms | 3.95 ms | 0.11x |
| zla_syrfsx_extended | 128 | 36.34 ms | 3.99 ms | 0.11x |
| cla_porfsx_extended | 128 | 26.46 ms | 2.96 ms | 0.11x |
| dlartgp | 128 | 20 ns | 2 ns | 0.12x |
| cla_herfsx_extended | 128 | 23.94 ms | 3.04 ms | 0.13x |
| zla_gerfsx_extended | 128 | 36.29 ms | 4.68 ms | 0.13x |
| cla_syrfsx_extended | 128 | 23.92 ms | 3.09 ms | 0.13x |
| slartgp | 128 | 17 ns | 2 ns | 0.13x |
| zla_gbrfsx_extended | 128 | 4.99 ms | 728.67 µs | 0.15x |
| dlasr | 128 | 48.61 µs | 7.79 µs | 0.16x |
| dlarzb | 128 | 2.73 ms | 438.62 µs | 0.16x |
| cla_gbrfsx_extended | 128 | 3.29 ms | 541.65 µs | 0.16x |
| slartgs | 128 | 15 ns | 2 ns | 0.17x |
| dlartgs | 128 | 15 ns | 2 ns | 0.17x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.17x |
| dlapy2 | 128 | 13 ns | 2 ns | 0.17x |
| dlaed7 | 128 | 6.37 µs | 1.11 µs | 0.17x |
| cladiv | 128 | 22 ns | 4 ns | 0.18x |
| slarzb | 128 | 1.48 ms | 265.06 µs | 0.18x |
| slapy3 | 128 | 11 ns | 2 ns | 0.18x |

## Not compared

