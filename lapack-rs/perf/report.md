# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **0.97x**, median **1.01x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 20 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, scabs1, ...

| band | routines |
|---|---:|
| faster | 922 |
| within 5% | 346 |
| 1.05-2x | 981 |
| 2-4x | 34 |
| 4-10x | 1 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.92x | 0.99x | 0.22x | 1.15x |
| BLAS level 2 | 78 | 0.92x | 0.94x | 0.53x | 3.23x |
| BLAS level 3 | 38 | 0.70x | 0.72x | 0.37x | 1.72x |
| LAPACK Hermitian (he) | 104 | 0.90x | 0.93x | 0.52x | 1.50x |
| LAPACK Hermitian band (hb) | 24 | 1.00x | 0.96x | 0.66x | 1.59x |
| LAPACK Hermitian packed (hp) | 30 | 0.95x | 0.94x | 0.57x | 1.33x |
| LAPACK Hessenberg (hs) | 8 | 0.90x | 0.86x | 0.71x | 1.32x |
| LAPACK RFP (hf) | 2 | 0.67x | 0.67x | 0.63x | 0.71x |
| LAPACK RFP (pf) | 12 | 0.99x | 0.99x | 0.74x | 1.22x |
| LAPACK RFP (sf) | 2 | 0.83x | 0.83x | 0.77x | 0.89x |
| LAPACK RFP (tf) | 16 | 0.95x | 0.99x | 0.63x | 1.23x |
| LAPACK SPD band (pb) | 36 | 1.16x | 1.15x | 0.76x | 1.85x |
| LAPACK SPD packed (pp) | 32 | 0.94x | 0.91x | 0.59x | 1.52x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.29x | 1.30x | 0.59x | 1.83x |
| LAPACK SPD/HPD (po) | 52 | 0.99x | 1.03x | 0.45x | 1.57x |
| LAPACK auxiliary | 730 | 0.96x | 1.01x | 0.07x | 4.08x |
| LAPACK bidiagonal (bd) | 14 | 1.23x | 1.18x | 0.63x | 2.18x |
| LAPACK general (ge) | 248 | 0.93x | 0.96x | 0.43x | 1.79x |
| LAPACK general band (gb) | 48 | 1.31x | 1.34x | 0.87x | 2.41x |
| LAPACK general tridiagonal (gt) | 28 | 1.03x | 1.03x | 0.71x | 1.44x |
| LAPACK generalized (gg) | 64 | 1.05x | 1.04x | 0.55x | 1.81x |
| LAPACK generalized (pencil) (tg) | 28 | 1.18x | 1.18x | 0.55x | 2.53x |
| LAPACK orthogonal (or) | 74 | 0.97x | 0.88x | 0.56x | 3.90x |
| LAPACK orthogonal packed (op) | 4 | 1.06x | 1.10x | 0.78x | 1.44x |
| LAPACK other | 53 | 0.95x | 1.00x | 0.43x | 1.71x |
| LAPACK symmetric (sy) | 184 | 1.02x | 1.04x | 0.41x | 2.00x |
| LAPACK symmetric band (sb) | 24 | 1.23x | 1.22x | 0.88x | 1.77x |
| LAPACK symmetric packed (sp) | 45 | 1.15x | 1.17x | 0.54x | 1.72x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.09x | 1.10x | 0.60x | 1.38x |
| LAPACK triangular (tr) | 56 | 1.04x | 1.06x | 0.53x | 1.63x |
| LAPACK triangular band (tb) | 12 | 1.10x | 1.13x | 0.69x | 1.35x |
| LAPACK triangular packed (tp) | 52 | 0.86x | 0.90x | 0.33x | 1.70x |
| LAPACK unitary (un) | 74 | 0.80x | 0.84x | 0.45x | 1.75x |
| LAPACK unitary packed (up) | 4 | 0.93x | 1.03x | 0.50x | 1.47x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slapmt | 128 | 82 ns | 334 ns | 4.08x |
| sorcsd2by1 | 128 | 34 ns | 134 ns | 3.90x |
| slapmr | 128 | 90 ns | 334 ns | 3.73x |
| clapmr | 128 | 96 ns | 344 ns | 3.59x |
| zlasr | 128 | 24.41 µs | 83.78 µs | 3.43x |
| sgbmv | 1000 | 10.05 µs | 32.50 µs | 3.23x |
| zlagtm | 128 | 4 ns | 12 ns | 3.22x |
| zlapmr | 128 | 109 ns | 348 ns | 3.18x |
| clagtm | 128 | 3 ns | 10 ns | 3.12x |
| slarrv | 128 | 698 ns | 2.17 µs | 3.11x |
| dlapmt | 128 | 108 ns | 335 ns | 3.10x |
| dlapmr | 128 | 111 ns | 340 ns | 3.07x |
| dlagtm | 128 | 4 ns | 11 ns | 2.97x |
| zlapmt | 128 | 122 ns | 351 ns | 2.86x |
| clapmt | 128 | 123 ns | 343 ns | 2.78x |
| clarrv | 128 | 780 ns | 2.06 µs | 2.64x |
| dtgsen | 64 | 876 ns | 2.22 µs | 2.53x |
| stgsen | 64 | 869 ns | 2.15 µs | 2.48x |
| claqp3rk | 128 | 15 ns | 38 ns | 2.44x |
| slatm6 | 128 | 21.13 µs | 51.08 µs | 2.42x |
| sgbcon | 128 | 14.19 µs | 34.16 µs | 2.41x |
| sgbrfsx | 128 | 13.73 µs | 31.67 µs | 2.31x |
| slagtm | 128 | 3 ns | 7 ns | 2.28x |
| sla_syamv | 128 | 6.67 µs | 14.80 µs | 2.22x |
| zlaqp3rk | 128 | 15 ns | 34 ns | 2.22x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slarmm | 128 | 8 ns | 1 ns | 0.07x |
| claed7 | 128 | 201.00 µs | 18.52 µs | 0.09x |
| zla_porfsx_extended | 128 | 39.17 ms | 4.14 ms | 0.11x |
| zla_gerfsx_extended | 128 | 36.51 ms | 3.89 ms | 0.11x |
| zla_syrfsx_extended | 128 | 36.72 ms | 3.94 ms | 0.11x |
| slapy2 | 128 | 13 ns | 1 ns | 0.11x |
| zla_herfsx_extended | 128 | 36.49 ms | 4.05 ms | 0.11x |
| dlartgp | 128 | 21 ns | 2 ns | 0.11x |
| cla_porfsx_extended | 128 | 26.59 ms | 3.19 ms | 0.12x |
| cla_gerfsx_extended | 128 | 24.42 ms | 2.97 ms | 0.12x |
| cla_syrfsx_extended | 128 | 24.01 ms | 3.09 ms | 0.13x |
| cla_herfsx_extended | 128 | 24.04 ms | 3.19 ms | 0.13x |
| zla_gbrfsx_extended | 128 | 5.01 ms | 689.31 µs | 0.14x |
| dlarmm | 128 | 7 ns | 1 ns | 0.15x |
| cla_gbrfsx_extended | 128 | 3.29 ms | 510.68 µs | 0.16x |
| dlartgs | 128 | 15 ns | 2 ns | 0.16x |
| slartgs | 128 | 16 ns | 3 ns | 0.17x |
| zladiv | 128 | 21 ns | 4 ns | 0.18x |
| dlaed7 | 128 | 6.59 µs | 1.19 µs | 0.18x |
| dlapy2 | 128 | 12 ns | 2 ns | 0.18x |
| slapy3 | 128 | 12 ns | 2 ns | 0.19x |
| cladiv | 128 | 19 ns | 4 ns | 0.19x |
| sladiv | 128 | 19 ns | 4 ns | 0.19x |
| claic1 | 128 | 28 ns | 6 ns | 0.20x |
| dladiv | 128 | 19 ns | 4 ns | 0.20x |

## Not compared

