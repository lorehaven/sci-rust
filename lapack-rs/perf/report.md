# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.14x**, median **1.14x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 21 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlapy2, dlapy3, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, ...

| band | routines |
|---|---:|
| faster | 503 |
| within 5% | 356 |
| 1.05-2x | 1350 |
| 2-4x | 75 |
| 4-10x | 0 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.90x | 0.99x | 0.08x | 1.33x |
| BLAS level 2 | 78 | 1.04x | 1.01x | 0.55x | 2.49x |
| BLAS level 3 | 38 | 1.01x | 0.96x | 0.57x | 2.29x |
| LAPACK Hermitian (he) | 104 | 1.21x | 1.16x | 0.75x | 2.06x |
| LAPACK Hermitian band (hb) | 24 | 1.43x | 1.49x | 0.89x | 2.60x |
| LAPACK Hermitian packed (hp) | 30 | 1.25x | 1.23x | 0.89x | 1.89x |
| LAPACK Hessenberg (hs) | 8 | 0.88x | 0.93x | 0.56x | 1.27x |
| LAPACK RFP (hf) | 2 | 0.94x | 0.94x | 0.89x | 0.99x |
| LAPACK RFP (pf) | 12 | 1.17x | 1.20x | 0.90x | 1.45x |
| LAPACK RFP (sf) | 2 | 1.18x | 1.19x | 1.11x | 1.26x |
| LAPACK RFP (tf) | 16 | 1.02x | 0.99x | 0.72x | 1.40x |
| LAPACK SPD band (pb) | 36 | 1.23x | 1.20x | 0.83x | 1.84x |
| LAPACK SPD packed (pp) | 32 | 1.14x | 1.12x | 0.80x | 1.59x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.46x | 1.44x | 0.86x | 2.01x |
| LAPACK SPD/HPD (po) | 52 | 1.21x | 1.27x | 0.50x | 1.73x |
| LAPACK auxiliary | 730 | 1.05x | 1.09x | 0.06x | 3.66x |
| LAPACK bidiagonal (bd) | 14 | 1.35x | 1.27x | 0.89x | 2.10x |
| LAPACK general (ge) | 248 | 1.16x | 1.18x | 0.48x | 2.24x |
| LAPACK general band (gb) | 48 | 1.43x | 1.45x | 0.99x | 2.19x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.14x | 0.81x | 1.92x |
| LAPACK generalized (gg) | 64 | 1.38x | 1.31x | 0.86x | 2.48x |
| LAPACK generalized (pencil) (tg) | 28 | 1.25x | 1.27x | 0.80x | 2.32x |
| LAPACK orthogonal (or) | 74 | 1.17x | 1.07x | 0.60x | 3.53x |
| LAPACK orthogonal packed (op) | 4 | 1.22x | 1.22x | 0.94x | 1.62x |
| LAPACK other | 53 | 1.09x | 1.09x | 0.58x | 1.98x |
| LAPACK symmetric (sy) | 184 | 1.21x | 1.21x | 0.35x | 2.24x |
| LAPACK symmetric band (sb) | 24 | 1.62x | 1.57x | 1.04x | 2.64x |
| LAPACK symmetric packed (sp) | 45 | 1.39x | 1.37x | 0.84x | 2.16x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.17x | 1.15x | 0.86x | 1.70x |
| LAPACK triangular (tr) | 56 | 1.14x | 1.16x | 0.62x | 1.82x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.20x | 0.76x | 1.42x |
| LAPACK triangular packed (tp) | 52 | 1.06x | 1.06x | 0.48x | 1.90x |
| LAPACK unitary (un) | 74 | 1.02x | 0.97x | 0.65x | 2.85x |
| LAPACK unitary packed (up) | 4 | 1.13x | 1.18x | 0.89x | 1.32x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| dlasdt | 128 | 5 ns | 17 ns | 3.66x |
| sorcsd2by1 | 128 | 34 ns | 121 ns | 3.53x |
| slasdt | 128 | 4 ns | 14 ns | 3.41x |
| slapmt | 128 | 110 ns | 361 ns | 3.30x |
| dlagtm | 128 | 3 ns | 10 ns | 3.18x |
| dlapmr | 128 | 113 ns | 352 ns | 3.10x |
| dlapmt | 128 | 114 ns | 352 ns | 3.09x |
| clapmr | 128 | 118 ns | 354 ns | 3.02x |
| zlapmt | 128 | 120 ns | 352 ns | 2.92x |
| slapmr | 128 | 119 ns | 346 ns | 2.91x |
| zuncsd2by1 | 128 | 77 ns | 219 ns | 2.85x |
| clagtm | 128 | 4 ns | 10 ns | 2.81x |
| zlapmr | 128 | 128 ns | 355 ns | 2.77x |
| clapmt | 128 | 124 ns | 341 ns | 2.76x |
| zlagtm | 128 | 4 ns | 12 ns | 2.74x |
| slatm6 | 128 | 20.27 µs | 55.13 µs | 2.72x |
| ssb2st_kernels | 128 | 816 ns | 2.16 µs | 2.64x |
| claqp3rk | 128 | 15 ns | 41 ns | 2.64x |
| zhbev_2stage | 128 | 487.58 µs | 1.27 ms | 2.60x |
| sorcsd | 128 | 91.48 µs | 237.06 µs | 2.59x |
| slarrv | 128 | 785 ns | 2.03 µs | 2.59x |
| dsb2st_kernels | 128 | 1.43 µs | 3.64 µs | 2.55x |
| sgbmv | 1000 | 9.92 µs | 24.73 µs | 2.49x |
| clarrv | 128 | 831 ns | 2.06 µs | 2.48x |
| sggev3 | 64 | 383.82 µs | 952.57 µs | 2.48x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| dlarmm | 128 | 8 ns | 0 ns | 0.06x |
| slarmm | 128 | 8 ns | 0 ns | 0.06x |
| scabs1 | 100000 | 3 ns | 0 ns | 0.08x |
| claed7 | 128 | 202.76 µs | 19.26 µs | 0.10x |
| dlartgp | 128 | 21 ns | 3 ns | 0.12x |
| slartgp | 128 | 17 ns | 2 ns | 0.13x |
| zla_gerfsx_extended | 128 | 36.77 ms | 5.12 ms | 0.14x |
| zla_porfsx_extended | 128 | 39.67 ms | 5.62 ms | 0.14x |
| slapy2 | 128 | 11 ns | 2 ns | 0.15x |
| zla_syrfsx_extended | 128 | 36.66 ms | 5.55 ms | 0.15x |
| zla_herfsx_extended | 128 | 36.66 ms | 5.57 ms | 0.15x |
| dlartgs | 128 | 16 ns | 2 ns | 0.16x |
| slartgs | 128 | 15 ns | 2 ns | 0.17x |
| cla_porfsx_extended | 128 | 26.80 ms | 4.51 ms | 0.17x |
| cla_gerfsx_extended | 128 | 24.59 ms | 4.38 ms | 0.18x |
| cla_syrfsx_extended | 128 | 24.27 ms | 4.40 ms | 0.18x |
| dlaed7 | 128 | 6.45 µs | 1.19 µs | 0.18x |
| cla_herfsx_extended | 128 | 24.30 ms | 4.53 ms | 0.19x |
| dlapy2 | 128 | 11 ns | 2 ns | 0.19x |
| zla_gbrfsx_extended | 128 | 5.15 ms | 1.00 ms | 0.19x |
| slaed7 | 128 | 5.29 µs | 1.09 µs | 0.21x |
| claic1 | 128 | 30 ns | 6 ns | 0.21x |
| slapy3 | 128 | 10 ns | 2 ns | 0.23x |
| cla_gbrfsx_extended | 128 | 3.36 ms | 769.45 µs | 0.23x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.23x |

## Not compared

