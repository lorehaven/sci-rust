# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.12x**, median **1.14x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 20 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, scabs1, ...

| band | routines |
|---|---:|
| faster | 531 |
| within 5% | 376 |
| 1.05-2x | 1333 |
| 2-4x | 43 |
| 4-10x | 1 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.90x | 1.00x | 0.08x | 1.28x |
| BLAS level 2 | 78 | 1.02x | 0.99x | 0.61x | 2.45x |
| BLAS level 3 | 38 | 0.98x | 0.94x | 0.58x | 1.82x |
| LAPACK Hermitian (he) | 104 | 1.12x | 1.11x | 0.74x | 1.86x |
| LAPACK Hermitian band (hb) | 24 | 1.15x | 1.04x | 0.85x | 1.80x |
| LAPACK Hermitian packed (hp) | 30 | 1.21x | 1.15x | 0.89x | 1.89x |
| LAPACK Hessenberg (hs) | 8 | 0.90x | 1.01x | 0.54x | 1.30x |
| LAPACK RFP (hf) | 2 | 0.84x | 0.84x | 0.83x | 0.85x |
| LAPACK RFP (pf) | 12 | 1.13x | 1.15x | 0.88x | 1.40x |
| LAPACK RFP (sf) | 2 | 0.96x | 0.96x | 0.93x | 0.98x |
| LAPACK RFP (tf) | 16 | 1.00x | 1.01x | 0.71x | 1.42x |
| LAPACK SPD band (pb) | 36 | 1.24x | 1.21x | 0.84x | 2.13x |
| LAPACK SPD packed (pp) | 32 | 1.17x | 1.18x | 0.80x | 1.54x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.45x | 1.45x | 0.86x | 2.03x |
| LAPACK SPD/HPD (po) | 52 | 1.22x | 1.25x | 0.49x | 1.96x |
| LAPACK auxiliary | 730 | 1.05x | 1.09x | 0.08x | 4.16x |
| LAPACK bidiagonal (bd) | 14 | 1.34x | 1.26x | 0.89x | 2.18x |
| LAPACK general (ge) | 248 | 1.16x | 1.17x | 0.48x | 2.06x |
| LAPACK general band (gb) | 48 | 1.44x | 1.45x | 0.98x | 2.31x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.13x | 0.79x | 1.87x |
| LAPACK generalized (gg) | 64 | 1.31x | 1.27x | 0.82x | 2.15x |
| LAPACK generalized (pencil) (tg) | 28 | 1.24x | 1.22x | 0.76x | 2.46x |
| LAPACK orthogonal (or) | 74 | 1.13x | 1.07x | 0.62x | 3.55x |
| LAPACK orthogonal packed (op) | 4 | 1.21x | 1.21x | 0.95x | 1.61x |
| LAPACK other | 53 | 1.11x | 1.09x | 0.59x | 2.02x |
| LAPACK symmetric (sy) | 184 | 1.17x | 1.20x | 0.44x | 2.07x |
| LAPACK symmetric band (sb) | 24 | 1.32x | 1.28x | 1.01x | 1.81x |
| LAPACK symmetric packed (sp) | 45 | 1.37x | 1.35x | 0.82x | 1.94x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.17x | 1.15x | 0.88x | 1.63x |
| LAPACK triangular (tr) | 56 | 1.15x | 1.16x | 0.66x | 1.75x |
| LAPACK triangular band (tb) | 12 | 1.16x | 1.20x | 0.76x | 1.39x |
| LAPACK triangular packed (tp) | 52 | 1.06x | 1.06x | 0.41x | 1.84x |
| LAPACK unitary (un) | 74 | 0.98x | 0.94x | 0.64x | 1.83x |
| LAPACK unitary packed (up) | 4 | 1.13x | 1.16x | 0.91x | 1.36x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slapmr | 128 | 80 ns | 332 ns | 4.16x |
| clapmr | 128 | 90 ns | 344 ns | 3.84x |
| slapmt | 128 | 86 ns | 323 ns | 3.78x |
| sorcsd2by1 | 128 | 34 ns | 122 ns | 3.55x |
| dlasdt | 128 | 5 ns | 17 ns | 3.53x |
| slasdt | 128 | 4 ns | 14 ns | 3.50x |
| dlapmr | 128 | 108 ns | 334 ns | 3.11x |
| dlapmt | 128 | 108 ns | 335 ns | 3.09x |
| clapmt | 128 | 112 ns | 336 ns | 2.99x |
| zlapmr | 128 | 113 ns | 336 ns | 2.98x |
| clagtm | 128 | 3 ns | 10 ns | 2.94x |
| dlagtm | 128 | 3 ns | 9 ns | 2.85x |
| zlapmt | 128 | 123 ns | 349 ns | 2.84x |
| slarrv | 128 | 725 ns | 2.01 µs | 2.77x |
| dlaqp3rk | 128 | 15 ns | 40 ns | 2.67x |
| zlaqp3rk | 128 | 14 ns | 38 ns | 2.59x |
| clarrv | 128 | 783 ns | 2.00 µs | 2.56x |
| zlagtm | 128 | 4 ns | 10 ns | 2.46x |
| stgsen | 64 | 847 ns | 2.08 µs | 2.46x |
| sgbmv | 1000 | 9.79 µs | 23.97 µs | 2.45x |
| slansf | 128 | 5.54 µs | 13.52 µs | 2.44x |
| slaqp3rk | 128 | 15 ns | 35 ns | 2.35x |
| slaed9 | 128 | 13.97 µs | 32.63 µs | 2.34x |
| dtgsen | 64 | 878 ns | 2.05 µs | 2.33x |
| sgbcon | 128 | 13.95 µs | 32.25 µs | 2.31x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slarmm | 128 | 8 ns | 1 ns | 0.08x |
| scabs1 | 100000 | 3 ns | 0 ns | 0.08x |
| dlapy2 | 128 | 24 ns | 2 ns | 0.09x |
| claed7 | 128 | 201.05 µs | 18.11 µs | 0.09x |
| dlarmm | 128 | 8 ns | 1 ns | 0.12x |
| dlartgp | 128 | 19 ns | 3 ns | 0.14x |
| zla_gerfsx_extended | 128 | 36.30 ms | 5.09 ms | 0.14x |
| zla_porfsx_extended | 128 | 38.89 ms | 5.61 ms | 0.14x |
| zla_herfsx_extended | 128 | 36.28 ms | 5.50 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.42 ms | 5.54 ms | 0.15x |
| slartgs | 128 | 16 ns | 3 ns | 0.17x |
| cla_porfsx_extended | 128 | 26.68 ms | 4.50 ms | 0.17x |
| dlartgs | 128 | 15 ns | 3 ns | 0.18x |
| cla_gerfsx_extended | 128 | 24.47 ms | 4.36 ms | 0.18x |
| cla_syrfsx_extended | 128 | 23.99 ms | 4.34 ms | 0.18x |
| cla_herfsx_extended | 128 | 24.24 ms | 4.52 ms | 0.19x |
| claic1 | 128 | 29 ns | 5 ns | 0.19x |
| slapy3 | 128 | 12 ns | 2 ns | 0.19x |
| dlaed7 | 128 | 6.44 µs | 1.23 µs | 0.19x |
| zla_gbrfsx_extended | 128 | 5.02 ms | 987.10 µs | 0.20x |
| slapy2 | 128 | 12 ns | 2 ns | 0.20x |
| slartgp | 128 | 16 ns | 3 ns | 0.20x |
| slaed7 | 128 | 5.03 µs | 1.05 µs | 0.21x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.22x |
| cla_gbrfsx_extended | 128 | 3.29 ms | 733.29 µs | 0.22x |

## Not compared

