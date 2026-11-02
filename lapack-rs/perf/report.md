# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.19x**, median **1.19x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 22 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlaic1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, ...

| band | routines |
|---|---:|
| faster | 472 |
| within 5% | 296 |
| 1.05-2x | 1359 |
| 2-4x | 156 |
| 4-10x | 1 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.91x | 1.00x | 0.15x | 1.35x |
| BLAS level 2 | 78 | 1.02x | 0.99x | 0.58x | 1.82x |
| BLAS level 3 | 38 | 1.02x | 0.97x | 0.57x | 2.31x |
| LAPACK Hermitian (he) | 104 | 1.23x | 1.19x | 0.79x | 2.04x |
| LAPACK Hermitian band (hb) | 24 | 1.48x | 1.53x | 0.90x | 2.57x |
| LAPACK Hermitian packed (hp) | 30 | 1.27x | 1.24x | 0.88x | 1.92x |
| LAPACK Hessenberg (hs) | 8 | 1.02x | 0.96x | 0.57x | 2.17x |
| LAPACK RFP (hf) | 2 | 0.94x | 0.94x | 0.90x | 0.98x |
| LAPACK RFP (pf) | 12 | 1.19x | 1.18x | 0.95x | 1.48x |
| LAPACK RFP (sf) | 2 | 1.31x | 1.31x | 1.28x | 1.34x |
| LAPACK RFP (tf) | 16 | 1.04x | 1.02x | 0.72x | 1.39x |
| LAPACK SPD band (pb) | 36 | 1.25x | 1.25x | 0.83x | 1.80x |
| LAPACK SPD packed (pp) | 32 | 1.15x | 1.14x | 0.77x | 1.60x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.45x | 1.44x | 0.85x | 2.03x |
| LAPACK SPD/HPD (po) | 52 | 1.25x | 1.30x | 0.50x | 2.91x |
| LAPACK auxiliary | 730 | 1.09x | 1.12x | 0.07x | 5.14x |
| LAPACK bidiagonal (bd) | 14 | 1.63x | 1.33x | 0.89x | 3.69x |
| LAPACK general (ge) | 248 | 1.33x | 1.28x | 0.48x | 3.56x |
| LAPACK general band (gb) | 48 | 1.52x | 1.48x | 1.04x | 2.81x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.11x | 0.80x | 1.95x |
| LAPACK generalized (gg) | 64 | 1.49x | 1.41x | 0.87x | 3.04x |
| LAPACK generalized (pencil) (tg) | 28 | 1.31x | 1.28x | 0.78x | 3.34x |
| LAPACK orthogonal (or) | 74 | 1.34x | 1.24x | 0.67x | 3.50x |
| LAPACK orthogonal packed (op) | 4 | 1.41x | 1.42x | 1.12x | 1.80x |
| LAPACK other | 53 | 1.13x | 1.09x | 0.59x | 2.49x |
| LAPACK symmetric (sy) | 184 | 1.26x | 1.29x | 0.46x | 2.27x |
| LAPACK symmetric band (sb) | 24 | 1.90x | 2.07x | 1.20x | 2.42x |
| LAPACK symmetric packed (sp) | 45 | 1.47x | 1.51x | 0.83x | 2.18x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.19x | 1.17x | 0.84x | 1.78x |
| LAPACK triangular (tr) | 56 | 1.24x | 1.19x | 0.63x | 3.07x |
| LAPACK triangular band (tb) | 12 | 1.18x | 1.20x | 0.74x | 1.43x |
| LAPACK triangular packed (tp) | 52 | 1.09x | 1.08x | 0.43x | 2.03x |
| LAPACK unitary (un) | 74 | 1.03x | 0.99x | 0.67x | 2.29x |
| LAPACK unitary packed (up) | 4 | 1.13x | 1.16x | 0.88x | 1.35x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zlaqz2 | 128 | 32.96 µs | 169.38 µs | 5.14x |
| dbdsvdmr3 | 128 | 1.60 ms | 5.90 ms | 3.69x |
| clapmr | 128 | 97 ns | 354 ns | 3.66x |
| slapmt | 128 | 95 ns | 342 ns | 3.60x |
| dlaqz3 | 128 | 24.05 µs | 86.15 µs | 3.58x |
| dgelsy | 64 | 66.92 µs | 238.05 µs | 3.56x |
| sorcsd2by1 | 128 | 36 ns | 125 ns | 3.50x |
| dlatmr | 128 | 50.00 µs | 173.28 µs | 3.47x |
| dlasdt | 128 | 5 ns | 16 ns | 3.40x |
| zlagtm | 128 | 4 ns | 15 ns | 3.39x |
| slasdt | 128 | 4 ns | 14 ns | 3.36x |
| stgevc | 64 | 35.77 µs | 119.38 µs | 3.34x |
| claqz2 | 128 | 22.66 µs | 74.24 µs | 3.28x |
| dtgevc | 64 | 36.86 µs | 117.90 µs | 3.20x |
| dlagtm | 128 | 4 ns | 12 ns | 3.19x |
| clalsd | 128 | 106.15 µs | 338.34 µs | 3.19x |
| slapmr | 128 | 113 ns | 351 ns | 3.12x |
| zlalsd | 128 | 181.40 µs | 564.97 µs | 3.11x |
| dlapmr | 128 | 114 ns | 354 ns | 3.11x |
| zlapmr | 128 | 114 ns | 352 ns | 3.09x |
| strevc | 64 | 30.95 µs | 95.14 µs | 3.07x |
| sbdsvdmr3 | 128 | 1.10 ms | 3.34 ms | 3.05x |
| dtrevc | 64 | 33.31 µs | 101.34 µs | 3.04x |
| sggsvd3 | 64 | 574.63 µs | 1.74 ms | 3.04x |
| sgelq | 128 | 112.72 µs | 340.12 µs | 3.02x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slarmm | 128 | 8 ns | 1 ns | 0.07x |
| dlarmm | 128 | 8 ns | 1 ns | 0.07x |
| claed7 | 128 | 202.86 µs | 18.56 µs | 0.09x |
| dlartgp | 128 | 21 ns | 2 ns | 0.11x |
| slartgp | 128 | 18 ns | 2 ns | 0.13x |
| slapy2 | 128 | 13 ns | 2 ns | 0.13x |
| zla_gerfsx_extended | 128 | 36.67 ms | 5.20 ms | 0.14x |
| zla_porfsx_extended | 128 | 39.59 ms | 5.67 ms | 0.14x |
| zla_syrfsx_extended | 128 | 37.12 ms | 5.61 ms | 0.15x |
| zla_herfsx_extended | 128 | 36.76 ms | 5.56 ms | 0.15x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.15x |
| dlapy2 | 128 | 14 ns | 2 ns | 0.16x |
| slartgs | 128 | 15 ns | 2 ns | 0.16x |
| cla_porfsx_extended | 128 | 26.87 ms | 4.49 ms | 0.17x |
| claic1 | 128 | 30 ns | 5 ns | 0.17x |
| dlartgs | 128 | 15 ns | 3 ns | 0.18x |
| cla_gerfsx_extended | 128 | 24.58 ms | 4.38 ms | 0.18x |
| slapy3 | 128 | 12 ns | 2 ns | 0.18x |
| cla_syrfsx_extended | 128 | 24.17 ms | 4.41 ms | 0.18x |
| dlaed7 | 128 | 6.57 µs | 1.23 µs | 0.19x |
| cla_herfsx_extended | 128 | 24.25 ms | 4.56 ms | 0.19x |
| scabs1 | 100000 | 1 ns | 0 ns | 0.20x |
| zla_gbrfsx_extended | 128 | 5.11 ms | 1.02 ms | 0.20x |
| slaed7 | 128 | 5.35 µs | 1.21 µs | 0.23x |
| cla_gbrfsx_extended | 128 | 3.32 ms | 764.00 µs | 0.23x |

## Not compared

