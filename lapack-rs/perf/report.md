# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.12x**, median **1.14x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 19 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlapy2, dlaqr1, dlarmm, dlartgp, dlartgs, dlasq5, dlasq6, scabs1, ...

| band | routines |
|---|---:|
| faster | 542 |
| within 5% | 344 |
| 1.05-2x | 1341 |
| 2-4x | 56 |
| 4-10x | 1 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.91x | 1.00x | 0.14x | 1.29x |
| BLAS level 2 | 78 | 1.04x | 1.01x | 0.59x | 2.47x |
| BLAS level 3 | 38 | 0.99x | 0.95x | 0.56x | 1.88x |
| LAPACK Hermitian (he) | 104 | 1.12x | 1.12x | 0.74x | 1.86x |
| LAPACK Hermitian band (hb) | 24 | 1.15x | 1.03x | 0.86x | 1.95x |
| LAPACK Hermitian packed (hp) | 30 | 1.20x | 1.15x | 0.89x | 1.87x |
| LAPACK Hessenberg (hs) | 8 | 0.91x | 0.96x | 0.61x | 1.27x |
| LAPACK RFP (hf) | 2 | 0.85x | 0.85x | 0.83x | 0.87x |
| LAPACK RFP (pf) | 12 | 1.16x | 1.16x | 0.91x | 1.48x |
| LAPACK RFP (sf) | 2 | 1.00x | 1.00x | 0.98x | 1.01x |
| LAPACK RFP (tf) | 16 | 1.03x | 1.04x | 0.73x | 1.50x |
| LAPACK SPD band (pb) | 36 | 1.23x | 1.19x | 0.83x | 2.81x |
| LAPACK SPD packed (pp) | 32 | 1.14x | 1.13x | 0.80x | 1.55x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.45x | 1.44x | 0.86x | 2.03x |
| LAPACK SPD/HPD (po) | 52 | 1.18x | 1.20x | 0.49x | 1.76x |
| LAPACK auxiliary | 730 | 1.06x | 1.09x | 0.07x | 4.61x |
| LAPACK bidiagonal (bd) | 14 | 1.37x | 1.31x | 0.89x | 2.15x |
| LAPACK general (ge) | 248 | 1.15x | 1.17x | 0.49x | 2.06x |
| LAPACK general band (gb) | 48 | 1.42x | 1.40x | 0.97x | 2.24x |
| LAPACK general tridiagonal (gt) | 28 | 1.15x | 1.15x | 0.81x | 1.94x |
| LAPACK generalized (gg) | 64 | 1.35x | 1.29x | 0.76x | 2.37x |
| LAPACK generalized (pencil) (tg) | 28 | 1.25x | 1.24x | 0.76x | 3.70x |
| LAPACK orthogonal (or) | 74 | 1.15x | 1.04x | 0.63x | 3.47x |
| LAPACK orthogonal packed (op) | 4 | 1.20x | 1.19x | 0.94x | 1.62x |
| LAPACK other | 53 | 1.10x | 1.10x | 0.66x | 2.04x |
| LAPACK symmetric (sy) | 184 | 1.19x | 1.21x | 0.47x | 2.14x |
| LAPACK symmetric band (sb) | 24 | 1.40x | 1.37x | 1.06x | 2.33x |
| LAPACK symmetric packed (sp) | 45 | 1.39x | 1.37x | 0.81x | 1.93x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.22x | 1.17x | 0.83x | 1.65x |
| LAPACK triangular (tr) | 56 | 1.13x | 1.15x | 0.65x | 1.80x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.17x | 0.75x | 1.44x |
| LAPACK triangular packed (tp) | 52 | 1.05x | 1.08x | 0.43x | 1.80x |
| LAPACK unitary (un) | 74 | 0.99x | 0.93x | 0.64x | 2.65x |
| LAPACK unitary packed (up) | 4 | 1.14x | 1.18x | 0.89x | 1.37x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| zlapmr | 128 | 111 ns | 510 ns | 4.61x |
| dtgsen | 64 | 922 ns | 3.41 µs | 3.70x |
| slapmr | 128 | 94 ns | 343 ns | 3.64x |
| clapmr | 128 | 99 ns | 352 ns | 3.57x |
| dlasdt | 128 | 5 ns | 17 ns | 3.50x |
| slasdt | 128 | 4 ns | 14 ns | 3.50x |
| sorcsd2by1 | 128 | 35 ns | 121 ns | 3.47x |
| dlapmt | 128 | 115 ns | 389 ns | 3.39x |
| dlapmr | 128 | 109 ns | 361 ns | 3.32x |
| slapmt | 128 | 103 ns | 333 ns | 3.23x |
| dlagtm | 128 | 4 ns | 12 ns | 3.16x |
| slarrv | 128 | 703 ns | 2.15 µs | 3.06x |
| clagtm | 128 | 4 ns | 11 ns | 3.03x |
| zlapmt | 128 | 123 ns | 361 ns | 2.93x |
| zlagtm | 128 | 4 ns | 12 ns | 2.90x |
| clapmt | 128 | 122 ns | 348 ns | 2.86x |
| dpbequ | 128 | 440 ns | 1.24 µs | 2.81x |
| zlarnv | 128 | 534 ns | 1.47 µs | 2.75x |
| zuncsd | 128 | 776.44 µs | 2.06 ms | 2.65x |
| sorcsd | 128 | 91.34 µs | 235.53 µs | 2.58x |
| clarrv | 128 | 812 ns | 2.09 µs | 2.58x |
| dorcsd | 128 | 167.60 µs | 422.73 µs | 2.52x |
| sgbmv | 1000 | 10.15 µs | 25.02 µs | 2.47x |
| slagtm | 128 | 3 ns | 8 ns | 2.45x |
| claqp3rk | 128 | 16 ns | 38 ns | 2.44x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slarmm | 128 | 8 ns | 0 ns | 0.07x |
| dlarmm | 128 | 8 ns | 1 ns | 0.07x |
| claed7 | 128 | 203.11 µs | 18.17 µs | 0.09x |
| dlartgp | 128 | 21 ns | 2 ns | 0.12x |
| slapy2 | 128 | 13 ns | 2 ns | 0.12x |
| zla_gerfsx_extended | 128 | 37.21 ms | 5.15 ms | 0.14x |
| zla_porfsx_extended | 128 | 40.25 ms | 5.68 ms | 0.14x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.14x |
| zla_herfsx_extended | 128 | 37.29 ms | 5.58 ms | 0.15x |
| zla_syrfsx_extended | 128 | 37.41 ms | 5.63 ms | 0.15x |
| scabs1 | 100000 | 1 ns | 0 ns | 0.15x |
| cla_porfsx_extended | 128 | 27.05 ms | 4.53 ms | 0.17x |
| dlartgs | 128 | 15 ns | 2 ns | 0.17x |
| slartgs | 128 | 15 ns | 2 ns | 0.17x |
| cla_gerfsx_extended | 128 | 24.92 ms | 4.38 ms | 0.18x |
| cla_syrfsx_extended | 128 | 24.46 ms | 4.43 ms | 0.18x |
| slartgp | 128 | 18 ns | 3 ns | 0.18x |
| claic1 | 128 | 31 ns | 6 ns | 0.19x |
| cla_herfsx_extended | 128 | 24.47 ms | 4.64 ms | 0.19x |
| dlapy2 | 128 | 12 ns | 2 ns | 0.20x |
| slapy3 | 128 | 12 ns | 2 ns | 0.20x |
| zla_gbrfsx_extended | 128 | 5.08 ms | 1.01 ms | 0.20x |
| slaed7 | 128 | 5.37 µs | 1.17 µs | 0.22x |
| cla_gbrfsx_extended | 128 | 3.37 ms | 749.15 µs | 0.22x |
| dlaed7 | 128 | 6.47 µs | 1.50 µs | 0.23x |

## Not compared

