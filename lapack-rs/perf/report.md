# lapack-rs vs reference LAPACK (gfortran -O3)

- routines timed on both sides with agreeing results: **2284** of 2284 cases (no failures)
- geometric mean of rust/fortran time: **1.15x**, median **1.14x** (below 1 = Rust faster)
- of those, 13 get a positive `INFO` from both sides on the generated input (same value, results compared): cgsvj0, cgsvj1, dgsvj1, dlaed1, dlahilb, dlarrb_tgk, sgsvj0, sgsvj1, slaed1, slagts, slahilb, slarrb_tgk, ...
- 20 calls take under 3 ns, so their ratio mostly measures the timing loop: claqr1, dcabs1, dlapy2, dlaqr1, dlarmm, dlartgp, dlasq5, dlasq6, scabs1, slae2, ...

| band | routines |
|---|---:|
| faster | 502 |
| within 5% | 357 |
| 1.05-2x | 1340 |
| 2-4x | 83 |
| 4-10x | 2 |
| >10x | 0 |

## By group

| group | routines | geo-mean | median | best | worst |
|---|---:|---:|---:|---:|---:|
| BLAS level 1 | 42 | 0.91x | 0.99x | 0.15x | 1.29x |
| BLAS level 2 | 78 | 1.04x | 0.99x | 0.57x | 2.58x |
| BLAS level 3 | 38 | 1.01x | 0.96x | 0.56x | 2.30x |
| LAPACK Hermitian (he) | 104 | 1.21x | 1.17x | 0.76x | 1.94x |
| LAPACK Hermitian band (hb) | 24 | 1.45x | 1.53x | 0.90x | 2.57x |
| LAPACK Hermitian packed (hp) | 30 | 1.25x | 1.25x | 0.85x | 1.89x |
| LAPACK Hessenberg (hs) | 8 | 0.87x | 0.93x | 0.54x | 1.28x |
| LAPACK RFP (hf) | 2 | 0.95x | 0.95x | 0.91x | 0.99x |
| LAPACK RFP (pf) | 12 | 1.18x | 1.18x | 0.97x | 1.62x |
| LAPACK RFP (sf) | 2 | 1.14x | 1.14x | 1.08x | 1.21x |
| LAPACK RFP (tf) | 16 | 1.02x | 1.04x | 0.72x | 1.39x |
| LAPACK SPD band (pb) | 36 | 1.22x | 1.20x | 0.80x | 1.86x |
| LAPACK SPD packed (pp) | 32 | 1.14x | 1.11x | 0.80x | 1.53x |
| LAPACK SPD tridiagonal (pt) | 30 | 1.45x | 1.44x | 0.85x | 2.10x |
| LAPACK SPD/HPD (po) | 52 | 1.28x | 1.36x | 0.53x | 2.88x |
| LAPACK auxiliary | 730 | 1.06x | 1.09x | 0.06x | 4.21x |
| LAPACK bidiagonal (bd) | 14 | 1.36x | 1.30x | 0.90x | 2.19x |
| LAPACK general (ge) | 248 | 1.17x | 1.17x | 0.48x | 2.20x |
| LAPACK general band (gb) | 48 | 1.50x | 1.45x | 0.98x | 2.65x |
| LAPACK general tridiagonal (gt) | 28 | 1.14x | 1.14x | 0.77x | 1.88x |
| LAPACK generalized (gg) | 64 | 1.41x | 1.30x | 0.83x | 3.01x |
| LAPACK generalized (pencil) (tg) | 28 | 1.28x | 1.21x | 0.81x | 4.07x |
| LAPACK orthogonal (or) | 74 | 1.17x | 1.07x | 0.61x | 3.52x |
| LAPACK orthogonal packed (op) | 4 | 1.17x | 1.18x | 0.90x | 1.54x |
| LAPACK other | 53 | 1.11x | 1.09x | 0.68x | 2.10x |
| LAPACK symmetric (sy) | 184 | 1.22x | 1.22x | 0.37x | 2.32x |
| LAPACK symmetric band (sb) | 24 | 1.94x | 2.10x | 1.19x | 2.77x |
| LAPACK symmetric packed (sp) | 45 | 1.40x | 1.35x | 0.83x | 2.10x |
| LAPACK symmetric tridiagonal (st) | 36 | 1.18x | 1.16x | 0.85x | 1.69x |
| LAPACK triangular (tr) | 56 | 1.15x | 1.15x | 0.61x | 1.85x |
| LAPACK triangular band (tb) | 12 | 1.17x | 1.21x | 0.74x | 1.44x |
| LAPACK triangular packed (tp) | 52 | 1.06x | 1.07x | 0.47x | 1.78x |
| LAPACK unitary (un) | 74 | 1.02x | 0.96x | 0.67x | 2.20x |
| LAPACK unitary packed (up) | 4 | 1.14x | 1.20x | 0.86x | 1.35x |

## Slowest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slapmr | 128 | 76 ns | 322 ns | 4.21x |
| stgsen | 64 | 909 ns | 3.70 µs | 4.07x |
| slapmt | 128 | 89 ns | 330 ns | 3.73x |
| dlasdt | 128 | 5 ns | 17 ns | 3.54x |
| sorcsd2by1 | 128 | 34 ns | 120 ns | 3.52x |
| slasdt | 128 | 4 ns | 15 ns | 3.48x |
| clapmr | 128 | 103 ns | 335 ns | 3.27x |
| dlapmt | 128 | 109 ns | 344 ns | 3.15x |
| dlapmr | 128 | 108 ns | 336 ns | 3.11x |
| sggsvd3 | 64 | 560.88 µs | 1.69 ms | 3.01x |
| clagtm | 128 | 3 ns | 9 ns | 2.94x |
| dlagtm | 128 | 3 ns | 9 ns | 2.91x |
| dposvxx | 128 | 115.81 µs | 332.96 µs | 2.88x |
| zlapmr | 128 | 117 ns | 337 ns | 2.87x |
| slarrv | 128 | 703 ns | 2.00 µs | 2.85x |
| zlapmt | 128 | 119 ns | 337 ns | 2.82x |
| zlagtm | 128 | 4 ns | 10 ns | 2.81x |
| clapmt | 128 | 121 ns | 336 ns | 2.78x |
| dsb2st_kernels | 128 | 1.35 µs | 3.73 µs | 2.77x |
| ssbgvd | 64 | 123.15 µs | 331.00 µs | 2.69x |
| clarrv | 128 | 752 ns | 2.00 µs | 2.67x |
| sgbbrd | 64 | 105.67 µs | 279.76 µs | 2.65x |
| claqp3rk | 128 | 15 ns | 39 ns | 2.59x |
| ssbgvx | 64 | 122.82 µs | 317.85 µs | 2.59x |
| sskewsyr2 | 1000 | 180.68 µs | 466.11 µs | 2.58x |

## Fastest relative to Fortran

| routine | n | Fortran | Rust | ratio |
|---|---:|---:|---:|---:|
| slarmm | 128 | 8 ns | 0 ns | 0.06x |
| claed7 | 128 | 199.32 µs | 17.90 µs | 0.09x |
| dlarmm | 128 | 8 ns | 1 ns | 0.10x |
| slartgp | 128 | 18 ns | 2 ns | 0.13x |
| slapy2 | 128 | 13 ns | 2 ns | 0.13x |
| dlartgp | 128 | 20 ns | 3 ns | 0.13x |
| zla_gerfsx_extended | 128 | 36.23 ms | 5.09 ms | 0.14x |
| zla_porfsx_extended | 128 | 38.86 ms | 5.56 ms | 0.14x |
| zla_herfsx_extended | 128 | 36.30 ms | 5.43 ms | 0.15x |
| zla_syrfsx_extended | 128 | 36.57 ms | 5.54 ms | 0.15x |
| scabs1 | 100000 | 1 ns | 0 ns | 0.15x |
| slartgs | 128 | 16 ns | 3 ns | 0.17x |
| cla_porfsx_extended | 128 | 26.33 ms | 4.44 ms | 0.17x |
| dlapy2 | 128 | 13 ns | 2 ns | 0.17x |
| cla_gerfsx_extended | 128 | 24.03 ms | 4.28 ms | 0.18x |
| cla_syrfsx_extended | 128 | 23.89 ms | 4.32 ms | 0.18x |
| cla_herfsx_extended | 128 | 23.91 ms | 4.44 ms | 0.19x |
| dlaed7 | 128 | 6.31 µs | 1.19 µs | 0.19x |
| slapy3 | 128 | 11 ns | 2 ns | 0.20x |
| zla_gbrfsx_extended | 128 | 5.00 ms | 1.02 ms | 0.20x |
| claic1 | 128 | 30 ns | 6 ns | 0.21x |
| slaed7 | 128 | 4.97 µs | 1.08 µs | 0.22x |
| cla_gbrfsx_extended | 128 | 3.28 ms | 737.48 µs | 0.23x |
| dcabs1 | 100000 | 1 ns | 0 ns | 0.23x |
| zladiv | 128 | 21 ns | 5 ns | 0.24x |

## Not compared

