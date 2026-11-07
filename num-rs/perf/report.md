# num-rs against NumPy

806 cases compared of 806. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.20**; num-rs is faster in 546 cases, slower in 260.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| bitwise | 16 | 1.17 | left_shift by 3 1000000 (1.01) |
| broadcast | 9 | 1.82 | where (1000,1000) vs scalar (0.96) |
| creation | 12 | 0.43 | diag 1000 from vector (0.07) |
| datetime | 9 | 0.28 | datetime64 + timedelta64 (0.13) |
| elementwise | 165 | 0.81 | cbrt 100000 (0.06) |
| fft | 33 | 1.35 | fftshift 1000x1000 (0.29) |
| linalg | 69 | 1.58 | einsum i,i-> 1000000 (0.05) |
| logic | 42 | 1.35 | array_equal 100000 (0.14) |
| ma | 39 | 1.89 | exp 1000000 masked (0.34) |
| manipulation | 45 | 0.77 | pad constant 100000 (0.07) |
| nanfuncs | 40 | 2.35 | nanmax axis1 1000x1000 (0.46) |
| numerics | 7 | 0.71 | convolve 100000 x 6 full (0.30) |
| polynomial | 30 | 1.25 | polynomial.polyvander deg 10, 100000 (0.09) |
| random | 77 | 1.37 | default_rng binomial n 10 100000 (0.53) |
| reductions | 102 | 1.44 | cumsum int64 1000000 (0.17) |
| sets | 13 | 0.60 | isin 1000000 in 1000 (0.09) |
| sorting | 28 | 0.82 | argsort random 1000000 (0.12) |
| statistics | 22 | 1.86 | digitize 100000 into 100 bins (0.48) |
| strings | 38 | 2.03 | strings.str_len 100000 (0.40) |
| windows | 10 | 1.01 | kaiser 100000 (0.15) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| einsum i,i-> 1000000 | 186.0 us | 3.63 ms | 0.05 |
| cbrt 100000 | 44.5 us | 700.3 us | 0.06 |
| pad constant 100000 | 15.7 us | 236.1 us | 0.07 |
| pad reflect 100000 | 16.4 us | 240.4 us | 0.07 |
| cbrt 1000000 | 477.5 us | 6.99 ms | 0.07 |
| diag 1000 from vector | 54.3 us | 782.4 us | 0.07 |
| identity 1000 | 54.2 us | 777.6 us | 0.07 |
| eye 1000 | 54.5 us | 776.9 us | 0.07 |
| astype int64 from f64 1000000 | 193.9 us | 2.54 ms | 0.08 |
| astype int64 from f64 100000 | 19.5 us | 251.8 us | 0.08 |
| einsum i,j->ij 1000 | 237.9 us | 2.91 ms | 0.08 |
| pad edge 256x256 | 18.8 us | 228.3 us | 0.08 |
| polynomial.polyvander deg 10, 100000 | 300.6 us | 3.50 ms | 0.09 |
| isin 1000000 in 1000 | 1.71 ms | 19.63 ms | 0.09 |
| isin invert 100000 in 1000 | 173.5 us | 1.97 ms | 0.09 |
| isin 100000 in 1000 | 174.5 us | 1.96 ms | 0.09 |
| resize 100000 -> 300000 | 30.7 us | 332.0 us | 0.09 |
| arctan 100000 | 51.8 us | 540.1 us | 0.10 |
| column_stack 2x100000 | 34.4 us | 356.8 us | 0.10 |
| sin f32 1000000 | 281.4 us | 2.85 ms | 0.10 |
| sin f32 100000 | 28.2 us | 285.5 us | 0.10 |
| arctan 1000000 | 536.3 us | 5.34 ms | 0.10 |
| kron 32x32 | 418.2 us | 4.06 ms | 0.10 |
| cbrt 1000 | 748 ns | 7.0 us | 0.11 |
| tan 100000 | 66.0 us | 562.8 us | 0.12 |
| meshgrid 1000x1000 | 166.2 us | 1.40 ms | 0.12 |
| tan 1000000 | 665.2 us | 5.56 ms | 0.12 |
| argsort random 1000000 | 2.11 ms | 17.27 ms | 0.12 |
| tanh 100000 | 59.0 us | 465.2 us | 0.13 |
| tanh 1000000 | 600.5 us | 4.62 ms | 0.13 |
| datetime64 + timedelta64 | 29.6 us | 226.8 us | 0.13 |
| datetime64 - timedelta64 | 29.6 us | 226.6 us | 0.13 |
| log10 100000 | 43.2 us | 325.7 us | 0.13 |
| chebvander deg 10, 100000 | 503.4 us | 3.77 ms | 0.13 |
| timedelta64 add | 29.0 us | 212.7 us | 0.14 |
| datetime64 - datetime64 | 29.4 us | 211.3 us | 0.14 |
| arctan2 100000 | 107.6 us | 754.7 us | 0.14 |
| array_equal 100000 | 8.3 us | 58.0 us | 0.14 |
| datetime64 less | 30.0 us | 208.6 us | 0.14 |
| log10 1000000 | 476.1 us | 3.26 ms | 0.15 |
| arctan2 1000000 | 1.12 ms | 7.52 ms | 0.15 |
| array_equal 1000000 | 84.5 us | 555.5 us | 0.15 |
| kaiser 100000 | 1.99 ms | 12.91 ms | 0.15 |
| arctan 1000 | 842 ns | 5.4 us | 0.16 |
| log f32 1000000 | 180.7 us | 1.15 ms | 0.16 |
| log f32 100000 | 18.2 us | 115.1 us | 0.16 |
| cumsum int64 1000000 | 207.3 us | 1.24 ms | 0.17 |
| tan 1000 | 940 ns | 5.6 us | 0.17 |
| log1p 1000000 | 498.6 us | 2.84 ms | 0.18 |
| arctan2 1000 | 1.4 us | 7.6 us | 0.18 |
| tanh 1000 | 876 ns | 4.6 us | 0.19 |
| kaiser 1000000 | 24.46 ms | 129.10 ms | 0.19 |
| log1p 100000 | 54.1 us | 284.5 us | 0.19 |
| argsort int64 1000000 | 1.76 ms | 9.02 ms | 0.19 |
| argmax axis1 1000x1000 | 71.6 us | 358.8 us | 0.20 |
| average 1000000 | 107.9 us | 538.2 us | 0.20 |
| argmax axis1 256x256 | 5.4 us | 26.0 us | 0.21 |
| norm matrix 1-norm 1000x1000 | 188.0 us | 908.9 us | 0.21 |
| sort int64 1000000 | 716.8 us | 3.39 ms | 0.21 |
| log10 1000 | 722 ns | 3.3 us | 0.22 |
| sinh 100000 | 66.1 us | 297.5 us | 0.22 |
| sinh 1000000 | 661.8 us | 2.97 ms | 0.22 |
| append 2x1000000 | 190.5 us | 820.5 us | 0.23 |
| median axis1 256x256 | 85.2 us | 349.5 us | 0.24 |
| expm1 100000 | 55.6 us | 225.7 us | 0.25 |
| argpartition 1000000 | 981.7 us | 3.91 ms | 0.25 |
| expm1 1000000 | 570.7 us | 2.22 ms | 0.26 |
| inner vectors 1000000 | 359.9 us | 1.37 ms | 0.26 |
| log2 1000000 | 470.7 us | 1.78 ms | 0.26 |
| log1p 1000 | 765 ns | 2.9 us | 0.27 |
| log2 100000 | 48.0 us | 179.3 us | 0.27 |
| average 100000 | 13.5 us | 49.9 us | 0.27 |
| log 100000 | 43.6 us | 159.4 us | 0.27 |
| std axis0 1000x1000 | 438.0 us | 1.57 ms | 0.28 |
| fftshift 1000x1000 | 124.4 us | 430.6 us | 0.29 |
| nonzero 1000000 | 2.00 ms | 6.90 ms | 0.29 |
| log 1000000 | 463.3 us | 1.59 ms | 0.29 |
| einsum ij,j->i 1000x1000 | 188.3 us | 637.4 us | 0.30 |
| arange 1000000 | 181.2 us | 599.7 us | 0.30 |
| chebval deg 20, 100000 | 892.4 us | 2.95 ms | 0.30 |
| convolve 100000 x 6 full | 74.0 us | 243.8 us | 0.30 |
| argsort int64 100000 | 243.6 us | 793.1 us | 0.31 |
| exp2 1000000 | 389.4 us | 1.25 ms | 0.31 |
| unique_counts 100000 ints | 281.3 us | 903.6 us | 0.31 |
| legval deg 20, 100000 | 1.34 ms | 4.26 ms | 0.31 |
| sinh 1000 | 942 ns | 3.0 us | 0.32 |
| exp2 100000 | 39.7 us | 125.8 us | 0.32 |
| angle c128 100000 | 270.5 us | 822.6 us | 0.33 |
| sort f32 1000000 | 602.2 us | 1.83 ms | 0.33 |
| angle c128 1000000 | 2.69 ms | 8.04 ms | 0.33 |
| cumsum int64 100000 | 21.2 us | 63.1 us | 0.34 |
| exp 1000000 masked | 1.04 ms | 3.07 ms | 0.34 |
| std axis0 256x256 | 36.8 us | 108.0 us | 0.34 |
| exp f32 1000000 | 245.2 us | 702.8 us | 0.35 |
| datetime64 astype M | 310.1 us | 881.8 us | 0.35 |
| exp f32 100000 | 24.4 us | 69.3 us | 0.35 |
| Legendre call deg 5, 100000 | 310.6 us | 849.5 us | 0.37 |
| expm1 1000 | 850 ns | 2.3 us | 0.37 |
| Chebyshev call deg 5, 100000 | 234.1 us | 623.2 us | 0.38 |
| is_busday | 63.7 us | 169.0 us | 0.38 |
| hermval deg 20, 100000 | 1.08 ms | 2.87 ms | 0.38 |
| strings.str_len 100000 | 53.2 us | 134.4 us | 0.40 |
| sort f32 100000 | 74.1 us | 181.7 us | 0.41 |
| argsort axis1 256x256 | 174.1 us | 425.6 us | 0.41 |
| rint 1000000 | 102.1 us | 247.9 us | 0.41 |
| log2 1000 | 764 ns | 1.8 us | 0.42 |
| Hermite call deg 5, 100000 | 263.8 us | 628.1 us | 0.42 |
| log 1000 | 690 ns | 1.6 us | 0.42 |
| rint 100000 | 11.0 us | 25.0 us | 0.44 |
| triu 1000x1000 | 617.6 us | 1.40 ms | 0.44 |
| tril 1000x1000 | 619.7 us | 1.40 ms | 0.44 |
| nanmax axis1 1000x1000 | 141.8 us | 310.7 us | 0.46 |
| correlate 100000 x 101 same | 2.65 ms | 5.55 ms | 0.48 |
| correlate 100000 x 101 valid | 2.65 ms | 5.55 ms | 0.48 |
| digitize 100000 into 100 bins | 454.7 us | 942.4 us | 0.48 |
| digitize 1000000 into 100 bins | 4.55 ms | 9.41 ms | 0.48 |
| einsum ij->j 1000x1000 | 187.8 us | 386.5 us | 0.49 |
| median axis1 1000x1000 | 2.04 ms | 4.05 ms | 0.50 |
| roll axis1 1000x1000 | 112.5 us | 220.6 us | 0.51 |
| polynomial.polyval deg 20, 100000 | 564.9 us | 1.10 ms | 0.51 |
| fftshift 1000000 | 99.1 us | 193.0 us | 0.51 |
| logspace 100000 | 302.9 us | 589.2 us | 0.51 |
| concatenate axis1 2x256x256 | 14.4 us | 28.1 us | 0.51 |
| sort axis0 1000x1000 | 2.52 ms | 4.84 ms | 0.52 |
| geomspace 100000 | 315.6 us | 596.5 us | 0.53 |
| default_rng binomial n 10 100000 | 1.96 ms | 3.70 ms | 0.53 |
| exp2 1000 | 682 ns | 1.3 us | 0.53 |
| default_rng binomial n 10 1000000 | 19.60 ms | 36.92 ms | 0.53 |
| tri 1000 | 412.5 us | 776.4 us | 0.53 |
| hstack 2x256x256 | 15.0 us | 28.2 us | 0.53 |
| unique_inverse 100000 ints | 486.4 us | 903.5 us | 0.54 |
| default_rng binomial n 10 1000 | 20.1 us | 37.2 us | 0.54 |
| vdot vectors 1000000 | 356.1 us | 655.3 us | 0.54 |
| tile 256x256 x (2,2) | 36.3 us | 66.2 us | 0.55 |
| strings.equal 100000 | 136.9 us | 249.3 us | 0.55 |
| polynomial.polyfit deg 5, 10000 | 352.2 us | 613.6 us | 0.57 |
| strings.zfill 100000 | 449.7 us | 781.2 us | 0.58 |
| chebfit deg 5, 10000 | 357.5 us | 614.0 us | 0.58 |
| sort axis1 1000x1000 | 1.81 ms | 3.03 ms | 0.60 |
| RandomState binomial 1000000 | 20.21 ms | 33.53 ms | 0.60 |
| setdiff1d 100000 | 2.15 ms | 3.53 ms | 0.61 |
| strings.less 100000 | 153.1 us | 250.1 us | 0.61 |
| timedelta64 floor_divide | 49.3 us | 80.3 us | 0.61 |
| sort 1000 | 2.0 us | 3.2 us | 0.61 |
| fmod 1000000 | 1.13 ms | 1.79 ms | 0.63 |
| sort int64 100000 | 229.9 us | 361.4 us | 0.64 |
| matmul matrix-vector 1000x1000 | 343.4 us | 537.6 us | 0.64 |
| Polynomial call deg 5, 100000 | 179.0 us | 275.6 us | 0.65 |
| bincount weighted 1000000 | 794.8 us | 1.21 ms | 0.66 |
| argmin axis0 1000x1000 | 497.8 us | 758.3 us | 0.66 |
| mean axis1 1000x1000 | 115.0 us | 175.1 us | 0.66 |
| histogram weighted 1000000 100 bins | 4.61 ms | 6.86 ms | 0.67 |
| strings.not_equal 100000 | 168.1 us | 249.7 us | 0.67 |
| take_along_axis 256x256 | 121.0 us | 175.9 us | 0.69 |
| isnan 100000 | 6.7 us | 9.5 us | 0.70 |
| isnan 1000000 | 70.2 us | 98.1 us | 0.72 |
| absolute 1000000 masked | 689.3 us | 961.4 us | 0.72 |
| strings.greater_equal 100000 | 183.0 us | 250.8 us | 0.73 |
| Polynomial call deg 5, 1000000 | 2.19 ms | 2.98 ms | 0.74 |
| exp 1000000 | 432.1 us | 582.0 us | 0.74 |
| true_divide int64 1000000 | 557.2 us | 750.0 us | 0.74 |
| power 1000 | 2.0 us | 2.8 us | 0.74 |
| exp 100000 | 43.8 us | 58.8 us | 0.74 |
| rfft2 1024x1024 | 2.20 ms | 2.93 ms | 0.75 |
| default_rng binomial n 1000 1000000 | 24.56 ms | 32.61 ms | 0.75 |
| transpose copy 64x64 | 1.1 us | 1.4 us | 0.76 |
| default_rng binomial n 1000 100000 | 2.47 ms | 3.26 ms | 0.76 |
| floor 1000000 masked | 689.3 us | 904.2 us | 0.76 |
| max f32 1000000 | 27.5 us | 36.0 us | 0.76 |
| default_rng binomial n 1000 1000 | 25.1 us | 32.9 us | 0.76 |
| outer 1000 | 300.7 us | 392.6 us | 0.77 |
| irfft 1048576 | 4.59 ms | 5.98 ms | 0.77 |
| roots deg 100 | 1.76 ms | 2.29 ms | 0.77 |
| multiply c128 100000 | 23.5 us | 30.5 us | 0.77 |
| true_divide int64 100000 | 56.0 us | 72.9 us | 0.77 |
| sort random 1000000 | 1.09 ms | 1.42 ms | 0.77 |
| trace 1000x1000 | 1.1 us | 1.5 us | 0.77 |
| fmod 1000 | 1.4 us | 1.8 us | 0.78 |
| all 100000 | 7.9 us | 10.1 us | 0.78 |
| average weighted 1000000 | 364.9 us | 465.3 us | 0.78 |
| multiply c128 1000000 | 268.9 us | 341.4 us | 0.79 |
| any 100000 | 7.9 us | 10.0 us | 0.79 |
| nancumsum 1000000 | 2.58 ms | 3.25 ms | 0.80 |
| concatenate 1000000 masked | 230.7 us | 286.8 us | 0.80 |
| max int64 100000 | 4.1 us | 5.1 us | 0.81 |
| isfinite 100000 | 7.8 us | 9.6 us | 0.81 |
| isfinite 1000000 | 77.3 us | 94.8 us | 0.81 |
| convolve 100000 x 101 same | 2.68 ms | 3.26 ms | 0.82 |
| add 1000000 | 100.3 us | 121.6 us | 0.83 |
| multiply 1000000 | 100.2 us | 121.1 us | 0.83 |
| strings.center 100000 | 476.8 us | 575.3 us | 0.83 |
| all 1000000 | 85.2 us | 101.0 us | 0.84 |
| rfft2 256x256 | 123.8 us | 145.8 us | 0.85 |
| fmod 100000 | 151.8 us | 178.0 us | 0.85 |
| any 1000000 | 86.0 us | 100.3 us | 0.86 |
| not_equal 1000000 | 101.9 us | 118.2 us | 0.86 |
| less_equal 1000000 | 102.1 us | 118.1 us | 0.87 |
| fft axis1 256x256 | 119.2 us | 136.0 us | 0.88 |
| equal 1000000 | 102.3 us | 116.3 us | 0.88 |
| RandomState poisson 1000000 | 35.04 ms | 39.36 ms | 0.89 |
| max f32 100000 | 2.6 us | 2.9 us | 0.90 |
| chebfit deg 10, 1000 | 104.5 us | 116.3 us | 0.90 |
| std axis1 1000x1000 | 567.7 us | 629.8 us | 0.90 |
| argsort 1000000 | 4.58 ms | 5.07 ms | 0.90 |
| add f32 1000000 | 54.1 us | 59.9 us | 0.90 |
| multiply f32 1000000 | 54.6 us | 60.0 us | 0.91 |
| interp 100000 in 1000 | 837.0 us | 905.0 us | 0.92 |
| rfftn 64x64x64 | 664.6 us | 715.4 us | 0.93 |
| unique 1000000 ints | 9.95 ms | 10.69 ms | 0.93 |
| fft c128 1048576 | 10.42 ms | 11.17 ms | 0.93 |
| diff n=2 1000000 | 196.1 us | 209.7 us | 0.94 |
| irfft 65536 | 228.1 us | 243.6 us | 0.94 |
| greater 1000000 | 127.0 us | 135.3 us | 0.94 |
| strings.endswith 100000 | 165.8 us | 175.7 us | 0.94 |
| less_equal 100000 | 11.2 us | 11.8 us | 0.94 |
| diff 1000000 | 97.6 us | 103.3 us | 0.95 |
| isinf 1000000 | 83.0 us | 87.7 us | 0.95 |
| floor_divide int64 1000000 | 1.28 ms | 1.36 ms | 0.95 |
| rfft 65536 | 202.3 us | 213.3 us | 0.95 |
| rfft 100000 | 392.5 us | 413.7 us | 0.95 |
| flipud copy 1000x1000 | 104.9 us | 110.5 us | 0.95 |
| greater 100000 | 11.2 us | 11.8 us | 0.95 |
| equal 100000 | 11.2 us | 11.8 us | 0.95 |
| median 100000 | 84.0 us | 88.2 us | 0.95 |
| cos 1000000 | 6.43 ms | 6.75 ms | 0.95 |
| conjugate c128 100000 | 22.0 us | 23.0 us | 0.95 |
| not_equal 100000 | 11.2 us | 11.7 us | 0.96 |
| minimum 100000 | 15.4 us | 16.1 us | 0.96 |
| sum axis0 1000x1000 masked | 585.3 us | 611.3 us | 0.96 |
| where (1000,1000) vs scalar | 376.0 us | 392.5 us | 0.96 |
| log 1000000 masked | 3.00 ms | 3.13 ms | 0.96 |
| isinf 100000 | 8.5 us | 8.8 us | 0.96 |
| take 100000 of 1000000 | 66.5 us | 69.1 us | 0.96 |
| cos 100000 | 659.2 us | 684.2 us | 0.96 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.37 ms | 0.96 |
| ifft c128 1048576 | 11.12 ms | 11.47 ms | 0.97 |
| cholesky 64 | 17.6 us | 18.2 us | 0.97 |
| cumsum 1000000 | 2.25 ms | 2.32 ms | 0.97 |
| maximum int64 1000000 | 142.8 us | 146.5 us | 0.97 |
| maximum int64 100000 | 15.9 us | 16.3 us | 0.98 |
| max int64 1000000 | 50.9 us | 52.2 us | 0.98 |
| convolve 10000 x 10000 full | 35.32 ms | 36.16 ms | 0.98 |
| argmax int64 100000 | 5.0 us | 5.1 us | 0.98 |
| nanargmax 1000000 | 498.9 us | 509.2 us | 0.98 |
| nanargmin 1000000 | 499.4 us | 507.8 us | 0.98 |
| multiply scalar 1000000 | 96.4 us | 97.9 us | 0.98 |
| maximum 100000 | 16.0 us | 16.2 us | 0.99 |
| floor_divide int64 100000 | 129.2 us | 131.1 us | 0.99 |
| std axis1 256x256 | 43.8 us | 44.3 us | 0.99 |
| extract 1000000 | 388.9 us | 393.3 us | 0.99 |
| copy 100000 | 9.9 us | 10.0 us | 0.99 |
| nanstd 1000000 | 1.57 ms | 1.59 ms | 0.99 |
| default_rng poisson lam 100 100000 | 2.23 ms | 2.25 ms | 0.99 |
| cos 1000 | 6.8 us | 6.8 us | 0.99 |
| take 100000 of 1000000 axis0 1000x1000 | 46.27 ms | 46.67 ms | 0.99 |
| default_rng poisson lam 100 1000000 | 22.34 ms | 22.51 ms | 0.99 |
| prod 1000000 | 532.1 us | 535.6 us | 0.99 |
| rfft 1048576 | 4.00 ms | 4.02 ms | 0.99 |
| divide f32 1000000 | 71.1 us | 71.4 us | 1.00 |
| add c128 100000 | 22.6 us | 22.7 us | 1.00 |

## bitwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bitwise_and 100000 | 16.6 us | 16.3 us | 1.02 |
| bitwise_and 1000000 | 168.3 us | 147.8 us | 1.14 |
| bitwise_and bool 1000000 | 21.7 us | 20.5 us | 1.06 |
| bitwise_count 100000 | 27.0 us | 16.9 us | 1.59 |
| bitwise_count 1000000 | 269.3 us | 168.1 us | 1.60 |
| bitwise_or 100000 | 16.5 us | 16.1 us | 1.03 |
| bitwise_or 1000000 | 150.9 us | 144.5 us | 1.04 |
| bitwise_xor 100000 | 16.5 us | 16.2 us | 1.02 |
| bitwise_xor 1000000 | 146.2 us | 144.0 us | 1.02 |
| invert 100000 | 10.8 us | 10.2 us | 1.06 |
| invert 1000000 | 95.6 us | 94.7 us | 1.01 |
| left_shift by 3 100000 | 11.0 us | 10.1 us | 1.08 |
| left_shift by 3 1000000 | 96.3 us | 95.5 us | 1.01 |
| packbits 1000000 | 692.0 us | 297.7 us | 2.32 |
| right_shift by 3 100000 | 11.4 us | 10.3 us | 1.11 |
| right_shift by 3 1000000 | 107.6 us | 95.9 us | 1.12 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 206.3 us | 107.3 us | 1.92 |
| add (1000,1000)+(1000,1) | 254.6 us | 99.1 us | 2.57 |
| add (256,256)+(256,) | 13.2 us | 6.0 us | 2.21 |
| divide (1000,1000)/(1000,) | 235.3 us | 189.5 us | 1.24 |
| maximum (1000,1000),(1000,) | 188.9 us | 112.3 us | 1.68 |
| multiply (1000,1)*(1,1000) | 334.3 us | 54.2 us | 6.17 |
| multiply scalar 1000000 | 96.4 us | 97.9 us | 0.98 |
| subtract (1000,1000)-(1000,) | 194.5 us | 116.5 us | 1.67 |
| where (1000,1000) vs scalar | 376.0 us | 392.5 us | 0.96 |

## creation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| arange 1000000 | 181.2 us | 599.7 us | 0.30 |
| diag 1000 from vector | 54.3 us | 782.4 us | 0.07 |
| eye 1000 | 54.5 us | 776.9 us | 0.07 |
| full 1000000 | 91.6 us | 49.0 us | 1.87 |
| geomspace 100000 | 315.6 us | 596.5 us | 0.53 |
| identity 1000 | 54.2 us | 777.6 us | 0.07 |
| linspace 1000000 | 302.3 us | 117.7 us | 2.57 |
| logspace 100000 | 302.9 us | 589.2 us | 0.51 |
| meshgrid 1000x1000 | 166.2 us | 1.40 ms | 0.12 |
| ones 1000000 | 91.8 us | 49.0 us | 1.87 |
| tri 1000 | 412.5 us | 776.4 us | 0.53 |
| vander 100000 x 5 | 1.71 ms | 702.4 us | 2.44 |

## datetime

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| datetime64 + timedelta64 | 29.6 us | 226.8 us | 0.13 |
| datetime64 - datetime64 | 29.4 us | 211.3 us | 0.14 |
| datetime64 - timedelta64 | 29.6 us | 226.6 us | 0.13 |
| datetime64 astype M | 310.1 us | 881.8 us | 0.35 |
| datetime64 less | 30.0 us | 208.6 us | 0.14 |
| is_busday | 63.7 us | 169.0 us | 0.38 |
| timedelta64 abs | 20.4 us | 7.0 us | 2.90 |
| timedelta64 add | 29.0 us | 212.7 us | 0.14 |
| timedelta64 floor_divide | 49.3 us | 80.3 us | 0.61 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 360 ns | 68 ns | 5.34 |
| absolute 100000 | 11.3 us | 10.1 us | 1.12 |
| absolute 1000000 | 103.3 us | 102.5 us | 1.01 |
| absolute f32 100000 | 4.2 us | 3.1 us | 1.36 |
| absolute f32 1000000 | 55.6 us | 51.0 us | 1.09 |
| add 1000 | 356 ns | 102 ns | 3.51 |
| add 100000 | 11.2 us | 10.5 us | 1.06 |
| add 1000000 | 100.3 us | 121.6 us | 0.83 |
| add astype f32 1000000 | 80.2 us | 74.4 us | 1.08 |
| add c128 100000 | 22.6 us | 22.7 us | 1.00 |
| add c128 1000000 | 287.8 us | 269.5 us | 1.07 |
| add f32 100000 | 4.3 us | 3.7 us | 1.18 |
| add f32 1000000 | 54.1 us | 59.9 us | 0.90 |
| add int64 100000 | 11.1 us | 10.5 us | 1.05 |
| add int64 1000000 | 102.9 us | 94.9 us | 1.08 |
| add scalar 1000 | 468 ns | 112 ns | 4.19 |
| add scalar 100000 | 10.8 us | 10.1 us | 1.06 |
| add scalar 1000000 | 96.3 us | 94.0 us | 1.02 |
| angle c128 100000 | 270.5 us | 822.6 us | 0.33 |
| angle c128 1000000 | 2.69 ms | 8.04 ms | 0.33 |
| arctan 1000 | 842 ns | 5.4 us | 0.16 |
| arctan 100000 | 51.8 us | 540.1 us | 0.10 |
| arctan 1000000 | 536.3 us | 5.34 ms | 0.10 |
| arctan2 1000 | 1.4 us | 7.6 us | 0.18 |
| arctan2 100000 | 107.6 us | 754.7 us | 0.14 |
| arctan2 1000000 | 1.12 ms | 7.52 ms | 0.15 |
| astype f64 from int64 100000 | 19.3 us | 12.1 us | 1.60 |
| astype f64 from int64 1000000 | 190.6 us | 116.8 us | 1.63 |
| astype int64 from f64 100000 | 19.5 us | 251.8 us | 0.08 |
| astype int64 from f64 1000000 | 193.9 us | 2.54 ms | 0.08 |
| cbrt 1000 | 748 ns | 7.0 us | 0.11 |
| cbrt 100000 | 44.5 us | 700.3 us | 0.06 |
| cbrt 1000000 | 477.5 us | 6.99 ms | 0.07 |
| ceil 1000 | 352 ns | 69 ns | 5.09 |
| ceil 100000 | 11.0 us | 10.0 us | 1.10 |
| ceil 1000000 | 102.1 us | 94.5 us | 1.08 |
| clip 1000 | 1.5 us | 80 ns | 18.21 |
| clip 100000 | 21.4 us | 10.3 us | 2.08 |
| clip 1000000 | 205.3 us | 97.2 us | 2.11 |
| clip int64 1000 | 2.4 us | 97 ns | 24.60 |
| clip int64 100000 | 40.5 us | 10.4 us | 3.88 |
| conjugate c128 100000 | 22.0 us | 23.0 us | 0.95 |
| conjugate c128 1000000 | 288.6 us | 253.4 us | 1.14 |
| copy 100000 | 9.9 us | 10.0 us | 0.99 |
| copy 1000000 | 94.7 us | 93.9 us | 1.01 |
| copysign 1000 | 585 ns | 106 ns | 5.49 |
| copysign 100000 | 28.7 us | 16.3 us | 1.76 |
| copysign 1000000 | 286.1 us | 144.5 us | 1.98 |
| cos 1000 | 6.8 us | 6.8 us | 0.99 |
| cos 100000 | 659.2 us | 684.2 us | 0.96 |
| cos 1000000 | 6.43 ms | 6.75 ms | 0.95 |
| divide 1000 | 471 ns | 233 ns | 2.02 |
| divide 100000 | 20.6 us | 19.5 us | 1.05 |
| divide 1000000 | 192.8 us | 183.4 us | 1.05 |
| divide f32 100000 | 7.8 us | 7.0 us | 1.12 |
| divide f32 1000000 | 71.1 us | 71.4 us | 1.00 |
| exp 1000 | 701 ns | 601 ns | 1.17 |
| exp 100000 | 43.8 us | 58.8 us | 0.74 |
| exp 1000000 | 432.1 us | 582.0 us | 0.74 |
| exp f32 100000 | 24.4 us | 69.3 us | 0.35 |
| exp f32 1000000 | 245.2 us | 702.8 us | 0.35 |
| exp2 1000 | 682 ns | 1.3 us | 0.53 |
| exp2 100000 | 39.7 us | 125.8 us | 0.32 |
| exp2 1000000 | 389.4 us | 1.25 ms | 0.31 |
| expm1 1000 | 850 ns | 2.3 us | 0.37 |
| expm1 100000 | 55.6 us | 225.7 us | 0.25 |
| expm1 1000000 | 570.7 us | 2.22 ms | 0.26 |
| floor 1000 | 349 ns | 78 ns | 4.46 |
| floor 100000 | 11.0 us | 10.0 us | 1.09 |
| floor 1000000 | 102.1 us | 94.4 us | 1.08 |
| floor_divide 1000 | 4.8 us | 3.1 us | 1.57 |
| floor_divide 100000 | 453.6 us | 299.9 us | 1.51 |
| floor_divide 1000000 | 4.51 ms | 3.04 ms | 1.48 |
| floor_divide int64 100000 | 129.2 us | 131.1 us | 0.99 |
| floor_divide int64 1000000 | 1.28 ms | 1.36 ms | 0.95 |
| fmod 1000 | 1.4 us | 1.8 us | 0.78 |
| fmod 100000 | 151.8 us | 178.0 us | 0.85 |
| fmod 1000000 | 1.13 ms | 1.79 ms | 0.63 |
| hypot 1000 | 2.8 us | 2.5 us | 1.14 |
| hypot 100000 | 263.1 us | 245.4 us | 1.07 |
| hypot 1000000 | 2.55 ms | 2.50 ms | 1.02 |
| isnan 1000000 | 70.2 us | 98.1 us | 0.72 |
| log 1000 | 690 ns | 1.6 us | 0.42 |
| log 100000 | 43.6 us | 159.4 us | 0.27 |
| log 1000000 | 463.3 us | 1.59 ms | 0.29 |
| log f32 100000 | 18.2 us | 115.1 us | 0.16 |
| log f32 1000000 | 180.7 us | 1.15 ms | 0.16 |
| log10 1000 | 722 ns | 3.3 us | 0.22 |
| log10 100000 | 43.2 us | 325.7 us | 0.13 |
| log10 1000000 | 476.1 us | 3.26 ms | 0.15 |
| log1p 1000 | 765 ns | 2.9 us | 0.27 |
| log1p 100000 | 54.1 us | 284.5 us | 0.19 |
| log1p 1000000 | 498.6 us | 2.84 ms | 0.18 |
| log2 1000 | 764 ns | 1.8 us | 0.42 |
| log2 100000 | 48.0 us | 179.3 us | 0.27 |
| log2 1000000 | 470.7 us | 1.78 ms | 0.26 |
| maximum 1000 | 358 ns | 110 ns | 3.25 |
| maximum 100000 | 16.0 us | 16.2 us | 0.99 |
| maximum 1000000 | 155.3 us | 142.7 us | 1.09 |
| maximum f32 100000 | 7.6 us | 7.0 us | 1.08 |
| maximum f32 1000000 | 72.1 us | 71.0 us | 1.02 |
| maximum int64 100000 | 15.9 us | 16.3 us | 0.98 |
| maximum int64 1000000 | 142.8 us | 146.5 us | 0.97 |
| minimum 1000 | 345 ns | 110 ns | 3.12 |
| minimum 100000 | 15.4 us | 16.1 us | 0.96 |
| minimum 1000000 | 147.0 us | 144.0 us | 1.02 |
| mod 1000 | 4.3 us | 2.8 us | 1.54 |
| mod 100000 | 404.4 us | 273.5 us | 1.48 |
| mod 1000000 | 4.09 ms | 2.76 ms | 1.48 |
| multiply 1000 | 353 ns | 101 ns | 3.48 |
| multiply 100000 | 11.2 us | 10.5 us | 1.07 |
| multiply 1000000 | 100.2 us | 121.1 us | 0.83 |
| multiply c128 100000 | 23.5 us | 30.5 us | 0.77 |
| multiply c128 1000000 | 268.9 us | 341.4 us | 0.79 |
| multiply f32 100000 | 4.3 us | 3.7 us | 1.15 |
| multiply f32 1000000 | 54.6 us | 60.0 us | 0.91 |
| multiply int64 100000 | 14.7 us | 12.7 us | 1.15 |
| multiply int64 1000000 | 139.4 us | 123.6 us | 1.13 |
| negative 1000 | 312 ns | 68 ns | 4.59 |
| negative 100000 | 10.1 us | 10.0 us | 1.01 |
| negative 1000000 | 96.4 us | 95.1 us | 1.01 |
| power 1000 | 2.0 us | 2.8 us | 0.74 |
| power 100000 | 165.6 us | 154.1 us | 1.07 |
| power 1000000 | 1.64 ms | 857.8 us | 1.92 |
| power arrays 1000000 | 980.2 us | 845.9 us | 1.16 |
| reciprocal 1000 | 639 ns | 210 ns | 3.04 |
| reciprocal 100000 | 37.0 us | 18.8 us | 1.97 |
| reciprocal 1000000 | 371.9 us | 185.5 us | 2.00 |
| remainder int64 100000 | 127.5 us | 110.3 us | 1.16 |
| remainder int64 1000000 | 1.27 ms | 1.14 ms | 1.11 |
| rint 1000 | 339 ns | 289 ns | 1.17 |
| rint 100000 | 11.0 us | 25.0 us | 0.44 |
| rint 1000000 | 102.1 us | 247.9 us | 0.41 |
| sign 1000 | 602 ns | 122 ns | 4.95 |
| sign 100000 | 30.7 us | 11.0 us | 2.80 |
| sign 1000000 | 340.0 us | 128.6 us | 2.64 |
| sin 1000 | 6.8 us | 3.5 us | 1.94 |
| sin 100000 | 661.9 us | 344.9 us | 1.92 |
| sin 1000000 | 6.50 ms | 3.42 ms | 1.90 |
| sin f32 100000 | 28.2 us | 285.5 us | 0.10 |
| sin f32 1000000 | 281.4 us | 2.85 ms | 0.10 |
| sinh 1000 | 942 ns | 3.0 us | 0.32 |
| sinh 100000 | 66.1 us | 297.5 us | 0.22 |
| sinh 1000000 | 661.8 us | 2.97 ms | 0.22 |
| sqrt 1000 | 968 ns | 363 ns | 2.67 |
| sqrt 100000 | 70.5 us | 34.2 us | 2.06 |
| sqrt 1000000 | 707.6 us | 357.3 us | 1.98 |
| sqrt f32 100000 | 20.5 us | 10.3 us | 1.99 |
| sqrt f32 1000000 | 210.0 us | 104.2 us | 2.02 |
| square 1000 | 353 ns | 70 ns | 5.05 |
| square 100000 | 10.9 us | 10.2 us | 1.07 |
| square 1000000 | 102.9 us | 94.9 us | 1.08 |
| square int64 100000 | 11.3 us | 10.6 us | 1.07 |
| square int64 1000000 | 111.4 us | 110.8 us | 1.00 |
| subtract 1000 | 349 ns | 104 ns | 3.36 |
| subtract 100000 | 16.9 us | 16.1 us | 1.05 |
| subtract 1000000 | 151.1 us | 144.3 us | 1.05 |
| tan 1000 | 940 ns | 5.6 us | 0.17 |
| tan 100000 | 66.0 us | 562.8 us | 0.12 |
| tan 1000000 | 665.2 us | 5.56 ms | 0.12 |
| tanh 1000 | 876 ns | 4.6 us | 0.19 |
| tanh 100000 | 59.0 us | 465.2 us | 0.13 |
| tanh 1000000 | 600.5 us | 4.62 ms | 0.13 |
| true_divide int64 100000 | 56.0 us | 72.9 us | 0.77 |
| true_divide int64 1000000 | 557.2 us | 750.0 us | 0.74 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.5 us | 3.8 us | 1.71 |
| fft 100000 | 658.7 us | 468.7 us | 1.41 |
| fft 1024 | 6.4 us | 3.6 us | 1.77 |
| fft 1048576 | 12.17 ms | 6.51 ms | 1.87 |
| fft 65536 | 383.1 us | 243.4 us | 1.57 |
| fft axis0 256x256 | 336.1 us | 133.7 us | 2.51 |
| fft axis1 256x256 | 119.2 us | 136.0 us | 0.88 |
| fft c128 1024 | 6.0 us | 3.4 us | 1.79 |
| fft c128 1048576 | 10.42 ms | 11.17 ms | 0.93 |
| fft c128 65536 | 373.2 us | 304.7 us | 1.22 |
| fft prime 10007 | 320.0 us | 297.0 us | 1.08 |
| fft2 1000x1000 | 5.71 ms | 3.69 ms | 1.55 |
| fft2 256x256 | 498.8 us | 236.4 us | 2.11 |
| fft2 64x64 | 19.4 us | 11.5 us | 1.68 |
| fftfreq 1000000 | 567.8 us | 147.5 us | 3.85 |
| fftn 32x32x32 | 244.5 us | 141.4 us | 1.73 |
| fftn 64x64x64 | 4.77 ms | 1.26 ms | 3.78 |
| fftshift 1000000 | 99.1 us | 193.0 us | 0.51 |
| fftshift 1000x1000 | 124.4 us | 430.6 us | 0.29 |
| ifft 1024 | 7.5 us | 3.7 us | 2.03 |
| ifft 65536 | 442.9 us | 322.6 us | 1.37 |
| ifft c128 1048576 | 11.12 ms | 11.47 ms | 0.97 |
| ifft2 256x256 | 516.4 us | 237.2 us | 2.18 |
| irfft 1048576 | 4.59 ms | 5.98 ms | 0.77 |
| irfft 65536 | 228.1 us | 243.6 us | 0.94 |
| rfft 100000 | 392.5 us | 413.7 us | 0.95 |
| rfft 1024 | 4.5 us | 3.0 us | 1.50 |
| rfft 1048576 | 4.00 ms | 4.02 ms | 0.99 |
| rfft 65536 | 202.3 us | 213.3 us | 0.95 |
| rfft2 1024x1024 | 2.20 ms | 2.93 ms | 0.75 |
| rfft2 256x256 | 123.8 us | 145.8 us | 0.85 |
| rfftfreq 1000000 | 234.4 us | 52.6 us | 4.45 |
| rfftn 64x64x64 | 664.6 us | 715.4 us | 0.93 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 918.9 us | 771.8 us | 1.19 |
| cholesky 512 | 7.37 ms | 4.43 ms | 1.66 |
| cholesky 64 | 17.6 us | 18.2 us | 0.97 |
| det 256 | 1.47 ms | 659.3 us | 2.23 |
| det 512 | 9.91 ms | 4.11 ms | 2.41 |
| det 64 | 26.0 us | 21.2 us | 1.23 |
| dot 256 | 3.45 ms | 516.3 us | 6.68 |
| dot vectors 1000000 | 361.6 us | 187.6 us | 1.93 |
| eig 128 | 2.09 ms | 1.84 ms | 1.13 |
| eig 256 | 14.58 ms | 9.30 ms | 1.57 |
| eig 64 | 307.5 us | 268.0 us | 1.15 |
| eigh 128 | 1.09 ms | 750.2 us | 1.45 |
| eigh 256 | 7.56 ms | 4.49 ms | 1.68 |
| eigh 512 | 60.20 ms | 30.76 ms | 1.96 |
| eigh 64 | 155.5 us | 146.4 us | 1.06 |
| eigvals 128 | 1.00 ms | 733.0 us | 1.37 |
| eigvalsh 256 | 2.73 ms | 2.22 ms | 1.23 |
| einsum i,i-> 1000000 | 186.0 us | 3.63 ms | 0.05 |
| einsum i,j->ij 1000 | 237.9 us | 2.91 ms | 0.08 |
| einsum ij,j->i 1000x1000 | 188.3 us | 637.4 us | 0.30 |
| einsum ij,jk->ik 128 | 311.2 us | 143.4 us | 2.17 |
| einsum ij,jk->ik 256 | 2.39 ms | 509.4 us | 4.69 |
| einsum ij->j 1000x1000 | 187.8 us | 386.5 us | 0.49 |
| einsum trace ii 1000 | 1.3 us | 685 ns | 1.94 |
| inner vectors 1000000 | 359.9 us | 1.37 ms | 0.26 |
| inv 128 | 705.7 us | 431.4 us | 1.64 |
| inv 256 | 5.21 ms | 2.54 ms | 2.05 |
| inv 512 | 39.12 ms | 19.61 ms | 2.00 |
| inv 64 | 92.6 us | 70.8 us | 1.31 |
| kron 32x32 | 418.2 us | 4.06 ms | 0.10 |
| lstsq 1000x100 | 3.83 ms | 1.84 ms | 2.08 |
| lstsq 200x50 | 256.0 us | 234.8 us | 1.09 |
| matmul 1024 | 210.88 ms | 15.15 ms | 13.92 |
| matmul 128 | 391.2 us | 135.1 us | 2.90 |
| matmul 256 | 3.41 ms | 497.1 us | 6.86 |
| matmul 512 | 26.89 ms | 2.19 ms | 12.27 |
| matmul 64 | 50.3 us | 20.4 us | 2.47 |
| matmul f32 256 | 3.40 ms | 446.5 us | 7.61 |
| matmul matrix-vector 1000x1000 | 343.4 us | 537.6 us | 0.64 |
| matrix_power 256 ^5 | 10.66 ms | 1.46 ms | 7.29 |
| matrix_power 64 ^8 | 150.8 us | 66.5 us | 2.27 |
| matrix_rank 128 | 705.4 us | 461.9 us | 1.53 |
| norm 1000 | 1.0 us | 188 ns | 5.45 |
| norm 100000 | 36.5 us | 18.0 us | 2.02 |
| norm 1000000 | 357.4 us | 178.0 us | 2.01 |
| norm matrix 1-norm 1000x1000 | 188.0 us | 908.9 us | 0.21 |
| norm matrix 2-norm 256x256 | 8.19 ms | 3.61 ms | 2.27 |
| norm matrix 256x256 | 23.9 us | 10.3 us | 2.33 |
| outer 1000 | 300.7 us | 392.6 us | 0.77 |
| pinv 128 | 3.26 ms | 1.53 ms | 2.13 |
| pinv 256 | 31.19 ms | 9.51 ms | 3.28 |
| pinv 64 | 376.2 us | 298.0 us | 1.26 |
| qr 256 | 6.63 ms | 3.56 ms | 1.86 |
| qr 512 | 56.82 ms | 25.05 ms | 2.27 |
| qr 64 | 88.6 us | 64.2 us | 1.38 |
| slogdet 256 | 1.34 ms | 675.6 us | 1.98 |
| solve 1024 | 77.51 ms | 31.33 ms | 2.47 |
| solve 128 | 189.0 us | 132.1 us | 1.43 |
| solve 256 | 1.38 ms | 705.6 us | 1.95 |
| solve 512 | 9.91 ms | 4.17 ms | 2.38 |
| solve 64 | 28.2 us | 24.0 us | 1.18 |
| svd 128 | 2.09 ms | 1.32 ms | 1.59 |
| svd 256 | 17.70 ms | 8.84 ms | 2.00 |
| svd 64 | 302.8 us | 261.2 us | 1.16 |
| svdvals 256 | 8.22 ms | 3.66 ms | 2.25 |
| svdvals 512 | 77.22 ms | 25.00 ms | 3.09 |
| tensordot axes=1 256 | 3.47 ms | 534.2 us | 6.49 |
| trace 1000x1000 | 1.1 us | 1.5 us | 0.77 |
| vdot vectors 1000000 | 356.1 us | 655.3 us | 0.54 |

## logic

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| all 100000 | 7.9 us | 10.1 us | 0.78 |
| all 1000000 | 85.2 us | 101.0 us | 0.84 |
| allclose 100000 | 107.0 us | 94.7 us | 1.13 |
| allclose 1000000 | 1.28 ms | 954.1 us | 1.34 |
| array_equal 100000 | 8.3 us | 58.0 us | 0.14 |
| array_equal 1000000 | 84.5 us | 555.5 us | 0.15 |
| equal 1000 | 308 ns | 128 ns | 2.40 |
| equal 100000 | 11.2 us | 11.8 us | 0.95 |
| equal 1000000 | 102.3 us | 116.3 us | 0.88 |
| greater 1000 | 306 ns | 128 ns | 2.39 |
| greater 100000 | 11.2 us | 11.8 us | 0.95 |
| greater 1000000 | 127.0 us | 135.3 us | 0.94 |
| isclose 100000 | 115.3 us | 77.0 us | 1.50 |
| isclose 1000000 | 2.06 ms | 764.5 us | 2.70 |
| isfinite 1000 | 316 ns | 117 ns | 2.70 |
| isfinite 100000 | 7.8 us | 9.6 us | 0.81 |
| isfinite 1000000 | 77.3 us | 94.8 us | 0.81 |
| isinf 1000 | 330 ns | 109 ns | 3.02 |
| isinf 100000 | 8.5 us | 8.8 us | 0.96 |
| isinf 1000000 | 83.0 us | 87.7 us | 0.95 |
| isnan 1000 | 304 ns | 118 ns | 2.58 |
| isnan 100000 | 6.7 us | 9.5 us | 0.70 |
| less_equal 1000 | 301 ns | 135 ns | 2.23 |
| less_equal 100000 | 11.2 us | 11.8 us | 0.94 |
| less_equal 1000000 | 102.1 us | 118.1 us | 0.87 |
| logical_and 1000 | 275 ns | 46 ns | 5.91 |
| logical_and 100000 | 1.7 us | 1.2 us | 1.43 |
| logical_and 1000000 | 21.6 us | 21.0 us | 1.03 |
| logical_not 1000 | 240 ns | 34 ns | 6.98 |
| logical_not 100000 | 1.4 us | 854 ns | 1.67 |
| logical_not 1000000 | 14.3 us | 13.1 us | 1.10 |
| logical_or 1000 | 275 ns | 46 ns | 5.98 |
| logical_or 100000 | 1.7 us | 1.3 us | 1.32 |
| logical_or 1000000 | 21.8 us | 20.9 us | 1.04 |
| logical_xor 1000 | 260 ns | 45 ns | 5.75 |
| logical_xor 100000 | 1.5 us | 1.1 us | 1.34 |
| logical_xor 1000000 | 21.7 us | 20.8 us | 1.05 |
| nan_to_num 1000000 | 885.9 us | 392.8 us | 2.26 |
| not_equal 1000 | 303 ns | 129 ns | 2.36 |
| not_equal 100000 | 11.2 us | 11.7 us | 0.96 |
| not_equal 1000000 | 101.9 us | 118.2 us | 0.86 |
| where 3 arrays 1000000 | 338.9 us | 237.7 us | 1.43 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000000 masked | 689.3 us | 961.4 us | 0.72 |
| add 100000 masked | 76.9 us | 15.9 us | 4.84 |
| add 1000000 masked | 667.1 us | 165.1 us | 4.04 |
| anom 1000000 masked | 1.77 ms | 940.5 us | 1.88 |
| argmax 1000000 masked | 559.4 us | 254.9 us | 2.19 |
| average 1000000 masked | 967.0 us | 395.3 us | 2.45 |
| compressed 1000000 masked | 608.7 us | 475.6 us | 1.28 |
| concatenate 1000000 masked | 230.7 us | 286.8 us | 0.80 |
| count 1000000 masked | 188.0 us | 117.6 us | 1.60 |
| cumsum 1000000 masked | 5.64 ms | 1.84 ms | 3.07 |
| divide 1000000 masked | 1.93 ms | 1.87 ms | 1.03 |
| exp 1000000 masked | 1.04 ms | 3.07 ms | 0.34 |
| filled 1000000 masked | 470.5 us | 195.3 us | 2.41 |
| floor 1000000 masked | 689.3 us | 904.2 us | 0.76 |
| greater 1000000 masked | 494.0 us | 378.7 us | 1.30 |
| log 1000000 masked | 3.00 ms | 3.13 ms | 0.96 |
| masked_greater 1000000 | 2.80 ms | 761.0 us | 3.67 |
| masked_invalid 1000000 | 2.83 ms | 179.0 us | 15.79 |
| max 1000000 masked | 549.6 us | 254.7 us | 2.16 |
| maximum 1000000 masked | 2.01 ms | 1.95 ms | 1.03 |
| mean 100000 masked | 82.9 us | 35.4 us | 2.34 |
| mean 1000000 masked | 766.5 us | 384.1 us | 2.00 |
| mean axis1 1000x1000 masked | 836.8 us | 385.6 us | 2.17 |
| median 1000000 masked | 7.06 ms | 1.28 ms | 5.53 |
| min 1000000 masked | 549.9 us | 258.2 us | 2.13 |
| multiply 1000000 masked | 735.0 us | 171.2 us | 4.29 |
| ptp 1000000 masked | 1.10 ms | 509.7 us | 2.16 |
| sin 1000000 masked | 6.80 ms | 6.79 ms | 1.00 |
| sort 1000000 masked | 22.90 ms | 10.72 ms | 2.14 |
| sqrt 100000 masked | 242.5 us | 166.4 us | 1.46 |
| sqrt 1000000 masked | 2.40 ms | 1.67 ms | 1.43 |
| std 1000000 masked | 3.13 ms | 1.87 ms | 1.68 |
| std axis0 1000x1000 masked | 2.87 ms | 2.81 ms | 1.02 |
| subtract 1000000 masked | 709.6 us | 171.5 us | 4.14 |
| sum 100000 masked | 61.3 us | 26.3 us | 2.33 |
| sum 1000000 masked | 576.7 us | 278.6 us | 2.07 |
| sum axis0 1000x1000 masked | 585.3 us | 611.3 us | 0.96 |
| var 100000 masked | 349.1 us | 120.8 us | 2.89 |
| var 1000000 masked | 3.09 ms | 1.88 ms | 1.64 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| append 2x1000000 | 190.5 us | 820.5 us | 0.23 |
| boolean mask 1000000 | 576.9 us | 324.3 us | 1.78 |
| broadcast_to copy 1000 -> 1000x1000 | 61.4 us | 56.6 us | 1.08 |
| column_stack 2x100000 | 34.4 us | 356.8 us | 0.10 |
| concatenate 2x1000 | 492 ns | 133 ns | 3.71 |
| concatenate 2x1000000 | 190.2 us | 188.7 us | 1.01 |
| concatenate axis0 2x256x256 | 12.4 us | 12.1 us | 1.02 |
| concatenate axis1 2x256x256 | 14.4 us | 28.1 us | 0.51 |
| extract 1000000 | 388.9 us | 393.3 us | 0.99 |
| flatnonzero 1000000 | 2.00 ms | 546.6 us | 3.66 |
| flatten transposed 1000x1000 | 429.9 us | 378.7 us | 1.14 |
| flip 1000000 | 186.0 us | 99.1 us | 1.88 |
| flipud copy 1000x1000 | 104.9 us | 110.5 us | 0.95 |
| hstack 2x256x256 | 15.0 us | 28.2 us | 0.53 |
| nonzero 1000000 | 2.00 ms | 6.90 ms | 0.29 |
| pad constant 100000 | 15.7 us | 236.1 us | 0.07 |
| pad edge 256x256 | 18.8 us | 228.3 us | 0.08 |
| pad reflect 100000 | 16.4 us | 240.4 us | 0.07 |
| repeat 100000 x 5 | 111.2 us | 100.6 us | 1.11 |
| repeat axis0 256x256 x 3 | 16.9 us | 16.9 us | 1.00 |
| repeat axis1 256x256 x 3 | 51.0 us | 44.0 us | 1.16 |
| reshape copy 1000x1000 -> 500x2000 | 425.0 us | 387.6 us | 1.10 |
| resize 100000 -> 300000 | 30.7 us | 332.0 us | 0.09 |
| roll 100000 | 13.5 us | 10.1 us | 1.34 |
| roll 1000000 | 99.1 us | 94.6 us | 1.05 |
| roll axis1 1000x1000 | 112.5 us | 220.6 us | 0.51 |
| rot90 copy 1000x1000 | 424.9 us | 375.4 us | 1.13 |
| stack 2x100000 | 20.9 us | 20.1 us | 1.04 |
| stack 2x1000000 | 192.6 us | 187.9 us | 1.03 |
| swapaxes copy 1000x1000 | 424.7 us | 378.5 us | 1.12 |
| take 100000 of 1000000 | 66.5 us | 69.1 us | 0.96 |
| take 100000 of 1000000 axis0 1000x1000 | 46.27 ms | 46.67 ms | 0.99 |
| take_along_axis 256x256 | 121.0 us | 175.9 us | 0.69 |
| tile 1000 x 100 | 6.7 us | 5.1 us | 1.31 |
| tile 256x256 x (2,2) | 36.3 us | 66.2 us | 0.55 |
| transpose copy 1000x1000 | 424.6 us | 380.1 us | 1.12 |
| transpose copy 1024x1024 | 5.56 ms | 1.09 ms | 5.09 |
| transpose copy 256x256 | 58.1 us | 35.6 us | 1.63 |
| transpose copy 64x64 | 1.1 us | 1.4 us | 0.76 |
| tril 1000x1000 | 619.7 us | 1.40 ms | 0.44 |
| triu 1000x1000 | 617.6 us | 1.40 ms | 0.44 |
| vstack 2x256x256 | 13.1 us | 12.1 us | 1.08 |
| where 1000 | 1.5 us | 491 ns | 3.00 |
| where 100000 | 37.8 us | 37.0 us | 1.02 |
| where 1000000 | 397.9 us | 385.5 us | 1.03 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanargmax 1000 | 4.1 us | 498 ns | 8.12 |
| nanargmax 100000 | 52.8 us | 51.7 us | 1.02 |
| nanargmax 1000000 | 498.9 us | 509.2 us | 0.98 |
| nanargmin 1000 | 4.0 us | 497 ns | 8.09 |
| nanargmin 100000 | 52.9 us | 50.9 us | 1.04 |
| nanargmin 1000000 | 499.4 us | 507.8 us | 0.98 |
| nancumsum 1000 | 4.6 us | 1.1 us | 4.38 |
| nancumsum 100000 | 258.9 us | 99.9 us | 2.59 |
| nancumsum 1000000 | 2.58 ms | 3.25 ms | 0.80 |
| nanmax 1000 | 1.7 us | 89 ns | 18.60 |
| nanmax 100000 | 6.0 us | 4.6 us | 1.31 |
| nanmax 1000000 | 53.1 us | 47.6 us | 1.12 |
| nanmax axis1 1000x1000 | 141.8 us | 310.7 us | 0.46 |
| nanmean 1000 | 5.8 us | 623 ns | 9.23 |
| nanmean 100000 | 79.4 us | 39.7 us | 2.00 |
| nanmean 1000000 | 712.9 us | 379.8 us | 1.88 |
| nanmean axis0 1000x1000 | 703.8 us | 395.7 us | 1.78 |
| nanmean axis1 1000x1000 | 750.1 us | 380.2 us | 1.97 |
| nanmedian 1000 | 8.6 us | 3.1 us | 2.79 |
| nanmedian 100000 | 295.4 us | 142.3 us | 2.08 |
| nanmedian 1000000 | 2.62 ms | 1.38 ms | 1.90 |
| nanmin 1000 | 1.7 us | 90 ns | 18.42 |
| nanmin 100000 | 6.0 us | 4.6 us | 1.32 |
| nanmin 1000000 | 54.8 us | 47.7 us | 1.15 |
| nanpercentile 100000 | 573.5 us | 147.3 us | 3.89 |
| nanprod 1000 | 3.1 us | 744 ns | 4.11 |
| nanprod 100000 | 98.5 us | 73.1 us | 1.35 |
| nanprod 1000000 | 971.5 us | 725.1 us | 1.34 |
| nanstd 1000 | 13.1 us | 1.3 us | 9.90 |
| nanstd 100000 | 173.6 us | 82.1 us | 2.12 |
| nanstd 1000000 | 1.57 ms | 1.59 ms | 0.99 |
| nanstd axis0 1000x1000 | 1.62 ms | 1.58 ms | 1.03 |
| nansum 1000 | 2.7 us | 259 ns | 10.40 |
| nansum 100000 | 56.5 us | 27.0 us | 2.10 |
| nansum 1000000 | 520.4 us | 258.0 us | 2.02 |
| nansum axis0 1000x1000 | 510.8 us | 261.0 us | 1.96 |
| nansum axis1 1000x1000 | 547.8 us | 252.8 us | 2.17 |
| nanvar 1000 | 12.6 us | 1.3 us | 9.76 |
| nanvar 100000 | 171.8 us | 82.3 us | 2.09 |
| nanvar 1000000 | 1.59 ms | 1.55 ms | 1.03 |

## numerics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| convolve 10000 x 10000 full | 35.32 ms | 36.16 ms | 0.98 |
| convolve 100000 x 101 same | 2.68 ms | 3.26 ms | 0.82 |
| convolve 100000 x 6 full | 74.0 us | 243.8 us | 0.30 |
| correlate 100000 x 101 same | 2.65 ms | 5.55 ms | 0.48 |
| correlate 100000 x 101 valid | 2.65 ms | 5.55 ms | 0.48 |
| interp 100000 in 1000 | 837.0 us | 905.0 us | 0.92 |
| trapezoid 1000000 | 491.6 us | 285.3 us | 1.72 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| Chebyshev call deg 5, 100000 | 234.1 us | 623.2 us | 0.38 |
| Chebyshev call deg 5, 1000000 | 6.91 ms | 6.21 ms | 1.11 |
| Hermite call deg 5, 100000 | 263.8 us | 628.1 us | 0.42 |
| Legendre call deg 5, 100000 | 310.6 us | 849.5 us | 0.37 |
| Polynomial call deg 5, 100000 | 179.0 us | 275.6 us | 0.65 |
| Polynomial call deg 5, 1000000 | 2.19 ms | 2.98 ms | 0.74 |
| chebfit deg 10, 1000 | 104.5 us | 116.3 us | 0.90 |
| chebfit deg 5, 10000 | 357.5 us | 614.0 us | 0.58 |
| chebval deg 20, 100000 | 892.4 us | 2.95 ms | 0.30 |
| chebvander deg 10, 100000 | 503.4 us | 3.77 ms | 0.13 |
| hermval deg 20, 100000 | 1.08 ms | 2.87 ms | 0.38 |
| legval deg 20, 100000 | 1.34 ms | 4.26 ms | 0.31 |
| polyder deg 100 | 2.1 us | 112 ns | 18.53 |
| polydiv deg 100 by deg 20 | 538.4 us | 1.1 us | 477.74 |
| polyfit deg 10, 100000 | 11.95 ms | 6.87 ms | 1.74 |
| polyfit deg 3, 1000 | 54.7 us | 25.5 us | 2.14 |
| polyfit deg 5, 10000 | 637.7 us | 265.2 us | 2.40 |
| polyint deg 100 | 2.2 us | 176 ns | 12.52 |
| polymul deg 100 x deg 100 | 14.2 us | 774 ns | 18.35 |
| polynomial.polyfit deg 5, 10000 | 352.2 us | 613.6 us | 0.57 |
| polynomial.polyval deg 20, 100000 | 564.9 us | 1.10 ms | 0.51 |
| polynomial.polyvander deg 10, 100000 | 300.6 us | 3.50 ms | 0.09 |
| polyval deg 20, 100000 | 656.7 us | 589.6 us | 1.11 |
| polyval deg 20, 1000000 | 6.15 ms | 5.85 ms | 1.05 |
| polyval deg 5, 1000 | 6.3 us | 1.2 us | 5.32 |
| polyval deg 5, 100000 | 196.4 us | 111.5 us | 1.76 |
| polyval deg 5, 1000000 | 1.90 ms | 1.12 ms | 1.70 |
| roots deg 100 | 1.76 ms | 2.29 ms | 0.77 |
| roots deg 20 | 39.5 us | 29.3 us | 1.35 |
| roots deg 50 | 210.8 us | 162.5 us | 1.30 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState beta 1000000 | 36.64 ms | 32.47 ms | 1.13 |
| RandomState binomial 1000000 | 20.21 ms | 33.53 ms | 0.60 |
| RandomState exponential 1000000 | 7.11 ms | 5.81 ms | 1.22 |
| RandomState gamma 1000000 | 18.43 ms | 15.80 ms | 1.17 |
| RandomState normal 1000000 | 10.03 ms | 8.48 ms | 1.18 |
| RandomState permutation 100000 | 889.8 us | 512.6 us | 1.74 |
| RandomState poisson 1000000 | 35.04 ms | 39.36 ms | 0.89 |
| RandomState rand 1000 | 3.2 us | 2.1 us | 1.54 |
| RandomState rand 1000000 | 2.94 ms | 2.06 ms | 1.43 |
| RandomState randint 1000000 | 2.49 ms | 1.64 ms | 1.52 |
| RandomState randn 1000000 | 9.44 ms | 8.15 ms | 1.16 |
| RandomState shuffle 100000 | 867.8 us | 699.3 us | 1.24 |
| RandomState uniform 1000000 | 3.52 ms | 2.07 ms | 1.70 |
| default_rng beta 1000 | 27.3 us | 20.6 us | 1.32 |
| default_rng beta 100000 | 2.67 ms | 2.04 ms | 1.31 |
| default_rng beta 1000000 | 26.68 ms | 20.55 ms | 1.30 |
| default_rng binomial n 10 1000 | 20.1 us | 37.2 us | 0.54 |
| default_rng binomial n 10 100000 | 1.96 ms | 3.70 ms | 0.53 |
| default_rng binomial n 10 1000000 | 19.60 ms | 36.92 ms | 0.53 |
| default_rng binomial n 1000 1000 | 25.1 us | 32.9 us | 0.76 |
| default_rng binomial n 1000 100000 | 2.47 ms | 3.26 ms | 0.76 |
| default_rng binomial n 1000 1000000 | 24.56 ms | 32.61 ms | 0.75 |
| default_rng chisquare 1000000 | 13.64 ms | 11.39 ms | 1.20 |
| default_rng choice weighted 100000 of 100 | 2.82 ms | 434.2 us | 6.49 |
| default_rng choice with replacement 100000 of 1000 | 162.0 us | 141.3 us | 1.15 |
| default_rng choice without replacement 1000 of 1000000 | 11.8 us | 6.6 us | 1.80 |
| default_rng exponential 1000 | 4.2 us | 2.2 us | 1.93 |
| default_rng exponential 100000 | 376.8 us | 208.1 us | 1.81 |
| default_rng exponential 1000000 | 3.76 ms | 2.08 ms | 1.81 |
| default_rng gamma 1000 | 14.4 us | 11.2 us | 1.29 |
| default_rng gamma 100000 | 1.39 ms | 1.06 ms | 1.30 |
| default_rng gamma 1000000 | 13.83 ms | 11.08 ms | 1.25 |
| default_rng geometric 1000000 | 7.64 ms | 5.60 ms | 1.36 |
| default_rng gumbel 1000000 | 9.37 ms | 7.68 ms | 1.22 |
| default_rng hypergeometric 1000000 | 47.22 ms | 43.13 ms | 1.09 |
| default_rng integers 1000 | 3.5 us | 1.5 us | 2.39 |
| default_rng integers 100000 | 160.7 us | 142.2 us | 1.13 |
| default_rng integers 1000000 | 1.58 ms | 1.42 ms | 1.12 |
| default_rng laplace 1000000 | 10.48 ms | 4.64 ms | 2.26 |
| default_rng logistic 1000000 | 5.49 ms | 4.52 ms | 1.21 |
| default_rng lognormal 1000 | 11.5 us | 8.8 us | 1.31 |
| default_rng lognormal 100000 | 1.11 ms | 865.4 us | 1.28 |
| default_rng lognormal 1000000 | 11.07 ms | 8.64 ms | 1.28 |
| default_rng negative_binomial 1000000 | 46.90 ms | 34.00 ms | 1.38 |
| default_rng normal 1000 | 8.4 us | 5.4 us | 1.57 |
| default_rng normal 100000 | 817.7 us | 531.3 us | 1.54 |
| default_rng normal 1000000 | 8.24 ms | 5.31 ms | 1.55 |
| default_rng pareto 1000000 | 11.50 ms | 9.55 ms | 1.20 |
| default_rng permutation 100000 | 755.2 us | 529.5 us | 1.43 |
| default_rng permutation 1000000 | 7.86 ms | 5.08 ms | 1.55 |
| default_rng poisson lam 100 1000 | 22.8 us | 22.7 us | 1.00 |
| default_rng poisson lam 100 100000 | 2.23 ms | 2.25 ms | 0.99 |
| default_rng poisson lam 100 1000000 | 22.34 ms | 22.51 ms | 0.99 |
| default_rng poisson lam 5 1000 | 31.0 us | 22.4 us | 1.39 |
| default_rng poisson lam 5 100000 | 3.05 ms | 2.19 ms | 1.40 |
| default_rng poisson lam 5 1000000 | 30.36 ms | 21.81 ms | 1.39 |
| default_rng random 1000 | 2.8 us | 1.1 us | 2.56 |
| default_rng random 100000 | 241.4 us | 104.7 us | 2.31 |
| default_rng random 1000000 | 2.40 ms | 1.06 ms | 2.27 |
| default_rng random float32 1000000 | 1.36 ms | 706.4 us | 1.92 |
| default_rng rayleigh 1000000 | 4.11 ms | 2.32 ms | 1.77 |
| default_rng shuffle 100000 | 727.8 us | 523.2 us | 1.39 |
| default_rng shuffle 1000000 | 7.06 ms | 4.99 ms | 1.41 |
| default_rng standard_cauchy 1000000 | 15.43 ms | 10.43 ms | 1.48 |
| default_rng standard_exponential 1000 | 3.7 us | 2.1 us | 1.72 |
| default_rng standard_exponential 100000 | 327.5 us | 206.5 us | 1.59 |
| default_rng standard_exponential 1000000 | 3.30 ms | 2.07 ms | 1.59 |
| default_rng standard_gamma 1000000 | 24.83 ms | 22.37 ms | 1.11 |
| default_rng standard_normal 1000 | 7.6 us | 5.2 us | 1.46 |
| default_rng standard_normal 100000 | 719.5 us | 513.2 us | 1.40 |
| default_rng standard_normal 1000000 | 7.15 ms | 4.98 ms | 1.44 |
| default_rng standard_normal float32 1000000 | 6.97 ms | 5.35 ms | 1.30 |
| default_rng standard_t 1000000 | 21.62 ms | 15.91 ms | 1.36 |
| default_rng uniform 1000 | 3.5 us | 1.2 us | 2.94 |
| default_rng uniform 100000 | 250.8 us | 115.2 us | 2.18 |
| default_rng uniform 1000000 | 2.50 ms | 1.15 ms | 2.17 |
| default_rng weibull 1000000 | 9.70 ms | 8.63 ms | 1.12 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 1000 | 900 ns | 191 ns | 4.71 |
| any 100000 | 7.9 us | 10.0 us | 0.79 |
| any 1000000 | 86.0 us | 100.3 us | 0.86 |
| argmax 1000 | 188 ns | 98 ns | 1.91 |
| argmax 100000 | 6.6 us | 4.4 us | 1.50 |
| argmax 1000000 | 66.9 us | 49.3 us | 1.36 |
| argmax axis1 1000x1000 | 71.6 us | 358.8 us | 0.20 |
| argmax axis1 256x256 | 5.4 us | 26.0 us | 0.21 |
| argmax int64 100000 | 5.0 us | 5.1 us | 0.98 |
| argmax int64 1000000 | 54.3 us | 51.8 us | 1.05 |
| argmin 1000 | 185 ns | 97 ns | 1.90 |
| argmin 100000 | 6.4 us | 4.5 us | 1.42 |
| argmin 1000000 | 63.7 us | 56.5 us | 1.13 |
| argmin axis0 1000x1000 | 497.8 us | 758.3 us | 0.66 |
| argmin axis0 256x256 | 66.9 us | 63.6 us | 1.05 |
| average 1000 | 1.7 us | 394 ns | 4.27 |
| average 100000 | 13.5 us | 49.9 us | 0.27 |
| average 1000000 | 107.9 us | 538.2 us | 0.20 |
| average weighted 1000000 | 364.9 us | 465.3 us | 0.78 |
| count_nonzero 1000 | 432 ns | 98 ns | 4.43 |
| count_nonzero 100000 | 25.3 us | 13.8 us | 1.84 |
| count_nonzero 1000000 | 291.8 us | 149.6 us | 1.95 |
| cumprod 1000 | 2.6 us | 956 ns | 2.70 |
| cumprod 100000 | 212.2 us | 96.7 us | 2.20 |
| cumprod 1000000 | 2.11 ms | 1.32 ms | 1.60 |
| cumsum 1000 | 2.6 us | 776 ns | 3.35 |
| cumsum 100000 | 224.9 us | 78.5 us | 2.86 |
| cumsum 1000000 | 2.25 ms | 2.32 ms | 0.97 |
| cumsum axis0 1000x1000 | 2.16 ms | 1.65 ms | 1.30 |
| cumsum axis0 256x256 | 510.7 us | 100.2 us | 5.10 |
| cumsum axis1 1000x1000 | 2.14 ms | 651.0 us | 3.29 |
| cumsum axis1 256x256 | 143.0 us | 41.8 us | 3.42 |
| cumsum f32 100000 | 216.5 us | 56.5 us | 3.83 |
| cumsum f32 1000000 | 2.15 ms | 551.2 us | 3.90 |
| cumsum int64 100000 | 21.2 us | 63.1 us | 0.34 |
| cumsum int64 1000000 | 207.3 us | 1.24 ms | 0.17 |
| diff 1000 | 1.2 us | 181 ns | 6.38 |
| diff 100000 | 11.9 us | 10.7 us | 1.11 |
| diff 1000000 | 97.6 us | 103.3 us | 0.95 |
| diff n=2 1000000 | 196.1 us | 209.7 us | 0.94 |
| max 1000 | 400 ns | 98 ns | 4.07 |
| max 100000 | 5.2 us | 4.4 us | 1.18 |
| max 1000000 | 54.6 us | 49.2 us | 1.11 |
| max axis0 1000x1000 | 104.9 us | 74.5 us | 1.41 |
| max axis0 256x256 | 8.7 us | 4.7 us | 1.83 |
| max axis1 1000x1000 | 102.9 us | 62.2 us | 1.66 |
| max axis1 256x256 | 14.8 us | 4.4 us | 3.35 |
| max f32 100000 | 2.6 us | 2.9 us | 0.90 |
| max f32 1000000 | 27.5 us | 36.0 us | 0.76 |
| max int64 100000 | 4.1 us | 5.1 us | 0.81 |
| max int64 1000000 | 50.9 us | 52.2 us | 0.98 |
| mean 1000 | 1.2 us | 96 ns | 12.71 |
| mean 100000 | 13.5 us | 6.3 us | 2.16 |
| mean 1000000 | 109.5 us | 64.7 us | 1.69 |
| mean axis0 1000x1000 | 78.0 us | 65.8 us | 1.18 |
| mean axis0 256x256 | 8.4 us | 4.4 us | 1.93 |
| mean axis1 1000x1000 | 115.0 us | 175.1 us | 0.66 |
| mean axis1 256x256 | 10.6 us | 9.6 us | 1.11 |
| median 1000 | 6.0 us | 3.1 us | 1.95 |
| median 100000 | 84.0 us | 88.2 us | 0.95 |
| median axis1 1000x1000 | 2.04 ms | 4.05 ms | 0.50 |
| median axis1 256x256 | 85.2 us | 349.5 us | 0.24 |
| min 1000 | 399 ns | 98 ns | 4.09 |
| min 100000 | 5.2 us | 4.4 us | 1.18 |
| min 1000000 | 54.5 us | 49.1 us | 1.11 |
| min axis0 1000x1000 | 104.7 us | 74.1 us | 1.41 |
| min axis0 256x256 | 8.7 us | 4.8 us | 1.83 |
| prod 1000 | 881 ns | 580 ns | 1.52 |
| prod 100000 | 53.7 us | 53.3 us | 1.01 |
| prod 1000000 | 532.1 us | 535.6 us | 0.99 |
| ptp 1000 | 1.4 us | 336 ns | 4.14 |
| ptp 100000 | 10.8 us | 9.2 us | 1.18 |
| ptp 1000000 | 104.8 us | 99.7 us | 1.05 |
| ptp axis0 1000x1000 | 206.8 us | 171.2 us | 1.21 |
| ptp axis0 256x256 | 18.9 us | 9.5 us | 1.98 |
| std 1000 | 4.4 us | 334 ns | 13.17 |
| std 100000 | 49.2 us | 34.0 us | 1.45 |
| std 1000000 | 409.1 us | 336.4 us | 1.22 |
| std axis0 1000x1000 | 438.0 us | 1.57 ms | 0.28 |
| std axis0 256x256 | 36.8 us | 108.0 us | 0.34 |
| std axis1 1000x1000 | 567.7 us | 629.8 us | 0.90 |
| std axis1 256x256 | 43.8 us | 44.3 us | 0.99 |
| sum 1000 | 456 ns | 91 ns | 5.01 |
| sum 100000 | 12.9 us | 6.3 us | 2.03 |
| sum 1000000 | 108.5 us | 69.4 us | 1.56 |
| sum axis0 1000x1000 | 76.9 us | 66.7 us | 1.15 |
| sum axis0 256x256 | 7.4 us | 4.3 us | 1.73 |
| sum axis1 1000x1000 | 119.7 us | 62.6 us | 1.91 |
| sum axis1 256x256 | 9.5 us | 3.8 us | 2.48 |
| sum c128 100000 | 14.1 us | 12.6 us | 1.12 |
| sum c128 1000000 | 138.4 us | 116.8 us | 1.19 |
| sum f32 100000 | 12.0 us | 5.9 us | 2.04 |
| sum f32 1000000 | 102.0 us | 58.2 us | 1.75 |
| sum int64 100000 | 9.6 us | 4.4 us | 2.19 |
| sum int64 1000000 | 93.4 us | 51.2 us | 1.82 |
| var 1000 | 4.2 us | 313 ns | 13.26 |
| var 100000 | 48.7 us | 34.0 us | 1.43 |
| var 1000000 | 426.6 us | 353.2 us | 1.21 |
| var axis0 1000x1000 | 448.7 us | 359.7 us | 1.25 |
| var axis0 256x256 | 35.6 us | 22.1 us | 1.61 |
| var axis1 1000x1000 | 563.8 us | 331.5 us | 1.70 |
| var axis1 256x256 | 43.2 us | 22.3 us | 1.93 |

## sets

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| intersect1d 100000 | 2.15 ms | 2.03 ms | 1.06 |
| isin 100000 in 1000 | 174.5 us | 1.96 ms | 0.09 |
| isin 1000000 in 1000 | 1.71 ms | 19.63 ms | 0.09 |
| isin floats 100000 in 1000 | 676.3 us | 66.0 us | 10.25 |
| isin invert 100000 in 1000 | 173.5 us | 1.97 ms | 0.09 |
| setdiff1d 100000 | 2.15 ms | 3.53 ms | 0.61 |
| setxor1d 100000 | 2.15 ms | 1.93 ms | 1.11 |
| union1d 100000 | 2.18 ms | 1.94 ms | 1.12 |
| unique 1000000 ints | 9.95 ms | 10.69 ms | 0.93 |
| unique_all 100000 ints | 1.25 ms | 903.6 us | 1.38 |
| unique_counts 100000 ints | 281.3 us | 903.6 us | 0.31 |
| unique_inverse 100000 ints | 486.4 us | 903.5 us | 0.54 |
| unique_values 100000 ints | 1.02 ms | 904.6 us | 1.12 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argpartition 1000000 | 981.7 us | 3.91 ms | 0.25 |
| argsort 1000 | 5.4 us | 3.4 us | 1.59 |
| argsort 100000 | 409.4 us | 351.0 us | 1.17 |
| argsort 1000000 | 4.58 ms | 5.07 ms | 0.90 |
| argsort axis1 256x256 | 174.1 us | 425.6 us | 0.41 |
| argsort int64 100000 | 243.6 us | 793.1 us | 0.31 |
| argsort int64 1000000 | 1.76 ms | 9.02 ms | 0.19 |
| argsort presorted 1000000 | 1.15 ms | 715.6 us | 1.61 |
| argsort random 1000000 | 2.11 ms | 17.27 ms | 0.12 |
| lexsort 2 keys 100000 | 1.02 ms | 854.0 us | 1.19 |
| partition 100000 | 86.8 us | 76.6 us | 1.13 |
| partition 1000000 | 801.0 us | 220.6 us | 3.63 |
| searchsorted 1000 in 100000 | 12.0 us | 8.9 us | 1.35 |
| searchsorted 100000 in 1000000 | 1.36 ms | 1.03 ms | 1.32 |
| searchsorted right 100000 in 1000000 | 1.37 ms | 1.02 ms | 1.35 |
| sort 1000 | 2.0 us | 3.2 us | 0.61 |
| sort 100000 | 104.7 us | 76.3 us | 1.37 |
| sort 1000000 | 798.0 us | 231.3 us | 3.45 |
| sort axis0 1000x1000 | 2.52 ms | 4.84 ms | 0.52 |
| sort axis1 1000x1000 | 1.81 ms | 3.03 ms | 0.60 |
| sort f32 100000 | 74.1 us | 181.7 us | 0.41 |
| sort f32 1000000 | 602.2 us | 1.83 ms | 0.33 |
| sort int64 100000 | 229.9 us | 361.4 us | 0.64 |
| sort int64 1000000 | 716.8 us | 3.39 ms | 0.21 |
| sort presorted 1000000 | 781.7 us | 211.8 us | 3.69 |
| sort random 1000000 | 1.09 ms | 1.42 ms | 0.77 |
| sort reversed 1000000 | 770.5 us | 220.5 us | 3.49 |
| unique 100000 ints | 1.06 ms | 905.5 us | 1.17 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 100000 | 72.9 us | 62.9 us | 1.16 |
| bincount 1000000 | 727.0 us | 647.1 us | 1.12 |
| bincount weighted 1000000 | 794.8 us | 1.21 ms | 0.66 |
| corrcoef 100x10000 | 18.36 ms | 6.16 ms | 2.98 |
| corrcoef 10x10000 | 239.1 us | 94.7 us | 2.52 |
| corrcoef two vectors 100000 | 195.4 us | 135.0 us | 1.45 |
| cov 100x10000 | 18.35 ms | 5.85 ms | 3.14 |
| cov 10x10000 | 234.5 us | 93.8 us | 2.50 |
| cov two vectors 100000 | 190.3 us | 135.0 us | 1.41 |
| digitize 100000 into 100 bins | 454.7 us | 942.4 us | 0.48 |
| digitize 1000000 into 100 bins | 4.55 ms | 9.41 ms | 0.48 |
| histogram 1000 100 bins | 21.9 us | 2.5 us | 8.59 |
| histogram 100000 100 bins | 472.4 us | 243.6 us | 1.94 |
| histogram 1000000 100 bins | 4.61 ms | 2.47 ms | 1.87 |
| histogram 1000000 1000 bins | 4.53 ms | 2.44 ms | 1.86 |
| histogram weighted 1000000 100 bins | 4.61 ms | 6.86 ms | 0.67 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.37 ms | 0.96 |
| median 1000000 | 1.98 ms | 871.2 us | 2.28 |
| percentile 1000 | 17.0 us | 2.9 us | 5.92 |
| percentile 100000 | 336.7 us | 101.9 us | 3.30 |
| percentile 1000000 | 3.59 ms | 970.6 us | 3.70 |
| quantile 3 levels 1000000 | 5.75 ms | 1.00 ms | 5.74 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 1000 | 3.7 us | 3.2 us | 1.15 |
| strings.add 100000 | 351.4 us | 311.9 us | 1.13 |
| strings.capitalize 1000 | 106.5 us | 4.5 us | 23.80 |
| strings.capitalize 100000 | 10.70 ms | 441.2 us | 24.24 |
| strings.center 100000 | 476.8 us | 575.3 us | 0.83 |
| strings.count 100000 | 416.5 us | 367.8 us | 1.13 |
| strings.endswith 100000 | 165.8 us | 175.7 us | 0.94 |
| strings.equal 100000 | 136.9 us | 249.3 us | 0.55 |
| strings.find 1000 | 6.3 us | 5.3 us | 1.17 |
| strings.find 100000 | 548.8 us | 542.0 us | 1.01 |
| strings.greater_equal 100000 | 183.0 us | 250.8 us | 0.73 |
| strings.isalnum 100000 | 2.10 ms | 555.1 us | 3.78 |
| strings.isalpha 100000 | 496.7 us | 129.3 us | 3.84 |
| strings.isdigit 100000 | 233.3 us | 112.6 us | 2.07 |
| strings.islower 100000 | 973.1 us | 322.8 us | 3.01 |
| strings.isupper 100000 | 429.5 us | 254.5 us | 1.69 |
| strings.less 100000 | 153.1 us | 250.1 us | 0.61 |
| strings.ljust 100000 | 469.5 us | 382.2 us | 1.23 |
| strings.lower 1000 | 95.9 us | 4.4 us | 21.61 |
| strings.lower 100000 | 9.55 ms | 441.3 us | 21.63 |
| strings.lstrip 100000 | 242.4 us | 223.0 us | 1.09 |
| strings.multiply 100000 | 602.8 us | 467.1 us | 1.29 |
| strings.not_equal 100000 | 168.1 us | 249.7 us | 0.67 |
| strings.replace 1000 | 20.5 us | 12.6 us | 1.63 |
| strings.replace 100000 | 1.45 ms | 1.26 ms | 1.16 |
| strings.rfind 100000 | 609.3 us | 573.5 us | 1.06 |
| strings.rjust 100000 | 438.1 us | 421.2 us | 1.04 |
| strings.rstrip 100000 | 232.2 us | 208.4 us | 1.11 |
| strings.startswith 1000 | 2.7 us | 1.6 us | 1.68 |
| strings.startswith 100000 | 189.3 us | 155.5 us | 1.22 |
| strings.str_len 100000 | 53.2 us | 134.4 us | 0.40 |
| strings.strip 100000 | 288.4 us | 269.6 us | 1.07 |
| strings.swapcase 100000 | 11.61 ms | 383.0 us | 30.31 |
| strings.title 1000 | 109.2 us | 71.1 us | 1.54 |
| strings.title 100000 | 10.99 ms | 7.10 ms | 1.55 |
| strings.upper 1000 | 94.0 us | 5.0 us | 18.71 |
| strings.upper 100000 | 9.22 ms | 518.6 us | 17.79 |
| strings.zfill 100000 | 449.7 us | 781.2 us | 0.58 |

## windows

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bartlett 100000 | 119.2 us | 30.5 us | 3.92 |
| bartlett 1000000 | 1.21 ms | 304.7 us | 3.96 |
| blackman 100000 | 1.38 ms | 1.18 ms | 1.17 |
| blackman 1000000 | 13.78 ms | 11.82 ms | 1.17 |
| hamming 100000 | 690.2 us | 593.0 us | 1.16 |
| hamming 1000000 | 6.81 ms | 5.89 ms | 1.16 |
| hanning 100000 | 686.0 us | 590.0 us | 1.16 |
| hanning 1000000 | 6.80 ms | 5.89 ms | 1.15 |
| kaiser 100000 | 1.99 ms | 12.91 ms | 0.15 |
| kaiser 1000000 | 24.46 ms | 129.10 ms | 0.19 |
