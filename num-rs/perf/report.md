# num-rs against NumPy

806 cases compared of 806. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.19**; num-rs is faster in 549 cases, slower in 257.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| bitwise | 16 | 1.19 | bitwise_or 1000000 (0.97) |
| broadcast | 9 | 1.82 | where (1000,1000) vs scalar (1.02) |
| creation | 12 | 0.43 | eye 1000 (0.07) |
| datetime | 9 | 0.28 | datetime64 - timedelta64 (0.13) |
| elementwise | 165 | 0.79 | cbrt 1000000 (0.06) |
| fft | 33 | 1.35 | fftshift 1000x1000 (0.29) |
| linalg | 69 | 1.57 | einsum i,i-> 1000000 (0.05) |
| logic | 42 | 1.36 | array_equal 100000 (0.14) |
| ma | 39 | 1.86 | exp 1000000 masked (0.35) |
| manipulation | 45 | 0.77 | pad constant 100000 (0.07) |
| nanfuncs | 40 | 2.29 | nanmax axis1 1000x1000 (0.38) |
| numerics | 7 | 0.67 | convolve 100000 x 6 full (0.31) |
| polynomial | 30 | 1.31 | polynomial.polyvander deg 10, 100000 (0.09) |
| random | 77 | 1.38 | default_rng binomial n 10 1000000 (0.53) |
| reductions | 102 | 1.41 | average 1000000 (0.16) |
| sets | 13 | 0.60 | isin 100000 in 1000 (0.08) |
| sorting | 28 | 0.79 | argsort random 1000000 (0.12) |
| statistics | 22 | 1.82 | digitize 1000000 into 100 bins (0.49) |
| strings | 38 | 2.02 | strings.str_len 100000 (0.39) |
| windows | 10 | 1.08 | kaiser 100000 (0.17) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| einsum i,i-> 1000000 | 193.3 us | 3.99 ms | 0.05 |
| cbrt 1000000 | 442.9 us | 7.56 ms | 0.06 |
| cbrt 100000 | 41.6 us | 709.4 us | 0.06 |
| pad constant 100000 | 16.7 us | 240.7 us | 0.07 |
| eye 1000 | 56.2 us | 805.9 us | 0.07 |
| diag 1000 from vector | 55.8 us | 776.2 us | 0.07 |
| pad reflect 100000 | 17.8 us | 245.8 us | 0.07 |
| identity 1000 | 56.7 us | 780.5 us | 0.07 |
| astype int64 from f64 1000000 | 196.3 us | 2.64 ms | 0.07 |
| astype int64 from f64 100000 | 19.9 us | 257.0 us | 0.08 |
| einsum i,j->ij 1000 | 243.7 us | 2.91 ms | 0.08 |
| pad edge 256x256 | 20.0 us | 237.9 us | 0.08 |
| isin 100000 in 1000 | 177.3 us | 2.11 ms | 0.08 |
| isin invert 100000 in 1000 | 177.9 us | 2.07 ms | 0.09 |
| polynomial.polyvander deg 10, 100000 | 317.4 us | 3.59 ms | 0.09 |
| isin 1000000 in 1000 | 1.86 ms | 20.93 ms | 0.09 |
| cbrt 1000 | 696 ns | 7.5 us | 0.09 |
| resize 100000 -> 300000 | 31.8 us | 342.5 us | 0.09 |
| arctan 100000 | 51.9 us | 558.2 us | 0.09 |
| column_stack 2x100000 | 35.1 us | 364.9 us | 0.10 |
| sin f32 1000000 | 281.7 us | 2.92 ms | 0.10 |
| arctan 1000000 | 538.3 us | 5.57 ms | 0.10 |
| sin f32 100000 | 28.5 us | 290.6 us | 0.10 |
| kron 32x32 | 419.8 us | 4.12 ms | 0.10 |
| tan 1000000 | 657.1 us | 5.84 ms | 0.11 |
| tan 100000 | 66.8 us | 580.6 us | 0.12 |
| argsort random 1000000 | 2.32 ms | 19.73 ms | 0.12 |
| meshgrid 1000x1000 | 169.0 us | 1.42 ms | 0.12 |
| tanh 100000 | 59.4 us | 478.6 us | 0.12 |
| tanh 1000000 | 597.0 us | 4.77 ms | 0.13 |
| datetime64 - timedelta64 | 30.5 us | 230.0 us | 0.13 |
| datetime64 + timedelta64 | 30.4 us | 228.8 us | 0.13 |
| chebvander deg 10, 100000 | 529.0 us | 3.92 ms | 0.14 |
| array_equal 100000 | 8.0 us | 59.0 us | 0.14 |
| timedelta64 add | 29.7 us | 216.5 us | 0.14 |
| datetime64 - datetime64 | 30.0 us | 214.0 us | 0.14 |
| array_equal 1000000 | 86.5 us | 616.6 us | 0.14 |
| arctan2 100000 | 110.4 us | 773.2 us | 0.14 |
| arctan 1000 | 802 ns | 5.6 us | 0.14 |
| datetime64 less | 31.4 us | 212.9 us | 0.15 |
| log10 100000 | 49.5 us | 334.9 us | 0.15 |
| arctan2 1000000 | 1.14 ms | 7.72 ms | 0.15 |
| log10 1000000 | 497.3 us | 3.34 ms | 0.15 |
| log f32 1000000 | 183.6 us | 1.20 ms | 0.15 |
| average 1000000 | 110.1 us | 706.9 us | 0.16 |
| log f32 100000 | 18.5 us | 118.5 us | 0.16 |
| log1p 100000 | 46.2 us | 292.0 us | 0.16 |
| tan 1000 | 943 ns | 5.8 us | 0.16 |
| log1p 1000000 | 479.8 us | 2.94 ms | 0.16 |
| cumsum int64 1000000 | 209.5 us | 1.27 ms | 0.16 |
| kaiser 100000 | 2.05 ms | 11.86 ms | 0.17 |
| sinh 1000000 | 535.7 us | 3.06 ms | 0.18 |
| arctan2 1000 | 1.4 us | 7.9 us | 0.18 |
| argsort int64 1000000 | 1.82 ms | 10.10 ms | 0.18 |
| sinh 100000 | 54.6 us | 302.1 us | 0.18 |
| tanh 1000 | 894 ns | 4.8 us | 0.19 |
| argmax axis1 1000x1000 | 74.2 us | 362.7 us | 0.20 |
| argmax axis1 256x256 | 5.5 us | 26.5 us | 0.21 |
| norm matrix 1-norm 1000x1000 | 198.7 us | 962.7 us | 0.21 |
| append 2x1000000 | 239.9 us | 1.13 ms | 0.21 |
| kaiser 1000000 | 26.76 ms | 119.03 ms | 0.22 |
| log10 1000 | 759 ns | 3.4 us | 0.23 |
| std axis0 1000x1000 | 438.9 us | 1.93 ms | 0.23 |
| log2 100000 | 41.7 us | 182.6 us | 0.23 |
| inner vectors 1000000 | 376.2 us | 1.64 ms | 0.23 |
| sort int64 1000000 | 822.1 us | 3.50 ms | 0.23 |
| median axis1 256x256 | 85.4 us | 350.9 us | 0.24 |
| argpartition 1000000 | 1.12 ms | 4.56 ms | 0.24 |
| expm1 100000 | 57.1 us | 231.1 us | 0.25 |
| log2 1000000 | 453.9 us | 1.83 ms | 0.25 |
| expm1 1000000 | 564.3 us | 2.27 ms | 0.25 |
| einsum ij,j->i 1000x1000 | 193.7 us | 759.1 us | 0.26 |
| log1p 1000 | 756 ns | 2.9 us | 0.26 |
| average 100000 | 13.8 us | 51.5 us | 0.27 |
| sinh 1000 | 830 ns | 3.1 us | 0.27 |
| fftshift 1000x1000 | 136.3 us | 477.9 us | 0.29 |
| nonzero 1000000 | 2.04 ms | 7.15 ms | 0.29 |
| log 1000000 | 491.0 us | 1.63 ms | 0.30 |
| arange 1000000 | 185.5 us | 614.5 us | 0.30 |
| exp2 1000000 | 387.5 us | 1.27 ms | 0.30 |
| convolve 100000 x 6 full | 75.9 us | 248.7 us | 0.31 |
| unique_counts 100000 ints | 283.7 us | 925.3 us | 0.31 |
| log 100000 | 50.0 us | 162.7 us | 0.31 |
| exp2 100000 | 39.9 us | 127.3 us | 0.31 |
| chebval deg 20, 100000 | 963.7 us | 3.03 ms | 0.32 |
| legval deg 20, 100000 | 1.44 ms | 4.42 ms | 0.33 |
| angle c128 100000 | 274.2 us | 831.7 us | 0.33 |
| argsort int64 100000 | 266.3 us | 800.7 us | 0.33 |
| cumsum int64 100000 | 21.5 us | 63.9 us | 0.34 |
| angle c128 1000000 | 2.82 ms | 8.23 ms | 0.34 |
| exp f32 1000000 | 246.2 us | 717.6 us | 0.34 |
| exp 1000000 masked | 1.09 ms | 3.13 ms | 0.35 |
| sort f32 1000000 | 665.1 us | 1.88 ms | 0.35 |
| exp f32 100000 | 25.2 us | 70.6 us | 0.36 |
| std axis0 256x256 | 38.8 us | 107.9 us | 0.36 |
| datetime64 astype M | 325.3 us | 896.3 us | 0.36 |
| expm1 1000 | 858 ns | 2.4 us | 0.37 |
| Legendre call deg 5, 100000 | 325.7 us | 869.3 us | 0.37 |
| correlate 100000 x 101 valid | 2.78 ms | 7.36 ms | 0.38 |
| is_busday | 65.1 us | 172.0 us | 0.38 |
| nanmax axis1 1000x1000 | 149.6 us | 392.3 us | 0.38 |
| correlate 100000 x 101 same | 2.79 ms | 7.26 ms | 0.38 |
| hermval deg 20, 100000 | 1.14 ms | 2.93 ms | 0.39 |
| Chebyshev call deg 5, 100000 | 247.9 us | 635.5 us | 0.39 |
| strings.str_len 100000 | 53.7 us | 136.2 us | 0.39 |
| log2 1000 | 742 ns | 1.9 us | 0.40 |
| sort f32 100000 | 76.7 us | 185.3 us | 0.41 |
| argsort axis1 256x256 | 177.5 us | 428.7 us | 0.41 |
| Hermite call deg 5, 100000 | 273.2 us | 639.8 us | 0.43 |
| triu 1000x1000 | 638.9 us | 1.47 ms | 0.43 |
| rint 1000000 | 111.1 us | 253.4 us | 0.44 |
| log 1000 | 739 ns | 1.7 us | 0.44 |
| tril 1000x1000 | 650.0 us | 1.46 ms | 0.45 |
| rint 100000 | 11.3 us | 25.2 us | 0.45 |
| median axis1 1000x1000 | 2.01 ms | 4.49 ms | 0.45 |
| sort random 1000000 | 1.06 ms | 2.25 ms | 0.47 |
| fftshift 1000000 | 119.7 us | 252.5 us | 0.47 |
| digitize 1000000 into 100 bins | 4.66 ms | 9.60 ms | 0.49 |
| digitize 100000 into 100 bins | 467.8 us | 958.4 us | 0.49 |
| einsum ij->j 1000x1000 | 193.6 us | 396.6 us | 0.49 |
| argmin axis0 1000x1000 | 506.2 us | 994.5 us | 0.51 |
| concatenate axis1 2x256x256 | 14.9 us | 28.7 us | 0.52 |
| sort axis0 1000x1000 | 2.63 ms | 5.07 ms | 0.52 |
| logspace 100000 | 310.9 us | 597.3 us | 0.52 |
| exp2 1000 | 692 ns | 1.3 us | 0.53 |
| default_rng binomial n 10 1000000 | 20.09 ms | 37.64 ms | 0.53 |
| hstack 2x256x256 | 15.4 us | 28.8 us | 0.53 |
| geomspace 100000 | 325.0 us | 606.8 us | 0.54 |
| default_rng binomial n 10 100000 | 2.01 ms | 3.75 ms | 0.54 |
| default_rng binomial n 10 1000 | 20.6 us | 37.8 us | 0.54 |
| sort axis1 1000x1000 | 1.86 ms | 3.40 ms | 0.55 |
| unique_inverse 100000 ints | 507.5 us | 926.7 us | 0.55 |
| tri 1000 | 421.3 us | 759.0 us | 0.56 |
| vdot vectors 1000000 | 374.1 us | 666.4 us | 0.56 |
| roll axis1 1000x1000 | 127.4 us | 224.9 us | 0.57 |
| bincount weighted 1000000 | 821.9 us | 1.45 ms | 0.57 |
| polynomial.polyfit deg 5, 10000 | 367.8 us | 647.0 us | 0.57 |
| strings.zfill 100000 | 458.8 us | 791.1 us | 0.58 |
| chebfit deg 5, 10000 | 370.6 us | 638.2 us | 0.58 |
| polynomial.polyval deg 20, 100000 | 607.9 us | 1.01 ms | 0.60 |
| sort 1000 | 2.0 us | 3.3 us | 0.61 |
| RandomState binomial 1000000 | 20.94 ms | 34.07 ms | 0.61 |
| strings.equal 100000 | 156.5 us | 253.0 us | 0.62 |
| Polynomial call deg 5, 100000 | 191.4 us | 309.2 us | 0.62 |
| timedelta64 floor_divide | 50.7 us | 81.7 us | 0.62 |
| matmul matrix-vector 1000x1000 | 360.6 us | 578.0 us | 0.62 |
| strings.not_equal 100000 | 147.5 us | 234.5 us | 0.63 |
| fmod 100000 | 114.0 us | 181.2 us | 0.63 |
| fmod 1000000 | 1.16 ms | 1.83 ms | 0.63 |
| sort int64 100000 | 234.5 us | 365.5 us | 0.64 |
| setdiff1d 100000 | 2.21 ms | 3.42 ms | 0.65 |
| histogram weighted 1000000 100 bins | 4.83 ms | 7.44 ms | 0.65 |
| isnan 1000000 | 68.5 us | 103.4 us | 0.66 |
| tile 256x256 x (2,2) | 41.6 us | 62.1 us | 0.67 |
| max f32 1000000 | 25.5 us | 38.0 us | 0.67 |
| take_along_axis 256x256 | 122.2 us | 178.7 us | 0.68 |
| exp 1000000 | 421.1 us | 608.5 us | 0.69 |
| transpose copy 64x64 | 1.1 us | 1.5 us | 0.70 |
| isnan 100000 | 6.8 us | 9.7 us | 0.70 |
| power 1000 | 2.0 us | 2.8 us | 0.71 |
| multiply c128 100000 | 24.6 us | 34.4 us | 0.72 |
| mean axis1 1000x1000 | 117.2 us | 163.0 us | 0.72 |
| exp 100000 | 43.1 us | 59.6 us | 0.72 |
| true_divide int64 1000000 | 584.8 us | 809.1 us | 0.72 |
| rfft2 1024x1024 | 2.46 ms | 3.33 ms | 0.74 |
| irfft 1048576 | 4.80 ms | 6.44 ms | 0.75 |
| any 100000 | 7.8 us | 10.4 us | 0.75 |
| std axis1 1000x1000 | 587.3 us | 777.9 us | 0.76 |
| maximum 1000000 | 149.9 us | 198.4 us | 0.76 |
| all 100000 | 7.8 us | 10.2 us | 0.76 |
| average weighted 1000000 | 416.3 us | 547.3 us | 0.76 |
| absolute 1000000 masked | 737.2 us | 968.2 us | 0.76 |
| default_rng binomial n 1000 1000000 | 25.30 ms | 33.22 ms | 0.76 |
| true_divide int64 100000 | 57.4 us | 75.4 us | 0.76 |
| fmod 1000 | 1.4 us | 1.9 us | 0.76 |
| roots deg 100 | 1.80 ms | 2.35 ms | 0.77 |
| default_rng binomial n 1000 100000 | 2.54 ms | 3.32 ms | 0.77 |
| trace 1000x1000 | 1.1 us | 1.5 us | 0.77 |
| default_rng binomial n 1000 1000 | 25.8 us | 33.3 us | 0.78 |
| strings.less 100000 | 180.9 us | 233.3 us | 0.78 |
| argsort 1000000 | 4.62 ms | 5.92 ms | 0.78 |
| strings.greater_equal 100000 | 188.1 us | 235.9 us | 0.80 |
| max int64 100000 | 4.1 us | 5.1 us | 0.80 |
| isfinite 1000000 | 77.6 us | 96.9 us | 0.80 |
| floor 1000000 masked | 736.6 us | 908.8 us | 0.81 |
| isfinite 100000 | 7.9 us | 9.7 us | 0.82 |
| nancumsum 1000000 | 2.80 ms | 3.39 ms | 0.83 |
| any 1000000 | 86.5 us | 104.4 us | 0.83 |
| concatenate 1000000 masked | 264.0 us | 318.1 us | 0.83 |
| equal 1000000 | 103.6 us | 124.3 us | 0.83 |
| convolve 100000 x 101 same | 2.77 ms | 3.32 ms | 0.83 |
| outer 1000 | 322.0 us | 385.5 us | 0.84 |
| not_equal 1000000 | 103.5 us | 123.4 us | 0.84 |
| strings.center 100000 | 486.3 us | 573.0 us | 0.85 |
| cumsum 1000000 | 2.20 ms | 2.56 ms | 0.86 |
| rfft2 256x256 | 127.4 us | 147.5 us | 0.86 |
| all 1000000 | 89.0 us | 102.0 us | 0.87 |
| add c128 1000000 | 329.9 us | 376.6 us | 0.88 |
| fft axis1 256x256 | 121.7 us | 138.5 us | 0.88 |
| max f32 100000 | 2.7 us | 3.0 us | 0.89 |
| log 1000000 masked | 3.02 ms | 3.39 ms | 0.89 |
| chebfit deg 10, 1000 | 108.4 us | 121.6 us | 0.89 |
| nanstd axis0 1000x1000 | 1.76 ms | 1.97 ms | 0.89 |
| ifft c128 1048576 | 12.11 ms | 13.51 ms | 0.90 |
| sqrt 100000 masked | 243.1 us | 269.4 us | 0.90 |
| unique 1000000 ints | 10.21 ms | 11.19 ms | 0.91 |
| RandomState poisson 1000000 | 36.73 ms | 40.03 ms | 0.92 |
| floor_divide int64 1000000 | 1.30 ms | 1.41 ms | 0.92 |
| multiply c128 1000000 | 392.2 us | 424.8 us | 0.92 |
| nanstd 1000000 | 1.66 ms | 1.79 ms | 0.93 |
| take 100000 of 1000000 | 67.1 us | 71.8 us | 0.93 |
| rfftn 64x64x64 | 671.8 us | 716.4 us | 0.94 |
| rfft 100000 | 396.6 us | 422.4 us | 0.94 |
| sum axis0 1000x1000 masked | 599.1 us | 636.7 us | 0.94 |
| repeat axis0 256x256 x 3 | 16.5 us | 17.5 us | 0.94 |
| strings.endswith 100000 | 167.9 us | 177.8 us | 0.94 |
| multiply f32 1000000 | 58.1 us | 61.5 us | 0.94 |
| cos 1000000 | 6.64 ms | 7.03 ms | 0.94 |
| take 100000 of 1000000 axis0 1000x1000 | 49.88 ms | 52.78 ms | 0.94 |
| isinf 1000000 | 84.9 us | 89.8 us | 0.95 |
| divide f32 1000000 | 72.2 us | 76.3 us | 0.95 |
| minimum 100000 | 15.7 us | 16.6 us | 0.95 |
| irfft 65536 | 236.0 us | 249.0 us | 0.95 |
| nanvar 1000000 | 1.67 ms | 1.76 ms | 0.95 |
| divide 1000000 | 187.7 us | 198.0 us | 0.95 |
| interp 100000 in 1000 | 872.0 us | 919.3 us | 0.95 |
| add int64 1000000 | 116.6 us | 122.9 us | 0.95 |
| add f32 1000000 | 58.2 us | 61.2 us | 0.95 |
| extract 1000000 | 400.5 us | 421.2 us | 0.95 |
| median 100000 | 86.2 us | 90.3 us | 0.95 |
| not_equal 100000 | 11.4 us | 11.9 us | 0.95 |
| maximum 100000 | 16.0 us | 16.7 us | 0.96 |
| equal 100000 | 11.4 us | 11.9 us | 0.96 |
| cos 100000 | 667.8 us | 695.6 us | 0.96 |
| rfft 65536 | 206.3 us | 214.8 us | 0.96 |
| where 100000 | 38.2 us | 39.7 us | 0.96 |
| greater 100000 | 11.6 us | 12.0 us | 0.96 |
| less_equal 100000 | 11.5 us | 11.9 us | 0.96 |
| fft c128 1048576 | 11.52 ms | 11.93 ms | 0.97 |
| isinf 100000 | 8.7 us | 9.0 us | 0.97 |
| bitwise_or 1000000 | 184.7 us | 190.6 us | 0.97 |
| histogram2d 100000 50x50 bins | 1.35 ms | 1.40 ms | 0.97 |
| argmax int64 100000 | 5.1 us | 5.2 us | 0.97 |
| floor_divide int64 100000 | 131.1 us | 135.1 us | 0.97 |
| greater 1000000 | 130.7 us | 134.2 us | 0.97 |
| conjugate c128 1000000 | 337.0 us | 344.8 us | 0.98 |
| cos 1000 | 6.9 us | 7.0 us | 0.98 |
| cholesky 64 | 18.0 us | 18.3 us | 0.99 |
| bitwise_and 1000000 | 193.2 us | 195.8 us | 0.99 |
| prod 100000 | 54.4 us | 55.2 us | 0.99 |
| subtract 1000000 | 154.0 us | 156.1 us | 0.99 |
| power 100000 | 160.1 us | 162.1 us | 0.99 |
| subtract 100000 | 16.5 us | 16.7 us | 0.99 |
| nanargmax 100000 | 53.7 us | 54.2 us | 0.99 |
| conjugate c128 100000 | 24.2 us | 24.4 us | 0.99 |
| divide 100000 | 19.9 us | 20.0 us | 1.00 |
| hypot 1000000 | 2.63 ms | 2.64 ms | 1.00 |

## bitwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bitwise_and 100000 | 17.4 us | 17.0 us | 1.02 |
| bitwise_and 1000000 | 193.2 us | 195.8 us | 0.99 |
| bitwise_and bool 1000000 | 22.2 us | 21.1 us | 1.05 |
| bitwise_count 100000 | 26.9 us | 17.2 us | 1.57 |
| bitwise_count 1000000 | 271.5 us | 171.7 us | 1.58 |
| bitwise_or 100000 | 17.2 us | 16.3 us | 1.05 |
| bitwise_or 1000000 | 184.7 us | 190.6 us | 0.97 |
| bitwise_xor 100000 | 17.2 us | 16.1 us | 1.07 |
| bitwise_xor 1000000 | 184.1 us | 157.2 us | 1.17 |
| invert 100000 | 10.9 us | 10.2 us | 1.07 |
| invert 1000000 | 114.9 us | 101.1 us | 1.14 |
| left_shift by 3 100000 | 11.3 us | 10.1 us | 1.12 |
| left_shift by 3 1000000 | 118.4 us | 103.0 us | 1.15 |
| packbits 1000000 | 741.7 us | 307.8 us | 2.41 |
| right_shift by 3 100000 | 11.6 us | 10.7 us | 1.08 |
| right_shift by 3 1000000 | 120.4 us | 106.5 us | 1.13 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 210.6 us | 117.3 us | 1.80 |
| add (1000,1000)+(1000,1) | 266.4 us | 103.6 us | 2.57 |
| add (256,256)+(256,) | 14.1 us | 6.6 us | 2.13 |
| divide (1000,1000)/(1000,) | 240.5 us | 189.8 us | 1.27 |
| maximum (1000,1000),(1000,) | 189.8 us | 116.7 us | 1.63 |
| multiply (1000,1)*(1,1000) | 323.5 us | 58.0 us | 5.57 |
| multiply scalar 1000000 | 118.8 us | 102.0 us | 1.16 |
| subtract (1000,1000)-(1000,) | 196.6 us | 122.4 us | 1.61 |
| where (1000,1000) vs scalar | 402.8 us | 394.9 us | 1.02 |

## creation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| arange 1000000 | 185.5 us | 614.5 us | 0.30 |
| diag 1000 from vector | 55.8 us | 776.2 us | 0.07 |
| eye 1000 | 56.2 us | 805.9 us | 0.07 |
| full 1000000 | 93.7 us | 50.0 us | 1.88 |
| geomspace 100000 | 325.0 us | 606.8 us | 0.54 |
| identity 1000 | 56.7 us | 780.5 us | 0.07 |
| linspace 1000000 | 321.1 us | 119.5 us | 2.69 |
| logspace 100000 | 310.9 us | 597.3 us | 0.52 |
| meshgrid 1000x1000 | 169.0 us | 1.42 ms | 0.12 |
| ones 1000000 | 95.6 us | 50.2 us | 1.90 |
| tri 1000 | 421.3 us | 759.0 us | 0.56 |
| vander 100000 x 5 | 1.74 ms | 759.9 us | 2.29 |

## datetime

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| datetime64 + timedelta64 | 30.4 us | 228.8 us | 0.13 |
| datetime64 - datetime64 | 30.0 us | 214.0 us | 0.14 |
| datetime64 - timedelta64 | 30.5 us | 230.0 us | 0.13 |
| datetime64 astype M | 325.3 us | 896.3 us | 0.36 |
| datetime64 less | 31.4 us | 212.9 us | 0.15 |
| is_busday | 65.1 us | 172.0 us | 0.38 |
| timedelta64 abs | 20.7 us | 8.1 us | 2.57 |
| timedelta64 add | 29.7 us | 216.5 us | 0.14 |
| timedelta64 floor_divide | 50.7 us | 81.7 us | 0.62 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 349 ns | 68 ns | 5.15 |
| absolute 100000 | 11.1 us | 10.4 us | 1.07 |
| absolute 1000000 | 123.1 us | 120.2 us | 1.02 |
| absolute f32 100000 | 4.6 us | 3.4 us | 1.36 |
| absolute f32 1000000 | 60.1 us | 52.8 us | 1.14 |
| add 1000 | 344 ns | 104 ns | 3.32 |
| add 100000 | 11.3 us | 10.8 us | 1.05 |
| add 1000000 | 123.5 us | 109.5 us | 1.13 |
| add astype f32 1000000 | 93.2 us | 86.8 us | 1.07 |
| add c128 100000 | 24.3 us | 23.3 us | 1.04 |
| add c128 1000000 | 329.9 us | 376.6 us | 0.88 |
| add f32 100000 | 4.4 us | 3.7 us | 1.18 |
| add f32 1000000 | 58.2 us | 61.2 us | 0.95 |
| add int64 100000 | 11.1 us | 10.8 us | 1.03 |
| add int64 1000000 | 116.6 us | 122.9 us | 0.95 |
| add scalar 1000 | 472 ns | 128 ns | 3.69 |
| add scalar 100000 | 11.0 us | 10.4 us | 1.06 |
| add scalar 1000000 | 103.6 us | 100.5 us | 1.03 |
| angle c128 100000 | 274.2 us | 831.7 us | 0.33 |
| angle c128 1000000 | 2.82 ms | 8.23 ms | 0.34 |
| arctan 1000 | 802 ns | 5.6 us | 0.14 |
| arctan 100000 | 51.9 us | 558.2 us | 0.09 |
| arctan 1000000 | 538.3 us | 5.57 ms | 0.10 |
| arctan2 1000 | 1.4 us | 7.9 us | 0.18 |
| arctan2 100000 | 110.4 us | 773.2 us | 0.14 |
| arctan2 1000000 | 1.14 ms | 7.72 ms | 0.15 |
| astype f64 from int64 100000 | 19.4 us | 12.3 us | 1.58 |
| astype f64 from int64 1000000 | 195.2 us | 123.2 us | 1.58 |
| astype int64 from f64 100000 | 19.9 us | 257.0 us | 0.08 |
| astype int64 from f64 1000000 | 196.3 us | 2.64 ms | 0.07 |
| cbrt 1000 | 696 ns | 7.5 us | 0.09 |
| cbrt 100000 | 41.6 us | 709.4 us | 0.06 |
| cbrt 1000000 | 442.9 us | 7.56 ms | 0.06 |
| ceil 1000 | 344 ns | 71 ns | 4.82 |
| ceil 100000 | 11.3 us | 10.2 us | 1.11 |
| ceil 1000000 | 112.2 us | 96.3 us | 1.17 |
| clip 1000 | 1.4 us | 82 ns | 17.16 |
| clip 100000 | 20.5 us | 11.6 us | 1.77 |
| clip 1000000 | 199.3 us | 117.9 us | 1.69 |
| clip int64 1000 | 2.4 us | 101 ns | 23.68 |
| clip int64 100000 | 42.1 us | 10.9 us | 3.87 |
| conjugate c128 100000 | 24.2 us | 24.4 us | 0.99 |
| conjugate c128 1000000 | 337.0 us | 344.8 us | 0.98 |
| copy 100000 | 10.3 us | 10.0 us | 1.03 |
| copy 1000000 | 114.4 us | 99.1 us | 1.15 |
| copysign 1000 | 568 ns | 106 ns | 5.38 |
| copysign 100000 | 30.6 us | 16.7 us | 1.83 |
| copysign 1000000 | 306.0 us | 157.8 us | 1.94 |
| cos 1000 | 6.9 us | 7.0 us | 0.98 |
| cos 100000 | 667.8 us | 695.6 us | 0.96 |
| cos 1000000 | 6.64 ms | 7.03 ms | 0.94 |
| divide 1000 | 458 ns | 232 ns | 1.97 |
| divide 100000 | 19.9 us | 20.0 us | 1.00 |
| divide 1000000 | 187.7 us | 198.0 us | 0.95 |
| divide f32 100000 | 8.3 us | 7.3 us | 1.14 |
| divide f32 1000000 | 72.2 us | 76.3 us | 0.95 |
| exp 1000 | 677 ns | 616 ns | 1.10 |
| exp 100000 | 43.1 us | 59.6 us | 0.72 |
| exp 1000000 | 421.1 us | 608.5 us | 0.69 |
| exp f32 100000 | 25.2 us | 70.6 us | 0.36 |
| exp f32 1000000 | 246.2 us | 717.6 us | 0.34 |
| exp2 1000 | 692 ns | 1.3 us | 0.53 |
| exp2 100000 | 39.9 us | 127.3 us | 0.31 |
| exp2 1000000 | 387.5 us | 1.27 ms | 0.30 |
| expm1 1000 | 858 ns | 2.4 us | 0.37 |
| expm1 100000 | 57.1 us | 231.1 us | 0.25 |
| expm1 1000000 | 564.3 us | 2.27 ms | 0.25 |
| floor 1000 | 346 ns | 74 ns | 4.67 |
| floor 100000 | 11.4 us | 10.2 us | 1.12 |
| floor 1000000 | 110.3 us | 95.8 us | 1.15 |
| floor_divide 1000 | 4.9 us | 3.1 us | 1.56 |
| floor_divide 100000 | 464.8 us | 362.0 us | 1.28 |
| floor_divide 1000000 | 4.69 ms | 3.10 ms | 1.51 |
| floor_divide int64 100000 | 131.1 us | 135.1 us | 0.97 |
| floor_divide int64 1000000 | 1.30 ms | 1.41 ms | 0.92 |
| fmod 1000 | 1.4 us | 1.9 us | 0.76 |
| fmod 100000 | 114.0 us | 181.2 us | 0.63 |
| fmod 1000000 | 1.16 ms | 1.83 ms | 0.63 |
| hypot 1000 | 2.8 us | 2.6 us | 1.11 |
| hypot 100000 | 262.6 us | 250.5 us | 1.05 |
| hypot 1000000 | 2.63 ms | 2.64 ms | 1.00 |
| isnan 1000000 | 68.5 us | 103.4 us | 0.66 |
| log 1000 | 739 ns | 1.7 us | 0.44 |
| log 100000 | 50.0 us | 162.7 us | 0.31 |
| log 1000000 | 491.0 us | 1.63 ms | 0.30 |
| log f32 100000 | 18.5 us | 118.5 us | 0.16 |
| log f32 1000000 | 183.6 us | 1.20 ms | 0.15 |
| log10 1000 | 759 ns | 3.4 us | 0.23 |
| log10 100000 | 49.5 us | 334.9 us | 0.15 |
| log10 1000000 | 497.3 us | 3.34 ms | 0.15 |
| log1p 1000 | 756 ns | 2.9 us | 0.26 |
| log1p 100000 | 46.2 us | 292.0 us | 0.16 |
| log1p 1000000 | 479.8 us | 2.94 ms | 0.16 |
| log2 1000 | 742 ns | 1.9 us | 0.40 |
| log2 100000 | 41.7 us | 182.6 us | 0.23 |
| log2 1000000 | 453.9 us | 1.83 ms | 0.25 |
| maximum 1000 | 345 ns | 113 ns | 3.06 |
| maximum 100000 | 16.0 us | 16.7 us | 0.96 |
| maximum 1000000 | 149.9 us | 198.4 us | 0.76 |
| maximum f32 100000 | 8.1 us | 7.3 us | 1.10 |
| maximum f32 1000000 | 84.5 us | 76.0 us | 1.11 |
| maximum int64 100000 | 16.9 us | 16.6 us | 1.02 |
| maximum int64 1000000 | 181.4 us | 156.1 us | 1.16 |
| minimum 1000 | 343 ns | 108 ns | 3.18 |
| minimum 100000 | 15.7 us | 16.6 us | 0.95 |
| minimum 1000000 | 169.3 us | 168.1 us | 1.01 |
| mod 1000 | 4.3 us | 2.9 us | 1.52 |
| mod 100000 | 417.1 us | 277.1 us | 1.51 |
| mod 1000000 | 4.19 ms | 2.81 ms | 1.49 |
| multiply 1000 | 342 ns | 104 ns | 3.31 |
| multiply 100000 | 11.0 us | 10.7 us | 1.03 |
| multiply 1000000 | 124.0 us | 102.4 us | 1.21 |
| multiply c128 100000 | 24.6 us | 34.4 us | 0.72 |
| multiply c128 1000000 | 392.2 us | 424.8 us | 0.92 |
| multiply f32 100000 | 4.3 us | 3.8 us | 1.13 |
| multiply f32 1000000 | 58.1 us | 61.5 us | 0.94 |
| multiply int64 100000 | 14.7 us | 12.0 us | 1.23 |
| multiply int64 1000000 | 142.3 us | 127.7 us | 1.11 |
| negative 1000 | 310 ns | 71 ns | 4.39 |
| negative 100000 | 10.6 us | 10.2 us | 1.04 |
| negative 1000000 | 102.8 us | 97.5 us | 1.05 |
| power 1000 | 2.0 us | 2.8 us | 0.71 |
| power 100000 | 160.1 us | 162.1 us | 0.99 |
| power 1000000 | 1.61 ms | 913.7 us | 1.76 |
| power arrays 1000000 | 959.0 us | 919.5 us | 1.04 |
| reciprocal 1000 | 624 ns | 215 ns | 2.90 |
| reciprocal 100000 | 37.4 us | 19.2 us | 1.95 |
| reciprocal 1000000 | 373.8 us | 187.1 us | 2.00 |
| remainder int64 100000 | 129.8 us | 114.1 us | 1.14 |
| remainder int64 1000000 | 1.29 ms | 1.17 ms | 1.10 |
| rint 1000 | 336 ns | 293 ns | 1.15 |
| rint 100000 | 11.3 us | 25.2 us | 0.45 |
| rint 1000000 | 111.1 us | 253.4 us | 0.44 |
| sign 1000 | 610 ns | 112 ns | 5.43 |
| sign 100000 | 31.2 us | 11.9 us | 2.61 |
| sign 1000000 | 307.1 us | 125.7 us | 2.44 |
| sin 1000 | 6.6 us | 3.6 us | 1.84 |
| sin 100000 | 637.2 us | 352.1 us | 1.81 |
| sin 1000000 | 6.30 ms | 3.55 ms | 1.77 |
| sin f32 100000 | 28.5 us | 290.6 us | 0.10 |
| sin f32 1000000 | 281.7 us | 2.92 ms | 0.10 |
| sinh 1000 | 830 ns | 3.1 us | 0.27 |
| sinh 100000 | 54.6 us | 302.1 us | 0.18 |
| sinh 1000000 | 535.7 us | 3.06 ms | 0.18 |
| sqrt 1000 | 942 ns | 376 ns | 2.50 |
| sqrt 100000 | 69.2 us | 35.6 us | 1.94 |
| sqrt 1000000 | 685.9 us | 377.6 us | 1.82 |
| sqrt f32 100000 | 21.3 us | 10.6 us | 2.01 |
| sqrt f32 1000000 | 213.2 us | 108.3 us | 1.97 |
| square 1000 | 336 ns | 71 ns | 4.71 |
| square 100000 | 11.2 us | 10.3 us | 1.08 |
| square 1000000 | 110.6 us | 100.8 us | 1.10 |
| square int64 100000 | 11.6 us | 10.8 us | 1.07 |
| square int64 1000000 | 121.8 us | 112.0 us | 1.09 |
| subtract 1000 | 352 ns | 107 ns | 3.30 |
| subtract 100000 | 16.5 us | 16.7 us | 0.99 |
| subtract 1000000 | 154.0 us | 156.1 us | 0.99 |
| tan 1000 | 943 ns | 5.8 us | 0.16 |
| tan 100000 | 66.8 us | 580.6 us | 0.12 |
| tan 1000000 | 657.1 us | 5.84 ms | 0.11 |
| tanh 1000 | 894 ns | 4.8 us | 0.19 |
| tanh 100000 | 59.4 us | 478.6 us | 0.12 |
| tanh 1000000 | 597.0 us | 4.77 ms | 0.13 |
| true_divide int64 100000 | 57.4 us | 75.4 us | 0.76 |
| true_divide int64 1000000 | 584.8 us | 809.1 us | 0.72 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.6 us | 3.8 us | 1.71 |
| fft 100000 | 685.1 us | 473.9 us | 1.45 |
| fft 1024 | 6.5 us | 3.7 us | 1.76 |
| fft 1048576 | 12.79 ms | 7.45 ms | 1.72 |
| fft 65536 | 399.0 us | 253.7 us | 1.57 |
| fft axis0 256x256 | 346.2 us | 138.9 us | 2.49 |
| fft axis1 256x256 | 121.7 us | 138.5 us | 0.88 |
| fft c128 1024 | 6.2 us | 3.4 us | 1.80 |
| fft c128 1048576 | 11.52 ms | 11.93 ms | 0.97 |
| fft c128 65536 | 386.3 us | 309.6 us | 1.25 |
| fft prime 10007 | 325.7 us | 273.1 us | 1.19 |
| fft2 1000x1000 | 6.47 ms | 4.13 ms | 1.57 |
| fft2 256x256 | 515.3 us | 239.5 us | 2.15 |
| fft2 64x64 | 19.7 us | 11.5 us | 1.71 |
| fftfreq 1000000 | 600.1 us | 149.6 us | 4.01 |
| fftn 32x32x32 | 266.5 us | 146.9 us | 1.81 |
| fftn 64x64x64 | 4.56 ms | 1.28 ms | 3.58 |
| fftshift 1000000 | 119.7 us | 252.5 us | 0.47 |
| fftshift 1000x1000 | 136.3 us | 477.9 us | 0.29 |
| ifft 1024 | 7.6 us | 3.7 us | 2.05 |
| ifft 65536 | 462.6 us | 327.0 us | 1.41 |
| ifft c128 1048576 | 12.11 ms | 13.51 ms | 0.90 |
| ifft2 256x256 | 535.4 us | 236.7 us | 2.26 |
| irfft 1048576 | 4.80 ms | 6.44 ms | 0.75 |
| irfft 65536 | 236.0 us | 249.0 us | 0.95 |
| rfft 100000 | 396.6 us | 422.4 us | 0.94 |
| rfft 1024 | 4.6 us | 3.0 us | 1.51 |
| rfft 1048576 | 4.41 ms | 4.28 ms | 1.03 |
| rfft 65536 | 206.3 us | 214.8 us | 0.96 |
| rfft2 1024x1024 | 2.46 ms | 3.33 ms | 0.74 |
| rfft2 256x256 | 127.4 us | 147.5 us | 0.86 |
| rfftfreq 1000000 | 241.2 us | 53.2 us | 4.54 |
| rfftn 64x64x64 | 671.8 us | 716.4 us | 0.94 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 944.7 us | 801.7 us | 1.18 |
| cholesky 512 | 7.72 ms | 4.54 ms | 1.70 |
| cholesky 64 | 18.0 us | 18.3 us | 0.99 |
| det 256 | 1.41 ms | 676.3 us | 2.08 |
| det 512 | 10.29 ms | 4.16 ms | 2.47 |
| det 64 | 26.6 us | 21.4 us | 1.24 |
| dot 256 | 3.57 ms | 565.4 us | 6.32 |
| dot vectors 1000000 | 366.2 us | 190.0 us | 1.93 |
| eig 128 | 2.09 ms | 1.83 ms | 1.15 |
| eig 256 | 15.80 ms | 9.21 ms | 1.72 |
| eig 64 | 321.1 us | 260.6 us | 1.23 |
| eigh 128 | 1.21 ms | 761.2 us | 1.59 |
| eigh 256 | 7.75 ms | 4.68 ms | 1.66 |
| eigh 512 | 62.55 ms | 32.01 ms | 1.95 |
| eigh 64 | 165.5 us | 147.6 us | 1.12 |
| eigvals 128 | 1.09 ms | 745.5 us | 1.46 |
| eigvalsh 256 | 2.87 ms | 2.25 ms | 1.27 |
| einsum i,i-> 1000000 | 193.3 us | 3.99 ms | 0.05 |
| einsum i,j->ij 1000 | 243.7 us | 2.91 ms | 0.08 |
| einsum ij,j->i 1000x1000 | 193.7 us | 759.1 us | 0.26 |
| einsum ij,jk->ik 128 | 314.4 us | 144.8 us | 2.17 |
| einsum ij,jk->ik 256 | 2.44 ms | 553.6 us | 4.42 |
| einsum ij->j 1000x1000 | 193.6 us | 396.6 us | 0.49 |
| einsum trace ii 1000 | 1.3 us | 731 ns | 1.84 |
| inner vectors 1000000 | 376.2 us | 1.64 ms | 0.23 |
| inv 128 | 709.0 us | 444.2 us | 1.60 |
| inv 256 | 5.25 ms | 2.59 ms | 2.03 |
| inv 512 | 40.17 ms | 19.90 ms | 2.02 |
| inv 64 | 94.8 us | 72.5 us | 1.31 |
| kron 32x32 | 419.8 us | 4.12 ms | 0.10 |
| lstsq 1000x100 | 4.08 ms | 1.87 ms | 2.19 |
| lstsq 200x50 | 258.8 us | 245.1 us | 1.06 |
| matmul 1024 | 218.96 ms | 15.42 ms | 14.19 |
| matmul 128 | 408.4 us | 145.8 us | 2.80 |
| matmul 256 | 3.60 ms | 548.8 us | 6.56 |
| matmul 512 | 27.47 ms | 2.46 ms | 11.16 |
| matmul 64 | 53.0 us | 21.0 us | 2.52 |
| matmul f32 256 | 3.58 ms | 502.4 us | 7.13 |
| matmul matrix-vector 1000x1000 | 360.6 us | 578.0 us | 0.62 |
| matrix_power 256 ^5 | 10.76 ms | 1.70 ms | 6.32 |
| matrix_power 64 ^8 | 156.6 us | 68.5 us | 2.29 |
| matrix_rank 128 | 753.7 us | 464.3 us | 1.62 |
| norm 1000 | 1.0 us | 188 ns | 5.54 |
| norm 100000 | 38.1 us | 18.5 us | 2.06 |
| norm 1000000 | 364.2 us | 187.6 us | 1.94 |
| norm matrix 1-norm 1000x1000 | 198.7 us | 962.7 us | 0.21 |
| norm matrix 2-norm 256x256 | 8.78 ms | 3.78 ms | 2.32 |
| norm matrix 256x256 | 25.1 us | 11.0 us | 2.29 |
| outer 1000 | 322.0 us | 385.5 us | 0.84 |
| pinv 128 | 3.33 ms | 1.58 ms | 2.11 |
| pinv 256 | 32.75 ms | 9.77 ms | 3.35 |
| pinv 64 | 393.9 us | 300.7 us | 1.31 |
| qr 256 | 6.82 ms | 3.69 ms | 1.85 |
| qr 512 | 58.53 ms | 25.60 ms | 2.29 |
| qr 64 | 90.8 us | 65.0 us | 1.40 |
| slogdet 256 | 1.38 ms | 686.9 us | 2.02 |
| solve 1024 | 81.37 ms | 33.28 ms | 2.44 |
| solve 128 | 192.6 us | 134.5 us | 1.43 |
| solve 256 | 1.42 ms | 778.1 us | 1.83 |
| solve 512 | 10.34 ms | 4.31 ms | 2.40 |
| solve 64 | 28.7 us | 24.7 us | 1.16 |
| svd 128 | 2.08 ms | 1.35 ms | 1.54 |
| svd 256 | 18.70 ms | 9.02 ms | 2.07 |
| svd 64 | 314.2 us | 266.3 us | 1.18 |
| svdvals 256 | 8.81 ms | 3.70 ms | 2.38 |
| svdvals 512 | 78.06 ms | 25.64 ms | 3.04 |
| tensordot axes=1 256 | 3.64 ms | 600.9 us | 6.05 |
| trace 1000x1000 | 1.1 us | 1.5 us | 0.77 |
| vdot vectors 1000000 | 374.1 us | 666.4 us | 0.56 |

## logic

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| all 100000 | 7.8 us | 10.2 us | 0.76 |
| all 1000000 | 89.0 us | 102.0 us | 0.87 |
| allclose 100000 | 108.6 us | 97.1 us | 1.12 |
| allclose 1000000 | 1.62 ms | 979.0 us | 1.66 |
| array_equal 100000 | 8.0 us | 59.0 us | 0.14 |
| array_equal 1000000 | 86.5 us | 616.6 us | 0.14 |
| equal 1000 | 307 ns | 131 ns | 2.35 |
| equal 100000 | 11.4 us | 11.9 us | 0.96 |
| equal 1000000 | 103.6 us | 124.3 us | 0.83 |
| greater 1000 | 307 ns | 129 ns | 2.38 |
| greater 100000 | 11.6 us | 12.0 us | 0.96 |
| greater 1000000 | 130.7 us | 134.2 us | 0.97 |
| isclose 100000 | 117.3 us | 78.8 us | 1.49 |
| isclose 1000000 | 2.21 ms | 800.8 us | 2.76 |
| isfinite 1000 | 316 ns | 119 ns | 2.65 |
| isfinite 100000 | 7.9 us | 9.7 us | 0.82 |
| isfinite 1000000 | 77.6 us | 96.9 us | 0.80 |
| isinf 1000 | 332 ns | 111 ns | 3.00 |
| isinf 100000 | 8.7 us | 9.0 us | 0.97 |
| isinf 1000000 | 84.9 us | 89.8 us | 0.95 |
| isnan 1000 | 307 ns | 122 ns | 2.51 |
| isnan 100000 | 6.8 us | 9.7 us | 0.70 |
| less_equal 1000 | 303 ns | 134 ns | 2.25 |
| less_equal 100000 | 11.5 us | 11.9 us | 0.96 |
| less_equal 1000000 | 129.6 us | 126.0 us | 1.03 |
| logical_and 1000 | 278 ns | 46 ns | 6.02 |
| logical_and 100000 | 1.9 us | 1.2 us | 1.58 |
| logical_and 1000000 | 22.3 us | 21.7 us | 1.03 |
| logical_not 1000 | 246 ns | 35 ns | 7.05 |
| logical_not 100000 | 1.4 us | 852 ns | 1.68 |
| logical_not 1000000 | 14.6 us | 13.5 us | 1.08 |
| logical_or 1000 | 277 ns | 46 ns | 5.99 |
| logical_or 100000 | 1.7 us | 1.3 us | 1.31 |
| logical_or 1000000 | 22.3 us | 21.5 us | 1.04 |
| logical_xor 1000 | 263 ns | 45 ns | 5.82 |
| logical_xor 100000 | 1.5 us | 1.1 us | 1.32 |
| logical_xor 1000000 | 22.4 us | 21.4 us | 1.05 |
| nan_to_num 1000000 | 952.2 us | 385.3 us | 2.47 |
| not_equal 1000 | 304 ns | 130 ns | 2.33 |
| not_equal 100000 | 11.4 us | 11.9 us | 0.95 |
| not_equal 1000000 | 103.5 us | 123.4 us | 0.84 |
| where 3 arrays 1000000 | 354.8 us | 253.3 us | 1.40 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000000 masked | 737.2 us | 968.2 us | 0.76 |
| add 100000 masked | 77.6 us | 16.4 us | 4.73 |
| add 1000000 masked | 714.7 us | 165.5 us | 4.32 |
| anom 1000000 masked | 1.77 ms | 937.7 us | 1.89 |
| argmax 1000000 masked | 552.6 us | 253.6 us | 2.18 |
| average 1000000 masked | 1.00 ms | 404.0 us | 2.49 |
| compressed 1000000 masked | 661.4 us | 489.5 us | 1.35 |
| concatenate 1000000 masked | 264.0 us | 318.1 us | 0.83 |
| count 1000000 masked | 196.0 us | 118.3 us | 1.66 |
| cumsum 1000000 masked | 5.57 ms | 1.82 ms | 3.06 |
| divide 1000000 masked | 2.27 ms | 1.91 ms | 1.19 |
| exp 1000000 masked | 1.09 ms | 3.13 ms | 0.35 |
| filled 1000000 masked | 520.9 us | 199.4 us | 2.61 |
| floor 1000000 masked | 736.6 us | 908.8 us | 0.81 |
| greater 1000000 masked | 508.2 us | 374.7 us | 1.36 |
| log 1000000 masked | 3.02 ms | 3.39 ms | 0.89 |
| masked_greater 1000000 | 2.89 ms | 943.3 us | 3.06 |
| masked_invalid 1000000 | 2.98 ms | 183.4 us | 16.24 |
| max 1000000 masked | 542.0 us | 255.7 us | 2.12 |
| maximum 1000000 masked | 2.10 ms | 2.08 ms | 1.01 |
| mean 100000 masked | 85.4 us | 38.2 us | 2.24 |
| mean 1000000 masked | 806.9 us | 388.6 us | 2.08 |
| mean axis1 1000x1000 masked | 863.0 us | 395.5 us | 2.18 |
| median 1000000 masked | 8.51 ms | 1.26 ms | 6.77 |
| min 1000000 masked | 540.3 us | 246.1 us | 2.19 |
| multiply 1000000 masked | 722.3 us | 215.1 us | 3.36 |
| ptp 1000000 masked | 1.08 ms | 507.6 us | 2.12 |
| sin 1000000 masked | 7.15 ms | 7.00 ms | 1.02 |
| sort 1000000 masked | 24.34 ms | 11.30 ms | 2.15 |
| sqrt 100000 masked | 243.1 us | 269.4 us | 0.90 |
| sqrt 1000000 masked | 2.38 ms | 1.71 ms | 1.39 |
| std 1000000 masked | 3.34 ms | 2.12 ms | 1.58 |
| std axis0 1000x1000 masked | 3.28 ms | 2.88 ms | 1.14 |
| subtract 1000000 masked | 708.6 us | 207.7 us | 3.41 |
| sum 100000 masked | 63.5 us | 30.3 us | 2.09 |
| sum 1000000 masked | 595.0 us | 279.7 us | 2.13 |
| sum axis0 1000x1000 masked | 599.1 us | 636.7 us | 0.94 |
| var 100000 masked | 363.2 us | 127.2 us | 2.85 |
| var 1000000 masked | 3.32 ms | 2.06 ms | 1.61 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| append 2x1000000 | 239.9 us | 1.13 ms | 0.21 |
| boolean mask 1000000 | 584.7 us | 345.5 us | 1.69 |
| broadcast_to copy 1000 -> 1000x1000 | 60.9 us | 60.6 us | 1.00 |
| column_stack 2x100000 | 35.1 us | 364.9 us | 0.10 |
| concatenate 2x1000 | 478 ns | 127 ns | 3.76 |
| concatenate 2x1000000 | 203.3 us | 196.1 us | 1.04 |
| concatenate axis0 2x256x256 | 12.8 us | 12.4 us | 1.03 |
| concatenate axis1 2x256x256 | 14.9 us | 28.7 us | 0.52 |
| extract 1000000 | 400.5 us | 421.2 us | 0.95 |
| flatnonzero 1000000 | 2.01 ms | 579.6 us | 3.47 |
| flatten transposed 1000x1000 | 443.3 us | 406.5 us | 1.09 |
| flip 1000000 | 192.3 us | 98.4 us | 1.96 |
| flipud copy 1000x1000 | 116.2 us | 111.4 us | 1.04 |
| hstack 2x256x256 | 15.4 us | 28.8 us | 0.53 |
| nonzero 1000000 | 2.04 ms | 7.15 ms | 0.29 |
| pad constant 100000 | 16.7 us | 240.7 us | 0.07 |
| pad edge 256x256 | 20.0 us | 237.9 us | 0.08 |
| pad reflect 100000 | 17.8 us | 245.8 us | 0.07 |
| repeat 100000 x 5 | 112.0 us | 102.5 us | 1.09 |
| repeat axis0 256x256 x 3 | 16.5 us | 17.5 us | 0.94 |
| repeat axis1 256x256 x 3 | 52.6 us | 45.2 us | 1.16 |
| reshape copy 1000x1000 -> 500x2000 | 429.5 us | 395.2 us | 1.09 |
| resize 100000 -> 300000 | 31.8 us | 342.5 us | 0.09 |
| roll 100000 | 14.3 us | 10.3 us | 1.39 |
| roll 1000000 | 102.2 us | 98.4 us | 1.04 |
| roll axis1 1000x1000 | 127.4 us | 224.9 us | 0.57 |
| rot90 copy 1000x1000 | 446.7 us | 395.1 us | 1.13 |
| stack 2x100000 | 21.3 us | 21.0 us | 1.01 |
| stack 2x1000000 | 209.8 us | 196.9 us | 1.07 |
| swapaxes copy 1000x1000 | 432.8 us | 394.8 us | 1.10 |
| take 100000 of 1000000 | 67.1 us | 71.8 us | 0.93 |
| take 100000 of 1000000 axis0 1000x1000 | 49.88 ms | 52.78 ms | 0.94 |
| take_along_axis 256x256 | 122.2 us | 178.7 us | 0.68 |
| tile 1000 x 100 | 6.6 us | 5.2 us | 1.27 |
| tile 256x256 x (2,2) | 41.6 us | 62.1 us | 0.67 |
| transpose copy 1000x1000 | 429.6 us | 379.6 us | 1.13 |
| transpose copy 1024x1024 | 4.86 ms | 1.15 ms | 4.22 |
| transpose copy 256x256 | 59.8 us | 36.3 us | 1.65 |
| transpose copy 64x64 | 1.1 us | 1.5 us | 0.70 |
| tril 1000x1000 | 650.0 us | 1.46 ms | 0.45 |
| triu 1000x1000 | 638.9 us | 1.47 ms | 0.43 |
| vstack 2x256x256 | 13.4 us | 12.7 us | 1.05 |
| where 1000 | 1.5 us | 502 ns | 2.93 |
| where 100000 | 38.2 us | 39.7 us | 0.96 |
| where 1000000 | 401.6 us | 391.2 us | 1.03 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanargmax 1000 | 4.1 us | 541 ns | 7.51 |
| nanargmax 100000 | 53.7 us | 54.2 us | 0.99 |
| nanargmax 1000000 | 521.5 us | 513.6 us | 1.02 |
| nanargmin 1000 | 4.0 us | 542 ns | 7.43 |
| nanargmin 100000 | 53.8 us | 51.8 us | 1.04 |
| nanargmin 1000000 | 517.8 us | 512.2 us | 1.01 |
| nancumsum 1000 | 4.7 us | 1.0 us | 4.51 |
| nancumsum 100000 | 267.1 us | 101.6 us | 2.63 |
| nancumsum 1000000 | 2.80 ms | 3.39 ms | 0.83 |
| nanmax 1000 | 1.7 us | 89 ns | 18.49 |
| nanmax 100000 | 6.4 us | 4.7 us | 1.37 |
| nanmax 1000000 | 57.4 us | 49.7 us | 1.16 |
| nanmax axis1 1000x1000 | 149.6 us | 392.3 us | 0.38 |
| nanmean 1000 | 5.8 us | 609 ns | 9.46 |
| nanmean 100000 | 82.1 us | 41.0 us | 2.00 |
| nanmean 1000000 | 766.5 us | 415.5 us | 1.84 |
| nanmean axis0 1000x1000 | 732.4 us | 504.6 us | 1.45 |
| nanmean axis1 1000x1000 | 783.7 us | 540.4 us | 1.45 |
| nanmedian 1000 | 8.7 us | 3.1 us | 2.81 |
| nanmedian 100000 | 303.4 us | 144.7 us | 2.10 |
| nanmedian 1000000 | 2.93 ms | 1.63 ms | 1.79 |
| nanmin 1000 | 1.7 us | 89 ns | 18.59 |
| nanmin 100000 | 6.1 us | 4.6 us | 1.32 |
| nanmin 1000000 | 57.0 us | 49.0 us | 1.16 |
| nanpercentile 100000 | 627.0 us | 154.7 us | 4.05 |
| nanprod 1000 | 3.1 us | 747 ns | 4.14 |
| nanprod 100000 | 100.9 us | 74.7 us | 1.35 |
| nanprod 1000000 | 1.00 ms | 731.2 us | 1.37 |
| nanstd 1000 | 13.2 us | 1.3 us | 10.04 |
| nanstd 100000 | 176.3 us | 83.8 us | 2.10 |
| nanstd 1000000 | 1.66 ms | 1.79 ms | 0.93 |
| nanstd axis0 1000x1000 | 1.76 ms | 1.97 ms | 0.89 |
| nansum 1000 | 2.7 us | 258 ns | 10.46 |
| nansum 100000 | 58.6 us | 28.2 us | 2.08 |
| nansum 1000000 | 535.1 us | 275.3 us | 1.94 |
| nansum axis0 1000x1000 | 540.7 us | 288.1 us | 1.88 |
| nansum axis1 1000x1000 | 558.9 us | 287.1 us | 1.95 |
| nanvar 1000 | 12.7 us | 1.3 us | 9.91 |
| nanvar 100000 | 174.5 us | 84.0 us | 2.08 |
| nanvar 1000000 | 1.67 ms | 1.76 ms | 0.95 |

## numerics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| convolve 10000 x 10000 full | 37.13 ms | 37.02 ms | 1.00 |
| convolve 100000 x 101 same | 2.77 ms | 3.32 ms | 0.83 |
| convolve 100000 x 6 full | 75.9 us | 248.7 us | 0.31 |
| correlate 100000 x 101 same | 2.79 ms | 7.26 ms | 0.38 |
| correlate 100000 x 101 valid | 2.78 ms | 7.36 ms | 0.38 |
| interp 100000 in 1000 | 872.0 us | 919.3 us | 0.95 |
| trapezoid 1000000 | 559.4 us | 335.2 us | 1.67 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| Chebyshev call deg 5, 100000 | 247.9 us | 635.5 us | 0.39 |
| Chebyshev call deg 5, 1000000 | 7.56 ms | 6.39 ms | 1.18 |
| Hermite call deg 5, 100000 | 273.2 us | 639.8 us | 0.43 |
| Legendre call deg 5, 100000 | 325.7 us | 869.3 us | 0.37 |
| Polynomial call deg 5, 100000 | 191.4 us | 309.2 us | 0.62 |
| Polynomial call deg 5, 1000000 | 3.20 ms | 3.04 ms | 1.05 |
| chebfit deg 10, 1000 | 108.4 us | 121.6 us | 0.89 |
| chebfit deg 5, 10000 | 370.6 us | 638.2 us | 0.58 |
| chebval deg 20, 100000 | 963.7 us | 3.03 ms | 0.32 |
| chebvander deg 10, 100000 | 529.0 us | 3.92 ms | 0.14 |
| hermval deg 20, 100000 | 1.14 ms | 2.93 ms | 0.39 |
| legval deg 20, 100000 | 1.44 ms | 4.42 ms | 0.33 |
| polyder deg 100 | 2.1 us | 111 ns | 18.77 |
| polydiv deg 100 by deg 20 | 547.6 us | 894 ns | 612.69 |
| polyfit deg 10, 100000 | 12.72 ms | 7.02 ms | 1.81 |
| polyfit deg 3, 1000 | 56.5 us | 27.0 us | 2.09 |
| polyfit deg 5, 10000 | 648.1 us | 278.0 us | 2.33 |
| polyint deg 100 | 2.2 us | 177 ns | 12.53 |
| polymul deg 100 x deg 100 | 14.5 us | 830 ns | 17.51 |
| polynomial.polyfit deg 5, 10000 | 367.8 us | 647.0 us | 0.57 |
| polynomial.polyval deg 20, 100000 | 607.9 us | 1.01 ms | 0.60 |
| polynomial.polyvander deg 10, 100000 | 317.4 us | 3.59 ms | 0.09 |
| polyval deg 20, 100000 | 681.4 us | 603.5 us | 1.13 |
| polyval deg 20, 1000000 | 8.09 ms | 5.99 ms | 1.35 |
| polyval deg 5, 1000 | 6.4 us | 1.2 us | 5.32 |
| polyval deg 5, 100000 | 205.0 us | 116.7 us | 1.76 |
| polyval deg 5, 1000000 | 2.12 ms | 1.16 ms | 1.83 |
| roots deg 100 | 1.80 ms | 2.35 ms | 0.77 |
| roots deg 20 | 40.4 us | 29.0 us | 1.40 |
| roots deg 50 | 217.5 us | 160.8 us | 1.35 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState beta 1000000 | 37.82 ms | 31.95 ms | 1.18 |
| RandomState binomial 1000000 | 20.94 ms | 34.07 ms | 0.61 |
| RandomState exponential 1000000 | 7.34 ms | 5.93 ms | 1.24 |
| RandomState gamma 1000000 | 18.91 ms | 15.76 ms | 1.20 |
| RandomState normal 1000000 | 10.42 ms | 8.66 ms | 1.20 |
| RandomState permutation 100000 | 918.2 us | 531.4 us | 1.73 |
| RandomState poisson 1000000 | 36.73 ms | 40.03 ms | 0.92 |
| RandomState rand 1000 | 3.3 us | 2.1 us | 1.55 |
| RandomState rand 1000000 | 3.01 ms | 2.10 ms | 1.43 |
| RandomState randint 1000000 | 2.55 ms | 1.66 ms | 1.54 |
| RandomState randn 1000000 | 9.60 ms | 8.43 ms | 1.14 |
| RandomState shuffle 100000 | 900.0 us | 716.0 us | 1.26 |
| RandomState uniform 1000000 | 3.56 ms | 2.14 ms | 1.66 |
| default_rng beta 1000 | 27.9 us | 20.7 us | 1.35 |
| default_rng beta 100000 | 2.74 ms | 2.06 ms | 1.33 |
| default_rng beta 1000000 | 27.19 ms | 20.44 ms | 1.33 |
| default_rng binomial n 10 1000 | 20.6 us | 37.8 us | 0.54 |
| default_rng binomial n 10 100000 | 2.01 ms | 3.75 ms | 0.54 |
| default_rng binomial n 10 1000000 | 20.09 ms | 37.64 ms | 0.53 |
| default_rng binomial n 1000 1000 | 25.8 us | 33.3 us | 0.78 |
| default_rng binomial n 1000 100000 | 2.54 ms | 3.32 ms | 0.77 |
| default_rng binomial n 1000 1000000 | 25.30 ms | 33.22 ms | 0.76 |
| default_rng chisquare 1000000 | 14.21 ms | 11.39 ms | 1.25 |
| default_rng choice weighted 100000 of 100 | 2.87 ms | 445.4 us | 6.43 |
| default_rng choice with replacement 100000 of 1000 | 164.1 us | 143.5 us | 1.14 |
| default_rng choice without replacement 1000 of 1000000 | 12.0 us | 6.7 us | 1.81 |
| default_rng exponential 1000 | 4.2 us | 2.2 us | 1.94 |
| default_rng exponential 100000 | 381.6 us | 211.6 us | 1.80 |
| default_rng exponential 1000000 | 3.82 ms | 2.12 ms | 1.80 |
| default_rng gamma 1000 | 14.8 us | 11.2 us | 1.33 |
| default_rng gamma 100000 | 1.43 ms | 1.14 ms | 1.26 |
| default_rng gamma 1000000 | 14.13 ms | 11.41 ms | 1.24 |
| default_rng geometric 1000000 | 8.24 ms | 5.66 ms | 1.46 |
| default_rng gumbel 1000000 | 9.53 ms | 7.81 ms | 1.22 |
| default_rng hypergeometric 1000000 | 48.20 ms | 43.83 ms | 1.10 |
| default_rng integers 1000 | 3.5 us | 1.5 us | 2.38 |
| default_rng integers 100000 | 161.9 us | 144.0 us | 1.12 |
| default_rng integers 1000000 | 1.62 ms | 1.47 ms | 1.10 |
| default_rng laplace 1000000 | 10.62 ms | 4.69 ms | 2.26 |
| default_rng logistic 1000000 | 5.60 ms | 4.60 ms | 1.22 |
| default_rng lognormal 1000 | 11.7 us | 8.8 us | 1.33 |
| default_rng lognormal 100000 | 1.13 ms | 880.5 us | 1.28 |
| default_rng lognormal 1000000 | 11.33 ms | 8.77 ms | 1.29 |
| default_rng negative_binomial 1000000 | 48.04 ms | 34.71 ms | 1.38 |
| default_rng normal 1000 | 8.8 us | 5.4 us | 1.61 |
| default_rng normal 100000 | 857.0 us | 537.7 us | 1.59 |
| default_rng normal 1000000 | 8.33 ms | 5.45 ms | 1.53 |
| default_rng pareto 1000000 | 11.67 ms | 9.62 ms | 1.21 |
| default_rng permutation 100000 | 783.3 us | 543.6 us | 1.44 |
| default_rng permutation 1000000 | 7.70 ms | 5.21 ms | 1.48 |
| default_rng poisson lam 100 1000 | 23.3 us | 22.6 us | 1.03 |
| default_rng poisson lam 100 100000 | 2.29 ms | 2.26 ms | 1.01 |
| default_rng poisson lam 100 1000000 | 22.77 ms | 22.69 ms | 1.00 |
| default_rng poisson lam 5 1000 | 31.7 us | 22.6 us | 1.40 |
| default_rng poisson lam 5 100000 | 3.12 ms | 2.22 ms | 1.40 |
| default_rng poisson lam 5 1000000 | 31.16 ms | 22.22 ms | 1.40 |
| default_rng random 1000 | 2.9 us | 1.1 us | 2.58 |
| default_rng random 100000 | 249.9 us | 108.6 us | 2.30 |
| default_rng random 1000000 | 2.44 ms | 1.09 ms | 2.24 |
| default_rng random float32 1000000 | 1.29 ms | 700.1 us | 1.84 |
| default_rng rayleigh 1000000 | 4.20 ms | 2.25 ms | 1.87 |
| default_rng shuffle 100000 | 770.5 us | 531.3 us | 1.45 |
| default_rng shuffle 1000000 | 7.57 ms | 5.13 ms | 1.47 |
| default_rng standard_cauchy 1000000 | 15.77 ms | 10.66 ms | 1.48 |
| default_rng standard_exponential 1000 | 3.7 us | 2.1 us | 1.73 |
| default_rng standard_exponential 100000 | 332.3 us | 210.6 us | 1.58 |
| default_rng standard_exponential 1000000 | 3.33 ms | 2.11 ms | 1.58 |
| default_rng standard_gamma 1000000 | 27.04 ms | 22.69 ms | 1.19 |
| default_rng standard_normal 1000 | 7.7 us | 5.2 us | 1.47 |
| default_rng standard_normal 100000 | 734.8 us | 519.4 us | 1.41 |
| default_rng standard_normal 1000000 | 7.25 ms | 5.26 ms | 1.38 |
| default_rng standard_normal float32 1000000 | 7.13 ms | 5.21 ms | 1.37 |
| default_rng standard_t 1000000 | 22.01 ms | 16.05 ms | 1.37 |
| default_rng uniform 1000 | 3.5 us | 1.2 us | 2.91 |
| default_rng uniform 100000 | 252.7 us | 116.6 us | 2.17 |
| default_rng uniform 1000000 | 2.53 ms | 1.18 ms | 2.15 |
| default_rng weibull 1000000 | 9.96 ms | 8.85 ms | 1.13 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 1000 | 893 ns | 193 ns | 4.63 |
| any 100000 | 7.8 us | 10.4 us | 0.75 |
| any 1000000 | 86.5 us | 104.4 us | 0.83 |
| argmax 1000 | 191 ns | 100 ns | 1.92 |
| argmax 100000 | 6.4 us | 4.7 us | 1.37 |
| argmax 1000000 | 64.6 us | 50.3 us | 1.28 |
| argmax axis1 1000x1000 | 74.2 us | 362.7 us | 0.20 |
| argmax axis1 256x256 | 5.5 us | 26.5 us | 0.21 |
| argmax int64 100000 | 5.1 us | 5.2 us | 0.97 |
| argmax int64 1000000 | 56.1 us | 51.9 us | 1.08 |
| argmin 1000 | 188 ns | 99 ns | 1.89 |
| argmin 100000 | 6.4 us | 4.8 us | 1.34 |
| argmin 1000000 | 65.9 us | 53.3 us | 1.24 |
| argmin axis0 1000x1000 | 506.2 us | 994.5 us | 0.51 |
| argmin axis0 256x256 | 68.9 us | 64.2 us | 1.07 |
| average 1000 | 1.7 us | 404 ns | 4.16 |
| average 100000 | 13.8 us | 51.5 us | 0.27 |
| average 1000000 | 110.1 us | 706.9 us | 0.16 |
| average weighted 1000000 | 416.3 us | 547.3 us | 0.76 |
| count_nonzero 1000 | 434 ns | 100 ns | 4.37 |
| count_nonzero 100000 | 29.5 us | 14.5 us | 2.04 |
| count_nonzero 1000000 | 298.6 us | 151.0 us | 1.98 |
| cumprod 1000 | 2.6 us | 972 ns | 2.68 |
| cumprod 100000 | 215.6 us | 100.6 us | 2.14 |
| cumprod 1000000 | 2.24 ms | 1.59 ms | 1.41 |
| cumsum 1000 | 2.6 us | 786 ns | 3.36 |
| cumsum 100000 | 217.9 us | 82.1 us | 2.65 |
| cumsum 1000000 | 2.20 ms | 2.56 ms | 0.86 |
| cumsum axis0 1000x1000 | 2.21 ms | 2.08 ms | 1.06 |
| cumsum axis0 256x256 | 525.8 us | 101.3 us | 5.19 |
| cumsum axis1 1000x1000 | 2.18 ms | 762.1 us | 2.86 |
| cumsum axis1 256x256 | 148.3 us | 42.7 us | 3.47 |
| cumsum f32 100000 | 220.9 us | 57.7 us | 3.83 |
| cumsum f32 1000000 | 2.20 ms | 597.9 us | 3.68 |
| cumsum int64 100000 | 21.5 us | 63.9 us | 0.34 |
| cumsum int64 1000000 | 209.5 us | 1.27 ms | 0.16 |
| diff 1000 | 1.2 us | 186 ns | 6.20 |
| diff 100000 | 12.6 us | 11.1 us | 1.13 |
| diff 1000000 | 126.1 us | 110.6 us | 1.14 |
| diff n=2 1000000 | 255.1 us | 208.8 us | 1.22 |
| max 1000 | 403 ns | 100 ns | 4.05 |
| max 100000 | 5.0 us | 4.7 us | 1.07 |
| max 1000000 | 53.6 us | 52.2 us | 1.03 |
| max axis0 1000x1000 | 102.8 us | 75.6 us | 1.36 |
| max axis0 256x256 | 10.6 us | 4.5 us | 2.34 |
| max axis1 1000x1000 | 101.0 us | 62.3 us | 1.62 |
| max axis1 256x256 | 15.4 us | 4.8 us | 3.22 |
| max f32 100000 | 2.7 us | 3.0 us | 0.89 |
| max f32 1000000 | 25.5 us | 38.0 us | 0.67 |
| max int64 100000 | 4.1 us | 5.1 us | 0.80 |
| max int64 1000000 | 56.4 us | 52.1 us | 1.08 |
| mean 1000 | 1.2 us | 98 ns | 12.52 |
| mean 100000 | 13.1 us | 6.5 us | 2.02 |
| mean 1000000 | 107.5 us | 67.1 us | 1.60 |
| mean axis0 1000x1000 | 73.6 us | 66.4 us | 1.11 |
| mean axis0 256x256 | 9.2 us | 4.0 us | 2.27 |
| mean axis1 1000x1000 | 117.2 us | 163.0 us | 0.72 |
| mean axis1 256x256 | 10.9 us | 10.3 us | 1.06 |
| median 1000 | 6.1 us | 3.1 us | 1.97 |
| median 100000 | 86.2 us | 90.3 us | 0.95 |
| median axis1 1000x1000 | 2.01 ms | 4.49 ms | 0.45 |
| median axis1 256x256 | 85.4 us | 350.9 us | 0.24 |
| min 1000 | 398 ns | 99 ns | 4.01 |
| min 100000 | 5.0 us | 4.7 us | 1.08 |
| min 1000000 | 53.4 us | 51.9 us | 1.03 |
| min axis0 1000x1000 | 102.6 us | 75.8 us | 1.35 |
| min axis0 256x256 | 10.6 us | 4.6 us | 2.29 |
| prod 1000 | 884 ns | 589 ns | 1.50 |
| prod 100000 | 54.4 us | 55.2 us | 0.99 |
| prod 1000000 | 557.0 us | 555.7 us | 1.00 |
| ptp 1000 | 1.4 us | 351 ns | 3.93 |
| ptp 100000 | 11.0 us | 9.5 us | 1.15 |
| ptp 1000000 | 109.2 us | 100.8 us | 1.08 |
| ptp axis0 1000x1000 | 204.1 us | 193.3 us | 1.06 |
| ptp axis0 256x256 | 19.6 us | 10.0 us | 1.97 |
| std 1000 | 4.4 us | 341 ns | 13.03 |
| std 100000 | 47.2 us | 35.1 us | 1.34 |
| std 1000000 | 421.4 us | 368.3 us | 1.14 |
| std axis0 1000x1000 | 438.9 us | 1.93 ms | 0.23 |
| std axis0 256x256 | 38.8 us | 107.9 us | 0.36 |
| std axis1 1000x1000 | 587.3 us | 777.9 us | 0.76 |
| std axis1 256x256 | 46.0 us | 43.8 us | 1.05 |
| sum 1000 | 470 ns | 97 ns | 4.86 |
| sum 100000 | 12.3 us | 6.5 us | 1.91 |
| sum 1000000 | 106.4 us | 72.5 us | 1.47 |
| sum axis0 1000x1000 | 72.8 us | 65.7 us | 1.11 |
| sum axis0 256x256 | 8.1 us | 4.0 us | 2.04 |
| sum axis1 1000x1000 | 116.6 us | 63.4 us | 1.84 |
| sum axis1 256x256 | 9.9 us | 4.0 us | 2.46 |
| sum c128 100000 | 14.4 us | 13.2 us | 1.10 |
| sum c128 1000000 | 142.4 us | 125.5 us | 1.13 |
| sum f32 100000 | 12.4 us | 6.0 us | 2.07 |
| sum f32 1000000 | 104.3 us | 60.5 us | 1.72 |
| sum int64 100000 | 9.7 us | 4.4 us | 2.19 |
| sum int64 1000000 | 94.9 us | 51.5 us | 1.84 |
| var 1000 | 4.2 us | 310 ns | 13.53 |
| var 100000 | 47.4 us | 35.3 us | 1.34 |
| var 1000000 | 425.0 us | 368.5 us | 1.15 |
| var axis0 1000x1000 | 467.1 us | 395.2 us | 1.18 |
| var axis0 256x256 | 38.1 us | 23.1 us | 1.65 |
| var axis1 1000x1000 | 590.9 us | 383.5 us | 1.54 |
| var axis1 256x256 | 44.6 us | 27.9 us | 1.60 |

## sets

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| intersect1d 100000 | 2.21 ms | 1.97 ms | 1.12 |
| isin 100000 in 1000 | 177.3 us | 2.11 ms | 0.08 |
| isin 1000000 in 1000 | 1.86 ms | 20.93 ms | 0.09 |
| isin floats 100000 in 1000 | 740.2 us | 69.6 us | 10.63 |
| isin invert 100000 in 1000 | 177.9 us | 2.07 ms | 0.09 |
| setdiff1d 100000 | 2.21 ms | 3.42 ms | 0.65 |
| setxor1d 100000 | 2.22 ms | 1.97 ms | 1.13 |
| union1d 100000 | 2.25 ms | 2.00 ms | 1.13 |
| unique 1000000 ints | 10.21 ms | 11.19 ms | 0.91 |
| unique_all 100000 ints | 1.28 ms | 933.9 us | 1.37 |
| unique_counts 100000 ints | 283.7 us | 925.3 us | 0.31 |
| unique_inverse 100000 ints | 507.5 us | 926.7 us | 0.55 |
| unique_values 100000 ints | 1.02 ms | 932.7 us | 1.10 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argpartition 1000000 | 1.12 ms | 4.56 ms | 0.24 |
| argsort 1000 | 5.4 us | 3.4 us | 1.60 |
| argsort 100000 | 421.4 us | 358.3 us | 1.18 |
| argsort 1000000 | 4.62 ms | 5.92 ms | 0.78 |
| argsort axis1 256x256 | 177.5 us | 428.7 us | 0.41 |
| argsort int64 100000 | 266.3 us | 800.7 us | 0.33 |
| argsort int64 1000000 | 1.82 ms | 10.10 ms | 0.18 |
| argsort presorted 1000000 | 1.18 ms | 1.00 ms | 1.17 |
| argsort random 1000000 | 2.32 ms | 19.73 ms | 0.12 |
| lexsort 2 keys 100000 | 1.05 ms | 877.6 us | 1.20 |
| partition 100000 | 89.7 us | 77.9 us | 1.15 |
| partition 1000000 | 803.8 us | 227.6 us | 3.53 |
| searchsorted 1000 in 100000 | 12.2 us | 9.1 us | 1.35 |
| searchsorted 100000 in 1000000 | 1.35 ms | 1.06 ms | 1.27 |
| searchsorted right 100000 in 1000000 | 1.40 ms | 1.04 ms | 1.35 |
| sort 1000 | 2.0 us | 3.3 us | 0.61 |
| sort 100000 | 101.6 us | 77.9 us | 1.30 |
| sort 1000000 | 982.6 us | 248.4 us | 3.96 |
| sort axis0 1000x1000 | 2.63 ms | 5.07 ms | 0.52 |
| sort axis1 1000x1000 | 1.86 ms | 3.40 ms | 0.55 |
| sort f32 100000 | 76.7 us | 185.3 us | 0.41 |
| sort f32 1000000 | 665.1 us | 1.88 ms | 0.35 |
| sort int64 100000 | 234.5 us | 365.5 us | 0.64 |
| sort int64 1000000 | 822.1 us | 3.50 ms | 0.23 |
| sort presorted 1000000 | 769.7 us | 225.3 us | 3.42 |
| sort random 1000000 | 1.06 ms | 2.25 ms | 0.47 |
| sort reversed 1000000 | 820.1 us | 281.7 us | 2.91 |
| unique 100000 ints | 1.06 ms | 934.2 us | 1.13 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 100000 | 76.3 us | 64.0 us | 1.19 |
| bincount 1000000 | 746.6 us | 678.9 us | 1.10 |
| bincount weighted 1000000 | 821.9 us | 1.45 ms | 0.57 |
| corrcoef 100x10000 | 18.83 ms | 6.31 ms | 2.98 |
| corrcoef 10x10000 | 248.0 us | 96.8 us | 2.56 |
| corrcoef two vectors 100000 | 199.1 us | 138.8 us | 1.43 |
| cov 100x10000 | 18.68 ms | 6.47 ms | 2.89 |
| cov 10x10000 | 242.9 us | 102.5 us | 2.37 |
| cov two vectors 100000 | 194.2 us | 138.3 us | 1.40 |
| digitize 100000 into 100 bins | 467.8 us | 958.4 us | 0.49 |
| digitize 1000000 into 100 bins | 4.66 ms | 9.60 ms | 0.49 |
| histogram 1000 100 bins | 22.3 us | 2.5 us | 8.78 |
| histogram 100000 100 bins | 487.7 us | 245.5 us | 1.99 |
| histogram 1000000 100 bins | 4.71 ms | 2.61 ms | 1.81 |
| histogram 1000000 1000 bins | 4.66 ms | 2.50 ms | 1.87 |
| histogram weighted 1000000 100 bins | 4.83 ms | 7.44 ms | 0.65 |
| histogram2d 100000 50x50 bins | 1.35 ms | 1.40 ms | 0.97 |
| median 1000000 | 2.06 ms | 927.7 us | 2.22 |
| percentile 1000 | 17.2 us | 2.9 us | 6.00 |
| percentile 100000 | 352.0 us | 105.0 us | 3.35 |
| percentile 1000000 | 3.67 ms | 1.21 ms | 3.04 |
| quantile 3 levels 1000000 | 6.01 ms | 1.05 ms | 5.71 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 1000 | 3.7 us | 3.2 us | 1.16 |
| strings.add 100000 | 352.9 us | 313.9 us | 1.12 |
| strings.capitalize 1000 | 104.3 us | 4.5 us | 23.29 |
| strings.capitalize 100000 | 10.71 ms | 445.7 us | 24.02 |
| strings.center 100000 | 486.3 us | 573.0 us | 0.85 |
| strings.count 100000 | 424.0 us | 389.5 us | 1.09 |
| strings.endswith 100000 | 167.9 us | 177.8 us | 0.94 |
| strings.equal 100000 | 156.5 us | 253.0 us | 0.62 |
| strings.find 1000 | 6.4 us | 5.4 us | 1.19 |
| strings.find 100000 | 557.0 us | 544.0 us | 1.02 |
| strings.greater_equal 100000 | 188.1 us | 235.9 us | 0.80 |
| strings.isalnum 100000 | 2.16 ms | 563.6 us | 3.83 |
| strings.isalpha 100000 | 504.1 us | 132.2 us | 3.81 |
| strings.isdigit 100000 | 234.5 us | 113.0 us | 2.08 |
| strings.islower 100000 | 528.3 us | 324.5 us | 1.63 |
| strings.isupper 100000 | 438.9 us | 255.8 us | 1.72 |
| strings.less 100000 | 180.9 us | 233.3 us | 0.78 |
| strings.ljust 100000 | 474.7 us | 384.3 us | 1.24 |
| strings.lower 1000 | 93.8 us | 4.6 us | 20.41 |
| strings.lower 100000 | 9.89 ms | 443.7 us | 22.28 |
| strings.lstrip 100000 | 243.1 us | 223.1 us | 1.09 |
| strings.multiply 100000 | 614.7 us | 473.3 us | 1.30 |
| strings.not_equal 100000 | 147.5 us | 234.5 us | 0.63 |
| strings.replace 1000 | 20.8 us | 12.9 us | 1.62 |
| strings.replace 100000 | 1.47 ms | 1.30 ms | 1.14 |
| strings.rfind 100000 | 633.1 us | 584.9 us | 1.08 |
| strings.rjust 100000 | 443.3 us | 410.2 us | 1.08 |
| strings.rstrip 100000 | 234.6 us | 211.9 us | 1.11 |
| strings.startswith 1000 | 2.7 us | 1.6 us | 1.68 |
| strings.startswith 100000 | 189.9 us | 157.8 us | 1.20 |
| strings.str_len 100000 | 53.7 us | 136.2 us | 0.39 |
| strings.strip 100000 | 289.9 us | 272.1 us | 1.07 |
| strings.swapcase 100000 | 11.37 ms | 389.4 us | 29.19 |
| strings.title 1000 | 107.4 us | 75.9 us | 1.41 |
| strings.title 100000 | 10.75 ms | 7.65 ms | 1.41 |
| strings.upper 1000 | 93.2 us | 3.8 us | 24.40 |
| strings.upper 100000 | 9.12 ms | 486.2 us | 18.76 |
| strings.zfill 100000 | 458.8 us | 791.1 us | 0.58 |

## windows

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bartlett 100000 | 124.8 us | 31.0 us | 4.03 |
| bartlett 1000000 | 1.42 ms | 310.4 us | 4.56 |
| blackman 100000 | 1.44 ms | 1.20 ms | 1.20 |
| blackman 1000000 | 14.84 ms | 12.07 ms | 1.23 |
| hamming 100000 | 718.2 us | 604.3 us | 1.19 |
| hamming 1000000 | 7.24 ms | 6.02 ms | 1.20 |
| hanning 100000 | 717.7 us | 600.7 us | 1.19 |
| hanning 1000000 | 7.17 ms | 6.03 ms | 1.19 |
| kaiser 100000 | 2.05 ms | 11.86 ms | 0.17 |
| kaiser 1000000 | 26.76 ms | 119.03 ms | 0.22 |
