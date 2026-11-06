# num-rs against NumPy

806 cases compared of 806. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.19**; num-rs is faster in 550 cases, slower in 256.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| bitwise | 16 | 1.19 | bitwise_and 100000 (1.01) |
| broadcast | 9 | 1.92 | where (1000,1000) vs scalar (1.05) |
| creation | 12 | 0.44 | identity 1000 (0.07) |
| datetime | 9 | 0.26 | datetime64 - datetime64 (0.12) |
| elementwise | 165 | 0.80 | cbrt 1000000 (0.06) |
| fft | 33 | 1.12 | fftshift 1000x1000 (0.27) |
| linalg | 69 | 1.58 | einsum i,i-> 1000000 (0.05) |
| logic | 42 | 1.38 | array_equal 1000000 (0.16) |
| ma | 39 | 1.89 | exp 1000000 masked (0.33) |
| manipulation | 45 | 0.75 | pad constant 100000 (0.07) |
| nanfuncs | 40 | 2.35 | nanmax axis1 1000x1000 (0.46) |
| numerics | 7 | 0.78 | convolve 100000 x 6 full (0.30) |
| polynomial | 30 | 1.27 | polynomial.polyvander deg 10, 100000 (0.09) |
| random | 77 | 1.36 | default_rng binomial n 10 100000 (0.53) |
| reductions | 102 | 1.44 | cumsum int64 1000000 (0.19) |
| sets | 13 | 0.61 | isin 1000000 in 1000 (0.07) |
| sorting | 28 | 0.83 | argsort random 1000000 (0.13) |
| statistics | 22 | 1.84 | digitize 100000 into 100 bins (0.48) |
| strings | 38 | 2.02 | strings.str_len 100000 (0.39) |
| windows | 10 | 1.05 | kaiser 100000 (0.17) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| einsum i,i-> 1000000 | 188.8 us | 3.73 ms | 0.05 |
| cbrt 1000000 | 425.8 us | 7.14 ms | 0.06 |
| cbrt 100000 | 44.1 us | 734.5 us | 0.06 |
| pad constant 100000 | 16.3 us | 239.7 us | 0.07 |
| identity 1000 | 54.6 us | 787.5 us | 0.07 |
| diag 1000 from vector | 54.1 us | 773.9 us | 0.07 |
| eye 1000 | 55.3 us | 783.2 us | 0.07 |
| pad reflect 100000 | 17.1 us | 237.9 us | 0.07 |
| isin 1000000 in 1000 | 1.72 ms | 23.49 ms | 0.07 |
| resize 100000 -> 300000 | 31.1 us | 424.6 us | 0.07 |
| isin invert 100000 in 1000 | 175.5 us | 2.35 ms | 0.07 |
| isin 100000 in 1000 | 175.6 us | 2.34 ms | 0.07 |
| column_stack 2x100000 | 35.1 us | 466.9 us | 0.08 |
| astype int64 from f64 1000000 | 193.0 us | 2.55 ms | 0.08 |
| astype int64 from f64 100000 | 19.6 us | 251.3 us | 0.08 |
| einsum i,j->ij 1000 | 237.4 us | 2.98 ms | 0.08 |
| pad edge 256x256 | 18.8 us | 226.6 us | 0.08 |
| polynomial.polyvander deg 10, 100000 | 319.0 us | 3.57 ms | 0.09 |
| cbrt 1000 | 687 ns | 7.4 us | 0.09 |
| arctan 100000 | 52.1 us | 535.7 us | 0.10 |
| sin f32 100000 | 28.2 us | 287.6 us | 0.10 |
| arctan 1000000 | 527.8 us | 5.36 ms | 0.10 |
| sin f32 1000000 | 285.4 us | 2.88 ms | 0.10 |
| kron 32x32 | 420.3 us | 3.97 ms | 0.11 |
| chebvander deg 10, 100000 | 517.0 us | 4.79 ms | 0.11 |
| tan 100000 | 65.7 us | 560.5 us | 0.12 |
| tan 1000000 | 656.6 us | 5.59 ms | 0.12 |
| datetime64 - datetime64 | 29.1 us | 241.5 us | 0.12 |
| meshgrid 1000x1000 | 176.0 us | 1.42 ms | 0.12 |
| datetime64 less | 30.1 us | 240.3 us | 0.13 |
| datetime64 + timedelta64 | 31.2 us | 247.7 us | 0.13 |
| argsort random 1000000 | 2.22 ms | 17.65 ms | 0.13 |
| datetime64 - timedelta64 | 31.2 us | 247.5 us | 0.13 |
| tanh 1000000 | 589.2 us | 4.65 ms | 0.13 |
| tanh 100000 | 59.2 us | 466.8 us | 0.13 |
| timedelta64 add | 29.1 us | 221.8 us | 0.13 |
| log10 1000000 | 458.2 us | 3.31 ms | 0.14 |
| arctan 1000 | 772 ns | 5.4 us | 0.14 |
| arctan2 100000 | 112.4 us | 763.1 us | 0.15 |
| arctan2 1000000 | 1.13 ms | 7.65 ms | 0.15 |
| log10 100000 | 49.3 us | 328.4 us | 0.15 |
| array_equal 1000000 | 83.0 us | 535.0 us | 0.16 |
| array_equal 100000 | 8.9 us | 57.1 us | 0.16 |
| log f32 100000 | 18.2 us | 115.5 us | 0.16 |
| log f32 1000000 | 183.0 us | 1.15 ms | 0.16 |
| log1p 1000000 | 465.6 us | 2.89 ms | 0.16 |
| tan 1000 | 922 ns | 5.6 us | 0.16 |
| log1p 100000 | 47.9 us | 285.5 us | 0.17 |
| kaiser 100000 | 2.00 ms | 11.69 ms | 0.17 |
| arctan2 1000 | 1.4 us | 7.7 us | 0.18 |
| sinh 1000000 | 538.5 us | 2.97 ms | 0.18 |
| sinh 100000 | 54.2 us | 298.0 us | 0.18 |
| tanh 1000 | 863 ns | 4.7 us | 0.18 |
| cumsum int64 1000000 | 205.4 us | 1.09 ms | 0.19 |
| argsort int64 1000000 | 1.79 ms | 8.97 ms | 0.20 |
| kaiser 1000000 | 23.93 ms | 116.96 ms | 0.20 |
| average 1000000 | 107.0 us | 518.2 us | 0.21 |
| log10 1000 | 741 ns | 3.3 us | 0.22 |
| norm matrix 1-norm 1000x1000 | 196.4 us | 850.7 us | 0.23 |
| sort int64 1000000 | 816.4 us | 3.52 ms | 0.23 |
| argpartition 1000000 | 997.3 us | 4.28 ms | 0.23 |
| argmax axis1 1000x1000 | 71.4 us | 304.6 us | 0.23 |
| log2 1000000 | 431.4 us | 1.81 ms | 0.24 |
| argmax axis1 256x256 | 5.4 us | 22.0 us | 0.24 |
| log2 100000 | 45.0 us | 181.2 us | 0.25 |
| median axis1 256x256 | 86.0 us | 345.8 us | 0.25 |
| log1p 1000 | 757 ns | 2.9 us | 0.26 |
| inner vectors 1000000 | 360.4 us | 1.35 ms | 0.27 |
| std axis0 1000x1000 | 446.9 us | 1.67 ms | 0.27 |
| average 100000 | 13.6 us | 50.7 us | 0.27 |
| fftshift 1000x1000 | 125.7 us | 467.1 us | 0.27 |
| expm1 100000 | 61.3 us | 227.7 us | 0.27 |
| expm1 1000000 | 612.5 us | 2.27 ms | 0.27 |
| sinh 1000 | 818 ns | 3.0 us | 0.27 |
| append 2x1000000 | 232.8 us | 846.7 us | 0.27 |
| log 1000000 | 447.0 us | 1.60 ms | 0.28 |
| log 100000 | 47.0 us | 159.1 us | 0.30 |
| nonzero 1000000 | 2.01 ms | 6.75 ms | 0.30 |
| convolve 100000 x 6 full | 74.0 us | 246.5 us | 0.30 |
| arange 1000000 | 183.2 us | 602.1 us | 0.30 |
| legval deg 20, 100000 | 1.37 ms | 4.31 ms | 0.32 |
| einsum ij,j->i 1000x1000 | 190.1 us | 593.8 us | 0.32 |
| unique_counts 100000 ints | 279.7 us | 868.5 us | 0.32 |
| exp2 1000000 | 409.6 us | 1.26 ms | 0.33 |
| exp2 100000 | 41.0 us | 125.5 us | 0.33 |
| exp 1000000 masked | 1.01 ms | 3.09 ms | 0.33 |
| cumsum int64 100000 | 21.2 us | 64.0 us | 0.33 |
| angle c128 100000 | 274.0 us | 818.8 us | 0.33 |
| std axis0 256x256 | 38.1 us | 112.3 us | 0.34 |
| sort f32 1000000 | 633.4 us | 1.86 ms | 0.34 |
| angle c128 1000000 | 2.75 ms | 8.07 ms | 0.34 |
| is_busday | 63.8 us | 184.7 us | 0.35 |
| datetime64 astype M | 310.4 us | 898.6 us | 0.35 |
| exp f32 1000000 | 246.4 us | 713.1 us | 0.35 |
| argsort int64 100000 | 264.0 us | 758.9 us | 0.35 |
| exp f32 100000 | 25.0 us | 70.1 us | 0.36 |
| Legendre call deg 5, 100000 | 315.4 us | 847.7 us | 0.37 |
| expm1 1000 | 876 ns | 2.3 us | 0.38 |
| Chebyshev call deg 5, 100000 | 240.9 us | 626.7 us | 0.38 |
| hermval deg 20, 100000 | 1.12 ms | 2.90 ms | 0.39 |
| strings.str_len 100000 | 53.0 us | 135.1 us | 0.39 |
| log2 1000 | 725 ns | 1.8 us | 0.39 |
| sort f32 100000 | 74.4 us | 185.8 us | 0.40 |
| argsort axis1 256x256 | 175.0 us | 427.2 us | 0.41 |
| rfftn 64x64x64 | 685.9 us | 1.63 ms | 0.42 |
| Hermite call deg 5, 100000 | 272.4 us | 629.7 us | 0.43 |
| rint 1000000 | 107.6 us | 248.0 us | 0.43 |
| roll axis1 1000x1000 | 124.0 us | 283.7 us | 0.44 |
| log 1000 | 717 ns | 1.6 us | 0.44 |
| fftshift 1000000 | 99.8 us | 226.8 us | 0.44 |
| rint 100000 | 11.1 us | 25.1 us | 0.44 |
| hstack 2x256x256 | 15.7 us | 35.3 us | 0.45 |
| triu 1000x1000 | 626.0 us | 1.39 ms | 0.45 |
| rfft2 256x256 | 124.2 us | 275.2 us | 0.45 |
| nanmax axis1 1000x1000 | 146.3 us | 321.1 us | 0.46 |
| tril 1000x1000 | 627.2 us | 1.37 ms | 0.46 |
| digitize 100000 into 100 bins | 456.2 us | 948.5 us | 0.48 |
| rfft2 1024x1024 | 2.21 ms | 4.58 ms | 0.48 |
| digitize 1000000 into 100 bins | 4.57 ms | 9.43 ms | 0.48 |
| einsum ij->j 1000x1000 | 189.2 us | 386.7 us | 0.49 |
| median axis1 1000x1000 | 1.99 ms | 4.01 ms | 0.50 |
| logspace 100000 | 305.4 us | 590.1 us | 0.52 |
| vdot vectors 1000000 | 356.8 us | 686.0 us | 0.52 |
| histogram weighted 1000000 100 bins | 4.64 ms | 8.85 ms | 0.52 |
| default_rng binomial n 10 100000 | 1.97 ms | 3.74 ms | 0.53 |
| exp2 1000 | 684 ns | 1.3 us | 0.53 |
| default_rng binomial n 10 1000000 | 19.69 ms | 37.25 ms | 0.53 |
| geomspace 100000 | 316.3 us | 598.2 us | 0.53 |
| strings.not_equal 100000 | 143.0 us | 267.8 us | 0.53 |
| concatenate axis1 2x256x256 | 15.1 us | 28.1 us | 0.54 |
| default_rng binomial n 10 1000 | 20.1 us | 37.3 us | 0.54 |
| tile 256x256 x (2,2) | 40.0 us | 73.9 us | 0.54 |
| strings.equal 100000 | 139.5 us | 249.7 us | 0.56 |
| polynomial.polyfit deg 5, 10000 | 355.5 us | 632.9 us | 0.56 |
| power 1000 | 2.0 us | 3.6 us | 0.57 |
| strings.zfill 100000 | 449.8 us | 785.9 us | 0.57 |
| transpose copy 64x64 | 1.1 us | 1.9 us | 0.57 |
| chebfit deg 5, 10000 | 362.0 us | 616.1 us | 0.59 |
| fft prime 10007 | 321.0 us | 540.3 us | 0.59 |
| argmin axis0 1000x1000 | 507.2 us | 839.1 us | 0.60 |
| timedelta64 floor_divide | 49.4 us | 81.7 us | 0.60 |
| sort axis0 1000x1000 | 2.54 ms | 4.19 ms | 0.61 |
| sort axis1 1000x1000 | 1.83 ms | 3.02 ms | 0.61 |
| tri 1000 | 415.0 us | 683.0 us | 0.61 |
| RandomState binomial 1000000 | 20.56 ms | 33.75 ms | 0.61 |
| sort 1000 | 2.0 us | 3.3 us | 0.61 |
| matmul matrix-vector 1000x1000 | 344.9 us | 562.2 us | 0.61 |
| polynomial.polyval deg 20, 100000 | 579.5 us | 938.1 us | 0.62 |
| sort int64 100000 | 231.0 us | 368.9 us | 0.63 |
| mean axis1 1000x1000 | 116.2 us | 183.6 us | 0.63 |
| strings.less 100000 | 160.2 us | 250.1 us | 0.64 |
| unique_inverse 100000 ints | 562.1 us | 868.5 us | 0.65 |
| Polynomial call deg 5, 100000 | 180.5 us | 278.7 us | 0.65 |
| bincount weighted 1000000 | 800.5 us | 1.22 ms | 0.66 |
| absolute 1000000 masked | 653.8 us | 974.1 us | 0.67 |
| correlate 100000 x 101 valid | 2.67 ms | 3.88 ms | 0.69 |
| take_along_axis 256x256 | 121.9 us | 176.1 us | 0.69 |
| isnan 100000 | 6.7 us | 9.6 us | 0.70 |
| correlate 100000 x 101 same | 2.69 ms | 3.85 ms | 0.70 |
| fmod 1000000 | 1.13 ms | 1.62 ms | 0.70 |
| floor 1000000 masked | 658.8 us | 942.6 us | 0.70 |
| isnan 1000000 | 70.1 us | 98.1 us | 0.71 |
| chebval deg 20, 100000 | 943.5 us | 1.31 ms | 0.72 |
| fft axis1 256x256 | 119.3 us | 164.7 us | 0.72 |
| fmod 100000 | 121.0 us | 166.4 us | 0.73 |
| setdiff1d 100000 | 2.20 ms | 3.01 ms | 0.73 |
| strings.greater_equal 100000 | 183.9 us | 250.0 us | 0.74 |
| sort random 1000000 | 1.18 ms | 1.59 ms | 0.74 |
| repeat axis0 256x256 x 3 | 16.1 us | 21.4 us | 0.75 |
| default_rng binomial n 1000 100000 | 2.48 ms | 3.30 ms | 0.75 |
| convolve 100000 x 101 same | 2.67 ms | 3.55 ms | 0.75 |
| max f32 1000000 | 27.1 us | 36.0 us | 0.75 |
| default_rng binomial n 1000 1000000 | 24.78 ms | 32.86 ms | 0.75 |
| irfft 1048576 | 4.89 ms | 6.48 ms | 0.75 |
| default_rng binomial n 1000 1000 | 25.2 us | 33.2 us | 0.76 |
| take 100000 of 1000000 | 58.8 us | 77.4 us | 0.76 |
| trace 1000x1000 | 1.1 us | 1.4 us | 0.76 |
| roots deg 100 | 1.77 ms | 2.31 ms | 0.77 |
| multiply c128 100000 | 23.5 us | 30.6 us | 0.77 |
| average weighted 1000000 | 370.7 us | 481.7 us | 0.77 |
| true_divide int64 100000 | 57.1 us | 74.1 us | 0.77 |
| true_divide int64 1000000 | 582.8 us | 756.1 us | 0.77 |
| cumsum 1000000 | 2.25 ms | 2.86 ms | 0.79 |
| exp 100000 | 45.5 us | 57.6 us | 0.79 |
| all 100000 | 8.1 us | 10.2 us | 0.79 |
| exp 1000000 | 461.7 us | 578.5 us | 0.80 |
| where 1000000 | 378.7 us | 471.1 us | 0.80 |
| any 100000 | 8.1 us | 10.1 us | 0.80 |
| outer 1000 | 301.4 us | 374.3 us | 0.81 |
| isfinite 1000000 | 77.0 us | 95.4 us | 0.81 |
| fft2 1000x1000 | 5.79 ms | 7.11 ms | 0.82 |
| isfinite 100000 | 7.8 us | 9.6 us | 0.82 |
| fmod 1000 | 1.4 us | 1.7 us | 0.83 |
| max int64 100000 | 4.3 us | 5.2 us | 0.83 |
| stack 2x100000 | 21.6 us | 25.9 us | 0.83 |
| any 1000000 | 87.3 us | 104.0 us | 0.84 |
| argsort 1000000 | 4.55 ms | 5.40 ms | 0.84 |
| all 1000000 | 85.2 us | 101.1 us | 0.84 |
| nancumsum 1000000 | 2.65 ms | 3.13 ms | 0.85 |
| strings.center 100000 | 478.2 us | 552.3 us | 0.87 |
| add 1000000 | 106.7 us | 121.4 us | 0.88 |
| reshape copy 1000x1000 -> 500x2000 | 422.9 us | 480.6 us | 0.88 |
| max f32 100000 | 2.6 us | 3.0 us | 0.89 |
| multiply 1000000 | 106.4 us | 119.6 us | 0.89 |
| interp 100000 in 1000 | 837.2 us | 931.5 us | 0.90 |
| std axis1 1000x1000 | 585.5 us | 649.6 us | 0.90 |
| chebfit deg 10, 1000 | 104.9 us | 116.1 us | 0.90 |
| RandomState poisson 1000000 | 35.83 ms | 39.57 ms | 0.91 |
| strings.endswith 100000 | 161.9 us | 177.8 us | 0.91 |
| concatenate 1000000 masked | 241.4 us | 263.7 us | 0.92 |
| fft c128 1048576 | 10.21 ms | 11.12 ms | 0.92 |
| less_equal 1000000 | 104.2 us | 113.3 us | 0.92 |
| repeat axis1 256x256 x 3 | 52.6 us | 57.1 us | 0.92 |
| exp 1000 | 695 ns | 753 ns | 0.92 |
| Polynomial call deg 5, 1000000 | 2.56 ms | 2.77 ms | 0.92 |
| absolute 1000000 | 107.4 us | 115.8 us | 0.93 |
| rfft 100000 | 390.5 us | 419.4 us | 0.93 |
| greater 1000000 | 107.2 us | 114.7 us | 0.93 |
| ifft c128 1048576 | 11.14 ms | 11.91 ms | 0.94 |
| vstack 2x256x256 | 13.6 us | 14.5 us | 0.94 |
| equal 1000000 | 103.3 us | 110.3 us | 0.94 |
| swapaxes copy 1000x1000 | 426.7 us | 455.0 us | 0.94 |
| sum axis0 1000x1000 masked | 583.2 us | 622.0 us | 0.94 |
| log 1000000 masked | 3.01 ms | 3.21 ms | 0.94 |
| isinf 1000000 | 83.4 us | 88.5 us | 0.94 |
| rot90 copy 1000x1000 | 429.6 us | 455.8 us | 0.94 |
| extract 1000000 | 391.0 us | 414.1 us | 0.94 |
| unique 1000000 ints | 10.11 ms | 10.69 ms | 0.95 |
| not_equal 1000000 | 102.8 us | 108.4 us | 0.95 |
| rfft 65536 | 202.9 us | 213.5 us | 0.95 |
| flatten transposed 1000x1000 | 430.7 us | 453.0 us | 0.95 |
| where 100000 | 38.1 us | 40.1 us | 0.95 |
| cos 100000 | 657.8 us | 688.5 us | 0.96 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.39 ms | 0.96 |
| argmax int64 100000 | 5.0 us | 5.2 us | 0.96 |
| isinf 100000 | 8.5 us | 8.8 us | 0.96 |
| cos 1000000 | 6.56 ms | 6.80 ms | 0.96 |
| median 100000 | 85.9 us | 88.8 us | 0.97 |
| cholesky 64 | 17.6 us | 18.1 us | 0.97 |
| conjugate c128 100000 | 22.4 us | 23.1 us | 0.97 |
| std axis1 256x256 | 44.2 us | 45.4 us | 0.97 |
| nanargmin 1000000 | 503.5 us | 515.5 us | 0.98 |
| minimum 100000 | 16.3 us | 16.7 us | 0.98 |
| convolve 10000 x 10000 full | 35.38 ms | 36.18 ms | 0.98 |
| prod 1000000 | 538.7 us | 549.1 us | 0.98 |
| cos 1000 | 6.8 us | 6.9 us | 0.98 |
| maximum int64 1000000 | 143.8 us | 146.1 us | 0.98 |
| add c128 1000000 | 296.6 us | 301.0 us | 0.99 |
| nanargmax 1000000 | 501.2 us | 508.5 us | 0.99 |
| logical_and 1000000 | 21.1 us | 21.4 us | 0.99 |
| irfft 65536 | 228.9 us | 231.3 us | 0.99 |
| nanstd 1000000 | 1.60 ms | 1.61 ms | 1.00 |
| default_rng poisson lam 100 100000 | 2.24 ms | 2.25 ms | 1.00 |
| not_equal 100000 | 12.0 us | 12.0 us | 1.00 |
| default_rng poisson lam 100 1000000 | 22.53 ms | 22.57 ms | 1.00 |
| logical_or 1000000 | 21.4 us | 21.4 us | 1.00 |

## bitwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bitwise_and 100000 | 17.0 us | 16.8 us | 1.01 |
| bitwise_and 1000000 | 177.7 us | 143.1 us | 1.24 |
| bitwise_and bool 1000000 | 21.2 us | 20.8 us | 1.02 |
| bitwise_count 100000 | 27.1 us | 16.8 us | 1.61 |
| bitwise_count 1000000 | 270.6 us | 169.7 us | 1.59 |
| bitwise_or 100000 | 17.1 us | 16.7 us | 1.02 |
| bitwise_or 1000000 | 148.1 us | 144.0 us | 1.03 |
| bitwise_xor 100000 | 17.0 us | 16.5 us | 1.03 |
| bitwise_xor 1000000 | 146.7 us | 144.7 us | 1.01 |
| invert 100000 | 10.9 us | 10.2 us | 1.07 |
| invert 1000000 | 98.7 us | 94.4 us | 1.05 |
| left_shift by 3 100000 | 11.1 us | 10.2 us | 1.08 |
| left_shift by 3 1000000 | 100.7 us | 95.6 us | 1.05 |
| packbits 1000000 | 835.3 us | 301.9 us | 2.77 |
| right_shift by 3 100000 | 11.8 us | 10.2 us | 1.15 |
| right_shift by 3 1000000 | 108.4 us | 96.9 us | 1.12 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 217.9 us | 118.2 us | 1.84 |
| add (1000,1000)+(1000,1) | 256.9 us | 99.7 us | 2.58 |
| add (256,256)+(256,) | 13.2 us | 6.3 us | 2.10 |
| divide (1000,1000)/(1000,) | 241.5 us | 189.0 us | 1.28 |
| maximum (1000,1000),(1000,) | 194.9 us | 108.5 us | 1.80 |
| multiply (1000,1)*(1,1000) | 330.5 us | 55.4 us | 5.97 |
| multiply scalar 1000000 | 117.1 us | 97.0 us | 1.21 |
| subtract (1000,1000)-(1000,) | 210.5 us | 104.5 us | 2.01 |
| where (1000,1000) vs scalar | 394.7 us | 377.4 us | 1.05 |

## creation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| arange 1000000 | 183.2 us | 602.1 us | 0.30 |
| diag 1000 from vector | 54.1 us | 773.9 us | 0.07 |
| eye 1000 | 55.3 us | 783.2 us | 0.07 |
| full 1000000 | 92.0 us | 49.2 us | 1.87 |
| geomspace 100000 | 316.3 us | 598.2 us | 0.53 |
| identity 1000 | 54.6 us | 787.5 us | 0.07 |
| linspace 1000000 | 307.7 us | 117.9 us | 2.61 |
| logspace 100000 | 305.4 us | 590.1 us | 0.52 |
| meshgrid 1000x1000 | 176.0 us | 1.42 ms | 0.12 |
| ones 1000000 | 92.0 us | 49.3 us | 1.87 |
| tri 1000 | 415.0 us | 683.0 us | 0.61 |
| vander 100000 x 5 | 1.75 ms | 701.0 us | 2.50 |

## datetime

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| datetime64 + timedelta64 | 31.2 us | 247.7 us | 0.13 |
| datetime64 - datetime64 | 29.1 us | 241.5 us | 0.12 |
| datetime64 - timedelta64 | 31.2 us | 247.5 us | 0.13 |
| datetime64 astype M | 310.4 us | 898.6 us | 0.35 |
| datetime64 less | 30.1 us | 240.3 us | 0.13 |
| is_busday | 63.8 us | 184.7 us | 0.35 |
| timedelta64 abs | 20.4 us | 7.2 us | 2.83 |
| timedelta64 add | 29.1 us | 221.8 us | 0.13 |
| timedelta64 floor_divide | 49.4 us | 81.7 us | 0.60 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 352 ns | 82 ns | 4.28 |
| absolute 100000 | 11.5 us | 10.0 us | 1.15 |
| absolute 1000000 | 107.4 us | 115.8 us | 0.93 |
| absolute f32 100000 | 3.8 us | 3.2 us | 1.19 |
| absolute f32 1000000 | 59.5 us | 54.1 us | 1.10 |
| add 1000 | 352 ns | 130 ns | 2.72 |
| add 100000 | 11.5 us | 11.4 us | 1.01 |
| add 1000000 | 106.7 us | 121.4 us | 0.88 |
| add astype f32 1000000 | 85.3 us | 83.1 us | 1.03 |
| add c128 100000 | 22.5 us | 22.3 us | 1.01 |
| add c128 1000000 | 296.6 us | 301.0 us | 0.99 |
| add f32 100000 | 4.3 us | 3.4 us | 1.27 |
| add f32 1000000 | 61.3 us | 55.2 us | 1.11 |
| add int64 100000 | 11.0 us | 10.5 us | 1.05 |
| add int64 1000000 | 117.3 us | 96.8 us | 1.21 |
| add scalar 1000 | 451 ns | 132 ns | 3.41 |
| add scalar 100000 | 10.9 us | 10.4 us | 1.04 |
| add scalar 1000000 | 117.8 us | 94.5 us | 1.25 |
| angle c128 100000 | 274.0 us | 818.8 us | 0.33 |
| angle c128 1000000 | 2.75 ms | 8.07 ms | 0.34 |
| arctan 1000 | 772 ns | 5.4 us | 0.14 |
| arctan 100000 | 52.1 us | 535.7 us | 0.10 |
| arctan 1000000 | 527.8 us | 5.36 ms | 0.10 |
| arctan2 1000 | 1.4 us | 7.7 us | 0.18 |
| arctan2 100000 | 112.4 us | 763.1 us | 0.15 |
| arctan2 1000000 | 1.13 ms | 7.65 ms | 0.15 |
| astype f64 from int64 100000 | 19.5 us | 12.1 us | 1.61 |
| astype f64 from int64 1000000 | 193.0 us | 124.1 us | 1.55 |
| astype int64 from f64 100000 | 19.6 us | 251.3 us | 0.08 |
| astype int64 from f64 1000000 | 193.0 us | 2.55 ms | 0.08 |
| cbrt 1000 | 687 ns | 7.4 us | 0.09 |
| cbrt 100000 | 44.1 us | 734.5 us | 0.06 |
| cbrt 1000000 | 425.8 us | 7.14 ms | 0.06 |
| ceil 1000 | 339 ns | 87 ns | 3.89 |
| ceil 100000 | 11.1 us | 10.3 us | 1.09 |
| ceil 1000000 | 107.1 us | 94.9 us | 1.13 |
| clip 1000 | 1.4 us | 94 ns | 14.85 |
| clip 100000 | 21.6 us | 10.5 us | 2.07 |
| clip 1000000 | 211.0 us | 113.4 us | 1.86 |
| clip int64 1000 | 2.3 us | 103 ns | 22.39 |
| clip int64 100000 | 41.2 us | 10.7 us | 3.84 |
| conjugate c128 100000 | 22.4 us | 23.1 us | 0.97 |
| conjugate c128 1000000 | 445.5 us | 297.3 us | 1.50 |
| copy 100000 | 10.2 us | 9.7 us | 1.05 |
| copy 1000000 | 112.1 us | 93.7 us | 1.20 |
| copysign 1000 | 572 ns | 110 ns | 5.18 |
| copysign 100000 | 29.1 us | 16.8 us | 1.73 |
| copysign 1000000 | 306.3 us | 144.6 us | 2.12 |
| cos 1000 | 6.8 us | 6.9 us | 0.98 |
| cos 100000 | 657.8 us | 688.5 us | 0.96 |
| cos 1000000 | 6.56 ms | 6.80 ms | 0.96 |
| divide 1000 | 459 ns | 290 ns | 1.58 |
| divide 100000 | 20.9 us | 19.6 us | 1.07 |
| divide 1000000 | 195.7 us | 184.0 us | 1.06 |
| divide f32 100000 | 8.0 us | 6.8 us | 1.18 |
| divide f32 1000000 | 92.5 us | 74.2 us | 1.25 |
| exp 1000 | 695 ns | 753 ns | 0.92 |
| exp 100000 | 45.5 us | 57.6 us | 0.79 |
| exp 1000000 | 461.7 us | 578.5 us | 0.80 |
| exp f32 100000 | 25.0 us | 70.1 us | 0.36 |
| exp f32 1000000 | 246.4 us | 713.1 us | 0.35 |
| exp2 1000 | 684 ns | 1.3 us | 0.53 |
| exp2 100000 | 41.0 us | 125.5 us | 0.33 |
| exp2 1000000 | 409.6 us | 1.26 ms | 0.33 |
| expm1 1000 | 876 ns | 2.3 us | 0.38 |
| expm1 100000 | 61.3 us | 227.7 us | 0.27 |
| expm1 1000000 | 612.5 us | 2.27 ms | 0.27 |
| floor 1000 | 338 ns | 87 ns | 3.88 |
| floor 100000 | 11.1 us | 10.2 us | 1.08 |
| floor 1000000 | 108.6 us | 94.4 us | 1.15 |
| floor_divide 1000 | 4.8 us | 2.9 us | 1.66 |
| floor_divide 100000 | 458.7 us | 285.2 us | 1.61 |
| floor_divide 1000000 | 4.56 ms | 2.87 ms | 1.59 |
| floor_divide int64 100000 | 129.9 us | 122.2 us | 1.06 |
| floor_divide int64 1000000 | 1.31 ms | 1.27 ms | 1.03 |
| fmod 1000 | 1.4 us | 1.7 us | 0.83 |
| fmod 100000 | 121.0 us | 166.4 us | 0.73 |
| fmod 1000000 | 1.13 ms | 1.62 ms | 0.70 |
| hypot 1000 | 2.8 us | 2.5 us | 1.12 |
| hypot 100000 | 264.2 us | 245.0 us | 1.08 |
| hypot 1000000 | 2.61 ms | 2.55 ms | 1.02 |
| isnan 1000000 | 70.1 us | 98.1 us | 0.71 |
| log 1000 | 717 ns | 1.6 us | 0.44 |
| log 100000 | 47.0 us | 159.1 us | 0.30 |
| log 1000000 | 447.0 us | 1.60 ms | 0.28 |
| log f32 100000 | 18.2 us | 115.5 us | 0.16 |
| log f32 1000000 | 183.0 us | 1.15 ms | 0.16 |
| log10 1000 | 741 ns | 3.3 us | 0.22 |
| log10 100000 | 49.3 us | 328.4 us | 0.15 |
| log10 1000000 | 458.2 us | 3.31 ms | 0.14 |
| log1p 1000 | 757 ns | 2.9 us | 0.26 |
| log1p 100000 | 47.9 us | 285.5 us | 0.17 |
| log1p 1000000 | 465.6 us | 2.89 ms | 0.16 |
| log2 1000 | 725 ns | 1.8 us | 0.39 |
| log2 100000 | 45.0 us | 181.2 us | 0.25 |
| log2 1000000 | 431.4 us | 1.81 ms | 0.24 |
| maximum 1000 | 366 ns | 130 ns | 2.81 |
| maximum 100000 | 17.1 us | 16.5 us | 1.03 |
| maximum 1000000 | 155.4 us | 149.8 us | 1.04 |
| maximum f32 100000 | 7.4 us | 6.8 us | 1.09 |
| maximum f32 1000000 | 80.4 us | 75.2 us | 1.07 |
| maximum int64 100000 | 16.5 us | 16.2 us | 1.02 |
| maximum int64 1000000 | 143.8 us | 146.1 us | 0.98 |
| minimum 1000 | 349 ns | 113 ns | 3.08 |
| minimum 100000 | 16.3 us | 16.7 us | 0.98 |
| minimum 1000000 | 154.1 us | 146.5 us | 1.05 |
| mod 1000 | 4.3 us | 2.7 us | 1.62 |
| mod 100000 | 410.2 us | 258.7 us | 1.59 |
| mod 1000000 | 4.08 ms | 2.59 ms | 1.58 |
| multiply 1000 | 341 ns | 130 ns | 2.63 |
| multiply 100000 | 11.5 us | 10.7 us | 1.07 |
| multiply 1000000 | 106.4 us | 119.6 us | 0.89 |
| multiply c128 100000 | 23.5 us | 30.6 us | 0.77 |
| multiply c128 1000000 | 391.7 us | 379.7 us | 1.03 |
| multiply f32 100000 | 3.8 us | 3.5 us | 1.10 |
| multiply f32 1000000 | 61.5 us | 56.1 us | 1.10 |
| multiply int64 100000 | 14.6 us | 12.8 us | 1.14 |
| multiply int64 1000000 | 143.1 us | 124.2 us | 1.15 |
| negative 1000 | 303 ns | 86 ns | 3.51 |
| negative 100000 | 10.5 us | 10.4 us | 1.02 |
| negative 1000000 | 95.8 us | 94.8 us | 1.01 |
| power 1000 | 2.0 us | 3.6 us | 0.57 |
| power 100000 | 165.6 us | 157.0 us | 1.05 |
| power 1000000 | 1.65 ms | 857.4 us | 1.92 |
| power arrays 1000000 | 986.4 us | 847.6 us | 1.16 |
| reciprocal 1000 | 619 ns | 224 ns | 2.77 |
| reciprocal 100000 | 37.4 us | 18.8 us | 1.99 |
| reciprocal 1000000 | 370.1 us | 182.6 us | 2.03 |
| remainder int64 100000 | 129.1 us | 112.2 us | 1.15 |
| remainder int64 1000000 | 1.29 ms | 1.14 ms | 1.13 |
| rint 1000 | 325 ns | 312 ns | 1.04 |
| rint 100000 | 11.1 us | 25.1 us | 0.44 |
| rint 1000000 | 107.6 us | 248.0 us | 0.43 |
| sign 1000 | 587 ns | 129 ns | 4.55 |
| sign 100000 | 30.7 us | 11.7 us | 2.62 |
| sign 1000000 | 405.9 us | 120.8 us | 3.36 |
| sin 1000 | 6.7 us | 4.4 us | 1.53 |
| sin 100000 | 658.4 us | 345.6 us | 1.91 |
| sin 1000000 | 6.47 ms | 3.42 ms | 1.89 |
| sin f32 100000 | 28.2 us | 287.6 us | 0.10 |
| sin f32 1000000 | 285.4 us | 2.88 ms | 0.10 |
| sinh 1000 | 818 ns | 3.0 us | 0.27 |
| sinh 100000 | 54.2 us | 298.0 us | 0.18 |
| sinh 1000000 | 538.5 us | 2.97 ms | 0.18 |
| sqrt 1000 | 944 ns | 465 ns | 2.03 |
| sqrt 100000 | 70.4 us | 34.2 us | 2.06 |
| sqrt 1000000 | 710.5 us | 347.6 us | 2.04 |
| sqrt f32 100000 | 21.4 us | 10.4 us | 2.05 |
| sqrt f32 1000000 | 208.0 us | 106.5 us | 1.95 |
| square 1000 | 338 ns | 87 ns | 3.90 |
| square 100000 | 11.0 us | 10.5 us | 1.05 |
| square 1000000 | 110.8 us | 95.3 us | 1.16 |
| square int64 100000 | 11.3 us | 10.6 us | 1.07 |
| square int64 1000000 | 104.6 us | 102.3 us | 1.02 |
| subtract 1000 | 331 ns | 110 ns | 3.01 |
| subtract 100000 | 17.1 us | 16.5 us | 1.04 |
| subtract 1000000 | 184.7 us | 143.6 us | 1.29 |
| tan 1000 | 922 ns | 5.6 us | 0.16 |
| tan 100000 | 65.7 us | 560.5 us | 0.12 |
| tan 1000000 | 656.6 us | 5.59 ms | 0.12 |
| tanh 1000 | 863 ns | 4.7 us | 0.18 |
| tanh 100000 | 59.2 us | 466.8 us | 0.13 |
| tanh 1000000 | 589.2 us | 4.65 ms | 0.13 |
| true_divide int64 100000 | 57.1 us | 74.1 us | 0.77 |
| true_divide int64 1000000 | 582.8 us | 756.1 us | 0.77 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 8.1 us | 4.6 us | 1.77 |
| fft 100000 | 658.0 us | 647.2 us | 1.02 |
| fft 1024 | 6.3 us | 3.5 us | 1.79 |
| fft 1048576 | 12.37 ms | 10.81 ms | 1.14 |
| fft 65536 | 385.6 us | 318.1 us | 1.21 |
| fft axis0 256x256 | 365.1 us | 165.9 us | 2.20 |
| fft axis1 256x256 | 119.3 us | 164.7 us | 0.72 |
| fft c128 1024 | 6.0 us | 3.4 us | 1.76 |
| fft c128 1048576 | 10.21 ms | 11.12 ms | 0.92 |
| fft c128 65536 | 389.1 us | 315.9 us | 1.23 |
| fft prime 10007 | 321.0 us | 540.3 us | 0.59 |
| fft2 1000x1000 | 5.79 ms | 7.11 ms | 0.82 |
| fft2 256x256 | 618.3 us | 313.6 us | 1.97 |
| fft2 64x64 | 19.3 us | 17.3 us | 1.11 |
| fftfreq 1000000 | 571.1 us | 153.8 us | 3.71 |
| fftn 32x32x32 | 258.6 us | 195.8 us | 1.32 |
| fftn 64x64x64 | 4.86 ms | 1.73 ms | 2.81 |
| fftshift 1000000 | 99.8 us | 226.8 us | 0.44 |
| fftshift 1000x1000 | 125.7 us | 467.1 us | 0.27 |
| ifft 1024 | 7.4 us | 3.7 us | 2.00 |
| ifft 65536 | 451.1 us | 332.3 us | 1.36 |
| ifft c128 1048576 | 11.14 ms | 11.91 ms | 0.94 |
| ifft2 256x256 | 503.3 us | 312.7 us | 1.61 |
| irfft 1048576 | 4.89 ms | 6.48 ms | 0.75 |
| irfft 65536 | 228.9 us | 231.3 us | 0.99 |
| rfft 100000 | 390.5 us | 419.4 us | 0.93 |
| rfft 1024 | 4.4 us | 3.0 us | 1.47 |
| rfft 1048576 | 4.46 ms | 4.07 ms | 1.09 |
| rfft 65536 | 202.9 us | 213.5 us | 0.95 |
| rfft2 1024x1024 | 2.21 ms | 4.58 ms | 0.48 |
| rfft2 256x256 | 124.2 us | 275.2 us | 0.45 |
| rfftfreq 1000000 | 234.5 us | 51.8 us | 4.53 |
| rfftn 64x64x64 | 685.9 us | 1.63 ms | 0.42 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 971.7 us | 780.1 us | 1.25 |
| cholesky 512 | 7.21 ms | 4.48 ms | 1.61 |
| cholesky 64 | 17.6 us | 18.1 us | 0.97 |
| det 256 | 1.38 ms | 663.3 us | 2.07 |
| det 512 | 10.83 ms | 4.12 ms | 2.63 |
| det 64 | 25.9 us | 20.6 us | 1.26 |
| dot 256 | 3.49 ms | 530.3 us | 6.59 |
| dot vectors 1000000 | 369.2 us | 187.1 us | 1.97 |
| eig 128 | 2.07 ms | 1.80 ms | 1.15 |
| eig 256 | 14.69 ms | 9.15 ms | 1.60 |
| eig 64 | 309.4 us | 253.4 us | 1.22 |
| eigh 128 | 1.09 ms | 760.8 us | 1.44 |
| eigh 256 | 7.63 ms | 4.52 ms | 1.69 |
| eigh 512 | 60.99 ms | 31.06 ms | 1.96 |
| eigh 64 | 157.2 us | 146.3 us | 1.07 |
| eigvals 128 | 976.5 us | 740.9 us | 1.32 |
| eigvalsh 256 | 2.75 ms | 2.23 ms | 1.23 |
| einsum i,i-> 1000000 | 188.8 us | 3.73 ms | 0.05 |
| einsum i,j->ij 1000 | 237.4 us | 2.98 ms | 0.08 |
| einsum ij,j->i 1000x1000 | 190.1 us | 593.8 us | 0.32 |
| einsum ij,jk->ik 128 | 312.9 us | 142.3 us | 2.20 |
| einsum ij,jk->ik 256 | 2.39 ms | 504.0 us | 4.75 |
| einsum ij->j 1000x1000 | 189.2 us | 386.7 us | 0.49 |
| einsum trace ii 1000 | 1.3 us | 692 ns | 1.89 |
| inner vectors 1000000 | 360.4 us | 1.35 ms | 0.27 |
| inv 128 | 708.5 us | 434.6 us | 1.63 |
| inv 256 | 5.15 ms | 2.56 ms | 2.01 |
| inv 512 | 41.23 ms | 19.63 ms | 2.10 |
| inv 64 | 93.1 us | 73.2 us | 1.27 |
| kron 32x32 | 420.3 us | 3.97 ms | 0.11 |
| lstsq 1000x100 | 3.84 ms | 1.87 ms | 2.05 |
| lstsq 200x50 | 258.2 us | 236.1 us | 1.09 |
| matmul 1024 | 213.00 ms | 13.67 ms | 15.58 |
| matmul 128 | 399.0 us | 144.0 us | 2.77 |
| matmul 256 | 3.51 ms | 511.3 us | 6.87 |
| matmul 512 | 27.27 ms | 2.20 ms | 12.38 |
| matmul 64 | 50.4 us | 20.5 us | 2.45 |
| matmul f32 256 | 3.42 ms | 449.5 us | 7.61 |
| matmul matrix-vector 1000x1000 | 344.9 us | 562.2 us | 0.61 |
| matrix_power 256 ^5 | 10.34 ms | 1.54 ms | 6.73 |
| matrix_power 64 ^8 | 150.5 us | 84.5 us | 1.78 |
| matrix_rank 128 | 705.7 us | 453.8 us | 1.56 |
| norm 1000 | 1.0 us | 196 ns | 5.18 |
| norm 100000 | 36.6 us | 18.1 us | 2.02 |
| norm 1000000 | 365.3 us | 191.6 us | 1.91 |
| norm matrix 1-norm 1000x1000 | 196.4 us | 850.7 us | 0.23 |
| norm matrix 2-norm 256x256 | 8.22 ms | 3.66 ms | 2.25 |
| norm matrix 256x256 | 23.9 us | 10.3 us | 2.33 |
| outer 1000 | 301.4 us | 374.3 us | 0.81 |
| pinv 128 | 3.33 ms | 1.54 ms | 2.16 |
| pinv 256 | 31.22 ms | 9.54 ms | 3.27 |
| pinv 64 | 377.8 us | 291.6 us | 1.30 |
| qr 256 | 6.74 ms | 3.62 ms | 1.86 |
| qr 512 | 55.62 ms | 25.26 ms | 2.20 |
| qr 64 | 89.1 us | 64.6 us | 1.38 |
| slogdet 256 | 1.34 ms | 691.0 us | 1.93 |
| solve 1024 | 77.63 ms | 31.61 ms | 2.46 |
| solve 128 | 191.2 us | 132.8 us | 1.44 |
| solve 256 | 1.37 ms | 719.9 us | 1.90 |
| solve 512 | 10.89 ms | 4.15 ms | 2.63 |
| solve 64 | 28.2 us | 24.1 us | 1.17 |
| svd 128 | 2.06 ms | 1.33 ms | 1.55 |
| svd 256 | 17.99 ms | 8.80 ms | 2.04 |
| svd 64 | 307.9 us | 265.0 us | 1.16 |
| svdvals 256 | 8.50 ms | 3.57 ms | 2.38 |
| svdvals 512 | 70.38 ms | 24.91 ms | 2.83 |
| tensordot axes=1 256 | 3.45 ms | 537.1 us | 6.41 |
| trace 1000x1000 | 1.1 us | 1.4 us | 0.76 |
| vdot vectors 1000000 | 356.8 us | 686.0 us | 0.52 |

## logic

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| all 100000 | 8.1 us | 10.2 us | 0.79 |
| all 1000000 | 85.2 us | 101.1 us | 0.84 |
| allclose 100000 | 108.8 us | 94.9 us | 1.15 |
| allclose 1000000 | 1.51 ms | 961.0 us | 1.57 |
| array_equal 100000 | 8.9 us | 57.1 us | 0.16 |
| array_equal 1000000 | 83.0 us | 535.0 us | 0.16 |
| equal 1000 | 312 ns | 130 ns | 2.40 |
| equal 100000 | 12.0 us | 12.0 us | 1.00 |
| equal 1000000 | 103.3 us | 110.3 us | 0.94 |
| greater 1000 | 306 ns | 129 ns | 2.37 |
| greater 100000 | 12.1 us | 11.9 us | 1.01 |
| greater 1000000 | 107.2 us | 114.7 us | 0.93 |
| isclose 100000 | 119.4 us | 77.4 us | 1.54 |
| isclose 1000000 | 2.09 ms | 801.2 us | 2.61 |
| isfinite 1000 | 327 ns | 118 ns | 2.78 |
| isfinite 100000 | 7.8 us | 9.6 us | 0.82 |
| isfinite 1000000 | 77.0 us | 95.4 us | 0.81 |
| isinf 1000 | 329 ns | 111 ns | 2.97 |
| isinf 100000 | 8.5 us | 8.8 us | 0.96 |
| isinf 1000000 | 83.4 us | 88.5 us | 0.94 |
| isnan 1000 | 307 ns | 118 ns | 2.61 |
| isnan 100000 | 6.7 us | 9.6 us | 0.70 |
| less_equal 1000 | 303 ns | 129 ns | 2.34 |
| less_equal 100000 | 12.0 us | 11.9 us | 1.01 |
| less_equal 1000000 | 104.2 us | 113.3 us | 0.92 |
| logical_and 1000 | 290 ns | 46 ns | 6.27 |
| logical_and 100000 | 1.7 us | 1.2 us | 1.38 |
| logical_and 1000000 | 21.1 us | 21.4 us | 0.99 |
| logical_not 1000 | 250 ns | 33 ns | 7.54 |
| logical_not 100000 | 1.4 us | 846 ns | 1.69 |
| logical_not 1000000 | 14.3 us | 12.9 us | 1.11 |
| logical_or 1000 | 289 ns | 45 ns | 6.47 |
| logical_or 100000 | 1.7 us | 1.3 us | 1.31 |
| logical_or 1000000 | 21.4 us | 21.4 us | 1.00 |
| logical_xor 1000 | 265 ns | 45 ns | 5.95 |
| logical_xor 100000 | 1.4 us | 1.2 us | 1.10 |
| logical_xor 1000000 | 21.6 us | 20.8 us | 1.04 |
| nan_to_num 1000000 | 895.6 us | 379.2 us | 2.36 |
| not_equal 1000 | 311 ns | 131 ns | 2.38 |
| not_equal 100000 | 12.0 us | 12.0 us | 1.00 |
| not_equal 1000000 | 102.8 us | 108.4 us | 0.95 |
| where 3 arrays 1000000 | 345.7 us | 226.7 us | 1.52 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000000 masked | 653.8 us | 974.1 us | 0.67 |
| add 100000 masked | 75.2 us | 16.6 us | 4.54 |
| add 1000000 masked | 680.6 us | 167.5 us | 4.06 |
| anom 1000000 masked | 1.77 ms | 921.3 us | 1.92 |
| argmax 1000000 masked | 537.3 us | 269.0 us | 2.00 |
| average 1000000 masked | 968.8 us | 383.6 us | 2.53 |
| compressed 1000000 masked | 623.1 us | 324.3 us | 1.92 |
| concatenate 1000000 masked | 241.4 us | 263.7 us | 0.92 |
| count 1000000 masked | 191.3 us | 111.6 us | 1.72 |
| cumsum 1000000 masked | 5.38 ms | 3.33 ms | 1.62 |
| divide 1000000 masked | 2.17 ms | 1.88 ms | 1.15 |
| exp 1000000 masked | 1.01 ms | 3.09 ms | 0.33 |
| filled 1000000 masked | 525.4 us | 198.6 us | 2.65 |
| floor 1000000 masked | 658.8 us | 942.6 us | 0.70 |
| greater 1000000 masked | 520.1 us | 377.4 us | 1.38 |
| log 1000000 masked | 3.01 ms | 3.21 ms | 0.94 |
| masked_greater 1000000 | 2.84 ms | 826.3 us | 3.44 |
| masked_invalid 1000000 | 2.86 ms | 179.5 us | 15.95 |
| max 1000000 masked | 530.8 us | 269.3 us | 1.97 |
| maximum 1000000 masked | 2.07 ms | 1.67 ms | 1.24 |
| mean 100000 masked | 84.5 us | 36.5 us | 2.31 |
| mean 1000000 masked | 760.0 us | 383.7 us | 1.98 |
| mean axis1 1000x1000 masked | 839.8 us | 386.3 us | 2.17 |
| median 1000000 masked | 8.08 ms | 1.10 ms | 7.32 |
| min 1000000 masked | 531.4 us | 268.9 us | 1.98 |
| multiply 1000000 masked | 802.4 us | 169.3 us | 4.74 |
| ptp 1000000 masked | 1.06 ms | 534.4 us | 1.99 |
| sin 1000000 masked | 6.88 ms | 6.79 ms | 1.01 |
| sort 1000000 masked | 23.60 ms | 12.43 ms | 1.90 |
| sqrt 100000 masked | 238.4 us | 167.2 us | 1.43 |
| sqrt 1000000 masked | 2.33 ms | 1.69 ms | 1.38 |
| std 1000000 masked | 3.22 ms | 1.91 ms | 1.69 |
| std axis0 1000x1000 masked | 3.10 ms | 2.89 ms | 1.07 |
| subtract 1000000 masked | 707.4 us | 171.2 us | 4.13 |
| sum 100000 masked | 62.5 us | 27.9 us | 2.24 |
| sum 1000000 masked | 569.4 us | 283.2 us | 2.01 |
| sum axis0 1000x1000 masked | 583.2 us | 622.0 us | 0.94 |
| var 100000 masked | 348.9 us | 118.3 us | 2.95 |
| var 1000000 masked | 3.42 ms | 1.99 ms | 1.72 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| append 2x1000000 | 232.8 us | 846.7 us | 0.27 |
| boolean mask 1000000 | 574.2 us | 350.7 us | 1.64 |
| broadcast_to copy 1000 -> 1000x1000 | 60.9 us | 57.8 us | 1.05 |
| column_stack 2x100000 | 35.1 us | 466.9 us | 0.08 |
| concatenate 2x1000 | 506 ns | 137 ns | 3.70 |
| concatenate 2x1000000 | 241.4 us | 190.0 us | 1.27 |
| concatenate axis0 2x256x256 | 12.5 us | 11.4 us | 1.09 |
| concatenate axis1 2x256x256 | 15.1 us | 28.1 us | 0.54 |
| extract 1000000 | 391.0 us | 414.1 us | 0.94 |
| flatnonzero 1000000 | 2.03 ms | 558.1 us | 3.64 |
| flatten transposed 1000x1000 | 430.7 us | 453.0 us | 0.95 |
| flip 1000000 | 242.5 us | 117.5 us | 2.06 |
| flipud copy 1000x1000 | 113.9 us | 106.3 us | 1.07 |
| hstack 2x256x256 | 15.7 us | 35.3 us | 0.45 |
| nonzero 1000000 | 2.01 ms | 6.75 ms | 0.30 |
| pad constant 100000 | 16.3 us | 239.7 us | 0.07 |
| pad edge 256x256 | 18.8 us | 226.6 us | 0.08 |
| pad reflect 100000 | 17.1 us | 237.9 us | 0.07 |
| repeat 100000 x 5 | 139.7 us | 93.3 us | 1.50 |
| repeat axis0 256x256 x 3 | 16.1 us | 21.4 us | 0.75 |
| repeat axis1 256x256 x 3 | 52.6 us | 57.1 us | 0.92 |
| reshape copy 1000x1000 -> 500x2000 | 422.9 us | 480.6 us | 0.88 |
| resize 100000 -> 300000 | 31.1 us | 424.6 us | 0.07 |
| roll 100000 | 14.0 us | 11.9 us | 1.18 |
| roll 1000000 | 116.2 us | 108.7 us | 1.07 |
| roll axis1 1000x1000 | 124.0 us | 283.7 us | 0.44 |
| rot90 copy 1000x1000 | 429.6 us | 455.8 us | 0.94 |
| stack 2x100000 | 21.6 us | 25.9 us | 0.83 |
| stack 2x1000000 | 242.8 us | 195.0 us | 1.25 |
| swapaxes copy 1000x1000 | 426.7 us | 455.0 us | 0.94 |
| take 100000 of 1000000 | 58.8 us | 77.4 us | 0.76 |
| take 100000 of 1000000 axis0 1000x1000 | 48.55 ms | 46.61 ms | 1.04 |
| take_along_axis 256x256 | 121.9 us | 176.1 us | 0.69 |
| tile 1000 x 100 | 8.1 us | 4.7 us | 1.73 |
| tile 256x256 x (2,2) | 40.0 us | 73.9 us | 0.54 |
| transpose copy 1000x1000 | 534.6 us | 484.0 us | 1.10 |
| transpose copy 1024x1024 | 8.41 ms | 1.10 ms | 7.61 |
| transpose copy 256x256 | 57.8 us | 36.6 us | 1.58 |
| transpose copy 64x64 | 1.1 us | 1.9 us | 0.57 |
| tril 1000x1000 | 627.2 us | 1.37 ms | 0.46 |
| triu 1000x1000 | 626.0 us | 1.39 ms | 0.45 |
| vstack 2x256x256 | 13.6 us | 14.5 us | 0.94 |
| where 1000 | 1.4 us | 538 ns | 2.68 |
| where 100000 | 38.1 us | 40.1 us | 0.95 |
| where 1000000 | 378.7 us | 471.1 us | 0.80 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanargmax 1000 | 4.0 us | 516 ns | 7.76 |
| nanargmax 100000 | 54.1 us | 51.9 us | 1.04 |
| nanargmax 1000000 | 501.2 us | 508.5 us | 0.99 |
| nanargmin 1000 | 4.0 us | 522 ns | 7.61 |
| nanargmin 100000 | 54.0 us | 51.3 us | 1.05 |
| nanargmin 1000000 | 503.5 us | 515.5 us | 0.98 |
| nancumsum 1000 | 4.6 us | 1.0 us | 4.58 |
| nancumsum 100000 | 261.2 us | 101.6 us | 2.57 |
| nancumsum 1000000 | 2.65 ms | 3.13 ms | 0.85 |
| nanmax 1000 | 1.6 us | 84 ns | 19.45 |
| nanmax 100000 | 6.4 us | 4.8 us | 1.34 |
| nanmax 1000000 | 53.6 us | 48.3 us | 1.11 |
| nanmax axis1 1000x1000 | 146.3 us | 321.1 us | 0.46 |
| nanmean 1000 | 5.6 us | 615 ns | 9.09 |
| nanmean 100000 | 81.9 us | 39.5 us | 2.07 |
| nanmean 1000000 | 717.6 us | 406.3 us | 1.77 |
| nanmean axis0 1000x1000 | 694.1 us | 395.9 us | 1.75 |
| nanmean axis1 1000x1000 | 741.5 us | 396.0 us | 1.87 |
| nanmedian 1000 | 8.7 us | 3.0 us | 2.95 |
| nanmedian 100000 | 299.3 us | 133.6 us | 2.24 |
| nanmedian 1000000 | 2.62 ms | 1.29 ms | 2.03 |
| nanmin 1000 | 1.6 us | 83 ns | 19.54 |
| nanmin 100000 | 6.1 us | 4.7 us | 1.31 |
| nanmin 1000000 | 53.1 us | 48.3 us | 1.10 |
| nanpercentile 100000 | 576.0 us | 149.1 us | 3.86 |
| nanprod 1000 | 3.1 us | 749 ns | 4.08 |
| nanprod 100000 | 100.2 us | 73.5 us | 1.36 |
| nanprod 1000000 | 985.8 us | 737.7 us | 1.34 |
| nanstd 1000 | 12.9 us | 1.3 us | 9.85 |
| nanstd 100000 | 180.3 us | 82.5 us | 2.19 |
| nanstd 1000000 | 1.60 ms | 1.61 ms | 1.00 |
| nanstd axis0 1000x1000 | 1.65 ms | 1.56 ms | 1.06 |
| nansum 1000 | 2.6 us | 268 ns | 9.76 |
| nansum 100000 | 58.7 us | 27.4 us | 2.14 |
| nansum 1000000 | 525.9 us | 315.9 us | 1.66 |
| nansum axis0 1000x1000 | 512.8 us | 268.7 us | 1.91 |
| nansum axis1 1000x1000 | 539.3 us | 256.7 us | 2.10 |
| nanvar 1000 | 12.4 us | 1.3 us | 9.52 |
| nanvar 100000 | 177.8 us | 80.2 us | 2.22 |
| nanvar 1000000 | 1.62 ms | 1.59 ms | 1.02 |

## numerics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| convolve 10000 x 10000 full | 35.38 ms | 36.18 ms | 0.98 |
| convolve 100000 x 101 same | 2.67 ms | 3.55 ms | 0.75 |
| convolve 100000 x 6 full | 74.0 us | 246.5 us | 0.30 |
| correlate 100000 x 101 same | 2.69 ms | 3.85 ms | 0.70 |
| correlate 100000 x 101 valid | 2.67 ms | 3.88 ms | 0.69 |
| interp 100000 in 1000 | 837.2 us | 931.5 us | 0.90 |
| trapezoid 1000000 | 530.2 us | 277.5 us | 1.91 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| Chebyshev call deg 5, 100000 | 240.9 us | 626.7 us | 0.38 |
| Chebyshev call deg 5, 1000000 | 7.88 ms | 6.27 ms | 1.26 |
| Hermite call deg 5, 100000 | 272.4 us | 629.7 us | 0.43 |
| Legendre call deg 5, 100000 | 315.4 us | 847.7 us | 0.37 |
| Polynomial call deg 5, 100000 | 180.5 us | 278.7 us | 0.65 |
| Polynomial call deg 5, 1000000 | 2.56 ms | 2.77 ms | 0.92 |
| chebfit deg 10, 1000 | 104.9 us | 116.1 us | 0.90 |
| chebfit deg 5, 10000 | 362.0 us | 616.1 us | 0.59 |
| chebval deg 20, 100000 | 943.5 us | 1.31 ms | 0.72 |
| chebvander deg 10, 100000 | 517.0 us | 4.79 ms | 0.11 |
| hermval deg 20, 100000 | 1.12 ms | 2.90 ms | 0.39 |
| legval deg 20, 100000 | 1.37 ms | 4.31 ms | 0.32 |
| polyder deg 100 | 2.1 us | 106 ns | 19.58 |
| polydiv deg 100 by deg 20 | 530.3 us | 851 ns | 623.42 |
| polyfit deg 10, 100000 | 12.43 ms | 8.17 ms | 1.52 |
| polyfit deg 3, 1000 | 55.2 us | 26.3 us | 2.10 |
| polyfit deg 5, 10000 | 645.6 us | 328.5 us | 1.97 |
| polyint deg 100 | 2.1 us | 173 ns | 12.30 |
| polymul deg 100 x deg 100 | 14.0 us | 959 ns | 14.64 |
| polynomial.polyfit deg 5, 10000 | 355.5 us | 632.9 us | 0.56 |
| polynomial.polyval deg 20, 100000 | 579.5 us | 938.1 us | 0.62 |
| polynomial.polyvander deg 10, 100000 | 319.0 us | 3.57 ms | 0.09 |
| polyval deg 20, 100000 | 662.1 us | 591.9 us | 1.12 |
| polyval deg 20, 1000000 | 7.47 ms | 5.96 ms | 1.25 |
| polyval deg 5, 1000 | 6.1 us | 1.5 us | 4.07 |
| polyval deg 5, 100000 | 201.0 us | 141.2 us | 1.42 |
| polyval deg 5, 1000000 | 1.98 ms | 1.79 ms | 1.10 |
| roots deg 100 | 1.77 ms | 2.31 ms | 0.77 |
| roots deg 20 | 39.5 us | 28.4 us | 1.39 |
| roots deg 50 | 211.9 us | 157.8 us | 1.34 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState beta 1000000 | 37.06 ms | 31.55 ms | 1.17 |
| RandomState binomial 1000000 | 20.56 ms | 33.75 ms | 0.61 |
| RandomState exponential 1000000 | 7.21 ms | 5.89 ms | 1.22 |
| RandomState gamma 1000000 | 18.57 ms | 15.48 ms | 1.20 |
| RandomState normal 1000000 | 10.14 ms | 8.49 ms | 1.19 |
| RandomState permutation 100000 | 896.3 us | 505.1 us | 1.77 |
| RandomState poisson 1000000 | 35.83 ms | 39.57 ms | 0.91 |
| RandomState rand 1000 | 3.2 us | 2.3 us | 1.41 |
| RandomState rand 1000000 | 2.99 ms | 2.24 ms | 1.34 |
| RandomState randint 1000000 | 2.51 ms | 1.78 ms | 1.41 |
| RandomState randn 1000000 | 9.56 ms | 8.16 ms | 1.17 |
| RandomState shuffle 100000 | 891.2 us | 700.8 us | 1.27 |
| RandomState uniform 1000000 | 3.51 ms | 2.26 ms | 1.56 |
| default_rng beta 1000 | 27.1 us | 20.8 us | 1.31 |
| default_rng beta 100000 | 2.67 ms | 2.11 ms | 1.27 |
| default_rng beta 1000000 | 26.72 ms | 22.22 ms | 1.20 |
| default_rng binomial n 10 1000 | 20.1 us | 37.3 us | 0.54 |
| default_rng binomial n 10 100000 | 1.97 ms | 3.74 ms | 0.53 |
| default_rng binomial n 10 1000000 | 19.69 ms | 37.25 ms | 0.53 |
| default_rng binomial n 1000 1000 | 25.2 us | 33.2 us | 0.76 |
| default_rng binomial n 1000 100000 | 2.48 ms | 3.30 ms | 0.75 |
| default_rng binomial n 1000 1000000 | 24.78 ms | 32.86 ms | 0.75 |
| default_rng chisquare 1000000 | 13.79 ms | 10.24 ms | 1.35 |
| default_rng choice weighted 100000 of 100 | 2.80 ms | 442.0 us | 6.34 |
| default_rng choice with replacement 100000 of 1000 | 162.9 us | 148.1 us | 1.10 |
| default_rng choice without replacement 1000 of 1000000 | 11.8 us | 7.2 us | 1.63 |
| default_rng exponential 1000 | 4.1 us | 2.0 us | 2.03 |
| default_rng exponential 100000 | 376.7 us | 201.4 us | 1.87 |
| default_rng exponential 1000000 | 3.78 ms | 2.03 ms | 1.86 |
| default_rng gamma 1000 | 14.3 us | 10.3 us | 1.39 |
| default_rng gamma 100000 | 1.40 ms | 1.10 ms | 1.27 |
| default_rng gamma 1000000 | 13.81 ms | 11.53 ms | 1.20 |
| default_rng geometric 1000000 | 7.66 ms | 5.59 ms | 1.37 |
| default_rng gumbel 1000000 | 9.69 ms | 7.44 ms | 1.30 |
| default_rng hypergeometric 1000000 | 47.29 ms | 43.47 ms | 1.09 |
| default_rng integers 1000 | 3.5 us | 1.5 us | 2.27 |
| default_rng integers 100000 | 161.1 us | 149.8 us | 1.08 |
| default_rng integers 1000000 | 1.60 ms | 1.48 ms | 1.08 |
| default_rng laplace 1000000 | 10.52 ms | 4.66 ms | 2.26 |
| default_rng logistic 1000000 | 5.55 ms | 4.57 ms | 1.22 |
| default_rng lognormal 1000 | 11.6 us | 8.5 us | 1.36 |
| default_rng lognormal 100000 | 1.12 ms | 853.1 us | 1.31 |
| default_rng lognormal 1000000 | 11.07 ms | 8.51 ms | 1.30 |
| default_rng negative_binomial 1000000 | 47.09 ms | 34.25 ms | 1.37 |
| default_rng normal 1000 | 8.4 us | 5.2 us | 1.61 |
| default_rng normal 100000 | 819.1 us | 516.9 us | 1.58 |
| default_rng normal 1000000 | 7.94 ms | 5.20 ms | 1.53 |
| default_rng pareto 1000000 | 11.34 ms | 9.62 ms | 1.18 |
| default_rng permutation 100000 | 757.2 us | 672.8 us | 1.13 |
| default_rng permutation 1000000 | 7.29 ms | 5.13 ms | 1.42 |
| default_rng poisson lam 100 1000 | 22.9 us | 22.5 us | 1.02 |
| default_rng poisson lam 100 100000 | 2.24 ms | 2.25 ms | 1.00 |
| default_rng poisson lam 100 1000000 | 22.53 ms | 22.57 ms | 1.00 |
| default_rng poisson lam 5 1000 | 31.1 us | 21.8 us | 1.42 |
| default_rng poisson lam 5 100000 | 3.07 ms | 2.19 ms | 1.40 |
| default_rng poisson lam 5 1000000 | 30.68 ms | 22.25 ms | 1.38 |
| default_rng random 1000 | 2.8 us | 1.1 us | 2.52 |
| default_rng random 100000 | 241.6 us | 106.4 us | 2.27 |
| default_rng random 1000000 | 2.42 ms | 1.06 ms | 2.28 |
| default_rng random float32 1000000 | 1.28 ms | 700.5 us | 1.82 |
| default_rng rayleigh 1000000 | 4.17 ms | 2.25 ms | 1.85 |
| default_rng shuffle 100000 | 733.9 us | 527.5 us | 1.39 |
| default_rng shuffle 1000000 | 7.17 ms | 5.09 ms | 1.41 |
| default_rng standard_cauchy 1000000 | 15.58 ms | 10.99 ms | 1.42 |
| default_rng standard_exponential 1000 | 3.7 us | 2.0 us | 1.84 |
| default_rng standard_exponential 100000 | 329.6 us | 198.1 us | 1.66 |
| default_rng standard_exponential 1000000 | 3.27 ms | 1.98 ms | 1.65 |
| default_rng standard_gamma 1000000 | 25.07 ms | 22.24 ms | 1.13 |
| default_rng standard_normal 1000 | 7.6 us | 5.2 us | 1.46 |
| default_rng standard_normal 100000 | 721.4 us | 514.6 us | 1.40 |
| default_rng standard_normal 1000000 | 7.23 ms | 5.36 ms | 1.35 |
| default_rng standard_normal float32 1000000 | 7.00 ms | 5.31 ms | 1.32 |
| default_rng standard_t 1000000 | 21.46 ms | 16.32 ms | 1.31 |
| default_rng uniform 1000 | 3.4 us | 1.2 us | 2.80 |
| default_rng uniform 100000 | 251.0 us | 116.4 us | 2.16 |
| default_rng uniform 1000000 | 2.53 ms | 1.16 ms | 2.19 |
| default_rng weibull 1000000 | 9.84 ms | 8.63 ms | 1.14 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 1000 | 880 ns | 194 ns | 4.53 |
| any 100000 | 8.1 us | 10.1 us | 0.80 |
| any 1000000 | 87.3 us | 104.0 us | 0.84 |
| argmax 1000 | 178 ns | 94 ns | 1.89 |
| argmax 100000 | 6.1 us | 4.6 us | 1.33 |
| argmax 1000000 | 59.6 us | 52.8 us | 1.13 |
| argmax axis1 1000x1000 | 71.4 us | 304.6 us | 0.23 |
| argmax axis1 256x256 | 5.4 us | 22.0 us | 0.24 |
| argmax int64 100000 | 5.0 us | 5.2 us | 0.96 |
| argmax int64 1000000 | 51.1 us | 50.7 us | 1.01 |
| argmin 1000 | 175 ns | 93 ns | 1.88 |
| argmin 100000 | 6.5 us | 4.8 us | 1.34 |
| argmin 1000000 | 62.2 us | 52.4 us | 1.19 |
| argmin axis0 1000x1000 | 507.2 us | 839.1 us | 0.60 |
| argmin axis0 256x256 | 67.5 us | 66.2 us | 1.02 |
| average 1000 | 1.7 us | 420 ns | 3.96 |
| average 100000 | 13.6 us | 50.7 us | 0.27 |
| average 1000000 | 107.0 us | 518.2 us | 0.21 |
| average weighted 1000000 | 370.7 us | 481.7 us | 0.77 |
| count_nonzero 1000 | 437 ns | 113 ns | 3.87 |
| count_nonzero 100000 | 29.4 us | 14.6 us | 2.01 |
| count_nonzero 1000000 | 297.6 us | 142.6 us | 2.09 |
| cumprod 1000 | 2.6 us | 947 ns | 2.76 |
| cumprod 100000 | 213.0 us | 98.7 us | 2.16 |
| cumprod 1000000 | 2.14 ms | 1.37 ms | 1.56 |
| cumsum 1000 | 2.6 us | 775 ns | 3.39 |
| cumsum 100000 | 227.1 us | 79.4 us | 2.86 |
| cumsum 1000000 | 2.25 ms | 2.86 ms | 0.79 |
| cumsum axis0 1000x1000 | 2.16 ms | 1.84 ms | 1.17 |
| cumsum axis0 256x256 | 509.6 us | 103.2 us | 4.94 |
| cumsum axis1 1000x1000 | 2.13 ms | 658.8 us | 3.24 |
| cumsum axis1 256x256 | 142.8 us | 42.3 us | 3.38 |
| cumsum f32 100000 | 219.4 us | 57.5 us | 3.81 |
| cumsum f32 1000000 | 2.20 ms | 585.1 us | 3.76 |
| cumsum int64 100000 | 21.2 us | 64.0 us | 0.33 |
| cumsum int64 1000000 | 205.4 us | 1.09 ms | 0.19 |
| diff 1000 | 1.1 us | 187 ns | 6.08 |
| diff 100000 | 12.3 us | 10.8 us | 1.14 |
| diff 1000000 | 108.3 us | 95.3 us | 1.14 |
| diff n=2 1000000 | 233.2 us | 197.9 us | 1.18 |
| max 1000 | 402 ns | 95 ns | 4.24 |
| max 100000 | 5.3 us | 4.6 us | 1.15 |
| max 1000000 | 53.9 us | 50.8 us | 1.06 |
| max axis0 1000x1000 | 102.3 us | 76.3 us | 1.34 |
| max axis0 256x256 | 10.7 us | 4.7 us | 2.26 |
| max axis1 1000x1000 | 103.7 us | 64.1 us | 1.62 |
| max axis1 256x256 | 14.9 us | 4.6 us | 3.27 |
| max f32 100000 | 2.6 us | 3.0 us | 0.89 |
| max f32 1000000 | 27.1 us | 36.0 us | 0.75 |
| max int64 100000 | 4.3 us | 5.2 us | 0.83 |
| max int64 1000000 | 52.7 us | 51.6 us | 1.02 |
| mean 1000 | 1.2 us | 92 ns | 13.03 |
| mean 100000 | 13.5 us | 6.4 us | 2.10 |
| mean 1000000 | 109.2 us | 65.2 us | 1.68 |
| mean axis0 1000x1000 | 87.0 us | 67.8 us | 1.28 |
| mean axis0 256x256 | 9.3 us | 4.7 us | 1.98 |
| mean axis1 1000x1000 | 116.2 us | 183.6 us | 0.63 |
| mean axis1 256x256 | 10.6 us | 9.3 us | 1.14 |
| median 1000 | 5.8 us | 3.0 us | 1.94 |
| median 100000 | 85.9 us | 88.8 us | 0.97 |
| median axis1 1000x1000 | 1.99 ms | 4.01 ms | 0.50 |
| median axis1 256x256 | 86.0 us | 345.8 us | 0.25 |
| min 1000 | 401 ns | 95 ns | 4.23 |
| min 100000 | 5.3 us | 4.6 us | 1.15 |
| min 1000000 | 53.8 us | 50.5 us | 1.07 |
| min axis0 1000x1000 | 102.1 us | 75.8 us | 1.35 |
| min axis0 256x256 | 10.7 us | 4.7 us | 2.27 |
| prod 1000 | 884 ns | 580 ns | 1.52 |
| prod 100000 | 54.7 us | 54.2 us | 1.01 |
| prod 1000000 | 538.7 us | 549.1 us | 0.98 |
| ptp 1000 | 1.3 us | 344 ns | 3.88 |
| ptp 100000 | 11.0 us | 9.5 us | 1.16 |
| ptp 1000000 | 104.7 us | 100.4 us | 1.04 |
| ptp axis0 1000x1000 | 207.0 us | 167.8 us | 1.23 |
| ptp axis0 256x256 | 20.9 us | 9.5 us | 2.19 |
| std 1000 | 4.3 us | 355 ns | 12.12 |
| std 100000 | 49.4 us | 33.9 us | 1.46 |
| std 1000000 | 407.6 us | 353.5 us | 1.15 |
| std axis0 1000x1000 | 446.9 us | 1.67 ms | 0.27 |
| std axis0 256x256 | 38.1 us | 112.3 us | 0.34 |
| std axis1 1000x1000 | 585.5 us | 649.6 us | 0.90 |
| std axis1 256x256 | 44.2 us | 45.4 us | 0.97 |
| sum 1000 | 452 ns | 85 ns | 5.34 |
| sum 100000 | 12.9 us | 6.5 us | 1.99 |
| sum 1000000 | 108.4 us | 72.7 us | 1.49 |
| sum axis0 1000x1000 | 85.7 us | 67.9 us | 1.26 |
| sum axis0 256x256 | 8.3 us | 4.6 us | 1.79 |
| sum axis1 1000x1000 | 118.9 us | 65.1 us | 1.83 |
| sum axis1 256x256 | 9.6 us | 3.9 us | 2.48 |
| sum c128 100000 | 14.2 us | 12.6 us | 1.12 |
| sum c128 1000000 | 138.5 us | 117.7 us | 1.18 |
| sum f32 100000 | 12.3 us | 5.9 us | 2.07 |
| sum f32 1000000 | 102.7 us | 58.7 us | 1.75 |
| sum int64 100000 | 9.8 us | 4.4 us | 2.21 |
| sum int64 1000000 | 94.7 us | 51.2 us | 1.85 |
| var 1000 | 4.0 us | 332 ns | 12.18 |
| var 100000 | 49.2 us | 34.3 us | 1.43 |
| var 1000000 | 414.2 us | 356.1 us | 1.16 |
| var axis0 1000x1000 | 462.5 us | 399.9 us | 1.16 |
| var axis0 256x256 | 37.5 us | 23.9 us | 1.57 |
| var axis1 1000x1000 | 588.7 us | 360.1 us | 1.63 |
| var axis1 256x256 | 43.3 us | 22.8 us | 1.90 |

## sets

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| intersect1d 100000 | 2.22 ms | 1.99 ms | 1.11 |
| isin 100000 in 1000 | 175.6 us | 2.34 ms | 0.07 |
| isin 1000000 in 1000 | 1.72 ms | 23.49 ms | 0.07 |
| isin floats 100000 in 1000 | 777.1 us | 75.7 us | 10.27 |
| isin invert 100000 in 1000 | 175.5 us | 2.35 ms | 0.07 |
| setdiff1d 100000 | 2.20 ms | 3.01 ms | 0.73 |
| setxor1d 100000 | 2.20 ms | 1.91 ms | 1.15 |
| union1d 100000 | 2.21 ms | 1.97 ms | 1.12 |
| unique 1000000 ints | 10.11 ms | 10.69 ms | 0.95 |
| unique_all 100000 ints | 1.26 ms | 868.5 us | 1.45 |
| unique_counts 100000 ints | 279.7 us | 868.5 us | 0.32 |
| unique_inverse 100000 ints | 562.1 us | 868.5 us | 0.65 |
| unique_values 100000 ints | 1.03 ms | 867.7 us | 1.18 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argpartition 1000000 | 997.3 us | 4.28 ms | 0.23 |
| argsort 1000 | 5.3 us | 3.4 us | 1.57 |
| argsort 100000 | 453.9 us | 351.0 us | 1.29 |
| argsort 1000000 | 4.55 ms | 5.40 ms | 0.84 |
| argsort axis1 256x256 | 175.0 us | 427.2 us | 0.41 |
| argsort int64 100000 | 264.0 us | 758.9 us | 0.35 |
| argsort int64 1000000 | 1.79 ms | 8.97 ms | 0.20 |
| argsort presorted 1000000 | 1.17 ms | 747.9 us | 1.57 |
| argsort random 1000000 | 2.22 ms | 17.65 ms | 0.13 |
| lexsort 2 keys 100000 | 1.04 ms | 868.5 us | 1.19 |
| partition 100000 | 88.1 us | 74.8 us | 1.18 |
| partition 1000000 | 778.4 us | 225.8 us | 3.45 |
| searchsorted 1000 in 100000 | 12.2 us | 9.0 us | 1.35 |
| searchsorted 100000 in 1000000 | 1.33 ms | 1.04 ms | 1.28 |
| searchsorted right 100000 in 1000000 | 1.38 ms | 1.03 ms | 1.35 |
| sort 1000 | 2.0 us | 3.3 us | 0.61 |
| sort 100000 | 104.6 us | 76.4 us | 1.37 |
| sort 1000000 | 776.4 us | 239.3 us | 3.24 |
| sort axis0 1000x1000 | 2.54 ms | 4.19 ms | 0.61 |
| sort axis1 1000x1000 | 1.83 ms | 3.02 ms | 0.61 |
| sort f32 100000 | 74.4 us | 185.8 us | 0.40 |
| sort f32 1000000 | 633.4 us | 1.86 ms | 0.34 |
| sort int64 100000 | 231.0 us | 368.9 us | 0.63 |
| sort int64 1000000 | 816.4 us | 3.52 ms | 0.23 |
| sort presorted 1000000 | 778.5 us | 219.0 us | 3.55 |
| sort random 1000000 | 1.18 ms | 1.59 ms | 0.74 |
| sort reversed 1000000 | 875.8 us | 216.5 us | 4.05 |
| unique 100000 ints | 1.05 ms | 899.5 us | 1.17 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 100000 | 74.2 us | 62.3 us | 1.19 |
| bincount 1000000 | 733.9 us | 636.6 us | 1.15 |
| bincount weighted 1000000 | 800.5 us | 1.22 ms | 0.66 |
| corrcoef 100x10000 | 18.40 ms | 5.95 ms | 3.09 |
| corrcoef 10x10000 | 241.1 us | 94.3 us | 2.56 |
| corrcoef two vectors 100000 | 194.0 us | 136.0 us | 1.43 |
| cov 100x10000 | 18.29 ms | 5.91 ms | 3.10 |
| cov 10x10000 | 236.8 us | 93.3 us | 2.54 |
| cov two vectors 100000 | 189.9 us | 134.4 us | 1.41 |
| digitize 100000 into 100 bins | 456.2 us | 948.5 us | 0.48 |
| digitize 1000000 into 100 bins | 4.57 ms | 9.43 ms | 0.48 |
| histogram 1000 100 bins | 21.6 us | 2.5 us | 8.54 |
| histogram 100000 100 bins | 471.7 us | 241.5 us | 1.95 |
| histogram 1000000 100 bins | 4.55 ms | 2.50 ms | 1.82 |
| histogram 1000000 1000 bins | 4.53 ms | 2.43 ms | 1.87 |
| histogram weighted 1000000 100 bins | 4.64 ms | 8.85 ms | 0.52 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.39 ms | 0.96 |
| median 1000000 | 1.98 ms | 885.9 us | 2.23 |
| percentile 1000 | 16.6 us | 2.9 us | 5.81 |
| percentile 100000 | 339.1 us | 104.7 us | 3.24 |
| percentile 1000000 | 3.58 ms | 1.02 ms | 3.50 |
| quantile 3 levels 1000000 | 5.76 ms | 982.8 us | 5.86 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 1000 | 3.7 us | 3.3 us | 1.14 |
| strings.add 100000 | 353.4 us | 322.0 us | 1.10 |
| strings.capitalize 1000 | 103.3 us | 4.0 us | 25.72 |
| strings.capitalize 100000 | 10.41 ms | 392.1 us | 26.56 |
| strings.center 100000 | 478.2 us | 552.3 us | 0.87 |
| strings.count 100000 | 419.2 us | 361.1 us | 1.16 |
| strings.endswith 100000 | 161.9 us | 177.8 us | 0.91 |
| strings.equal 100000 | 139.5 us | 249.7 us | 0.56 |
| strings.find 1000 | 6.2 us | 5.4 us | 1.15 |
| strings.find 100000 | 548.2 us | 527.3 us | 1.04 |
| strings.greater_equal 100000 | 183.9 us | 250.0 us | 0.74 |
| strings.isalnum 100000 | 2.11 ms | 537.9 us | 3.93 |
| strings.isalpha 100000 | 498.6 us | 116.7 us | 4.27 |
| strings.isdigit 100000 | 233.3 us | 146.7 us | 1.59 |
| strings.islower 100000 | 956.8 us | 326.5 us | 2.93 |
| strings.isupper 100000 | 434.8 us | 255.1 us | 1.70 |
| strings.less 100000 | 160.2 us | 250.1 us | 0.64 |
| strings.ljust 100000 | 467.4 us | 413.1 us | 1.13 |
| strings.lower 1000 | 92.1 us | 4.4 us | 20.80 |
| strings.lower 100000 | 9.36 ms | 441.1 us | 21.22 |
| strings.lstrip 100000 | 241.0 us | 224.9 us | 1.07 |
| strings.multiply 100000 | 602.3 us | 470.2 us | 1.28 |
| strings.not_equal 100000 | 143.0 us | 267.8 us | 0.53 |
| strings.replace 1000 | 20.3 us | 12.9 us | 1.57 |
| strings.replace 100000 | 1.46 ms | 1.27 ms | 1.15 |
| strings.rfind 100000 | 602.6 us | 576.0 us | 1.05 |
| strings.rjust 100000 | 436.7 us | 416.6 us | 1.05 |
| strings.rstrip 100000 | 235.1 us | 209.4 us | 1.12 |
| strings.startswith 1000 | 2.6 us | 1.6 us | 1.61 |
| strings.startswith 100000 | 188.1 us | 161.0 us | 1.17 |
| strings.str_len 100000 | 53.0 us | 135.1 us | 0.39 |
| strings.strip 100000 | 288.2 us | 276.1 us | 1.04 |
| strings.swapcase 100000 | 11.61 ms | 384.0 us | 30.22 |
| strings.title 1000 | 106.4 us | 67.7 us | 1.57 |
| strings.title 100000 | 10.73 ms | 7.15 ms | 1.50 |
| strings.upper 1000 | 89.9 us | 4.2 us | 21.47 |
| strings.upper 100000 | 9.18 ms | 433.2 us | 21.20 |
| strings.zfill 100000 | 449.8 us | 785.9 us | 0.57 |

## windows

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bartlett 100000 | 119.4 us | 30.6 us | 3.90 |
| bartlett 1000000 | 1.53 ms | 305.5 us | 5.00 |
| blackman 100000 | 1.39 ms | 1.19 ms | 1.17 |
| blackman 1000000 | 13.84 ms | 11.94 ms | 1.16 |
| hamming 100000 | 694.8 us | 604.5 us | 1.15 |
| hamming 1000000 | 6.90 ms | 5.95 ms | 1.16 |
| hanning 100000 | 690.8 us | 596.7 us | 1.16 |
| hanning 1000000 | 6.83 ms | 5.93 ms | 1.15 |
| kaiser 100000 | 2.00 ms | 11.69 ms | 0.17 |
| kaiser 1000000 | 23.93 ms | 116.96 ms | 0.20 |
