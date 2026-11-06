# num-rs against NumPy

806 cases compared of 806. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.18**; num-rs is faster in 537 cases, slower in 269.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| bitwise | 16 | 1.32 | bitwise_and 100000 (1.05) |
| broadcast | 9 | 1.84 | multiply scalar 1000000 (0.98) |
| creation | 12 | 0.45 | diag 1000 from vector (0.07) |
| datetime | 9 | 0.26 | datetime64 - datetime64 (0.12) |
| elementwise | 165 | 0.80 | cbrt 100000 (0.06) |
| fft | 33 | 0.84 | rfftn 64x64x64 (0.23) |
| linalg | 69 | 1.56 | einsum i,i-> 1000000 (0.05) |
| logic | 42 | 1.42 | array_equal 100000 (0.15) |
| ma | 39 | 1.92 | exp 1000000 masked (0.33) |
| manipulation | 45 | 0.75 | pad constant 100000 (0.07) |
| nanfuncs | 40 | 2.34 | nanmax axis1 1000x1000 (0.47) |
| numerics | 7 | 0.68 | convolve 100000 x 6 full (0.30) |
| polynomial | 30 | 1.27 | polynomial.polyvander deg 10, 100000 (0.09) |
| random | 77 | 1.37 | default_rng binomial n 10 1000000 (0.53) |
| reductions | 102 | 1.44 | cumsum int64 1000000 (0.18) |
| sets | 13 | 0.61 | isin invert 100000 in 1000 (0.07) |
| sorting | 28 | 0.85 | argsort random 1000000 (0.12) |
| statistics | 22 | 1.82 | digitize 100000 into 100 bins (0.48) |
| strings | 38 | 2.10 | strings.str_len 100000 (0.39) |
| windows | 10 | 1.05 | kaiser 100000 (0.17) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| einsum i,i-> 1000000 | 188.3 us | 3.65 ms | 0.05 |
| cbrt 100000 | 41.3 us | 697.1 us | 0.06 |
| cbrt 1000000 | 439.3 us | 7.04 ms | 0.06 |
| pad constant 100000 | 16.4 us | 240.1 us | 0.07 |
| pad reflect 100000 | 17.2 us | 245.4 us | 0.07 |
| diag 1000 from vector | 55.5 us | 749.1 us | 0.07 |
| isin invert 100000 in 1000 | 176.4 us | 2.35 ms | 0.07 |
| isin 100000 in 1000 | 178.3 us | 2.35 ms | 0.08 |
| eye 1000 | 55.4 us | 731.1 us | 0.08 |
| identity 1000 | 55.6 us | 729.0 us | 0.08 |
| astype int64 from f64 1000000 | 194.6 us | 2.54 ms | 0.08 |
| astype int64 from f64 100000 | 19.7 us | 252.4 us | 0.08 |
| pad edge 256x256 | 18.6 us | 233.3 us | 0.08 |
| einsum i,j->ij 1000 | 240.2 us | 2.94 ms | 0.08 |
| isin 1000000 in 1000 | 1.95 ms | 23.51 ms | 0.08 |
| polynomial.polyvander deg 10, 100000 | 310.8 us | 3.54 ms | 0.09 |
| resize 100000 -> 300000 | 31.5 us | 335.8 us | 0.09 |
| arctan 100000 | 51.5 us | 538.9 us | 0.10 |
| column_stack 2x100000 | 34.8 us | 359.7 us | 0.10 |
| sin f32 1000000 | 283.3 us | 2.89 ms | 0.10 |
| arctan 1000000 | 530.1 us | 5.39 ms | 0.10 |
| sin f32 100000 | 28.6 us | 289.4 us | 0.10 |
| cbrt 1000 | 704 ns | 7.1 us | 0.10 |
| kron 32x32 | 429.3 us | 4.06 ms | 0.11 |
| tan 100000 | 66.2 us | 564.6 us | 0.12 |
| tan 1000000 | 660.8 us | 5.62 ms | 0.12 |
| datetime64 - datetime64 | 29.2 us | 243.2 us | 0.12 |
| meshgrid 1000x1000 | 170.9 us | 1.41 ms | 0.12 |
| datetime64 - timedelta64 | 30.0 us | 245.2 us | 0.12 |
| datetime64 + timedelta64 | 29.9 us | 244.9 us | 0.12 |
| argsort random 1000000 | 2.19 ms | 17.71 ms | 0.12 |
| datetime64 less | 30.2 us | 240.9 us | 0.13 |
| tanh 100000 | 58.9 us | 465.3 us | 0.13 |
| tanh 1000000 | 593.8 us | 4.67 ms | 0.13 |
| timedelta64 add | 29.3 us | 223.6 us | 0.13 |
| chebvander deg 10, 100000 | 518.8 us | 3.85 ms | 0.13 |
| log10 100000 | 47.4 us | 334.5 us | 0.14 |
| arctan2 100000 | 109.7 us | 758.2 us | 0.14 |
| arctan 1000 | 790 ns | 5.4 us | 0.15 |
| log10 1000000 | 491.7 us | 3.35 ms | 0.15 |
| arctan2 1000000 | 1.13 ms | 7.58 ms | 0.15 |
| array_equal 100000 | 8.7 us | 55.9 us | 0.15 |
| log f32 100000 | 18.5 us | 116.2 us | 0.16 |
| log f32 1000000 | 184.7 us | 1.16 ms | 0.16 |
| log1p 100000 | 45.8 us | 286.2 us | 0.16 |
| tan 1000 | 936 ns | 5.7 us | 0.16 |
| log1p 1000000 | 478.2 us | 2.86 ms | 0.17 |
| array_equal 1000000 | 90.8 us | 539.2 us | 0.17 |
| kaiser 100000 | 2.04 ms | 11.88 ms | 0.17 |
| sinh 1000000 | 543.1 us | 2.99 ms | 0.18 |
| cumsum int64 1000000 | 205.9 us | 1.13 ms | 0.18 |
| arctan2 1000 | 1.4 us | 7.6 us | 0.18 |
| tanh 1000 | 860 ns | 4.7 us | 0.18 |
| argsort int64 1000000 | 1.82 ms | 9.51 ms | 0.19 |
| sinh 100000 | 57.0 us | 296.5 us | 0.19 |
| average 1000000 | 111.9 us | 517.6 us | 0.22 |
| norm matrix 1-norm 1000x1000 | 194.2 us | 897.2 us | 0.22 |
| sort int64 1000000 | 782.0 us | 3.52 ms | 0.22 |
| kaiser 1000000 | 26.59 ms | 118.47 ms | 0.22 |
| log10 1000 | 766 ns | 3.4 us | 0.23 |
| rfftn 64x64x64 | 671.8 us | 2.88 ms | 0.23 |
| log2 100000 | 42.5 us | 180.8 us | 0.24 |
| argmax axis1 1000x1000 | 73.1 us | 306.7 us | 0.24 |
| rfft2 1024x1024 | 2.51 ms | 10.42 ms | 0.24 |
| inner vectors 1000000 | 363.7 us | 1.51 ms | 0.24 |
| append 2x1000000 | 227.4 us | 928.8 us | 0.24 |
| expm1 1000000 | 559.5 us | 2.28 ms | 0.25 |
| expm1 100000 | 55.7 us | 227.1 us | 0.25 |
| median axis1 256x256 | 85.9 us | 349.7 us | 0.25 |
| argmax axis1 256x256 | 5.5 us | 22.1 us | 0.25 |
| log2 1000000 | 461.5 us | 1.80 ms | 0.26 |
| einsum ij,j->i 1000x1000 | 189.5 us | 736.0 us | 0.26 |
| log1p 1000 | 754 ns | 2.9 us | 0.26 |
| std axis0 1000x1000 | 456.0 us | 1.70 ms | 0.27 |
| sinh 1000 | 814 ns | 3.0 us | 0.27 |
| average 100000 | 14.0 us | 49.5 us | 0.28 |
| argpartition 1000000 | 1.17 ms | 4.04 ms | 0.29 |
| rfft2 256x256 | 124.6 us | 430.3 us | 0.29 |
| nonzero 1000000 | 2.03 ms | 6.89 ms | 0.29 |
| convolve 100000 x 6 full | 74.4 us | 248.7 us | 0.30 |
| fftshift 1000x1000 | 133.7 us | 441.5 us | 0.30 |
| chebval deg 20, 100000 | 945.8 us | 3.10 ms | 0.30 |
| arange 1000000 | 183.9 us | 603.5 us | 0.30 |
| irfft 1048576 | 4.73 ms | 14.73 ms | 0.32 |
| log 100000 | 52.0 us | 159.8 us | 0.33 |
| fftn 32x32x32 | 213.9 us | 656.7 us | 0.33 |
| argsort int64 100000 | 247.9 us | 760.3 us | 0.33 |
| legval deg 20, 100000 | 1.40 ms | 4.30 ms | 0.33 |
| unique_counts 100000 ints | 283.3 us | 866.9 us | 0.33 |
| angle c128 100000 | 271.4 us | 830.3 us | 0.33 |
| exp2 1000000 | 412.5 us | 1.26 ms | 0.33 |
| angle c128 1000000 | 2.69 ms | 8.15 ms | 0.33 |
| exp 1000000 masked | 1.02 ms | 3.06 ms | 0.33 |
| log 1000000 | 537.5 us | 1.59 ms | 0.34 |
| correlate 100000 x 101 valid | 2.68 ms | 7.83 ms | 0.34 |
| datetime64 astype M | 310.7 us | 902.5 us | 0.34 |
| is_busday | 63.9 us | 185.3 us | 0.35 |
| cumsum int64 100000 | 21.7 us | 62.6 us | 0.35 |
| exp f32 1000000 | 247.9 us | 707.2 us | 0.35 |
| exp f32 100000 | 24.7 us | 70.1 us | 0.35 |
| std axis0 256x256 | 39.3 us | 110.6 us | 0.36 |
| expm1 1000 | 855 ns | 2.3 us | 0.37 |
| sort f32 1000000 | 684.7 us | 1.86 ms | 0.37 |
| Chebyshev call deg 5, 100000 | 243.6 us | 660.9 us | 0.37 |
| Legendre call deg 5, 100000 | 321.7 us | 861.6 us | 0.37 |
| hermval deg 20, 100000 | 1.13 ms | 2.99 ms | 0.38 |
| exp2 100000 | 48.0 us | 125.5 us | 0.38 |
| strings.str_len 100000 | 53.0 us | 137.0 us | 0.39 |
| log2 1000 | 720 ns | 1.9 us | 0.39 |
| sort f32 100000 | 75.6 us | 186.1 us | 0.41 |
| argsort axis1 256x256 | 176.9 us | 427.8 us | 0.41 |
| Hermite call deg 5, 100000 | 273.8 us | 655.1 us | 0.42 |
| fft2 1000x1000 | 6.19 ms | 14.12 ms | 0.44 |
| rint 1000000 | 109.1 us | 248.7 us | 0.44 |
| rint 100000 | 11.0 us | 25.1 us | 0.44 |
| correlate 100000 x 101 same | 2.69 ms | 6.10 ms | 0.44 |
| triu 1000x1000 | 633.7 us | 1.42 ms | 0.45 |
| tril 1000x1000 | 639.5 us | 1.40 ms | 0.46 |
| nanmax axis1 1000x1000 | 147.7 us | 313.4 us | 0.47 |
| median axis1 1000x1000 | 2.03 ms | 4.30 ms | 0.47 |
| einsum ij->j 1000x1000 | 189.4 us | 398.7 us | 0.48 |
| digitize 100000 into 100 bins | 457.9 us | 952.9 us | 0.48 |
| digitize 1000000 into 100 bins | 4.59 ms | 9.45 ms | 0.49 |
| log 1000 | 802 ns | 1.6 us | 0.49 |
| concatenate axis1 2x256x256 | 14.4 us | 28.3 us | 0.51 |
| histogram weighted 1000000 100 bins | 4.67 ms | 9.14 ms | 0.51 |
| logspace 100000 | 308.5 us | 594.5 us | 0.52 |
| hstack 2x256x256 | 15.1 us | 28.9 us | 0.52 |
| roll axis1 1000x1000 | 124.9 us | 238.4 us | 0.52 |
| default_rng binomial n 10 1000000 | 19.72 ms | 37.24 ms | 0.53 |
| default_rng binomial n 10 100000 | 1.98 ms | 3.73 ms | 0.53 |
| geomspace 100000 | 321.9 us | 603.1 us | 0.53 |
| exp2 1000 | 700 ns | 1.3 us | 0.54 |
| default_rng binomial n 10 1000 | 20.2 us | 37.4 us | 0.54 |
| fft2 64x64 | 19.5 us | 35.7 us | 0.55 |
| vdot vectors 1000000 | 360.5 us | 637.0 us | 0.57 |
| unique_inverse 100000 ints | 492.4 us | 868.5 us | 0.57 |
| sort axis0 1000x1000 | 2.59 ms | 4.56 ms | 0.57 |
| polynomial.polyfit deg 5, 10000 | 352.6 us | 616.7 us | 0.57 |
| transpose copy 64x64 | 1.1 us | 1.9 us | 0.57 |
| strings.zfill 100000 | 459.9 us | 799.3 us | 0.58 |
| fft axis1 256x256 | 119.7 us | 206.8 us | 0.58 |
| chebfit deg 5, 10000 | 358.3 us | 618.8 us | 0.58 |
| bincount weighted 1000000 | 797.8 us | 1.37 ms | 0.58 |
| sort axis1 1000x1000 | 1.86 ms | 3.17 ms | 0.59 |
| tri 1000 | 418.1 us | 700.6 us | 0.60 |
| fft prime 10007 | 325.5 us | 543.3 us | 0.60 |
| RandomState binomial 1000000 | 20.57 ms | 33.86 ms | 0.61 |
| sort 1000 | 2.0 us | 3.3 us | 0.61 |
| timedelta64 floor_divide | 49.5 us | 81.3 us | 0.61 |
| irfft 65536 | 230.3 us | 376.3 us | 0.61 |
| fftshift 1000000 | 117.0 us | 189.9 us | 0.62 |
| polynomial.polyval deg 20, 100000 | 588.8 us | 947.0 us | 0.62 |
| tile 256x256 x (2,2) | 37.1 us | 59.1 us | 0.63 |
| sort int64 100000 | 233.2 us | 369.7 us | 0.63 |
| argmin axis0 1000x1000 | 516.3 us | 802.4 us | 0.64 |
| mean axis1 1000x1000 | 117.2 us | 180.8 us | 0.65 |
| sort random 1000000 | 1.10 ms | 1.68 ms | 0.66 |
| where 1000000 | 402.4 us | 603.0 us | 0.67 |
| Polynomial call deg 5, 100000 | 187.9 us | 279.4 us | 0.67 |
| take_along_axis 256x256 | 122.3 us | 177.5 us | 0.69 |
| isnan 1000000 | 68.1 us | 98.6 us | 0.69 |
| fftn 64x64x64 | 3.84 ms | 5.54 ms | 0.69 |
| isnan 100000 | 6.7 us | 9.6 us | 0.70 |
| matmul matrix-vector 1000x1000 | 356.0 us | 509.5 us | 0.70 |
| absolute 1000000 masked | 680.7 us | 970.6 us | 0.70 |
| strings.equal 100000 | 138.7 us | 197.6 us | 0.70 |
| max f32 1000000 | 25.7 us | 36.5 us | 0.70 |
| power 1000 | 2.0 us | 2.8 us | 0.71 |
| exp 1000000 | 419.9 us | 582.8 us | 0.72 |
| exp 100000 | 42.3 us | 58.2 us | 0.73 |
| setdiff1d 100000 | 2.26 ms | 3.08 ms | 0.73 |
| fmod 100000 | 119.8 us | 162.7 us | 0.74 |
| floor 1000000 masked | 680.4 us | 912.3 us | 0.75 |
| true_divide int64 1000000 | 560.4 us | 746.2 us | 0.75 |
| default_rng binomial n 1000 1000000 | 24.81 ms | 32.72 ms | 0.76 |
| roots deg 100 | 1.76 ms | 2.32 ms | 0.76 |
| true_divide int64 100000 | 56.7 us | 74.5 us | 0.76 |
| default_rng binomial n 1000 100000 | 2.50 ms | 3.29 ms | 0.76 |
| max int64 100000 | 3.9 us | 5.1 us | 0.76 |
| default_rng binomial n 1000 1000 | 25.4 us | 32.9 us | 0.77 |
| strings.greater_equal 100000 | 183.7 us | 234.9 us | 0.78 |
| trace 1000x1000 | 1.1 us | 1.4 us | 0.79 |
| any 100000 | 8.0 us | 10.2 us | 0.79 |
| multiply c128 100000 | 24.4 us | 30.5 us | 0.80 |
| nanvar 1000000 | 1.65 ms | 2.06 ms | 0.80 |
| outer 1000 | 304.0 us | 376.6 us | 0.81 |
| all 100000 | 8.2 us | 10.2 us | 0.81 |
| isfinite 100000 | 7.8 us | 9.6 us | 0.81 |
| convolve 100000 x 101 same | 2.68 ms | 3.29 ms | 0.82 |
| minimum 1000000 | 155.1 us | 190.2 us | 0.82 |
| nancumsum 1000000 | 2.63 ms | 3.21 ms | 0.82 |
| negative 1000000 | 97.8 us | 116.8 us | 0.84 |
| isfinite 1000000 | 80.2 us | 95.7 us | 0.84 |
| concatenate 1000000 masked | 314.9 us | 375.2 us | 0.84 |
| ifft2 256x256 | 488.4 us | 580.6 us | 0.84 |
| add scalar 1000000 | 98.8 us | 117.4 us | 0.84 |
| fmod 1000 | 1.4 us | 1.7 us | 0.85 |
| strings.not_equal 100000 | 168.8 us | 198.0 us | 0.85 |
| divide f32 1000000 | 76.0 us | 89.1 us | 0.85 |
| average weighted 1000000 | 414.5 us | 484.7 us | 0.86 |
| Polynomial call deg 5, 1000000 | 2.39 ms | 2.79 ms | 0.86 |
| subtract 1000000 | 150.6 us | 174.8 us | 0.86 |
| add c128 1000000 | 302.0 us | 349.9 us | 0.86 |
| fft c128 1048576 | 10.73 ms | 12.39 ms | 0.87 |
| strings.center 100000 | 481.3 us | 555.6 us | 0.87 |
| take 100000 of 1000000 | 67.7 us | 77.9 us | 0.87 |
| any 1000000 | 88.1 us | 100.7 us | 0.87 |
| fft2 256x256 | 472.1 us | 539.0 us | 0.88 |
| where 100000 | 38.3 us | 43.4 us | 0.88 |
| roll 1000000 | 99.2 us | 111.8 us | 0.89 |
| multiply c128 1000000 | 321.4 us | 361.7 us | 0.89 |
| nanargmax 1000000 | 485.6 us | 542.7 us | 0.89 |
| maximum 1000000 | 157.0 us | 175.0 us | 0.90 |
| max f32 100000 | 2.7 us | 3.0 us | 0.90 |
| sum axis0 1000x1000 masked | 601.0 us | 668.4 us | 0.90 |
| chebfit deg 10, 1000 | 104.9 us | 116.5 us | 0.90 |
| RandomState poisson 1000000 | 35.69 ms | 39.55 ms | 0.90 |
| std axis1 1000x1000 | 586.8 us | 649.7 us | 0.90 |
| all 1000000 | 92.2 us | 101.8 us | 0.91 |
| flatten transposed 1000x1000 | 441.6 us | 486.6 us | 0.91 |
| interp 100000 in 1000 | 842.4 us | 924.7 us | 0.91 |
| strings.endswith 100000 | 162.6 us | 177.4 us | 0.92 |
| nanargmin 1000000 | 485.3 us | 528.5 us | 0.92 |
| fmod 1000000 | 1.49 ms | 1.63 ms | 0.92 |
| strings.less 100000 | 183.8 us | 198.7 us | 0.93 |
| median 100000 | 82.2 us | 88.8 us | 0.93 |
| reshape copy 1000x1000 -> 500x2000 | 429.4 us | 462.8 us | 0.93 |
| argsort 1000000 | 4.67 ms | 5.04 ms | 0.93 |
| ceil 1000000 | 108.0 us | 116.0 us | 0.93 |
| log 1000000 masked | 2.94 ms | 3.16 ms | 0.93 |
| unique 1000000 ints | 10.28 ms | 10.98 ms | 0.94 |
| fft axis0 256x256 | 321.5 us | 342.8 us | 0.94 |
| transpose copy 1000x1000 | 427.4 us | 453.5 us | 0.94 |
| floor 1000000 | 109.5 us | 115.9 us | 0.94 |
| swapaxes copy 1000x1000 | 432.3 us | 456.6 us | 0.95 |
| extract 1000000 | 400.4 us | 422.5 us | 0.95 |
| cumsum 1000000 | 2.17 ms | 2.29 ms | 0.95 |
| rfft 100000 | 394.5 us | 414.4 us | 0.95 |
| isinf 100000 | 8.5 us | 8.9 us | 0.95 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.38 ms | 0.95 |
| cos 1000000 | 6.55 ms | 6.84 ms | 0.96 |
| rot90 copy 1000x1000 | 434.7 us | 453.7 us | 0.96 |
| ifft c128 1048576 | 11.45 ms | 11.94 ms | 0.96 |
| isinf 1000000 | 84.9 us | 88.5 us | 0.96 |
| cos 100000 | 663.2 us | 689.3 us | 0.96 |
| multiply f32 1000000 | 58.5 us | 60.7 us | 0.96 |
| square 1000000 | 108.6 us | 112.5 us | 0.97 |
| minimum 100000 | 15.9 us | 16.5 us | 0.97 |
| floor_divide int64 1000000 | 1.30 ms | 1.34 ms | 0.97 |
| add f32 1000000 | 58.7 us | 60.5 us | 0.97 |
| repeat axis0 256x256 x 3 | 16.0 us | 16.5 us | 0.97 |
| floor_divide int64 100000 | 130.3 us | 134.2 us | 0.97 |
| convolve 10000 x 10000 full | 35.53 ms | 36.50 ms | 0.97 |
| not_equal 100000 | 11.7 us | 12.0 us | 0.97 |
| cholesky 64 | 17.7 us | 18.2 us | 0.97 |
| cos 1000 | 6.8 us | 6.9 us | 0.98 |
| multiply scalar 1000000 | 98.6 us | 100.9 us | 0.98 |
| maximum f32 1000000 | 75.3 us | 77.0 us | 0.98 |
| maximum 100000 | 16.0 us | 16.3 us | 0.98 |
| max int64 1000000 | 50.9 us | 51.7 us | 0.98 |
| argmax int64 1000000 | 50.5 us | 51.3 us | 0.99 |
| equal 100000 | 11.7 us | 11.9 us | 0.99 |
| rfft 65536 | 207.5 us | 210.2 us | 0.99 |
| maximum int64 1000000 | 144.1 us | 145.9 us | 0.99 |
| less_equal 100000 | 11.7 us | 11.8 us | 0.99 |
| greater 100000 | 11.7 us | 11.9 us | 0.99 |
| argmax int64 100000 | 5.0 us | 5.1 us | 1.00 |
| sin 1000000 masked | 6.81 ms | 6.81 ms | 1.00 |

## bitwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bitwise_and 100000 | 17.4 us | 16.6 us | 1.05 |
| bitwise_and 1000000 | 185.9 us | 144.4 us | 1.29 |
| bitwise_and bool 1000000 | 22.0 us | 20.3 us | 1.08 |
| bitwise_count 100000 | 27.3 us | 17.0 us | 1.61 |
| bitwise_count 1000000 | 269.2 us | 169.3 us | 1.59 |
| bitwise_or 100000 | 17.3 us | 16.4 us | 1.05 |
| bitwise_or 1000000 | 178.9 us | 145.1 us | 1.23 |
| bitwise_xor 100000 | 17.4 us | 16.4 us | 1.06 |
| bitwise_xor 1000000 | 181.5 us | 144.5 us | 1.26 |
| invert 100000 | 11.2 us | 10.2 us | 1.10 |
| invert 1000000 | 117.8 us | 94.9 us | 1.24 |
| left_shift by 3 100000 | 11.4 us | 10.1 us | 1.12 |
| left_shift by 3 1000000 | 118.8 us | 95.6 us | 1.24 |
| packbits 1000000 | 1.53 ms | 299.4 us | 5.11 |
| right_shift by 3 100000 | 11.7 us | 10.3 us | 1.13 |
| right_shift by 3 1000000 | 119.5 us | 100.3 us | 1.19 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 214.8 us | 117.8 us | 1.82 |
| add (1000,1000)+(1000,1) | 273.3 us | 99.7 us | 2.74 |
| add (256,256)+(256,) | 13.4 us | 6.5 us | 2.07 |
| divide (1000,1000)/(1000,) | 242.0 us | 190.1 us | 1.27 |
| maximum (1000,1000),(1000,) | 191.3 us | 115.2 us | 1.66 |
| multiply (1000,1)*(1,1000) | 318.2 us | 58.4 us | 5.45 |
| multiply scalar 1000000 | 98.6 us | 100.9 us | 0.98 |
| subtract (1000,1000)-(1000,) | 210.5 us | 105.7 us | 1.99 |
| where (1000,1000) vs scalar | 399.1 us | 391.4 us | 1.02 |

## creation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| arange 1000000 | 183.9 us | 603.5 us | 0.30 |
| diag 1000 from vector | 55.5 us | 749.1 us | 0.07 |
| eye 1000 | 55.4 us | 731.1 us | 0.08 |
| full 1000000 | 93.3 us | 50.2 us | 1.86 |
| geomspace 100000 | 321.9 us | 603.1 us | 0.53 |
| identity 1000 | 55.6 us | 729.0 us | 0.08 |
| linspace 1000000 | 321.9 us | 118.8 us | 2.71 |
| logspace 100000 | 308.5 us | 594.5 us | 0.52 |
| meshgrid 1000x1000 | 170.9 us | 1.41 ms | 0.12 |
| ones 1000000 | 93.6 us | 49.9 us | 1.88 |
| tri 1000 | 418.1 us | 700.6 us | 0.60 |
| vander 100000 x 5 | 1.74 ms | 708.1 us | 2.45 |

## datetime

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| datetime64 + timedelta64 | 29.9 us | 244.9 us | 0.12 |
| datetime64 - datetime64 | 29.2 us | 243.2 us | 0.12 |
| datetime64 - timedelta64 | 30.0 us | 245.2 us | 0.12 |
| datetime64 astype M | 310.7 us | 902.5 us | 0.34 |
| datetime64 less | 30.2 us | 240.9 us | 0.13 |
| is_busday | 63.9 us | 185.3 us | 0.35 |
| timedelta64 abs | 20.4 us | 7.1 us | 2.88 |
| timedelta64 add | 29.3 us | 223.6 us | 0.13 |
| timedelta64 floor_divide | 49.5 us | 81.3 us | 0.61 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 346 ns | 71 ns | 4.89 |
| absolute 100000 | 11.2 us | 10.2 us | 1.10 |
| absolute 1000000 | 123.5 us | 107.4 us | 1.15 |
| absolute f32 100000 | 4.6 us | 3.0 us | 1.51 |
| absolute f32 1000000 | 59.4 us | 52.8 us | 1.13 |
| add 1000 | 353 ns | 104 ns | 3.38 |
| add 100000 | 11.2 us | 10.6 us | 1.06 |
| add 1000000 | 124.5 us | 120.2 us | 1.04 |
| add astype f32 1000000 | 94.3 us | 83.3 us | 1.13 |
| add c128 100000 | 23.3 us | 22.3 us | 1.04 |
| add c128 1000000 | 302.0 us | 349.9 us | 0.86 |
| add f32 100000 | 4.9 us | 3.4 us | 1.43 |
| add f32 1000000 | 58.7 us | 60.5 us | 0.97 |
| add int64 100000 | 11.0 us | 10.5 us | 1.05 |
| add int64 1000000 | 102.7 us | 97.6 us | 1.05 |
| add scalar 1000 | 456 ns | 131 ns | 3.49 |
| add scalar 100000 | 10.7 us | 10.3 us | 1.04 |
| add scalar 1000000 | 98.8 us | 117.4 us | 0.84 |
| angle c128 100000 | 271.4 us | 830.3 us | 0.33 |
| angle c128 1000000 | 2.69 ms | 8.15 ms | 0.33 |
| arctan 1000 | 790 ns | 5.4 us | 0.15 |
| arctan 100000 | 51.5 us | 538.9 us | 0.10 |
| arctan 1000000 | 530.1 us | 5.39 ms | 0.10 |
| arctan2 1000 | 1.4 us | 7.6 us | 0.18 |
| arctan2 100000 | 109.7 us | 758.2 us | 0.14 |
| arctan2 1000000 | 1.13 ms | 7.58 ms | 0.15 |
| astype f64 from int64 100000 | 19.5 us | 12.1 us | 1.61 |
| astype f64 from int64 1000000 | 188.1 us | 116.9 us | 1.61 |
| astype int64 from f64 100000 | 19.7 us | 252.4 us | 0.08 |
| astype int64 from f64 1000000 | 194.6 us | 2.54 ms | 0.08 |
| cbrt 1000 | 704 ns | 7.1 us | 0.10 |
| cbrt 100000 | 41.3 us | 697.1 us | 0.06 |
| cbrt 1000000 | 439.3 us | 7.04 ms | 0.06 |
| ceil 1000 | 339 ns | 90 ns | 3.78 |
| ceil 100000 | 11.0 us | 10.1 us | 1.09 |
| ceil 1000000 | 108.0 us | 116.0 us | 0.93 |
| clip 1000 | 1.4 us | 80 ns | 17.26 |
| clip 100000 | 20.9 us | 10.4 us | 2.01 |
| clip 1000000 | 217.1 us | 117.1 us | 1.85 |
| clip int64 1000 | 3.6 us | 108 ns | 33.46 |
| clip int64 100000 | 41.4 us | 10.7 us | 3.88 |
| conjugate c128 100000 | 23.3 us | 22.6 us | 1.03 |
| conjugate c128 1000000 | 321.3 us | 256.8 us | 1.25 |
| copy 100000 | 10.3 us | 9.8 us | 1.05 |
| copy 1000000 | 112.8 us | 94.5 us | 1.19 |
| copysign 1000 | 591 ns | 117 ns | 5.06 |
| copysign 100000 | 29.2 us | 16.6 us | 1.76 |
| copysign 1000000 | 294.4 us | 179.3 us | 1.64 |
| cos 1000 | 6.8 us | 6.9 us | 0.98 |
| cos 100000 | 663.2 us | 689.3 us | 0.96 |
| cos 1000000 | 6.55 ms | 6.84 ms | 0.96 |
| divide 1000 | 456 ns | 229 ns | 1.99 |
| divide 100000 | 20.0 us | 19.6 us | 1.02 |
| divide 1000000 | 190.8 us | 186.7 us | 1.02 |
| divide f32 100000 | 7.9 us | 6.8 us | 1.15 |
| divide f32 1000000 | 76.0 us | 89.1 us | 0.85 |
| exp 1000 | 682 ns | 603 ns | 1.13 |
| exp 100000 | 42.3 us | 58.2 us | 0.73 |
| exp 1000000 | 419.9 us | 582.8 us | 0.72 |
| exp f32 100000 | 24.7 us | 70.1 us | 0.35 |
| exp f32 1000000 | 247.9 us | 707.2 us | 0.35 |
| exp2 1000 | 700 ns | 1.3 us | 0.54 |
| exp2 100000 | 48.0 us | 125.5 us | 0.38 |
| exp2 1000000 | 412.5 us | 1.26 ms | 0.33 |
| expm1 1000 | 855 ns | 2.3 us | 0.37 |
| expm1 100000 | 55.7 us | 227.1 us | 0.25 |
| expm1 1000000 | 559.5 us | 2.28 ms | 0.25 |
| floor 1000 | 340 ns | 90 ns | 3.75 |
| floor 100000 | 11.1 us | 10.2 us | 1.08 |
| floor 1000000 | 109.5 us | 115.9 us | 0.94 |
| floor_divide 1000 | 4.8 us | 2.7 us | 1.77 |
| floor_divide 100000 | 464.2 us | 267.1 us | 1.74 |
| floor_divide 1000000 | 4.53 ms | 2.74 ms | 1.65 |
| floor_divide int64 100000 | 130.3 us | 134.2 us | 0.97 |
| floor_divide int64 1000000 | 1.30 ms | 1.34 ms | 0.97 |
| fmod 1000 | 1.4 us | 1.7 us | 0.85 |
| fmod 100000 | 119.8 us | 162.7 us | 0.74 |
| fmod 1000000 | 1.49 ms | 1.63 ms | 0.92 |
| hypot 1000 | 2.8 us | 2.5 us | 1.13 |
| hypot 100000 | 265.1 us | 249.0 us | 1.06 |
| hypot 1000000 | 2.61 ms | 2.53 ms | 1.03 |
| isnan 1000000 | 68.1 us | 98.6 us | 0.69 |
| log 1000 | 802 ns | 1.6 us | 0.49 |
| log 100000 | 52.0 us | 159.8 us | 0.33 |
| log 1000000 | 537.5 us | 1.59 ms | 0.34 |
| log f32 100000 | 18.5 us | 116.2 us | 0.16 |
| log f32 1000000 | 184.7 us | 1.16 ms | 0.16 |
| log10 1000 | 766 ns | 3.4 us | 0.23 |
| log10 100000 | 47.4 us | 334.5 us | 0.14 |
| log10 1000000 | 491.7 us | 3.35 ms | 0.15 |
| log1p 1000 | 754 ns | 2.9 us | 0.26 |
| log1p 100000 | 45.8 us | 286.2 us | 0.16 |
| log1p 1000000 | 478.2 us | 2.86 ms | 0.17 |
| log2 1000 | 720 ns | 1.9 us | 0.39 |
| log2 100000 | 42.5 us | 180.8 us | 0.24 |
| log2 1000000 | 461.5 us | 1.80 ms | 0.26 |
| maximum 1000 | 350 ns | 112 ns | 3.12 |
| maximum 100000 | 16.0 us | 16.3 us | 0.98 |
| maximum 1000000 | 157.0 us | 175.0 us | 0.90 |
| maximum f32 100000 | 7.9 us | 6.9 us | 1.16 |
| maximum f32 1000000 | 75.3 us | 77.0 us | 0.98 |
| maximum int64 100000 | 16.7 us | 16.4 us | 1.02 |
| maximum int64 1000000 | 144.1 us | 145.9 us | 0.99 |
| minimum 1000 | 347 ns | 122 ns | 2.86 |
| minimum 100000 | 15.9 us | 16.5 us | 0.97 |
| minimum 1000000 | 155.1 us | 190.2 us | 0.82 |
| mod 1000 | 4.3 us | 2.6 us | 1.63 |
| mod 100000 | 414.0 us | 257.4 us | 1.61 |
| mod 1000000 | 4.04 ms | 2.58 ms | 1.56 |
| multiply 1000 | 347 ns | 106 ns | 3.28 |
| multiply 100000 | 11.2 us | 10.6 us | 1.05 |
| multiply 1000000 | 126.2 us | 120.7 us | 1.05 |
| multiply c128 100000 | 24.4 us | 30.5 us | 0.80 |
| multiply c128 1000000 | 321.4 us | 361.7 us | 0.89 |
| multiply f32 100000 | 5.0 us | 3.5 us | 1.43 |
| multiply f32 1000000 | 58.5 us | 60.7 us | 0.96 |
| multiply int64 100000 | 14.6 us | 12.5 us | 1.17 |
| multiply int64 1000000 | 140.7 us | 129.5 us | 1.09 |
| negative 1000 | 312 ns | 88 ns | 3.56 |
| negative 100000 | 10.7 us | 10.2 us | 1.05 |
| negative 1000000 | 97.8 us | 116.8 us | 0.84 |
| power 1000 | 2.0 us | 2.8 us | 0.71 |
| power 100000 | 159.7 us | 156.7 us | 1.02 |
| power 1000000 | 1.60 ms | 857.6 us | 1.87 |
| power arrays 1000000 | 947.8 us | 847.2 us | 1.12 |
| reciprocal 1000 | 638 ns | 219 ns | 2.91 |
| reciprocal 100000 | 37.6 us | 18.9 us | 1.99 |
| reciprocal 1000000 | 371.2 us | 184.0 us | 2.02 |
| remainder int64 100000 | 128.0 us | 112.8 us | 1.13 |
| remainder int64 1000000 | 1.27 ms | 1.13 ms | 1.12 |
| rint 1000 | 327 ns | 302 ns | 1.08 |
| rint 100000 | 11.0 us | 25.1 us | 0.44 |
| rint 1000000 | 109.1 us | 248.7 us | 0.44 |
| sign 1000 | 609 ns | 140 ns | 4.35 |
| sign 100000 | 31.0 us | 12.1 us | 2.57 |
| sign 1000000 | 309.8 us | 113.6 us | 2.73 |
| sin 1000 | 6.5 us | 3.5 us | 1.86 |
| sin 100000 | 630.5 us | 348.0 us | 1.81 |
| sin 1000000 | 6.31 ms | 3.46 ms | 1.82 |
| sin f32 100000 | 28.6 us | 289.4 us | 0.10 |
| sin f32 1000000 | 283.3 us | 2.89 ms | 0.10 |
| sinh 1000 | 814 ns | 3.0 us | 0.27 |
| sinh 100000 | 57.0 us | 296.5 us | 0.19 |
| sinh 1000000 | 543.1 us | 2.99 ms | 0.18 |
| sqrt 1000 | 922 ns | 373 ns | 2.47 |
| sqrt 100000 | 67.4 us | 34.6 us | 1.95 |
| sqrt 1000000 | 684.3 us | 341.1 us | 2.01 |
| sqrt f32 100000 | 21.1 us | 10.5 us | 2.01 |
| sqrt f32 1000000 | 207.7 us | 105.2 us | 1.97 |
| square 1000 | 339 ns | 90 ns | 3.77 |
| square 100000 | 11.3 us | 10.4 us | 1.08 |
| square 1000000 | 108.6 us | 112.5 us | 0.97 |
| square int64 100000 | 11.5 us | 10.7 us | 1.08 |
| square int64 1000000 | 111.0 us | 107.4 us | 1.03 |
| subtract 1000 | 344 ns | 117 ns | 2.94 |
| subtract 100000 | 16.9 us | 16.3 us | 1.04 |
| subtract 1000000 | 150.6 us | 174.8 us | 0.86 |
| tan 1000 | 936 ns | 5.7 us | 0.16 |
| tan 100000 | 66.2 us | 564.6 us | 0.12 |
| tan 1000000 | 660.8 us | 5.62 ms | 0.12 |
| tanh 1000 | 860 ns | 4.7 us | 0.18 |
| tanh 100000 | 58.9 us | 465.3 us | 0.13 |
| tanh 1000000 | 593.8 us | 4.67 ms | 0.13 |
| true_divide int64 100000 | 56.7 us | 74.5 us | 0.76 |
| true_divide int64 1000000 | 560.4 us | 746.2 us | 0.75 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.4 us | 4.7 us | 1.36 |
| fft 100000 | 678.3 us | 645.0 us | 1.05 |
| fft 1024 | 6.3 us | 3.6 us | 1.76 |
| fft 1048576 | 12.75 ms | 10.98 ms | 1.16 |
| fft 65536 | 374.2 us | 321.8 us | 1.16 |
| fft axis0 256x256 | 321.5 us | 342.8 us | 0.94 |
| fft axis1 256x256 | 119.7 us | 206.8 us | 0.58 |
| fft c128 1024 | 6.0 us | 3.5 us | 1.74 |
| fft c128 1048576 | 10.73 ms | 12.39 ms | 0.87 |
| fft c128 65536 | 409.4 us | 317.3 us | 1.29 |
| fft prime 10007 | 325.5 us | 543.3 us | 0.60 |
| fft2 1000x1000 | 6.19 ms | 14.12 ms | 0.44 |
| fft2 256x256 | 472.1 us | 539.0 us | 0.88 |
| fft2 64x64 | 19.5 us | 35.7 us | 0.55 |
| fftfreq 1000000 | 581.8 us | 150.9 us | 3.86 |
| fftn 32x32x32 | 213.9 us | 656.7 us | 0.33 |
| fftn 64x64x64 | 3.84 ms | 5.54 ms | 0.69 |
| fftshift 1000000 | 117.0 us | 189.9 us | 0.62 |
| fftshift 1000x1000 | 133.7 us | 441.5 us | 0.30 |
| ifft 1024 | 7.4 us | 3.7 us | 1.98 |
| ifft 65536 | 445.5 us | 328.6 us | 1.36 |
| ifft c128 1048576 | 11.45 ms | 11.94 ms | 0.96 |
| ifft2 256x256 | 488.4 us | 580.6 us | 0.84 |
| irfft 1048576 | 4.73 ms | 14.73 ms | 0.32 |
| irfft 65536 | 230.3 us | 376.3 us | 0.61 |
| rfft 100000 | 394.5 us | 414.4 us | 0.95 |
| rfft 1024 | 4.4 us | 3.0 us | 1.49 |
| rfft 1048576 | 4.12 ms | 4.03 ms | 1.02 |
| rfft 65536 | 207.5 us | 210.2 us | 0.99 |
| rfft2 1024x1024 | 2.51 ms | 10.42 ms | 0.24 |
| rfft2 256x256 | 124.6 us | 430.3 us | 0.29 |
| rfftfreq 1000000 | 237.4 us | 51.7 us | 4.59 |
| rfftn 64x64x64 | 671.8 us | 2.88 ms | 0.23 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 929.8 us | 778.0 us | 1.20 |
| cholesky 512 | 6.81 ms | 4.54 ms | 1.50 |
| cholesky 64 | 17.7 us | 18.2 us | 0.97 |
| det 256 | 1.36 ms | 679.0 us | 2.00 |
| det 512 | 10.16 ms | 4.09 ms | 2.48 |
| det 64 | 26.1 us | 21.6 us | 1.21 |
| dot 256 | 3.47 ms | 515.7 us | 6.73 |
| dot vectors 1000000 | 370.6 us | 189.0 us | 1.96 |
| eig 128 | 2.10 ms | 1.79 ms | 1.17 |
| eig 256 | 14.75 ms | 9.07 ms | 1.63 |
| eig 64 | 304.8 us | 258.5 us | 1.18 |
| eigh 128 | 1.11 ms | 751.7 us | 1.47 |
| eigh 256 | 7.69 ms | 4.49 ms | 1.71 |
| eigh 512 | 59.48 ms | 30.99 ms | 1.92 |
| eigh 64 | 157.1 us | 148.2 us | 1.06 |
| eigvals 128 | 1.01 ms | 794.0 us | 1.27 |
| eigvalsh 256 | 2.86 ms | 2.20 ms | 1.30 |
| einsum i,i-> 1000000 | 188.3 us | 3.65 ms | 0.05 |
| einsum i,j->ij 1000 | 240.2 us | 2.94 ms | 0.08 |
| einsum ij,j->i 1000x1000 | 189.5 us | 736.0 us | 0.26 |
| einsum ij,jk->ik 128 | 313.4 us | 176.3 us | 1.78 |
| einsum ij,jk->ik 256 | 2.40 ms | 504.8 us | 4.76 |
| einsum ij->j 1000x1000 | 189.4 us | 398.7 us | 0.48 |
| einsum trace ii 1000 | 1.3 us | 660 ns | 1.99 |
| inner vectors 1000000 | 363.7 us | 1.51 ms | 0.24 |
| inv 128 | 710.9 us | 429.5 us | 1.66 |
| inv 256 | 5.21 ms | 2.63 ms | 1.98 |
| inv 512 | 39.77 ms | 19.55 ms | 2.03 |
| inv 64 | 93.0 us | 73.0 us | 1.27 |
| kron 32x32 | 429.3 us | 4.06 ms | 0.11 |
| lstsq 1000x100 | 3.92 ms | 1.87 ms | 2.10 |
| lstsq 200x50 | 257.7 us | 235.8 us | 1.09 |
| matmul 1024 | 213.61 ms | 16.06 ms | 13.30 |
| matmul 128 | 404.9 us | 167.8 us | 2.41 |
| matmul 256 | 3.46 ms | 505.4 us | 6.85 |
| matmul 512 | 27.16 ms | 2.45 ms | 11.08 |
| matmul 64 | 50.8 us | 20.8 us | 2.44 |
| matmul f32 256 | 3.42 ms | 488.9 us | 6.99 |
| matmul matrix-vector 1000x1000 | 356.0 us | 509.5 us | 0.70 |
| matrix_power 256 ^5 | 10.44 ms | 1.51 ms | 6.93 |
| matrix_power 64 ^8 | 151.8 us | 81.1 us | 1.87 |
| matrix_rank 128 | 711.1 us | 458.4 us | 1.55 |
| norm 1000 | 1.0 us | 201 ns | 5.09 |
| norm 100000 | 36.8 us | 18.0 us | 2.04 |
| norm 1000000 | 360.8 us | 195.6 us | 1.84 |
| norm matrix 1-norm 1000x1000 | 194.2 us | 897.2 us | 0.22 |
| norm matrix 2-norm 256x256 | 8.30 ms | 3.56 ms | 2.33 |
| norm matrix 256x256 | 24.2 us | 10.0 us | 2.42 |
| outer 1000 | 304.0 us | 376.6 us | 0.81 |
| pinv 128 | 3.27 ms | 1.53 ms | 2.14 |
| pinv 256 | 31.67 ms | 9.36 ms | 3.38 |
| pinv 64 | 382.8 us | 293.9 us | 1.30 |
| qr 256 | 6.76 ms | 3.57 ms | 1.89 |
| qr 512 | 56.79 ms | 25.71 ms | 2.21 |
| qr 64 | 96.8 us | 64.1 us | 1.51 |
| slogdet 256 | 1.35 ms | 676.3 us | 2.00 |
| solve 1024 | 78.04 ms | 30.95 ms | 2.52 |
| solve 128 | 193.1 us | 141.8 us | 1.36 |
| solve 256 | 1.36 ms | 705.8 us | 1.93 |
| solve 512 | 10.20 ms | 4.50 ms | 2.27 |
| solve 64 | 28.4 us | 25.0 us | 1.13 |
| svd 128 | 2.04 ms | 1.32 ms | 1.55 |
| svd 256 | 18.05 ms | 8.56 ms | 2.11 |
| svd 64 | 304.6 us | 261.2 us | 1.17 |
| svdvals 256 | 8.27 ms | 3.61 ms | 2.29 |
| svdvals 512 | 76.55 ms | 24.94 ms | 3.07 |
| tensordot axes=1 256 | 3.56 ms | 531.2 us | 6.70 |
| trace 1000x1000 | 1.1 us | 1.4 us | 0.79 |
| vdot vectors 1000000 | 360.5 us | 637.0 us | 0.57 |

## logic

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| all 100000 | 8.2 us | 10.2 us | 0.81 |
| all 1000000 | 92.2 us | 101.8 us | 0.91 |
| allclose 100000 | 110.0 us | 95.9 us | 1.15 |
| allclose 1000000 | 1.56 ms | 960.1 us | 1.62 |
| array_equal 100000 | 8.7 us | 55.9 us | 0.15 |
| array_equal 1000000 | 90.8 us | 539.2 us | 0.17 |
| equal 1000 | 320 ns | 130 ns | 2.46 |
| equal 100000 | 11.7 us | 11.9 us | 0.99 |
| equal 1000000 | 127.8 us | 113.1 us | 1.13 |
| greater 1000 | 314 ns | 129 ns | 2.43 |
| greater 100000 | 11.7 us | 11.9 us | 0.99 |
| greater 1000000 | 126.9 us | 120.0 us | 1.06 |
| isclose 100000 | 118.4 us | 77.3 us | 1.53 |
| isclose 1000000 | 2.11 ms | 769.4 us | 2.74 |
| isfinite 1000 | 338 ns | 118 ns | 2.86 |
| isfinite 100000 | 7.8 us | 9.6 us | 0.81 |
| isfinite 1000000 | 80.2 us | 95.7 us | 0.84 |
| isinf 1000 | 337 ns | 111 ns | 3.03 |
| isinf 100000 | 8.5 us | 8.9 us | 0.95 |
| isinf 1000000 | 84.9 us | 88.5 us | 0.96 |
| isnan 1000 | 308 ns | 120 ns | 2.57 |
| isnan 100000 | 6.7 us | 9.6 us | 0.70 |
| less_equal 1000 | 312 ns | 130 ns | 2.40 |
| less_equal 100000 | 11.7 us | 11.8 us | 0.99 |
| less_equal 1000000 | 128.9 us | 112.4 us | 1.15 |
| logical_and 1000 | 291 ns | 47 ns | 6.23 |
| logical_and 100000 | 1.7 us | 1.3 us | 1.38 |
| logical_and 1000000 | 21.8 us | 21.3 us | 1.02 |
| logical_not 1000 | 251 ns | 32 ns | 7.74 |
| logical_not 100000 | 1.4 us | 865 ns | 1.65 |
| logical_not 1000000 | 14.5 us | 13.4 us | 1.08 |
| logical_or 1000 | 293 ns | 46 ns | 6.41 |
| logical_or 100000 | 1.7 us | 1.3 us | 1.35 |
| logical_or 1000000 | 21.9 us | 21.3 us | 1.03 |
| logical_xor 1000 | 271 ns | 45 ns | 5.98 |
| logical_xor 100000 | 1.5 us | 1.2 us | 1.24 |
| logical_xor 1000000 | 22.0 us | 21.0 us | 1.05 |
| nan_to_num 1000000 | 1.01 ms | 377.8 us | 2.68 |
| not_equal 1000 | 316 ns | 130 ns | 2.43 |
| not_equal 100000 | 11.7 us | 12.0 us | 0.97 |
| not_equal 1000000 | 128.1 us | 113.5 us | 1.13 |
| where 3 arrays 1000000 | 345.6 us | 235.3 us | 1.47 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000000 masked | 680.7 us | 970.6 us | 0.70 |
| add 100000 masked | 73.0 us | 17.0 us | 4.28 |
| add 1000000 masked | 721.4 us | 156.2 us | 4.62 |
| anom 1000000 masked | 1.80 ms | 1.04 ms | 1.73 |
| argmax 1000000 masked | 623.5 us | 240.7 us | 2.59 |
| average 1000000 masked | 996.9 us | 444.8 us | 2.24 |
| compressed 1000000 masked | 633.9 us | 357.1 us | 1.77 |
| concatenate 1000000 masked | 314.9 us | 375.2 us | 0.84 |
| count 1000000 masked | 192.4 us | 119.3 us | 1.61 |
| cumsum 1000000 masked | 5.52 ms | 3.52 ms | 1.57 |
| divide 1000000 masked | 2.15 ms | 1.94 ms | 1.11 |
| exp 1000000 masked | 1.02 ms | 3.06 ms | 0.33 |
| filled 1000000 masked | 499.2 us | 198.3 us | 2.52 |
| floor 1000000 masked | 680.4 us | 912.3 us | 0.75 |
| greater 1000000 masked | 549.7 us | 371.9 us | 1.48 |
| log 1000000 masked | 2.94 ms | 3.16 ms | 0.93 |
| masked_greater 1000000 | 3.21 ms | 928.5 us | 3.45 |
| masked_invalid 1000000 | 3.21 ms | 180.2 us | 17.82 |
| max 1000000 masked | 602.6 us | 247.5 us | 2.43 |
| maximum 1000000 masked | 2.05 ms | 1.68 ms | 1.22 |
| mean 100000 masked | 84.2 us | 37.5 us | 2.24 |
| mean 1000000 masked | 793.7 us | 365.2 us | 2.17 |
| mean axis1 1000x1000 masked | 864.7 us | 372.0 us | 2.32 |
| median 1000000 masked | 8.32 ms | 1.11 ms | 7.48 |
| min 1000000 masked | 602.4 us | 240.6 us | 2.50 |
| multiply 1000000 masked | 699.9 us | 166.4 us | 4.21 |
| ptp 1000000 masked | 1.21 ms | 493.4 us | 2.45 |
| sin 1000000 masked | 6.81 ms | 6.81 ms | 1.00 |
| sort 1000000 masked | 23.74 ms | 12.67 ms | 1.87 |
| sqrt 100000 masked | 237.1 us | 165.5 us | 1.43 |
| sqrt 1000000 masked | 2.39 ms | 1.68 ms | 1.42 |
| std 1000000 masked | 3.22 ms | 1.96 ms | 1.64 |
| std axis0 1000x1000 masked | 3.22 ms | 2.96 ms | 1.09 |
| subtract 1000000 masked | 698.4 us | 168.3 us | 4.15 |
| sum 100000 masked | 62.4 us | 27.5 us | 2.27 |
| sum 1000000 masked | 599.2 us | 281.2 us | 2.13 |
| sum axis0 1000x1000 masked | 601.0 us | 668.4 us | 0.90 |
| var 100000 masked | 352.6 us | 119.3 us | 2.95 |
| var 1000000 masked | 3.41 ms | 2.06 ms | 1.66 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| append 2x1000000 | 227.4 us | 928.8 us | 0.24 |
| boolean mask 1000000 | 580.5 us | 349.1 us | 1.66 |
| broadcast_to copy 1000 -> 1000x1000 | 61.0 us | 58.9 us | 1.04 |
| column_stack 2x100000 | 34.8 us | 359.7 us | 0.10 |
| concatenate 2x1000 | 514 ns | 112 ns | 4.58 |
| concatenate 2x1000000 | 193.3 us | 190.2 us | 1.02 |
| concatenate axis0 2x256x256 | 12.6 us | 11.5 us | 1.10 |
| concatenate axis1 2x256x256 | 14.4 us | 28.3 us | 0.51 |
| extract 1000000 | 400.4 us | 422.5 us | 0.95 |
| flatnonzero 1000000 | 2.03 ms | 560.3 us | 3.62 |
| flatten transposed 1000x1000 | 441.6 us | 486.6 us | 0.91 |
| flip 1000000 | 190.1 us | 117.0 us | 1.62 |
| flipud copy 1000x1000 | 115.5 us | 107.8 us | 1.07 |
| hstack 2x256x256 | 15.1 us | 28.9 us | 0.52 |
| nonzero 1000000 | 2.03 ms | 6.89 ms | 0.29 |
| pad constant 100000 | 16.4 us | 240.1 us | 0.07 |
| pad edge 256x256 | 18.6 us | 233.3 us | 0.08 |
| pad reflect 100000 | 17.2 us | 245.4 us | 0.07 |
| repeat 100000 x 5 | 111.8 us | 91.6 us | 1.22 |
| repeat axis0 256x256 x 3 | 16.0 us | 16.5 us | 0.97 |
| repeat axis1 256x256 x 3 | 53.4 us | 45.6 us | 1.17 |
| reshape copy 1000x1000 -> 500x2000 | 429.4 us | 462.8 us | 0.93 |
| resize 100000 -> 300000 | 31.5 us | 335.8 us | 0.09 |
| roll 100000 | 14.1 us | 10.2 us | 1.38 |
| roll 1000000 | 99.2 us | 111.8 us | 0.89 |
| roll axis1 1000x1000 | 124.9 us | 238.4 us | 0.52 |
| rot90 copy 1000x1000 | 434.7 us | 453.7 us | 0.96 |
| stack 2x100000 | 21.9 us | 20.3 us | 1.08 |
| stack 2x1000000 | 195.3 us | 189.6 us | 1.03 |
| swapaxes copy 1000x1000 | 432.3 us | 456.6 us | 0.95 |
| take 100000 of 1000000 | 67.7 us | 77.9 us | 0.87 |
| take 100000 of 1000000 axis0 1000x1000 | 48.99 ms | 48.11 ms | 1.02 |
| take_along_axis 256x256 | 122.3 us | 177.5 us | 0.69 |
| tile 1000 x 100 | 6.3 us | 4.7 us | 1.35 |
| tile 256x256 x (2,2) | 37.1 us | 59.1 us | 0.63 |
| transpose copy 1000x1000 | 427.4 us | 453.5 us | 0.94 |
| transpose copy 1024x1024 | 4.71 ms | 1.13 ms | 4.16 |
| transpose copy 256x256 | 59.2 us | 37.1 us | 1.60 |
| transpose copy 64x64 | 1.1 us | 1.9 us | 0.57 |
| tril 1000x1000 | 639.5 us | 1.40 ms | 0.46 |
| triu 1000x1000 | 633.7 us | 1.42 ms | 0.45 |
| vstack 2x256x256 | 13.2 us | 11.5 us | 1.15 |
| where 1000 | 1.4 us | 534 ns | 2.69 |
| where 100000 | 38.3 us | 43.4 us | 0.88 |
| where 1000000 | 402.4 us | 603.0 us | 0.67 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanargmax 1000 | 4.1 us | 513 ns | 7.92 |
| nanargmax 100000 | 53.2 us | 52.3 us | 1.02 |
| nanargmax 1000000 | 485.6 us | 542.7 us | 0.89 |
| nanargmin 1000 | 4.0 us | 516 ns | 7.85 |
| nanargmin 100000 | 53.4 us | 51.8 us | 1.03 |
| nanargmin 1000000 | 485.3 us | 528.5 us | 0.92 |
| nancumsum 1000 | 4.7 us | 1.1 us | 4.41 |
| nancumsum 100000 | 260.6 us | 101.1 us | 2.58 |
| nancumsum 1000000 | 2.63 ms | 3.21 ms | 0.82 |
| nanmax 1000 | 1.6 us | 88 ns | 18.46 |
| nanmax 100000 | 6.1 us | 4.7 us | 1.31 |
| nanmax 1000000 | 55.5 us | 49.3 us | 1.13 |
| nanmax axis1 1000x1000 | 147.7 us | 313.4 us | 0.47 |
| nanmean 1000 | 5.7 us | 622 ns | 9.19 |
| nanmean 100000 | 80.7 us | 39.3 us | 2.06 |
| nanmean 1000000 | 722.2 us | 408.9 us | 1.77 |
| nanmean axis0 1000x1000 | 759.9 us | 394.0 us | 1.93 |
| nanmean axis1 1000x1000 | 773.2 us | 381.0 us | 2.03 |
| nanmedian 1000 | 8.6 us | 3.0 us | 2.87 |
| nanmedian 100000 | 298.6 us | 135.0 us | 2.21 |
| nanmedian 1000000 | 2.62 ms | 1.37 ms | 1.91 |
| nanmin 1000 | 1.6 us | 88 ns | 18.67 |
| nanmin 100000 | 6.1 us | 4.6 us | 1.32 |
| nanmin 1000000 | 54.5 us | 47.9 us | 1.14 |
| nanpercentile 100000 | 591.9 us | 140.0 us | 4.23 |
| nanprod 1000 | 3.1 us | 754 ns | 4.09 |
| nanprod 100000 | 99.8 us | 74.4 us | 1.34 |
| nanprod 1000000 | 979.3 us | 725.9 us | 1.35 |
| nanstd 1000 | 13.0 us | 1.3 us | 9.61 |
| nanstd 100000 | 178.3 us | 81.1 us | 2.20 |
| nanstd 1000000 | 1.64 ms | 1.63 ms | 1.01 |
| nanstd axis0 1000x1000 | 1.67 ms | 1.62 ms | 1.03 |
| nansum 1000 | 2.7 us | 275 ns | 9.81 |
| nansum 100000 | 58.0 us | 26.7 us | 2.17 |
| nansum 1000000 | 523.8 us | 262.5 us | 2.00 |
| nansum axis0 1000x1000 | 517.8 us | 267.0 us | 1.94 |
| nansum axis1 1000x1000 | 571.4 us | 257.3 us | 2.22 |
| nanvar 1000 | 12.5 us | 1.3 us | 9.50 |
| nanvar 100000 | 181.9 us | 81.4 us | 2.23 |
| nanvar 1000000 | 1.65 ms | 2.06 ms | 0.80 |

## numerics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| convolve 10000 x 10000 full | 35.53 ms | 36.50 ms | 0.97 |
| convolve 100000 x 101 same | 2.68 ms | 3.29 ms | 0.82 |
| convolve 100000 x 6 full | 74.4 us | 248.7 us | 0.30 |
| correlate 100000 x 101 same | 2.69 ms | 6.10 ms | 0.44 |
| correlate 100000 x 101 valid | 2.68 ms | 7.83 ms | 0.34 |
| interp 100000 in 1000 | 842.4 us | 924.7 us | 0.91 |
| trapezoid 1000000 | 563.2 us | 281.7 us | 2.00 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| Chebyshev call deg 5, 100000 | 243.6 us | 660.9 us | 0.37 |
| Chebyshev call deg 5, 1000000 | 7.37 ms | 6.72 ms | 1.10 |
| Hermite call deg 5, 100000 | 273.8 us | 655.1 us | 0.42 |
| Legendre call deg 5, 100000 | 321.7 us | 861.6 us | 0.37 |
| Polynomial call deg 5, 100000 | 187.9 us | 279.4 us | 0.67 |
| Polynomial call deg 5, 1000000 | 2.39 ms | 2.79 ms | 0.86 |
| chebfit deg 10, 1000 | 104.9 us | 116.5 us | 0.90 |
| chebfit deg 5, 10000 | 358.3 us | 618.8 us | 0.58 |
| chebval deg 20, 100000 | 945.8 us | 3.10 ms | 0.30 |
| chebvander deg 10, 100000 | 518.8 us | 3.85 ms | 0.13 |
| hermval deg 20, 100000 | 1.13 ms | 2.99 ms | 0.38 |
| legval deg 20, 100000 | 1.40 ms | 4.30 ms | 0.33 |
| polyder deg 100 | 2.0 us | 107 ns | 19.02 |
| polydiv deg 100 by deg 20 | 530.7 us | 858 ns | 618.42 |
| polyfit deg 10, 100000 | 12.19 ms | 8.72 ms | 1.40 |
| polyfit deg 3, 1000 | 55.0 us | 24.9 us | 2.21 |
| polyfit deg 5, 10000 | 639.8 us | 263.3 us | 2.43 |
| polyint deg 100 | 2.1 us | 183 ns | 11.54 |
| polymul deg 100 x deg 100 | 14.0 us | 934 ns | 15.01 |
| polynomial.polyfit deg 5, 10000 | 352.6 us | 616.7 us | 0.57 |
| polynomial.polyval deg 20, 100000 | 588.8 us | 947.0 us | 0.62 |
| polynomial.polyvander deg 10, 100000 | 310.8 us | 3.54 ms | 0.09 |
| polyval deg 20, 100000 | 668.2 us | 597.2 us | 1.12 |
| polyval deg 20, 1000000 | 7.18 ms | 5.90 ms | 1.22 |
| polyval deg 5, 1000 | 6.2 us | 1.2 us | 5.10 |
| polyval deg 5, 100000 | 200.6 us | 139.0 us | 1.44 |
| polyval deg 5, 1000000 | 2.05 ms | 1.12 ms | 1.82 |
| roots deg 100 | 1.76 ms | 2.32 ms | 0.76 |
| roots deg 20 | 39.3 us | 28.7 us | 1.37 |
| roots deg 50 | 210.9 us | 156.6 us | 1.35 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState beta 1000000 | 36.79 ms | 31.33 ms | 1.17 |
| RandomState binomial 1000000 | 20.57 ms | 33.86 ms | 0.61 |
| RandomState exponential 1000000 | 7.17 ms | 5.88 ms | 1.22 |
| RandomState gamma 1000000 | 18.56 ms | 15.45 ms | 1.20 |
| RandomState normal 1000000 | 10.09 ms | 8.53 ms | 1.18 |
| RandomState permutation 100000 | 896.8 us | 534.8 us | 1.68 |
| RandomState poisson 1000000 | 35.69 ms | 39.55 ms | 0.90 |
| RandomState rand 1000 | 3.3 us | 2.3 us | 1.42 |
| RandomState rand 1000000 | 2.97 ms | 2.24 ms | 1.32 |
| RandomState randint 1000000 | 2.51 ms | 1.78 ms | 1.41 |
| RandomState randn 1000000 | 9.54 ms | 8.17 ms | 1.17 |
| RandomState shuffle 100000 | 875.2 us | 704.6 us | 1.24 |
| RandomState uniform 1000000 | 3.49 ms | 2.25 ms | 1.55 |
| default_rng beta 1000 | 27.8 us | 20.7 us | 1.35 |
| default_rng beta 100000 | 2.73 ms | 2.09 ms | 1.31 |
| default_rng beta 1000000 | 27.20 ms | 20.88 ms | 1.30 |
| default_rng binomial n 10 1000 | 20.2 us | 37.4 us | 0.54 |
| default_rng binomial n 10 100000 | 1.98 ms | 3.73 ms | 0.53 |
| default_rng binomial n 10 1000000 | 19.72 ms | 37.24 ms | 0.53 |
| default_rng binomial n 1000 1000 | 25.4 us | 32.9 us | 0.77 |
| default_rng binomial n 1000 100000 | 2.50 ms | 3.29 ms | 0.76 |
| default_rng binomial n 1000 1000000 | 24.81 ms | 32.72 ms | 0.76 |
| default_rng chisquare 1000000 | 13.90 ms | 10.15 ms | 1.37 |
| default_rng choice weighted 100000 of 100 | 2.79 ms | 442.1 us | 6.32 |
| default_rng choice with replacement 100000 of 1000 | 162.6 us | 148.6 us | 1.09 |
| default_rng choice without replacement 1000 of 1000000 | 12.2 us | 7.1 us | 1.72 |
| default_rng exponential 1000 | 4.2 us | 2.1 us | 1.98 |
| default_rng exponential 100000 | 378.8 us | 202.1 us | 1.87 |
| default_rng exponential 1000000 | 3.82 ms | 2.02 ms | 1.89 |
| default_rng gamma 1000 | 14.6 us | 10.5 us | 1.40 |
| default_rng gamma 100000 | 1.42 ms | 1.11 ms | 1.28 |
| default_rng gamma 1000000 | 14.16 ms | 11.13 ms | 1.27 |
| default_rng geometric 1000000 | 7.62 ms | 5.61 ms | 1.36 |
| default_rng gumbel 1000000 | 9.37 ms | 7.51 ms | 1.25 |
| default_rng hypergeometric 1000000 | 47.10 ms | 43.57 ms | 1.08 |
| default_rng integers 1000 | 3.5 us | 1.5 us | 2.27 |
| default_rng integers 100000 | 161.6 us | 149.0 us | 1.08 |
| default_rng integers 1000000 | 1.60 ms | 1.49 ms | 1.07 |
| default_rng laplace 1000000 | 10.48 ms | 4.65 ms | 2.25 |
| default_rng logistic 1000000 | 5.53 ms | 4.58 ms | 1.21 |
| default_rng lognormal 1000 | 11.5 us | 8.3 us | 1.39 |
| default_rng lognormal 100000 | 1.11 ms | 831.3 us | 1.34 |
| default_rng lognormal 1000000 | 11.12 ms | 8.25 ms | 1.35 |
| default_rng negative_binomial 1000000 | 46.70 ms | 33.79 ms | 1.38 |
| default_rng normal 1000 | 8.6 us | 5.2 us | 1.64 |
| default_rng normal 100000 | 851.7 us | 517.5 us | 1.65 |
| default_rng normal 1000000 | 8.52 ms | 5.17 ms | 1.65 |
| default_rng pareto 1000000 | 11.34 ms | 9.58 ms | 1.18 |
| default_rng permutation 100000 | 799.3 us | 532.3 us | 1.50 |
| default_rng permutation 1000000 | 7.29 ms | 5.15 ms | 1.41 |
| default_rng poisson lam 100 1000 | 22.9 us | 22.6 us | 1.01 |
| default_rng poisson lam 100 100000 | 2.26 ms | 2.25 ms | 1.00 |
| default_rng poisson lam 100 1000000 | 22.60 ms | 22.43 ms | 1.01 |
| default_rng poisson lam 5 1000 | 31.3 us | 22.1 us | 1.41 |
| default_rng poisson lam 5 100000 | 3.10 ms | 2.18 ms | 1.42 |
| default_rng poisson lam 5 1000000 | 30.85 ms | 21.95 ms | 1.41 |
| default_rng random 1000 | 2.8 us | 1.1 us | 2.51 |
| default_rng random 100000 | 243.6 us | 105.6 us | 2.31 |
| default_rng random 1000000 | 2.42 ms | 1.06 ms | 2.28 |
| default_rng random float32 1000000 | 1.28 ms | 694.9 us | 1.84 |
| default_rng rayleigh 1000000 | 4.11 ms | 2.34 ms | 1.76 |
| default_rng shuffle 100000 | 729.1 us | 527.5 us | 1.38 |
| default_rng shuffle 1000000 | 7.11 ms | 5.11 ms | 1.39 |
| default_rng standard_cauchy 1000000 | 15.60 ms | 10.78 ms | 1.45 |
| default_rng standard_exponential 1000 | 3.7 us | 2.0 us | 1.82 |
| default_rng standard_exponential 100000 | 329.3 us | 196.8 us | 1.67 |
| default_rng standard_exponential 1000000 | 3.30 ms | 1.97 ms | 1.67 |
| default_rng standard_gamma 1000000 | 24.85 ms | 22.29 ms | 1.12 |
| default_rng standard_normal 1000 | 7.6 us | 5.2 us | 1.46 |
| default_rng standard_normal 100000 | 724.2 us | 515.0 us | 1.41 |
| default_rng standard_normal 1000000 | 7.27 ms | 5.15 ms | 1.41 |
| default_rng standard_normal float32 1000000 | 7.00 ms | 5.51 ms | 1.27 |
| default_rng standard_t 1000000 | 21.72 ms | 16.58 ms | 1.31 |
| default_rng uniform 1000 | 3.5 us | 1.2 us | 2.83 |
| default_rng uniform 100000 | 251.7 us | 115.9 us | 2.17 |
| default_rng uniform 1000000 | 2.51 ms | 1.16 ms | 2.17 |
| default_rng weibull 1000000 | 9.74 ms | 8.74 ms | 1.11 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 1000 | 894 ns | 193 ns | 4.63 |
| any 100000 | 8.0 us | 10.2 us | 0.79 |
| any 1000000 | 88.1 us | 100.7 us | 0.87 |
| argmax 1000 | 181 ns | 98 ns | 1.84 |
| argmax 100000 | 6.6 us | 4.6 us | 1.45 |
| argmax 1000000 | 66.5 us | 49.2 us | 1.35 |
| argmax axis1 1000x1000 | 73.1 us | 306.7 us | 0.24 |
| argmax axis1 256x256 | 5.5 us | 22.1 us | 0.25 |
| argmax int64 100000 | 5.0 us | 5.1 us | 1.00 |
| argmax int64 1000000 | 50.5 us | 51.3 us | 0.99 |
| argmin 1000 | 180 ns | 99 ns | 1.82 |
| argmin 100000 | 6.7 us | 4.8 us | 1.40 |
| argmin 1000000 | 67.2 us | 51.7 us | 1.30 |
| argmin axis0 1000x1000 | 516.3 us | 802.4 us | 0.64 |
| argmin axis0 256x256 | 68.5 us | 66.6 us | 1.03 |
| average 1000 | 1.7 us | 413 ns | 4.04 |
| average 100000 | 14.0 us | 49.5 us | 0.28 |
| average 1000000 | 111.9 us | 517.6 us | 0.22 |
| average weighted 1000000 | 414.5 us | 484.7 us | 0.86 |
| count_nonzero 1000 | 437 ns | 113 ns | 3.86 |
| count_nonzero 100000 | 26.8 us | 14.3 us | 1.88 |
| count_nonzero 1000000 | 302.5 us | 147.0 us | 2.06 |
| cumprod 1000 | 2.7 us | 982 ns | 2.73 |
| cumprod 100000 | 222.4 us | 97.3 us | 2.28 |
| cumprod 1000000 | 2.24 ms | 1.41 ms | 1.59 |
| cumsum 1000 | 2.7 us | 819 ns | 3.30 |
| cumsum 100000 | 215.1 us | 80.9 us | 2.66 |
| cumsum 1000000 | 2.17 ms | 2.29 ms | 0.95 |
| cumsum axis0 1000x1000 | 2.23 ms | 1.84 ms | 1.21 |
| cumsum axis0 256x256 | 518.7 us | 104.0 us | 4.99 |
| cumsum axis1 1000x1000 | 2.21 ms | 700.2 us | 3.16 |
| cumsum axis1 256x256 | 145.0 us | 42.8 us | 3.38 |
| cumsum f32 100000 | 219.0 us | 57.2 us | 3.83 |
| cumsum f32 1000000 | 2.15 ms | 560.0 us | 3.84 |
| cumsum int64 100000 | 21.7 us | 62.6 us | 0.35 |
| cumsum int64 1000000 | 205.9 us | 1.13 ms | 0.18 |
| diff 1000 | 1.1 us | 196 ns | 5.81 |
| diff 100000 | 13.0 us | 10.6 us | 1.22 |
| diff 1000000 | 125.9 us | 100.3 us | 1.26 |
| diff n=2 1000000 | 274.5 us | 210.4 us | 1.30 |
| max 1000 | 406 ns | 98 ns | 4.14 |
| max 100000 | 5.2 us | 4.6 us | 1.12 |
| max 1000000 | 49.6 us | 49.2 us | 1.01 |
| max axis0 1000x1000 | 99.4 us | 70.3 us | 1.41 |
| max axis0 256x256 | 9.7 us | 4.8 us | 2.02 |
| max axis1 1000x1000 | 100.8 us | 61.9 us | 1.63 |
| max axis1 256x256 | 15.2 us | 4.7 us | 3.21 |
| max f32 100000 | 2.7 us | 3.0 us | 0.90 |
| max f32 1000000 | 25.7 us | 36.5 us | 0.70 |
| max int64 100000 | 3.9 us | 5.1 us | 0.76 |
| max int64 1000000 | 50.9 us | 51.7 us | 0.98 |
| mean 1000 | 1.2 us | 96 ns | 12.56 |
| mean 100000 | 13.1 us | 6.4 us | 2.06 |
| mean 1000000 | 109.8 us | 65.7 us | 1.67 |
| mean axis0 1000x1000 | 78.1 us | 66.1 us | 1.18 |
| mean axis0 256x256 | 8.4 us | 4.7 us | 1.79 |
| mean axis1 1000x1000 | 117.2 us | 180.8 us | 0.65 |
| mean axis1 256x256 | 10.8 us | 9.3 us | 1.16 |
| median 1000 | 5.9 us | 3.1 us | 1.92 |
| median 100000 | 82.2 us | 88.8 us | 0.93 |
| median axis1 1000x1000 | 2.03 ms | 4.30 ms | 0.47 |
| median axis1 256x256 | 85.9 us | 349.7 us | 0.25 |
| min 1000 | 412 ns | 99 ns | 4.18 |
| min 100000 | 5.2 us | 4.6 us | 1.12 |
| min 1000000 | 49.2 us | 49.2 us | 1.00 |
| min axis0 1000x1000 | 100.0 us | 69.1 us | 1.45 |
| min axis0 256x256 | 9.7 us | 4.8 us | 2.02 |
| prod 1000 | 908 ns | 589 ns | 1.54 |
| prod 100000 | 55.6 us | 54.1 us | 1.03 |
| prod 1000000 | 560.1 us | 541.4 us | 1.03 |
| ptp 1000 | 1.3 us | 340 ns | 3.91 |
| ptp 100000 | 11.1 us | 9.5 us | 1.17 |
| ptp 1000000 | 100.3 us | 99.5 us | 1.01 |
| ptp axis0 1000x1000 | 201.2 us | 169.2 us | 1.19 |
| ptp axis0 256x256 | 19.1 us | 9.6 us | 1.98 |
| std 1000 | 4.3 us | 370 ns | 11.72 |
| std 100000 | 47.5 us | 34.1 us | 1.39 |
| std 1000000 | 418.3 us | 360.3 us | 1.16 |
| std axis0 1000x1000 | 456.0 us | 1.70 ms | 0.27 |
| std axis0 256x256 | 39.3 us | 110.6 us | 0.36 |
| std axis1 1000x1000 | 586.8 us | 649.7 us | 0.90 |
| std axis1 256x256 | 46.0 us | 44.2 us | 1.04 |
| sum 1000 | 456 ns | 92 ns | 4.97 |
| sum 100000 | 12.4 us | 6.5 us | 1.91 |
| sum 1000000 | 108.3 us | 70.9 us | 1.53 |
| sum axis0 1000x1000 | 76.9 us | 65.8 us | 1.17 |
| sum axis0 256x256 | 7.4 us | 4.6 us | 1.59 |
| sum axis1 1000x1000 | 115.7 us | 62.9 us | 1.84 |
| sum axis1 256x256 | 9.7 us | 3.9 us | 2.50 |
| sum c128 100000 | 14.7 us | 13.0 us | 1.13 |
| sum c128 1000000 | 139.2 us | 118.2 us | 1.18 |
| sum f32 100000 | 13.4 us | 5.9 us | 2.26 |
| sum f32 1000000 | 103.4 us | 58.7 us | 1.76 |
| sum int64 100000 | 9.7 us | 4.3 us | 2.27 |
| sum int64 1000000 | 92.3 us | 51.6 us | 1.79 |
| var 1000 | 4.1 us | 338 ns | 12.00 |
| var 100000 | 47.0 us | 34.5 us | 1.36 |
| var 1000000 | 417.6 us | 362.8 us | 1.15 |
| var axis0 1000x1000 | 471.8 us | 368.5 us | 1.28 |
| var axis0 256x256 | 38.9 us | 24.7 us | 1.58 |
| var axis1 1000x1000 | 597.4 us | 334.2 us | 1.79 |
| var axis1 256x256 | 45.9 us | 22.8 us | 2.01 |

## sets

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| intersect1d 100000 | 2.24 ms | 1.92 ms | 1.17 |
| isin 100000 in 1000 | 178.3 us | 2.35 ms | 0.08 |
| isin 1000000 in 1000 | 1.95 ms | 23.51 ms | 0.08 |
| isin floats 100000 in 1000 | 708.2 us | 74.7 us | 9.49 |
| isin invert 100000 in 1000 | 176.4 us | 2.35 ms | 0.07 |
| setdiff1d 100000 | 2.26 ms | 3.08 ms | 0.73 |
| setxor1d 100000 | 2.23 ms | 1.89 ms | 1.18 |
| union1d 100000 | 2.26 ms | 1.96 ms | 1.15 |
| unique 1000000 ints | 10.28 ms | 10.98 ms | 0.94 |
| unique_all 100000 ints | 1.29 ms | 866.4 us | 1.49 |
| unique_counts 100000 ints | 283.3 us | 866.9 us | 0.33 |
| unique_inverse 100000 ints | 492.4 us | 868.5 us | 0.57 |
| unique_values 100000 ints | 1.03 ms | 868.1 us | 1.18 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argpartition 1000000 | 1.17 ms | 4.04 ms | 0.29 |
| argsort 1000 | 5.4 us | 3.4 us | 1.59 |
| argsort 100000 | 426.0 us | 351.8 us | 1.21 |
| argsort 1000000 | 4.67 ms | 5.04 ms | 0.93 |
| argsort axis1 256x256 | 176.9 us | 427.8 us | 0.41 |
| argsort int64 100000 | 247.9 us | 760.3 us | 0.33 |
| argsort int64 1000000 | 1.82 ms | 9.51 ms | 0.19 |
| argsort presorted 1000000 | 1.18 ms | 787.8 us | 1.50 |
| argsort random 1000000 | 2.19 ms | 17.71 ms | 0.12 |
| lexsort 2 keys 100000 | 1.07 ms | 854.3 us | 1.25 |
| partition 100000 | 89.6 us | 75.3 us | 1.19 |
| partition 1000000 | 887.3 us | 218.1 us | 4.07 |
| searchsorted 1000 in 100000 | 12.2 us | 9.0 us | 1.35 |
| searchsorted 100000 in 1000000 | 1.34 ms | 1.05 ms | 1.28 |
| searchsorted right 100000 in 1000000 | 1.39 ms | 1.03 ms | 1.35 |
| sort 1000 | 2.0 us | 3.3 us | 0.61 |
| sort 100000 | 101.0 us | 76.2 us | 1.33 |
| sort 1000000 | 907.3 us | 225.2 us | 4.03 |
| sort axis0 1000x1000 | 2.59 ms | 4.56 ms | 0.57 |
| sort axis1 1000x1000 | 1.86 ms | 3.17 ms | 0.59 |
| sort f32 100000 | 75.6 us | 186.1 us | 0.41 |
| sort f32 1000000 | 684.7 us | 1.86 ms | 0.37 |
| sort int64 100000 | 233.2 us | 369.7 us | 0.63 |
| sort int64 1000000 | 782.0 us | 3.52 ms | 0.22 |
| sort presorted 1000000 | 804.7 us | 226.4 us | 3.55 |
| sort random 1000000 | 1.10 ms | 1.68 ms | 0.66 |
| sort reversed 1000000 | 916.6 us | 223.7 us | 4.10 |
| unique 100000 ints | 1.04 ms | 866.2 us | 1.20 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 100000 | 74.1 us | 63.2 us | 1.17 |
| bincount 1000000 | 735.7 us | 649.7 us | 1.13 |
| bincount weighted 1000000 | 797.8 us | 1.37 ms | 0.58 |
| corrcoef 100x10000 | 18.52 ms | 6.09 ms | 3.04 |
| corrcoef 10x10000 | 240.8 us | 94.7 us | 2.54 |
| corrcoef two vectors 100000 | 194.7 us | 136.6 us | 1.43 |
| cov 100x10000 | 18.52 ms | 6.03 ms | 3.07 |
| cov 10x10000 | 236.5 us | 99.1 us | 2.39 |
| cov two vectors 100000 | 189.2 us | 136.0 us | 1.39 |
| digitize 100000 into 100 bins | 457.9 us | 952.9 us | 0.48 |
| digitize 1000000 into 100 bins | 4.59 ms | 9.45 ms | 0.49 |
| histogram 1000 100 bins | 22.2 us | 2.6 us | 8.68 |
| histogram 100000 100 bins | 474.1 us | 244.5 us | 1.94 |
| histogram 1000000 100 bins | 4.52 ms | 2.49 ms | 1.81 |
| histogram 1000000 1000 bins | 4.58 ms | 2.47 ms | 1.85 |
| histogram weighted 1000000 100 bins | 4.67 ms | 9.14 ms | 0.51 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.38 ms | 0.95 |
| median 1000000 | 2.05 ms | 860.1 us | 2.38 |
| percentile 1000 | 16.8 us | 2.9 us | 5.80 |
| percentile 100000 | 337.3 us | 103.0 us | 3.27 |
| percentile 1000000 | 3.62 ms | 979.9 us | 3.70 |
| quantile 3 levels 1000000 | 5.82 ms | 1.06 ms | 5.50 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 1000 | 3.7 us | 3.2 us | 1.15 |
| strings.add 100000 | 353.8 us | 317.2 us | 1.12 |
| strings.capitalize 1000 | 104.5 us | 4.1 us | 25.28 |
| strings.capitalize 100000 | 10.53 ms | 402.8 us | 26.13 |
| strings.center 100000 | 481.3 us | 555.6 us | 0.87 |
| strings.count 100000 | 419.0 us | 374.2 us | 1.12 |
| strings.endswith 100000 | 162.6 us | 177.4 us | 0.92 |
| strings.equal 100000 | 138.7 us | 197.6 us | 0.70 |
| strings.find 1000 | 6.3 us | 5.3 us | 1.17 |
| strings.find 100000 | 545.2 us | 527.7 us | 1.03 |
| strings.greater_equal 100000 | 183.7 us | 234.9 us | 0.78 |
| strings.isalnum 100000 | 2.12 ms | 563.7 us | 3.75 |
| strings.isalpha 100000 | 499.2 us | 139.5 us | 3.58 |
| strings.isdigit 100000 | 234.8 us | 129.7 us | 1.81 |
| strings.islower 100000 | 961.6 us | 322.4 us | 2.98 |
| strings.isupper 100000 | 447.6 us | 274.5 us | 1.63 |
| strings.less 100000 | 183.8 us | 198.7 us | 0.93 |
| strings.ljust 100000 | 477.4 us | 398.8 us | 1.20 |
| strings.lower 1000 | 93.1 us | 3.7 us | 24.88 |
| strings.lower 100000 | 9.27 ms | 428.8 us | 21.62 |
| strings.lstrip 100000 | 244.0 us | 223.2 us | 1.09 |
| strings.multiply 100000 | 605.9 us | 488.2 us | 1.24 |
| strings.not_equal 100000 | 168.8 us | 198.0 us | 0.85 |
| strings.replace 1000 | 20.4 us | 12.7 us | 1.60 |
| strings.replace 100000 | 1.46 ms | 1.29 ms | 1.14 |
| strings.rfind 100000 | 605.2 us | 573.4 us | 1.06 |
| strings.rjust 100000 | 444.2 us | 413.9 us | 1.07 |
| strings.rstrip 100000 | 235.6 us | 199.9 us | 1.18 |
| strings.startswith 1000 | 2.6 us | 1.6 us | 1.63 |
| strings.startswith 100000 | 188.3 us | 156.9 us | 1.20 |
| strings.str_len 100000 | 53.0 us | 137.0 us | 0.39 |
| strings.strip 100000 | 288.9 us | 275.3 us | 1.05 |
| strings.swapcase 100000 | 11.70 ms | 401.4 us | 29.15 |
| strings.title 1000 | 107.6 us | 71.8 us | 1.50 |
| strings.title 100000 | 11.05 ms | 6.95 ms | 1.59 |
| strings.upper 1000 | 92.0 us | 3.9 us | 23.39 |
| strings.upper 100000 | 9.11 ms | 375.5 us | 24.26 |
| strings.zfill 100000 | 459.9 us | 799.3 us | 0.58 |

## windows

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bartlett 100000 | 122.2 us | 30.8 us | 3.97 |
| bartlett 1000000 | 1.28 ms | 307.9 us | 4.16 |
| blackman 100000 | 1.39 ms | 1.20 ms | 1.16 |
| blackman 1000000 | 14.17 ms | 12.01 ms | 1.18 |
| hamming 100000 | 696.4 us | 602.8 us | 1.16 |
| hamming 1000000 | 6.96 ms | 5.94 ms | 1.17 |
| hanning 100000 | 691.9 us | 597.3 us | 1.16 |
| hanning 1000000 | 6.95 ms | 5.95 ms | 1.17 |
| kaiser 100000 | 2.04 ms | 11.88 ms | 0.17 |
| kaiser 1000000 | 26.59 ms | 118.47 ms | 0.22 |
