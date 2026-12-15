# num-rs against NumPy

806 cases compared of 806. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.79**; num-rs is faster in 639 cases, slower in 167.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| bitwise | 16 | 1.17 | bitwise_and 1000000 (0.96) |
| broadcast | 9 | 1.87 | multiply scalar 1000000 (1.01) |
| creation | 12 | 1.67 | logspace 100000 (0.90) |
| datetime | 9 | 1.47 | is_busday (0.84) |
| elementwise | 165 | 1.22 | log2 100000 (0.30) |
| fft | 33 | 1.48 | fftshift 1000000 (0.87) |
| linalg | 69 | 2.46 | matmul matrix-vector 1000x1000 (0.73) |
| logic | 42 | 1.49 | isnan 100000 (0.71) |
| ma | 39 | 2.31 | concatenate 1000000 masked (0.82) |
| manipulation | 45 | 1.57 | take 100000 of 1000000 (0.76) |
| nanfuncs | 40 | 2.71 | nanmax axis1 1000x1000 (0.80) |
| numerics | 7 | 3.18 | interp 100000 in 1000 (0.93) |
| polynomial | 30 | 2.93 | polynomial.polyvander deg 10, 100000 (0.75) |
| random | 77 | 1.41 | default_rng binomial n 1000 100000 (0.76) |
| reductions | 102 | 1.93 | argmax axis1 256x256 (0.44) |
| sets | 13 | 4.33 | intersect1d 100000 (1.34) |
| sorting | 28 | 1.82 | sort 1000 (0.56) |
| statistics | 22 | 2.59 | histogram2d 100000 50x50 bins (0.97) |
| strings | 38 | 2.38 | strings.center 100000 (0.88) |
| windows | 10 | 2.52 | hanning 1000000 (1.15) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| log2 100000 | 41.4 us | 139.0 us | 0.30 |
| cbrt 100000 | 41.0 us | 129.1 us | 0.32 |
| log10 100000 | 48.5 us | 147.3 us | 0.33 |
| log1p 100000 | 45.6 us | 128.1 us | 0.36 |
| log 100000 | 45.3 us | 111.6 us | 0.41 |
| sinh 100000 | 53.5 us | 130.3 us | 0.41 |
| argmax axis1 256x256 | 5.3 us | 12.2 us | 0.44 |
| argmax axis1 1000x1000 | 71.2 us | 159.3 us | 0.45 |
| tan 100000 | 65.8 us | 145.3 us | 0.45 |
| arctan 100000 | 51.4 us | 107.7 us | 0.48 |
| tanh 100000 | 58.7 us | 122.2 us | 0.48 |
| log f32 1000000 | 179.8 us | 365.1 us | 0.49 |
| tan 1000 | 956 ns | 1.9 us | 0.50 |
| log10 1000 | 748 ns | 1.5 us | 0.50 |
| log2 1000 | 712 ns | 1.4 us | 0.50 |
| tanh 1000 | 853 ns | 1.6 us | 0.52 |
| cbrt 1000 | 690 ns | 1.3 us | 0.52 |
| expm1 100000 | 56.0 us | 103.6 us | 0.54 |
| sort 1000 | 2.0 us | 3.5 us | 0.56 |
| log1p 1000 | 738 ns | 1.3 us | 0.56 |
| exp2 1000000 | 395.5 us | 677.9 us | 0.58 |
| exp2 100000 | 39.8 us | 67.0 us | 0.59 |
| fmod 1000000 | 1.14 ms | 1.90 ms | 0.60 |
| log f32 100000 | 18.3 us | 29.5 us | 0.62 |
| median axis1 256x256 | 83.9 us | 134.3 us | 0.62 |
| sinh 1000 | 837 ns | 1.3 us | 0.63 |
| cbrt 1000000 | 437.1 us | 685.6 us | 0.64 |
| log 1000 | 726 ns | 1.1 us | 0.64 |
| mean axis1 1000x1000 | 115.0 us | 178.2 us | 0.65 |
| power 1000 | 2.0 us | 3.0 us | 0.66 |
| arctan2 1000 | 1.4 us | 2.1 us | 0.67 |
| cumsum int64 1000000 | 206.9 us | 307.8 us | 0.67 |
| isnan 1000000 | 67.4 us | 97.9 us | 0.69 |
| log 1000000 | 488.2 us | 707.5 us | 0.69 |
| sin f32 1000000 | 281.8 us | 403.1 us | 0.70 |
| arctan 1000 | 793 ns | 1.1 us | 0.70 |
| isnan 100000 | 6.7 us | 9.5 us | 0.71 |
| max f32 1000000 | 27.4 us | 38.8 us | 0.71 |
| max f32 100000 | 2.6 us | 3.7 us | 0.71 |
| cumsum int64 100000 | 21.1 us | 29.1 us | 0.72 |
| matmul matrix-vector 1000x1000 | 353.3 us | 486.6 us | 0.73 |
| argsort axis1 256x256 | 173.0 us | 237.7 us | 0.73 |
| min 100000 | 5.2 us | 7.1 us | 0.73 |
| sort random 1000000 | 1.10 ms | 1.51 ms | 0.73 |
| max 100000 | 5.1 us | 7.0 us | 0.73 |
| min 1000000 | 53.5 us | 72.5 us | 0.74 |
| max 1000000 | 52.8 us | 70.9 us | 0.74 |
| ptp 1000000 | 104.2 us | 139.1 us | 0.75 |
| polynomial.polyvander deg 10, 100000 | 300.6 us | 399.7 us | 0.75 |
| default_rng binomial n 1000 100000 | 2.48 ms | 3.28 ms | 0.76 |
| take 100000 of 1000000 | 65.5 us | 86.5 us | 0.76 |
| true_divide int64 100000 | 56.5 us | 74.2 us | 0.76 |
| default_rng binomial n 1000 1000 | 25.2 us | 32.9 us | 0.77 |
| default_rng binomial n 1000 1000000 | 24.81 ms | 32.36 ms | 0.77 |
| multiply c128 100000 | 23.7 us | 30.9 us | 0.77 |
| trace 1000x1000 | 1.1 us | 1.5 us | 0.77 |
| log2 1000000 | 474.9 us | 618.3 us | 0.77 |
| true_divide int64 1000000 | 580.7 us | 754.3 us | 0.77 |
| ptp 100000 | 10.9 us | 14.1 us | 0.78 |
| maximum f32 1000000 | 72.4 us | 92.5 us | 0.78 |
| exp 1000000 | 421.3 us | 526.5 us | 0.80 |
| minimum 1000000 | 147.0 us | 183.1 us | 0.80 |
| nanmax axis1 1000x1000 | 144.5 us | 180.0 us | 0.80 |
| exp 100000 | 42.0 us | 52.2 us | 0.81 |
| isfinite 1000000 | 76.9 us | 95.4 us | 0.81 |
| divide f32 1000000 | 75.0 us | 92.7 us | 0.81 |
| any 100000 | 8.2 us | 10.1 us | 0.81 |
| tan 1000000 | 654.6 us | 799.3 us | 0.82 |
| isfinite 100000 | 7.8 us | 9.5 us | 0.82 |
| concatenate 1000000 masked | 235.8 us | 286.7 us | 0.82 |
| all 1000000 | 85.4 us | 103.7 us | 0.82 |
| diff n=2 1000000 | 209.1 us | 253.8 us | 0.82 |
| concatenate 2x1000000 | 189.3 us | 229.8 us | 0.82 |
| add int64 1000000 | 96.7 us | 117.2 us | 0.83 |
| all 100000 | 8.6 us | 10.4 us | 0.83 |
| arctan2 100000 | 109.7 us | 132.4 us | 0.83 |
| append 2x1000000 | 191.3 us | 230.7 us | 0.83 |
| log1p 1000000 | 501.3 us | 603.8 us | 0.83 |
| log10 1000000 | 535.0 us | 643.5 us | 0.83 |
| fmod 1000 | 1.4 us | 1.7 us | 0.83 |
| expm1 1000 | 884 ns | 1.1 us | 0.84 |
| is_busday | 63.9 us | 76.4 us | 0.84 |
| sort f32 100000 | 76.2 us | 90.8 us | 0.84 |
| floor_divide int64 1000000 | 1.30 ms | 1.55 ms | 0.84 |
| add scalar 1000000 | 99.0 us | 117.8 us | 0.84 |
| any 1000000 | 85.5 us | 101.6 us | 0.84 |
| roots deg 100 | 1.73 ms | 2.06 ms | 0.84 |
| subtract 1000000 | 150.6 us | 178.4 us | 0.84 |
| average weighted 1000000 | 385.3 us | 454.8 us | 0.85 |
| negative 1000000 | 100.5 us | 118.2 us | 0.85 |
| less_equal 1000000 | 102.7 us | 120.5 us | 0.85 |
| equal 1000000 | 103.5 us | 120.9 us | 0.86 |
| multiply c128 1000000 | 304.8 us | 355.4 us | 0.86 |
| floor_divide int64 100000 | 129.7 us | 151.2 us | 0.86 |
| not_equal 1000000 | 104.2 us | 121.1 us | 0.86 |
| tanh 1000000 | 593.8 us | 688.6 us | 0.86 |
| max int64 100000 | 4.3 us | 5.0 us | 0.86 |
| add c128 1000000 | 264.6 us | 304.1 us | 0.87 |
| fftshift 1000000 | 99.2 us | 113.7 us | 0.87 |
| rfft2 256x256 | 122.8 us | 140.6 us | 0.87 |
| einsum ij,j->i 1000x1000 | 190.0 us | 217.4 us | 0.87 |
| fmod 100000 | 150.5 us | 171.4 us | 0.88 |
| sinh 1000000 | 529.9 us | 602.8 us | 0.88 |
| strings.center 100000 | 477.5 us | 541.6 us | 0.88 |
| arctan 1000000 | 522.2 us | 589.4 us | 0.89 |
| roll 1000000 | 99.8 us | 112.3 us | 0.89 |
| rfft 65536 | 200.7 us | 225.6 us | 0.89 |
| logspace 100000 | 303.7 us | 338.3 us | 0.90 |
| conjugate c128 1000000 | 267.0 us | 296.8 us | 0.90 |
| nanstd 1000000 | 1.60 ms | 1.77 ms | 0.90 |
| tile 256x256 x (2,2) | 36.3 us | 40.1 us | 0.91 |
| strings.endswith 100000 | 162.8 us | 179.4 us | 0.91 |
| einsum i,i-> 1000000 | 188.5 us | 207.6 us | 0.91 |
| repeat axis0 256x256 x 3 | 15.2 us | 16.8 us | 0.91 |
| minimum 100000 | 15.2 us | 16.6 us | 0.91 |
| rfft 100000 | 390.1 us | 427.3 us | 0.91 |
| repeat 100000 x 5 | 110.9 us | 121.1 us | 0.92 |
| sin f32 100000 | 28.2 us | 30.8 us | 0.92 |
| argmin 1000000 | 63.5 us | 69.4 us | 0.92 |
| argmax 1000000 | 64.5 us | 70.4 us | 0.92 |
| RandomState poisson 1000000 | 35.85 ms | 39.08 ms | 0.92 |
| geomspace 100000 | 318.1 us | 345.8 us | 0.92 |
| greater 1000000 | 121.0 us | 130.7 us | 0.93 |
| interp 100000 in 1000 | 836.8 us | 901.7 us | 0.93 |
| diff 1000000 | 111.3 us | 119.5 us | 0.93 |
| argmax 100000 | 6.5 us | 6.9 us | 0.93 |
| maximum 100000 | 15.5 us | 16.6 us | 0.93 |
| mean axis1 256x256 | 10.7 us | 11.4 us | 0.93 |
| square 1000000 | 107.0 us | 114.5 us | 0.93 |
| equal 100000 | 11.2 us | 12.0 us | 0.94 |
| expm1 1000000 | 562.3 us | 599.8 us | 0.94 |
| square int64 1000000 | 111.3 us | 118.3 us | 0.94 |
| not_equal 100000 | 11.2 us | 11.9 us | 0.95 |
| conjugate c128 100000 | 22.6 us | 23.9 us | 0.95 |
| isinf 1000000 | 83.6 us | 88.1 us | 0.95 |
| less_equal 100000 | 11.3 us | 11.9 us | 0.95 |
| argmin 100000 | 6.6 us | 6.9 us | 0.95 |
| rfft 1048576 | 4.41 ms | 4.62 ms | 0.95 |
| rfftn 64x64x64 | 673.4 us | 704.6 us | 0.96 |
| nanvar 1000000 | 1.60 ms | 1.67 ms | 0.96 |
| add c128 100000 | 22.8 us | 23.7 us | 0.96 |
| prod 1000000 | 533.5 us | 554.4 us | 0.96 |
| median 100000 | 84.2 us | 87.5 us | 0.96 |
| bitwise_and 1000000 | 145.3 us | 150.7 us | 0.96 |
| roll axis1 1000x1000 | 112.9 us | 117.1 us | 0.96 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.36 ms | 0.97 |
| greater 100000 | 11.3 us | 11.7 us | 0.97 |
| polynomial.polyfit deg 5, 10000 | 352.6 us | 362.5 us | 0.97 |
| logical_xor 1000000 | 21.2 us | 21.8 us | 0.97 |
| add f32 1000000 | 58.3 us | 59.8 us | 0.97 |
| rfft2 1024x1024 | 2.58 ms | 2.64 ms | 0.98 |
| flipud copy 1000x1000 | 106.1 us | 108.7 us | 0.98 |
| isinf 100000 | 8.5 us | 8.7 us | 0.98 |
| diag 1000 from vector | 53.7 us | 54.6 us | 0.98 |
| fft axis1 256x256 | 118.6 us | 120.2 us | 0.99 |
| chebfit deg 5, 10000 | 358.3 us | 361.8 us | 0.99 |
| maximum int64 1000000 | 144.6 us | 145.8 us | 0.99 |
| multiply f32 1000000 | 59.7 us | 60.1 us | 0.99 |
| default_rng poisson lam 100 100000 | 2.24 ms | 2.26 ms | 0.99 |
| copy 100000 | 10.1 us | 10.1 us | 0.99 |
| transpose copy 64x64 | 1.1 us | 1.1 us | 0.99 |
| divide 1000000 | 188.5 us | 189.4 us | 1.00 |
| power 100000 | 158.6 us | 159.0 us | 1.00 |
| norm matrix 1-norm 1000x1000 | 186.0 us | 186.3 us | 1.00 |
| stack 2x100000 | 21.1 us | 21.2 us | 1.00 |
| stack 2x1000000 | 191.0 us | 191.3 us | 1.00 |
| nanargmin 1000000 | 504.9 us | 505.2 us | 1.00 |

## bitwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bitwise_and 100000 | 17.3 us | 16.3 us | 1.06 |
| bitwise_and 1000000 | 145.3 us | 150.7 us | 0.96 |
| bitwise_and bool 1000000 | 21.8 us | 21.6 us | 1.01 |
| bitwise_count 100000 | 27.1 us | 16.8 us | 1.61 |
| bitwise_count 1000000 | 269.5 us | 167.2 us | 1.61 |
| bitwise_or 100000 | 16.8 us | 16.2 us | 1.04 |
| bitwise_or 1000000 | 149.0 us | 144.2 us | 1.03 |
| bitwise_xor 100000 | 16.9 us | 16.3 us | 1.04 |
| bitwise_xor 1000000 | 146.6 us | 144.4 us | 1.02 |
| invert 100000 | 10.9 us | 9.9 us | 1.10 |
| invert 1000000 | 97.1 us | 94.5 us | 1.03 |
| left_shift by 3 100000 | 11.0 us | 10.3 us | 1.07 |
| left_shift by 3 1000000 | 99.7 us | 96.4 us | 1.03 |
| packbits 1000000 | 717.1 us | 279.6 us | 2.56 |
| right_shift by 3 100000 | 11.4 us | 10.3 us | 1.11 |
| right_shift by 3 1000000 | 110.2 us | 97.2 us | 1.13 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 210.6 us | 118.3 us | 1.78 |
| add (1000,1000)+(1000,1) | 263.1 us | 98.7 us | 2.67 |
| add (256,256)+(256,) | 12.6 us | 7.1 us | 1.77 |
| divide (1000,1000)/(1000,) | 239.1 us | 187.3 us | 1.28 |
| maximum (1000,1000),(1000,) | 192.8 us | 121.9 us | 1.58 |
| multiply (1000,1)*(1,1000) | 315.3 us | 61.9 us | 5.09 |
| multiply scalar 1000000 | 97.9 us | 96.6 us | 1.01 |
| subtract (1000,1000)-(1000,) | 200.5 us | 118.8 us | 1.69 |
| where (1000,1000) vs scalar | 390.9 us | 205.0 us | 1.91 |

## creation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| arange 1000000 | 182.4 us | 117.9 us | 1.55 |
| diag 1000 from vector | 53.7 us | 54.6 us | 0.98 |
| eye 1000 | 54.4 us | 54.3 us | 1.00 |
| full 1000000 | 91.8 us | 53.8 us | 1.71 |
| geomspace 100000 | 318.1 us | 345.8 us | 0.92 |
| identity 1000 | 54.6 us | 54.0 us | 1.01 |
| linspace 1000000 | 303.8 us | 118.3 us | 2.57 |
| logspace 100000 | 303.7 us | 338.3 us | 0.90 |
| meshgrid 1000x1000 | 175.9 us | 107.7 us | 1.63 |
| ones 1000000 | 92.8 us | 53.8 us | 1.72 |
| tri 1000 | 414.3 us | 57.6 us | 7.19 |
| vander 100000 x 5 | 1.75 ms | 411.2 us | 4.26 |

## datetime

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| datetime64 + timedelta64 | 30.7 us | 23.8 us | 1.29 |
| datetime64 - datetime64 | 28.9 us | 27.3 us | 1.06 |
| datetime64 - timedelta64 | 30.7 us | 23.7 us | 1.30 |
| datetime64 astype M | 309.6 us | 75.2 us | 4.12 |
| datetime64 less | 30.2 us | 24.2 us | 1.25 |
| is_busday | 63.9 us | 76.4 us | 0.84 |
| timedelta64 abs | 20.4 us | 6.4 us | 3.19 |
| timedelta64 add | 29.1 us | 27.5 us | 1.06 |
| timedelta64 floor_divide | 49.4 us | 38.7 us | 1.28 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 333 ns | 83 ns | 4.01 |
| absolute 100000 | 11.0 us | 10.0 us | 1.11 |
| absolute 1000000 | 123.3 us | 101.8 us | 1.21 |
| absolute f32 100000 | 4.2 us | 3.1 us | 1.35 |
| absolute f32 1000000 | 61.1 us | 59.4 us | 1.03 |
| add 1000 | 326 ns | 114 ns | 2.85 |
| add 100000 | 11.0 us | 10.5 us | 1.05 |
| add 1000000 | 122.6 us | 99.3 us | 1.23 |
| add astype f32 1000000 | 91.8 us | 76.2 us | 1.21 |
| add c128 100000 | 22.8 us | 23.7 us | 0.96 |
| add c128 1000000 | 264.6 us | 304.1 us | 0.87 |
| add f32 100000 | 5.6 us | 4.6 us | 1.22 |
| add f32 1000000 | 58.3 us | 59.8 us | 0.97 |
| add int64 100000 | 11.2 us | 10.7 us | 1.05 |
| add int64 1000000 | 96.7 us | 117.2 us | 0.83 |
| add scalar 1000 | 452 ns | 113 ns | 4.01 |
| add scalar 100000 | 10.5 us | 10.3 us | 1.01 |
| add scalar 1000000 | 99.0 us | 117.8 us | 0.84 |
| angle c128 100000 | 270.2 us | 163.3 us | 1.65 |
| angle c128 1000000 | 2.69 ms | 749.6 us | 3.59 |
| arctan 1000 | 793 ns | 1.1 us | 0.70 |
| arctan 100000 | 51.4 us | 107.7 us | 0.48 |
| arctan 1000000 | 522.2 us | 589.4 us | 0.89 |
| arctan2 1000 | 1.4 us | 2.1 us | 0.67 |
| arctan2 100000 | 109.7 us | 132.4 us | 0.83 |
| arctan2 1000000 | 1.13 ms | 752.0 us | 1.50 |
| astype f64 from int64 100000 | 19.2 us | 12.0 us | 1.60 |
| astype f64 from int64 1000000 | 191.1 us | 123.3 us | 1.55 |
| astype int64 from f64 100000 | 19.5 us | 16.6 us | 1.17 |
| astype int64 from f64 1000000 | 192.4 us | 180.8 us | 1.06 |
| cbrt 1000 | 690 ns | 1.3 us | 0.52 |
| cbrt 100000 | 41.0 us | 129.1 us | 0.32 |
| cbrt 1000000 | 437.1 us | 685.6 us | 0.64 |
| ceil 1000 | 346 ns | 71 ns | 4.88 |
| ceil 100000 | 11.0 us | 10.2 us | 1.07 |
| ceil 1000000 | 108.6 us | 100.1 us | 1.08 |
| clip 1000 | 1.4 us | 83 ns | 16.82 |
| clip 100000 | 20.3 us | 10.1 us | 2.00 |
| clip 1000000 | 199.2 us | 97.8 us | 2.04 |
| clip int64 1000 | 2.3 us | 99 ns | 23.27 |
| clip int64 100000 | 40.6 us | 10.5 us | 3.85 |
| conjugate c128 100000 | 22.6 us | 23.9 us | 0.95 |
| conjugate c128 1000000 | 267.0 us | 296.8 us | 0.90 |
| copy 100000 | 10.1 us | 10.1 us | 0.99 |
| copy 1000000 | 94.7 us | 94.5 us | 1.00 |
| copysign 1000 | 583 ns | 105 ns | 5.56 |
| copysign 100000 | 28.7 us | 16.6 us | 1.73 |
| copysign 1000000 | 286.9 us | 182.9 us | 1.57 |
| cos 1000 | 6.7 us | 1.4 us | 4.66 |
| cos 100000 | 663.6 us | 143.0 us | 4.64 |
| cos 1000000 | 6.42 ms | 813.9 us | 7.89 |
| divide 1000 | 427 ns | 226 ns | 1.89 |
| divide 100000 | 20.0 us | 19.5 us | 1.03 |
| divide 1000000 | 188.5 us | 189.4 us | 1.00 |
| divide f32 100000 | 7.7 us | 7.2 us | 1.07 |
| divide f32 1000000 | 75.0 us | 92.7 us | 0.81 |
| exp 1000 | 704 ns | 540 ns | 1.31 |
| exp 100000 | 42.0 us | 52.2 us | 0.81 |
| exp 1000000 | 421.3 us | 526.5 us | 0.80 |
| exp f32 100000 | 24.4 us | 21.5 us | 1.13 |
| exp f32 1000000 | 248.6 us | 228.8 us | 1.09 |
| exp2 1000 | 698 ns | 696 ns | 1.00 |
| exp2 100000 | 39.8 us | 67.0 us | 0.59 |
| exp2 1000000 | 395.5 us | 677.9 us | 0.58 |
| expm1 1000 | 884 ns | 1.1 us | 0.84 |
| expm1 100000 | 56.0 us | 103.6 us | 0.54 |
| expm1 1000000 | 562.3 us | 599.8 us | 0.94 |
| floor 1000 | 334 ns | 70 ns | 4.75 |
| floor 100000 | 11.1 us | 10.2 us | 1.08 |
| floor 1000000 | 110.1 us | 100.3 us | 1.10 |
| floor_divide 1000 | 4.8 us | 2.9 us | 1.64 |
| floor_divide 100000 | 454.3 us | 340.2 us | 1.34 |
| floor_divide 1000000 | 4.52 ms | 2.87 ms | 1.57 |
| floor_divide int64 100000 | 129.7 us | 151.2 us | 0.86 |
| floor_divide int64 1000000 | 1.30 ms | 1.55 ms | 0.84 |
| fmod 1000 | 1.4 us | 1.7 us | 0.83 |
| fmod 100000 | 150.5 us | 171.4 us | 0.88 |
| fmod 1000000 | 1.14 ms | 1.90 ms | 0.60 |
| hypot 1000 | 2.8 us | 2.5 us | 1.13 |
| hypot 100000 | 266.3 us | 246.7 us | 1.08 |
| hypot 1000000 | 2.60 ms | 2.50 ms | 1.04 |
| isnan 1000000 | 67.4 us | 97.9 us | 0.69 |
| log 1000 | 726 ns | 1.1 us | 0.64 |
| log 100000 | 45.3 us | 111.6 us | 0.41 |
| log 1000000 | 488.2 us | 707.5 us | 0.69 |
| log f32 100000 | 18.3 us | 29.5 us | 0.62 |
| log f32 1000000 | 179.8 us | 365.1 us | 0.49 |
| log10 1000 | 748 ns | 1.5 us | 0.50 |
| log10 100000 | 48.5 us | 147.3 us | 0.33 |
| log10 1000000 | 535.0 us | 643.5 us | 0.83 |
| log1p 1000 | 738 ns | 1.3 us | 0.56 |
| log1p 100000 | 45.6 us | 128.1 us | 0.36 |
| log1p 1000000 | 501.3 us | 603.8 us | 0.83 |
| log2 1000 | 712 ns | 1.4 us | 0.50 |
| log2 100000 | 41.4 us | 139.0 us | 0.30 |
| log2 1000000 | 474.9 us | 618.3 us | 0.77 |
| maximum 1000 | 340 ns | 117 ns | 2.91 |
| maximum 100000 | 15.5 us | 16.6 us | 0.93 |
| maximum 1000000 | 160.2 us | 151.8 us | 1.06 |
| maximum f32 100000 | 7.8 us | 7.1 us | 1.11 |
| maximum f32 1000000 | 72.4 us | 92.5 us | 0.78 |
| maximum int64 100000 | 17.0 us | 16.8 us | 1.01 |
| maximum int64 1000000 | 144.6 us | 145.8 us | 0.99 |
| minimum 1000 | 338 ns | 107 ns | 3.16 |
| minimum 100000 | 15.2 us | 16.6 us | 0.91 |
| minimum 1000000 | 147.0 us | 183.1 us | 0.80 |
| mod 1000 | 4.3 us | 2.6 us | 1.63 |
| mod 100000 | 405.5 us | 258.0 us | 1.57 |
| mod 1000000 | 4.02 ms | 2.60 ms | 1.55 |
| multiply 1000 | 344 ns | 115 ns | 2.99 |
| multiply 100000 | 10.9 us | 10.7 us | 1.03 |
| multiply 1000000 | 122.9 us | 99.6 us | 1.23 |
| multiply c128 100000 | 23.7 us | 30.9 us | 0.77 |
| multiply c128 1000000 | 304.8 us | 355.4 us | 0.86 |
| multiply f32 100000 | 5.7 us | 4.6 us | 1.26 |
| multiply f32 1000000 | 59.7 us | 60.1 us | 0.99 |
| multiply int64 100000 | 14.6 us | 11.7 us | 1.25 |
| multiply int64 1000000 | 142.3 us | 121.0 us | 1.18 |
| negative 1000 | 301 ns | 70 ns | 4.32 |
| negative 100000 | 10.3 us | 10.1 us | 1.02 |
| negative 1000000 | 100.5 us | 118.2 us | 0.85 |
| power 1000 | 2.0 us | 3.0 us | 0.66 |
| power 100000 | 158.6 us | 159.0 us | 1.00 |
| power 1000000 | 1.59 ms | 904.5 us | 1.76 |
| power arrays 1000000 | 985.7 us | 942.6 us | 1.05 |
| reciprocal 1000 | 631 ns | 211 ns | 2.99 |
| reciprocal 100000 | 37.3 us | 18.9 us | 1.98 |
| reciprocal 1000000 | 375.0 us | 185.6 us | 2.02 |
| remainder int64 100000 | 127.6 us | 111.9 us | 1.14 |
| remainder int64 1000000 | 1.29 ms | 1.14 ms | 1.12 |
| rint 1000 | 326 ns | 80 ns | 4.09 |
| rint 100000 | 11.0 us | 10.3 us | 1.06 |
| rint 1000000 | 108.0 us | 99.9 us | 1.08 |
| sign 1000 | 597 ns | 109 ns | 5.46 |
| sign 100000 | 30.7 us | 10.8 us | 2.85 |
| sign 1000000 | 304.4 us | 124.2 us | 2.45 |
| sin 1000 | 6.5 us | 1.5 us | 4.36 |
| sin 100000 | 630.3 us | 146.9 us | 4.29 |
| sin 1000000 | 6.29 ms | 721.7 us | 8.71 |
| sin f32 100000 | 28.2 us | 30.8 us | 0.92 |
| sin f32 1000000 | 281.8 us | 403.1 us | 0.70 |
| sinh 1000 | 837 ns | 1.3 us | 0.63 |
| sinh 100000 | 53.5 us | 130.3 us | 0.41 |
| sinh 1000000 | 529.9 us | 602.8 us | 0.88 |
| sqrt 1000 | 915 ns | 371 ns | 2.47 |
| sqrt 100000 | 68.0 us | 34.5 us | 1.97 |
| sqrt 1000000 | 673.8 us | 342.0 us | 1.97 |
| sqrt f32 100000 | 20.4 us | 10.5 us | 1.95 |
| sqrt f32 1000000 | 204.3 us | 103.8 us | 1.97 |
| square 1000 | 340 ns | 71 ns | 4.78 |
| square 100000 | 11.0 us | 10.2 us | 1.08 |
| square 1000000 | 107.0 us | 114.5 us | 0.93 |
| square int64 100000 | 11.3 us | 10.6 us | 1.08 |
| square int64 1000000 | 111.3 us | 118.3 us | 0.94 |
| subtract 1000 | 343 ns | 106 ns | 3.24 |
| subtract 100000 | 16.7 us | 16.7 us | 1.00 |
| subtract 1000000 | 150.6 us | 178.4 us | 0.84 |
| tan 1000 | 956 ns | 1.9 us | 0.50 |
| tan 100000 | 65.8 us | 145.3 us | 0.45 |
| tan 1000000 | 654.6 us | 799.3 us | 0.82 |
| tanh 1000 | 853 ns | 1.6 us | 0.52 |
| tanh 100000 | 58.7 us | 122.2 us | 0.48 |
| tanh 1000000 | 593.8 us | 688.6 us | 0.86 |
| true_divide int64 100000 | 56.5 us | 74.2 us | 0.76 |
| true_divide int64 1000000 | 580.7 us | 754.3 us | 0.77 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.4 us | 3.8 us | 1.71 |
| fft 100000 | 661.0 us | 471.7 us | 1.40 |
| fft 1024 | 6.4 us | 3.7 us | 1.73 |
| fft 1048576 | 12.72 ms | 7.54 ms | 1.69 |
| fft 65536 | 383.6 us | 262.0 us | 1.46 |
| fft axis0 256x256 | 349.4 us | 135.3 us | 2.58 |
| fft axis1 256x256 | 118.6 us | 120.2 us | 0.99 |
| fft c128 1024 | 6.0 us | 3.6 us | 1.68 |
| fft c128 1048576 | 10.66 ms | 9.72 ms | 1.10 |
| fft c128 65536 | 379.1 us | 342.5 us | 1.11 |
| fft prime 10007 | 320.0 us | 277.9 us | 1.15 |
| fft2 1000x1000 | 5.80 ms | 3.45 ms | 1.68 |
| fft2 256x256 | 511.0 us | 163.4 us | 3.13 |
| fft2 64x64 | 19.3 us | 10.1 us | 1.91 |
| fftfreq 1000000 | 598.1 us | 150.3 us | 3.98 |
| fftn 32x32x32 | 247.3 us | 135.1 us | 1.83 |
| fftn 64x64x64 | 4.83 ms | 1.18 ms | 4.09 |
| fftshift 1000000 | 99.2 us | 113.7 us | 0.87 |
| fftshift 1000x1000 | 123.4 us | 113.9 us | 1.08 |
| ifft 1024 | 7.4 us | 3.9 us | 1.91 |
| ifft 65536 | 448.2 us | 362.7 us | 1.24 |
| ifft c128 1048576 | 11.29 ms | 9.87 ms | 1.14 |
| ifft2 256x256 | 482.3 us | 225.4 us | 2.14 |
| irfft 1048576 | 4.89 ms | 4.55 ms | 1.07 |
| irfft 65536 | 227.2 us | 225.7 us | 1.01 |
| rfft 100000 | 390.1 us | 427.3 us | 0.91 |
| rfft 1024 | 4.4 us | 3.1 us | 1.41 |
| rfft 1048576 | 4.41 ms | 4.62 ms | 0.95 |
| rfft 65536 | 200.7 us | 225.6 us | 0.89 |
| rfft2 1024x1024 | 2.58 ms | 2.64 ms | 0.98 |
| rfft2 256x256 | 122.8 us | 140.6 us | 0.87 |
| rfftfreq 1000000 | 235.6 us | 51.8 us | 4.55 |
| rfftn 64x64x64 | 673.4 us | 704.6 us | 0.96 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 947.3 us | 680.9 us | 1.39 |
| cholesky 512 | 8.34 ms | 3.85 ms | 2.17 |
| cholesky 64 | 17.8 us | 11.8 us | 1.50 |
| det 256 | 1.34 ms | 541.5 us | 2.48 |
| det 512 | 10.64 ms | 3.23 ms | 3.29 |
| det 64 | 26.3 us | 19.1 us | 1.38 |
| dot 256 | 3.46 ms | 337.8 us | 10.24 |
| dot vectors 1000000 | 364.1 us | 187.3 us | 1.94 |
| eig 128 | 2.03 ms | 1.66 ms | 1.22 |
| eig 256 | 14.61 ms | 7.62 ms | 1.92 |
| eig 64 | 305.1 us | 248.8 us | 1.23 |
| eigh 128 | 1.10 ms | 697.1 us | 1.57 |
| eigh 256 | 7.74 ms | 4.37 ms | 1.77 |
| eigh 512 | 61.64 ms | 30.02 ms | 2.05 |
| eigh 64 | 156.0 us | 134.2 us | 1.16 |
| eigvals 128 | 978.2 us | 754.5 us | 1.30 |
| eigvalsh 256 | 2.74 ms | 2.20 ms | 1.25 |
| einsum i,i-> 1000000 | 188.5 us | 207.6 us | 0.91 |
| einsum i,j->ij 1000 | 238.8 us | 60.8 us | 3.92 |
| einsum ij,j->i 1000x1000 | 190.0 us | 217.4 us | 0.87 |
| einsum ij,jk->ik 128 | 311.8 us | 141.1 us | 2.21 |
| einsum ij,jk->ik 256 | 2.39 ms | 374.9 us | 6.39 |
| einsum ij->j 1000x1000 | 186.7 us | 65.4 us | 2.86 |
| einsum trace ii 1000 | 1.3 us | 684 ns | 1.91 |
| inner vectors 1000000 | 361.8 us | 195.8 us | 1.85 |
| inv 128 | 709.4 us | 339.7 us | 2.09 |
| inv 256 | 5.18 ms | 1.90 ms | 2.73 |
| inv 512 | 40.84 ms | 12.06 ms | 3.39 |
| inv 64 | 92.7 us | 48.6 us | 1.91 |
| kron 32x32 | 448.0 us | 62.0 us | 7.23 |
| lstsq 1000x100 | 3.84 ms | 1.88 ms | 2.04 |
| lstsq 200x50 | 257.7 us | 245.3 us | 1.05 |
| matmul 1024 | 211.97 ms | 13.12 ms | 16.16 |
| matmul 128 | 391.4 us | 132.7 us | 2.95 |
| matmul 256 | 3.42 ms | 341.2 us | 10.04 |
| matmul 512 | 26.89 ms | 1.59 ms | 16.89 |
| matmul 64 | 50.0 us | 14.7 us | 3.41 |
| matmul f32 256 | 3.41 ms | 227.9 us | 14.94 |
| matmul matrix-vector 1000x1000 | 353.3 us | 486.6 us | 0.73 |
| matrix_power 256 ^5 | 10.56 ms | 1.04 ms | 10.19 |
| matrix_power 64 ^8 | 151.2 us | 38.8 us | 3.90 |
| matrix_rank 128 | 707.5 us | 437.7 us | 1.62 |
| norm 1000 | 1.0 us | 172 ns | 5.94 |
| norm 100000 | 36.6 us | 15.0 us | 2.44 |
| norm 1000000 | 359.4 us | 171.6 us | 2.09 |
| norm matrix 1-norm 1000x1000 | 186.0 us | 186.3 us | 1.00 |
| norm matrix 2-norm 256x256 | 8.21 ms | 3.58 ms | 2.30 |
| norm matrix 256x256 | 23.9 us | 8.3 us | 2.88 |
| outer 1000 | 316.2 us | 60.6 us | 5.22 |
| pinv 128 | 3.27 ms | 1.37 ms | 2.39 |
| pinv 256 | 31.22 ms | 8.81 ms | 3.54 |
| pinv 64 | 378.1 us | 263.1 us | 1.44 |
| qr 256 | 6.65 ms | 2.87 ms | 2.32 |
| qr 512 | 55.89 ms | 23.97 ms | 2.33 |
| qr 64 | 88.4 us | 56.3 us | 1.57 |
| slogdet 256 | 1.34 ms | 547.7 us | 2.45 |
| solve 1024 | 77.77 ms | 23.22 ms | 3.35 |
| solve 128 | 189.0 us | 115.8 us | 1.63 |
| solve 256 | 1.37 ms | 603.3 us | 2.27 |
| solve 512 | 10.81 ms | 3.41 ms | 3.17 |
| solve 64 | 28.2 us | 22.3 us | 1.26 |
| svd 128 | 2.01 ms | 1.19 ms | 1.69 |
| svd 256 | 17.80 ms | 8.20 ms | 2.17 |
| svd 64 | 311.0 us | 241.2 us | 1.29 |
| svdvals 256 | 8.23 ms | 3.59 ms | 2.29 |
| svdvals 512 | 68.83 ms | 25.04 ms | 2.75 |
| tensordot axes=1 256 | 3.53 ms | 366.9 us | 9.62 |
| trace 1000x1000 | 1.1 us | 1.5 us | 0.77 |
| vdot vectors 1000000 | 356.5 us | 190.8 us | 1.87 |

## logic

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| all 100000 | 8.6 us | 10.4 us | 0.83 |
| all 1000000 | 85.4 us | 103.7 us | 0.82 |
| allclose 100000 | 109.3 us | 94.2 us | 1.16 |
| allclose 1000000 | 1.59 ms | 958.6 us | 1.65 |
| array_equal 100000 | 8.8 us | 7.1 us | 1.23 |
| array_equal 1000000 | 84.9 us | 73.2 us | 1.16 |
| equal 1000 | 312 ns | 133 ns | 2.34 |
| equal 100000 | 11.2 us | 12.0 us | 0.94 |
| equal 1000000 | 103.5 us | 120.9 us | 0.86 |
| greater 1000 | 306 ns | 131 ns | 2.34 |
| greater 100000 | 11.3 us | 11.7 us | 0.97 |
| greater 1000000 | 121.0 us | 130.7 us | 0.93 |
| isclose 100000 | 120.1 us | 77.2 us | 1.56 |
| isclose 1000000 | 2.06 ms | 767.1 us | 2.69 |
| isfinite 1000 | 308 ns | 118 ns | 2.60 |
| isfinite 100000 | 7.8 us | 9.5 us | 0.82 |
| isfinite 1000000 | 76.9 us | 95.4 us | 0.81 |
| isinf 1000 | 326 ns | 111 ns | 2.94 |
| isinf 100000 | 8.5 us | 8.7 us | 0.98 |
| isinf 1000000 | 83.6 us | 88.1 us | 0.95 |
| isnan 1000 | 304 ns | 120 ns | 2.54 |
| isnan 100000 | 6.7 us | 9.5 us | 0.71 |
| less_equal 1000 | 297 ns | 131 ns | 2.27 |
| less_equal 100000 | 11.3 us | 11.9 us | 0.95 |
| less_equal 1000000 | 102.7 us | 120.5 us | 0.85 |
| logical_and 1000 | 276 ns | 47 ns | 5.86 |
| logical_and 100000 | 1.9 us | 1.2 us | 1.56 |
| logical_and 1000000 | 21.7 us | 21.7 us | 1.00 |
| logical_not 1000 | 244 ns | 32 ns | 7.59 |
| logical_not 100000 | 1.4 us | 881 ns | 1.64 |
| logical_not 1000000 | 14.0 us | 13.7 us | 1.02 |
| logical_or 1000 | 275 ns | 46 ns | 5.99 |
| logical_or 100000 | 1.7 us | 1.2 us | 1.35 |
| logical_or 1000000 | 21.7 us | 21.5 us | 1.01 |
| logical_xor 1000 | 248 ns | 45 ns | 5.51 |
| logical_xor 100000 | 1.4 us | 1.3 us | 1.13 |
| logical_xor 1000000 | 21.2 us | 21.8 us | 0.97 |
| nan_to_num 1000000 | 903.8 us | 378.1 us | 2.39 |
| not_equal 1000 | 318 ns | 131 ns | 2.44 |
| not_equal 100000 | 11.2 us | 11.9 us | 0.95 |
| not_equal 1000000 | 104.2 us | 121.1 us | 0.86 |
| where 3 arrays 1000000 | 358.1 us | 246.5 us | 1.45 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000000 masked | 653.2 us | 289.7 us | 2.25 |
| add 100000 masked | 72.6 us | 15.8 us | 4.59 |
| add 1000000 masked | 684.1 us | 171.8 us | 3.98 |
| anom 1000000 masked | 1.75 ms | 974.2 us | 1.80 |
| argmax 1000000 masked | 561.2 us | 312.0 us | 1.80 |
| average 1000000 masked | 979.8 us | 392.4 us | 2.50 |
| compressed 1000000 masked | 633.8 us | 320.3 us | 1.98 |
| concatenate 1000000 masked | 235.8 us | 286.7 us | 0.82 |
| count 1000000 masked | 190.8 us | 113.6 us | 1.68 |
| cumsum 1000000 masked | 5.30 ms | 756.7 us | 7.01 |
| divide 1000000 masked | 1.96 ms | 1.40 ms | 1.40 |
| exp 1000000 masked | 988.0 us | 741.8 us | 1.33 |
| filled 1000000 masked | 477.5 us | 232.3 us | 2.06 |
| floor 1000000 masked | 650.7 us | 287.7 us | 2.26 |
| greater 1000000 masked | 498.4 us | 372.7 us | 1.34 |
| log 1000000 masked | 2.90 ms | 2.42 ms | 1.20 |
| masked_greater 1000000 | 3.14 ms | 811.1 us | 3.88 |
| masked_invalid 1000000 | 3.18 ms | 206.9 us | 15.38 |
| max 1000000 masked | 554.1 us | 308.4 us | 1.80 |
| maximum 1000000 masked | 2.02 ms | 1.97 ms | 1.02 |
| mean 100000 masked | 83.2 us | 39.0 us | 2.14 |
| mean 1000000 masked | 800.2 us | 428.5 us | 1.87 |
| mean axis1 1000x1000 masked | 850.0 us | 410.3 us | 2.07 |
| median 1000000 masked | 7.40 ms | 1.10 ms | 6.70 |
| min 1000000 masked | 553.8 us | 296.6 us | 1.87 |
| multiply 1000000 masked | 692.9 us | 160.6 us | 4.31 |
| ptp 1000000 masked | 1.10 ms | 619.1 us | 1.78 |
| sin 1000000 masked | 6.78 ms | 6.15 ms | 1.10 |
| sort 1000000 masked | 22.90 ms | 2.78 ms | 8.24 |
| sqrt 100000 masked | 234.3 us | 99.3 us | 2.36 |
| sqrt 1000000 masked | 2.41 ms | 1.03 ms | 2.34 |
| std 1000000 masked | 3.09 ms | 1.39 ms | 2.22 |
| std axis0 1000x1000 masked | 2.95 ms | 2.16 ms | 1.37 |
| subtract 1000000 masked | 698.7 us | 160.6 us | 4.35 |
| sum 100000 masked | 61.5 us | 28.3 us | 2.17 |
| sum 1000000 masked | 599.4 us | 292.5 us | 2.05 |
| sum axis0 1000x1000 masked | 588.9 us | 557.2 us | 1.06 |
| var 100000 masked | 347.2 us | 123.5 us | 2.81 |
| var 1000000 masked | 3.14 ms | 1.45 ms | 2.17 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| append 2x1000000 | 191.3 us | 230.7 us | 0.83 |
| boolean mask 1000000 | 576.9 us | 315.8 us | 1.83 |
| broadcast_to copy 1000 -> 1000x1000 | 58.6 us | 57.7 us | 1.02 |
| column_stack 2x100000 | 34.4 us | 27.4 us | 1.26 |
| concatenate 2x1000 | 488 ns | 143 ns | 3.42 |
| concatenate 2x1000000 | 189.3 us | 229.8 us | 0.82 |
| concatenate axis0 2x256x256 | 12.4 us | 12.4 us | 1.00 |
| concatenate axis1 2x256x256 | 14.2 us | 11.7 us | 1.22 |
| extract 1000000 | 390.9 us | 362.8 us | 1.08 |
| flatnonzero 1000000 | 2.00 ms | 378.6 us | 5.28 |
| flatten transposed 1000x1000 | 430.4 us | 311.5 us | 1.38 |
| flip 1000000 | 194.6 us | 118.0 us | 1.65 |
| flipud copy 1000x1000 | 106.1 us | 108.7 us | 0.98 |
| hstack 2x256x256 | 14.9 us | 11.7 us | 1.28 |
| nonzero 1000000 | 2.00 ms | 377.8 us | 5.28 |
| pad constant 100000 | 16.1 us | 10.5 us | 1.53 |
| pad edge 256x256 | 18.4 us | 7.2 us | 2.54 |
| pad reflect 100000 | 16.6 us | 10.9 us | 1.52 |
| repeat 100000 x 5 | 110.9 us | 121.1 us | 0.92 |
| repeat axis0 256x256 x 3 | 15.2 us | 16.8 us | 0.91 |
| repeat axis1 256x256 x 3 | 53.5 us | 52.8 us | 1.01 |
| reshape copy 1000x1000 -> 500x2000 | 428.0 us | 317.4 us | 1.35 |
| resize 100000 -> 300000 | 31.3 us | 31.0 us | 1.01 |
| roll 100000 | 13.9 us | 10.2 us | 1.36 |
| roll 1000000 | 99.8 us | 112.3 us | 0.89 |
| roll axis1 1000x1000 | 112.9 us | 117.1 us | 0.96 |
| rot90 copy 1000x1000 | 428.3 us | 319.6 us | 1.34 |
| stack 2x100000 | 21.1 us | 21.2 us | 1.00 |
| stack 2x1000000 | 191.0 us | 191.3 us | 1.00 |
| swapaxes copy 1000x1000 | 425.5 us | 311.2 us | 1.37 |
| take 100000 of 1000000 | 65.5 us | 86.5 us | 0.76 |
| take 100000 of 1000000 axis0 1000x1000 | 48.77 ms | 47.58 ms | 1.02 |
| take_along_axis 256x256 | 120.8 us | 27.7 us | 4.36 |
| tile 1000 x 100 | 6.3 us | 4.3 us | 1.44 |
| tile 256x256 x (2,2) | 36.3 us | 40.1 us | 0.91 |
| transpose copy 1000x1000 | 431.4 us | 321.5 us | 1.34 |
| transpose copy 1024x1024 | 4.82 ms | 881.4 us | 5.47 |
| transpose copy 256x256 | 58.6 us | 27.8 us | 2.10 |
| transpose copy 64x64 | 1.1 us | 1.1 us | 0.99 |
| tril 1000x1000 | 619.8 us | 83.0 us | 7.47 |
| triu 1000x1000 | 619.0 us | 83.6 us | 7.40 |
| vstack 2x256x256 | 13.1 us | 12.3 us | 1.07 |
| where 1000 | 1.4 us | 296 ns | 4.87 |
| where 100000 | 38.3 us | 19.7 us | 1.95 |
| where 1000000 | 392.5 us | 204.0 us | 1.92 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanargmax 1000 | 4.0 us | 510 ns | 7.86 |
| nanargmax 100000 | 52.5 us | 51.8 us | 1.01 |
| nanargmax 1000000 | 514.4 us | 505.6 us | 1.02 |
| nanargmin 1000 | 4.0 us | 507 ns | 7.91 |
| nanargmin 100000 | 52.5 us | 51.2 us | 1.03 |
| nanargmin 1000000 | 504.9 us | 505.2 us | 1.00 |
| nancumsum 1000 | 4.7 us | 665 ns | 6.99 |
| nancumsum 100000 | 258.3 us | 67.6 us | 3.82 |
| nancumsum 1000000 | 2.60 ms | 726.6 us | 3.58 |
| nanmax 1000 | 1.6 us | 70 ns | 23.38 |
| nanmax 100000 | 6.0 us | 4.7 us | 1.26 |
| nanmax 1000000 | 54.7 us | 48.7 us | 1.12 |
| nanmax axis1 1000x1000 | 144.5 us | 180.0 us | 0.80 |
| nanmean 1000 | 5.6 us | 600 ns | 9.39 |
| nanmean 100000 | 79.9 us | 39.5 us | 2.02 |
| nanmean 1000000 | 717.6 us | 399.4 us | 1.80 |
| nanmean axis0 1000x1000 | 702.1 us | 380.4 us | 1.85 |
| nanmean axis1 1000x1000 | 738.5 us | 372.0 us | 1.99 |
| nanmedian 1000 | 8.7 us | 2.9 us | 2.97 |
| nanmedian 100000 | 298.3 us | 130.4 us | 2.29 |
| nanmedian 1000000 | 2.63 ms | 1.29 ms | 2.04 |
| nanmin 1000 | 1.6 us | 69 ns | 23.57 |
| nanmin 100000 | 5.9 us | 4.7 us | 1.25 |
| nanmin 1000000 | 54.8 us | 48.6 us | 1.13 |
| nanpercentile 100000 | 575.7 us | 126.6 us | 4.55 |
| nanprod 1000 | 3.1 us | 754 ns | 4.07 |
| nanprod 100000 | 98.7 us | 73.6 us | 1.34 |
| nanprod 1000000 | 978.8 us | 727.5 us | 1.35 |
| nanstd 1000 | 12.9 us | 1.4 us | 9.51 |
| nanstd 100000 | 173.2 us | 80.0 us | 2.17 |
| nanstd 1000000 | 1.60 ms | 1.77 ms | 0.90 |
| nanstd axis0 1000x1000 | 1.62 ms | 185.3 us | 8.76 |
| nansum 1000 | 2.6 us | 246 ns | 10.61 |
| nansum 100000 | 57.7 us | 25.7 us | 2.25 |
| nansum 1000000 | 523.2 us | 267.5 us | 1.96 |
| nansum axis0 1000x1000 | 516.5 us | 258.5 us | 2.00 |
| nansum axis1 1000x1000 | 538.3 us | 240.5 us | 2.24 |
| nanvar 1000 | 12.4 us | 1.3 us | 9.51 |
| nanvar 100000 | 172.0 us | 80.1 us | 2.15 |
| nanvar 1000000 | 1.60 ms | 1.67 ms | 0.96 |

## numerics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| convolve 10000 x 10000 full | 35.38 ms | 4.77 ms | 7.42 |
| convolve 100000 x 101 same | 2.68 ms | 467.7 us | 5.73 |
| convolve 100000 x 6 full | 73.9 us | 47.9 us | 1.54 |
| correlate 100000 x 101 same | 2.75 ms | 468.9 us | 5.87 |
| correlate 100000 x 101 valid | 2.72 ms | 467.1 us | 5.82 |
| interp 100000 in 1000 | 836.8 us | 901.7 us | 0.93 |
| trapezoid 1000000 | 490.4 us | 311.2 us | 1.58 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| Chebyshev call deg 5, 100000 | 237.0 us | 96.6 us | 2.45 |
| Chebyshev call deg 5, 1000000 | 7.10 ms | 1.03 ms | 6.90 |
| Hermite call deg 5, 100000 | 268.1 us | 91.9 us | 2.92 |
| Legendre call deg 5, 100000 | 320.8 us | 112.4 us | 2.86 |
| Polynomial call deg 5, 100000 | 176.5 us | 48.9 us | 3.61 |
| Polynomial call deg 5, 1000000 | 2.29 ms | 586.4 us | 3.90 |
| chebfit deg 10, 1000 | 104.8 us | 85.3 us | 1.23 |
| chebfit deg 5, 10000 | 358.3 us | 361.8 us | 0.99 |
| chebval deg 20, 100000 | 945.3 us | 286.2 us | 3.30 |
| chebvander deg 10, 100000 | 504.7 us | 413.3 us | 1.22 |
| hermval deg 20, 100000 | 1.09 ms | 299.1 us | 3.64 |
| legval deg 20, 100000 | 1.38 ms | 368.5 us | 3.74 |
| polyder deg 100 | 2.1 us | 112 ns | 18.27 |
| polydiv deg 100 by deg 20 | 522.6 us | 870 ns | 601.01 |
| polyfit deg 10, 100000 | 12.04 ms | 7.15 ms | 1.68 |
| polyfit deg 3, 1000 | 54.8 us | 26.1 us | 2.10 |
| polyfit deg 5, 10000 | 638.9 us | 267.5 us | 2.39 |
| polyint deg 100 | 2.1 us | 175 ns | 12.17 |
| polymul deg 100 x deg 100 | 14.3 us | 769 ns | 18.57 |
| polynomial.polyfit deg 5, 10000 | 352.6 us | 362.5 us | 0.97 |
| polynomial.polyval deg 20, 100000 | 563.3 us | 132.9 us | 4.24 |
| polynomial.polyvander deg 10, 100000 | 300.6 us | 399.7 us | 0.75 |
| polyval deg 20, 100000 | 655.2 us | 590.7 us | 1.11 |
| polyval deg 20, 1000000 | 6.20 ms | 5.86 ms | 1.06 |
| polyval deg 5, 1000 | 6.0 us | 1.5 us | 4.07 |
| polyval deg 5, 100000 | 197.3 us | 145.7 us | 1.35 |
| polyval deg 5, 1000000 | 1.88 ms | 1.44 ms | 1.31 |
| roots deg 100 | 1.73 ms | 2.06 ms | 0.84 |
| roots deg 20 | 39.3 us | 30.5 us | 1.29 |
| roots deg 50 | 211.0 us | 172.1 us | 1.23 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState beta 1000000 | 36.95 ms | 31.16 ms | 1.19 |
| RandomState binomial 1000000 | 20.60 ms | 19.52 ms | 1.06 |
| RandomState exponential 1000000 | 7.16 ms | 5.83 ms | 1.23 |
| RandomState gamma 1000000 | 18.54 ms | 15.20 ms | 1.22 |
| RandomState normal 1000000 | 10.13 ms | 8.50 ms | 1.19 |
| RandomState permutation 100000 | 899.5 us | 534.4 us | 1.68 |
| RandomState poisson 1000000 | 35.85 ms | 39.08 ms | 0.92 |
| RandomState rand 1000 | 3.3 us | 2.3 us | 1.45 |
| RandomState rand 1000000 | 2.95 ms | 2.23 ms | 1.32 |
| RandomState randint 1000000 | 2.50 ms | 1.63 ms | 1.54 |
| RandomState randn 1000000 | 9.48 ms | 8.13 ms | 1.17 |
| RandomState shuffle 100000 | 880.8 us | 691.5 us | 1.27 |
| RandomState uniform 1000000 | 3.49 ms | 2.24 ms | 1.56 |
| default_rng beta 1000 | 27.9 us | 20.3 us | 1.37 |
| default_rng beta 100000 | 2.70 ms | 2.04 ms | 1.32 |
| default_rng beta 1000000 | 27.07 ms | 20.55 ms | 1.32 |
| default_rng binomial n 10 1000 | 20.1 us | 19.2 us | 1.04 |
| default_rng binomial n 10 100000 | 1.97 ms | 1.92 ms | 1.03 |
| default_rng binomial n 10 1000000 | 19.69 ms | 19.49 ms | 1.01 |
| default_rng binomial n 1000 1000 | 25.2 us | 32.9 us | 0.77 |
| default_rng binomial n 1000 100000 | 2.48 ms | 3.28 ms | 0.76 |
| default_rng binomial n 1000 1000000 | 24.81 ms | 32.36 ms | 0.77 |
| default_rng chisquare 1000000 | 13.99 ms | 11.38 ms | 1.23 |
| default_rng choice weighted 100000 of 100 | 2.78 ms | 432.4 us | 6.43 |
| default_rng choice with replacement 100000 of 1000 | 162.2 us | 140.3 us | 1.16 |
| default_rng choice without replacement 1000 of 1000000 | 11.8 us | 6.7 us | 1.76 |
| default_rng exponential 1000 | 4.2 us | 2.1 us | 1.95 |
| default_rng exponential 100000 | 376.8 us | 201.1 us | 1.87 |
| default_rng exponential 1000000 | 3.77 ms | 2.01 ms | 1.88 |
| default_rng gamma 1000 | 14.6 us | 10.2 us | 1.44 |
| default_rng gamma 100000 | 1.40 ms | 1.12 ms | 1.25 |
| default_rng gamma 1000000 | 14.10 ms | 11.11 ms | 1.27 |
| default_rng geometric 1000000 | 7.64 ms | 5.54 ms | 1.38 |
| default_rng gumbel 1000000 | 9.36 ms | 7.42 ms | 1.26 |
| default_rng hypergeometric 1000000 | 47.25 ms | 44.24 ms | 1.07 |
| default_rng integers 1000 | 3.5 us | 1.5 us | 2.37 |
| default_rng integers 100000 | 161.0 us | 140.6 us | 1.15 |
| default_rng integers 1000000 | 1.59 ms | 1.41 ms | 1.13 |
| default_rng laplace 1000000 | 10.55 ms | 4.66 ms | 2.26 |
| default_rng logistic 1000000 | 5.49 ms | 4.81 ms | 1.14 |
| default_rng lognormal 1000 | 11.5 us | 8.8 us | 1.31 |
| default_rng lognormal 100000 | 1.11 ms | 876.8 us | 1.27 |
| default_rng lognormal 1000000 | 11.09 ms | 8.79 ms | 1.26 |
| default_rng negative_binomial 1000000 | 47.16 ms | 34.05 ms | 1.39 |
| default_rng normal 1000 | 8.4 us | 5.3 us | 1.58 |
| default_rng normal 100000 | 814.2 us | 527.3 us | 1.54 |
| default_rng normal 1000000 | 8.41 ms | 5.29 ms | 1.59 |
| default_rng pareto 1000000 | 11.53 ms | 9.79 ms | 1.18 |
| default_rng permutation 100000 | 773.2 us | 533.2 us | 1.45 |
| default_rng permutation 1000000 | 7.46 ms | 5.13 ms | 1.45 |
| default_rng poisson lam 100 1000 | 23.1 us | 22.6 us | 1.02 |
| default_rng poisson lam 100 100000 | 2.24 ms | 2.26 ms | 0.99 |
| default_rng poisson lam 100 1000000 | 22.61 ms | 22.50 ms | 1.00 |
| default_rng poisson lam 5 1000 | 31.1 us | 22.7 us | 1.37 |
| default_rng poisson lam 5 100000 | 3.06 ms | 2.21 ms | 1.38 |
| default_rng poisson lam 5 1000000 | 30.73 ms | 22.04 ms | 1.39 |
| default_rng random 1000 | 2.8 us | 1.1 us | 2.53 |
| default_rng random 100000 | 242.2 us | 104.9 us | 2.31 |
| default_rng random 1000000 | 2.40 ms | 1.05 ms | 2.28 |
| default_rng random float32 1000000 | 1.27 ms | 704.6 us | 1.81 |
| default_rng rayleigh 1000000 | 4.11 ms | 2.25 ms | 1.83 |
| default_rng shuffle 100000 | 750.1 us | 525.4 us | 1.43 |
| default_rng shuffle 1000000 | 7.43 ms | 5.07 ms | 1.47 |
| default_rng standard_cauchy 1000000 | 15.50 ms | 10.55 ms | 1.47 |
| default_rng standard_exponential 1000 | 3.7 us | 2.1 us | 1.77 |
| default_rng standard_exponential 100000 | 327.6 us | 198.1 us | 1.65 |
| default_rng standard_exponential 1000000 | 3.28 ms | 1.99 ms | 1.65 |
| default_rng standard_gamma 1000000 | 24.93 ms | 22.59 ms | 1.10 |
| default_rng standard_normal 1000 | 7.6 us | 5.4 us | 1.42 |
| default_rng standard_normal 100000 | 719.0 us | 531.4 us | 1.35 |
| default_rng standard_normal 1000000 | 7.16 ms | 5.28 ms | 1.36 |
| default_rng standard_normal float32 1000000 | 6.99 ms | 5.73 ms | 1.22 |
| default_rng standard_t 1000000 | 21.31 ms | 16.49 ms | 1.29 |
| default_rng uniform 1000 | 3.4 us | 1.2 us | 2.79 |
| default_rng uniform 100000 | 250.9 us | 115.8 us | 2.17 |
| default_rng uniform 1000000 | 2.52 ms | 1.15 ms | 2.19 |
| default_rng weibull 1000000 | 9.76 ms | 8.63 ms | 1.13 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 1000 | 887 ns | 219 ns | 4.06 |
| any 100000 | 8.2 us | 10.1 us | 0.81 |
| any 1000000 | 85.5 us | 101.6 us | 0.84 |
| argmax 1000 | 180 ns | 108 ns | 1.67 |
| argmax 100000 | 6.5 us | 6.9 us | 0.93 |
| argmax 1000000 | 64.5 us | 70.4 us | 0.92 |
| argmax axis1 1000x1000 | 71.2 us | 159.3 us | 0.45 |
| argmax axis1 256x256 | 5.3 us | 12.2 us | 0.44 |
| argmax int64 100000 | 5.0 us | 5.0 us | 1.00 |
| argmax int64 1000000 | 55.2 us | 51.3 us | 1.08 |
| argmin 1000 | 184 ns | 105 ns | 1.75 |
| argmin 100000 | 6.6 us | 6.9 us | 0.95 |
| argmin 1000000 | 63.5 us | 69.4 us | 0.92 |
| argmin axis0 1000x1000 | 500.2 us | 115.0 us | 4.35 |
| argmin axis0 256x256 | 69.4 us | 7.2 us | 9.67 |
| average 1000 | 1.7 us | 93 ns | 18.21 |
| average 100000 | 13.7 us | 5.5 us | 2.50 |
| average 1000000 | 106.5 us | 58.1 us | 1.83 |
| average weighted 1000000 | 385.3 us | 454.8 us | 0.85 |
| count_nonzero 1000 | 474 ns | 101 ns | 4.68 |
| count_nonzero 100000 | 30.2 us | 14.0 us | 2.16 |
| count_nonzero 1000000 | 291.2 us | 162.9 us | 1.79 |
| cumprod 1000 | 2.6 us | 638 ns | 4.01 |
| cumprod 100000 | 212.3 us | 64.0 us | 3.32 |
| cumprod 1000000 | 2.12 ms | 666.5 us | 3.18 |
| cumsum 1000 | 2.6 us | 468 ns | 5.51 |
| cumsum 100000 | 214.2 us | 46.0 us | 4.66 |
| cumsum 1000000 | 2.19 ms | 481.3 us | 4.54 |
| cumsum axis0 1000x1000 | 2.16 ms | 1.69 ms | 1.28 |
| cumsum axis0 256x256 | 500.2 us | 97.2 us | 5.15 |
| cumsum axis1 1000x1000 | 2.14 ms | 817.5 us | 2.62 |
| cumsum axis1 256x256 | 140.4 us | 44.0 us | 3.19 |
| cumsum f32 100000 | 215.9 us | 39.4 us | 5.47 |
| cumsum f32 1000000 | 2.14 ms | 426.3 us | 5.01 |
| cumsum int64 100000 | 21.1 us | 29.1 us | 0.72 |
| cumsum int64 1000000 | 206.9 us | 307.8 us | 0.67 |
| diff 1000 | 1.2 us | 190 ns | 6.12 |
| diff 100000 | 11.9 us | 10.7 us | 1.10 |
| diff 1000000 | 111.3 us | 119.5 us | 0.93 |
| diff n=2 1000000 | 209.1 us | 253.8 us | 0.82 |
| max 1000 | 412 ns | 103 ns | 4.01 |
| max 100000 | 5.1 us | 7.0 us | 0.73 |
| max 1000000 | 52.8 us | 70.9 us | 0.74 |
| max axis0 1000x1000 | 101.3 us | 75.4 us | 1.34 |
| max axis0 256x256 | 9.6 us | 4.7 us | 2.04 |
| max axis1 1000x1000 | 99.1 us | 81.9 us | 1.21 |
| max axis1 256x256 | 14.8 us | 5.8 us | 2.56 |
| max f32 100000 | 2.6 us | 3.7 us | 0.71 |
| max f32 1000000 | 27.4 us | 38.8 us | 0.71 |
| max int64 100000 | 4.3 us | 5.0 us | 0.86 |
| max int64 1000000 | 53.7 us | 51.4 us | 1.04 |
| mean 1000 | 1.2 us | 66 ns | 18.64 |
| mean 100000 | 13.2 us | 4.9 us | 2.70 |
| mean 1000000 | 105.3 us | 51.6 us | 2.04 |
| mean axis0 1000x1000 | 77.7 us | 65.9 us | 1.18 |
| mean axis0 256x256 | 8.7 us | 4.0 us | 2.19 |
| mean axis1 1000x1000 | 115.0 us | 178.2 us | 0.65 |
| mean axis1 256x256 | 10.7 us | 11.4 us | 0.93 |
| median 1000 | 5.9 us | 3.2 us | 1.87 |
| median 100000 | 84.2 us | 87.5 us | 0.96 |
| median axis1 1000x1000 | 2.00 ms | 1.06 ms | 1.89 |
| median axis1 256x256 | 83.9 us | 134.3 us | 0.62 |
| min 1000 | 402 ns | 102 ns | 3.94 |
| min 100000 | 5.2 us | 7.1 us | 0.73 |
| min 1000000 | 53.5 us | 72.5 us | 0.74 |
| min axis0 1000x1000 | 101.6 us | 74.7 us | 1.36 |
| min axis0 256x256 | 9.6 us | 4.7 us | 2.05 |
| prod 1000 | 871 ns | 535 ns | 1.63 |
| prod 100000 | 53.8 us | 53.7 us | 1.00 |
| prod 1000000 | 533.5 us | 554.4 us | 0.96 |
| ptp 1000 | 1.4 us | 392 ns | 3.54 |
| ptp 100000 | 10.9 us | 14.1 us | 0.78 |
| ptp 1000000 | 104.2 us | 139.1 us | 0.75 |
| ptp axis0 1000x1000 | 203.2 us | 145.9 us | 1.39 |
| ptp axis0 256x256 | 19.7 us | 9.2 us | 2.15 |
| std 1000 | 4.5 us | 155 ns | 28.82 |
| std 100000 | 47.1 us | 12.1 us | 3.91 |
| std 1000000 | 416.9 us | 116.7 us | 3.57 |
| std axis0 1000x1000 | 438.7 us | 164.2 us | 2.67 |
| std axis0 256x256 | 38.5 us | 10.3 us | 3.73 |
| std axis1 1000x1000 | 570.8 us | 117.6 us | 4.85 |
| std axis1 256x256 | 43.1 us | 8.5 us | 5.05 |
| sum 1000 | 454 ns | 64 ns | 7.16 |
| sum 100000 | 12.4 us | 4.9 us | 2.52 |
| sum 1000000 | 104.3 us | 56.0 us | 1.86 |
| sum axis0 1000x1000 | 77.1 us | 65.0 us | 1.19 |
| sum axis0 256x256 | 7.6 us | 3.9 us | 1.97 |
| sum axis1 1000x1000 | 115.3 us | 51.1 us | 2.26 |
| sum axis1 256x256 | 9.6 us | 2.8 us | 3.48 |
| sum c128 100000 | 14.2 us | 11.1 us | 1.28 |
| sum c128 1000000 | 138.5 us | 103.8 us | 1.33 |
| sum f32 100000 | 12.2 us | 3.5 us | 3.52 |
| sum f32 1000000 | 102.9 us | 37.3 us | 2.76 |
| sum int64 100000 | 9.6 us | 4.0 us | 2.42 |
| sum int64 1000000 | 93.7 us | 51.2 us | 1.83 |
| var 1000 | 4.2 us | 293 ns | 14.36 |
| var 100000 | 46.9 us | 32.9 us | 1.43 |
| var 1000000 | 415.0 us | 328.0 us | 1.27 |
| var axis0 1000x1000 | 437.1 us | 369.7 us | 1.18 |
| var axis0 256x256 | 37.8 us | 22.5 us | 1.68 |
| var axis1 1000x1000 | 577.6 us | 351.6 us | 1.64 |
| var axis1 256x256 | 43.1 us | 20.5 us | 2.10 |

## sets

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| intersect1d 100000 | 2.18 ms | 1.63 ms | 1.34 |
| isin 100000 in 1000 | 175.7 us | 63.9 us | 2.75 |
| isin 1000000 in 1000 | 1.73 ms | 597.5 us | 2.90 |
| isin floats 100000 in 1000 | 686.1 us | 76.8 us | 8.93 |
| isin invert 100000 in 1000 | 175.3 us | 64.2 us | 2.73 |
| setdiff1d 100000 | 2.19 ms | 1.14 ms | 1.93 |
| setxor1d 100000 | 2.18 ms | 1.42 ms | 1.54 |
| union1d 100000 | 2.35 ms | 1.52 ms | 1.55 |
| unique 1000000 ints | 10.05 ms | 1.06 ms | 9.50 |
| unique_all 100000 ints | 1.27 ms | 105.7 us | 11.99 |
| unique_counts 100000 ints | 278.3 us | 40.5 us | 6.87 |
| unique_inverse 100000 ints | 561.1 us | 68.5 us | 8.19 |
| unique_values 100000 ints | 1.00 ms | 40.6 us | 24.73 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argpartition 1000000 | 1.00 ms | 906.6 us | 1.11 |
| argsort 1000 | 5.4 us | 3.0 us | 1.83 |
| argsort 100000 | 442.7 us | 256.4 us | 1.73 |
| argsort 1000000 | 4.79 ms | 961.6 us | 4.98 |
| argsort axis1 256x256 | 173.0 us | 237.7 us | 0.73 |
| argsort int64 100000 | 255.1 us | 88.3 us | 2.89 |
| argsort int64 1000000 | 1.88 ms | 874.2 us | 2.16 |
| argsort presorted 1000000 | 1.20 ms | 366.0 us | 3.28 |
| argsort random 1000000 | 2.31 ms | 2.26 ms | 1.02 |
| lexsort 2 keys 100000 | 1.04 ms | 863.9 us | 1.20 |
| partition 100000 | 86.8 us | 75.5 us | 1.15 |
| partition 1000000 | 784.9 us | 228.6 us | 3.43 |
| searchsorted 1000 in 100000 | 12.1 us | 9.0 us | 1.34 |
| searchsorted 100000 in 1000000 | 1.31 ms | 1.04 ms | 1.26 |
| searchsorted right 100000 in 1000000 | 1.38 ms | 1.03 ms | 1.34 |
| sort 1000 | 2.0 us | 3.5 us | 0.56 |
| sort 100000 | 100.6 us | 74.2 us | 1.36 |
| sort 1000000 | 908.0 us | 227.7 us | 3.99 |
| sort axis0 1000x1000 | 2.58 ms | 1.99 ms | 1.30 |
| sort axis1 1000x1000 | 1.89 ms | 1.12 ms | 1.69 |
| sort f32 100000 | 76.2 us | 90.8 us | 0.84 |
| sort f32 1000000 | 781.8 us | 743.7 us | 1.05 |
| sort int64 100000 | 229.6 us | 45.4 us | 5.05 |
| sort int64 1000000 | 779.0 us | 453.1 us | 1.72 |
| sort presorted 1000000 | 1.02 ms | 218.4 us | 4.66 |
| sort random 1000000 | 1.10 ms | 1.51 ms | 0.73 |
| sort reversed 1000000 | 840.7 us | 221.5 us | 3.80 |
| unique 100000 ints | 1.08 ms | 105.4 us | 10.27 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 100000 | 74.0 us | 26.2 us | 2.82 |
| bincount 1000000 | 733.4 us | 262.9 us | 2.79 |
| bincount weighted 1000000 | 797.6 us | 334.8 us | 2.38 |
| corrcoef 100x10000 | 18.49 ms | 5.55 ms | 3.33 |
| corrcoef 10x10000 | 239.5 us | 77.3 us | 3.10 |
| corrcoef two vectors 100000 | 192.6 us | 127.1 us | 1.52 |
| cov 100x10000 | 18.49 ms | 5.39 ms | 3.43 |
| cov 10x10000 | 236.7 us | 75.9 us | 3.12 |
| cov two vectors 100000 | 189.1 us | 127.3 us | 1.49 |
| digitize 100000 into 100 bins | 457.0 us | 243.4 us | 1.88 |
| digitize 1000000 into 100 bins | 4.55 ms | 2.43 ms | 1.87 |
| histogram 1000 100 bins | 21.6 us | 2.4 us | 9.10 |
| histogram 100000 100 bins | 473.2 us | 225.3 us | 2.10 |
| histogram 1000000 100 bins | 4.54 ms | 2.27 ms | 2.00 |
| histogram 1000000 1000 bins | 4.56 ms | 2.28 ms | 2.00 |
| histogram weighted 1000000 100 bins | 4.69 ms | 3.93 ms | 1.19 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.36 ms | 0.97 |
| median 1000000 | 2.01 ms | 859.0 us | 2.34 |
| percentile 1000 | 16.8 us | 2.9 us | 5.81 |
| percentile 100000 | 336.2 us | 102.6 us | 3.28 |
| percentile 1000000 | 3.61 ms | 968.6 us | 3.73 |
| quantile 3 levels 1000000 | 5.81 ms | 1.14 ms | 5.11 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 1000 | 3.8 us | 3.2 us | 1.17 |
| strings.add 100000 | 356.5 us | 313.1 us | 1.14 |
| strings.capitalize 1000 | 105.3 us | 3.8 us | 27.53 |
| strings.capitalize 100000 | 10.50 ms | 385.1 us | 27.27 |
| strings.center 100000 | 477.5 us | 541.6 us | 0.88 |
| strings.count 100000 | 416.4 us | 372.2 us | 1.12 |
| strings.endswith 100000 | 162.8 us | 179.4 us | 0.91 |
| strings.equal 100000 | 133.0 us | 130.4 us | 1.02 |
| strings.find 1000 | 6.2 us | 5.4 us | 1.15 |
| strings.find 100000 | 552.5 us | 541.2 us | 1.02 |
| strings.greater_equal 100000 | 183.8 us | 140.1 us | 1.31 |
| strings.isalnum 100000 | 2.11 ms | 577.0 us | 3.65 |
| strings.isalpha 100000 | 499.2 us | 116.4 us | 4.29 |
| strings.isdigit 100000 | 233.4 us | 147.0 us | 1.59 |
| strings.islower 100000 | 965.6 us | 323.5 us | 2.98 |
| strings.isupper 100000 | 436.7 us | 252.9 us | 1.73 |
| strings.less 100000 | 152.1 us | 139.6 us | 1.09 |
| strings.ljust 100000 | 469.9 us | 382.5 us | 1.23 |
| strings.lower 1000 | 93.5 us | 4.6 us | 20.54 |
| strings.lower 100000 | 9.16 ms | 449.6 us | 20.38 |
| strings.lstrip 100000 | 244.6 us | 224.8 us | 1.09 |
| strings.multiply 100000 | 609.0 us | 457.4 us | 1.33 |
| strings.not_equal 100000 | 163.4 us | 148.1 us | 1.10 |
| strings.replace 1000 | 20.3 us | 13.1 us | 1.54 |
| strings.replace 100000 | 1.45 ms | 1.32 ms | 1.09 |
| strings.rfind 100000 | 294.0 us | 94.0 us | 3.13 |
| strings.rjust 100000 | 436.3 us | 398.1 us | 1.10 |
| strings.rstrip 100000 | 233.8 us | 198.9 us | 1.18 |
| strings.startswith 1000 | 2.6 us | 1.6 us | 1.65 |
| strings.startswith 100000 | 188.0 us | 157.8 us | 1.19 |
| strings.str_len 100000 | 53.3 us | 24.2 us | 2.20 |
| strings.strip 100000 | 289.3 us | 262.6 us | 1.10 |
| strings.swapcase 100000 | 11.16 ms | 384.3 us | 29.04 |
| strings.title 1000 | 108.1 us | 72.0 us | 1.50 |
| strings.title 100000 | 10.81 ms | 7.18 ms | 1.51 |
| strings.upper 1000 | 94.2 us | 4.6 us | 20.69 |
| strings.upper 100000 | 9.42 ms | 454.7 us | 20.73 |
| strings.zfill 100000 | 449.9 us | 348.8 us | 1.29 |

## windows

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bartlett 100000 | 119.9 us | 30.7 us | 3.91 |
| bartlett 1000000 | 1.53 ms | 307.3 us | 4.97 |
| blackman 100000 | 1.38 ms | 1.19 ms | 1.17 |
| blackman 1000000 | 13.83 ms | 11.91 ms | 1.16 |
| hamming 100000 | 692.7 us | 595.2 us | 1.16 |
| hamming 1000000 | 6.90 ms | 5.97 ms | 1.16 |
| hanning 100000 | 685.8 us | 592.7 us | 1.16 |
| hanning 1000000 | 6.82 ms | 5.95 ms | 1.15 |
| kaiser 100000 | 2.07 ms | 216.2 us | 9.59 |
| kaiser 1000000 | 24.53 ms | 1.05 ms | 23.33 |
