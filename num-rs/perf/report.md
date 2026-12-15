# num-rs against NumPy

806 cases compared of 806. The ratio is num-rs's time over NumPy's: below 1 num-rs is faster.

Geometric mean of the ratio: **0.56**; num-rs is faster in 640 cases, slower in 166.

| group | cases | geometric mean | slowest case (ratio) |
| --- | ---: | ---: | --- |
| bitwise | 16 | 0.87 | bitwise_and 1000000 (1.13) |
| broadcast | 9 | 0.52 | multiply scalar 1000000 (1.02) |
| creation | 12 | 0.58 | logspace 100000 (1.11) |
| datetime | 9 | 0.71 | is_busday (1.22) |
| elementwise | 165 | 0.83 | log2 100000 (3.40) |
| fft | 33 | 0.65 | rfft2 256x256 (1.15) |
| linalg | 69 | 0.41 | matmul matrix-vector 1000x1000 (1.49) |
| logic | 42 | 0.68 | isnan 100000 (1.44) |
| ma | 39 | 0.45 | concatenate 1000000 masked (1.54) |
| manipulation | 45 | 0.66 | take 100000 of 1000000 (1.46) |
| nanfuncs | 40 | 0.38 | nanmax axis1 1000x1000 (1.40) |
| numerics | 7 | 0.32 | interp 100000 in 1000 (1.10) |
| polynomial | 30 | 0.34 | polynomial.polyvander deg 10, 100000 (1.19) |
| random | 77 | 0.71 | default_rng binomial n 1000 100000 (1.34) |
| reductions | 102 | 0.50 | argmax axis1 256x256 (2.31) |
| sets | 13 | 0.23 | intersect1d 100000 (0.72) |
| sorting | 28 | 0.57 | sort 1000 (1.87) |
| statistics | 22 | 0.39 | histogram2d 100000 50x50 bins (1.14) |
| strings | 38 | 0.43 | strings.center 100000 (1.16) |
| windows | 10 | 0.40 | hanning 1000000 (0.88) |

## Slower than NumPy

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| log2 100000 | 41.4 us | 140.5 us | 3.40 |
| cbrt 100000 | 41.0 us | 129.3 us | 3.15 |
| log10 100000 | 48.5 us | 147.8 us | 3.05 |
| log1p 100000 | 45.6 us | 130.6 us | 2.86 |
| log 100000 | 45.3 us | 113.0 us | 2.49 |
| sinh 100000 | 53.5 us | 132.4 us | 2.47 |
| argmax axis1 256x256 | 5.3 us | 12.4 us | 2.31 |
| log f32 1000000 | 179.8 us | 413.8 us | 2.30 |
| argmax axis1 1000x1000 | 71.2 us | 160.9 us | 2.26 |
| tanh 100000 | 58.7 us | 125.3 us | 2.13 |
| arctan 100000 | 51.4 us | 109.1 us | 2.12 |
| tan 1000 | 956 ns | 2.0 us | 2.06 |
| tan 100000 | 65.8 us | 134.8 us | 2.05 |
| log10 1000 | 748 ns | 1.5 us | 2.04 |
| log2 1000 | 712 ns | 1.4 us | 2.03 |
| tanh 1000 | 853 ns | 1.7 us | 1.96 |
| cbrt 1000 | 690 ns | 1.3 us | 1.92 |
| expm1 100000 | 56.0 us | 106.4 us | 1.90 |
| sort 1000 | 2.0 us | 3.7 us | 1.87 |
| log1p 1000 | 738 ns | 1.3 us | 1.79 |
| exp2 1000000 | 395.5 us | 692.4 us | 1.75 |
| exp2 100000 | 39.8 us | 68.3 us | 1.72 |
| sort random 1000000 | 1.10 ms | 1.88 ms | 1.71 |
| median axis1 256x256 | 83.9 us | 138.3 us | 1.65 |
| log f32 100000 | 18.3 us | 29.9 us | 1.64 |
| cbrt 1000000 | 437.1 us | 705.6 us | 1.61 |
| log 1000 | 726 ns | 1.2 us | 1.59 |
| sinh 1000 | 837 ns | 1.3 us | 1.59 |
| concatenate 1000000 masked | 235.8 us | 362.7 us | 1.54 |
| power 1000 | 2.0 us | 3.0 us | 1.52 |
| log2 1000000 | 474.9 us | 716.2 us | 1.51 |
| arctan2 1000 | 1.4 us | 2.1 us | 1.51 |
| log1p 1000000 | 501.3 us | 750.8 us | 1.50 |
| matmul matrix-vector 1000x1000 | 353.3 us | 525.6 us | 1.49 |
| isnan 1000000 | 67.4 us | 98.7 us | 1.46 |
| take 100000 of 1000000 | 65.5 us | 95.9 us | 1.46 |
| fmod 1000000 | 1.14 ms | 1.64 ms | 1.45 |
| arctan 1000 | 793 ns | 1.1 us | 1.45 |
| isnan 100000 | 6.7 us | 9.7 us | 1.44 |
| max f32 100000 | 2.6 us | 3.8 us | 1.44 |
| argsort axis1 256x256 | 173.0 us | 246.6 us | 1.43 |
| log 1000000 | 488.2 us | 692.8 us | 1.42 |
| conjugate c128 1000000 | 267.0 us | 378.4 us | 1.42 |
| max f32 1000000 | 27.4 us | 38.6 us | 1.41 |
| minimum 1000000 | 147.0 us | 206.1 us | 1.40 |
| nanmax axis1 1000x1000 | 144.5 us | 202.5 us | 1.40 |
| max 100000 | 5.1 us | 7.2 us | 1.40 |
| min 100000 | 5.2 us | 7.2 us | 1.39 |
| sin f32 1000000 | 281.8 us | 382.8 us | 1.36 |
| min 1000000 | 53.5 us | 72.4 us | 1.35 |
| max 1000000 | 52.8 us | 71.4 us | 1.35 |
| arctan2 100000 | 109.7 us | 147.6 us | 1.35 |
| ptp 1000000 | 104.2 us | 139.6 us | 1.34 |
| log10 1000000 | 535.0 us | 716.8 us | 1.34 |
| default_rng binomial n 1000 100000 | 2.48 ms | 3.31 ms | 1.34 |
| expm1 1000000 | 562.3 us | 748.1 us | 1.33 |
| true_divide int64 100000 | 56.5 us | 74.7 us | 1.32 |
| default_rng binomial n 1000 1000000 | 24.81 ms | 32.69 ms | 1.32 |
| ptp 100000 | 10.9 us | 14.4 us | 1.32 |
| true_divide int64 1000000 | 580.7 us | 764.3 us | 1.32 |
| add c128 1000000 | 264.6 us | 348.0 us | 1.32 |
| default_rng binomial n 1000 1000 | 25.2 us | 33.1 us | 1.31 |
| sinh 1000000 | 529.9 us | 688.2 us | 1.30 |
| multiply c128 100000 | 23.7 us | 30.7 us | 1.30 |
| average weighted 1000000 | 385.3 us | 489.5 us | 1.27 |
| expm1 1000 | 884 ns | 1.1 us | 1.27 |
| trace 1000x1000 | 1.1 us | 1.4 us | 1.27 |
| exp 100000 | 42.0 us | 53.2 us | 1.27 |
| transpose copy 64x64 | 1.1 us | 1.4 us | 1.26 |
| append 2x1000000 | 191.3 us | 239.0 us | 1.25 |
| exp 1000000 | 421.3 us | 526.3 us | 1.25 |
| any 100000 | 8.2 us | 10.2 us | 1.25 |
| isfinite 1000000 | 76.9 us | 95.8 us | 1.25 |
| arctan 1000000 | 522.2 us | 649.2 us | 1.24 |
| maximum f32 1000000 | 72.4 us | 89.9 us | 1.24 |
| isfinite 100000 | 7.8 us | 9.7 us | 1.24 |
| maximum 1000000 | 160.2 us | 197.3 us | 1.23 |
| divide f32 1000000 | 75.0 us | 92.1 us | 1.23 |
| tanh 1000000 | 593.8 us | 728.3 us | 1.23 |
| is_busday | 63.9 us | 78.0 us | 1.22 |
| concatenate 2x1000000 | 189.3 us | 230.9 us | 1.22 |
| not_equal 1000000 | 104.2 us | 126.1 us | 1.21 |
| any 1000000 | 85.5 us | 102.9 us | 1.20 |
| tan 1000000 | 654.6 us | 787.0 us | 1.20 |
| all 1000000 | 85.4 us | 102.2 us | 1.20 |
| max int64 100000 | 4.3 us | 5.1 us | 1.19 |
| polynomial.polyvander deg 10, 100000 | 300.6 us | 358.1 us | 1.19 |
| all 100000 | 8.6 us | 10.2 us | 1.19 |
| less_equal 1000000 | 102.7 us | 122.2 us | 1.19 |
| sort f32 100000 | 76.2 us | 90.4 us | 1.19 |
| multiply c128 1000000 | 304.8 us | 361.9 us | 1.19 |
| roots deg 100 | 1.73 ms | 2.06 ms | 1.19 |
| equal 1000000 | 103.5 us | 122.2 us | 1.18 |
| maximum 1000000 masked | 2.02 ms | 2.38 ms | 1.18 |
| fmod 1000 | 1.4 us | 1.7 us | 1.17 |
| nanstd 1000000 | 1.60 ms | 1.87 ms | 1.17 |
| strings.center 100000 | 477.5 us | 555.0 us | 1.16 |
| rfft2 256x256 | 122.8 us | 141.6 us | 1.15 |
| roll 1000000 | 99.8 us | 115.0 us | 1.15 |
| einsum ij,j->i 1000x1000 | 190.0 us | 216.3 us | 1.14 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.50 ms | 1.14 |
| flipud copy 1000x1000 | 106.1 us | 120.4 us | 1.13 |
| fftshift 1000000 | 99.2 us | 112.4 us | 1.13 |
| bitwise_and 1000000 | 145.3 us | 164.3 us | 1.13 |
| RandomState poisson 1000000 | 35.85 ms | 40.14 ms | 1.12 |
| tile 256x256 x (2,2) | 36.3 us | 40.6 us | 1.12 |
| logspace 100000 | 303.7 us | 337.7 us | 1.11 |
| einsum i,i-> 1000000 | 188.5 us | 209.4 us | 1.11 |
| extract 1000000 | 390.9 us | 434.2 us | 1.11 |
| sin f32 100000 | 28.2 us | 31.2 us | 1.11 |
| strings.endswith 100000 | 162.8 us | 180.2 us | 1.11 |
| argmax 100000 | 6.5 us | 7.1 us | 1.10 |
| argmin 1000000 | 63.5 us | 70.0 us | 1.10 |
| interp 100000 in 1000 | 836.8 us | 918.0 us | 1.10 |
| argmax 1000000 | 64.5 us | 70.6 us | 1.09 |
| rint 1000000 | 108.0 us | 117.8 us | 1.09 |
| geomspace 100000 | 318.1 us | 346.8 us | 1.09 |
| nanvar 1000000 | 1.60 ms | 1.74 ms | 1.09 |
| minimum 100000 | 15.2 us | 16.5 us | 1.09 |
| argsort random 1000000 | 2.31 ms | 2.51 ms | 1.08 |
| ceil 1000000 | 108.6 us | 117.7 us | 1.08 |
| equal 100000 | 11.2 us | 12.1 us | 1.08 |
| fmod 100000 | 150.5 us | 162.6 us | 1.08 |
| stack 2x1000000 | 191.0 us | 206.2 us | 1.08 |
| not_equal 100000 | 11.2 us | 12.1 us | 1.08 |
| sum axis0 1000x1000 masked | 588.9 us | 630.7 us | 1.07 |
| less_equal 100000 | 11.3 us | 12.1 us | 1.07 |
| argmin 100000 | 6.6 us | 7.0 us | 1.07 |
| greater 100000 | 11.3 us | 12.1 us | 1.07 |
| floor 1000000 | 110.1 us | 117.5 us | 1.07 |
| repeat axis0 256x256 x 3 | 15.2 us | 16.2 us | 1.06 |
| isinf 1000000 | 83.6 us | 88.6 us | 1.06 |
| rfft2 1024x1024 | 2.58 ms | 2.73 ms | 1.06 |
| prod 1000000 | 533.5 us | 564.2 us | 1.06 |
| maximum 100000 | 15.5 us | 16.3 us | 1.06 |
| sort f32 1000000 | 781.8 us | 825.4 us | 1.06 |
| rfftn 64x64x64 | 673.4 us | 707.7 us | 1.05 |
| median 100000 | 84.2 us | 88.0 us | 1.05 |
| maximum int64 1000000 | 144.6 us | 151.0 us | 1.04 |
| power 100000 | 158.6 us | 165.3 us | 1.04 |
| divide 1000000 | 188.5 us | 196.3 us | 1.04 |
| isinf 100000 | 8.5 us | 8.9 us | 1.04 |
| add f32 1000000 | 58.3 us | 60.5 us | 1.04 |
| polynomial.polyfit deg 5, 10000 | 352.6 us | 363.2 us | 1.03 |
| bitwise_or 1000000 | 149.0 us | 153.4 us | 1.03 |
| argmax int64 100000 | 5.0 us | 5.1 us | 1.03 |
| repeat axis1 256x256 x 3 | 53.5 us | 54.9 us | 1.03 |
| multiply scalar 1000000 | 97.9 us | 99.9 us | 1.02 |
| multiply f32 1000000 | 59.7 us | 60.8 us | 1.02 |
| conjugate c128 100000 | 22.6 us | 23.0 us | 1.02 |
| nanargmin 1000000 | 504.9 us | 512.7 us | 1.02 |
| default_rng poisson lam 100 100000 | 2.24 ms | 2.27 ms | 1.01 |
| greater 1000000 | 121.0 us | 122.7 us | 1.01 |
| logical_or 1000000 | 21.7 us | 22.0 us | 1.01 |
| add int64 1000000 | 96.7 us | 98.0 us | 1.01 |
| chebfit deg 5, 10000 | 358.3 us | 362.8 us | 1.01 |
| exp2 1000 | 698 ns | 706 ns | 1.01 |
| prod 100000 | 53.8 us | 54.4 us | 1.01 |
| copy 1000000 | 94.7 us | 95.6 us | 1.01 |
| default_rng poisson lam 100 1000000 | 22.61 ms | 22.77 ms | 1.01 |
| roll axis1 1000x1000 | 112.9 us | 113.5 us | 1.01 |
| multiply 100000 | 10.9 us | 10.9 us | 1.00 |
| add c128 100000 | 22.8 us | 22.9 us | 1.00 |
| bitwise_xor 1000000 | 146.6 us | 146.8 us | 1.00 |
| subtract 1000000 | 150.6 us | 150.8 us | 1.00 |
| take 100000 of 1000000 axis0 1000x1000 | 48.77 ms | 48.81 ms | 1.00 |

## bitwise

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| bitwise_and 100000 | 17.3 us | 16.8 us | 0.97 |
| bitwise_and 1000000 | 145.3 us | 164.3 us | 1.13 |
| bitwise_and bool 1000000 | 21.8 us | 21.0 us | 0.96 |
| bitwise_count 100000 | 27.1 us | 17.1 us | 0.63 |
| bitwise_count 1000000 | 269.5 us | 169.1 us | 0.63 |
| bitwise_or 100000 | 16.8 us | 16.7 us | 0.99 |
| bitwise_or 1000000 | 149.0 us | 153.4 us | 1.03 |
| bitwise_xor 100000 | 16.9 us | 16.6 us | 0.98 |
| bitwise_xor 1000000 | 146.6 us | 146.8 us | 1.00 |
| invert 100000 | 10.9 us | 9.9 us | 0.91 |
| invert 1000000 | 97.1 us | 95.0 us | 0.98 |
| left_shift by 3 100000 | 11.0 us | 10.2 us | 0.92 |
| left_shift by 3 1000000 | 99.7 us | 96.2 us | 0.97 |
| packbits 1000000 | 717.1 us | 271.0 us | 0.38 |
| right_shift by 3 100000 | 11.4 us | 10.4 us | 0.91 |
| right_shift by 3 1000000 | 110.2 us | 95.4 us | 0.87 |

## broadcast

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 210.6 us | 113.3 us | 0.54 |
| add (1000,1000)+(1000,1) | 263.1 us | 98.9 us | 0.38 |
| add (256,256)+(256,) | 12.6 us | 6.9 us | 0.55 |
| divide (1000,1000)/(1000,) | 239.1 us | 192.7 us | 0.81 |
| maximum (1000,1000),(1000,) | 192.8 us | 112.7 us | 0.58 |
| multiply (1000,1)*(1,1000) | 315.3 us | 56.4 us | 0.18 |
| multiply scalar 1000000 | 97.9 us | 99.9 us | 1.02 |
| subtract (1000,1000)-(1000,) | 200.5 us | 103.9 us | 0.52 |
| where (1000,1000) vs scalar | 390.9 us | 219.6 us | 0.56 |

## creation

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| arange 1000000 | 182.4 us | 118.8 us | 0.65 |
| diag 1000 from vector | 53.7 us | 50.7 us | 0.94 |
| eye 1000 | 54.4 us | 51.0 us | 0.94 |
| full 1000000 | 91.8 us | 49.9 us | 0.54 |
| geomspace 100000 | 318.1 us | 346.8 us | 1.09 |
| identity 1000 | 54.6 us | 51.1 us | 0.93 |
| linspace 1000000 | 303.8 us | 119.2 us | 0.39 |
| logspace 100000 | 303.7 us | 337.7 us | 1.11 |
| meshgrid 1000x1000 | 175.9 us | 110.3 us | 0.63 |
| ones 1000000 | 92.8 us | 49.8 us | 0.54 |
| tri 1000 | 414.3 us | 55.6 us | 0.13 |
| vander 100000 x 5 | 1.75 ms | 399.8 us | 0.23 |

## datetime

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| datetime64 + timedelta64 | 30.7 us | 27.6 us | 0.90 |
| datetime64 - datetime64 | 28.9 us | 28.1 us | 0.97 |
| datetime64 - timedelta64 | 30.7 us | 27.6 us | 0.90 |
| datetime64 astype M | 309.6 us | 75.8 us | 0.24 |
| datetime64 less | 30.2 us | 25.4 us | 0.84 |
| is_busday | 63.9 us | 78.0 us | 1.22 |
| timedelta64 abs | 20.4 us | 6.2 us | 0.30 |
| timedelta64 add | 29.1 us | 27.5 us | 0.94 |
| timedelta64 floor_divide | 49.4 us | 38.9 us | 0.79 |

## elementwise

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| absolute 1000 | 333 ns | 69 ns | 0.21 |
| absolute 100000 | 11.0 us | 10.1 us | 0.92 |
| absolute 1000000 | 123.3 us | 110.8 us | 0.90 |
| absolute f32 100000 | 4.2 us | 3.1 us | 0.73 |
| absolute f32 1000000 | 61.1 us | 57.4 us | 0.94 |
| add 1000 | 326 ns | 103 ns | 0.32 |
| add 100000 | 11.0 us | 10.8 us | 0.98 |
| add 1000000 | 122.6 us | 110.0 us | 0.90 |
| add astype f32 1000000 | 91.8 us | 74.7 us | 0.81 |
| add c128 100000 | 22.8 us | 22.9 us | 1.00 |
| add c128 1000000 | 264.6 us | 348.0 us | 1.32 |
| add f32 100000 | 5.6 us | 3.3 us | 0.59 |
| add f32 1000000 | 58.3 us | 60.5 us | 1.04 |
| add int64 100000 | 11.2 us | 10.6 us | 0.95 |
| add int64 1000000 | 96.7 us | 98.0 us | 1.01 |
| add scalar 1000 | 452 ns | 120 ns | 0.26 |
| add scalar 100000 | 10.5 us | 10.3 us | 0.98 |
| add scalar 1000000 | 99.0 us | 95.7 us | 0.97 |
| angle c128 100000 | 270.2 us | 150.5 us | 0.56 |
| angle c128 1000000 | 2.69 ms | 897.1 us | 0.33 |
| arctan 1000 | 793 ns | 1.1 us | 1.45 |
| arctan 100000 | 51.4 us | 109.1 us | 2.12 |
| arctan 1000000 | 522.2 us | 649.2 us | 1.24 |
| arctan2 1000 | 1.4 us | 2.1 us | 1.51 |
| arctan2 100000 | 109.7 us | 147.6 us | 1.35 |
| arctan2 1000000 | 1.13 ms | 744.7 us | 0.66 |
| astype f64 from int64 100000 | 19.2 us | 12.2 us | 0.64 |
| astype f64 from int64 1000000 | 191.1 us | 116.5 us | 0.61 |
| astype int64 from f64 100000 | 19.5 us | 16.5 us | 0.84 |
| astype int64 from f64 1000000 | 192.4 us | 161.0 us | 0.84 |
| cbrt 1000 | 690 ns | 1.3 us | 1.92 |
| cbrt 100000 | 41.0 us | 129.3 us | 3.15 |
| cbrt 1000000 | 437.1 us | 705.6 us | 1.61 |
| ceil 1000 | 346 ns | 85 ns | 0.25 |
| ceil 100000 | 11.0 us | 10.2 us | 0.93 |
| ceil 1000000 | 108.6 us | 117.7 us | 1.08 |
| clip 1000 | 1.4 us | 81 ns | 0.06 |
| clip 100000 | 20.3 us | 10.3 us | 0.51 |
| clip 1000000 | 199.2 us | 107.7 us | 0.54 |
| clip int64 1000 | 2.3 us | 100 ns | 0.04 |
| clip int64 100000 | 40.6 us | 11.2 us | 0.28 |
| conjugate c128 100000 | 22.6 us | 23.0 us | 1.02 |
| conjugate c128 1000000 | 267.0 us | 378.4 us | 1.42 |
| copy 100000 | 10.1 us | 9.9 us | 0.98 |
| copy 1000000 | 94.7 us | 95.6 us | 1.01 |
| copysign 1000 | 583 ns | 104 ns | 0.18 |
| copysign 100000 | 28.7 us | 16.9 us | 0.59 |
| copysign 1000000 | 286.9 us | 149.3 us | 0.52 |
| cos 1000 | 6.7 us | 1.5 us | 0.22 |
| cos 100000 | 663.6 us | 142.7 us | 0.22 |
| cos 1000000 | 6.42 ms | 677.9 us | 0.11 |
| divide 1000 | 427 ns | 226 ns | 0.53 |
| divide 100000 | 20.0 us | 20.0 us | 1.00 |
| divide 1000000 | 188.5 us | 196.3 us | 1.04 |
| divide f32 100000 | 7.7 us | 7.1 us | 0.92 |
| divide f32 1000000 | 75.0 us | 92.1 us | 1.23 |
| exp 1000 | 704 ns | 543 ns | 0.77 |
| exp 100000 | 42.0 us | 53.2 us | 1.27 |
| exp 1000000 | 421.3 us | 526.3 us | 1.25 |
| exp f32 100000 | 24.4 us | 21.7 us | 0.89 |
| exp f32 1000000 | 248.6 us | 228.1 us | 0.92 |
| exp2 1000 | 698 ns | 706 ns | 1.01 |
| exp2 100000 | 39.8 us | 68.3 us | 1.72 |
| exp2 1000000 | 395.5 us | 692.4 us | 1.75 |
| expm1 1000 | 884 ns | 1.1 us | 1.27 |
| expm1 100000 | 56.0 us | 106.4 us | 1.90 |
| expm1 1000000 | 562.3 us | 748.1 us | 1.33 |
| floor 1000 | 334 ns | 85 ns | 0.26 |
| floor 100000 | 11.1 us | 10.3 us | 0.93 |
| floor 1000000 | 110.1 us | 117.5 us | 1.07 |
| floor_divide 1000 | 4.8 us | 2.9 us | 0.60 |
| floor_divide 100000 | 454.3 us | 290.3 us | 0.64 |
| floor_divide 1000000 | 4.52 ms | 2.85 ms | 0.63 |
| floor_divide int64 100000 | 129.7 us | 123.1 us | 0.95 |
| floor_divide int64 1000000 | 1.30 ms | 1.25 ms | 0.96 |
| fmod 1000 | 1.4 us | 1.7 us | 1.17 |
| fmod 100000 | 150.5 us | 162.6 us | 1.08 |
| fmod 1000000 | 1.14 ms | 1.64 ms | 1.45 |
| hypot 1000 | 2.8 us | 2.5 us | 0.89 |
| hypot 100000 | 266.3 us | 247.2 us | 0.93 |
| hypot 1000000 | 2.60 ms | 2.54 ms | 0.98 |
| isnan 1000000 | 67.4 us | 98.7 us | 1.46 |
| log 1000 | 726 ns | 1.2 us | 1.59 |
| log 100000 | 45.3 us | 113.0 us | 2.49 |
| log 1000000 | 488.2 us | 692.8 us | 1.42 |
| log f32 100000 | 18.3 us | 29.9 us | 1.64 |
| log f32 1000000 | 179.8 us | 413.8 us | 2.30 |
| log10 1000 | 748 ns | 1.5 us | 2.04 |
| log10 100000 | 48.5 us | 147.8 us | 3.05 |
| log10 1000000 | 535.0 us | 716.8 us | 1.34 |
| log1p 1000 | 738 ns | 1.3 us | 1.79 |
| log1p 100000 | 45.6 us | 130.6 us | 2.86 |
| log1p 1000000 | 501.3 us | 750.8 us | 1.50 |
| log2 1000 | 712 ns | 1.4 us | 2.03 |
| log2 100000 | 41.4 us | 140.5 us | 3.40 |
| log2 1000000 | 474.9 us | 716.2 us | 1.51 |
| maximum 1000 | 340 ns | 112 ns | 0.33 |
| maximum 100000 | 15.5 us | 16.3 us | 1.06 |
| maximum 1000000 | 160.2 us | 197.3 us | 1.23 |
| maximum f32 100000 | 7.8 us | 7.3 us | 0.94 |
| maximum f32 1000000 | 72.4 us | 89.9 us | 1.24 |
| maximum int64 100000 | 17.0 us | 16.8 us | 0.99 |
| maximum int64 1000000 | 144.6 us | 151.0 us | 1.04 |
| minimum 1000 | 338 ns | 112 ns | 0.33 |
| minimum 100000 | 15.2 us | 16.5 us | 1.09 |
| minimum 1000000 | 147.0 us | 206.1 us | 1.40 |
| mod 1000 | 4.3 us | 2.8 us | 0.65 |
| mod 100000 | 405.5 us | 275.6 us | 0.68 |
| mod 1000000 | 4.02 ms | 2.78 ms | 0.69 |
| multiply 1000 | 344 ns | 103 ns | 0.30 |
| multiply 100000 | 10.9 us | 10.9 us | 1.00 |
| multiply 1000000 | 122.9 us | 109.7 us | 0.89 |
| multiply c128 100000 | 23.7 us | 30.7 us | 1.30 |
| multiply c128 1000000 | 304.8 us | 361.9 us | 1.19 |
| multiply f32 100000 | 5.7 us | 3.3 us | 0.58 |
| multiply f32 1000000 | 59.7 us | 60.8 us | 1.02 |
| multiply int64 100000 | 14.6 us | 11.9 us | 0.82 |
| multiply int64 1000000 | 142.3 us | 108.5 us | 0.76 |
| negative 1000 | 301 ns | 84 ns | 0.28 |
| negative 100000 | 10.3 us | 10.1 us | 0.98 |
| negative 1000000 | 100.5 us | 97.8 us | 0.97 |
| power 1000 | 2.0 us | 3.0 us | 1.52 |
| power 100000 | 158.6 us | 165.3 us | 1.04 |
| power 1000000 | 1.59 ms | 976.3 us | 0.61 |
| power arrays 1000000 | 985.7 us | 953.3 us | 0.97 |
| reciprocal 1000 | 631 ns | 212 ns | 0.34 |
| reciprocal 100000 | 37.3 us | 19.3 us | 0.52 |
| reciprocal 1000000 | 375.0 us | 188.4 us | 0.50 |
| remainder int64 100000 | 127.6 us | 114.0 us | 0.89 |
| remainder int64 1000000 | 1.29 ms | 1.18 ms | 0.92 |
| rint 1000 | 326 ns | 85 ns | 0.26 |
| rint 100000 | 11.0 us | 10.2 us | 0.93 |
| rint 1000000 | 108.0 us | 117.8 us | 1.09 |
| sign 1000 | 597 ns | 113 ns | 0.19 |
| sign 100000 | 30.7 us | 11.1 us | 0.36 |
| sign 1000000 | 304.4 us | 135.4 us | 0.44 |
| sin 1000 | 6.5 us | 1.5 us | 0.23 |
| sin 100000 | 630.3 us | 147.4 us | 0.23 |
| sin 1000000 | 6.29 ms | 696.5 us | 0.11 |
| sin f32 100000 | 28.2 us | 31.2 us | 1.11 |
| sin f32 1000000 | 281.8 us | 382.8 us | 1.36 |
| sinh 1000 | 837 ns | 1.3 us | 1.59 |
| sinh 100000 | 53.5 us | 132.4 us | 2.47 |
| sinh 1000000 | 529.9 us | 688.2 us | 1.30 |
| sqrt 1000 | 915 ns | 373 ns | 0.41 |
| sqrt 100000 | 68.0 us | 35.1 us | 0.52 |
| sqrt 1000000 | 673.8 us | 347.9 us | 0.52 |
| sqrt f32 100000 | 20.4 us | 10.7 us | 0.52 |
| sqrt f32 1000000 | 204.3 us | 106.2 us | 0.52 |
| square 1000 | 340 ns | 85 ns | 0.25 |
| square 100000 | 11.0 us | 10.6 us | 0.96 |
| square 1000000 | 107.0 us | 101.0 us | 0.94 |
| square int64 100000 | 11.3 us | 10.7 us | 0.94 |
| square int64 1000000 | 111.3 us | 110.8 us | 0.99 |
| subtract 1000 | 343 ns | 105 ns | 0.31 |
| subtract 100000 | 16.7 us | 16.5 us | 0.99 |
| subtract 1000000 | 150.6 us | 150.8 us | 1.00 |
| tan 1000 | 956 ns | 2.0 us | 2.06 |
| tan 100000 | 65.8 us | 134.8 us | 2.05 |
| tan 1000000 | 654.6 us | 787.0 us | 1.20 |
| tanh 1000 | 853 ns | 1.7 us | 1.96 |
| tanh 100000 | 58.7 us | 125.3 us | 2.13 |
| tanh 1000000 | 593.8 us | 728.3 us | 1.23 |
| true_divide int64 100000 | 56.5 us | 74.7 us | 1.32 |
| true_divide int64 1000000 | 580.7 us | 764.3 us | 1.32 |

## fft

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.4 us | 3.0 us | 0.47 |
| fft 100000 | 661.0 us | 417.1 us | 0.63 |
| fft 1024 | 6.4 us | 2.9 us | 0.46 |
| fft 1048576 | 12.72 ms | 7.41 ms | 0.58 |
| fft 65536 | 383.6 us | 217.9 us | 0.57 |
| fft axis0 256x256 | 349.4 us | 117.1 us | 0.34 |
| fft axis1 256x256 | 118.6 us | 116.1 us | 0.98 |
| fft c128 1024 | 6.0 us | 3.6 us | 0.60 |
| fft c128 1048576 | 10.66 ms | 9.95 ms | 0.93 |
| fft c128 65536 | 379.1 us | 328.2 us | 0.87 |
| fft prime 10007 | 320.0 us | 300.9 us | 0.94 |
| fft2 1000x1000 | 5.80 ms | 3.82 ms | 0.66 |
| fft2 256x256 | 511.0 us | 171.2 us | 0.34 |
| fft2 64x64 | 19.3 us | 10.2 us | 0.53 |
| fftfreq 1000000 | 598.1 us | 150.2 us | 0.25 |
| fftn 32x32x32 | 247.3 us | 136.5 us | 0.55 |
| fftn 64x64x64 | 4.83 ms | 1.06 ms | 0.22 |
| fftshift 1000000 | 99.2 us | 112.4 us | 1.13 |
| fftshift 1000x1000 | 123.4 us | 117.0 us | 0.95 |
| ifft 1024 | 7.4 us | 4.2 us | 0.57 |
| ifft 65536 | 448.2 us | 352.6 us | 0.79 |
| ifft c128 1048576 | 11.29 ms | 10.99 ms | 0.97 |
| ifft2 256x256 | 482.3 us | 214.9 us | 0.45 |
| irfft 1048576 | 4.89 ms | 4.41 ms | 0.90 |
| irfft 65536 | 227.2 us | 223.5 us | 0.98 |
| rfft 100000 | 390.1 us | 364.4 us | 0.93 |
| rfft 1024 | 4.4 us | 2.4 us | 0.55 |
| rfft 1048576 | 4.41 ms | 4.35 ms | 0.99 |
| rfft 65536 | 200.7 us | 187.9 us | 0.94 |
| rfft2 1024x1024 | 2.58 ms | 2.73 ms | 1.06 |
| rfft2 256x256 | 122.8 us | 141.6 us | 1.15 |
| rfftfreq 1000000 | 235.6 us | 52.9 us | 0.22 |
| rfftn 64x64x64 | 673.4 us | 707.7 us | 1.05 |

## linalg

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| cholesky 256 | 947.3 us | 709.6 us | 0.75 |
| cholesky 512 | 8.34 ms | 3.92 ms | 0.47 |
| cholesky 64 | 17.8 us | 11.5 us | 0.65 |
| det 256 | 1.34 ms | 551.9 us | 0.41 |
| det 512 | 10.64 ms | 3.27 ms | 0.31 |
| det 64 | 26.3 us | 19.2 us | 0.73 |
| dot 256 | 3.46 ms | 347.0 us | 0.10 |
| dot vectors 1000000 | 364.1 us | 190.2 us | 0.52 |
| eig 128 | 2.03 ms | 1.66 ms | 0.81 |
| eig 256 | 14.61 ms | 7.74 ms | 0.53 |
| eig 64 | 305.1 us | 252.5 us | 0.83 |
| eigh 128 | 1.10 ms | 696.7 us | 0.63 |
| eigh 256 | 7.74 ms | 4.46 ms | 0.58 |
| eigh 512 | 61.64 ms | 30.80 ms | 0.50 |
| eigh 64 | 156.0 us | 136.9 us | 0.88 |
| eigvals 128 | 978.2 us | 754.5 us | 0.77 |
| eigvalsh 256 | 2.74 ms | 2.25 ms | 0.82 |
| einsum i,i-> 1000000 | 188.5 us | 209.4 us | 1.11 |
| einsum i,j->ij 1000 | 238.8 us | 59.3 us | 0.25 |
| einsum ij,j->i 1000x1000 | 190.0 us | 216.3 us | 1.14 |
| einsum ij,jk->ik 128 | 311.8 us | 139.6 us | 0.45 |
| einsum ij,jk->ik 256 | 2.39 ms | 390.1 us | 0.16 |
| einsum ij->j 1000x1000 | 186.7 us | 73.9 us | 0.40 |
| einsum trace ii 1000 | 1.3 us | 673 ns | 0.52 |
| inner vectors 1000000 | 361.8 us | 195.1 us | 0.54 |
| inv 128 | 709.4 us | 337.0 us | 0.48 |
| inv 256 | 5.18 ms | 1.94 ms | 0.38 |
| inv 512 | 40.84 ms | 12.57 ms | 0.31 |
| inv 64 | 92.7 us | 49.0 us | 0.53 |
| kron 32x32 | 448.0 us | 66.7 us | 0.15 |
| lstsq 1000x100 | 3.84 ms | 1.91 ms | 0.50 |
| lstsq 200x50 | 257.7 us | 255.2 us | 0.99 |
| matmul 1024 | 211.97 ms | 14.45 ms | 0.07 |
| matmul 128 | 391.4 us | 133.8 us | 0.34 |
| matmul 256 | 3.42 ms | 329.3 us | 0.10 |
| matmul 512 | 26.89 ms | 1.89 ms | 0.07 |
| matmul 64 | 50.0 us | 11.5 us | 0.23 |
| matmul f32 256 | 3.41 ms | 206.8 us | 0.06 |
| matmul matrix-vector 1000x1000 | 353.3 us | 525.6 us | 1.49 |
| matrix_power 256 ^5 | 10.56 ms | 1.04 ms | 0.10 |
| matrix_power 64 ^8 | 151.2 us | 36.2 us | 0.24 |
| matrix_rank 128 | 707.5 us | 448.8 us | 0.63 |
| norm 1000 | 1.0 us | 168 ns | 0.16 |
| norm 100000 | 36.6 us | 15.7 us | 0.43 |
| norm 1000000 | 359.4 us | 148.0 us | 0.41 |
| norm matrix 1-norm 1000x1000 | 186.0 us | 185.8 us | 1.00 |
| norm matrix 2-norm 256x256 | 8.21 ms | 3.68 ms | 0.45 |
| norm matrix 256x256 | 23.9 us | 8.1 us | 0.34 |
| outer 1000 | 316.2 us | 60.1 us | 0.19 |
| pinv 128 | 3.27 ms | 1.38 ms | 0.42 |
| pinv 256 | 31.22 ms | 8.98 ms | 0.29 |
| pinv 64 | 378.1 us | 260.9 us | 0.69 |
| qr 256 | 6.65 ms | 2.90 ms | 0.44 |
| qr 512 | 55.89 ms | 23.23 ms | 0.42 |
| qr 64 | 88.4 us | 56.6 us | 0.64 |
| slogdet 256 | 1.34 ms | 556.0 us | 0.41 |
| solve 1024 | 77.77 ms | 23.08 ms | 0.30 |
| solve 128 | 189.0 us | 118.3 us | 0.63 |
| solve 256 | 1.37 ms | 595.8 us | 0.43 |
| solve 512 | 10.81 ms | 3.47 ms | 0.32 |
| solve 64 | 28.2 us | 22.2 us | 0.79 |
| svd 128 | 2.01 ms | 1.32 ms | 0.66 |
| svd 256 | 17.80 ms | 8.27 ms | 0.46 |
| svd 64 | 311.0 us | 238.7 us | 0.77 |
| svdvals 256 | 8.23 ms | 3.66 ms | 0.44 |
| svdvals 512 | 68.83 ms | 25.81 ms | 0.38 |
| tensordot axes=1 256 | 3.53 ms | 349.3 us | 0.10 |
| trace 1000x1000 | 1.1 us | 1.4 us | 1.27 |
| vdot vectors 1000000 | 356.5 us | 191.2 us | 0.54 |

## logic

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| all 100000 | 8.6 us | 10.2 us | 1.19 |
| all 1000000 | 85.4 us | 102.2 us | 1.20 |
| allclose 100000 | 109.3 us | 95.9 us | 0.88 |
| allclose 1000000 | 1.59 ms | 966.8 us | 0.61 |
| array_equal 100000 | 8.8 us | 8.7 us | 1.00 |
| array_equal 1000000 | 84.9 us | 73.5 us | 0.87 |
| equal 1000 | 312 ns | 138 ns | 0.44 |
| equal 100000 | 11.2 us | 12.1 us | 1.08 |
| equal 1000000 | 103.5 us | 122.2 us | 1.18 |
| greater 1000 | 306 ns | 132 ns | 0.43 |
| greater 100000 | 11.3 us | 12.1 us | 1.07 |
| greater 1000000 | 121.0 us | 122.7 us | 1.01 |
| isclose 100000 | 120.1 us | 77.8 us | 0.65 |
| isclose 1000000 | 2.06 ms | 770.5 us | 0.37 |
| isfinite 1000 | 308 ns | 120 ns | 0.39 |
| isfinite 100000 | 7.8 us | 9.7 us | 1.24 |
| isfinite 1000000 | 76.9 us | 95.8 us | 1.25 |
| isinf 1000 | 326 ns | 112 ns | 0.34 |
| isinf 100000 | 8.5 us | 8.9 us | 1.04 |
| isinf 1000000 | 83.6 us | 88.6 us | 1.06 |
| isnan 1000 | 304 ns | 121 ns | 0.40 |
| isnan 100000 | 6.7 us | 9.7 us | 1.44 |
| less_equal 1000 | 297 ns | 132 ns | 0.44 |
| less_equal 100000 | 11.3 us | 12.1 us | 1.07 |
| less_equal 1000000 | 102.7 us | 122.2 us | 1.19 |
| logical_and 1000 | 276 ns | 47 ns | 0.17 |
| logical_and 100000 | 1.9 us | 1.2 us | 0.66 |
| logical_and 1000000 | 21.7 us | 21.5 us | 0.99 |
| logical_not 1000 | 244 ns | 32 ns | 0.13 |
| logical_not 100000 | 1.4 us | 859 ns | 0.59 |
| logical_not 1000000 | 14.0 us | 13.2 us | 0.94 |
| logical_or 1000 | 275 ns | 46 ns | 0.17 |
| logical_or 100000 | 1.7 us | 1.3 us | 0.77 |
| logical_or 1000000 | 21.7 us | 22.0 us | 1.01 |
| logical_xor 1000 | 248 ns | 46 ns | 0.19 |
| logical_xor 100000 | 1.4 us | 1.2 us | 0.82 |
| logical_xor 1000000 | 21.2 us | 21.1 us | 0.99 |
| nan_to_num 1000000 | 903.8 us | 379.3 us | 0.42 |
| not_equal 1000 | 318 ns | 132 ns | 0.41 |
| not_equal 100000 | 11.2 us | 12.1 us | 1.08 |
| not_equal 1000000 | 104.2 us | 126.1 us | 1.21 |
| where 3 arrays 1000000 | 358.1 us | 249.8 us | 0.70 |

## ma

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| absolute 1000000 masked | 653.2 us | 310.7 us | 0.48 |
| add 100000 masked | 72.6 us | 16.5 us | 0.23 |
| add 1000000 masked | 684.1 us | 165.5 us | 0.24 |
| anom 1000000 masked | 1.75 ms | 1.28 ms | 0.73 |
| argmax 1000000 masked | 561.2 us | 278.3 us | 0.50 |
| average 1000000 masked | 979.8 us | 384.6 us | 0.39 |
| compressed 1000000 masked | 633.8 us | 492.6 us | 0.78 |
| concatenate 1000000 masked | 235.8 us | 362.7 us | 1.54 |
| count 1000000 masked | 190.8 us | 120.6 us | 0.63 |
| cumsum 1000000 masked | 5.30 ms | 606.4 us | 0.11 |
| divide 1000000 masked | 1.96 ms | 1.37 ms | 0.70 |
| exp 1000000 masked | 988.0 us | 750.7 us | 0.76 |
| filled 1000000 masked | 477.5 us | 204.4 us | 0.43 |
| floor 1000000 masked | 650.7 us | 295.6 us | 0.45 |
| greater 1000000 masked | 498.4 us | 376.1 us | 0.75 |
| log 1000000 masked | 2.90 ms | 2.47 ms | 0.85 |
| masked_greater 1000000 | 3.14 ms | 997.4 us | 0.32 |
| masked_invalid 1000000 | 3.18 ms | 229.1 us | 0.07 |
| max 1000000 masked | 554.1 us | 276.8 us | 0.50 |
| maximum 1000000 masked | 2.02 ms | 2.38 ms | 1.18 |
| mean 100000 masked | 83.2 us | 33.9 us | 0.41 |
| mean 1000000 masked | 800.2 us | 368.8 us | 0.46 |
| mean axis1 1000x1000 masked | 850.0 us | 384.5 us | 0.45 |
| median 1000000 masked | 7.40 ms | 1.34 ms | 0.18 |
| min 1000000 masked | 553.8 us | 276.9 us | 0.50 |
| multiply 1000000 masked | 692.9 us | 161.9 us | 0.23 |
| ptp 1000000 masked | 1.10 ms | 555.2 us | 0.50 |
| sin 1000000 masked | 6.78 ms | 6.29 ms | 0.93 |
| sort 1000000 masked | 22.90 ms | 3.15 ms | 0.14 |
| sqrt 100000 masked | 234.3 us | 101.7 us | 0.43 |
| sqrt 1000000 masked | 2.41 ms | 1.03 ms | 0.43 |
| std 1000000 masked | 3.09 ms | 1.79 ms | 0.58 |
| std axis0 1000x1000 masked | 2.95 ms | 2.71 ms | 0.92 |
| subtract 1000000 masked | 698.7 us | 163.9 us | 0.23 |
| sum 100000 masked | 61.5 us | 24.8 us | 0.40 |
| sum 1000000 masked | 599.4 us | 262.0 us | 0.44 |
| sum axis0 1000x1000 masked | 588.9 us | 630.7 us | 1.07 |
| var 100000 masked | 347.2 us | 118.0 us | 0.34 |
| var 1000000 masked | 3.14 ms | 1.67 ms | 0.53 |

## manipulation

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| append 2x1000000 | 191.3 us | 239.0 us | 1.25 |
| boolean mask 1000000 | 576.9 us | 418.2 us | 0.72 |
| broadcast_to copy 1000 -> 1000x1000 | 58.6 us | 54.7 us | 0.93 |
| column_stack 2x100000 | 34.4 us | 27.8 us | 0.81 |
| concatenate 2x1000 | 488 ns | 109 ns | 0.22 |
| concatenate 2x1000000 | 189.3 us | 230.9 us | 1.22 |
| concatenate axis0 2x256x256 | 12.4 us | 12.0 us | 0.97 |
| concatenate axis1 2x256x256 | 14.2 us | 10.8 us | 0.76 |
| extract 1000000 | 390.9 us | 434.2 us | 1.11 |
| flatnonzero 1000000 | 2.00 ms | 382.4 us | 0.19 |
| flatten transposed 1000x1000 | 430.4 us | 379.2 us | 0.88 |
| flip 1000000 | 194.6 us | 116.8 us | 0.60 |
| flipud copy 1000x1000 | 106.1 us | 120.4 us | 1.13 |
| hstack 2x256x256 | 14.9 us | 11.0 us | 0.73 |
| nonzero 1000000 | 2.00 ms | 382.0 us | 0.19 |
| pad constant 100000 | 16.1 us | 10.6 us | 0.66 |
| pad edge 256x256 | 18.4 us | 7.2 us | 0.39 |
| pad reflect 100000 | 16.6 us | 11.0 us | 0.66 |
| repeat 100000 x 5 | 110.9 us | 102.1 us | 0.92 |
| repeat axis0 256x256 x 3 | 15.2 us | 16.2 us | 1.06 |
| repeat axis1 256x256 x 3 | 53.5 us | 54.9 us | 1.03 |
| reshape copy 1000x1000 -> 500x2000 | 428.0 us | 381.8 us | 0.89 |
| resize 100000 -> 300000 | 31.3 us | 30.0 us | 0.96 |
| roll 100000 | 13.9 us | 10.2 us | 0.73 |
| roll 1000000 | 99.8 us | 115.0 us | 1.15 |
| roll axis1 1000x1000 | 112.9 us | 113.5 us | 1.01 |
| rot90 copy 1000x1000 | 428.3 us | 298.9 us | 0.70 |
| stack 2x100000 | 21.1 us | 20.9 us | 0.99 |
| stack 2x1000000 | 191.0 us | 206.2 us | 1.08 |
| swapaxes copy 1000x1000 | 425.5 us | 295.9 us | 0.70 |
| take 100000 of 1000000 | 65.5 us | 95.9 us | 1.46 |
| take 100000 of 1000000 axis0 1000x1000 | 48.77 ms | 48.81 ms | 1.00 |
| take_along_axis 256x256 | 120.8 us | 37.9 us | 0.31 |
| tile 1000 x 100 | 6.3 us | 4.8 us | 0.77 |
| tile 256x256 x (2,2) | 36.3 us | 40.6 us | 1.12 |
| transpose copy 1000x1000 | 431.4 us | 380.4 us | 0.88 |
| transpose copy 1024x1024 | 4.82 ms | 853.0 us | 0.18 |
| transpose copy 256x256 | 58.6 us | 26.3 us | 0.45 |
| transpose copy 64x64 | 1.1 us | 1.4 us | 1.26 |
| tril 1000x1000 | 619.8 us | 83.7 us | 0.14 |
| triu 1000x1000 | 619.0 us | 83.7 us | 0.14 |
| vstack 2x256x256 | 13.1 us | 11.8 us | 0.90 |
| where 1000 | 1.4 us | 296 ns | 0.21 |
| where 100000 | 38.3 us | 20.7 us | 0.54 |
| where 1000000 | 392.5 us | 213.6 us | 0.54 |

## nanfuncs

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| nanargmax 1000 | 4.0 us | 508 ns | 0.13 |
| nanargmax 100000 | 52.5 us | 52.0 us | 0.99 |
| nanargmax 1000000 | 514.4 us | 510.2 us | 0.99 |
| nanargmin 1000 | 4.0 us | 506 ns | 0.13 |
| nanargmin 100000 | 52.5 us | 51.4 us | 0.98 |
| nanargmin 1000000 | 504.9 us | 512.7 us | 1.02 |
| nancumsum 1000 | 4.7 us | 612 ns | 0.13 |
| nancumsum 100000 | 258.3 us | 56.4 us | 0.22 |
| nancumsum 1000000 | 2.60 ms | 564.7 us | 0.22 |
| nanmax 1000 | 1.6 us | 66 ns | 0.04 |
| nanmax 100000 | 6.0 us | 4.7 us | 0.78 |
| nanmax 1000000 | 54.7 us | 49.6 us | 0.91 |
| nanmax axis1 1000x1000 | 144.5 us | 202.5 us | 1.40 |
| nanmean 1000 | 5.6 us | 605 ns | 0.11 |
| nanmean 100000 | 79.9 us | 39.0 us | 0.49 |
| nanmean 1000000 | 717.6 us | 443.2 us | 0.62 |
| nanmean axis0 1000x1000 | 702.1 us | 448.8 us | 0.64 |
| nanmean axis1 1000x1000 | 738.5 us | 410.1 us | 0.56 |
| nanmedian 1000 | 8.7 us | 2.9 us | 0.33 |
| nanmedian 100000 | 298.3 us | 129.3 us | 0.43 |
| nanmedian 1000000 | 2.63 ms | 2.14 ms | 0.81 |
| nanmin 1000 | 1.6 us | 67 ns | 0.04 |
| nanmin 100000 | 5.9 us | 4.6 us | 0.78 |
| nanmin 1000000 | 54.8 us | 49.0 us | 0.89 |
| nanpercentile 100000 | 575.7 us | 141.3 us | 0.25 |
| nanprod 1000 | 3.1 us | 760 ns | 0.25 |
| nanprod 100000 | 98.7 us | 74.7 us | 0.76 |
| nanprod 1000000 | 978.8 us | 731.9 us | 0.75 |
| nanstd 1000 | 12.9 us | 1.4 us | 0.11 |
| nanstd 100000 | 173.2 us | 80.2 us | 0.46 |
| nanstd 1000000 | 1.60 ms | 1.87 ms | 1.17 |
| nanstd axis0 1000x1000 | 1.62 ms | 263.9 us | 0.16 |
| nansum 1000 | 2.6 us | 254 ns | 0.10 |
| nansum 100000 | 57.7 us | 25.9 us | 0.45 |
| nansum 1000000 | 523.2 us | 249.7 us | 0.48 |
| nansum axis0 1000x1000 | 516.5 us | 288.3 us | 0.56 |
| nansum axis1 1000x1000 | 538.3 us | 273.1 us | 0.51 |
| nanvar 1000 | 12.4 us | 1.3 us | 0.11 |
| nanvar 100000 | 172.0 us | 79.8 us | 0.46 |
| nanvar 1000000 | 1.60 ms | 1.74 ms | 1.09 |

## numerics

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| convolve 10000 x 10000 full | 35.38 ms | 4.80 ms | 0.14 |
| convolve 100000 x 101 same | 2.68 ms | 478.0 us | 0.18 |
| convolve 100000 x 6 full | 73.9 us | 50.0 us | 0.68 |
| correlate 100000 x 101 same | 2.75 ms | 482.2 us | 0.18 |
| correlate 100000 x 101 valid | 2.72 ms | 480.5 us | 0.18 |
| interp 100000 in 1000 | 836.8 us | 918.0 us | 1.10 |
| trapezoid 1000000 | 490.4 us | 281.5 us | 0.57 |

## polynomial

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| Chebyshev call deg 5, 100000 | 237.0 us | 100.3 us | 0.42 |
| Chebyshev call deg 5, 1000000 | 7.10 ms | 1.05 ms | 0.15 |
| Hermite call deg 5, 100000 | 268.1 us | 93.6 us | 0.35 |
| Legendre call deg 5, 100000 | 320.8 us | 116.6 us | 0.36 |
| Polynomial call deg 5, 100000 | 176.5 us | 50.1 us | 0.28 |
| Polynomial call deg 5, 1000000 | 2.29 ms | 632.2 us | 0.28 |
| chebfit deg 10, 1000 | 104.8 us | 88.6 us | 0.85 |
| chebfit deg 5, 10000 | 358.3 us | 362.8 us | 1.01 |
| chebval deg 20, 100000 | 945.3 us | 294.2 us | 0.31 |
| chebvander deg 10, 100000 | 504.7 us | 390.8 us | 0.77 |
| hermval deg 20, 100000 | 1.09 ms | 304.7 us | 0.28 |
| legval deg 20, 100000 | 1.38 ms | 374.5 us | 0.27 |
| polyder deg 100 | 2.1 us | 136 ns | 0.07 |
| polydiv deg 100 by deg 20 | 522.6 us | 880 ns | 0.00 |
| polyfit deg 10, 100000 | 12.04 ms | 7.41 ms | 0.62 |
| polyfit deg 3, 1000 | 54.8 us | 26.6 us | 0.49 |
| polyfit deg 5, 10000 | 638.9 us | 275.6 us | 0.43 |
| polyint deg 100 | 2.1 us | 176 ns | 0.08 |
| polymul deg 100 x deg 100 | 14.3 us | 976 ns | 0.07 |
| polynomial.polyfit deg 5, 10000 | 352.6 us | 363.2 us | 1.03 |
| polynomial.polyval deg 20, 100000 | 563.3 us | 165.9 us | 0.29 |
| polynomial.polyvander deg 10, 100000 | 300.6 us | 358.1 us | 1.19 |
| polyval deg 20, 100000 | 655.2 us | 602.2 us | 0.92 |
| polyval deg 20, 1000000 | 6.20 ms | 5.97 ms | 0.96 |
| polyval deg 5, 1000 | 6.0 us | 1.2 us | 0.20 |
| polyval deg 5, 100000 | 197.3 us | 111.6 us | 0.57 |
| polyval deg 5, 1000000 | 1.88 ms | 1.11 ms | 0.59 |
| roots deg 100 | 1.73 ms | 2.06 ms | 1.19 |
| roots deg 20 | 39.3 us | 31.4 us | 0.80 |
| roots deg 50 | 211.0 us | 177.2 us | 0.84 |

## random

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| RandomState beta 1000000 | 36.95 ms | 31.60 ms | 0.86 |
| RandomState binomial 1000000 | 20.60 ms | 19.59 ms | 0.95 |
| RandomState exponential 1000000 | 7.16 ms | 5.91 ms | 0.83 |
| RandomState gamma 1000000 | 18.54 ms | 15.41 ms | 0.83 |
| RandomState normal 1000000 | 10.13 ms | 8.58 ms | 0.85 |
| RandomState permutation 100000 | 899.5 us | 513.3 us | 0.57 |
| RandomState poisson 1000000 | 35.85 ms | 40.14 ms | 1.12 |
| RandomState rand 1000 | 3.3 us | 2.3 us | 0.69 |
| RandomState rand 1000000 | 2.95 ms | 2.25 ms | 0.76 |
| RandomState randint 1000000 | 2.50 ms | 1.79 ms | 0.71 |
| RandomState randn 1000000 | 9.48 ms | 8.24 ms | 0.87 |
| RandomState shuffle 100000 | 880.8 us | 696.4 us | 0.79 |
| RandomState uniform 1000000 | 3.49 ms | 2.26 ms | 0.65 |
| default_rng beta 1000 | 27.9 us | 21.2 us | 0.76 |
| default_rng beta 100000 | 2.70 ms | 2.11 ms | 0.78 |
| default_rng beta 1000000 | 27.07 ms | 21.04 ms | 0.78 |
| default_rng binomial n 10 1000 | 20.1 us | 19.6 us | 0.98 |
| default_rng binomial n 10 100000 | 1.97 ms | 1.96 ms | 1.00 |
| default_rng binomial n 10 1000000 | 19.69 ms | 19.60 ms | 1.00 |
| default_rng binomial n 1000 1000 | 25.2 us | 33.1 us | 1.31 |
| default_rng binomial n 1000 100000 | 2.48 ms | 3.31 ms | 1.34 |
| default_rng binomial n 1000 1000000 | 24.81 ms | 32.69 ms | 1.32 |
| default_rng chisquare 1000000 | 13.99 ms | 11.48 ms | 0.82 |
| default_rng choice weighted 100000 of 100 | 2.78 ms | 439.8 us | 0.16 |
| default_rng choice with replacement 100000 of 1000 | 162.2 us | 117.0 us | 0.72 |
| default_rng choice without replacement 1000 of 1000000 | 11.8 us | 6.6 us | 0.56 |
| default_rng exponential 1000 | 4.2 us | 2.1 us | 0.51 |
| default_rng exponential 100000 | 376.8 us | 206.6 us | 0.55 |
| default_rng exponential 1000000 | 3.77 ms | 2.07 ms | 0.55 |
| default_rng gamma 1000 | 14.6 us | 11.5 us | 0.78 |
| default_rng gamma 100000 | 1.40 ms | 1.14 ms | 0.82 |
| default_rng gamma 1000000 | 14.10 ms | 11.48 ms | 0.81 |
| default_rng geometric 1000000 | 7.64 ms | 5.56 ms | 0.73 |
| default_rng gumbel 1000000 | 9.36 ms | 7.51 ms | 0.80 |
| default_rng hypergeometric 1000000 | 47.25 ms | 44.70 ms | 0.95 |
| default_rng integers 1000 | 3.5 us | 1.2 us | 0.35 |
| default_rng integers 100000 | 161.0 us | 117.2 us | 0.73 |
| default_rng integers 1000000 | 1.59 ms | 1.16 ms | 0.73 |
| default_rng laplace 1000000 | 10.55 ms | 4.72 ms | 0.45 |
| default_rng logistic 1000000 | 5.49 ms | 4.93 ms | 0.90 |
| default_rng lognormal 1000 | 11.5 us | 8.9 us | 0.77 |
| default_rng lognormal 100000 | 1.11 ms | 889.1 us | 0.80 |
| default_rng lognormal 1000000 | 11.09 ms | 8.99 ms | 0.81 |
| default_rng negative_binomial 1000000 | 47.16 ms | 34.49 ms | 0.73 |
| default_rng normal 1000 | 8.4 us | 5.5 us | 0.66 |
| default_rng normal 100000 | 814.2 us | 550.4 us | 0.68 |
| default_rng normal 1000000 | 8.41 ms | 5.50 ms | 0.65 |
| default_rng pareto 1000000 | 11.53 ms | 9.74 ms | 0.84 |
| default_rng permutation 100000 | 773.2 us | 532.1 us | 0.69 |
| default_rng permutation 1000000 | 7.46 ms | 5.16 ms | 0.69 |
| default_rng poisson lam 100 1000 | 23.1 us | 22.8 us | 0.99 |
| default_rng poisson lam 100 100000 | 2.24 ms | 2.27 ms | 1.01 |
| default_rng poisson lam 100 1000000 | 22.61 ms | 22.77 ms | 1.01 |
| default_rng poisson lam 5 1000 | 31.1 us | 23.0 us | 0.74 |
| default_rng poisson lam 5 100000 | 3.06 ms | 2.31 ms | 0.75 |
| default_rng poisson lam 5 1000000 | 30.73 ms | 22.61 ms | 0.74 |
| default_rng random 1000 | 2.8 us | 1.1 us | 0.39 |
| default_rng random 100000 | 242.2 us | 107.0 us | 0.44 |
| default_rng random 1000000 | 2.40 ms | 1.08 ms | 0.45 |
| default_rng random float32 1000000 | 1.27 ms | 701.3 us | 0.55 |
| default_rng rayleigh 1000000 | 4.11 ms | 2.25 ms | 0.55 |
| default_rng shuffle 100000 | 750.1 us | 529.8 us | 0.71 |
| default_rng shuffle 1000000 | 7.43 ms | 5.08 ms | 0.68 |
| default_rng standard_cauchy 1000000 | 15.50 ms | 10.73 ms | 0.69 |
| default_rng standard_exponential 1000 | 3.7 us | 2.1 us | 0.56 |
| default_rng standard_exponential 100000 | 327.6 us | 202.9 us | 0.62 |
| default_rng standard_exponential 1000000 | 3.28 ms | 2.05 ms | 0.63 |
| default_rng standard_gamma 1000000 | 24.93 ms | 22.72 ms | 0.91 |
| default_rng standard_normal 1000 | 7.6 us | 5.4 us | 0.71 |
| default_rng standard_normal 100000 | 719.0 us | 539.2 us | 0.75 |
| default_rng standard_normal 1000000 | 7.16 ms | 5.18 ms | 0.72 |
| default_rng standard_normal float32 1000000 | 6.99 ms | 5.92 ms | 0.85 |
| default_rng standard_t 1000000 | 21.31 ms | 16.74 ms | 0.79 |
| default_rng uniform 1000 | 3.4 us | 1.2 us | 0.35 |
| default_rng uniform 100000 | 250.9 us | 116.3 us | 0.46 |
| default_rng uniform 1000000 | 2.52 ms | 1.16 ms | 0.46 |
| default_rng weibull 1000000 | 9.76 ms | 8.71 ms | 0.89 |

## reductions

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| any 1000 | 887 ns | 208 ns | 0.23 |
| any 100000 | 8.2 us | 10.2 us | 1.25 |
| any 1000000 | 85.5 us | 102.9 us | 1.20 |
| argmax 1000 | 180 ns | 109 ns | 0.61 |
| argmax 100000 | 6.5 us | 7.1 us | 1.10 |
| argmax 1000000 | 64.5 us | 70.6 us | 1.09 |
| argmax axis1 1000x1000 | 71.2 us | 160.9 us | 2.26 |
| argmax axis1 256x256 | 5.3 us | 12.4 us | 2.31 |
| argmax int64 100000 | 5.0 us | 5.1 us | 1.03 |
| argmax int64 1000000 | 55.2 us | 51.4 us | 0.93 |
| argmin 1000 | 184 ns | 108 ns | 0.59 |
| argmin 100000 | 6.6 us | 7.0 us | 1.07 |
| argmin 1000000 | 63.5 us | 70.0 us | 1.10 |
| argmin axis0 1000x1000 | 500.2 us | 124.4 us | 0.25 |
| argmin axis0 256x256 | 69.4 us | 8.3 us | 0.12 |
| average 1000 | 1.7 us | 88 ns | 0.05 |
| average 100000 | 13.7 us | 5.3 us | 0.39 |
| average 1000000 | 106.5 us | 53.2 us | 0.50 |
| average weighted 1000000 | 385.3 us | 489.5 us | 1.27 |
| count_nonzero 1000 | 474 ns | 109 ns | 0.23 |
| count_nonzero 100000 | 30.2 us | 14.3 us | 0.47 |
| count_nonzero 1000000 | 291.2 us | 148.4 us | 0.51 |
| cumprod 1000 | 2.6 us | 592 ns | 0.23 |
| cumprod 100000 | 212.3 us | 54.6 us | 0.26 |
| cumprod 1000000 | 2.12 ms | 557.1 us | 0.26 |
| cumsum 1000 | 2.6 us | 412 ns | 0.16 |
| cumsum 100000 | 214.2 us | 36.9 us | 0.17 |
| cumsum 1000000 | 2.19 ms | 372.7 us | 0.17 |
| cumsum axis0 1000x1000 | 2.16 ms | 1.58 ms | 0.73 |
| cumsum axis0 256x256 | 500.2 us | 94.6 us | 0.19 |
| cumsum axis1 1000x1000 | 2.14 ms | 725.0 us | 0.34 |
| cumsum axis1 256x256 | 140.4 us | 44.1 us | 0.31 |
| cumsum f32 100000 | 215.9 us | 37.1 us | 0.17 |
| cumsum f32 1000000 | 2.14 ms | 374.6 us | 0.18 |
| cumsum int64 100000 | 21.1 us | 18.9 us | 0.90 |
| cumsum int64 1000000 | 206.9 us | 186.4 us | 0.90 |
| diff 1000 | 1.2 us | 188 ns | 0.16 |
| diff 100000 | 11.9 us | 10.9 us | 0.92 |
| diff 1000000 | 111.3 us | 98.7 us | 0.89 |
| diff n=2 1000000 | 209.1 us | 205.9 us | 0.98 |
| max 1000 | 412 ns | 104 ns | 0.25 |
| max 100000 | 5.1 us | 7.2 us | 1.40 |
| max 1000000 | 52.8 us | 71.4 us | 1.35 |
| max axis0 1000x1000 | 101.3 us | 75.8 us | 0.75 |
| max axis0 256x256 | 9.6 us | 4.8 us | 0.50 |
| max axis1 1000x1000 | 99.1 us | 82.3 us | 0.83 |
| max axis1 256x256 | 14.8 us | 5.9 us | 0.40 |
| max f32 100000 | 2.6 us | 3.8 us | 1.44 |
| max f32 1000000 | 27.4 us | 38.6 us | 1.41 |
| max int64 100000 | 4.3 us | 5.1 us | 1.19 |
| max int64 1000000 | 53.7 us | 52.1 us | 0.97 |
| mean 1000 | 1.2 us | 61 ns | 0.05 |
| mean 100000 | 13.2 us | 5.4 us | 0.41 |
| mean 1000000 | 105.3 us | 52.2 us | 0.50 |
| mean axis0 1000x1000 | 77.7 us | 75.4 us | 0.97 |
| mean axis0 256x256 | 8.7 us | 4.0 us | 0.46 |
| mean axis1 1000x1000 | 115.0 us | 51.5 us | 0.45 |
| mean axis1 256x256 | 10.7 us | 2.8 us | 0.26 |
| median 1000 | 5.9 us | 3.2 us | 0.55 |
| median 100000 | 84.2 us | 88.0 us | 1.05 |
| median axis1 1000x1000 | 2.00 ms | 920.3 us | 0.46 |
| median axis1 256x256 | 83.9 us | 138.3 us | 1.65 |
| min 1000 | 402 ns | 104 ns | 0.26 |
| min 100000 | 5.2 us | 7.2 us | 1.39 |
| min 1000000 | 53.5 us | 72.4 us | 1.35 |
| min axis0 1000x1000 | 101.6 us | 75.2 us | 0.74 |
| min axis0 256x256 | 9.6 us | 4.8 us | 0.50 |
| prod 1000 | 871 ns | 549 ns | 0.63 |
| prod 100000 | 53.8 us | 54.4 us | 1.01 |
| prod 1000000 | 533.5 us | 564.2 us | 1.06 |
| ptp 1000 | 1.4 us | 401 ns | 0.29 |
| ptp 100000 | 10.9 us | 14.4 us | 1.32 |
| ptp 1000000 | 104.2 us | 139.6 us | 1.34 |
| ptp axis0 1000x1000 | 203.2 us | 148.0 us | 0.73 |
| ptp axis0 256x256 | 19.7 us | 9.6 us | 0.49 |
| std 1000 | 4.5 us | 146 ns | 0.03 |
| std 100000 | 47.1 us | 12.1 us | 0.26 |
| std 1000000 | 416.9 us | 116.7 us | 0.28 |
| std axis0 1000x1000 | 438.7 us | 182.8 us | 0.42 |
| std axis0 256x256 | 38.5 us | 12.1 us | 0.31 |
| std axis1 1000x1000 | 570.8 us | 120.6 us | 0.21 |
| std axis1 256x256 | 43.1 us | 8.6 us | 0.20 |
| sum 1000 | 454 ns | 58 ns | 0.13 |
| sum 100000 | 12.4 us | 5.3 us | 0.43 |
| sum 1000000 | 104.3 us | 60.2 us | 0.58 |
| sum axis0 1000x1000 | 77.1 us | 73.2 us | 0.95 |
| sum axis0 256x256 | 7.6 us | 3.9 us | 0.51 |
| sum axis1 1000x1000 | 115.3 us | 52.0 us | 0.45 |
| sum axis1 256x256 | 9.6 us | 2.7 us | 0.29 |
| sum c128 100000 | 14.2 us | 10.7 us | 0.75 |
| sum c128 1000000 | 138.5 us | 107.7 us | 0.78 |
| sum f32 100000 | 12.2 us | 3.4 us | 0.27 |
| sum f32 1000000 | 102.9 us | 35.8 us | 0.35 |
| sum int64 100000 | 9.6 us | 4.4 us | 0.45 |
| sum int64 1000000 | 93.7 us | 51.3 us | 0.55 |
| var 1000 | 4.2 us | 316 ns | 0.08 |
| var 100000 | 46.9 us | 33.4 us | 0.71 |
| var 1000000 | 415.0 us | 347.8 us | 0.84 |
| var axis0 1000x1000 | 437.1 us | 379.8 us | 0.87 |
| var axis0 256x256 | 37.8 us | 23.2 us | 0.61 |
| var axis1 1000x1000 | 577.6 us | 322.6 us | 0.56 |
| var axis1 256x256 | 43.1 us | 20.8 us | 0.48 |

## sets

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| intersect1d 100000 | 2.18 ms | 1.58 ms | 0.72 |
| isin 100000 in 1000 | 175.7 us | 66.7 us | 0.38 |
| isin 1000000 in 1000 | 1.73 ms | 610.7 us | 0.35 |
| isin floats 100000 in 1000 | 686.1 us | 77.8 us | 0.11 |
| isin invert 100000 in 1000 | 175.3 us | 67.1 us | 0.38 |
| setdiff1d 100000 | 2.19 ms | 1.18 ms | 0.54 |
| setxor1d 100000 | 2.18 ms | 1.46 ms | 0.67 |
| union1d 100000 | 2.35 ms | 1.52 ms | 0.65 |
| unique 1000000 ints | 10.05 ms | 1.03 ms | 0.10 |
| unique_all 100000 ints | 1.27 ms | 105.1 us | 0.08 |
| unique_counts 100000 ints | 278.3 us | 41.2 us | 0.15 |
| unique_inverse 100000 ints | 561.1 us | 69.1 us | 0.12 |
| unique_values 100000 ints | 1.00 ms | 41.5 us | 0.04 |

## sorting

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| argpartition 1000000 | 1.00 ms | 898.1 us | 0.90 |
| argsort 1000 | 5.4 us | 3.0 us | 0.55 |
| argsort 100000 | 442.7 us | 283.9 us | 0.64 |
| argsort 1000000 | 4.79 ms | 998.8 us | 0.21 |
| argsort axis1 256x256 | 173.0 us | 246.6 us | 1.43 |
| argsort int64 100000 | 255.1 us | 85.4 us | 0.33 |
| argsort int64 1000000 | 1.88 ms | 856.6 us | 0.45 |
| argsort presorted 1000000 | 1.20 ms | 375.7 us | 0.31 |
| argsort random 1000000 | 2.31 ms | 2.51 ms | 1.08 |
| lexsort 2 keys 100000 | 1.04 ms | 882.7 us | 0.85 |
| partition 100000 | 86.8 us | 76.1 us | 0.88 |
| partition 1000000 | 784.9 us | 255.4 us | 0.33 |
| searchsorted 1000 in 100000 | 12.1 us | 9.2 us | 0.76 |
| searchsorted 100000 in 1000000 | 1.31 ms | 1.06 ms | 0.81 |
| searchsorted right 100000 in 1000000 | 1.38 ms | 1.04 ms | 0.75 |
| sort 1000 | 2.0 us | 3.7 us | 1.87 |
| sort 100000 | 100.6 us | 74.7 us | 0.74 |
| sort 1000000 | 908.0 us | 249.1 us | 0.27 |
| sort axis0 1000x1000 | 2.58 ms | 2.29 ms | 0.89 |
| sort axis1 1000x1000 | 1.89 ms | 1.12 ms | 0.59 |
| sort f32 100000 | 76.2 us | 90.4 us | 1.19 |
| sort f32 1000000 | 781.8 us | 825.4 us | 1.06 |
| sort int64 100000 | 229.6 us | 47.3 us | 0.21 |
| sort int64 1000000 | 779.0 us | 482.0 us | 0.62 |
| sort presorted 1000000 | 1.02 ms | 223.9 us | 0.22 |
| sort random 1000000 | 1.10 ms | 1.88 ms | 1.71 |
| sort reversed 1000000 | 840.7 us | 224.9 us | 0.27 |
| unique 100000 ints | 1.08 ms | 105.5 us | 0.10 |

## statistics

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| bincount 100000 | 74.0 us | 26.2 us | 0.35 |
| bincount 1000000 | 733.4 us | 263.4 us | 0.36 |
| bincount weighted 1000000 | 797.6 us | 331.1 us | 0.42 |
| corrcoef 100x10000 | 18.49 ms | 5.65 ms | 0.31 |
| corrcoef 10x10000 | 239.5 us | 77.5 us | 0.32 |
| corrcoef two vectors 100000 | 192.6 us | 129.4 us | 0.67 |
| cov 100x10000 | 18.49 ms | 5.47 ms | 0.30 |
| cov 10x10000 | 236.7 us | 80.2 us | 0.34 |
| cov two vectors 100000 | 189.1 us | 127.6 us | 0.67 |
| digitize 100000 into 100 bins | 457.0 us | 247.0 us | 0.54 |
| digitize 1000000 into 100 bins | 4.55 ms | 2.43 ms | 0.54 |
| histogram 1000 100 bins | 21.6 us | 2.4 us | 0.11 |
| histogram 100000 100 bins | 473.2 us | 226.0 us | 0.48 |
| histogram 1000000 100 bins | 4.54 ms | 2.33 ms | 0.51 |
| histogram 1000000 1000 bins | 4.56 ms | 2.34 ms | 0.51 |
| histogram weighted 1000000 100 bins | 4.69 ms | 4.32 ms | 0.92 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.50 ms | 1.14 |
| median 1000000 | 2.01 ms | 831.8 us | 0.41 |
| percentile 1000 | 16.8 us | 2.9 us | 0.17 |
| percentile 100000 | 336.2 us | 102.6 us | 0.31 |
| percentile 1000000 | 3.61 ms | 1.05 ms | 0.29 |
| quantile 3 levels 1000000 | 5.81 ms | 1.08 ms | 0.19 |

## strings

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| strings.add 1000 | 3.8 us | 3.2 us | 0.86 |
| strings.add 100000 | 356.5 us | 315.3 us | 0.88 |
| strings.capitalize 1000 | 105.3 us | 4.2 us | 0.04 |
| strings.capitalize 100000 | 10.50 ms | 408.8 us | 0.04 |
| strings.center 100000 | 477.5 us | 555.0 us | 1.16 |
| strings.count 100000 | 416.4 us | 375.6 us | 0.90 |
| strings.endswith 100000 | 162.8 us | 180.2 us | 1.11 |
| strings.equal 100000 | 133.0 us | 131.5 us | 0.99 |
| strings.find 1000 | 6.2 us | 5.4 us | 0.86 |
| strings.find 100000 | 552.5 us | 534.9 us | 0.97 |
| strings.greater_equal 100000 | 183.8 us | 141.1 us | 0.77 |
| strings.isalnum 100000 | 2.11 ms | 584.3 us | 0.28 |
| strings.isalpha 100000 | 499.2 us | 117.9 us | 0.24 |
| strings.isdigit 100000 | 233.4 us | 112.5 us | 0.48 |
| strings.islower 100000 | 965.6 us | 355.6 us | 0.37 |
| strings.isupper 100000 | 436.7 us | 284.2 us | 0.65 |
| strings.less 100000 | 152.1 us | 140.8 us | 0.93 |
| strings.ljust 100000 | 469.9 us | 395.4 us | 0.84 |
| strings.lower 1000 | 93.5 us | 4.5 us | 0.05 |
| strings.lower 100000 | 9.16 ms | 453.8 us | 0.05 |
| strings.lstrip 100000 | 244.6 us | 226.1 us | 0.92 |
| strings.multiply 100000 | 609.0 us | 461.2 us | 0.76 |
| strings.not_equal 100000 | 163.4 us | 149.7 us | 0.92 |
| strings.replace 1000 | 20.3 us | 13.4 us | 0.66 |
| strings.replace 100000 | 1.45 ms | 1.33 ms | 0.92 |
| strings.rfind 100000 | 294.0 us | 92.7 us | 0.32 |
| strings.rjust 100000 | 436.3 us | 398.8 us | 0.91 |
| strings.rstrip 100000 | 233.8 us | 203.0 us | 0.87 |
| strings.startswith 1000 | 2.6 us | 1.6 us | 0.61 |
| strings.startswith 100000 | 188.0 us | 156.3 us | 0.83 |
| strings.str_len 100000 | 53.3 us | 25.9 us | 0.49 |
| strings.strip 100000 | 289.3 us | 269.2 us | 0.93 |
| strings.swapcase 100000 | 11.16 ms | 388.4 us | 0.03 |
| strings.title 1000 | 108.1 us | 70.3 us | 0.65 |
| strings.title 100000 | 10.81 ms | 7.21 ms | 0.67 |
| strings.upper 1000 | 94.2 us | 4.6 us | 0.05 |
| strings.upper 100000 | 9.42 ms | 458.1 us | 0.05 |
| strings.zfill 100000 | 449.9 us | 352.5 us | 0.78 |

## windows

| case | NumPy | num-rs | ratio |
| --- | ---: | ---: | ---: |
| bartlett 100000 | 119.9 us | 30.8 us | 0.26 |
| bartlett 1000000 | 1.53 ms | 308.4 us | 0.20 |
| blackman 100000 | 1.38 ms | 1.21 ms | 0.87 |
| blackman 1000000 | 13.83 ms | 12.06 ms | 0.87 |
| hamming 100000 | 692.7 us | 606.2 us | 0.88 |
| hamming 1000000 | 6.90 ms | 5.99 ms | 0.87 |
| hanning 100000 | 685.8 us | 604.4 us | 0.88 |
| hanning 1000000 | 6.82 ms | 6.02 ms | 0.88 |
| kaiser 100000 | 2.07 ms | 225.0 us | 0.11 |
| kaiser 1000000 | 24.53 ms | 1.09 ms | 0.04 |
