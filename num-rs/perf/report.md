# num-rs against NumPy

806 cases compared of 806. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.76**; num-rs is faster in 624 cases, slower in 182.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| bitwise | 16 | 1.10 | bitwise_and 1000000 (0.82) |
| broadcast | 9 | 1.90 | multiply scalar 1000000 (1.00) |
| creation | 12 | 1.72 | logspace 100000 (0.89) |
| datetime | 9 | 1.44 | is_busday (0.82) |
| elementwise | 165 | 1.20 | log2 100000 (0.29) |
| fft | 33 | 1.46 | rfft 65536 (0.84) |
| linalg | 69 | 2.42 | matmul matrix-vector 1000x1000 (0.69) |
| logic | 42 | 1.49 | isnan 100000 (0.70) |
| ma | 39 | 2.26 | concatenate 1000000 masked (0.57) |
| manipulation | 45 | 1.55 | take 100000 of 1000000 (0.76) |
| nanfuncs | 40 | 2.69 | nanmax axis1 1000x1000 (0.80) |
| numerics | 7 | 2.97 | interp 100000 in 1000 (0.91) |
| polynomial | 30 | 2.73 | roots deg 100 (0.85) |
| random | 77 | 1.40 | default_rng binomial n 1000 1000 (0.74) |
| reductions | 102 | 1.98 | argmax axis1 256x256 (0.43) |
| sets | 13 | 4.25 | intersect1d 100000 (1.36) |
| sorting | 28 | 1.73 | sort random 1000000 (0.50) |
| statistics | 22 | 2.53 | histogram2d 100000 50x50 bins (0.95) |
| strings | 38 | 2.31 | strings.count 100000 (0.87) |
| windows | 10 | 2.45 | hanning 1000000 (1.12) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| log2 100000 | 41.4 us | 142.0 us | 0.29 |
| cbrt 100000 | 41.0 us | 130.7 us | 0.31 |
| log10 100000 | 48.5 us | 149.3 us | 0.32 |
| log1p 100000 | 45.6 us | 129.4 us | 0.35 |
| sinh 100000 | 53.5 us | 133.2 us | 0.40 |
| log 100000 | 45.3 us | 112.0 us | 0.40 |
| argmax axis1 256x256 | 5.3 us | 12.4 us | 0.43 |
| argmax axis1 1000x1000 | 71.2 us | 160.6 us | 0.44 |
| log f32 1000000 | 179.8 us | 405.2 us | 0.44 |
| tanh 100000 | 58.7 us | 126.6 us | 0.46 |
| arctan 100000 | 51.4 us | 108.8 us | 0.47 |
| tan 100000 | 65.8 us | 137.2 us | 0.48 |
| tan 1000 | 956 ns | 1.9 us | 0.49 |
| log10 1000 | 748 ns | 1.5 us | 0.49 |
| log2 1000 | 712 ns | 1.4 us | 0.49 |
| sort random 1000000 | 1.10 ms | 2.21 ms | 0.50 |
| tanh 1000 | 853 ns | 1.7 us | 0.51 |
| cbrt 1000 | 690 ns | 1.3 us | 0.51 |
| expm1 100000 | 56.0 us | 104.9 us | 0.53 |
| median axis1 256x256 | 83.9 us | 155.2 us | 0.54 |
| log1p 1000 | 738 ns | 1.3 us | 0.56 |
| cbrt 1000000 | 437.1 us | 770.7 us | 0.57 |
| exp2 1000000 | 395.5 us | 696.7 us | 0.57 |
| sort 1000 | 2.0 us | 3.5 us | 0.57 |
| concatenate 1000000 masked | 235.8 us | 414.4 us | 0.57 |
| exp2 100000 | 39.8 us | 67.9 us | 0.59 |
| log f32 100000 | 18.3 us | 30.2 us | 0.61 |
| sinh 1000 | 837 ns | 1.3 us | 0.62 |
| log 1000 | 726 ns | 1.2 us | 0.63 |
| fmod 1000000 | 1.14 ms | 1.75 ms | 0.65 |
| arctan2 1000 | 1.4 us | 2.1 us | 0.66 |
| add c128 1000000 | 264.6 us | 401.6 us | 0.66 |
| power 1000 | 2.0 us | 3.0 us | 0.66 |
| isnan 1000000 | 67.4 us | 99.8 us | 0.68 |
| max f32 1000000 | 27.4 us | 40.4 us | 0.68 |
| matmul matrix-vector 1000x1000 | 353.3 us | 511.4 us | 0.69 |
| arctan 1000 | 793 ns | 1.1 us | 0.69 |
| max f32 100000 | 2.6 us | 3.8 us | 0.69 |
| isnan 100000 | 6.7 us | 9.6 us | 0.70 |
| log2 1000000 | 474.9 us | 665.6 us | 0.71 |
| argsort axis1 256x256 | 173.0 us | 239.9 us | 0.72 |
| sinh 1000000 | 529.9 us | 732.7 us | 0.72 |
| max 100000 | 5.1 us | 7.0 us | 0.73 |
| min 100000 | 5.2 us | 7.1 us | 0.73 |
| sin f32 1000000 | 281.8 us | 384.7 us | 0.73 |
| min 1000000 | 53.5 us | 72.8 us | 0.73 |
| log1p 1000000 | 501.3 us | 682.0 us | 0.74 |
| max 1000000 | 52.8 us | 71.7 us | 0.74 |
| default_rng binomial n 1000 1000 | 25.2 us | 34.0 us | 0.74 |
| ptp 1000000 | 104.2 us | 140.1 us | 0.74 |
| default_rng binomial n 1000 100000 | 2.48 ms | 3.33 ms | 0.74 |
| maximum int64 1000000 | 144.6 us | 193.7 us | 0.75 |
| true_divide int64 100000 | 56.5 us | 75.5 us | 0.75 |
| average weighted 1000000 | 385.3 us | 514.6 us | 0.75 |
| multiply c128 1000000 | 304.8 us | 406.8 us | 0.75 |
| default_rng binomial n 1000 1000000 | 24.81 ms | 33.10 ms | 0.75 |
| take 100000 of 1000000 | 65.5 us | 86.7 us | 0.76 |
| arctan 1000000 | 522.2 us | 690.7 us | 0.76 |
| true_divide int64 1000000 | 580.7 us | 762.6 us | 0.76 |
| arctan2 100000 | 109.7 us | 144.0 us | 0.76 |
| multiply c128 100000 | 23.7 us | 31.1 us | 0.76 |
| ptp 100000 | 10.9 us | 14.2 us | 0.77 |
| log10 1000000 | 535.0 us | 687.1 us | 0.78 |
| minimum 1000000 | 147.0 us | 185.7 us | 0.79 |
| exp 100000 | 42.0 us | 52.9 us | 0.79 |
| conjugate c128 1000000 | 267.0 us | 335.9 us | 0.79 |
| exp 1000000 | 421.3 us | 528.6 us | 0.80 |
| isfinite 1000000 | 76.9 us | 96.4 us | 0.80 |
| nanmax axis1 1000x1000 | 144.5 us | 180.5 us | 0.80 |
| divide f32 1000000 | 75.0 us | 93.6 us | 0.80 |
| trace 1000x1000 | 1.1 us | 1.4 us | 0.80 |
| any 100000 | 8.2 us | 10.2 us | 0.80 |
| maximum f32 1000000 | 72.4 us | 89.8 us | 0.81 |
| add int64 1000000 | 96.7 us | 119.5 us | 0.81 |
| tanh 1000000 | 593.8 us | 732.8 us | 0.81 |
| append 2x1000000 | 191.3 us | 235.9 us | 0.81 |
| log 1000000 | 488.2 us | 602.1 us | 0.81 |
| isfinite 100000 | 7.8 us | 9.6 us | 0.81 |
| all 1000000 | 85.4 us | 105.0 us | 0.81 |
| bitwise_and 1000000 | 145.3 us | 178.2 us | 0.82 |
| all 100000 | 8.6 us | 10.5 us | 0.82 |
| expm1 1000 | 884 ns | 1.1 us | 0.82 |
| is_busday | 63.9 us | 77.4 us | 0.82 |
| copy 1000000 | 94.7 us | 114.5 us | 0.83 |
| max int64 100000 | 4.3 us | 5.2 us | 0.83 |
| any 1000000 | 85.5 us | 102.8 us | 0.83 |
| sort f32 100000 | 76.2 us | 91.6 us | 0.83 |
| rfft 65536 | 200.7 us | 238.3 us | 0.84 |
| fmod 1000 | 1.4 us | 1.7 us | 0.84 |
| negative 1000000 | 100.5 us | 118.9 us | 0.85 |
| rfft2 256x256 | 122.8 us | 145.2 us | 0.85 |
| roots deg 100 | 1.73 ms | 2.05 ms | 0.85 |
| fftshift 1000000 | 99.2 us | 115.4 us | 0.86 |
| argsort random 1000000 | 2.31 ms | 2.69 ms | 0.86 |
| fmod 100000 | 150.5 us | 174.7 us | 0.86 |
| einsum ij,j->i 1000x1000 | 190.0 us | 219.4 us | 0.87 |
| strings.count 100000 | 416.4 us | 478.3 us | 0.87 |
| expm1 1000000 | 562.3 us | 645.6 us | 0.87 |
| strings.center 100000 | 477.5 us | 545.7 us | 0.88 |
| polynomial.polyvander deg 10, 100000 | 300.6 us | 343.2 us | 0.88 |
| tan 1000000 | 654.6 us | 745.9 us | 0.88 |
| repeat axis1 256x256 x 3 | 53.5 us | 60.9 us | 0.88 |
| RandomState poisson 1000000 | 35.85 ms | 40.18 ms | 0.89 |
| rfft 100000 | 390.1 us | 436.6 us | 0.89 |
| sin f32 100000 | 28.2 us | 31.6 us | 0.89 |
| einsum i,i-> 1000000 | 188.5 us | 210.8 us | 0.89 |
| logspace 100000 | 303.7 us | 339.6 us | 0.89 |
| minimum 100000 | 15.2 us | 16.8 us | 0.90 |
| tile 256x256 x (2,2) | 36.3 us | 40.3 us | 0.90 |
| repeat axis0 256x256 x 3 | 15.2 us | 16.9 us | 0.90 |
| bitwise_xor 1000000 | 146.6 us | 161.9 us | 0.91 |
| interp 100000 in 1000 | 836.8 us | 922.1 us | 0.91 |
| argmin 1000000 | 63.5 us | 69.9 us | 0.91 |
| invert 1000000 | 97.1 us | 106.8 us | 0.91 |
| geomspace 100000 | 318.1 us | 349.7 us | 0.91 |
| argmax 1000000 | 64.5 us | 70.9 us | 0.91 |
| strings.endswith 100000 | 162.8 us | 178.3 us | 0.91 |
| nanstd 1000000 | 1.60 ms | 1.74 ms | 0.92 |
| argmax 100000 | 6.5 us | 7.0 us | 0.92 |
| rfft2 1024x1024 | 2.58 ms | 2.80 ms | 0.92 |
| left_shift by 3 1000000 | 99.7 us | 107.7 us | 0.93 |
| rfft 1048576 | 4.41 ms | 4.75 ms | 0.93 |
| square int64 1000000 | 111.3 us | 119.9 us | 0.93 |
| maximum 100000 | 15.5 us | 16.6 us | 0.93 |
| repeat 100000 x 5 | 110.9 us | 119.1 us | 0.93 |
| less_equal 1000000 | 102.7 us | 110.1 us | 0.93 |
| add f32 1000000 | 58.3 us | 62.5 us | 0.93 |
| equal 1000000 | 103.5 us | 110.8 us | 0.93 |
| sum axis0 1000x1000 masked | 588.9 us | 630.4 us | 0.93 |
| argpartition 1000000 | 1.00 ms | 1.07 ms | 0.94 |
| conjugate c128 100000 | 22.6 us | 24.2 us | 0.94 |
| flipud copy 1000x1000 | 106.1 us | 113.3 us | 0.94 |
| isinf 1000000 | 83.6 us | 89.2 us | 0.94 |
| equal 100000 | 11.2 us | 11.9 us | 0.94 |
| argmin 100000 | 6.6 us | 7.0 us | 0.94 |
| less_equal 100000 | 11.3 us | 12.0 us | 0.94 |
| not_equal 100000 | 11.2 us | 11.9 us | 0.94 |
| floor 1000000 | 110.1 us | 116.7 us | 0.94 |
| prod 1000000 | 533.5 us | 565.2 us | 0.94 |
| rfftn 64x64x64 | 673.4 us | 713.4 us | 0.94 |
| not_equal 1000000 | 104.2 us | 110.4 us | 0.94 |
| median 100000 | 84.2 us | 88.8 us | 0.95 |
| greater 100000 | 11.3 us | 11.9 us | 0.95 |
| irfft 65536 | 227.2 us | 239.2 us | 0.95 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.38 ms | 0.95 |
| transpose copy 64x64 | 1.1 us | 1.1 us | 0.95 |
| extract 1000000 | 390.9 us | 409.6 us | 0.95 |
| multiply f32 1000000 | 59.7 us | 62.5 us | 0.95 |
| add c128 100000 | 22.8 us | 23.8 us | 0.96 |
| maximum 1000000 masked | 2.02 ms | 2.11 ms | 0.96 |
| floor_divide int64 100000 | 129.7 us | 135.0 us | 0.96 |
| power 100000 | 158.6 us | 164.7 us | 0.96 |
| polynomial.polyfit deg 5, 10000 | 352.6 us | 365.9 us | 0.96 |
| take 100000 of 1000000 axis0 1000x1000 | 48.77 ms | 50.60 ms | 0.96 |
| concatenate 2x1000000 | 189.3 us | 196.3 us | 0.96 |
| bitwise_or 1000000 | 149.0 us | 154.1 us | 0.97 |
| sort f32 1000000 | 781.8 us | 807.8 us | 0.97 |
| norm matrix 1-norm 1000x1000 | 186.0 us | 191.8 us | 0.97 |
| isinf 100000 | 8.5 us | 8.8 us | 0.97 |
| nanargmin 1000000 | 504.9 us | 518.6 us | 0.97 |
| default_rng poisson lam 100 100000 | 2.24 ms | 2.30 ms | 0.97 |
| bitwise_or 100000 | 16.8 us | 17.2 us | 0.98 |
| argmax int64 100000 | 5.0 us | 5.1 us | 0.98 |
| logical_xor 1000000 | 21.2 us | 21.7 us | 0.98 |
| negative 100000 | 10.3 us | 10.5 us | 0.98 |
| chebfit deg 5, 10000 | 358.3 us | 365.0 us | 0.98 |
| prod 100000 | 53.8 us | 54.8 us | 0.98 |
| subtract 100000 | 16.7 us | 17.0 us | 0.98 |
| bitwise_xor 100000 | 16.9 us | 17.2 us | 0.98 |
| default_rng poisson lam 100 1000000 | 22.61 ms | 22.98 ms | 0.98 |
| copy 100000 | 10.1 us | 10.2 us | 0.99 |
| irfft 1048576 | 4.89 ms | 4.95 ms | 0.99 |
| stack 2x100000 | 21.1 us | 21.4 us | 0.99 |
| exp2 1000 | 698 ns | 704 ns | 0.99 |
| maximum int64 100000 | 17.0 us | 17.1 us | 1.00 |
| default_rng binomial n 10 1000000 | 19.69 ms | 19.78 ms | 1.00 |
| divide 1000000 | 188.5 us | 189.3 us | 1.00 |
| diff n=2 1000000 | 209.1 us | 209.8 us | 1.00 |
| strings.equal 100000 | 133.0 us | 133.2 us | 1.00 |
| maximum 1000000 | 160.2 us | 160.5 us | 1.00 |
| nanvar 1000000 | 1.60 ms | 1.60 ms | 1.00 |
| add int64 100000 | 11.2 us | 11.2 us | 1.00 |

## bitwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bitwise_and 100000 | 17.3 us | 17.1 us | 1.01 |
| bitwise_and 1000000 | 145.3 us | 178.2 us | 0.82 |
| bitwise_and bool 1000000 | 21.8 us | 21.1 us | 1.04 |
| bitwise_count 100000 | 27.1 us | 17.1 us | 1.58 |
| bitwise_count 1000000 | 269.5 us | 171.1 us | 1.58 |
| bitwise_or 100000 | 16.8 us | 17.2 us | 0.98 |
| bitwise_or 1000000 | 149.0 us | 154.1 us | 0.97 |
| bitwise_xor 100000 | 16.9 us | 17.2 us | 0.98 |
| bitwise_xor 1000000 | 146.6 us | 161.9 us | 0.91 |
| invert 100000 | 10.9 us | 10.5 us | 1.04 |
| invert 1000000 | 97.1 us | 106.8 us | 0.91 |
| left_shift by 3 100000 | 11.0 us | 10.7 us | 1.03 |
| left_shift by 3 1000000 | 99.7 us | 107.7 us | 0.93 |
| packbits 1000000 | 717.1 us | 278.1 us | 2.58 |
| right_shift by 3 100000 | 11.4 us | 10.6 us | 1.08 |
| right_shift by 3 1000000 | 110.2 us | 107.9 us | 1.02 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 210.6 us | 119.3 us | 1.77 |
| add (1000,1000)+(1000,1) | 263.1 us | 100.1 us | 2.63 |
| add (256,256)+(256,) | 12.6 us | 6.7 us | 1.88 |
| divide (1000,1000)/(1000,) | 239.1 us | 188.9 us | 1.27 |
| maximum (1000,1000),(1000,) | 192.8 us | 109.9 us | 1.76 |
| multiply (1000,1)*(1,1000) | 315.3 us | 66.3 us | 4.76 |
| multiply scalar 1000000 | 97.9 us | 97.9 us | 1.00 |
| subtract (1000,1000)-(1000,) | 200.5 us | 107.4 us | 1.87 |
| where (1000,1000) vs scalar | 390.9 us | 207.8 us | 1.88 |

## creation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| arange 1000000 | 182.4 us | 119.0 us | 1.53 |
| diag 1000 from vector | 53.7 us | 50.6 us | 1.06 |
| eye 1000 | 54.4 us | 51.1 us | 1.06 |
| full 1000000 | 91.8 us | 50.3 us | 1.83 |
| geomspace 100000 | 318.1 us | 349.7 us | 0.91 |
| identity 1000 | 54.6 us | 50.6 us | 1.08 |
| linspace 1000000 | 303.8 us | 119.9 us | 2.53 |
| logspace 100000 | 303.7 us | 339.6 us | 0.89 |
| meshgrid 1000x1000 | 175.9 us | 111.3 us | 1.58 |
| ones 1000000 | 92.8 us | 50.3 us | 1.85 |
| tri 1000 | 414.3 us | 56.9 us | 7.29 |
| vander 100000 x 5 | 1.75 ms | 402.4 us | 4.35 |

## datetime

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| datetime64 + timedelta64 | 30.7 us | 24.5 us | 1.25 |
| datetime64 - datetime64 | 28.9 us | 28.0 us | 1.03 |
| datetime64 - timedelta64 | 30.7 us | 24.4 us | 1.26 |
| datetime64 astype M | 309.6 us | 76.1 us | 4.07 |
| datetime64 less | 30.2 us | 25.3 us | 1.19 |
| is_busday | 63.9 us | 77.4 us | 0.82 |
| timedelta64 abs | 20.4 us | 6.6 us | 3.08 |
| timedelta64 add | 29.1 us | 27.1 us | 1.07 |
| timedelta64 floor_divide | 49.4 us | 39.0 us | 1.27 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 333 ns | 82 ns | 4.08 |
| absolute 100000 | 11.0 us | 10.3 us | 1.07 |
| absolute 1000000 | 123.3 us | 97.4 us | 1.27 |
| absolute f32 100000 | 4.2 us | 3.3 us | 1.27 |
| absolute f32 1000000 | 61.1 us | 59.6 us | 1.03 |
| add 1000 | 326 ns | 115 ns | 2.84 |
| add 100000 | 11.0 us | 10.6 us | 1.04 |
| add 1000000 | 122.6 us | 100.8 us | 1.22 |
| add astype f32 1000000 | 91.8 us | 81.9 us | 1.12 |
| add c128 100000 | 22.8 us | 23.8 us | 0.96 |
| add c128 1000000 | 264.6 us | 401.6 us | 0.66 |
| add f32 100000 | 5.6 us | 4.7 us | 1.19 |
| add f32 1000000 | 58.3 us | 62.5 us | 0.93 |
| add int64 100000 | 11.2 us | 11.2 us | 1.00 |
| add int64 1000000 | 96.7 us | 119.5 us | 0.81 |
| add scalar 1000 | 452 ns | 127 ns | 3.56 |
| add scalar 100000 | 10.5 us | 10.4 us | 1.01 |
| add scalar 1000000 | 99.0 us | 96.6 us | 1.02 |
| angle c128 100000 | 270.2 us | 148.2 us | 1.82 |
| angle c128 1000000 | 2.69 ms | 834.8 us | 3.22 |
| arctan 1000 | 793 ns | 1.1 us | 0.69 |
| arctan 100000 | 51.4 us | 108.8 us | 0.47 |
| arctan 1000000 | 522.2 us | 690.7 us | 0.76 |
| arctan2 1000 | 1.4 us | 2.1 us | 0.66 |
| arctan2 100000 | 109.7 us | 144.0 us | 0.76 |
| arctan2 1000000 | 1.13 ms | 795.0 us | 1.42 |
| astype f64 from int64 100000 | 19.2 us | 12.4 us | 1.56 |
| astype f64 from int64 1000000 | 191.1 us | 125.9 us | 1.52 |
| astype int64 from f64 100000 | 19.5 us | 16.8 us | 1.16 |
| astype int64 from f64 1000000 | 192.4 us | 182.0 us | 1.06 |
| cbrt 1000 | 690 ns | 1.3 us | 0.51 |
| cbrt 100000 | 41.0 us | 130.7 us | 0.31 |
| cbrt 1000000 | 437.1 us | 770.7 us | 0.57 |
| ceil 1000 | 346 ns | 85 ns | 4.05 |
| ceil 100000 | 11.0 us | 10.2 us | 1.08 |
| ceil 1000000 | 108.6 us | 99.5 us | 1.09 |
| clip 1000 | 1.4 us | 84 ns | 16.65 |
| clip 100000 | 20.3 us | 10.2 us | 1.99 |
| clip 1000000 | 199.2 us | 97.9 us | 2.04 |
| clip int64 1000 | 2.3 us | 101 ns | 22.78 |
| clip int64 100000 | 40.6 us | 10.9 us | 3.73 |
| conjugate c128 100000 | 22.6 us | 24.2 us | 0.94 |
| conjugate c128 1000000 | 267.0 us | 335.9 us | 0.79 |
| copy 100000 | 10.1 us | 10.2 us | 0.99 |
| copy 1000000 | 94.7 us | 114.5 us | 0.83 |
| copysign 1000 | 583 ns | 121 ns | 4.81 |
| copysign 100000 | 28.7 us | 17.0 us | 1.69 |
| copysign 1000000 | 286.9 us | 150.1 us | 1.91 |
| cos 1000 | 6.7 us | 1.5 us | 4.59 |
| cos 100000 | 663.6 us | 144.7 us | 4.59 |
| cos 1000000 | 6.42 ms | 686.3 us | 9.35 |
| divide 1000 | 427 ns | 227 ns | 1.88 |
| divide 100000 | 20.0 us | 19.8 us | 1.01 |
| divide 1000000 | 188.5 us | 189.3 us | 1.00 |
| divide f32 100000 | 7.7 us | 7.4 us | 1.04 |
| divide f32 1000000 | 75.0 us | 93.6 us | 0.80 |
| exp 1000 | 704 ns | 546 ns | 1.29 |
| exp 100000 | 42.0 us | 52.9 us | 0.79 |
| exp 1000000 | 421.3 us | 528.6 us | 0.80 |
| exp f32 100000 | 24.4 us | 21.8 us | 1.12 |
| exp f32 1000000 | 248.6 us | 236.4 us | 1.05 |
| exp2 1000 | 698 ns | 704 ns | 0.99 |
| exp2 100000 | 39.8 us | 67.9 us | 0.59 |
| exp2 1000000 | 395.5 us | 696.7 us | 0.57 |
| expm1 1000 | 884 ns | 1.1 us | 0.82 |
| expm1 100000 | 56.0 us | 104.9 us | 0.53 |
| expm1 1000000 | 562.3 us | 645.6 us | 0.87 |
| floor 1000 | 334 ns | 86 ns | 3.88 |
| floor 100000 | 11.1 us | 10.1 us | 1.09 |
| floor 1000000 | 110.1 us | 116.7 us | 0.94 |
| floor_divide 1000 | 4.8 us | 2.8 us | 1.75 |
| floor_divide 100000 | 454.3 us | 274.9 us | 1.65 |
| floor_divide 1000000 | 4.52 ms | 2.80 ms | 1.61 |
| floor_divide int64 100000 | 129.7 us | 135.0 us | 0.96 |
| floor_divide int64 1000000 | 1.30 ms | 1.24 ms | 1.05 |
| fmod 1000 | 1.4 us | 1.7 us | 0.84 |
| fmod 100000 | 150.5 us | 174.7 us | 0.86 |
| fmod 1000000 | 1.14 ms | 1.75 ms | 0.65 |
| hypot 1000 | 2.8 us | 2.5 us | 1.12 |
| hypot 100000 | 266.3 us | 246.5 us | 1.08 |
| hypot 1000000 | 2.60 ms | 2.56 ms | 1.02 |
| isnan 1000000 | 67.4 us | 99.8 us | 0.68 |
| log 1000 | 726 ns | 1.2 us | 0.63 |
| log 100000 | 45.3 us | 112.0 us | 0.40 |
| log 1000000 | 488.2 us | 602.1 us | 0.81 |
| log f32 100000 | 18.3 us | 30.2 us | 0.61 |
| log f32 1000000 | 179.8 us | 405.2 us | 0.44 |
| log10 1000 | 748 ns | 1.5 us | 0.49 |
| log10 100000 | 48.5 us | 149.3 us | 0.32 |
| log10 1000000 | 535.0 us | 687.1 us | 0.78 |
| log1p 1000 | 738 ns | 1.3 us | 0.56 |
| log1p 100000 | 45.6 us | 129.4 us | 0.35 |
| log1p 1000000 | 501.3 us | 682.0 us | 0.74 |
| log2 1000 | 712 ns | 1.4 us | 0.49 |
| log2 100000 | 41.4 us | 142.0 us | 0.29 |
| log2 1000000 | 474.9 us | 665.6 us | 0.71 |
| maximum 1000 | 340 ns | 117 ns | 2.91 |
| maximum 100000 | 15.5 us | 16.6 us | 0.93 |
| maximum 1000000 | 160.2 us | 160.5 us | 1.00 |
| maximum f32 100000 | 7.8 us | 7.4 us | 1.06 |
| maximum f32 1000000 | 72.4 us | 89.8 us | 0.81 |
| maximum int64 100000 | 17.0 us | 17.1 us | 1.00 |
| maximum int64 1000000 | 144.6 us | 193.7 us | 0.75 |
| minimum 1000 | 338 ns | 126 ns | 2.69 |
| minimum 100000 | 15.2 us | 16.8 us | 0.90 |
| minimum 1000000 | 147.0 us | 185.7 us | 0.79 |
| mod 1000 | 4.3 us | 2.7 us | 1.61 |
| mod 100000 | 405.5 us | 265.9 us | 1.52 |
| mod 1000000 | 4.02 ms | 2.67 ms | 1.51 |
| multiply 1000 | 344 ns | 116 ns | 2.96 |
| multiply 100000 | 10.9 us | 10.6 us | 1.03 |
| multiply 1000000 | 122.9 us | 99.7 us | 1.23 |
| multiply c128 100000 | 23.7 us | 31.1 us | 0.76 |
| multiply c128 1000000 | 304.8 us | 406.8 us | 0.75 |
| multiply f32 100000 | 5.7 us | 4.7 us | 1.23 |
| multiply f32 1000000 | 59.7 us | 62.5 us | 0.95 |
| multiply int64 100000 | 14.6 us | 12.0 us | 1.21 |
| multiply int64 1000000 | 142.3 us | 126.6 us | 1.12 |
| negative 1000 | 301 ns | 83 ns | 3.62 |
| negative 100000 | 10.3 us | 10.5 us | 0.98 |
| negative 1000000 | 100.5 us | 118.9 us | 0.85 |
| power 1000 | 2.0 us | 3.0 us | 0.66 |
| power 100000 | 158.6 us | 164.7 us | 0.96 |
| power 1000000 | 1.59 ms | 901.9 us | 1.76 |
| power arrays 1000000 | 985.7 us | 902.4 us | 1.09 |
| reciprocal 1000 | 631 ns | 218 ns | 2.89 |
| reciprocal 100000 | 37.3 us | 19.6 us | 1.90 |
| reciprocal 1000000 | 375.0 us | 188.8 us | 1.99 |
| remainder int64 100000 | 127.6 us | 114.9 us | 1.11 |
| remainder int64 1000000 | 1.29 ms | 1.19 ms | 1.08 |
| rint 1000 | 326 ns | 86 ns | 3.81 |
| rint 100000 | 11.0 us | 10.4 us | 1.06 |
| rint 1000000 | 108.0 us | 98.7 us | 1.09 |
| sign 1000 | 597 ns | 113 ns | 5.29 |
| sign 100000 | 30.7 us | 11.0 us | 2.79 |
| sign 1000000 | 304.4 us | 120.1 us | 2.53 |
| sin 1000 | 6.5 us | 1.5 us | 4.31 |
| sin 100000 | 630.3 us | 149.7 us | 4.21 |
| sin 1000000 | 6.29 ms | 755.4 us | 8.33 |
| sin f32 100000 | 28.2 us | 31.6 us | 0.89 |
| sin f32 1000000 | 281.8 us | 384.7 us | 0.73 |
| sinh 1000 | 837 ns | 1.3 us | 0.62 |
| sinh 100000 | 53.5 us | 133.2 us | 0.40 |
| sinh 1000000 | 529.9 us | 732.7 us | 0.72 |
| sqrt 1000 | 915 ns | 370 ns | 2.48 |
| sqrt 100000 | 68.0 us | 34.9 us | 1.95 |
| sqrt 1000000 | 673.8 us | 364.9 us | 1.85 |
| sqrt f32 100000 | 20.4 us | 10.6 us | 1.93 |
| sqrt f32 1000000 | 204.3 us | 105.6 us | 1.93 |
| square 1000 | 340 ns | 84 ns | 4.03 |
| square 100000 | 11.0 us | 10.6 us | 1.04 |
| square 1000000 | 107.0 us | 99.7 us | 1.07 |
| square int64 100000 | 11.3 us | 10.8 us | 1.05 |
| square int64 1000000 | 111.3 us | 119.9 us | 0.93 |
| subtract 1000 | 343 ns | 123 ns | 2.79 |
| subtract 100000 | 16.7 us | 17.0 us | 0.98 |
| subtract 1000000 | 150.6 us | 150.2 us | 1.00 |
| tan 1000 | 956 ns | 1.9 us | 0.49 |
| tan 100000 | 65.8 us | 137.2 us | 0.48 |
| tan 1000000 | 654.6 us | 745.9 us | 0.88 |
| tanh 1000 | 853 ns | 1.7 us | 0.51 |
| tanh 100000 | 58.7 us | 126.6 us | 0.46 |
| tanh 1000000 | 593.8 us | 732.8 us | 0.81 |
| true_divide int64 100000 | 56.5 us | 75.5 us | 0.75 |
| true_divide int64 1000000 | 580.7 us | 762.6 us | 0.76 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.4 us | 3.8 us | 1.68 |
| fft 100000 | 661.0 us | 481.8 us | 1.37 |
| fft 1024 | 6.4 us | 3.7 us | 1.72 |
| fft 1048576 | 12.72 ms | 7.77 ms | 1.64 |
| fft 65536 | 383.6 us | 261.5 us | 1.47 |
| fft axis0 256x256 | 349.4 us | 115.5 us | 3.02 |
| fft axis1 256x256 | 118.6 us | 116.7 us | 1.02 |
| fft c128 1024 | 6.0 us | 3.7 us | 1.65 |
| fft c128 1048576 | 10.66 ms | 10.22 ms | 1.04 |
| fft c128 65536 | 379.1 us | 333.0 us | 1.14 |
| fft prime 10007 | 320.0 us | 280.3 us | 1.14 |
| fft2 1000x1000 | 5.80 ms | 3.82 ms | 1.52 |
| fft2 256x256 | 511.0 us | 166.4 us | 3.07 |
| fft2 64x64 | 19.3 us | 10.0 us | 1.92 |
| fftfreq 1000000 | 598.1 us | 153.9 us | 3.89 |
| fftn 32x32x32 | 247.3 us | 133.4 us | 1.85 |
| fftn 64x64x64 | 4.83 ms | 1.18 ms | 4.09 |
| fftshift 1000000 | 99.2 us | 115.4 us | 0.86 |
| fftshift 1000x1000 | 123.4 us | 120.7 us | 1.02 |
| ifft 1024 | 7.4 us | 4.0 us | 1.84 |
| ifft 65536 | 448.2 us | 351.7 us | 1.27 |
| ifft c128 1048576 | 11.29 ms | 10.98 ms | 1.03 |
| ifft2 256x256 | 482.3 us | 215.2 us | 2.24 |
| irfft 1048576 | 4.89 ms | 4.95 ms | 0.99 |
| irfft 65536 | 227.2 us | 239.2 us | 0.95 |
| rfft 100000 | 390.1 us | 436.6 us | 0.89 |
| rfft 1024 | 4.4 us | 3.2 us | 1.37 |
| rfft 1048576 | 4.41 ms | 4.75 ms | 0.93 |
| rfft 65536 | 200.7 us | 238.3 us | 0.84 |
| rfft2 1024x1024 | 2.58 ms | 2.80 ms | 0.92 |
| rfft2 256x256 | 122.8 us | 145.2 us | 0.85 |
| rfftfreq 1000000 | 235.6 us | 52.5 us | 4.49 |
| rfftn 64x64x64 | 673.4 us | 713.4 us | 0.94 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 947.3 us | 682.4 us | 1.39 |
| cholesky 512 | 8.34 ms | 3.85 ms | 2.17 |
| cholesky 64 | 17.8 us | 12.0 us | 1.49 |
| det 256 | 1.34 ms | 553.7 us | 2.43 |
| det 512 | 10.64 ms | 3.19 ms | 3.33 |
| det 64 | 26.3 us | 19.7 us | 1.33 |
| dot 256 | 3.46 ms | 341.5 us | 10.13 |
| dot vectors 1000000 | 364.1 us | 189.0 us | 1.93 |
| eig 128 | 2.03 ms | 1.70 ms | 1.20 |
| eig 256 | 14.61 ms | 7.74 ms | 1.89 |
| eig 64 | 305.1 us | 255.4 us | 1.19 |
| eigh 128 | 1.10 ms | 703.8 us | 1.56 |
| eigh 256 | 7.74 ms | 4.38 ms | 1.77 |
| eigh 512 | 61.64 ms | 31.39 ms | 1.96 |
| eigh 64 | 156.0 us | 139.3 us | 1.12 |
| eigvals 128 | 978.2 us | 761.3 us | 1.28 |
| eigvalsh 256 | 2.74 ms | 2.25 ms | 1.21 |
| einsum i,i-> 1000000 | 188.5 us | 210.8 us | 0.89 |
| einsum i,j->ij 1000 | 238.8 us | 60.7 us | 3.93 |
| einsum ij,j->i 1000x1000 | 190.0 us | 219.4 us | 0.87 |
| einsum ij,jk->ik 128 | 311.8 us | 141.0 us | 2.21 |
| einsum ij,jk->ik 256 | 2.39 ms | 393.4 us | 6.09 |
| einsum ij->j 1000x1000 | 186.7 us | 65.8 us | 2.84 |
| einsum trace ii 1000 | 1.3 us | 710 ns | 1.84 |
| inner vectors 1000000 | 361.8 us | 197.4 us | 1.83 |
| inv 128 | 709.4 us | 339.0 us | 2.09 |
| inv 256 | 5.18 ms | 1.93 ms | 2.68 |
| inv 512 | 40.84 ms | 12.25 ms | 3.33 |
| inv 64 | 92.7 us | 50.2 us | 1.85 |
| kron 32x32 | 448.0 us | 69.4 us | 6.45 |
| lstsq 1000x100 | 3.84 ms | 1.93 ms | 1.99 |
| lstsq 200x50 | 257.7 us | 249.2 us | 1.03 |
| matmul 1024 | 211.97 ms | 13.72 ms | 15.45 |
| matmul 128 | 391.4 us | 132.9 us | 2.95 |
| matmul 256 | 3.42 ms | 358.1 us | 9.56 |
| matmul 512 | 26.89 ms | 1.83 ms | 14.71 |
| matmul 64 | 50.0 us | 14.7 us | 3.41 |
| matmul f32 256 | 3.41 ms | 219.1 us | 15.54 |
| matmul matrix-vector 1000x1000 | 353.3 us | 511.4 us | 0.69 |
| matrix_power 256 ^5 | 10.56 ms | 1.08 ms | 9.76 |
| matrix_power 64 ^8 | 151.2 us | 35.5 us | 4.26 |
| matrix_rank 128 | 707.5 us | 450.9 us | 1.57 |
| norm 1000 | 1.0 us | 161 ns | 6.33 |
| norm 100000 | 36.6 us | 15.3 us | 2.39 |
| norm 1000000 | 359.4 us | 182.8 us | 1.97 |
| norm matrix 1-norm 1000x1000 | 186.0 us | 191.8 us | 0.97 |
| norm matrix 2-norm 256x256 | 8.21 ms | 3.69 ms | 2.23 |
| norm matrix 256x256 | 23.9 us | 8.0 us | 3.00 |
| outer 1000 | 316.2 us | 55.3 us | 5.72 |
| pinv 128 | 3.27 ms | 1.34 ms | 2.43 |
| pinv 256 | 31.22 ms | 8.87 ms | 3.52 |
| pinv 64 | 378.1 us | 262.0 us | 1.44 |
| qr 256 | 6.65 ms | 2.81 ms | 2.36 |
| qr 512 | 55.89 ms | 23.25 ms | 2.40 |
| qr 64 | 88.4 us | 57.8 us | 1.53 |
| slogdet 256 | 1.34 ms | 552.5 us | 2.43 |
| solve 1024 | 77.77 ms | 24.06 ms | 3.23 |
| solve 128 | 189.0 us | 118.8 us | 1.59 |
| solve 256 | 1.37 ms | 592.0 us | 2.32 |
| solve 512 | 10.81 ms | 3.39 ms | 3.19 |
| solve 64 | 28.2 us | 22.5 us | 1.25 |
| svd 128 | 2.01 ms | 1.22 ms | 1.65 |
| svd 256 | 17.80 ms | 8.37 ms | 2.13 |
| svd 64 | 311.0 us | 243.9 us | 1.28 |
| svdvals 256 | 8.23 ms | 3.66 ms | 2.25 |
| svdvals 512 | 68.83 ms | 25.23 ms | 2.73 |
| tensordot axes=1 256 | 3.53 ms | 380.5 us | 9.28 |
| trace 1000x1000 | 1.1 us | 1.4 us | 0.80 |
| vdot vectors 1000000 | 356.5 us | 193.5 us | 1.84 |

## logic

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| all 100000 | 8.6 us | 10.5 us | 0.82 |
| all 1000000 | 85.4 us | 105.0 us | 0.81 |
| allclose 100000 | 109.3 us | 96.7 us | 1.13 |
| allclose 1000000 | 1.59 ms | 970.1 us | 1.63 |
| array_equal 100000 | 8.8 us | 7.1 us | 1.23 |
| array_equal 1000000 | 84.9 us | 73.7 us | 1.15 |
| equal 1000 | 312 ns | 136 ns | 2.30 |
| equal 100000 | 11.2 us | 11.9 us | 0.94 |
| equal 1000000 | 103.5 us | 110.8 us | 0.93 |
| greater 1000 | 306 ns | 136 ns | 2.24 |
| greater 100000 | 11.3 us | 11.9 us | 0.95 |
| greater 1000000 | 121.0 us | 106.8 us | 1.13 |
| isclose 100000 | 120.1 us | 78.4 us | 1.53 |
| isclose 1000000 | 2.06 ms | 793.9 us | 2.60 |
| isfinite 1000 | 308 ns | 122 ns | 2.53 |
| isfinite 100000 | 7.8 us | 9.6 us | 0.81 |
| isfinite 1000000 | 76.9 us | 96.4 us | 0.80 |
| isinf 1000 | 326 ns | 114 ns | 2.86 |
| isinf 100000 | 8.5 us | 8.8 us | 0.97 |
| isinf 1000000 | 83.6 us | 89.2 us | 0.94 |
| isnan 1000 | 304 ns | 122 ns | 2.49 |
| isnan 100000 | 6.7 us | 9.6 us | 0.70 |
| less_equal 1000 | 297 ns | 136 ns | 2.19 |
| less_equal 100000 | 11.3 us | 12.0 us | 0.94 |
| less_equal 1000000 | 102.7 us | 110.1 us | 0.93 |
| logical_and 1000 | 276 ns | 50 ns | 5.54 |
| logical_and 100000 | 1.9 us | 1.2 us | 1.55 |
| logical_and 1000000 | 21.7 us | 21.4 us | 1.02 |
| logical_not 1000 | 244 ns | 33 ns | 7.45 |
| logical_not 100000 | 1.4 us | 864 ns | 1.67 |
| logical_not 1000000 | 14.0 us | 13.4 us | 1.04 |
| logical_or 1000 | 275 ns | 49 ns | 5.59 |
| logical_or 100000 | 1.7 us | 1.3 us | 1.32 |
| logical_or 1000000 | 21.7 us | 21.5 us | 1.01 |
| logical_xor 1000 | 248 ns | 48 ns | 5.12 |
| logical_xor 100000 | 1.4 us | 1.1 us | 1.32 |
| logical_xor 1000000 | 21.2 us | 21.7 us | 0.98 |
| nan_to_num 1000000 | 903.8 us | 384.0 us | 2.35 |
| not_equal 1000 | 318 ns | 135 ns | 2.35 |
| not_equal 100000 | 11.2 us | 11.9 us | 0.94 |
| not_equal 1000000 | 104.2 us | 110.4 us | 0.94 |
| where 3 arrays 1000000 | 358.1 us | 267.4 us | 1.34 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000000 masked | 653.2 us | 313.3 us | 2.08 |
| add 100000 masked | 72.6 us | 16.3 us | 4.47 |
| add 1000000 masked | 684.1 us | 171.4 us | 3.99 |
| anom 1000000 masked | 1.75 ms | 1.12 ms | 1.57 |
| argmax 1000000 masked | 561.2 us | 274.7 us | 2.04 |
| average 1000000 masked | 979.8 us | 372.7 us | 2.63 |
| compressed 1000000 masked | 633.8 us | 432.4 us | 1.47 |
| concatenate 1000000 masked | 235.8 us | 414.4 us | 0.57 |
| count 1000000 masked | 190.8 us | 115.9 us | 1.65 |
| cumsum 1000000 masked | 5.30 ms | 592.4 us | 8.95 |
| divide 1000000 masked | 1.96 ms | 1.41 ms | 1.39 |
| exp 1000000 masked | 988.0 us | 750.9 us | 1.32 |
| filled 1000000 masked | 477.5 us | 204.6 us | 2.33 |
| floor 1000000 masked | 650.7 us | 296.3 us | 2.20 |
| greater 1000000 masked | 498.4 us | 372.8 us | 1.34 |
| log 1000000 masked | 2.90 ms | 2.45 ms | 1.18 |
| masked_greater 1000000 | 3.14 ms | 1.21 ms | 2.60 |
| masked_invalid 1000000 | 3.18 ms | 210.9 us | 15.09 |
| max 1000000 masked | 554.1 us | 279.2 us | 1.98 |
| maximum 1000000 masked | 2.02 ms | 2.11 ms | 0.96 |
| mean 100000 masked | 83.2 us | 35.6 us | 2.34 |
| mean 1000000 masked | 800.2 us | 384.2 us | 2.08 |
| mean axis1 1000x1000 masked | 850.0 us | 372.2 us | 2.28 |
| median 1000000 masked | 7.40 ms | 1.21 ms | 6.10 |
| min 1000000 masked | 553.8 us | 270.7 us | 2.05 |
| multiply 1000000 masked | 692.9 us | 164.5 us | 4.21 |
| ptp 1000000 masked | 1.10 ms | 553.9 us | 1.99 |
| sin 1000000 masked | 6.78 ms | 6.28 ms | 1.08 |
| sort 1000000 masked | 22.90 ms | 2.94 ms | 7.78 |
| sqrt 100000 masked | 234.3 us | 100.8 us | 2.32 |
| sqrt 1000000 masked | 2.41 ms | 1.04 ms | 2.31 |
| std 1000000 masked | 3.09 ms | 1.50 ms | 2.06 |
| std axis0 1000x1000 masked | 2.95 ms | 2.68 ms | 1.10 |
| subtract 1000000 masked | 698.7 us | 164.9 us | 4.24 |
| sum 100000 masked | 61.5 us | 25.4 us | 2.42 |
| sum 1000000 masked | 599.4 us | 265.9 us | 2.25 |
| sum axis0 1000x1000 masked | 588.9 us | 630.4 us | 0.93 |
| var 100000 masked | 347.2 us | 120.3 us | 2.89 |
| var 1000000 masked | 3.14 ms | 1.56 ms | 2.02 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| append 2x1000000 | 191.3 us | 235.9 us | 0.81 |
| boolean mask 1000000 | 576.9 us | 324.2 us | 1.78 |
| broadcast_to copy 1000 -> 1000x1000 | 58.6 us | 55.8 us | 1.05 |
| column_stack 2x100000 | 34.4 us | 28.7 us | 1.20 |
| concatenate 2x1000 | 488 ns | 142 ns | 3.43 |
| concatenate 2x1000000 | 189.3 us | 196.3 us | 0.96 |
| concatenate axis0 2x256x256 | 12.4 us | 12.4 us | 1.00 |
| concatenate axis1 2x256x256 | 14.2 us | 11.5 us | 1.23 |
| extract 1000000 | 390.9 us | 409.6 us | 0.95 |
| flatnonzero 1000000 | 2.00 ms | 379.7 us | 5.27 |
| flatten transposed 1000x1000 | 430.4 us | 312.0 us | 1.38 |
| flip 1000000 | 194.6 us | 117.2 us | 1.66 |
| flipud copy 1000x1000 | 106.1 us | 113.3 us | 0.94 |
| hstack 2x256x256 | 14.9 us | 11.6 us | 1.29 |
| nonzero 1000000 | 2.00 ms | 378.2 us | 5.28 |
| pad constant 100000 | 16.1 us | 10.6 us | 1.52 |
| pad edge 256x256 | 18.4 us | 7.1 us | 2.59 |
| pad reflect 100000 | 16.6 us | 11.0 us | 1.51 |
| repeat 100000 x 5 | 110.9 us | 119.1 us | 0.93 |
| repeat axis0 256x256 x 3 | 15.2 us | 16.9 us | 0.90 |
| repeat axis1 256x256 x 3 | 53.5 us | 60.9 us | 0.88 |
| reshape copy 1000x1000 -> 500x2000 | 428.0 us | 301.3 us | 1.42 |
| resize 100000 -> 300000 | 31.3 us | 31.2 us | 1.00 |
| roll 100000 | 13.9 us | 10.2 us | 1.37 |
| roll 1000000 | 99.8 us | 95.4 us | 1.05 |
| roll axis1 1000x1000 | 112.9 us | 110.0 us | 1.03 |
| rot90 copy 1000x1000 | 428.3 us | 317.2 us | 1.35 |
| stack 2x100000 | 21.1 us | 21.4 us | 0.99 |
| stack 2x1000000 | 191.0 us | 190.8 us | 1.00 |
| swapaxes copy 1000x1000 | 425.5 us | 310.3 us | 1.37 |
| take 100000 of 1000000 | 65.5 us | 86.7 us | 0.76 |
| take 100000 of 1000000 axis0 1000x1000 | 48.77 ms | 50.60 ms | 0.96 |
| take_along_axis 256x256 | 120.8 us | 38.3 us | 3.16 |
| tile 1000 x 100 | 6.3 us | 4.9 us | 1.27 |
| tile 256x256 x (2,2) | 36.3 us | 40.3 us | 0.90 |
| transpose copy 1000x1000 | 431.4 us | 310.8 us | 1.39 |
| transpose copy 1024x1024 | 4.82 ms | 898.0 us | 5.37 |
| transpose copy 256x256 | 58.6 us | 27.9 us | 2.10 |
| transpose copy 64x64 | 1.1 us | 1.1 us | 0.95 |
| tril 1000x1000 | 619.8 us | 82.8 us | 7.48 |
| triu 1000x1000 | 619.0 us | 83.4 us | 7.42 |
| vstack 2x256x256 | 13.1 us | 12.3 us | 1.07 |
| where 1000 | 1.4 us | 297 ns | 4.86 |
| where 100000 | 38.3 us | 21.0 us | 1.82 |
| where 1000000 | 392.5 us | 204.5 us | 1.92 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanargmax 1000 | 4.0 us | 508 ns | 7.90 |
| nanargmax 100000 | 52.5 us | 52.5 us | 1.00 |
| nanargmax 1000000 | 514.4 us | 511.6 us | 1.01 |
| nanargmin 1000 | 4.0 us | 506 ns | 7.93 |
| nanargmin 100000 | 52.5 us | 51.7 us | 1.02 |
| nanargmin 1000000 | 504.9 us | 518.6 us | 0.97 |
| nancumsum 1000 | 4.7 us | 606 ns | 7.68 |
| nancumsum 100000 | 258.3 us | 56.6 us | 4.57 |
| nancumsum 1000000 | 2.60 ms | 573.1 us | 4.53 |
| nanmax 1000 | 1.6 us | 95 ns | 17.13 |
| nanmax 100000 | 6.0 us | 4.8 us | 1.24 |
| nanmax 1000000 | 54.7 us | 49.5 us | 1.10 |
| nanmax axis1 1000x1000 | 144.5 us | 180.5 us | 0.80 |
| nanmean 1000 | 5.6 us | 596 ns | 9.45 |
| nanmean 100000 | 79.9 us | 39.6 us | 2.02 |
| nanmean 1000000 | 717.6 us | 405.0 us | 1.77 |
| nanmean axis0 1000x1000 | 702.1 us | 409.1 us | 1.72 |
| nanmean axis1 1000x1000 | 738.5 us | 391.0 us | 1.89 |
| nanmedian 1000 | 8.7 us | 2.8 us | 3.06 |
| nanmedian 100000 | 298.3 us | 126.6 us | 2.36 |
| nanmedian 1000000 | 2.63 ms | 1.63 ms | 1.61 |
| nanmin 1000 | 1.6 us | 95 ns | 17.06 |
| nanmin 100000 | 5.9 us | 4.8 us | 1.24 |
| nanmin 1000000 | 54.8 us | 48.5 us | 1.13 |
| nanpercentile 100000 | 575.7 us | 126.0 us | 4.57 |
| nanprod 1000 | 3.1 us | 754 ns | 4.07 |
| nanprod 100000 | 98.7 us | 74.9 us | 1.32 |
| nanprod 1000000 | 978.8 us | 738.8 us | 1.32 |
| nanstd 1000 | 12.9 us | 1.3 us | 9.85 |
| nanstd 100000 | 173.2 us | 81.1 us | 2.14 |
| nanstd 1000000 | 1.60 ms | 1.74 ms | 0.92 |
| nanstd axis0 1000x1000 | 1.62 ms | 194.0 us | 8.37 |
| nansum 1000 | 2.6 us | 254 ns | 10.30 |
| nansum 100000 | 57.7 us | 25.5 us | 2.27 |
| nansum 1000000 | 523.2 us | 252.6 us | 2.07 |
| nansum axis0 1000x1000 | 516.5 us | 263.6 us | 1.96 |
| nansum axis1 1000x1000 | 538.3 us | 246.0 us | 2.19 |
| nanvar 1000 | 12.4 us | 1.3 us | 9.76 |
| nanvar 100000 | 172.0 us | 71.3 us | 2.41 |
| nanvar 1000000 | 1.60 ms | 1.60 ms | 1.00 |

## numerics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| convolve 10000 x 10000 full | 35.38 ms | 4.82 ms | 7.34 |
| convolve 100000 x 101 same | 2.68 ms | 501.3 us | 5.35 |
| convolve 100000 x 6 full | 73.9 us | 53.9 us | 1.37 |
| correlate 100000 x 101 same | 2.75 ms | 506.4 us | 5.43 |
| correlate 100000 x 101 valid | 2.72 ms | 505.8 us | 5.37 |
| interp 100000 in 1000 | 836.8 us | 922.1 us | 0.91 |
| trapezoid 1000000 | 490.4 us | 344.9 us | 1.42 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| Chebyshev call deg 5, 100000 | 237.0 us | 153.3 us | 1.55 |
| Chebyshev call deg 5, 1000000 | 7.10 ms | 1.59 ms | 4.45 |
| Hermite call deg 5, 100000 | 268.1 us | 143.3 us | 1.87 |
| Legendre call deg 5, 100000 | 320.8 us | 156.4 us | 2.05 |
| Polynomial call deg 5, 100000 | 176.5 us | 61.2 us | 2.89 |
| Polynomial call deg 5, 1000000 | 2.29 ms | 629.7 us | 3.63 |
| chebfit deg 10, 1000 | 104.8 us | 88.3 us | 1.19 |
| chebfit deg 5, 10000 | 358.3 us | 365.0 us | 0.98 |
| chebval deg 20, 100000 | 945.3 us | 286.3 us | 3.30 |
| chebvander deg 10, 100000 | 504.7 us | 368.8 us | 1.37 |
| hermval deg 20, 100000 | 1.09 ms | 297.4 us | 3.66 |
| legval deg 20, 100000 | 1.38 ms | 371.5 us | 3.71 |
| polyder deg 100 | 2.1 us | 136 ns | 15.04 |
| polydiv deg 100 by deg 20 | 522.6 us | 1.0 us | 513.30 |
| polyfit deg 10, 100000 | 12.04 ms | 7.45 ms | 1.62 |
| polyfit deg 3, 1000 | 54.8 us | 26.6 us | 2.06 |
| polyfit deg 5, 10000 | 638.9 us | 273.7 us | 2.33 |
| polyint deg 100 | 2.1 us | 173 ns | 12.28 |
| polymul deg 100 x deg 100 | 14.3 us | 876 ns | 16.31 |
| polynomial.polyfit deg 5, 10000 | 352.6 us | 365.9 us | 0.96 |
| polynomial.polyval deg 20, 100000 | 563.3 us | 181.6 us | 3.10 |
| polynomial.polyvander deg 10, 100000 | 300.6 us | 343.2 us | 0.88 |
| polyval deg 20, 100000 | 655.2 us | 605.5 us | 1.08 |
| polyval deg 20, 1000000 | 6.20 ms | 5.99 ms | 1.04 |
| polyval deg 5, 1000 | 6.0 us | 1.2 us | 5.01 |
| polyval deg 5, 100000 | 197.3 us | 113.1 us | 1.74 |
| polyval deg 5, 1000000 | 1.88 ms | 1.13 ms | 1.66 |
| roots deg 100 | 1.73 ms | 2.05 ms | 0.85 |
| roots deg 20 | 39.3 us | 32.0 us | 1.23 |
| roots deg 50 | 211.0 us | 178.9 us | 1.18 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState beta 1000000 | 36.95 ms | 31.87 ms | 1.16 |
| RandomState binomial 1000000 | 20.60 ms | 19.70 ms | 1.05 |
| RandomState exponential 1000000 | 7.16 ms | 5.90 ms | 1.21 |
| RandomState gamma 1000000 | 18.54 ms | 15.46 ms | 1.20 |
| RandomState normal 1000000 | 10.13 ms | 8.65 ms | 1.17 |
| RandomState permutation 100000 | 899.5 us | 508.6 us | 1.77 |
| RandomState poisson 1000000 | 35.85 ms | 40.18 ms | 0.89 |
| RandomState rand 1000 | 3.3 us | 2.1 us | 1.54 |
| RandomState rand 1000000 | 2.95 ms | 2.10 ms | 1.40 |
| RandomState randint 1000000 | 2.50 ms | 1.64 ms | 1.53 |
| RandomState randn 1000000 | 9.48 ms | 8.28 ms | 1.15 |
| RandomState shuffle 100000 | 880.8 us | 695.8 us | 1.27 |
| RandomState uniform 1000000 | 3.49 ms | 2.26 ms | 1.54 |
| default_rng beta 1000 | 27.9 us | 20.9 us | 1.33 |
| default_rng beta 100000 | 2.70 ms | 2.11 ms | 1.28 |
| default_rng beta 1000000 | 27.07 ms | 20.97 ms | 1.29 |
| default_rng binomial n 10 1000 | 20.1 us | 19.8 us | 1.02 |
| default_rng binomial n 10 100000 | 1.97 ms | 1.96 ms | 1.00 |
| default_rng binomial n 10 1000000 | 19.69 ms | 19.78 ms | 1.00 |
| default_rng binomial n 1000 1000 | 25.2 us | 34.0 us | 0.74 |
| default_rng binomial n 1000 100000 | 2.48 ms | 3.33 ms | 0.74 |
| default_rng binomial n 1000 1000000 | 24.81 ms | 33.10 ms | 0.75 |
| default_rng chisquare 1000000 | 13.99 ms | 10.80 ms | 1.30 |
| default_rng choice weighted 100000 of 100 | 2.78 ms | 442.3 us | 6.28 |
| default_rng choice with replacement 100000 of 1000 | 162.2 us | 132.3 us | 1.23 |
| default_rng choice without replacement 1000 of 1000000 | 11.8 us | 6.7 us | 1.75 |
| default_rng exponential 1000 | 4.2 us | 2.1 us | 1.97 |
| default_rng exponential 100000 | 376.8 us | 208.1 us | 1.81 |
| default_rng exponential 1000000 | 3.77 ms | 2.06 ms | 1.83 |
| default_rng gamma 1000 | 14.6 us | 10.2 us | 1.43 |
| default_rng gamma 100000 | 1.40 ms | 1.08 ms | 1.29 |
| default_rng gamma 1000000 | 14.10 ms | 10.65 ms | 1.32 |
| default_rng geometric 1000000 | 7.64 ms | 5.59 ms | 1.37 |
| default_rng gumbel 1000000 | 9.36 ms | 7.52 ms | 1.24 |
| default_rng hypergeometric 1000000 | 47.25 ms | 44.97 ms | 1.05 |
| default_rng integers 1000 | 3.5 us | 1.5 us | 2.32 |
| default_rng integers 100000 | 161.0 us | 142.8 us | 1.13 |
| default_rng integers 1000000 | 1.59 ms | 1.34 ms | 1.18 |
| default_rng laplace 1000000 | 10.55 ms | 4.70 ms | 2.25 |
| default_rng logistic 1000000 | 5.49 ms | 4.88 ms | 1.12 |
| default_rng lognormal 1000 | 11.5 us | 8.8 us | 1.31 |
| default_rng lognormal 100000 | 1.11 ms | 870.7 us | 1.28 |
| default_rng lognormal 1000000 | 11.09 ms | 8.64 ms | 1.28 |
| default_rng negative_binomial 1000000 | 47.16 ms | 34.67 ms | 1.36 |
| default_rng normal 1000 | 8.4 us | 5.4 us | 1.57 |
| default_rng normal 100000 | 814.2 us | 536.2 us | 1.52 |
| default_rng normal 1000000 | 8.41 ms | 5.34 ms | 1.57 |
| default_rng pareto 1000000 | 11.53 ms | 9.72 ms | 1.19 |
| default_rng permutation 100000 | 773.2 us | 543.9 us | 1.42 |
| default_rng permutation 1000000 | 7.46 ms | 5.23 ms | 1.43 |
| default_rng poisson lam 100 1000 | 23.1 us | 23.0 us | 1.00 |
| default_rng poisson lam 100 100000 | 2.24 ms | 2.30 ms | 0.97 |
| default_rng poisson lam 100 1000000 | 22.61 ms | 22.98 ms | 0.98 |
| default_rng poisson lam 5 1000 | 31.1 us | 22.7 us | 1.37 |
| default_rng poisson lam 5 100000 | 3.06 ms | 2.26 ms | 1.36 |
| default_rng poisson lam 5 1000000 | 30.73 ms | 22.39 ms | 1.37 |
| default_rng random 1000 | 2.8 us | 1.1 us | 2.53 |
| default_rng random 100000 | 242.2 us | 107.8 us | 2.25 |
| default_rng random 1000000 | 2.40 ms | 1.09 ms | 2.20 |
| default_rng random float32 1000000 | 1.27 ms | 715.6 us | 1.78 |
| default_rng rayleigh 1000000 | 4.11 ms | 2.26 ms | 1.82 |
| default_rng shuffle 100000 | 750.1 us | 534.7 us | 1.40 |
| default_rng shuffle 1000000 | 7.43 ms | 5.16 ms | 1.44 |
| default_rng standard_cauchy 1000000 | 15.50 ms | 10.43 ms | 1.49 |
| default_rng standard_exponential 1000 | 3.7 us | 2.1 us | 1.78 |
| default_rng standard_exponential 100000 | 327.6 us | 203.1 us | 1.61 |
| default_rng standard_exponential 1000000 | 3.28 ms | 2.03 ms | 1.61 |
| default_rng standard_gamma 1000000 | 24.93 ms | 22.79 ms | 1.09 |
| default_rng standard_normal 1000 | 7.6 us | 5.2 us | 1.47 |
| default_rng standard_normal 100000 | 719.0 us | 515.1 us | 1.40 |
| default_rng standard_normal 1000000 | 7.16 ms | 5.13 ms | 1.40 |
| default_rng standard_normal float32 1000000 | 6.99 ms | 5.76 ms | 1.21 |
| default_rng standard_t 1000000 | 21.31 ms | 16.75 ms | 1.27 |
| default_rng uniform 1000 | 3.4 us | 1.2 us | 2.76 |
| default_rng uniform 100000 | 250.9 us | 117.7 us | 2.13 |
| default_rng uniform 1000000 | 2.52 ms | 1.17 ms | 2.15 |
| default_rng weibull 1000000 | 9.76 ms | 8.74 ms | 1.12 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 1000 | 887 ns | 193 ns | 4.60 |
| any 100000 | 8.2 us | 10.2 us | 0.80 |
| any 1000000 | 85.5 us | 102.8 us | 0.83 |
| argmax 1000 | 180 ns | 124 ns | 1.46 |
| argmax 100000 | 6.5 us | 7.0 us | 0.92 |
| argmax 1000000 | 64.5 us | 70.9 us | 0.91 |
| argmax axis1 1000x1000 | 71.2 us | 160.6 us | 0.44 |
| argmax axis1 256x256 | 5.3 us | 12.4 us | 0.43 |
| argmax int64 100000 | 5.0 us | 5.1 us | 0.98 |
| argmax int64 1000000 | 55.2 us | 51.8 us | 1.06 |
| argmin 1000 | 184 ns | 121 ns | 1.52 |
| argmin 100000 | 6.6 us | 7.0 us | 0.94 |
| argmin 1000000 | 63.5 us | 69.9 us | 0.91 |
| argmin axis0 1000x1000 | 500.2 us | 115.6 us | 4.33 |
| argmin axis0 256x256 | 69.4 us | 7.3 us | 9.45 |
| average 1000 | 1.7 us | 94 ns | 18.06 |
| average 100000 | 13.7 us | 5.2 us | 2.60 |
| average 1000000 | 106.5 us | 53.3 us | 2.00 |
| average weighted 1000000 | 385.3 us | 514.6 us | 0.75 |
| count_nonzero 1000 | 474 ns | 117 ns | 4.04 |
| count_nonzero 100000 | 30.2 us | 14.2 us | 2.13 |
| count_nonzero 1000000 | 291.2 us | 142.2 us | 2.05 |
| cumprod 1000 | 2.6 us | 595 ns | 4.30 |
| cumprod 100000 | 212.3 us | 54.5 us | 3.90 |
| cumprod 1000000 | 2.12 ms | 554.8 us | 3.82 |
| cumsum 1000 | 2.6 us | 416 ns | 6.21 |
| cumsum 100000 | 214.2 us | 37.0 us | 5.79 |
| cumsum 1000000 | 2.19 ms | 372.8 us | 5.86 |
| cumsum axis0 1000x1000 | 2.16 ms | 1.92 ms | 1.12 |
| cumsum axis0 256x256 | 500.2 us | 100.5 us | 4.98 |
| cumsum axis1 1000x1000 | 2.14 ms | 753.2 us | 2.84 |
| cumsum axis1 256x256 | 140.4 us | 45.2 us | 3.11 |
| cumsum f32 100000 | 215.9 us | 37.1 us | 5.82 |
| cumsum f32 1000000 | 2.14 ms | 386.2 us | 5.54 |
| cumsum int64 100000 | 21.1 us | 19.0 us | 1.11 |
| cumsum int64 1000000 | 206.9 us | 187.9 us | 1.10 |
| diff 1000 | 1.2 us | 198 ns | 5.86 |
| diff 100000 | 11.9 us | 10.8 us | 1.10 |
| diff 1000000 | 111.3 us | 99.6 us | 1.12 |
| diff n=2 1000000 | 209.1 us | 209.8 us | 1.00 |
| max 1000 | 412 ns | 108 ns | 3.82 |
| max 100000 | 5.1 us | 7.0 us | 0.73 |
| max 1000000 | 52.8 us | 71.7 us | 0.74 |
| max axis0 1000x1000 | 101.3 us | 70.1 us | 1.45 |
| max axis0 256x256 | 9.6 us | 4.9 us | 1.94 |
| max axis1 1000x1000 | 99.1 us | 83.1 us | 1.19 |
| max axis1 256x256 | 14.8 us | 6.0 us | 2.48 |
| max f32 100000 | 2.6 us | 3.8 us | 0.69 |
| max f32 1000000 | 27.4 us | 40.4 us | 0.68 |
| max int64 100000 | 4.3 us | 5.2 us | 0.83 |
| max int64 1000000 | 53.7 us | 52.2 us | 1.03 |
| mean 1000 | 1.2 us | 85 ns | 14.46 |
| mean 100000 | 13.2 us | 4.9 us | 2.70 |
| mean 1000000 | 105.3 us | 52.6 us | 2.00 |
| mean axis0 1000x1000 | 77.7 us | 66.2 us | 1.17 |
| mean axis0 256x256 | 8.7 us | 4.8 us | 1.82 |
| mean axis1 1000x1000 | 115.0 us | 53.8 us | 2.14 |
| mean axis1 256x256 | 10.7 us | 2.8 us | 3.80 |
| median 1000 | 5.9 us | 3.2 us | 1.84 |
| median 100000 | 84.2 us | 88.8 us | 0.95 |
| median axis1 1000x1000 | 2.00 ms | 945.8 us | 2.11 |
| median axis1 256x256 | 83.9 us | 155.2 us | 0.54 |
| min 1000 | 402 ns | 110 ns | 3.67 |
| min 100000 | 5.2 us | 7.1 us | 0.73 |
| min 1000000 | 53.5 us | 72.8 us | 0.73 |
| min axis0 1000x1000 | 101.6 us | 71.7 us | 1.42 |
| min axis0 256x256 | 9.6 us | 5.0 us | 1.93 |
| prod 1000 | 871 ns | 587 ns | 1.48 |
| prod 100000 | 53.8 us | 54.8 us | 0.98 |
| prod 1000000 | 533.5 us | 565.2 us | 0.94 |
| ptp 1000 | 1.4 us | 401 ns | 3.46 |
| ptp 100000 | 10.9 us | 14.2 us | 0.77 |
| ptp 1000000 | 104.2 us | 140.1 us | 0.74 |
| ptp axis0 1000x1000 | 203.2 us | 149.3 us | 1.36 |
| ptp axis0 256x256 | 19.7 us | 9.9 us | 1.99 |
| std 1000 | 4.5 us | 165 ns | 26.99 |
| std 100000 | 47.1 us | 12.3 us | 3.85 |
| std 1000000 | 416.9 us | 117.2 us | 3.56 |
| std axis0 1000x1000 | 438.7 us | 170.7 us | 2.57 |
| std axis0 256x256 | 38.5 us | 11.3 us | 3.41 |
| std axis1 1000x1000 | 570.8 us | 120.2 us | 4.75 |
| std axis1 256x256 | 43.1 us | 8.7 us | 4.95 |
| sum 1000 | 454 ns | 82 ns | 5.56 |
| sum 100000 | 12.4 us | 4.9 us | 2.50 |
| sum 1000000 | 104.3 us | 61.9 us | 1.69 |
| sum axis0 1000x1000 | 77.1 us | 66.8 us | 1.15 |
| sum axis0 256x256 | 7.6 us | 4.7 us | 1.63 |
| sum axis1 1000x1000 | 115.3 us | 51.3 us | 2.25 |
| sum axis1 256x256 | 9.6 us | 2.7 us | 3.52 |
| sum c128 100000 | 14.2 us | 11.6 us | 1.23 |
| sum c128 1000000 | 138.5 us | 108.7 us | 1.27 |
| sum f32 100000 | 12.2 us | 3.5 us | 3.47 |
| sum f32 1000000 | 102.9 us | 37.0 us | 2.78 |
| sum int64 100000 | 9.6 us | 4.3 us | 2.23 |
| sum int64 1000000 | 93.7 us | 52.9 us | 1.77 |
| var 1000 | 4.2 us | 315 ns | 13.38 |
| var 100000 | 46.9 us | 32.7 us | 1.43 |
| var 1000000 | 415.0 us | 340.9 us | 1.22 |
| var axis0 1000x1000 | 437.1 us | 392.7 us | 1.11 |
| var axis0 256x256 | 37.8 us | 23.8 us | 1.58 |
| var axis1 1000x1000 | 577.6 us | 331.7 us | 1.74 |
| var axis1 256x256 | 43.1 us | 20.5 us | 2.10 |

## sets

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| intersect1d 100000 | 2.18 ms | 1.61 ms | 1.36 |
| isin 100000 in 1000 | 175.7 us | 65.6 us | 2.68 |
| isin 1000000 in 1000 | 1.73 ms | 607.3 us | 2.85 |
| isin floats 100000 in 1000 | 686.1 us | 77.8 us | 8.82 |
| isin invert 100000 in 1000 | 175.3 us | 66.6 us | 2.63 |
| setdiff1d 100000 | 2.19 ms | 1.19 ms | 1.85 |
| setxor1d 100000 | 2.18 ms | 1.48 ms | 1.47 |
| union1d 100000 | 2.35 ms | 1.54 ms | 1.53 |
| unique 1000000 ints | 10.05 ms | 1.04 ms | 9.70 |
| unique_all 100000 ints | 1.27 ms | 104.5 us | 12.12 |
| unique_counts 100000 ints | 278.3 us | 42.8 us | 6.51 |
| unique_inverse 100000 ints | 561.1 us | 71.1 us | 7.89 |
| unique_values 100000 ints | 1.00 ms | 41.2 us | 24.34 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argpartition 1000000 | 1.00 ms | 1.07 ms | 0.94 |
| argsort 1000 | 5.4 us | 3.1 us | 1.74 |
| argsort 100000 | 442.7 us | 261.4 us | 1.69 |
| argsort 1000000 | 4.79 ms | 1.07 ms | 4.49 |
| argsort axis1 256x256 | 173.0 us | 239.9 us | 0.72 |
| argsort int64 100000 | 255.1 us | 88.8 us | 2.87 |
| argsort int64 1000000 | 1.88 ms | 850.3 us | 2.22 |
| argsort presorted 1000000 | 1.20 ms | 359.0 us | 3.35 |
| argsort random 1000000 | 2.31 ms | 2.69 ms | 0.86 |
| lexsort 2 keys 100000 | 1.04 ms | 886.2 us | 1.17 |
| partition 100000 | 86.8 us | 75.9 us | 1.14 |
| partition 1000000 | 784.9 us | 235.8 us | 3.33 |
| searchsorted 1000 in 100000 | 12.1 us | 9.2 us | 1.32 |
| searchsorted 100000 in 1000000 | 1.31 ms | 1.05 ms | 1.25 |
| searchsorted right 100000 in 1000000 | 1.38 ms | 1.05 ms | 1.31 |
| sort 1000 | 2.0 us | 3.5 us | 0.57 |
| sort 100000 | 100.6 us | 76.0 us | 1.32 |
| sort 1000000 | 908.0 us | 248.9 us | 3.65 |
| sort axis0 1000x1000 | 2.58 ms | 2.08 ms | 1.24 |
| sort axis1 1000x1000 | 1.89 ms | 1.17 ms | 1.61 |
| sort f32 100000 | 76.2 us | 91.6 us | 0.83 |
| sort f32 1000000 | 781.8 us | 807.8 us | 0.97 |
| sort int64 100000 | 229.6 us | 46.3 us | 4.96 |
| sort int64 1000000 | 779.0 us | 469.0 us | 1.66 |
| sort presorted 1000000 | 1.02 ms | 246.1 us | 4.13 |
| sort random 1000000 | 1.10 ms | 2.21 ms | 0.50 |
| sort reversed 1000000 | 840.7 us | 226.6 us | 3.71 |
| unique 100000 ints | 1.08 ms | 104.5 us | 10.36 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 100000 | 74.0 us | 26.6 us | 2.79 |
| bincount 1000000 | 733.4 us | 265.0 us | 2.77 |
| bincount weighted 1000000 | 797.6 us | 335.2 us | 2.38 |
| corrcoef 100x10000 | 18.49 ms | 5.67 ms | 3.26 |
| corrcoef 10x10000 | 239.5 us | 81.6 us | 2.94 |
| corrcoef two vectors 100000 | 192.6 us | 131.7 us | 1.46 |
| cov 100x10000 | 18.49 ms | 5.52 ms | 3.35 |
| cov 10x10000 | 236.7 us | 81.7 us | 2.90 |
| cov two vectors 100000 | 189.1 us | 131.4 us | 1.44 |
| digitize 100000 into 100 bins | 457.0 us | 248.6 us | 1.84 |
| digitize 1000000 into 100 bins | 4.55 ms | 2.48 ms | 1.83 |
| histogram 1000 100 bins | 21.6 us | 2.4 us | 9.12 |
| histogram 100000 100 bins | 473.2 us | 226.7 us | 2.09 |
| histogram 1000000 100 bins | 4.54 ms | 2.34 ms | 1.94 |
| histogram 1000000 1000 bins | 4.56 ms | 2.36 ms | 1.94 |
| histogram weighted 1000000 100 bins | 4.69 ms | 4.13 ms | 1.14 |
| histogram2d 100000 50x50 bins | 1.32 ms | 1.38 ms | 0.95 |
| median 1000000 | 2.01 ms | 820.7 us | 2.45 |
| percentile 1000 | 16.8 us | 2.9 us | 5.76 |
| percentile 100000 | 336.2 us | 104.8 us | 3.21 |
| percentile 1000000 | 3.61 ms | 1.08 ms | 3.34 |
| quantile 3 levels 1000000 | 5.81 ms | 1.08 ms | 5.37 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 1000 | 3.8 us | 3.3 us | 1.14 |
| strings.add 100000 | 356.5 us | 322.3 us | 1.11 |
| strings.capitalize 1000 | 105.3 us | 4.0 us | 26.37 |
| strings.capitalize 100000 | 10.50 ms | 390.5 us | 26.90 |
| strings.center 100000 | 477.5 us | 545.7 us | 0.88 |
| strings.count 100000 | 416.4 us | 478.3 us | 0.87 |
| strings.endswith 100000 | 162.8 us | 178.3 us | 0.91 |
| strings.equal 100000 | 133.0 us | 133.2 us | 1.00 |
| strings.find 1000 | 6.2 us | 5.6 us | 1.12 |
| strings.find 100000 | 552.5 us | 551.2 us | 1.00 |
| strings.greater_equal 100000 | 183.8 us | 141.8 us | 1.30 |
| strings.isalnum 100000 | 2.11 ms | 621.5 us | 3.39 |
| strings.isalpha 100000 | 499.2 us | 132.1 us | 3.78 |
| strings.isdigit 100000 | 233.4 us | 149.0 us | 1.57 |
| strings.islower 100000 | 965.6 us | 308.4 us | 3.13 |
| strings.isupper 100000 | 436.7 us | 269.6 us | 1.62 |
| strings.less 100000 | 152.1 us | 140.8 us | 1.08 |
| strings.ljust 100000 | 469.9 us | 383.0 us | 1.23 |
| strings.lower 1000 | 93.5 us | 4.6 us | 20.44 |
| strings.lower 100000 | 9.16 ms | 456.8 us | 20.06 |
| strings.lstrip 100000 | 244.6 us | 224.7 us | 1.09 |
| strings.multiply 100000 | 609.0 us | 462.2 us | 1.32 |
| strings.not_equal 100000 | 163.4 us | 150.1 us | 1.09 |
| strings.replace 1000 | 20.3 us | 13.4 us | 1.51 |
| strings.replace 100000 | 1.45 ms | 1.34 ms | 1.08 |
| strings.rfind 100000 | 294.0 us | 93.7 us | 3.14 |
| strings.rjust 100000 | 436.3 us | 401.3 us | 1.09 |
| strings.rstrip 100000 | 233.8 us | 201.3 us | 1.16 |
| strings.startswith 1000 | 2.6 us | 1.6 us | 1.61 |
| strings.startswith 100000 | 188.0 us | 156.4 us | 1.20 |
| strings.str_len 100000 | 53.3 us | 25.5 us | 2.09 |
| strings.strip 100000 | 289.3 us | 276.7 us | 1.05 |
| strings.swapcase 100000 | 11.16 ms | 388.9 us | 28.69 |
| strings.title 1000 | 108.1 us | 72.6 us | 1.49 |
| strings.title 100000 | 10.81 ms | 7.35 ms | 1.47 |
| strings.upper 1000 | 94.2 us | 4.6 us | 20.55 |
| strings.upper 100000 | 9.42 ms | 462.8 us | 20.37 |
| strings.zfill 100000 | 449.9 us | 353.0 us | 1.27 |

## windows

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bartlett 100000 | 119.9 us | 31.1 us | 3.85 |
| bartlett 1000000 | 1.53 ms | 311.5 us | 4.90 |
| blackman 100000 | 1.38 ms | 1.21 ms | 1.14 |
| blackman 1000000 | 13.83 ms | 12.17 ms | 1.14 |
| hamming 100000 | 692.7 us | 608.4 us | 1.14 |
| hamming 1000000 | 6.90 ms | 6.05 ms | 1.14 |
| hanning 100000 | 685.8 us | 605.6 us | 1.13 |
| hanning 1000000 | 6.82 ms | 6.08 ms | 1.12 |
| kaiser 100000 | 2.07 ms | 233.5 us | 8.88 |
| kaiser 1000000 | 24.53 ms | 1.13 ms | 21.63 |
