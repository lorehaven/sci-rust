# num-rs against NumPy

125 cases compared of 125. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **0.86**; num-rs is faster in 58 cases, slower in 67.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 2.38 | add (1000,1000)+(1000,)  (1.62) |
| elementwise | 32 | 0.76 | add astype f32 1000000 (0.14) |
| fft | 6 | 0.48 | fft 1000 (not a power of two) (0.18) |
| linalg | 19 | 1.60 | einsum trace ii 1000 (0.51) |
| ma | 6 | 1.07 | add 1000000 masked (0.51) |
| manipulation | 11 | 0.73 | take 100000 of 1000000 (0.21) |
| nanfuncs | 3 | 1.11 | nanmax 1000000 (0.86) |
| polynomial | 2 | 0.96 | polyfit deg 5, 10000 (0.46) |
| random | 6 | 1.41 | default_rng integers 1000000 (1.04) |
| reductions | 22 | 0.73 | std 1000000 (0.34) |
| sorting | 7 | 0.63 | searchsorted 100000 in 1000000 (0.37) |
| statistics | 6 | 0.66 | corrcoef 100x10000 (0.50) |
| strings | 3 | 0.40 | strings.add 100000 (0.10) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 358.8 us | 3.48 ms | 0.10 |
| add astype f32 1000000 | 85.6 us | 594.9 us | 0.14 |
| fft 1000 (not a power of two) | 6.5 us | 35.8 us | 0.18 |
| take 100000 of 1000000 | 59.3 us | 288.4 us | 0.21 |
| exp 1000000 | 484.2 us | 2.21 ms | 0.22 |
| exp 100000 | 49.8 us | 210.6 us | 0.24 |
| power 100000 | 165.7 us | 589.3 us | 0.28 |
| power 1000000 | 1.68 ms | 5.91 ms | 0.28 |
| strings.find 100000 | 561.4 us | 1.85 ms | 0.30 |
| exp 1000 | 705 ns | 2.1 us | 0.33 |
| std 1000000 | 411.2 us | 1.21 ms | 0.34 |
| power 1000 | 2.1 us | 5.9 us | 0.35 |
| rfft 1048576 | 4.37 ms | 11.74 ms | 0.37 |
| searchsorted 100000 in 1000000 | 1.33 ms | 3.56 ms | 0.37 |
| var 1000000 | 426.3 us | 1.09 ms | 0.39 |
| partition 1000000 | 782.9 us | 1.99 ms | 0.39 |
| min 100000 | 5.3 us | 12.9 us | 0.41 |
| max 100000 | 5.3 us | 12.9 us | 0.41 |
| max 1000000 | 52.6 us | 127.1 us | 0.41 |
| maximum 1000000 | 167.8 us | 400.1 us | 0.42 |
| min 1000000 | 54.5 us | 129.2 us | 0.42 |
| maximum 100000 | 16.8 us | 39.8 us | 0.42 |
| sort 1000000 | 833.0 us | 1.95 ms | 0.43 |
| polyfit deg 5, 10000 | 657.8 us | 1.42 ms | 0.46 |
| fft2 256x256 | 449.2 us | 927.4 us | 0.48 |
| roll 1000000 | 115.6 us | 231.9 us | 0.50 |
| corrcoef 100x10000 | 18.86 ms | 37.39 ms | 0.50 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.51 |
| divide 1000000 | 203.2 us | 400.1 us | 0.51 |
| cov 100x10000 | 18.83 ms | 37.04 ms | 0.51 |
| add 1000000 masked | 697.7 us | 1.37 ms | 0.51 |
| isnan 1000000 | 72.2 us | 140.4 us | 0.51 |
| repeat 100000 x 5 | 111.8 us | 216.5 us | 0.52 |
| argmax 100000 | 6.7 us | 12.9 us | 0.52 |
| any 100000 | 8.0 us | 15.2 us | 0.53 |
| argmax 1000000 | 67.9 us | 127.5 us | 0.53 |
| sort 100000 | 105.7 us | 194.4 us | 0.54 |
| reshape copy 1000x1000 -> 500x2000 | 433.5 us | 790.9 us | 0.55 |
| transpose copy 1000x1000 | 433.1 us | 787.7 us | 0.55 |
| divide 100000 | 20.8 us | 37.5 us | 0.55 |
| any 1000000 | 87.4 us | 151.4 us | 0.58 |
| fft 65536 | 392.6 us | 659.9 us | 0.59 |
| median 1000000 | 2.05 ms | 3.33 ms | 0.62 |
| cumsum 1000000 | 2.29 ms | 3.54 ms | 0.65 |
| bincount 1000000 | 741.8 us | 1.13 ms | 0.66 |
| sum axis0 1000x1000 | 79.2 us | 119.1 us | 0.66 |
| mean axis0 1000x1000 | 80.6 us | 120.8 us | 0.67 |
| fft 1048576 | 13.17 ms | 19.67 ms | 0.67 |
| sqrt 1000000 masked | 2.35 ms | 3.50 ms | 0.67 |
| histogram 1000000 100 bins | 4.57 ms | 6.65 ms | 0.69 |
| max axis1 1000x1000 | 104.0 us | 140.5 us | 0.74 |
| divide 1000000 masked | 2.33 ms | 3.11 ms | 0.75 |
| mean 1000000 | 111.5 us | 145.7 us | 0.76 |
| maximum 1000 | 347 ns | 436 ns | 0.80 |
| multiply 1000000 | 110.3 us | 137.0 us | 0.80 |
| add 1000000 | 109.3 us | 134.3 us | 0.81 |
| nanmax 1000000 | 59.9 us | 69.5 us | 0.86 |
| argsort 1000000 | 5.16 ms | 5.97 ms | 0.87 |
| multiply 100000 | 11.2 us | 12.8 us | 0.87 |
| add 100000 | 11.3 us | 12.7 us | 0.89 |
| lstsq 200x50 | 271.1 us | 291.3 us | 0.93 |
| boolean mask 1000000 | 581.6 us | 623.3 us | 0.93 |
| mean 100000 | 13.9 us | 14.8 us | 0.94 |
| where 1000000 | 403.6 us | 418.9 us | 0.96 |
| absolute 1000000 | 115.9 us | 117.1 us | 0.99 |
| fft 1024 | 6.3 us | 6.4 us | 0.99 |
| concatenate 2x1000000 | 195.6 us | 196.1 us | 1.00 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 220.9 us | 136.3 us | 1.62 |
| multiply (1000,1)*(1,1000) | 311.7 us | 89.1 us | 3.50 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 344 ns | 127 ns | 2.70 |
| absolute 100000 | 11.4 us | 10.8 us | 1.06 |
| absolute 1000000 | 115.9 us | 117.1 us | 0.99 |
| add 1000 | 335 ns | 161 ns | 2.08 |
| add 100000 | 11.3 us | 12.7 us | 0.89 |
| add 1000000 | 109.3 us | 134.3 us | 0.81 |
| add astype f32 1000000 | 85.6 us | 594.9 us | 0.14 |
| clip 1000 | 1.4 us | 220 ns | 6.44 |
| clip 100000 | 22.0 us | 18.6 us | 1.18 |
| clip 1000000 | 214.4 us | 185.3 us | 1.16 |
| divide 1000 | 454 ns | 402 ns | 1.13 |
| divide 100000 | 20.8 us | 37.5 us | 0.55 |
| divide 1000000 | 203.2 us | 400.1 us | 0.51 |
| exp 1000 | 705 ns | 2.1 us | 0.33 |
| exp 100000 | 49.8 us | 210.6 us | 0.24 |
| exp 1000000 | 484.2 us | 2.21 ms | 0.22 |
| isnan 1000000 | 72.2 us | 140.4 us | 0.51 |
| maximum 1000 | 347 ns | 436 ns | 0.80 |
| maximum 100000 | 16.8 us | 39.8 us | 0.42 |
| maximum 1000000 | 167.8 us | 400.1 us | 0.42 |
| multiply 1000 | 333 ns | 160 ns | 2.08 |
| multiply 100000 | 11.2 us | 12.8 us | 0.87 |
| multiply 1000000 | 110.3 us | 137.0 us | 0.80 |
| power 1000 | 2.1 us | 5.9 us | 0.35 |
| power 100000 | 165.7 us | 589.3 us | 0.28 |
| power 1000000 | 1.68 ms | 5.91 ms | 0.28 |
| sin 1000 | 6.8 us | 6.1 us | 1.12 |
| sin 100000 | 659.8 us | 607.5 us | 1.09 |
| sin 1000000 | 6.52 ms | 6.07 ms | 1.07 |
| sqrt 1000 | 958 ns | 746 ns | 1.28 |
| sqrt 100000 | 71.1 us | 69.1 us | 1.03 |
| sqrt 1000000 | 713.5 us | 712.3 us | 1.00 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.5 us | 35.8 us | 0.18 |
| fft 1024 | 6.3 us | 6.4 us | 0.99 |
| fft 1048576 | 13.17 ms | 19.67 ms | 0.67 |
| fft 65536 | 392.6 us | 659.9 us | 0.59 |
| fft2 256x256 | 449.2 us | 927.4 us | 0.48 |
| rfft 1048576 | 4.37 ms | 11.74 ms | 0.37 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 944.7 us | 887.8 us | 1.06 |
| det 256 | 1.40 ms | 781.1 us | 1.80 |
| dot vectors 1000000 | 369.4 us | 192.8 us | 1.92 |
| eig 128 | 2.14 ms | 2.05 ms | 1.04 |
| eigh 256 | 7.74 ms | 5.62 ms | 1.38 |
| einsum ij,jk->ik 128 | 315.3 us | 252.3 us | 1.25 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.51 |
| inv 128 | 713.6 us | 528.9 us | 1.35 |
| inv 256 | 5.30 ms | 3.52 ms | 1.51 |
| lstsq 200x50 | 271.1 us | 291.3 us | 0.93 |
| matmul 256 | 3.61 ms | 561.9 us | 6.43 |
| matmul 512 | 27.32 ms | 3.44 ms | 7.95 |
| matmul 64 | 53.0 us | 32.5 us | 1.63 |
| norm 1000000 | 365.3 us | 203.7 us | 1.79 |
| pinv 128 | 3.35 ms | 1.94 ms | 1.73 |
| qr 256 | 6.78 ms | 4.71 ms | 1.44 |
| solve 128 | 194.2 us | 146.7 us | 1.32 |
| solve 512 | 10.25 ms | 5.04 ms | 2.04 |
| svd 128 | 2.07 ms | 1.66 ms | 1.25 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 697.7 us | 1.37 ms | 0.51 |
| divide 1000000 masked | 2.33 ms | 3.11 ms | 0.75 |
| filled 1000000 masked | 494.4 us | 263.7 us | 1.87 |
| mean 1000000 masked | 780.8 us | 489.0 us | 1.60 |
| sqrt 1000000 masked | 2.35 ms | 3.50 ms | 0.67 |
| sum 1000000 masked | 593.0 us | 302.1 us | 1.96 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 581.6 us | 623.3 us | 0.93 |
| concatenate 2x1000000 | 195.6 us | 196.1 us | 1.00 |
| flip 1000000 | 191.2 us | 121.4 us | 1.58 |
| repeat 100000 x 5 | 111.8 us | 216.5 us | 0.52 |
| reshape copy 1000x1000 -> 500x2000 | 433.5 us | 790.9 us | 0.55 |
| roll 1000000 | 115.6 us | 231.9 us | 0.50 |
| stack 2x1000000 | 204.6 us | 199.4 us | 1.03 |
| take 100000 of 1000000 | 59.3 us | 288.4 us | 0.21 |
| tile 1000 x 100 | 6.7 us | 5.1 us | 1.32 |
| transpose copy 1000x1000 | 433.1 us | 787.7 us | 0.55 |
| where 1000000 | 403.6 us | 418.9 us | 0.96 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 59.9 us | 69.5 us | 0.86 |
| nanmean 1000000 | 751.0 us | 630.7 us | 1.19 |
| nansum 1000000 | 538.6 us | 407.9 us | 1.32 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 657.8 us | 1.42 ms | 0.46 |
| polyval deg 5, 1000000 | 2.21 ms | 1.11 ms | 1.99 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 3.00 ms | 2.16 ms | 1.39 |
| RandomState randn 1000000 | 9.67 ms | 8.48 ms | 1.14 |
| default_rng integers 1000000 | 1.61 ms | 1.55 ms | 1.04 |
| default_rng permutation 100000 | 785.3 us | 558.6 us | 1.41 |
| default_rng random 1000000 | 2.44 ms | 971.5 us | 2.51 |
| default_rng standard_normal 1000000 | 7.28 ms | 5.34 ms | 1.36 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.0 us | 15.2 us | 0.53 |
| any 1000000 | 87.4 us | 151.4 us | 0.58 |
| argmax 100000 | 6.7 us | 12.9 us | 0.52 |
| argmax 1000000 | 67.9 us | 127.5 us | 0.53 |
| cumsum 100000 | 227.4 us | 80.3 us | 2.83 |
| cumsum 1000000 | 2.29 ms | 3.54 ms | 0.65 |
| max 100000 | 5.3 us | 12.9 us | 0.41 |
| max 1000000 | 52.6 us | 127.1 us | 0.41 |
| max axis1 1000x1000 | 104.0 us | 140.5 us | 0.74 |
| mean 100000 | 13.9 us | 14.8 us | 0.94 |
| mean 1000000 | 111.5 us | 145.7 us | 0.76 |
| mean axis0 1000x1000 | 80.6 us | 120.8 us | 0.67 |
| min 100000 | 5.3 us | 12.9 us | 0.41 |
| min 1000000 | 54.5 us | 129.2 us | 0.42 |
| std 100000 | 49.9 us | 46.7 us | 1.07 |
| std 1000000 | 411.2 us | 1.21 ms | 0.34 |
| sum 100000 | 13.2 us | 6.9 us | 1.90 |
| sum 1000000 | 110.6 us | 80.1 us | 1.38 |
| sum axis0 1000x1000 | 79.2 us | 119.1 us | 0.66 |
| sum axis1 1000x1000 | 120.6 us | 75.5 us | 1.60 |
| var 100000 | 49.8 us | 36.5 us | 1.36 |
| var 1000000 | 426.3 us | 1.09 ms | 0.39 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 410.0 us | 360.2 us | 1.14 |
| argsort 1000000 | 5.16 ms | 5.97 ms | 0.87 |
| partition 1000000 | 782.9 us | 1.99 ms | 0.39 |
| searchsorted 100000 in 1000000 | 1.33 ms | 3.56 ms | 0.37 |
| sort 100000 | 105.7 us | 194.4 us | 0.54 |
| sort 1000000 | 833.0 us | 1.95 ms | 0.43 |
| unique 100000 ints | 1.13 ms | 933.3 us | 1.21 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 741.8 us | 1.13 ms | 0.66 |
| corrcoef 100x10000 | 18.86 ms | 37.39 ms | 0.50 |
| cov 100x10000 | 18.83 ms | 37.04 ms | 0.51 |
| histogram 1000000 100 bins | 4.57 ms | 6.65 ms | 0.69 |
| median 1000000 | 2.05 ms | 3.33 ms | 0.62 |
| percentile 1000000 | 3.68 ms | 3.15 ms | 1.17 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 358.8 us | 3.48 ms | 0.10 |
| strings.find 100000 | 561.4 us | 1.85 ms | 0.30 |
| strings.upper 100000 | 9.31 ms | 4.62 ms | 2.02 |
