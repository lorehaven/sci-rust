# num-rs against NumPy

133 cases compared of 133. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.54**; num-rs is faster in 110 cases, slower in 23.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 3.24 | add (1000,1000)+(1000,)  (1.73) |
| elementwise | 33 | 1.53 | exp 100000 (0.65) |
| fft | 6 | 1.04 | fft 1000 (not a power of two) (0.55) |
| linalg | 19 | 1.95 | einsum trace ii 1000 (0.50) |
| ma | 6 | 2.11 | sqrt 1000000 masked (1.39) |
| manipulation | 11 | 1.07 | take 100000 of 1000000 (0.84) |
| nanfuncs | 3 | 1.61 | nanmax 1000000 (1.11) |
| polynomial | 2 | 0.84 | polyfit deg 5, 10000 (0.51) |
| random | 6 | 1.46 | RandomState randn 1000000 (1.17) |
| reductions | 22 | 1.37 | any 100000 (0.84) |
| sorting | 8 | 1.44 | sort random 1000000 (0.76) |
| statistics | 6 | 2.03 | histogram 1000000 100 bins (0.77) |
| strings | 9 | 1.81 | strings.center 100000 (0.89) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.50 |
| polyfit deg 5, 10000 | 640.7 us | 1.25 ms | 0.51 |
| fft 1000 (not a power of two) | 6.4 us | 11.7 us | 0.55 |
| exp 100000 | 43.3 us | 66.3 us | 0.65 |
| isnan 1000000 | 70.2 us | 98.4 us | 0.71 |
| power 1000 | 2.0 us | 2.8 us | 0.73 |
| exp 1000000 | 491.6 us | 674.0 us | 0.73 |
| sort random 1000000 | 1.10 ms | 1.45 ms | 0.76 |
| histogram 1000000 100 bins | 4.48 ms | 5.81 ms | 0.77 |
| argsort 1000000 | 4.62 ms | 5.90 ms | 0.78 |
| take 100000 of 1000000 | 58.6 us | 69.8 us | 0.84 |
| any 100000 | 8.5 us | 10.1 us | 0.84 |
| any 1000000 | 87.7 us | 101.3 us | 0.87 |
| strings.center 100000 | 481.3 us | 538.1 us | 0.89 |
| transpose copy 1000x1000 | 425.9 us | 469.7 us | 0.91 |
| stack 2x1000000 | 192.3 us | 211.9 us | 0.91 |
| reshape copy 1000x1000 -> 500x2000 | 426.9 us | 465.7 us | 0.92 |
| concatenate 2x1000000 | 190.6 us | 207.7 us | 0.92 |
| rfft 1048576 | 4.36 ms | 4.58 ms | 0.95 |
| cumsum 1000000 | 2.27 ms | 2.38 ms | 0.96 |
| fft2 256x256 | 528.2 us | 540.1 us | 0.98 |
| where 1000000 | 393.3 us | 396.5 us | 0.99 |
| add 1000000 | 103.0 us | 103.4 us | 1.00 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 200.4 us | 115.9 us | 1.73 |
| multiply (1000,1)*(1,1000) | 332.6 us | 54.9 us | 6.05 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 346 ns | 87 ns | 4.00 |
| absolute 100000 | 11.5 us | 10.0 us | 1.16 |
| absolute 1000000 | 101.8 us | 94.3 us | 1.08 |
| add 1000 | 322 ns | 110 ns | 2.94 |
| add 100000 | 11.5 us | 10.7 us | 1.08 |
| add 1000000 | 103.0 us | 103.4 us | 1.00 |
| add astype f32 1000000 | 87.6 us | 83.7 us | 1.05 |
| clip 1000 | 1.4 us | 89 ns | 16.15 |
| clip 100000 | 21.7 us | 10.3 us | 2.10 |
| clip 1000000 | 205.1 us | 97.4 us | 2.10 |
| divide 1000 | 449 ns | 235 ns | 1.91 |
| divide 100000 | 21.4 us | 19.6 us | 1.09 |
| divide 1000000 | 192.8 us | 186.2 us | 1.04 |
| exp 1000 | 711 ns | 681 ns | 1.04 |
| exp 100000 | 43.3 us | 66.3 us | 0.65 |
| exp 1000000 | 491.6 us | 674.0 us | 0.73 |
| isnan 1000000 | 70.2 us | 98.4 us | 0.71 |
| maximum 1000 | 323 ns | 112 ns | 2.88 |
| maximum 100000 | 16.4 us | 16.3 us | 1.01 |
| maximum 1000000 | 155.5 us | 146.2 us | 1.06 |
| multiply 1000 | 321 ns | 109 ns | 2.95 |
| multiply 100000 | 11.5 us | 10.7 us | 1.08 |
| multiply 1000000 | 101.5 us | 99.8 us | 1.02 |
| power 1000 | 2.0 us | 2.8 us | 0.73 |
| power 100000 | 166.2 us | 156.5 us | 1.06 |
| power 1000000 | 1.65 ms | 866.5 us | 1.91 |
| power arrays 1000000 | 1.03 ms | 851.9 us | 1.21 |
| sin 1000 | 6.7 us | 3.5 us | 1.92 |
| sin 100000 | 669.6 us | 346.6 us | 1.93 |
| sin 1000000 | 6.46 ms | 3.48 ms | 1.86 |
| sqrt 1000 | 961 ns | 380 ns | 2.53 |
| sqrt 100000 | 71.3 us | 34.2 us | 2.09 |
| sqrt 1000000 | 710.9 us | 346.3 us | 2.05 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.4 us | 11.7 us | 0.55 |
| fft 1024 | 6.3 us | 3.6 us | 1.77 |
| fft 1048576 | 12.84 ms | 10.78 ms | 1.19 |
| fft 65536 | 372.7 us | 315.7 us | 1.18 |
| fft2 256x256 | 528.2 us | 540.1 us | 0.98 |
| rfft 1048576 | 4.36 ms | 4.58 ms | 0.95 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 922.0 us | 782.9 us | 1.18 |
| det 256 | 1.34 ms | 677.8 us | 1.98 |
| dot vectors 1000000 | 364.0 us | 186.5 us | 1.95 |
| eig 128 | 2.16 ms | 1.78 ms | 1.22 |
| eigh 256 | 7.59 ms | 4.53 ms | 1.68 |
| einsum ij,jk->ik 128 | 311.5 us | 142.7 us | 2.18 |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.50 |
| inv 128 | 709.2 us | 463.1 us | 1.53 |
| inv 256 | 5.12 ms | 2.76 ms | 1.85 |
| lstsq 200x50 | 258.9 us | 232.7 us | 1.11 |
| matmul 256 | 3.52 ms | 513.3 us | 6.86 |
| matmul 512 | 27.09 ms | 1.93 ms | 14.01 |
| matmul 64 | 54.3 us | 20.9 us | 2.59 |
| norm 1000000 | 361.5 us | 184.2 us | 1.96 |
| pinv 128 | 3.27 ms | 1.51 ms | 2.16 |
| qr 256 | 6.68 ms | 3.62 ms | 1.85 |
| solve 128 | 189.1 us | 132.3 us | 1.43 |
| solve 512 | 9.99 ms | 4.16 ms | 2.40 |
| svd 128 | 2.04 ms | 1.32 ms | 1.55 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 664.2 us | 166.8 us | 3.98 |
| divide 1000000 masked | 2.00 ms | 1.33 ms | 1.50 |
| filled 1000000 masked | 499.1 us | 195.1 us | 2.56 |
| mean 1000000 masked | 769.4 us | 386.2 us | 1.99 |
| sqrt 1000000 masked | 2.33 ms | 1.67 ms | 1.39 |
| sum 1000000 masked | 578.2 us | 277.6 us | 2.08 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 578.9 us | 341.3 us | 1.70 |
| concatenate 2x1000000 | 190.6 us | 207.7 us | 0.92 |
| flip 1000000 | 188.1 us | 99.1 us | 1.90 |
| repeat 100000 x 5 | 112.1 us | 106.6 us | 1.05 |
| reshape copy 1000x1000 -> 500x2000 | 426.9 us | 465.7 us | 0.92 |
| roll 1000000 | 99.8 us | 94.5 us | 1.06 |
| stack 2x1000000 | 192.3 us | 211.9 us | 0.91 |
| take 100000 of 1000000 | 58.6 us | 69.8 us | 0.84 |
| tile 1000 x 100 | 5.6 us | 5.5 us | 1.02 |
| transpose copy 1000x1000 | 425.9 us | 469.7 us | 0.91 |
| where 1000000 | 393.3 us | 396.5 us | 0.99 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 54.0 us | 48.7 us | 1.11 |
| nanmean 1000000 | 718.8 us | 391.7 us | 1.84 |
| nansum 1000000 | 525.5 us | 254.8 us | 2.06 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 640.7 us | 1.25 ms | 0.51 |
| polyval deg 5, 1000000 | 1.92 ms | 1.41 ms | 1.36 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 2.98 ms | 2.23 ms | 1.34 |
| RandomState randn 1000000 | 9.58 ms | 8.19 ms | 1.17 |
| default_rng integers 1000000 | 1.60 ms | 1.15 ms | 1.39 |
| default_rng permutation 100000 | 775.5 us | 541.9 us | 1.43 |
| default_rng random 1000000 | 2.41 ms | 1.05 ms | 2.30 |
| default_rng standard_normal 1000000 | 7.19 ms | 5.30 ms | 1.36 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.5 us | 10.1 us | 0.84 |
| any 1000000 | 87.7 us | 101.3 us | 0.87 |
| argmax 100000 | 6.6 us | 4.5 us | 1.46 |
| argmax 1000000 | 66.7 us | 51.0 us | 1.31 |
| cumsum 100000 | 226.5 us | 81.1 us | 2.79 |
| cumsum 1000000 | 2.27 ms | 2.38 ms | 0.96 |
| max 100000 | 5.3 us | 4.5 us | 1.17 |
| max 1000000 | 52.5 us | 50.8 us | 1.03 |
| max axis1 1000x1000 | 102.6 us | 61.8 us | 1.66 |
| mean 100000 | 13.8 us | 6.4 us | 2.15 |
| mean 1000000 | 109.8 us | 65.5 us | 1.68 |
| mean axis0 1000x1000 | 87.2 us | 66.1 us | 1.32 |
| min 100000 | 5.3 us | 4.5 us | 1.18 |
| min 1000000 | 52.4 us | 50.3 us | 1.04 |
| std 100000 | 49.6 us | 33.8 us | 1.46 |
| std 1000000 | 425.5 us | 360.5 us | 1.18 |
| sum 100000 | 13.0 us | 6.4 us | 2.02 |
| sum 1000000 | 109.3 us | 69.8 us | 1.57 |
| sum axis0 1000x1000 | 85.6 us | 65.4 us | 1.31 |
| sum axis1 1000x1000 | 118.8 us | 62.7 us | 1.90 |
| var 100000 | 49.2 us | 34.0 us | 1.45 |
| var 1000000 | 424.8 us | 354.7 us | 1.20 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 424.3 us | 345.8 us | 1.23 |
| argsort 1000000 | 4.62 ms | 5.90 ms | 0.78 |
| partition 1000000 | 795.1 us | 216.7 us | 3.67 |
| searchsorted 100000 in 1000000 | 1.38 ms | 1.04 ms | 1.33 |
| sort 100000 | 104.6 us | 75.5 us | 1.39 |
| sort 1000000 | 731.4 us | 228.9 us | 3.19 |
| sort random 1000000 | 1.10 ms | 1.45 ms | 0.76 |
| unique 100000 ints | 1.07 ms | 903.9 us | 1.19 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 733.6 us | 633.3 us | 1.16 |
| corrcoef 100x10000 | 18.42 ms | 6.03 ms | 3.06 |
| cov 100x10000 | 18.44 ms | 5.95 ms | 3.10 |
| histogram 1000000 100 bins | 4.48 ms | 5.81 ms | 0.77 |
| median 1000000 | 1.99 ms | 867.5 us | 2.30 |
| percentile 1000000 | 3.64 ms | 1.01 ms | 3.60 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 353.9 us | 317.9 us | 1.11 |
| strings.center 100000 | 481.3 us | 538.1 us | 0.89 |
| strings.count 100000 | 416.8 us | 372.9 us | 1.12 |
| strings.find 100000 | 549.0 us | 524.2 us | 1.05 |
| strings.isalpha 100000 | 498.4 us | 116.5 us | 4.28 |
| strings.replace 100000 | 1.46 ms | 1.29 ms | 1.13 |
| strings.startswith 100000 | 189.1 us | 157.4 us | 1.20 |
| strings.strip 100000 | 290.2 us | 264.4 us | 1.10 |
| strings.upper 100000 | 9.17 ms | 332.9 us | 27.55 |
