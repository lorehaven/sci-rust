# num-rs against NumPy

133 cases compared of 133. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.41**; num-rs is faster in 101 cases, slower in 32.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 3.14 | add (1000,1000)+(1000,)  (1.71) |
| elementwise | 33 | 1.37 | exp 100000 (0.51) |
| fft | 6 | 1.00 | fft 1000 (not a power of two) (0.55) |
| linalg | 19 | 1.90 | einsum trace ii 1000 (0.52) |
| ma | 6 | 2.01 | sqrt 1000000 masked (1.07) |
| manipulation | 11 | 1.17 | transpose copy 1000x1000 (0.91) |
| nanfuncs | 3 | 1.64 | nanmax 1000000 (1.13) |
| polynomial | 2 | 0.94 | polyfit deg 5, 10000 (0.50) |
| random | 6 | 1.47 | RandomState randn 1000000 (1.17) |
| reductions | 22 | 1.20 | mean 1000000 (0.75) |
| sorting | 8 | 0.84 | sort 100000 (0.54) |
| statistics | 6 | 1.72 | histogram 1000000 100 bins (0.78) |
| strings | 9 | 1.74 | strings.center 100000 (0.87) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 637.2 us | 1.26 ms | 0.50 |
| exp 100000 | 44.1 us | 86.2 us | 0.51 |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.52 |
| sort 100000 | 101.1 us | 186.3 us | 0.54 |
| add astype f32 1000000 | 92.7 us | 168.4 us | 0.55 |
| fft 1000 (not a power of two) | 6.4 us | 11.6 us | 0.55 |
| partition 1000000 | 797.9 us | 1.41 ms | 0.57 |
| exp 1000000 | 453.4 us | 725.2 us | 0.63 |
| power 1000 | 1.9 us | 2.8 us | 0.70 |
| sort random 1000000 | 1.15 ms | 1.63 ms | 0.71 |
| isnan 1000000 | 67.0 us | 93.1 us | 0.72 |
| sort 1000000 | 1.03 ms | 1.41 ms | 0.73 |
| mean 1000000 | 107.5 us | 142.8 us | 0.75 |
| exp 1000 | 667 ns | 880 ns | 0.76 |
| any 100000 | 7.8 us | 10.2 us | 0.77 |
| histogram 1000000 100 bins | 4.58 ms | 5.90 ms | 0.78 |
| maximum 1000000 | 163.0 us | 209.5 us | 0.78 |
| fft2 256x256 | 459.5 us | 542.7 us | 0.85 |
| any 1000000 | 87.0 us | 102.5 us | 0.85 |
| maximum 100000 | 16.4 us | 19.3 us | 0.85 |
| mean 100000 | 13.0 us | 15.2 us | 0.86 |
| strings.center 100000 | 481.2 us | 554.9 us | 0.87 |
| argsort 1000000 | 4.86 ms | 5.56 ms | 0.87 |
| rfft 1048576 | 4.00 ms | 4.52 ms | 0.89 |
| transpose copy 1000x1000 | 425.8 us | 467.5 us | 0.91 |
| take 100000 of 1000000 | 69.8 us | 74.3 us | 0.94 |
| reshape copy 1000x1000 -> 500x2000 | 426.5 us | 452.7 us | 0.94 |
| strings.count 100000 | 417.1 us | 423.9 us | 0.98 |
| min 1000000 | 48.7 us | 49.2 us | 0.99 |
| add 1000000 | 119.7 us | 120.5 us | 0.99 |
| multiply 1000000 | 118.8 us | 119.6 us | 0.99 |
| max 1000000 | 49.0 us | 49.1 us | 1.00 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 199.3 us | 116.6 us | 1.71 |
| multiply (1000,1)*(1,1000) | 318.1 us | 55.1 us | 5.77 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 332 ns | 89 ns | 3.71 |
| absolute 100000 | 11.1 us | 10.3 us | 1.08 |
| absolute 1000000 | 121.9 us | 117.0 us | 1.04 |
| add 1000 | 317 ns | 110 ns | 2.89 |
| add 100000 | 11.2 us | 10.8 us | 1.04 |
| add 1000000 | 119.7 us | 120.5 us | 0.99 |
| add astype f32 1000000 | 92.7 us | 168.4 us | 0.55 |
| clip 1000 | 1.4 us | 90 ns | 15.12 |
| clip 100000 | 21.0 us | 10.4 us | 2.01 |
| clip 1000000 | 204.1 us | 115.4 us | 1.77 |
| divide 1000 | 434 ns | 236 ns | 1.84 |
| divide 100000 | 20.2 us | 19.7 us | 1.02 |
| divide 1000000 | 185.0 us | 183.4 us | 1.01 |
| exp 1000 | 667 ns | 880 ns | 0.76 |
| exp 100000 | 44.1 us | 86.2 us | 0.51 |
| exp 1000000 | 453.4 us | 725.2 us | 0.63 |
| isnan 1000000 | 67.0 us | 93.1 us | 0.72 |
| maximum 1000 | 338 ns | 194 ns | 1.74 |
| maximum 100000 | 16.4 us | 19.3 us | 0.85 |
| maximum 1000000 | 163.0 us | 209.5 us | 0.78 |
| multiply 1000 | 312 ns | 110 ns | 2.84 |
| multiply 100000 | 11.2 us | 10.8 us | 1.04 |
| multiply 1000000 | 118.8 us | 119.6 us | 0.99 |
| power 1000 | 1.9 us | 2.8 us | 0.70 |
| power 100000 | 160.0 us | 159.4 us | 1.00 |
| power 1000000 | 1.58 ms | 856.6 us | 1.84 |
| power arrays 1000000 | 932.4 us | 836.4 us | 1.11 |
| sin 1000 | 6.5 us | 3.5 us | 1.84 |
| sin 100000 | 627.9 us | 346.4 us | 1.81 |
| sin 1000000 | 6.19 ms | 3.46 ms | 1.79 |
| sqrt 1000 | 906 ns | 381 ns | 2.38 |
| sqrt 100000 | 68.0 us | 34.1 us | 1.99 |
| sqrt 1000000 | 670.1 us | 352.1 us | 1.90 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.4 us | 11.6 us | 0.55 |
| fft 1024 | 6.3 us | 3.6 us | 1.76 |
| fft 1048576 | 12.33 ms | 10.71 ms | 1.15 |
| fft 65536 | 380.5 us | 324.1 us | 1.17 |
| fft2 256x256 | 459.5 us | 542.7 us | 0.85 |
| rfft 1048576 | 4.00 ms | 4.52 ms | 0.89 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 952.8 us | 778.0 us | 1.22 |
| det 256 | 1.35 ms | 694.9 us | 1.94 |
| dot vectors 1000000 | 363.3 us | 190.7 us | 1.91 |
| eig 128 | 2.09 ms | 1.75 ms | 1.19 |
| eigh 256 | 7.76 ms | 4.47 ms | 1.74 |
| einsum ij,jk->ik 128 | 312.0 us | 175.6 us | 1.78 |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.52 |
| inv 128 | 706.7 us | 461.9 us | 1.53 |
| inv 256 | 5.19 ms | 2.73 ms | 1.90 |
| lstsq 200x50 | 258.0 us | 236.6 us | 1.09 |
| matmul 256 | 3.45 ms | 492.8 us | 7.01 |
| matmul 512 | 27.03 ms | 2.11 ms | 12.83 |
| matmul 64 | 50.2 us | 27.5 us | 1.83 |
| norm 1000000 | 361.6 us | 170.2 us | 2.13 |
| pinv 128 | 3.28 ms | 1.55 ms | 2.12 |
| qr 256 | 6.72 ms | 3.56 ms | 1.89 |
| solve 128 | 190.4 us | 134.7 us | 1.41 |
| solve 512 | 10.02 ms | 4.12 ms | 2.43 |
| svd 128 | 2.03 ms | 1.32 ms | 1.53 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 710.2 us | 168.5 us | 4.21 |
| divide 1000000 masked | 2.17 ms | 1.82 ms | 1.19 |
| filled 1000000 masked | 516.6 us | 189.8 us | 2.72 |
| mean 1000000 masked | 797.4 us | 382.9 us | 2.08 |
| sqrt 1000000 masked | 2.43 ms | 2.27 ms | 1.07 |
| sum 1000000 masked | 604.0 us | 277.0 us | 2.18 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 578.6 us | 324.2 us | 1.78 |
| concatenate 2x1000000 | 191.4 us | 189.0 us | 1.01 |
| flip 1000000 | 192.0 us | 96.4 us | 1.99 |
| repeat 100000 x 5 | 111.3 us | 90.2 us | 1.23 |
| reshape copy 1000x1000 -> 500x2000 | 426.5 us | 452.7 us | 0.94 |
| roll 1000000 | 115.9 us | 95.1 us | 1.22 |
| stack 2x1000000 | 192.6 us | 189.4 us | 1.02 |
| take 100000 of 1000000 | 69.8 us | 74.3 us | 0.94 |
| tile 1000 x 100 | 6.0 us | 5.1 us | 1.18 |
| transpose copy 1000x1000 | 425.8 us | 467.5 us | 0.91 |
| where 1000000 | 399.0 us | 366.6 us | 1.09 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 55.4 us | 49.0 us | 1.13 |
| nanmean 1000000 | 750.1 us | 396.9 us | 1.89 |
| nansum 1000000 | 545.8 us | 264.0 us | 2.07 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 637.2 us | 1.26 ms | 0.50 |
| polyval deg 5, 1000000 | 1.98 ms | 1.13 ms | 1.75 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 2.96 ms | 2.06 ms | 1.44 |
| RandomState randn 1000000 | 9.49 ms | 8.08 ms | 1.17 |
| default_rng integers 1000000 | 1.59 ms | 1.21 ms | 1.32 |
| default_rng permutation 100000 | 761.3 us | 534.2 us | 1.43 |
| default_rng random 1000000 | 2.43 ms | 1.05 ms | 2.32 |
| default_rng standard_normal 1000000 | 7.18 ms | 5.12 ms | 1.40 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 7.8 us | 10.2 us | 0.77 |
| any 1000000 | 87.0 us | 102.5 us | 0.85 |
| argmax 100000 | 6.4 us | 4.7 us | 1.38 |
| argmax 1000000 | 64.4 us | 48.9 us | 1.32 |
| cumsum 100000 | 214.2 us | 80.4 us | 2.66 |
| cumsum 1000000 | 2.20 ms | 2.15 ms | 1.03 |
| max 100000 | 5.0 us | 4.6 us | 1.08 |
| max 1000000 | 49.0 us | 49.1 us | 1.00 |
| max axis1 1000x1000 | 99.6 us | 61.7 us | 1.61 |
| mean 100000 | 13.0 us | 15.2 us | 0.86 |
| mean 1000000 | 107.5 us | 142.8 us | 0.75 |
| mean axis0 1000x1000 | 77.2 us | 74.4 us | 1.04 |
| min 100000 | 5.0 us | 4.7 us | 1.08 |
| min 1000000 | 48.7 us | 49.2 us | 0.99 |
| std 100000 | 47.7 us | 33.9 us | 1.41 |
| std 1000000 | 411.0 us | 354.1 us | 1.16 |
| sum 100000 | 12.2 us | 6.8 us | 1.79 |
| sum 1000000 | 106.7 us | 70.9 us | 1.51 |
| sum axis0 1000x1000 | 77.5 us | 72.5 us | 1.07 |
| sum axis1 1000x1000 | 115.3 us | 62.7 us | 1.84 |
| var 100000 | 47.3 us | 34.2 us | 1.39 |
| var 1000000 | 410.6 us | 353.2 us | 1.16 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 432.3 us | 347.7 us | 1.24 |
| argsort 1000000 | 4.86 ms | 5.56 ms | 0.87 |
| partition 1000000 | 797.9 us | 1.41 ms | 0.57 |
| searchsorted 100000 in 1000000 | 1.33 ms | 1.04 ms | 1.28 |
| sort 100000 | 101.1 us | 186.3 us | 0.54 |
| sort 1000000 | 1.03 ms | 1.41 ms | 0.73 |
| sort random 1000000 | 1.15 ms | 1.63 ms | 0.71 |
| unique 100000 ints | 1.04 ms | 914.8 us | 1.14 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 737.6 us | 647.6 us | 1.14 |
| corrcoef 100x10000 | 18.43 ms | 6.02 ms | 3.06 |
| cov 100x10000 | 18.61 ms | 5.97 ms | 3.12 |
| histogram 1000000 100 bins | 4.58 ms | 5.90 ms | 0.78 |
| median 1000000 | 2.00 ms | 1.44 ms | 1.39 |
| percentile 1000000 | 3.60 ms | 1.65 ms | 2.19 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 355.0 us | 314.0 us | 1.13 |
| strings.center 100000 | 481.2 us | 554.9 us | 0.87 |
| strings.count 100000 | 417.1 us | 423.9 us | 0.98 |
| strings.find 100000 | 549.0 us | 519.2 us | 1.06 |
| strings.isalpha 100000 | 498.0 us | 119.9 us | 4.15 |
| strings.replace 100000 | 1.46 ms | 1.29 ms | 1.13 |
| strings.startswith 100000 | 187.3 us | 157.2 us | 1.19 |
| strings.strip 100000 | 289.0 us | 282.6 us | 1.02 |
| strings.upper 100000 | 9.15 ms | 359.2 us | 25.48 |
