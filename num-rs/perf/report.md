# num-rs against NumPy

133 cases compared of 133. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.55**; num-rs is faster in 109 cases, slower in 24.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 3.14 | add (1000,1000)+(1000,)  (1.75) |
| elementwise | 33 | 1.46 | exp 100000 (0.65) |
| fft | 6 | 1.19 | fft2 256x256 (0.89) |
| linalg | 19 | 1.91 | einsum trace ii 1000 (0.53) |
| ma | 6 | 2.09 | sqrt 1000000 masked (1.46) |
| manipulation | 11 | 1.10 | stack 2x1000000 (0.85) |
| nanfuncs | 3 | 1.58 | nanmax 1000000 (1.03) |
| polynomial | 2 | 1.98 | polyval deg 5, 1000000 (1.67) |
| random | 6 | 1.46 | RandomState randn 1000000 (1.16) |
| reductions | 22 | 1.34 | any 1000000 (0.84) |
| sorting | 8 | 1.40 | sort random 1000000 (0.60) |
| statistics | 6 | 2.35 | bincount 1000000 (1.13) |
| strings | 9 | 1.77 | strings.center 100000 (0.87) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.53 |
| sort random 1000000 | 1.15 ms | 1.91 ms | 0.60 |
| exp 100000 | 43.2 us | 66.6 us | 0.65 |
| isnan 1000000 | 70.7 us | 99.4 us | 0.71 |
| power 1000 | 2.0 us | 2.8 us | 0.72 |
| exp 1000000 | 483.6 us | 670.5 us | 0.72 |
| argsort 1000000 | 4.49 ms | 6.22 ms | 0.72 |
| any 1000000 | 85.9 us | 101.6 us | 0.84 |
| stack 2x1000000 | 195.9 us | 229.9 us | 0.85 |
| maximum 1000000 | 159.8 us | 187.2 us | 0.85 |
| any 100000 | 8.7 us | 10.2 us | 0.85 |
| take 100000 of 1000000 | 67.4 us | 78.3 us | 0.86 |
| strings.center 100000 | 490.4 us | 561.8 us | 0.87 |
| fft2 256x256 | 481.6 us | 542.5 us | 0.89 |
| cumsum 1000000 | 2.20 ms | 2.44 ms | 0.90 |
| concatenate 2x1000000 | 190.3 us | 210.9 us | 0.90 |
| multiply 1000000 | 111.4 us | 123.4 us | 0.90 |
| add 1000000 | 111.2 us | 123.1 us | 0.90 |
| roll 1000000 | 100.6 us | 109.7 us | 0.92 |
| add astype f32 1000000 | 78.5 us | 83.3 us | 0.94 |
| where 1000000 | 398.4 us | 418.5 us | 0.95 |
| absolute 1000000 | 114.8 us | 119.4 us | 0.96 |
| max 1000000 | 50.3 us | 50.7 us | 0.99 |
| min 1000000 | 50.4 us | 50.7 us | 0.99 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 206.4 us | 117.8 us | 1.75 |
| multiply (1000,1)*(1,1000) | 324.4 us | 57.6 us | 5.64 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 336 ns | 86 ns | 3.92 |
| absolute 100000 | 11.2 us | 10.0 us | 1.12 |
| absolute 1000000 | 114.8 us | 119.4 us | 0.96 |
| add 1000 | 315 ns | 121 ns | 2.59 |
| add 100000 | 11.4 us | 10.6 us | 1.07 |
| add 1000000 | 111.2 us | 123.1 us | 0.90 |
| add astype f32 1000000 | 78.5 us | 83.3 us | 0.94 |
| clip 1000 | 1.4 us | 88 ns | 15.82 |
| clip 100000 | 21.5 us | 10.4 us | 2.06 |
| clip 1000000 | 210.9 us | 116.6 us | 1.81 |
| divide 1000 | 446 ns | 251 ns | 1.78 |
| divide 100000 | 20.9 us | 19.8 us | 1.05 |
| divide 1000000 | 205.8 us | 188.5 us | 1.09 |
| exp 1000 | 716 ns | 695 ns | 1.03 |
| exp 100000 | 43.2 us | 66.6 us | 0.65 |
| exp 1000000 | 483.6 us | 670.5 us | 0.72 |
| isnan 1000000 | 70.7 us | 99.4 us | 0.71 |
| maximum 1000 | 317 ns | 113 ns | 2.79 |
| maximum 100000 | 17.3 us | 16.2 us | 1.07 |
| maximum 1000000 | 159.8 us | 187.2 us | 0.85 |
| multiply 1000 | 313 ns | 120 ns | 2.61 |
| multiply 100000 | 11.7 us | 10.6 us | 1.10 |
| multiply 1000000 | 111.4 us | 123.4 us | 0.90 |
| power 1000 | 2.0 us | 2.8 us | 0.72 |
| power 100000 | 159.5 us | 159.0 us | 1.00 |
| power 1000000 | 1.66 ms | 877.1 us | 1.90 |
| power arrays 1000000 | 1.03 ms | 849.5 us | 1.22 |
| sin 1000 | 6.6 us | 3.5 us | 1.88 |
| sin 100000 | 631.2 us | 345.6 us | 1.83 |
| sin 1000000 | 6.55 ms | 3.46 ms | 1.89 |
| sqrt 1000 | 924 ns | 405 ns | 2.28 |
| sqrt 100000 | 70.6 us | 34.4 us | 2.05 |
| sqrt 1000000 | 714.4 us | 359.4 us | 1.99 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.5 us | 4.7 us | 1.38 |
| fft 1024 | 6.4 us | 3.6 us | 1.78 |
| fft 1048576 | 12.57 ms | 11.05 ms | 1.14 |
| fft 65536 | 381.3 us | 333.8 us | 1.14 |
| fft2 256x256 | 481.6 us | 542.5 us | 0.89 |
| rfft 1048576 | 4.18 ms | 4.14 ms | 1.01 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 950.5 us | 789.7 us | 1.20 |
| det 256 | 1.43 ms | 701.4 us | 2.03 |
| dot vectors 1000000 | 368.0 us | 193.1 us | 1.91 |
| eig 128 | 2.10 ms | 1.78 ms | 1.18 |
| eigh 256 | 7.86 ms | 4.51 ms | 1.74 |
| einsum ij,jk->ik 128 | 314.7 us | 174.7 us | 1.80 |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.53 |
| inv 128 | 712.6 us | 435.6 us | 1.64 |
| inv 256 | 5.21 ms | 2.64 ms | 1.97 |
| lstsq 200x50 | 259.5 us | 235.9 us | 1.10 |
| matmul 256 | 3.59 ms | 522.4 us | 6.88 |
| matmul 512 | 27.40 ms | 2.25 ms | 12.18 |
| matmul 64 | 53.6 us | 27.8 us | 1.92 |
| norm 1000000 | 364.8 us | 196.5 us | 1.86 |
| pinv 128 | 3.32 ms | 1.55 ms | 2.14 |
| qr 256 | 6.78 ms | 3.64 ms | 1.86 |
| solve 128 | 193.1 us | 133.8 us | 1.44 |
| solve 512 | 10.33 ms | 4.24 ms | 2.44 |
| svd 128 | 2.07 ms | 1.33 ms | 1.56 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 688.7 us | 167.3 us | 4.12 |
| divide 1000000 masked | 2.30 ms | 1.34 ms | 1.72 |
| filled 1000000 masked | 529.0 us | 229.8 us | 2.30 |
| mean 1000000 masked | 800.7 us | 430.7 us | 1.86 |
| sqrt 1000000 masked | 2.45 ms | 1.68 ms | 1.46 |
| sum 1000000 masked | 590.1 us | 313.4 us | 1.88 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 580.5 us | 343.8 us | 1.69 |
| concatenate 2x1000000 | 190.3 us | 210.9 us | 0.90 |
| flip 1000000 | 191.7 us | 116.4 us | 1.65 |
| repeat 100000 x 5 | 112.2 us | 91.2 us | 1.23 |
| reshape copy 1000x1000 -> 500x2000 | 430.0 us | 382.7 us | 1.12 |
| roll 1000000 | 100.6 us | 109.7 us | 0.92 |
| stack 2x1000000 | 195.9 us | 229.9 us | 0.85 |
| take 100000 of 1000000 | 67.4 us | 78.3 us | 0.86 |
| tile 1000 x 100 | 6.2 us | 5.4 us | 1.15 |
| transpose copy 1000x1000 | 430.7 us | 379.0 us | 1.14 |
| where 1000000 | 398.4 us | 418.5 us | 0.95 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 55.0 us | 53.2 us | 1.03 |
| nanmean 1000000 | 736.9 us | 384.8 us | 1.92 |
| nansum 1000000 | 538.5 us | 271.0 us | 1.99 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 651.5 us | 277.2 us | 2.35 |
| polyval deg 5, 1000000 | 2.43 ms | 1.46 ms | 1.67 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 2.99 ms | 2.08 ms | 1.44 |
| RandomState randn 1000000 | 9.64 ms | 8.28 ms | 1.16 |
| default_rng integers 1000000 | 1.61 ms | 1.23 ms | 1.31 |
| default_rng permutation 100000 | 782.0 us | 536.8 us | 1.46 |
| default_rng random 1000000 | 2.43 ms | 1.08 ms | 2.26 |
| default_rng standard_normal 1000000 | 7.27 ms | 5.50 ms | 1.32 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.7 us | 10.2 us | 0.85 |
| any 1000000 | 85.9 us | 101.6 us | 0.84 |
| argmax 100000 | 6.8 us | 4.5 us | 1.53 |
| argmax 1000000 | 64.0 us | 50.6 us | 1.27 |
| cumsum 100000 | 226.7 us | 81.1 us | 2.79 |
| cumsum 1000000 | 2.20 ms | 2.44 ms | 0.90 |
| max 100000 | 5.4 us | 4.5 us | 1.21 |
| max 1000000 | 50.3 us | 50.7 us | 0.99 |
| max axis1 1000x1000 | 99.2 us | 62.2 us | 1.59 |
| mean 100000 | 13.6 us | 6.3 us | 2.16 |
| mean 1000000 | 107.1 us | 66.0 us | 1.62 |
| mean axis0 1000x1000 | 84.7 us | 74.7 us | 1.13 |
| min 100000 | 5.4 us | 4.5 us | 1.21 |
| min 1000000 | 50.4 us | 50.7 us | 0.99 |
| std 100000 | 49.8 us | 34.2 us | 1.46 |
| std 1000000 | 420.4 us | 361.6 us | 1.16 |
| sum 100000 | 13.0 us | 6.4 us | 2.04 |
| sum 1000000 | 111.0 us | 73.8 us | 1.50 |
| sum axis0 1000x1000 | 83.2 us | 72.8 us | 1.14 |
| sum axis1 1000x1000 | 115.6 us | 62.6 us | 1.85 |
| var 100000 | 49.4 us | 34.3 us | 1.44 |
| var 1000000 | 417.5 us | 362.2 us | 1.15 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 460.2 us | 355.3 us | 1.30 |
| argsort 1000000 | 4.49 ms | 6.22 ms | 0.72 |
| partition 1000000 | 813.6 us | 234.9 us | 3.46 |
| searchsorted 100000 in 1000000 | 1.34 ms | 1.04 ms | 1.29 |
| sort 100000 | 102.5 us | 76.2 us | 1.35 |
| sort 1000000 | 907.8 us | 233.6 us | 3.89 |
| sort random 1000000 | 1.15 ms | 1.91 ms | 0.60 |
| unique 100000 ints | 1.05 ms | 922.2 us | 1.14 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 743.6 us | 656.2 us | 1.13 |
| corrcoef 100x10000 | 18.73 ms | 6.11 ms | 3.06 |
| cov 100x10000 | 18.89 ms | 6.03 ms | 3.13 |
| histogram 1000000 100 bins | 4.54 ms | 2.55 ms | 1.78 |
| median 1000000 | 2.04 ms | 864.1 us | 2.37 |
| percentile 1000000 | 3.69 ms | 1.01 ms | 3.67 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 361.0 us | 317.6 us | 1.14 |
| strings.center 100000 | 490.4 us | 561.8 us | 0.87 |
| strings.count 100000 | 421.3 us | 405.0 us | 1.04 |
| strings.find 100000 | 558.7 us | 527.9 us | 1.06 |
| strings.isalpha 100000 | 506.0 us | 117.7 us | 4.30 |
| strings.replace 100000 | 1.49 ms | 1.31 ms | 1.14 |
| strings.startswith 100000 | 192.2 us | 163.0 us | 1.18 |
| strings.strip 100000 | 291.0 us | 278.2 us | 1.05 |
| strings.upper 100000 | 10.03 ms | 383.0 us | 26.20 |
