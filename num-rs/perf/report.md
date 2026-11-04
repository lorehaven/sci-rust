# num-rs against NumPy

133 cases compared of 133. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.28**; num-rs is faster in 90 cases, slower in 43.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 3.30 | add (1000,1000)+(1000,)  (1.87) |
| elementwise | 33 | 1.37 | exp 100000 (0.48) |
| fft | 6 | 0.98 | fft 1000 (not a power of two) (0.55) |
| linalg | 19 | 1.93 | einsum trace ii 1000 (0.52) |
| ma | 6 | 1.30 | add 1000000 masked (0.49) |
| manipulation | 11 | 1.02 | repeat 100000 x 5 (0.60) |
| nanfuncs | 3 | 1.53 | nanmax 1000000 (1.09) |
| polynomial | 2 | 0.91 | polyfit deg 5, 10000 (0.51) |
| random | 6 | 1.44 | default_rng integers 1000000 (1.13) |
| reductions | 22 | 1.17 | max axis1 1000x1000 (0.61) |
| sorting | 8 | 0.78 | sort 100000 (0.51) |
| statistics | 6 | 1.37 | median 1000000 (0.63) |
| strings | 9 | 0.92 | strings.count 100000 (0.46) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.count 100000 | 421.5 us | 908.3 us | 0.46 |
| exp 100000 | 40.3 us | 84.2 us | 0.48 |
| add astype f32 1000000 | 91.4 us | 188.2 us | 0.49 |
| add 1000000 masked | 678.3 us | 1.39 ms | 0.49 |
| strings.find 100000 | 554.3 us | 1.13 ms | 0.49 |
| sort 100000 | 101.6 us | 200.0 us | 0.51 |
| polyfit deg 5, 10000 | 648.2 us | 1.27 ms | 0.51 |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.52 |
| strings.isalpha 100000 | 504.8 us | 971.3 us | 0.52 |
| strings.strip 100000 | 291.0 us | 547.2 us | 0.53 |
| sort 1000000 | 814.9 us | 1.49 ms | 0.55 |
| fft 1000 (not a power of two) | 6.5 us | 11.8 us | 0.55 |
| partition 1000000 | 803.7 us | 1.45 ms | 0.55 |
| strings.center 100000 | 485.2 us | 863.0 us | 0.56 |
| repeat 100000 x 5 | 111.9 us | 185.8 us | 0.60 |
| max axis1 1000x1000 | 98.3 us | 161.1 us | 0.61 |
| exp 1000000 | 480.1 us | 768.3 us | 0.62 |
| median 1000000 | 2.02 ms | 3.18 ms | 0.63 |
| strings.replace 100000 | 1.48 ms | 2.28 ms | 0.65 |
| sort random 1000000 | 1.06 ms | 1.60 ms | 0.66 |
| concatenate 2x1000000 | 199.9 us | 289.1 us | 0.69 |
| power 1000 | 2.0 us | 2.8 us | 0.69 |
| isnan 1000000 | 67.7 us | 92.8 us | 0.73 |
| mean 1000000 | 107.7 us | 145.7 us | 0.74 |
| strings.add 100000 | 361.6 us | 481.6 us | 0.75 |
| histogram 1000000 100 bins | 4.47 ms | 5.91 ms | 0.76 |
| exp 1000 | 676 ns | 858 ns | 0.79 |
| maximum 1000000 | 158.1 us | 199.7 us | 0.79 |
| argsort 1000000 | 4.55 ms | 5.69 ms | 0.80 |
| any 100000 | 8.2 us | 10.2 us | 0.81 |
| fft2 256x256 | 450.3 us | 553.9 us | 0.81 |
| any 1000000 | 84.5 us | 102.5 us | 0.82 |
| take 100000 of 1000000 | 64.7 us | 77.3 us | 0.84 |
| add 1000000 | 101.3 us | 120.1 us | 0.84 |
| maximum 100000 | 16.1 us | 18.8 us | 0.85 |
| multiply 1000000 | 104.6 us | 120.4 us | 0.87 |
| mean 100000 | 13.1 us | 14.9 us | 0.88 |
| rfft 1048576 | 4.10 ms | 4.64 ms | 0.88 |
| roll 1000000 | 100.7 us | 111.6 us | 0.90 |
| cumsum 1000000 | 2.18 ms | 2.39 ms | 0.91 |
| sqrt 1000000 masked | 2.39 ms | 2.56 ms | 0.93 |
| power 100000 | 159.6 us | 164.2 us | 0.97 |
| transpose copy 1000x1000 | 429.4 us | 435.9 us | 0.99 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 200.4 us | 107.5 us | 1.87 |
| multiply (1000,1)*(1,1000) | 319.8 us | 54.7 us | 5.85 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 336 ns | 89 ns | 3.78 |
| absolute 100000 | 11.2 us | 10.2 us | 1.10 |
| absolute 1000000 | 122.0 us | 105.7 us | 1.15 |
| add 1000 | 316 ns | 109 ns | 2.89 |
| add 100000 | 11.4 us | 10.8 us | 1.05 |
| add 1000000 | 101.3 us | 120.1 us | 0.84 |
| add astype f32 1000000 | 91.4 us | 188.2 us | 0.49 |
| clip 1000 | 1.4 us | 91 ns | 15.06 |
| clip 100000 | 20.9 us | 10.4 us | 2.01 |
| clip 1000000 | 198.3 us | 103.5 us | 1.92 |
| divide 1000 | 438 ns | 233 ns | 1.88 |
| divide 100000 | 20.2 us | 20.0 us | 1.01 |
| divide 1000000 | 204.8 us | 186.2 us | 1.10 |
| exp 1000 | 676 ns | 858 ns | 0.79 |
| exp 100000 | 40.3 us | 84.2 us | 0.48 |
| exp 1000000 | 480.1 us | 768.3 us | 0.62 |
| isnan 1000000 | 67.7 us | 92.8 us | 0.73 |
| maximum 1000 | 321 ns | 199 ns | 1.61 |
| maximum 100000 | 16.1 us | 18.8 us | 0.85 |
| maximum 1000000 | 158.1 us | 199.7 us | 0.79 |
| multiply 1000 | 314 ns | 109 ns | 2.88 |
| multiply 100000 | 11.3 us | 10.8 us | 1.05 |
| multiply 1000000 | 104.6 us | 120.4 us | 0.87 |
| power 1000 | 2.0 us | 2.8 us | 0.69 |
| power 100000 | 159.6 us | 164.2 us | 0.97 |
| power 1000000 | 1.60 ms | 865.7 us | 1.85 |
| power arrays 1000000 | 973.4 us | 830.8 us | 1.17 |
| sin 1000 | 6.6 us | 3.5 us | 1.87 |
| sin 100000 | 641.7 us | 348.4 us | 1.84 |
| sin 1000000 | 6.29 ms | 3.47 ms | 1.81 |
| sqrt 1000 | 932 ns | 384 ns | 2.43 |
| sqrt 100000 | 68.6 us | 34.6 us | 1.98 |
| sqrt 1000000 | 689.2 us | 349.7 us | 1.97 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.5 us | 11.8 us | 0.55 |
| fft 1024 | 6.4 us | 3.6 us | 1.78 |
| fft 1048576 | 12.50 ms | 10.83 ms | 1.15 |
| fft 65536 | 381.2 us | 341.9 us | 1.11 |
| fft2 256x256 | 450.3 us | 553.9 us | 0.81 |
| rfft 1048576 | 4.10 ms | 4.64 ms | 0.88 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 943.7 us | 784.3 us | 1.20 |
| det 256 | 1.40 ms | 668.5 us | 2.09 |
| dot vectors 1000000 | 366.8 us | 188.7 us | 1.94 |
| eig 128 | 2.10 ms | 1.79 ms | 1.17 |
| eigh 256 | 7.74 ms | 4.53 ms | 1.71 |
| einsum ij,jk->ik 128 | 313.6 us | 176.0 us | 1.78 |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.52 |
| inv 128 | 708.2 us | 450.5 us | 1.57 |
| inv 256 | 5.22 ms | 2.70 ms | 1.94 |
| lstsq 200x50 | 260.4 us | 236.0 us | 1.10 |
| matmul 256 | 3.57 ms | 525.7 us | 6.80 |
| matmul 512 | 27.41 ms | 2.14 ms | 12.80 |
| matmul 64 | 53.1 us | 20.7 us | 2.57 |
| norm 1000000 | 364.4 us | 189.2 us | 1.93 |
| pinv 128 | 3.33 ms | 1.57 ms | 2.12 |
| qr 256 | 6.77 ms | 3.53 ms | 1.92 |
| solve 128 | 192.0 us | 135.0 us | 1.42 |
| solve 512 | 10.24 ms | 4.47 ms | 2.29 |
| svd 128 | 2.09 ms | 1.34 ms | 1.56 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 678.3 us | 1.39 ms | 0.49 |
| divide 1000000 masked | 2.14 ms | 1.98 ms | 1.08 |
| filled 1000000 masked | 472.0 us | 196.7 us | 2.40 |
| mean 1000000 masked | 771.4 us | 390.2 us | 1.98 |
| sqrt 1000000 masked | 2.39 ms | 2.56 ms | 0.93 |
| sum 1000000 masked | 586.4 us | 285.1 us | 2.06 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 582.6 us | 359.7 us | 1.62 |
| concatenate 2x1000000 | 199.9 us | 289.1 us | 0.69 |
| flip 1000000 | 189.0 us | 113.0 us | 1.67 |
| repeat 100000 x 5 | 111.9 us | 185.8 us | 0.60 |
| reshape copy 1000x1000 -> 500x2000 | 430.9 us | 383.9 us | 1.12 |
| roll 1000000 | 100.7 us | 111.6 us | 0.90 |
| stack 2x1000000 | 201.3 us | 192.7 us | 1.04 |
| take 100000 of 1000000 | 64.7 us | 77.3 us | 0.84 |
| tile 1000 x 100 | 6.3 us | 4.8 us | 1.31 |
| transpose copy 1000x1000 | 429.4 us | 435.9 us | 0.99 |
| where 1000000 | 405.1 us | 401.7 us | 1.01 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 53.9 us | 49.4 us | 1.09 |
| nanmean 1000000 | 733.2 us | 418.3 us | 1.75 |
| nansum 1000000 | 539.6 us | 286.3 us | 1.88 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 648.2 us | 1.27 ms | 0.51 |
| polyval deg 5, 1000000 | 2.10 ms | 1.27 ms | 1.65 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 2.99 ms | 2.08 ms | 1.44 |
| RandomState randn 1000000 | 9.61 ms | 8.21 ms | 1.17 |
| default_rng integers 1000000 | 1.62 ms | 1.43 ms | 1.13 |
| default_rng permutation 100000 | 778.9 us | 540.8 us | 1.44 |
| default_rng random 1000000 | 2.43 ms | 1.07 ms | 2.28 |
| default_rng standard_normal 1000000 | 7.22 ms | 5.14 ms | 1.40 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.2 us | 10.2 us | 0.81 |
| any 1000000 | 84.5 us | 102.5 us | 0.82 |
| argmax 100000 | 6.5 us | 4.6 us | 1.42 |
| argmax 1000000 | 64.0 us | 49.5 us | 1.29 |
| cumsum 100000 | 219.6 us | 81.5 us | 2.69 |
| cumsum 1000000 | 2.18 ms | 2.39 ms | 0.91 |
| max 100000 | 5.3 us | 4.6 us | 1.14 |
| max 1000000 | 50.1 us | 49.6 us | 1.01 |
| max axis1 1000x1000 | 98.3 us | 161.1 us | 0.61 |
| mean 100000 | 13.1 us | 14.9 us | 0.88 |
| mean 1000000 | 107.7 us | 145.7 us | 0.74 |
| mean axis0 1000x1000 | 84.3 us | 66.2 us | 1.27 |
| min 100000 | 5.2 us | 4.6 us | 1.14 |
| min 1000000 | 50.3 us | 49.4 us | 1.02 |
| std 100000 | 47.8 us | 34.2 us | 1.40 |
| std 1000000 | 398.2 us | 359.9 us | 1.11 |
| sum 100000 | 12.5 us | 6.4 us | 1.95 |
| sum 1000000 | 105.7 us | 70.3 us | 1.50 |
| sum axis0 1000x1000 | 82.9 us | 68.2 us | 1.21 |
| sum axis1 1000x1000 | 115.0 us | 63.7 us | 1.80 |
| var 100000 | 47.7 us | 34.3 us | 1.39 |
| var 1000000 | 418.7 us | 352.3 us | 1.19 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 421.8 us | 353.6 us | 1.19 |
| argsort 1000000 | 4.55 ms | 5.69 ms | 0.80 |
| partition 1000000 | 803.7 us | 1.45 ms | 0.55 |
| searchsorted 100000 in 1000000 | 1.34 ms | 1.04 ms | 1.28 |
| sort 100000 | 101.6 us | 200.0 us | 0.51 |
| sort 1000000 | 814.9 us | 1.49 ms | 0.55 |
| sort random 1000000 | 1.06 ms | 1.60 ms | 0.66 |
| unique 100000 ints | 1.04 ms | 915.9 us | 1.13 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 741.8 us | 638.3 us | 1.16 |
| corrcoef 100x10000 | 18.56 ms | 6.06 ms | 3.06 |
| cov 100x10000 | 18.63 ms | 6.00 ms | 3.11 |
| histogram 1000000 100 bins | 4.47 ms | 5.91 ms | 0.76 |
| median 1000000 | 2.02 ms | 3.18 ms | 0.63 |
| percentile 1000000 | 3.66 ms | 2.97 ms | 1.23 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 361.6 us | 481.6 us | 0.75 |
| strings.center 100000 | 485.2 us | 863.0 us | 0.56 |
| strings.count 100000 | 421.5 us | 908.3 us | 0.46 |
| strings.find 100000 | 554.3 us | 1.13 ms | 0.49 |
| strings.isalpha 100000 | 504.8 us | 971.3 us | 0.52 |
| strings.replace 100000 | 1.48 ms | 2.28 ms | 0.65 |
| strings.startswith 100000 | 190.1 us | 181.9 us | 1.04 |
| strings.strip 100000 | 291.0 us | 547.2 us | 0.53 |
| strings.upper 100000 | 10.09 ms | 386.1 us | 26.14 |
