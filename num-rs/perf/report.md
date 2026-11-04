# num-rs against NumPy

133 cases compared of 133. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.27**; num-rs is faster in 90 cases, slower in 43.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 3.20 | add (1000,1000)+(1000,)  (1.88) |
| elementwise | 33 | 1.28 | power arrays 1000000 (0.32) |
| fft | 6 | 1.00 | fft 1000 (not a power of two) (0.55) |
| linalg | 19 | 1.91 | einsum trace ii 1000 (0.52) |
| ma | 6 | 1.42 | add 1000000 masked (0.56) |
| manipulation | 11 | 1.10 | repeat 100000 x 5 (0.62) |
| nanfuncs | 3 | 1.54 | nanmax 1000000 (1.06) |
| polynomial | 2 | 1.15 | polyfit deg 5, 10000 (0.52) |
| random | 6 | 1.47 | RandomState randn 1000000 (1.16) |
| reductions | 22 | 1.17 | max axis1 1000x1000 (0.62) |
| sorting | 8 | 0.72 | partition 1000000 (0.45) |
| statistics | 6 | 1.37 | median 1000000 (0.65) |
| strings | 9 | 0.91 | strings.count 100000 (0.47) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| power arrays 1000000 | 962.4 us | 3.01 ms | 0.32 |
| partition 1000000 | 800.8 us | 1.78 ms | 0.45 |
| sort 1000000 | 787.6 us | 1.71 ms | 0.46 |
| strings.count 100000 | 423.2 us | 899.8 us | 0.47 |
| sort random 1000000 | 1.06 ms | 2.17 ms | 0.49 |
| strings.find 100000 | 552.2 us | 1.12 ms | 0.49 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.52 |
| polyfit deg 5, 10000 | 649.8 us | 1.26 ms | 0.52 |
| strings.isalpha 100000 | 503.0 us | 960.7 us | 0.52 |
| fft 1000 (not a power of two) | 6.5 us | 11.7 us | 0.55 |
| add astype f32 1000000 | 92.6 us | 166.3 us | 0.56 |
| add 1000000 masked | 711.4 us | 1.28 ms | 0.56 |
| sort 100000 | 101.7 us | 182.0 us | 0.56 |
| exp 100000 | 40.3 us | 71.5 us | 0.56 |
| strings.center 100000 | 485.3 us | 860.6 us | 0.56 |
| strings.strip 100000 | 289.6 us | 508.9 us | 0.57 |
| power 1000000 | 1.60 ms | 2.75 ms | 0.58 |
| power 100000 | 159.9 us | 275.0 us | 0.58 |
| max axis1 1000x1000 | 99.3 us | 160.3 us | 0.62 |
| repeat 100000 x 5 | 112.4 us | 180.6 us | 0.62 |
| strings.replace 100000 | 1.47 ms | 2.32 ms | 0.64 |
| median 1000000 | 2.04 ms | 3.17 ms | 0.65 |
| exp 1000000 | 468.3 us | 723.2 us | 0.65 |
| strings.add 100000 | 353.8 us | 513.1 us | 0.69 |
| argsort 1000000 | 4.49 ms | 6.46 ms | 0.70 |
| power 1000 | 2.0 us | 2.8 us | 0.70 |
| isnan 1000000 | 68.3 us | 93.7 us | 0.73 |
| mean 1000000 | 107.4 us | 145.4 us | 0.74 |
| exp 1000 | 678 ns | 872 ns | 0.78 |
| histogram 1000000 100 bins | 4.52 ms | 5.78 ms | 0.78 |
| any 100000 | 8.2 us | 10.2 us | 0.80 |
| maximum 1000000 | 171.8 us | 214.2 us | 0.80 |
| any 1000000 | 86.1 us | 101.2 us | 0.85 |
| fft2 256x256 | 493.1 us | 571.4 us | 0.86 |
| where 1000000 | 399.3 us | 457.3 us | 0.87 |
| take 100000 of 1000000 | 68.6 us | 78.5 us | 0.87 |
| mean 100000 | 13.2 us | 15.0 us | 0.88 |
| rfft 1048576 | 4.12 ms | 4.60 ms | 0.90 |
| maximum 100000 | 16.4 us | 18.3 us | 0.90 |
| cumsum 1000000 | 2.20 ms | 2.37 ms | 0.93 |
| sqrt 1000000 masked | 2.45 ms | 2.52 ms | 0.97 |
| divide 1000000 | 189.3 us | 193.0 us | 0.98 |
| min 1000000 | 49.3 us | 50.0 us | 0.99 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 197.8 us | 105.4 us | 1.88 |
| multiply (1000,1)*(1,1000) | 302.9 us | 55.6 us | 5.45 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 340 ns | 69 ns | 4.91 |
| absolute 100000 | 11.1 us | 10.3 us | 1.08 |
| absolute 1000000 | 122.5 us | 94.7 us | 1.29 |
| add 1000 | 312 ns | 131 ns | 2.39 |
| add 100000 | 11.2 us | 10.8 us | 1.03 |
| add 1000000 | 120.0 us | 101.9 us | 1.18 |
| add astype f32 1000000 | 92.6 us | 166.3 us | 0.56 |
| clip 1000 | 1.4 us | 81 ns | 16.80 |
| clip 100000 | 20.8 us | 10.2 us | 2.03 |
| clip 1000000 | 198.0 us | 96.4 us | 2.05 |
| divide 1000 | 434 ns | 283 ns | 1.54 |
| divide 100000 | 20.1 us | 19.7 us | 1.02 |
| divide 1000000 | 189.3 us | 193.0 us | 0.98 |
| exp 1000 | 678 ns | 872 ns | 0.78 |
| exp 100000 | 40.3 us | 71.5 us | 0.56 |
| exp 1000000 | 468.3 us | 723.2 us | 0.65 |
| isnan 1000000 | 68.3 us | 93.7 us | 0.73 |
| maximum 1000 | 314 ns | 187 ns | 1.68 |
| maximum 100000 | 16.4 us | 18.3 us | 0.90 |
| maximum 1000000 | 171.8 us | 214.2 us | 0.80 |
| multiply 1000 | 313 ns | 130 ns | 2.41 |
| multiply 100000 | 11.2 us | 10.6 us | 1.05 |
| multiply 1000000 | 121.1 us | 98.9 us | 1.22 |
| power 1000 | 2.0 us | 2.8 us | 0.70 |
| power 100000 | 159.9 us | 275.0 us | 0.58 |
| power 1000000 | 1.60 ms | 2.75 ms | 0.58 |
| power arrays 1000000 | 962.4 us | 3.01 ms | 0.32 |
| sin 1000 | 6.5 us | 3.5 us | 1.85 |
| sin 100000 | 641.7 us | 346.2 us | 1.85 |
| sin 1000000 | 6.25 ms | 3.46 ms | 1.81 |
| sqrt 1000 | 923 ns | 466 ns | 1.98 |
| sqrt 100000 | 68.8 us | 34.4 us | 2.00 |
| sqrt 1000000 | 694.8 us | 364.9 us | 1.90 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.5 us | 11.7 us | 0.55 |
| fft 1024 | 6.4 us | 3.6 us | 1.78 |
| fft 1048576 | 12.35 ms | 10.10 ms | 1.22 |
| fft 65536 | 379.6 us | 347.0 us | 1.09 |
| fft2 256x256 | 493.1 us | 571.4 us | 0.86 |
| rfft 1048576 | 4.12 ms | 4.60 ms | 0.90 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 952.0 us | 792.0 us | 1.20 |
| det 256 | 1.41 ms | 707.7 us | 2.00 |
| dot vectors 1000000 | 367.6 us | 185.3 us | 1.98 |
| eig 128 | 2.08 ms | 1.77 ms | 1.17 |
| eigh 256 | 7.72 ms | 4.50 ms | 1.71 |
| einsum ij,jk->ik 128 | 314.5 us | 178.4 us | 1.76 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.52 |
| inv 128 | 708.4 us | 437.6 us | 1.62 |
| inv 256 | 5.20 ms | 2.55 ms | 2.04 |
| lstsq 200x50 | 257.9 us | 235.8 us | 1.09 |
| matmul 256 | 3.60 ms | 519.5 us | 6.93 |
| matmul 512 | 27.22 ms | 2.13 ms | 12.78 |
| matmul 64 | 53.4 us | 27.6 us | 1.94 |
| norm 1000000 | 363.7 us | 189.7 us | 1.92 |
| pinv 128 | 3.32 ms | 1.54 ms | 2.15 |
| qr 256 | 6.76 ms | 3.53 ms | 1.91 |
| solve 128 | 191.4 us | 133.0 us | 1.44 |
| solve 512 | 10.21 ms | 4.54 ms | 2.25 |
| svd 128 | 2.09 ms | 1.34 ms | 1.56 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 711.4 us | 1.28 ms | 0.56 |
| divide 1000000 masked | 2.28 ms | 1.92 ms | 1.19 |
| filled 1000000 masked | 546.7 us | 201.1 us | 2.72 |
| mean 1000000 masked | 814.0 us | 386.7 us | 2.11 |
| sqrt 1000000 masked | 2.45 ms | 2.52 ms | 0.97 |
| sum 1000000 masked | 611.1 us | 279.9 us | 2.18 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 580.4 us | 345.2 us | 1.68 |
| concatenate 2x1000000 | 230.6 us | 223.6 us | 1.03 |
| flip 1000000 | 188.5 us | 117.8 us | 1.60 |
| repeat 100000 x 5 | 112.4 us | 180.6 us | 0.62 |
| reshape copy 1000x1000 -> 500x2000 | 430.4 us | 401.7 us | 1.07 |
| roll 1000000 | 117.2 us | 94.7 us | 1.24 |
| stack 2x1000000 | 234.4 us | 191.6 us | 1.22 |
| take 100000 of 1000000 | 68.6 us | 78.5 us | 0.87 |
| tile 1000 x 100 | 6.1 us | 5.0 us | 1.23 |
| transpose copy 1000x1000 | 429.7 us | 402.7 us | 1.07 |
| where 1000000 | 399.3 us | 457.3 us | 0.87 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 56.7 us | 53.4 us | 1.06 |
| nanmean 1000000 | 765.7 us | 428.6 us | 1.79 |
| nansum 1000000 | 559.3 us | 291.5 us | 1.92 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 649.8 us | 1.26 ms | 0.52 |
| polyval deg 5, 1000000 | 3.58 ms | 1.40 ms | 2.56 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 2.98 ms | 2.07 ms | 1.44 |
| RandomState randn 1000000 | 9.60 ms | 8.26 ms | 1.16 |
| default_rng integers 1000000 | 1.60 ms | 1.23 ms | 1.30 |
| default_rng permutation 100000 | 781.1 us | 529.6 us | 1.47 |
| default_rng random 1000000 | 2.43 ms | 1.07 ms | 2.28 |
| default_rng standard_normal 1000000 | 7.23 ms | 5.19 ms | 1.39 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.2 us | 10.2 us | 0.80 |
| any 1000000 | 86.1 us | 101.2 us | 0.85 |
| argmax 100000 | 6.5 us | 4.8 us | 1.36 |
| argmax 1000000 | 63.8 us | 49.5 us | 1.29 |
| cumsum 100000 | 219.2 us | 81.1 us | 2.70 |
| cumsum 1000000 | 2.20 ms | 2.37 ms | 0.93 |
| max 100000 | 5.1 us | 4.8 us | 1.08 |
| max 1000000 | 49.6 us | 49.5 us | 1.00 |
| max axis1 1000x1000 | 99.3 us | 160.3 us | 0.62 |
| mean 100000 | 13.2 us | 15.0 us | 0.88 |
| mean 1000000 | 107.4 us | 145.4 us | 0.74 |
| mean axis0 1000x1000 | 84.9 us | 73.7 us | 1.15 |
| min 100000 | 5.2 us | 4.8 us | 1.08 |
| min 1000000 | 49.3 us | 50.0 us | 0.99 |
| std 100000 | 47.7 us | 34.1 us | 1.40 |
| std 1000000 | 418.6 us | 335.6 us | 1.25 |
| sum 100000 | 12.5 us | 6.7 us | 1.85 |
| sum 1000000 | 107.0 us | 71.5 us | 1.50 |
| sum axis0 1000x1000 | 83.7 us | 71.9 us | 1.16 |
| sum axis1 1000x1000 | 115.8 us | 63.0 us | 1.84 |
| var 100000 | 47.5 us | 34.2 us | 1.39 |
| var 1000000 | 421.5 us | 335.4 us | 1.26 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 451.4 us | 349.0 us | 1.29 |
| argsort 1000000 | 4.49 ms | 6.46 ms | 0.70 |
| partition 1000000 | 800.8 us | 1.78 ms | 0.45 |
| searchsorted 100000 in 1000000 | 1.33 ms | 1.06 ms | 1.26 |
| sort 100000 | 101.7 us | 182.0 us | 0.56 |
| sort 1000000 | 787.6 us | 1.71 ms | 0.46 |
| sort random 1000000 | 1.06 ms | 2.17 ms | 0.49 |
| unique 100000 ints | 1.04 ms | 925.7 us | 1.13 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 742.0 us | 654.4 us | 1.13 |
| corrcoef 100x10000 | 18.70 ms | 6.07 ms | 3.08 |
| cov 100x10000 | 18.68 ms | 6.01 ms | 3.11 |
| histogram 1000000 100 bins | 4.52 ms | 5.78 ms | 0.78 |
| median 1000000 | 2.04 ms | 3.17 ms | 0.65 |
| percentile 1000000 | 3.63 ms | 2.97 ms | 1.22 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 353.8 us | 513.1 us | 0.69 |
| strings.center 100000 | 485.3 us | 860.6 us | 0.56 |
| strings.count 100000 | 423.2 us | 899.8 us | 0.47 |
| strings.find 100000 | 552.2 us | 1.12 ms | 0.49 |
| strings.isalpha 100000 | 503.0 us | 960.7 us | 0.52 |
| strings.replace 100000 | 1.47 ms | 2.32 ms | 0.64 |
| strings.startswith 100000 | 190.9 us | 179.9 us | 1.06 |
| strings.strip 100000 | 289.6 us | 508.9 us | 0.57 |
| strings.upper 100000 | 9.29 ms | 385.1 us | 24.13 |
