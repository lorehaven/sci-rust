# num-rs against NumPy

131 cases compared of 131. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **0.91**; num-rs is faster in 61 cases, slower in 70.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 2.52 | add (1000,1000)+(1000,)  (1.67) |
| elementwise | 32 | 0.79 | add astype f32 1000000 (0.17) |
| fft | 6 | 0.58 | fft 1000 (not a power of two) (0.29) |
| linalg | 19 | 1.64 | einsum trace ii 1000 (0.51) |
| ma | 6 | 1.25 | add 1000000 masked (0.54) |
| manipulation | 11 | 0.71 | take 100000 of 1000000 (0.22) |
| nanfuncs | 3 | 1.09 | nanmax 1000000 (0.81) |
| polynomial | 2 | 1.05 | polyfit deg 5, 10000 (0.46) |
| random | 6 | 1.44 | default_rng integers 1000000 (1.11) |
| reductions | 22 | 0.74 | std 1000000 (0.38) |
| sorting | 7 | 0.62 | sort 1000000 (0.37) |
| statistics | 6 | 0.66 | cov 100x10000 (0.50) |
| strings | 9 | 0.92 | strings.count 100000 (0.48) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add astype f32 1000000 | 86.2 us | 496.1 us | 0.17 |
| exp 100000 | 44.2 us | 213.8 us | 0.21 |
| exp 1000000 | 459.0 us | 2.14 ms | 0.21 |
| take 100000 of 1000000 | 67.8 us | 313.3 us | 0.22 |
| power 1000000 | 1.66 ms | 5.95 ms | 0.28 |
| power 100000 | 168.6 us | 601.7 us | 0.28 |
| fft 1000 (not a power of two) | 6.5 us | 22.2 us | 0.29 |
| exp 1000 | 669 ns | 2.2 us | 0.31 |
| power 1000 | 2.0 us | 6.1 us | 0.33 |
| sort 1000000 | 735.0 us | 1.97 ms | 0.37 |
| std 1000000 | 414.4 us | 1.10 ms | 0.38 |
| maximum 1000000 | 157.5 us | 419.4 us | 0.38 |
| searchsorted 100000 in 1000000 | 1.35 ms | 3.58 ms | 0.38 |
| partition 1000000 | 795.5 us | 1.97 ms | 0.40 |
| min 1000000 | 52.2 us | 128.4 us | 0.41 |
| min 100000 | 5.3 us | 12.9 us | 0.41 |
| var 1000000 | 416.5 us | 1.01 ms | 0.41 |
| max 1000000 | 52.7 us | 127.3 us | 0.41 |
| max 100000 | 5.4 us | 12.8 us | 0.42 |
| maximum 100000 | 17.1 us | 40.0 us | 0.43 |
| polyfit deg 5, 10000 | 647.5 us | 1.39 ms | 0.46 |
| strings.count 100000 | 422.7 us | 885.5 us | 0.48 |
| roll 1000000 | 118.2 us | 246.5 us | 0.48 |
| fft2 256x256 | 471.0 us | 966.7 us | 0.49 |
| isnan 1000000 | 71.3 us | 141.6 us | 0.50 |
| cov 100x10000 | 18.86 ms | 37.36 ms | 0.50 |
| strings.find 100000 | 552.8 us | 1.09 ms | 0.51 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.51 |
| corrcoef 100x10000 | 19.09 ms | 37.14 ms | 0.51 |
| strings.isalpha 100000 | 503.2 us | 970.6 us | 0.52 |
| argmax 1000000 | 66.9 us | 127.4 us | 0.53 |
| divide 1000000 | 204.4 us | 385.6 us | 0.53 |
| argmax 100000 | 6.8 us | 12.7 us | 0.53 |
| any 100000 | 8.1 us | 15.2 us | 0.54 |
| add 1000000 masked | 696.8 us | 1.29 ms | 0.54 |
| divide 100000 | 21.0 us | 38.6 us | 0.54 |
| repeat 100000 x 5 | 112.9 us | 206.0 us | 0.55 |
| reshape copy 1000x1000 -> 500x2000 | 435.6 us | 793.6 us | 0.55 |
| sort 100000 | 106.2 us | 193.1 us | 0.55 |
| rfft 1048576 | 4.57 ms | 8.11 ms | 0.56 |
| strings.center 100000 | 486.5 us | 859.8 us | 0.57 |
| transpose copy 1000x1000 | 446.5 us | 786.3 us | 0.57 |
| strings.strip 100000 | 291.0 us | 509.3 us | 0.57 |
| any 1000000 | 87.5 us | 151.4 us | 0.58 |
| median 1000000 | 2.03 ms | 3.41 ms | 0.60 |
| fft 65536 | 388.9 us | 646.6 us | 0.60 |
| sum axis0 1000x1000 | 75.3 us | 119.7 us | 0.63 |
| mean axis0 1000x1000 | 76.8 us | 121.7 us | 0.63 |
| bincount 1000000 | 750.8 us | 1.18 ms | 0.63 |
| strings.replace 100000 | 1.48 ms | 2.29 ms | 0.64 |
| maximum 1000 | 318 ns | 452 ns | 0.70 |
| histogram 1000000 100 bins | 4.57 ms | 6.45 ms | 0.71 |
| max axis1 1000x1000 | 104.6 us | 142.2 us | 0.74 |
| mean 1000000 | 111.0 us | 148.0 us | 0.75 |
| fft 1048576 | 13.07 ms | 17.42 ms | 0.75 |
| strings.add 100000 | 357.5 us | 475.3 us | 0.75 |
| sqrt 1000000 masked | 2.39 ms | 3.13 ms | 0.76 |
| multiply 1000000 | 104.7 us | 128.8 us | 0.81 |
| nanmax 1000000 | 56.8 us | 69.8 us | 0.81 |
| argsort 1000000 | 5.05 ms | 6.17 ms | 0.82 |
| add 1000000 | 106.2 us | 128.9 us | 0.82 |
| stack 2x1000000 | 196.0 us | 226.0 us | 0.87 |
| concatenate 2x1000000 | 194.2 us | 220.4 us | 0.88 |
| boolean mask 1000000 | 581.7 us | 648.8 us | 0.90 |
| cumsum 1000000 | 2.31 ms | 2.54 ms | 0.91 |
| mean 100000 | 13.9 us | 14.9 us | 0.94 |
| absolute 1000000 | 105.8 us | 110.4 us | 0.96 |
| where 1000000 | 408.1 us | 425.8 us | 0.96 |
| sqrt 100000 | 71.5 us | 73.3 us | 0.98 |
| divide 1000000 masked | 2.43 ms | 2.47 ms | 0.98 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 224.1 us | 134.4 us | 1.67 |
| multiply (1000,1)*(1,1000) | 323.5 us | 84.9 us | 3.81 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 339 ns | 140 ns | 2.41 |
| absolute 100000 | 11.5 us | 10.7 us | 1.08 |
| absolute 1000000 | 105.8 us | 110.4 us | 0.96 |
| add 1000 | 319 ns | 183 ns | 1.74 |
| add 100000 | 13.7 us | 12.3 us | 1.12 |
| add 1000000 | 106.2 us | 128.9 us | 0.82 |
| add astype f32 1000000 | 86.2 us | 496.1 us | 0.17 |
| clip 1000 | 1.4 us | 232 ns | 6.07 |
| clip 100000 | 22.3 us | 18.7 us | 1.19 |
| clip 1000000 | 204.6 us | 194.6 us | 1.05 |
| divide 1000 | 456 ns | 413 ns | 1.10 |
| divide 100000 | 21.0 us | 38.6 us | 0.54 |
| divide 1000000 | 204.4 us | 385.6 us | 0.53 |
| exp 1000 | 669 ns | 2.2 us | 0.31 |
| exp 100000 | 44.2 us | 213.8 us | 0.21 |
| exp 1000000 | 459.0 us | 2.14 ms | 0.21 |
| isnan 1000000 | 71.3 us | 141.6 us | 0.50 |
| maximum 1000 | 318 ns | 452 ns | 0.70 |
| maximum 100000 | 17.1 us | 40.0 us | 0.43 |
| maximum 1000000 | 157.5 us | 419.4 us | 0.38 |
| multiply 1000 | 312 ns | 172 ns | 1.82 |
| multiply 100000 | 13.9 us | 12.2 us | 1.14 |
| multiply 1000000 | 104.7 us | 128.8 us | 0.81 |
| power 1000 | 2.0 us | 6.1 us | 0.33 |
| power 100000 | 168.6 us | 601.7 us | 0.28 |
| power 1000000 | 1.66 ms | 5.95 ms | 0.28 |
| sin 1000 | 6.8 us | 3.6 us | 1.86 |
| sin 100000 | 673.7 us | 359.6 us | 1.87 |
| sin 1000000 | 6.57 ms | 3.61 ms | 1.82 |
| sqrt 1000 | 967 ns | 721 ns | 1.34 |
| sqrt 100000 | 71.5 us | 73.3 us | 0.98 |
| sqrt 1000000 | 719.7 us | 698.4 us | 1.03 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.5 us | 22.2 us | 0.29 |
| fft 1024 | 6.4 us | 5.9 us | 1.08 |
| fft 1048576 | 13.07 ms | 17.42 ms | 0.75 |
| fft 65536 | 388.9 us | 646.6 us | 0.60 |
| fft2 256x256 | 471.0 us | 966.7 us | 0.49 |
| rfft 1048576 | 4.57 ms | 8.11 ms | 0.56 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 943.7 us | 889.7 us | 1.06 |
| det 256 | 1.44 ms | 792.8 us | 1.81 |
| dot vectors 1000000 | 370.4 us | 193.4 us | 1.92 |
| eig 128 | 2.14 ms | 1.96 ms | 1.09 |
| eigh 256 | 7.81 ms | 5.25 ms | 1.49 |
| einsum ij,jk->ik 128 | 316.2 us | 258.8 us | 1.22 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.51 |
| inv 128 | 717.6 us | 528.4 us | 1.36 |
| inv 256 | 5.31 ms | 3.53 ms | 1.50 |
| lstsq 200x50 | 272.6 us | 271.0 us | 1.01 |
| matmul 256 | 3.65 ms | 592.3 us | 6.17 |
| matmul 512 | 28.76 ms | 3.40 ms | 8.45 |
| matmul 64 | 52.1 us | 33.6 us | 1.55 |
| norm 1000000 | 366.4 us | 203.3 us | 1.80 |
| pinv 128 | 3.38 ms | 1.88 ms | 1.80 |
| qr 256 | 6.86 ms | 4.01 ms | 1.71 |
| solve 128 | 197.7 us | 149.6 us | 1.32 |
| solve 512 | 10.25 ms | 5.14 ms | 2.00 |
| svd 128 | 2.08 ms | 1.56 ms | 1.34 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 696.8 us | 1.29 ms | 0.54 |
| divide 1000000 masked | 2.43 ms | 2.47 ms | 0.98 |
| filled 1000000 masked | 546.6 us | 199.3 us | 2.74 |
| mean 1000000 masked | 802.9 us | 492.0 us | 1.63 |
| sqrt 1000000 masked | 2.39 ms | 3.13 ms | 0.76 |
| sum 1000000 masked | 605.5 us | 294.2 us | 2.06 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 581.7 us | 648.8 us | 0.90 |
| concatenate 2x1000000 | 194.2 us | 220.4 us | 0.88 |
| flip 1000000 | 193.1 us | 121.7 us | 1.59 |
| repeat 100000 x 5 | 112.9 us | 206.0 us | 0.55 |
| reshape copy 1000x1000 -> 500x2000 | 435.6 us | 793.6 us | 0.55 |
| roll 1000000 | 118.2 us | 246.5 us | 0.48 |
| stack 2x1000000 | 196.0 us | 226.0 us | 0.87 |
| take 100000 of 1000000 | 67.8 us | 313.3 us | 0.22 |
| tile 1000 x 100 | 7.2 us | 5.4 us | 1.34 |
| transpose copy 1000x1000 | 446.5 us | 786.3 us | 0.57 |
| where 1000000 | 408.1 us | 425.8 us | 0.96 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 56.8 us | 69.8 us | 0.81 |
| nanmean 1000000 | 763.9 us | 663.0 us | 1.15 |
| nansum 1000000 | 552.5 us | 405.7 us | 1.36 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 647.5 us | 1.39 ms | 0.46 |
| polyval deg 5, 1000000 | 2.05 ms | 866.6 us | 2.36 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 3.00 ms | 2.24 ms | 1.34 |
| RandomState randn 1000000 | 9.63 ms | 8.42 ms | 1.14 |
| default_rng integers 1000000 | 1.61 ms | 1.45 ms | 1.11 |
| default_rng permutation 100000 | 785.9 us | 554.7 us | 1.42 |
| default_rng random 1000000 | 2.45 ms | 972.9 us | 2.52 |
| default_rng standard_normal 1000000 | 7.31 ms | 5.01 ms | 1.46 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.1 us | 15.2 us | 0.54 |
| any 1000000 | 87.5 us | 151.4 us | 0.58 |
| argmax 100000 | 6.8 us | 12.7 us | 0.53 |
| argmax 1000000 | 66.9 us | 127.4 us | 0.53 |
| cumsum 100000 | 228.9 us | 81.7 us | 2.80 |
| cumsum 1000000 | 2.31 ms | 2.54 ms | 0.91 |
| max 100000 | 5.4 us | 12.8 us | 0.42 |
| max 1000000 | 52.7 us | 127.3 us | 0.41 |
| max axis1 1000x1000 | 104.6 us | 142.2 us | 0.74 |
| mean 100000 | 13.9 us | 14.9 us | 0.94 |
| mean 1000000 | 111.0 us | 148.0 us | 0.75 |
| mean axis0 1000x1000 | 76.8 us | 121.7 us | 0.63 |
| min 100000 | 5.3 us | 12.9 us | 0.41 |
| min 1000000 | 52.2 us | 128.4 us | 0.41 |
| std 100000 | 50.4 us | 46.8 us | 1.08 |
| std 1000000 | 414.4 us | 1.10 ms | 0.38 |
| sum 100000 | 13.0 us | 6.9 us | 1.88 |
| sum 1000000 | 110.9 us | 76.7 us | 1.44 |
| sum axis0 1000x1000 | 75.3 us | 119.7 us | 0.63 |
| sum axis1 1000x1000 | 122.0 us | 77.9 us | 1.57 |
| var 100000 | 49.8 us | 36.3 us | 1.37 |
| var 1000000 | 416.5 us | 1.01 ms | 0.41 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 424.1 us | 356.2 us | 1.19 |
| argsort 1000000 | 5.05 ms | 6.17 ms | 0.82 |
| partition 1000000 | 795.5 us | 1.97 ms | 0.40 |
| searchsorted 100000 in 1000000 | 1.35 ms | 3.58 ms | 0.38 |
| sort 100000 | 106.2 us | 193.1 us | 0.55 |
| sort 1000000 | 735.0 us | 1.97 ms | 0.37 |
| unique 100000 ints | 1.09 ms | 933.5 us | 1.17 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 750.8 us | 1.18 ms | 0.63 |
| corrcoef 100x10000 | 19.09 ms | 37.14 ms | 0.51 |
| cov 100x10000 | 18.86 ms | 37.36 ms | 0.50 |
| histogram 1000000 100 bins | 4.57 ms | 6.45 ms | 0.71 |
| median 1000000 | 2.03 ms | 3.41 ms | 0.60 |
| percentile 1000000 | 3.73 ms | 3.23 ms | 1.15 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 357.5 us | 475.3 us | 0.75 |
| strings.center 100000 | 486.5 us | 859.8 us | 0.57 |
| strings.count 100000 | 422.7 us | 885.5 us | 0.48 |
| strings.find 100000 | 552.8 us | 1.09 ms | 0.51 |
| strings.isalpha 100000 | 503.2 us | 970.6 us | 0.52 |
| strings.replace 100000 | 1.48 ms | 2.29 ms | 0.64 |
| strings.startswith 100000 | 190.1 us | 180.9 us | 1.05 |
| strings.strip 100000 | 291.0 us | 509.3 us | 0.57 |
| strings.upper 100000 | 9.16 ms | 381.1 us | 24.03 |
