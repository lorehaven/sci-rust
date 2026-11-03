# num-rs against NumPy

133 cases compared of 133. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.13**; num-rs is faster in 84 cases, slower in 49.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 3.09 | add (1000,1000)+(1000,)  (1.87) |
| elementwise | 33 | 1.16 | exp 1000000 (0.21) |
| fft | 6 | 1.00 | fft 1000 (not a power of two) (0.55) |
| linalg | 19 | 1.93 | einsum trace ii 1000 (0.51) |
| ma | 6 | 1.35 | add 1000000 masked (0.58) |
| manipulation | 11 | 0.88 | take 100000 of 1000000 (0.31) |
| nanfuncs | 3 | 1.64 | nanmax 1000000 (1.21) |
| polynomial | 2 | 0.89 | polyfit deg 5, 10000 (0.52) |
| random | 6 | 1.42 | default_rng integers 1000000 (1.07) |
| reductions | 22 | 0.85 | min 1000000 (0.33) |
| sorting | 8 | 0.57 | partition 1000000 (0.32) |
| statistics | 6 | 1.39 | median 1000000 (0.64) |
| strings | 9 | 0.88 | strings.isalpha 100000 (0.44) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| exp 1000000 | 444.5 us | 2.14 ms | 0.21 |
| exp 100000 | 44.3 us | 209.4 us | 0.21 |
| power arrays 1000000 | 994.0 us | 4.68 ms | 0.21 |
| take 100000 of 1000000 | 66.7 us | 212.9 us | 0.31 |
| exp 1000 | 665 ns | 2.1 us | 0.31 |
| partition 1000000 | 811.2 us | 2.56 ms | 0.32 |
| min 1000000 | 50.1 us | 151.9 us | 0.33 |
| max 100000 | 5.0 us | 15.2 us | 0.33 |
| max 1000000 | 50.5 us | 151.7 us | 0.33 |
| min 100000 | 5.1 us | 15.3 us | 0.33 |
| sort random 1000000 | 1.24 ms | 3.37 ms | 0.37 |
| searchsorted 100000 in 1000000 | 1.36 ms | 3.57 ms | 0.38 |
| sort 1000000 | 983.8 us | 2.49 ms | 0.40 |
| power 1000000 | 1.61 ms | 3.88 ms | 0.42 |
| argmax 100000 | 6.4 us | 15.2 us | 0.42 |
| argmax 1000000 | 66.1 us | 152.0 us | 0.43 |
| strings.isalpha 100000 | 427.2 us | 965.1 us | 0.44 |
| strings.count 100000 | 419.6 us | 915.0 us | 0.46 |
| strings.find 100000 | 550.4 us | 1.11 ms | 0.49 |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.51 |
| power 100000 | 160.0 us | 311.6 us | 0.51 |
| polyfit deg 5, 10000 | 643.7 us | 1.25 ms | 0.52 |
| sort 100000 | 101.4 us | 195.3 us | 0.52 |
| strings.strip 100000 | 289.8 us | 538.3 us | 0.54 |
| fft 1000 (not a power of two) | 6.4 us | 11.8 us | 0.55 |
| reshape copy 1000x1000 -> 500x2000 | 434.6 us | 788.1 us | 0.55 |
| strings.center 100000 | 482.4 us | 873.8 us | 0.55 |
| transpose copy 1000x1000 | 444.5 us | 789.7 us | 0.56 |
| add astype f32 1000000 | 95.2 us | 167.2 us | 0.57 |
| add 1000000 masked | 705.4 us | 1.22 ms | 0.58 |
| repeat 100000 x 5 | 111.8 us | 186.6 us | 0.60 |
| max axis1 1000x1000 | 99.6 us | 160.6 us | 0.62 |
| strings.replace 100000 | 1.46 ms | 2.31 ms | 0.63 |
| median 1000000 | 2.03 ms | 3.17 ms | 0.64 |
| power 1000 | 2.0 us | 3.1 us | 0.64 |
| isnan 1000000 | 65.9 us | 92.5 us | 0.71 |
| strings.add 100000 | 356.6 us | 480.4 us | 0.74 |
| mean 1000000 | 110.5 us | 142.8 us | 0.77 |
| fft2 256x256 | 453.0 us | 571.2 us | 0.79 |
| histogram 1000000 100 bins | 4.46 ms | 5.59 ms | 0.80 |
| any 100000 | 8.1 us | 10.1 us | 0.80 |
| argsort 1000000 | 4.71 ms | 5.81 ms | 0.81 |
| maximum 100000 | 15.8 us | 19.3 us | 0.82 |
| any 1000000 | 89.0 us | 101.2 us | 0.88 |
| mean 100000 | 13.3 us | 14.9 us | 0.89 |
| cumsum 1000000 | 2.24 ms | 2.46 ms | 0.91 |
| rfft 1048576 | 4.39 ms | 4.73 ms | 0.93 |
| sqrt 1000000 masked | 2.43 ms | 2.61 ms | 0.93 |
| where 1000000 | 403.2 us | 407.6 us | 0.99 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 194.2 us | 104.0 us | 1.87 |
| multiply (1000,1)*(1,1000) | 306.3 us | 59.9 us | 5.11 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 330 ns | 77 ns | 4.29 |
| absolute 100000 | 11.3 us | 10.4 us | 1.09 |
| absolute 1000000 | 124.0 us | 96.8 us | 1.28 |
| add 1000 | 328 ns | 111 ns | 2.96 |
| add 100000 | 11.3 us | 10.8 us | 1.05 |
| add 1000000 | 124.1 us | 99.6 us | 1.25 |
| add astype f32 1000000 | 95.2 us | 167.2 us | 0.57 |
| clip 1000 | 1.4 us | 84 ns | 16.24 |
| clip 100000 | 21.1 us | 10.5 us | 2.02 |
| clip 1000000 | 201.1 us | 99.7 us | 2.02 |
| divide 1000 | 438 ns | 238 ns | 1.84 |
| divide 100000 | 20.3 us | 19.9 us | 1.02 |
| divide 1000000 | 188.1 us | 185.5 us | 1.01 |
| exp 1000 | 665 ns | 2.1 us | 0.31 |
| exp 100000 | 44.3 us | 209.4 us | 0.21 |
| exp 1000000 | 444.5 us | 2.14 ms | 0.21 |
| isnan 1000000 | 65.9 us | 92.5 us | 0.71 |
| maximum 1000 | 332 ns | 194 ns | 1.71 |
| maximum 100000 | 15.8 us | 19.3 us | 0.82 |
| maximum 1000000 | 185.7 us | 184.9 us | 1.00 |
| multiply 1000 | 324 ns | 111 ns | 2.93 |
| multiply 100000 | 11.2 us | 10.7 us | 1.05 |
| multiply 1000000 | 124.0 us | 99.4 us | 1.25 |
| power 1000 | 2.0 us | 3.1 us | 0.64 |
| power 100000 | 160.0 us | 311.6 us | 0.51 |
| power 1000000 | 1.61 ms | 3.88 ms | 0.42 |
| power arrays 1000000 | 994.0 us | 4.68 ms | 0.21 |
| sin 1000 | 6.5 us | 3.5 us | 1.86 |
| sin 100000 | 630.2 us | 348.2 us | 1.81 |
| sin 1000000 | 6.28 ms | 3.48 ms | 1.80 |
| sqrt 1000 | 916 ns | 388 ns | 2.36 |
| sqrt 100000 | 67.6 us | 35.4 us | 1.91 |
| sqrt 1000000 | 678.3 us | 347.3 us | 1.95 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.4 us | 11.8 us | 0.55 |
| fft 1024 | 6.3 us | 3.6 us | 1.76 |
| fft 1048576 | 13.12 ms | 11.56 ms | 1.13 |
| fft 65536 | 390.1 us | 311.7 us | 1.25 |
| fft2 256x256 | 453.0 us | 571.2 us | 0.79 |
| rfft 1048576 | 4.39 ms | 4.73 ms | 0.93 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 952.4 us | 789.9 us | 1.21 |
| det 256 | 1.35 ms | 712.5 us | 1.90 |
| dot vectors 1000000 | 366.9 us | 185.0 us | 1.98 |
| eig 128 | 2.11 ms | 1.79 ms | 1.18 |
| eigh 256 | 7.75 ms | 4.55 ms | 1.70 |
| einsum ij,jk->ik 128 | 316.8 us | 177.2 us | 1.79 |
| einsum trace ii 1000 | 1.3 us | 2.5 us | 0.51 |
| inv 128 | 712.6 us | 459.6 us | 1.55 |
| inv 256 | 5.22 ms | 2.60 ms | 2.00 |
| lstsq 200x50 | 270.3 us | 238.6 us | 1.13 |
| matmul 256 | 3.45 ms | 503.4 us | 6.86 |
| matmul 512 | 27.33 ms | 2.23 ms | 12.25 |
| matmul 64 | 50.4 us | 20.7 us | 2.43 |
| norm 1000000 | 364.3 us | 171.4 us | 2.12 |
| pinv 128 | 3.38 ms | 1.52 ms | 2.22 |
| qr 256 | 6.75 ms | 3.55 ms | 1.90 |
| solve 128 | 190.4 us | 130.6 us | 1.46 |
| solve 512 | 10.14 ms | 4.47 ms | 2.27 |
| svd 128 | 2.04 ms | 1.33 ms | 1.54 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 705.4 us | 1.22 ms | 0.58 |
| divide 1000000 masked | 2.15 ms | 1.96 ms | 1.10 |
| filled 1000000 masked | 518.8 us | 206.8 us | 2.51 |
| mean 1000000 masked | 789.0 us | 398.1 us | 1.98 |
| sqrt 1000000 masked | 2.43 ms | 2.61 ms | 0.93 |
| sum 1000000 masked | 599.3 us | 289.4 us | 2.07 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 581.1 us | 539.7 us | 1.08 |
| concatenate 2x1000000 | 222.5 us | 195.5 us | 1.14 |
| flip 1000000 | 196.9 us | 96.7 us | 2.04 |
| repeat 100000 x 5 | 111.8 us | 186.6 us | 0.60 |
| reshape copy 1000x1000 -> 500x2000 | 434.6 us | 788.1 us | 0.55 |
| roll 1000000 | 118.9 us | 95.3 us | 1.25 |
| stack 2x1000000 | 237.3 us | 203.6 us | 1.17 |
| take 100000 of 1000000 | 66.7 us | 212.9 us | 0.31 |
| tile 1000 x 100 | 6.4 us | 5.2 us | 1.23 |
| transpose copy 1000x1000 | 444.5 us | 789.7 us | 0.56 |
| where 1000000 | 403.2 us | 407.6 us | 0.99 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 58.7 us | 48.5 us | 1.21 |
| nanmean 1000000 | 727.4 us | 404.4 us | 1.80 |
| nansum 1000000 | 523.7 us | 256.8 us | 2.04 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 643.7 us | 1.25 ms | 0.52 |
| polyval deg 5, 1000000 | 2.17 ms | 1.41 ms | 1.53 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 2.96 ms | 2.14 ms | 1.39 |
| RandomState randn 1000000 | 9.58 ms | 8.26 ms | 1.16 |
| default_rng integers 1000000 | 1.60 ms | 1.49 ms | 1.07 |
| default_rng permutation 100000 | 775.8 us | 544.6 us | 1.42 |
| default_rng random 1000000 | 2.41 ms | 1.06 ms | 2.29 |
| default_rng standard_normal 1000000 | 7.98 ms | 5.44 ms | 1.47 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.1 us | 10.1 us | 0.80 |
| any 1000000 | 89.0 us | 101.2 us | 0.88 |
| argmax 100000 | 6.4 us | 15.2 us | 0.42 |
| argmax 1000000 | 66.1 us | 152.0 us | 0.43 |
| cumsum 100000 | 220.9 us | 80.8 us | 2.74 |
| cumsum 1000000 | 2.24 ms | 2.46 ms | 0.91 |
| max 100000 | 5.0 us | 15.2 us | 0.33 |
| max 1000000 | 50.5 us | 151.7 us | 0.33 |
| max axis1 1000x1000 | 99.6 us | 160.6 us | 0.62 |
| mean 100000 | 13.3 us | 14.9 us | 0.89 |
| mean 1000000 | 110.5 us | 142.8 us | 0.77 |
| mean axis0 1000x1000 | 79.3 us | 66.7 us | 1.19 |
| min 100000 | 5.1 us | 15.3 us | 0.33 |
| min 1000000 | 50.1 us | 151.9 us | 0.33 |
| std 100000 | 48.3 us | 33.9 us | 1.43 |
| std 1000000 | 391.1 us | 349.4 us | 1.12 |
| sum 100000 | 12.5 us | 6.6 us | 1.89 |
| sum 1000000 | 109.2 us | 70.5 us | 1.55 |
| sum axis0 1000x1000 | 76.5 us | 67.3 us | 1.14 |
| sum axis1 1000x1000 | 115.8 us | 63.4 us | 1.83 |
| var 100000 | 47.7 us | 34.4 us | 1.39 |
| var 1000000 | 408.0 us | 350.3 us | 1.16 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 417.4 us | 353.1 us | 1.18 |
| argsort 1000000 | 4.71 ms | 5.81 ms | 0.81 |
| partition 1000000 | 811.2 us | 2.56 ms | 0.32 |
| searchsorted 100000 in 1000000 | 1.36 ms | 3.57 ms | 0.38 |
| sort 100000 | 101.4 us | 195.3 us | 0.52 |
| sort 1000000 | 983.8 us | 2.49 ms | 0.40 |
| sort random 1000000 | 1.24 ms | 3.37 ms | 0.37 |
| unique 100000 ints | 1.10 ms | 912.4 us | 1.21 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 743.1 us | 633.9 us | 1.17 |
| corrcoef 100x10000 | 18.61 ms | 6.07 ms | 3.07 |
| cov 100x10000 | 18.73 ms | 6.01 ms | 3.12 |
| histogram 1000000 100 bins | 4.46 ms | 5.59 ms | 0.80 |
| median 1000000 | 2.03 ms | 3.17 ms | 0.64 |
| percentile 1000000 | 3.71 ms | 2.95 ms | 1.25 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 356.6 us | 480.4 us | 0.74 |
| strings.center 100000 | 482.4 us | 873.8 us | 0.55 |
| strings.count 100000 | 419.6 us | 915.0 us | 0.46 |
| strings.find 100000 | 550.4 us | 1.11 ms | 0.49 |
| strings.isalpha 100000 | 427.2 us | 965.1 us | 0.44 |
| strings.replace 100000 | 1.46 ms | 2.31 ms | 0.63 |
| strings.startswith 100000 | 189.4 us | 178.7 us | 1.06 |
| strings.strip 100000 | 289.8 us | 538.3 us | 0.54 |
| strings.upper 100000 | 9.13 ms | 435.1 us | 20.99 |
