# num-rs against NumPy

131 cases compared of 131. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **0.96**; num-rs is faster in 67 cases, slower in 64.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 2.48 | add (1000,1000)+(1000,)  (1.69) |
| elementwise | 32 | 0.82 | exp 1000000 (0.20) |
| fft | 6 | 0.58 | fft 1000 (not a power of two) (0.30) |
| linalg | 19 | 1.62 | einsum trace ii 1000 (0.52) |
| ma | 6 | 1.24 | add 1000000 masked (0.50) |
| manipulation | 11 | 0.88 | take 100000 of 1000000 (0.33) |
| nanfuncs | 3 | 1.06 | nanmax 1000000 (0.93) |
| polynomial | 2 | 1.11 | polyfit deg 5, 10000 (0.47) |
| random | 6 | 1.49 | default_rng integers 1000000 (1.07) |
| reductions | 22 | 0.78 | max 100000 (0.40) |
| sorting | 7 | 0.62 | searchsorted 100000 in 1000000 (0.37) |
| statistics | 6 | 1.19 | median 1000000 (0.62) |
| strings | 9 | 0.88 | strings.count 100000 (0.46) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| exp 1000000 | 437.9 us | 2.15 ms | 0.20 |
| exp 100000 | 45.6 us | 213.5 us | 0.21 |
| power 1000000 | 1.61 ms | 5.96 ms | 0.27 |
| power 100000 | 167.6 us | 591.0 us | 0.28 |
| fft 1000 (not a power of two) | 6.5 us | 21.8 us | 0.30 |
| exp 1000 | 703 ns | 2.2 us | 0.32 |
| power 1000 | 2.1 us | 6.2 us | 0.33 |
| take 100000 of 1000000 | 68.8 us | 206.4 us | 0.33 |
| searchsorted 100000 in 1000000 | 1.34 ms | 3.64 ms | 0.37 |
| max 100000 | 5.1 us | 12.7 us | 0.40 |
| min 100000 | 5.2 us | 12.8 us | 0.40 |
| maximum 1000000 | 168.2 us | 412.4 us | 0.41 |
| partition 1000000 | 801.7 us | 1.96 ms | 0.41 |
| any 100000 | 8.0 us | 19.5 us | 0.41 |
| maximum 100000 | 16.6 us | 40.2 us | 0.41 |
| sort 1000000 | 859.3 us | 2.00 ms | 0.43 |
| max 1000000 | 56.3 us | 127.9 us | 0.44 |
| min 1000000 | 56.4 us | 128.0 us | 0.44 |
| any 1000000 | 87.6 us | 194.4 us | 0.45 |
| fft2 256x256 | 440.4 us | 969.5 us | 0.45 |
| strings.count 100000 | 423.7 us | 913.9 us | 0.46 |
| polyfit deg 5, 10000 | 657.4 us | 1.40 ms | 0.47 |
| isnan 1000000 | 69.0 us | 141.3 us | 0.49 |
| strings.find 100000 | 550.1 us | 1.12 ms | 0.49 |
| add 1000000 masked | 701.8 us | 1.41 ms | 0.50 |
| argmax 1000000 | 65.0 us | 128.7 us | 0.50 |
| argmax 100000 | 6.5 us | 12.8 us | 0.51 |
| divide 1000000 | 195.5 us | 382.4 us | 0.51 |
| add astype f32 1000000 | 94.5 us | 183.8 us | 0.51 |
| strings.isalpha 100000 | 503.6 us | 971.3 us | 0.52 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.52 |
| sort 100000 | 102.1 us | 195.1 us | 0.52 |
| rfft 1048576 | 4.36 ms | 8.09 ms | 0.54 |
| reshape copy 1000x1000 -> 500x2000 | 434.6 us | 791.4 us | 0.55 |
| divide 100000 | 21.0 us | 37.9 us | 0.55 |
| transpose copy 1000x1000 | 442.6 us | 793.8 us | 0.56 |
| strings.strip 100000 | 288.4 us | 513.8 us | 0.56 |
| strings.center 100000 | 488.2 us | 867.6 us | 0.56 |
| fft 65536 | 393.8 us | 655.5 us | 0.60 |
| mean axis0 1000x1000 | 73.9 us | 123.1 us | 0.60 |
| sum axis0 1000x1000 | 73.4 us | 120.3 us | 0.61 |
| median 1000000 | 2.08 ms | 3.34 ms | 0.62 |
| strings.replace 100000 | 1.47 ms | 2.29 ms | 0.64 |
| bincount 1000000 | 746.3 us | 1.15 ms | 0.65 |
| strings.add 100000 | 357.8 us | 518.6 us | 0.69 |
| repeat 100000 x 5 | 113.1 us | 162.4 us | 0.70 |
| max axis1 1000x1000 | 101.8 us | 144.8 us | 0.70 |
| histogram 1000000 100 bins | 4.57 ms | 6.38 ms | 0.72 |
| argsort 1000000 | 4.56 ms | 6.22 ms | 0.73 |
| maximum 1000 | 343 ns | 467 ns | 0.74 |
| mean 1000000 | 109.2 us | 145.9 us | 0.75 |
| sqrt 1000000 masked | 2.44 ms | 3.23 ms | 0.76 |
| where 1000000 | 405.2 us | 514.0 us | 0.79 |
| fft 1048576 | 13.97 ms | 17.65 ms | 0.79 |
| cumsum 1000000 | 2.20 ms | 2.71 ms | 0.81 |
| mean 100000 | 13.2 us | 15.1 us | 0.88 |
| nanmax 1000000 | 57.1 us | 61.3 us | 0.93 |
| multiply 100000 | 11.6 us | 12.4 us | 0.94 |
| add 100000 | 11.6 us | 12.2 us | 0.95 |
| lstsq 200x50 | 261.9 us | 272.3 us | 0.96 |
| add 1000000 | 120.9 us | 125.2 us | 0.97 |
| multiply 1000000 | 122.2 us | 126.0 us | 0.97 |
| divide 1000000 masked | 2.41 ms | 2.44 ms | 0.99 |
| sqrt 1000000 | 694.8 us | 696.0 us | 1.00 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 218.0 us | 129.3 us | 1.69 |
| multiply (1000,1)*(1,1000) | 312.0 us | 85.8 us | 3.64 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 345 ns | 133 ns | 2.59 |
| absolute 100000 | 11.4 us | 10.9 us | 1.05 |
| absolute 1000000 | 122.7 us | 112.7 us | 1.09 |
| add 1000 | 330 ns | 193 ns | 1.71 |
| add 100000 | 11.6 us | 12.2 us | 0.95 |
| add 1000000 | 120.9 us | 125.2 us | 0.97 |
| add astype f32 1000000 | 94.5 us | 183.8 us | 0.51 |
| clip 1000 | 1.4 us | 245 ns | 5.77 |
| clip 100000 | 21.3 us | 18.7 us | 1.14 |
| clip 1000000 | 207.1 us | 187.1 us | 1.11 |
| divide 1000 | 462 ns | 421 ns | 1.10 |
| divide 100000 | 21.0 us | 37.9 us | 0.55 |
| divide 1000000 | 195.5 us | 382.4 us | 0.51 |
| exp 1000 | 703 ns | 2.2 us | 0.32 |
| exp 100000 | 45.6 us | 213.5 us | 0.21 |
| exp 1000000 | 437.9 us | 2.15 ms | 0.20 |
| isnan 1000000 | 69.0 us | 141.3 us | 0.49 |
| maximum 1000 | 343 ns | 467 ns | 0.74 |
| maximum 100000 | 16.6 us | 40.2 us | 0.41 |
| maximum 1000000 | 168.2 us | 412.4 us | 0.41 |
| multiply 1000 | 326 ns | 190 ns | 1.72 |
| multiply 100000 | 11.6 us | 12.4 us | 0.94 |
| multiply 1000000 | 122.2 us | 126.0 us | 0.97 |
| power 1000 | 2.1 us | 6.2 us | 0.33 |
| power 100000 | 167.6 us | 591.0 us | 0.28 |
| power 1000000 | 1.61 ms | 5.96 ms | 0.27 |
| sin 1000 | 6.8 us | 3.6 us | 1.87 |
| sin 100000 | 667.1 us | 359.0 us | 1.86 |
| sin 1000000 | 6.33 ms | 3.58 ms | 1.77 |
| sqrt 1000 | 962 ns | 731 ns | 1.32 |
| sqrt 100000 | 71.2 us | 69.6 us | 1.02 |
| sqrt 1000000 | 694.8 us | 696.0 us | 1.00 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.5 us | 21.8 us | 0.30 |
| fft 1024 | 6.4 us | 5.9 us | 1.08 |
| fft 1048576 | 13.97 ms | 17.65 ms | 0.79 |
| fft 65536 | 393.8 us | 655.5 us | 0.60 |
| fft2 256x256 | 440.4 us | 969.5 us | 0.45 |
| rfft 1048576 | 4.36 ms | 8.09 ms | 0.54 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 954.7 us | 896.4 us | 1.07 |
| det 256 | 1.41 ms | 785.4 us | 1.80 |
| dot vectors 1000000 | 369.4 us | 202.9 us | 1.82 |
| eig 128 | 2.12 ms | 1.99 ms | 1.07 |
| eigh 256 | 7.82 ms | 5.31 ms | 1.47 |
| einsum ij,jk->ik 128 | 315.9 us | 257.4 us | 1.23 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.52 |
| inv 128 | 716.8 us | 535.7 us | 1.34 |
| inv 256 | 5.27 ms | 3.53 ms | 1.49 |
| lstsq 200x50 | 261.9 us | 272.3 us | 0.96 |
| matmul 256 | 3.59 ms | 583.4 us | 6.16 |
| matmul 512 | 27.23 ms | 3.69 ms | 7.38 |
| matmul 64 | 52.8 us | 33.9 us | 1.56 |
| norm 1000000 | 368.0 us | 202.4 us | 1.82 |
| pinv 128 | 3.36 ms | 1.87 ms | 1.80 |
| qr 256 | 6.96 ms | 4.06 ms | 1.71 |
| solve 128 | 193.5 us | 149.6 us | 1.29 |
| solve 512 | 10.35 ms | 5.13 ms | 2.02 |
| svd 128 | 2.08 ms | 1.57 ms | 1.33 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 701.8 us | 1.41 ms | 0.50 |
| divide 1000000 masked | 2.41 ms | 2.44 ms | 0.99 |
| filled 1000000 masked | 523.9 us | 194.7 us | 2.69 |
| mean 1000000 masked | 812.2 us | 480.7 us | 1.69 |
| sqrt 1000000 masked | 2.44 ms | 3.23 ms | 0.76 |
| sum 1000000 masked | 604.0 us | 279.0 us | 2.16 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 582.8 us | 534.0 us | 1.09 |
| concatenate 2x1000000 | 220.4 us | 194.7 us | 1.13 |
| flip 1000000 | 195.5 us | 101.3 us | 1.93 |
| repeat 100000 x 5 | 113.1 us | 162.4 us | 0.70 |
| reshape copy 1000x1000 -> 500x2000 | 434.6 us | 791.4 us | 0.55 |
| roll 1000000 | 117.4 us | 97.5 us | 1.20 |
| stack 2x1000000 | 213.2 us | 196.1 us | 1.09 |
| take 100000 of 1000000 | 68.8 us | 206.4 us | 0.33 |
| tile 1000 x 100 | 6.9 us | 5.0 us | 1.38 |
| transpose copy 1000x1000 | 442.6 us | 793.8 us | 0.56 |
| where 1000000 | 405.2 us | 514.0 us | 0.79 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 57.1 us | 61.3 us | 0.93 |
| nanmean 1000000 | 741.0 us | 689.6 us | 1.07 |
| nansum 1000000 | 539.7 us | 455.7 us | 1.18 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 657.4 us | 1.40 ms | 0.47 |
| polyval deg 5, 1000000 | 2.48 ms | 948.4 us | 2.62 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 4.19 ms | 2.27 ms | 1.85 |
| RandomState randn 1000000 | 9.67 ms | 8.48 ms | 1.14 |
| default_rng integers 1000000 | 1.60 ms | 1.51 ms | 1.07 |
| default_rng permutation 100000 | 776.9 us | 556.4 us | 1.40 |
| default_rng random 1000000 | 2.45 ms | 971.9 us | 2.52 |
| default_rng standard_normal 1000000 | 7.29 ms | 5.30 ms | 1.38 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.0 us | 19.5 us | 0.41 |
| any 1000000 | 87.6 us | 194.4 us | 0.45 |
| argmax 100000 | 6.5 us | 12.8 us | 0.51 |
| argmax 1000000 | 65.0 us | 128.7 us | 0.50 |
| cumsum 100000 | 220.9 us | 82.1 us | 2.69 |
| cumsum 1000000 | 2.20 ms | 2.71 ms | 0.81 |
| max 100000 | 5.1 us | 12.7 us | 0.40 |
| max 1000000 | 56.3 us | 127.9 us | 0.44 |
| max axis1 1000x1000 | 101.8 us | 144.8 us | 0.70 |
| mean 100000 | 13.2 us | 15.1 us | 0.88 |
| mean 1000000 | 109.2 us | 145.9 us | 0.75 |
| mean axis0 1000x1000 | 73.9 us | 123.1 us | 0.60 |
| min 100000 | 5.2 us | 12.8 us | 0.40 |
| min 1000000 | 56.4 us | 128.0 us | 0.44 |
| std 100000 | 49.1 us | 35.9 us | 1.36 |
| std 1000000 | 425.8 us | 372.0 us | 1.14 |
| sum 100000 | 12.6 us | 7.0 us | 1.81 |
| sum 1000000 | 108.4 us | 83.2 us | 1.30 |
| sum axis0 1000x1000 | 73.4 us | 120.3 us | 0.61 |
| sum axis1 1000x1000 | 116.7 us | 76.0 us | 1.53 |
| var 100000 | 48.8 us | 35.6 us | 1.37 |
| var 1000000 | 424.3 us | 376.4 us | 1.13 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 443.0 us | 357.6 us | 1.24 |
| argsort 1000000 | 4.56 ms | 6.22 ms | 0.73 |
| partition 1000000 | 801.7 us | 1.96 ms | 0.41 |
| searchsorted 100000 in 1000000 | 1.34 ms | 3.64 ms | 0.37 |
| sort 100000 | 102.1 us | 195.1 us | 0.52 |
| sort 1000000 | 859.3 us | 2.00 ms | 0.43 |
| unique 100000 ints | 1.05 ms | 941.3 us | 1.12 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 746.3 us | 1.15 ms | 0.65 |
| corrcoef 100x10000 | 19.12 ms | 6.64 ms | 2.88 |
| cov 100x10000 | 18.97 ms | 6.57 ms | 2.89 |
| histogram 1000000 100 bins | 4.57 ms | 6.38 ms | 0.72 |
| median 1000000 | 2.08 ms | 3.34 ms | 0.62 |
| percentile 1000000 | 3.76 ms | 3.12 ms | 1.20 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 357.8 us | 518.6 us | 0.69 |
| strings.center 100000 | 488.2 us | 867.6 us | 0.56 |
| strings.count 100000 | 423.7 us | 913.9 us | 0.46 |
| strings.find 100000 | 550.1 us | 1.12 ms | 0.49 |
| strings.isalpha 100000 | 503.6 us | 971.3 us | 0.52 |
| strings.replace 100000 | 1.47 ms | 2.29 ms | 0.64 |
| strings.startswith 100000 | 190.0 us | 179.7 us | 1.06 |
| strings.strip 100000 | 288.4 us | 513.8 us | 0.56 |
| strings.upper 100000 | 9.17 ms | 484.4 us | 18.93 |
