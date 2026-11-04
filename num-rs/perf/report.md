# num-rs against NumPy

133 cases compared of 133. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.58**; num-rs is faster in 115 cases, slower in 18.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 3.24 | add (1000,1000)+(1000,)  (1.79) |
| elementwise | 33 | 1.50 | exp 100000 (0.69) |
| fft | 6 | 1.21 | fft2 256x256 (0.83) |
| linalg | 19 | 2.07 | lstsq 200x50 (1.09) |
| ma | 6 | 2.17 | divide 1000000 masked (1.24) |
| manipulation | 11 | 1.18 | take 100000 of 1000000 (0.88) |
| nanfuncs | 3 | 1.68 | nanmax 1000000 (1.15) |
| polynomial | 2 | 2.08 | polyval deg 5, 1000000 (1.82) |
| random | 6 | 1.42 | default_rng integers 1000000 (1.06) |
| reductions | 22 | 1.31 | any 100000 (0.79) |
| sorting | 8 | 1.34 | sort random 1000000 (0.55) |
| statistics | 6 | 2.33 | bincount 1000000 (1.12) |
| strings | 9 | 1.73 | strings.center 100000 (0.89) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| sort random 1000000 | 1.12 ms | 2.03 ms | 0.55 |
| exp 100000 | 46.1 us | 66.7 us | 0.69 |
| exp 1000000 | 470.5 us | 670.9 us | 0.70 |
| argsort 1000000 | 4.70 ms | 6.61 ms | 0.71 |
| power 1000 | 2.1 us | 2.8 us | 0.72 |
| isnan 1000000 | 72.1 us | 99.7 us | 0.72 |
| any 100000 | 8.2 us | 10.4 us | 0.79 |
| cumsum 1000000 | 2.20 ms | 2.76 ms | 0.80 |
| any 1000000 | 84.1 us | 102.9 us | 0.82 |
| fft2 256x256 | 451.6 us | 543.6 us | 0.83 |
| take 100000 of 1000000 | 70.1 us | 79.6 us | 0.88 |
| strings.center 100000 | 488.8 us | 548.3 us | 0.89 |
| maximum 1000000 | 159.3 us | 173.9 us | 0.92 |
| add 1000000 | 108.9 us | 118.1 us | 0.92 |
| multiply 1000000 | 108.5 us | 117.4 us | 0.92 |
| absolute 1000000 | 110.9 us | 114.4 us | 0.97 |
| where 1000000 | 402.5 us | 411.3 us | 0.98 |
| exp 1000 | 681 ns | 687 ns | 0.99 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 205.9 us | 115.0 us | 1.79 |
| multiply (1000,1)*(1,1000) | 325.5 us | 55.5 us | 5.86 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 355 ns | 88 ns | 4.05 |
| absolute 100000 | 11.9 us | 10.5 us | 1.13 |
| absolute 1000000 | 110.9 us | 114.4 us | 0.97 |
| add 1000 | 335 ns | 112 ns | 3.01 |
| add 100000 | 11.8 us | 11.1 us | 1.06 |
| add 1000000 | 108.9 us | 118.1 us | 0.92 |
| add astype f32 1000000 | 91.2 us | 75.3 us | 1.21 |
| clip 1000 | 1.5 us | 90 ns | 16.71 |
| clip 100000 | 22.3 us | 10.6 us | 2.10 |
| clip 1000000 | 220.8 us | 113.7 us | 1.94 |
| divide 1000 | 454 ns | 235 ns | 1.93 |
| divide 100000 | 21.1 us | 20.2 us | 1.04 |
| divide 1000000 | 199.6 us | 188.7 us | 1.06 |
| exp 1000 | 681 ns | 687 ns | 0.99 |
| exp 100000 | 46.1 us | 66.7 us | 0.69 |
| exp 1000000 | 470.5 us | 670.9 us | 0.70 |
| isnan 1000000 | 72.1 us | 99.7 us | 0.72 |
| maximum 1000 | 350 ns | 126 ns | 2.79 |
| maximum 100000 | 17.3 us | 17.1 us | 1.01 |
| maximum 1000000 | 159.3 us | 173.9 us | 0.92 |
| multiply 1000 | 324 ns | 111 ns | 2.91 |
| multiply 100000 | 11.9 us | 11.1 us | 1.06 |
| multiply 1000000 | 108.5 us | 117.4 us | 0.92 |
| power 1000 | 2.1 us | 2.8 us | 0.72 |
| power 100000 | 168.2 us | 160.4 us | 1.05 |
| power 1000000 | 1.66 ms | 859.7 us | 1.93 |
| power arrays 1000000 | 978.4 us | 853.2 us | 1.15 |
| sin 1000 | 6.8 us | 3.5 us | 1.93 |
| sin 100000 | 668.1 us | 350.7 us | 1.91 |
| sin 1000000 | 6.55 ms | 3.49 ms | 1.88 |
| sqrt 1000 | 962 ns | 388 ns | 2.48 |
| sqrt 100000 | 71.6 us | 34.8 us | 2.06 |
| sqrt 1000000 | 727.0 us | 357.1 us | 2.04 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.5 us | 4.7 us | 1.39 |
| fft 1024 | 6.4 us | 3.6 us | 1.75 |
| fft 1048576 | 13.87 ms | 11.48 ms | 1.21 |
| fft 65536 | 395.6 us | 315.8 us | 1.25 |
| fft2 256x256 | 451.6 us | 543.6 us | 0.83 |
| rfft 1048576 | 4.30 ms | 4.24 ms | 1.01 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 971.9 us | 796.2 us | 1.22 |
| det 256 | 1.43 ms | 693.6 us | 2.06 |
| dot vectors 1000000 | 370.4 us | 187.1 us | 1.98 |
| eig 128 | 2.15 ms | 1.82 ms | 1.18 |
| eigh 256 | 7.81 ms | 4.58 ms | 1.71 |
| einsum ij,jk->ik 128 | 318.0 us | 176.4 us | 1.80 |
| einsum trace ii 1000 | 1.3 us | 678 ns | 1.87 |
| inv 128 | 719.4 us | 438.8 us | 1.64 |
| inv 256 | 5.29 ms | 2.66 ms | 1.99 |
| lstsq 200x50 | 261.7 us | 241.0 us | 1.09 |
| matmul 256 | 3.64 ms | 531.4 us | 6.85 |
| matmul 512 | 27.70 ms | 2.18 ms | 12.69 |
| matmul 64 | 53.1 us | 27.9 us | 1.90 |
| norm 1000000 | 366.9 us | 172.6 us | 2.13 |
| pinv 128 | 3.38 ms | 1.56 ms | 2.17 |
| qr 256 | 6.82 ms | 3.60 ms | 1.89 |
| solve 128 | 194.9 us | 133.3 us | 1.46 |
| solve 512 | 10.47 ms | 4.24 ms | 2.47 |
| svd 128 | 2.09 ms | 1.34 ms | 1.56 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 723.9 us | 165.2 us | 4.38 |
| divide 1000000 masked | 2.35 ms | 1.89 ms | 1.24 |
| filled 1000000 masked | 555.6 us | 198.1 us | 2.80 |
| mean 1000000 masked | 805.6 us | 385.9 us | 2.09 |
| sqrt 1000000 masked | 2.45 ms | 1.69 ms | 1.45 |
| sum 1000000 masked | 607.5 us | 271.2 us | 2.24 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 591.2 us | 342.0 us | 1.73 |
| concatenate 2x1000000 | 208.1 us | 198.9 us | 1.05 |
| flip 1000000 | 192.4 us | 101.5 us | 1.90 |
| repeat 100000 x 5 | 113.4 us | 97.2 us | 1.17 |
| reshape copy 1000x1000 -> 500x2000 | 466.9 us | 401.5 us | 1.16 |
| roll 1000000 | 101.2 us | 99.8 us | 1.01 |
| stack 2x1000000 | 221.7 us | 200.5 us | 1.11 |
| take 100000 of 1000000 | 70.1 us | 79.6 us | 0.88 |
| tile 1000 x 100 | 7.1 us | 5.6 us | 1.26 |
| transpose copy 1000x1000 | 442.4 us | 396.1 us | 1.12 |
| where 1000000 | 402.5 us | 411.3 us | 0.98 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 56.6 us | 49.2 us | 1.15 |
| nanmean 1000000 | 768.4 us | 391.6 us | 1.96 |
| nansum 1000000 | 567.4 us | 269.9 us | 2.10 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 652.5 us | 273.9 us | 2.38 |
| polyval deg 5, 1000000 | 2.21 ms | 1.21 ms | 1.82 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 3.00 ms | 2.09 ms | 1.43 |
| RandomState randn 1000000 | 9.63 ms | 8.34 ms | 1.15 |
| default_rng integers 1000000 | 1.60 ms | 1.51 ms | 1.06 |
| default_rng permutation 100000 | 786.7 us | 547.9 us | 1.44 |
| default_rng random 1000000 | 2.44 ms | 1.07 ms | 2.28 |
| default_rng standard_normal 1000000 | 7.28 ms | 5.16 ms | 1.41 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.2 us | 10.4 us | 0.79 |
| any 1000000 | 84.1 us | 102.9 us | 0.82 |
| argmax 100000 | 6.5 us | 4.7 us | 1.39 |
| argmax 1000000 | 64.7 us | 49.7 us | 1.30 |
| cumsum 100000 | 218.4 us | 81.8 us | 2.67 |
| cumsum 1000000 | 2.20 ms | 2.76 ms | 0.80 |
| max 100000 | 5.4 us | 4.6 us | 1.16 |
| max 1000000 | 50.6 us | 50.1 us | 1.01 |
| max axis1 1000x1000 | 102.5 us | 61.6 us | 1.66 |
| mean 100000 | 13.8 us | 6.4 us | 2.15 |
| mean 1000000 | 109.3 us | 65.4 us | 1.67 |
| mean axis0 1000x1000 | 78.9 us | 73.9 us | 1.07 |
| min 100000 | 5.5 us | 4.7 us | 1.17 |
| min 1000000 | 50.9 us | 49.9 us | 1.02 |
| std 100000 | 50.7 us | 34.1 us | 1.48 |
| std 1000000 | 400.0 us | 351.6 us | 1.14 |
| sum 100000 | 13.1 us | 6.5 us | 2.01 |
| sum 1000000 | 107.5 us | 72.8 us | 1.48 |
| sum axis0 1000x1000 | 81.7 us | 72.4 us | 1.13 |
| sum axis1 1000x1000 | 117.8 us | 63.0 us | 1.87 |
| var 100000 | 50.2 us | 34.6 us | 1.45 |
| var 1000000 | 421.9 us | 354.2 us | 1.19 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 445.4 us | 354.1 us | 1.26 |
| argsort 1000000 | 4.70 ms | 6.61 ms | 0.71 |
| partition 1000000 | 808.8 us | 231.2 us | 3.50 |
| searchsorted 100000 in 1000000 | 1.35 ms | 1.04 ms | 1.29 |
| sort 100000 | 102.4 us | 76.2 us | 1.34 |
| sort 1000000 | 774.3 us | 261.2 us | 2.96 |
| sort random 1000000 | 1.12 ms | 2.03 ms | 0.55 |
| unique 100000 ints | 1.08 ms | 933.3 us | 1.15 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 747.0 us | 664.2 us | 1.12 |
| corrcoef 100x10000 | 18.80 ms | 6.33 ms | 2.97 |
| cov 100x10000 | 18.75 ms | 6.12 ms | 3.07 |
| histogram 1000000 100 bins | 4.48 ms | 2.55 ms | 1.76 |
| median 1000000 | 2.14 ms | 840.3 us | 2.55 |
| percentile 1000000 | 3.68 ms | 1.05 ms | 3.49 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 358.4 us | 320.4 us | 1.12 |
| strings.center 100000 | 488.8 us | 548.3 us | 0.89 |
| strings.count 100000 | 425.1 us | 416.5 us | 1.02 |
| strings.find 100000 | 556.5 us | 541.9 us | 1.03 |
| strings.isalpha 100000 | 503.9 us | 131.2 us | 3.84 |
| strings.replace 100000 | 1.48 ms | 1.29 ms | 1.14 |
| strings.startswith 100000 | 189.9 us | 156.1 us | 1.22 |
| strings.strip 100000 | 289.9 us | 276.6 us | 1.05 |
| strings.upper 100000 | 9.25 ms | 399.0 us | 23.19 |
