# num-rs against NumPy

133 cases compared of 133. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **1.24**; num-rs is faster in 87 cases, slower in 46.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 3.27 | add (1000,1000)+(1000,)  (1.86) |
| elementwise | 33 | 1.28 | power arrays 1000000 (0.31) |
| fft | 6 | 1.00 | fft 1000 (not a power of two) (0.54) |
| linalg | 19 | 1.95 | einsum trace ii 1000 (0.51) |
| ma | 6 | 1.23 | add 1000000 masked (0.44) |
| manipulation | 11 | 0.92 | repeat 100000 x 5 (0.49) |
| nanfuncs | 3 | 1.59 | nanmax 1000000 (1.05) |
| polynomial | 2 | 0.97 | polyfit deg 5, 10000 (0.52) |
| random | 6 | 1.46 | RandomState randn 1000000 (1.17) |
| reductions | 22 | 1.17 | max axis1 1000x1000 (0.62) |
| sorting | 8 | 0.72 | sort 1000000 (0.40) |
| statistics | 6 | 1.38 | median 1000000 (0.66) |
| strings | 9 | 0.89 | strings.count 100000 (0.46) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| power arrays 1000000 | 967.0 us | 3.09 ms | 0.31 |
| sort 1000000 | 728.7 us | 1.81 ms | 0.40 |
| add 1000000 masked | 700.3 us | 1.58 ms | 0.44 |
| add astype f32 1000000 | 90.9 us | 199.2 us | 0.46 |
| strings.count 100000 | 423.5 us | 918.5 us | 0.46 |
| partition 1000000 | 798.1 us | 1.67 ms | 0.48 |
| sort 100000 | 101.9 us | 212.9 us | 0.48 |
| repeat 100000 x 5 | 112.4 us | 229.1 us | 0.49 |
| strings.find 100000 | 557.3 us | 1.12 ms | 0.50 |
| sort random 1000000 | 1.12 ms | 2.24 ms | 0.50 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.51 |
| polyfit deg 5, 10000 | 650.8 us | 1.26 ms | 0.52 |
| strings.isalpha 100000 | 504.9 us | 965.7 us | 0.52 |
| fft 1000 (not a power of two) | 6.5 us | 11.9 us | 0.54 |
| transpose copy 1000x1000 | 430.3 us | 787.6 us | 0.55 |
| reshape copy 1000x1000 -> 500x2000 | 431.6 us | 788.5 us | 0.55 |
| strings.strip 100000 | 291.7 us | 519.9 us | 0.56 |
| exp 100000 | 40.5 us | 71.9 us | 0.56 |
| power 100000 | 160.5 us | 280.1 us | 0.57 |
| power 1000000 | 1.61 ms | 2.80 ms | 0.57 |
| strings.center 100000 | 486.2 us | 845.5 us | 0.58 |
| max axis1 1000x1000 | 99.1 us | 159.5 us | 0.62 |
| strings.replace 100000 | 1.49 ms | 2.30 ms | 0.65 |
| exp 1000000 | 469.7 us | 711.0 us | 0.66 |
| median 1000000 | 2.05 ms | 3.09 ms | 0.66 |
| strings.add 100000 | 357.4 us | 516.6 us | 0.69 |
| power 1000 | 2.0 us | 2.8 us | 0.70 |
| isnan 1000000 | 67.8 us | 92.3 us | 0.73 |
| mean 1000000 | 107.5 us | 145.6 us | 0.74 |
| take 100000 of 1000000 | 59.5 us | 79.0 us | 0.75 |
| histogram 1000000 100 bins | 4.50 ms | 5.69 ms | 0.79 |
| maximum 1000000 | 153.5 us | 190.8 us | 0.80 |
| fft2 256x256 | 466.0 us | 576.8 us | 0.81 |
| any 100000 | 8.4 us | 10.2 us | 0.82 |
| any 1000000 | 85.3 us | 103.1 us | 0.83 |
| add 1000000 | 105.4 us | 123.6 us | 0.85 |
| argsort 1000000 | 4.55 ms | 5.29 ms | 0.86 |
| maximum 100000 | 16.5 us | 18.6 us | 0.88 |
| rfft 1048576 | 4.23 ms | 4.72 ms | 0.90 |
| mean 100000 | 13.5 us | 14.9 us | 0.90 |
| sqrt 1000000 masked | 2.41 ms | 2.64 ms | 0.91 |
| multiply 1000000 | 103.5 us | 112.0 us | 0.92 |
| exp 1000 | 675 ns | 718 ns | 0.94 |
| where 1000000 | 400.1 us | 414.2 us | 0.97 |
| divide 1000000 | 194.1 us | 199.9 us | 0.97 |
| cumsum 1000000 | 2.22 ms | 2.24 ms | 0.99 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 196.1 us | 105.4 us | 1.86 |
| multiply (1000,1)*(1,1000) | 328.2 us | 57.1 us | 5.75 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 336 ns | 70 ns | 4.83 |
| absolute 100000 | 11.3 us | 10.1 us | 1.12 |
| absolute 1000000 | 110.1 us | 104.3 us | 1.06 |
| add 1000 | 315 ns | 107 ns | 2.95 |
| add 100000 | 11.6 us | 10.9 us | 1.07 |
| add 1000000 | 105.4 us | 123.6 us | 0.85 |
| add astype f32 1000000 | 90.9 us | 199.2 us | 0.46 |
| clip 1000 | 1.4 us | 80 ns | 17.52 |
| clip 100000 | 21.1 us | 10.2 us | 2.06 |
| clip 1000000 | 203.4 us | 103.7 us | 1.96 |
| divide 1000 | 438 ns | 237 ns | 1.85 |
| divide 100000 | 20.6 us | 20.0 us | 1.03 |
| divide 1000000 | 194.1 us | 199.9 us | 0.97 |
| exp 1000 | 675 ns | 718 ns | 0.94 |
| exp 100000 | 40.5 us | 71.9 us | 0.56 |
| exp 1000000 | 469.7 us | 711.0 us | 0.66 |
| isnan 1000000 | 67.8 us | 92.3 us | 0.73 |
| maximum 1000 | 323 ns | 195 ns | 1.66 |
| maximum 100000 | 16.5 us | 18.6 us | 0.88 |
| maximum 1000000 | 153.5 us | 190.8 us | 0.80 |
| multiply 1000 | 313 ns | 107 ns | 2.93 |
| multiply 100000 | 11.7 us | 10.9 us | 1.08 |
| multiply 1000000 | 103.5 us | 112.0 us | 0.92 |
| power 1000 | 2.0 us | 2.8 us | 0.70 |
| power 100000 | 160.5 us | 280.1 us | 0.57 |
| power 1000000 | 1.61 ms | 2.80 ms | 0.57 |
| power arrays 1000000 | 967.0 us | 3.09 ms | 0.31 |
| sin 1000 | 6.6 us | 3.5 us | 1.89 |
| sin 100000 | 648.3 us | 349.2 us | 1.86 |
| sin 1000000 | 6.33 ms | 3.48 ms | 1.82 |
| sqrt 1000 | 924 ns | 386 ns | 2.40 |
| sqrt 100000 | 69.1 us | 34.6 us | 2.00 |
| sqrt 1000000 | 704.4 us | 348.4 us | 2.02 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 6.5 us | 11.9 us | 0.54 |
| fft 1024 | 6.4 us | 3.6 us | 1.76 |
| fft 1048576 | 12.81 ms | 10.79 ms | 1.19 |
| fft 65536 | 385.4 us | 323.1 us | 1.19 |
| fft2 256x256 | 466.0 us | 576.8 us | 0.81 |
| rfft 1048576 | 4.23 ms | 4.72 ms | 0.90 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 945.2 us | 813.4 us | 1.16 |
| det 256 | 1.39 ms | 675.2 us | 2.06 |
| dot vectors 1000000 | 370.2 us | 188.0 us | 1.97 |
| eig 128 | 2.11 ms | 1.76 ms | 1.20 |
| eigh 256 | 7.79 ms | 4.59 ms | 1.70 |
| einsum ij,jk->ik 128 | 315.5 us | 177.9 us | 1.77 |
| einsum trace ii 1000 | 1.3 us | 2.6 us | 0.51 |
| inv 128 | 710.7 us | 454.5 us | 1.56 |
| inv 256 | 5.22 ms | 2.57 ms | 2.03 |
| lstsq 200x50 | 260.7 us | 239.7 us | 1.09 |
| matmul 256 | 3.58 ms | 491.0 us | 7.29 |
| matmul 512 | 27.35 ms | 2.02 ms | 13.52 |
| matmul 64 | 53.3 us | 21.0 us | 2.54 |
| norm 1000000 | 365.7 us | 175.1 us | 2.09 |
| pinv 128 | 3.34 ms | 1.56 ms | 2.14 |
| qr 256 | 6.84 ms | 3.56 ms | 1.92 |
| solve 128 | 191.6 us | 131.1 us | 1.46 |
| solve 512 | 10.23 ms | 4.64 ms | 2.20 |
| svd 128 | 2.07 ms | 1.35 ms | 1.54 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 700.3 us | 1.58 ms | 0.44 |
| divide 1000000 masked | 2.22 ms | 1.93 ms | 1.15 |
| filled 1000000 masked | 497.7 us | 235.2 us | 2.12 |
| mean 1000000 masked | 786.9 us | 426.1 us | 1.85 |
| sqrt 1000000 masked | 2.41 ms | 2.64 ms | 0.91 |
| sum 1000000 masked | 584.0 us | 309.9 us | 1.88 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 586.7 us | 346.2 us | 1.69 |
| concatenate 2x1000000 | 195.1 us | 193.1 us | 1.01 |
| flip 1000000 | 190.0 us | 102.3 us | 1.86 |
| repeat 100000 x 5 | 112.4 us | 229.1 us | 0.49 |
| reshape copy 1000x1000 -> 500x2000 | 431.6 us | 788.5 us | 0.55 |
| roll 1000000 | 102.9 us | 97.9 us | 1.05 |
| stack 2x1000000 | 196.1 us | 193.0 us | 1.02 |
| take 100000 of 1000000 | 59.5 us | 79.0 us | 0.75 |
| tile 1000 x 100 | 5.9 us | 5.3 us | 1.10 |
| transpose copy 1000x1000 | 430.3 us | 787.6 us | 0.55 |
| where 1000000 | 400.1 us | 414.2 us | 0.97 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 55.9 us | 53.1 us | 1.05 |
| nanmean 1000000 | 739.4 us | 383.0 us | 1.93 |
| nansum 1000000 | 536.3 us | 269.0 us | 1.99 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 650.8 us | 1.26 ms | 0.52 |
| polyval deg 5, 1000000 | 2.30 ms | 1.27 ms | 1.82 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 3.00 ms | 2.09 ms | 1.44 |
| RandomState randn 1000000 | 9.63 ms | 8.26 ms | 1.17 |
| default_rng integers 1000000 | 1.60 ms | 1.22 ms | 1.32 |
| default_rng permutation 100000 | 778.3 us | 537.4 us | 1.45 |
| default_rng random 1000000 | 2.44 ms | 1.07 ms | 2.28 |
| default_rng standard_normal 1000000 | 7.28 ms | 5.40 ms | 1.35 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 8.4 us | 10.2 us | 0.82 |
| any 1000000 | 85.3 us | 103.1 us | 0.83 |
| argmax 100000 | 6.6 us | 4.8 us | 1.37 |
| argmax 1000000 | 64.1 us | 50.0 us | 1.28 |
| cumsum 100000 | 220.6 us | 81.8 us | 2.70 |
| cumsum 1000000 | 2.22 ms | 2.24 ms | 0.99 |
| max 100000 | 5.2 us | 4.7 us | 1.10 |
| max 1000000 | 52.4 us | 49.5 us | 1.06 |
| max axis1 1000x1000 | 99.1 us | 159.5 us | 0.62 |
| mean 100000 | 13.5 us | 14.9 us | 0.90 |
| mean 1000000 | 107.5 us | 145.6 us | 0.74 |
| mean axis0 1000x1000 | 84.9 us | 73.9 us | 1.15 |
| min 100000 | 5.2 us | 4.8 us | 1.10 |
| min 1000000 | 50.7 us | 49.9 us | 1.02 |
| std 100000 | 48.7 us | 34.1 us | 1.43 |
| std 1000000 | 420.0 us | 345.3 us | 1.22 |
| sum 100000 | 12.6 us | 6.7 us | 1.89 |
| sum 1000000 | 106.8 us | 71.4 us | 1.49 |
| sum axis0 1000x1000 | 82.8 us | 72.9 us | 1.14 |
| sum axis1 1000x1000 | 115.5 us | 64.3 us | 1.79 |
| var 100000 | 48.1 us | 34.5 us | 1.39 |
| var 1000000 | 422.4 us | 358.0 us | 1.18 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 433.0 us | 348.5 us | 1.24 |
| argsort 1000000 | 4.55 ms | 5.29 ms | 0.86 |
| partition 1000000 | 798.1 us | 1.67 ms | 0.48 |
| searchsorted 100000 in 1000000 | 1.34 ms | 1.05 ms | 1.27 |
| sort 100000 | 101.9 us | 212.9 us | 0.48 |
| sort 1000000 | 728.7 us | 1.81 ms | 0.40 |
| sort random 1000000 | 1.12 ms | 2.24 ms | 0.50 |
| unique 100000 ints | 1.05 ms | 928.2 us | 1.13 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 742.6 us | 656.9 us | 1.13 |
| corrcoef 100x10000 | 18.77 ms | 6.05 ms | 3.10 |
| cov 100x10000 | 18.73 ms | 6.04 ms | 3.10 |
| histogram 1000000 100 bins | 4.50 ms | 5.69 ms | 0.79 |
| median 1000000 | 2.05 ms | 3.09 ms | 0.66 |
| percentile 1000000 | 3.67 ms | 3.02 ms | 1.22 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 357.4 us | 516.6 us | 0.69 |
| strings.center 100000 | 486.2 us | 845.5 us | 0.58 |
| strings.count 100000 | 423.5 us | 918.5 us | 0.46 |
| strings.find 100000 | 557.3 us | 1.12 ms | 0.50 |
| strings.isalpha 100000 | 504.9 us | 965.7 us | 0.52 |
| strings.replace 100000 | 1.49 ms | 2.30 ms | 0.65 |
| strings.startswith 100000 | 192.3 us | 181.8 us | 1.06 |
| strings.strip 100000 | 291.7 us | 519.9 us | 0.56 |
| strings.upper 100000 | 9.28 ms | 482.2 us | 19.24 |
