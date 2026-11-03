# num-rs against NumPy

125 cases compared of 125. The factor is NumPy's time over num-rs's: above 1 num-rs is faster.

Geometric mean of the factor: **0.74**; num-rs is faster in 53 cases, slower in 72.

| group | cases | geometric mean | slowest case (factor) |
| --- | ---: | ---: | --- |
| broadcast | 2 | 2.54 | add (1000,1000)+(1000,)  (1.81) |
| elementwise | 32 | 0.71 | exp 100000 (0.12) |
| fft | 6 | 0.44 | fft 1000 (not a power of two) (0.11) |
| linalg | 19 | 1.17 | einsum trace ii 1000 (0.01) |
| ma | 6 | 1.26 | add 1000000 masked (0.43) |
| manipulation | 11 | 0.53 | take 100000 of 1000000 (0.08) |
| nanfuncs | 3 | 0.63 | nanmax 1000000 (0.08) |
| polynomial | 2 | 1.84 | polyfit deg 5, 10000 (0.49) |
| random | 6 | 1.34 | default_rng integers 1000000 (0.88) |
| reductions | 22 | 0.54 | any 1000000 (0.20) |
| sorting | 7 | 0.58 | partition 1000000 (0.16) |
| statistics | 6 | 0.64 | cov 100x10000 (0.52) |
| strings | 3 | 0.49 | strings.add 100000 (0.13) |

## Slower than NumPy

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| einsum trace ii 1000 | 1.9 us | 133.2 us | 0.01 |
| nanmax 1000000 | 70.4 us | 931.3 us | 0.08 |
| take 100000 of 1000000 | 84.3 us | 996.2 us | 0.08 |
| fft 1000 (not a power of two) | 9.4 us | 82.8 us | 0.11 |
| exp 100000 | 53.4 us | 443.9 us | 0.12 |
| exp 1000000 | 532.0 us | 4.33 ms | 0.12 |
| strings.add 100000 | 657.5 us | 5.19 ms | 0.13 |
| add astype f32 1000000 | 104.5 us | 770.5 us | 0.14 |
| norm 1000000 | 385.3 us | 2.59 ms | 0.15 |
| partition 1000000 | 958.0 us | 6.11 ms | 0.16 |
| repeat 100000 x 5 | 150.4 us | 885.8 us | 0.17 |
| power 100000 | 176.6 us | 967.9 us | 0.18 |
| any 1000000 | 97.1 us | 493.1 us | 0.20 |
| any 100000 | 11.0 us | 52.1 us | 0.21 |
| roll 1000000 | 152.1 us | 703.3 us | 0.22 |
| exp 1000 | 949 ns | 4.2 us | 0.22 |
| sort 1000000 | 1.12 ms | 4.96 ms | 0.22 |
| searchsorted 100000 in 1000000 | 1.42 ms | 6.15 ms | 0.23 |
| power 1000 | 2.4 us | 9.8 us | 0.24 |
| max 100000 | 6.1 us | 25.0 us | 0.24 |
| min 100000 | 6.1 us | 25.1 us | 0.24 |
| where 1000000 | 637.0 us | 2.57 ms | 0.25 |
| power 1000000 | 1.82 ms | 7.03 ms | 0.26 |
| min 1000000 | 67.1 us | 244.8 us | 0.27 |
| max 1000000 | 67.1 us | 244.3 us | 0.27 |
| strings.find 100000 | 988.4 us | 3.24 ms | 0.31 |
| mean axis0 1000x1000 | 96.8 us | 290.9 us | 0.33 |
| var 1000000 | 558.7 us | 1.51 ms | 0.37 |
| std 1000000 | 571.4 us | 1.52 ms | 0.38 |
| rfft 1048576 | 7.82 ms | 20.66 ms | 0.38 |
| isnan 1000000 | 78.3 us | 205.0 us | 0.38 |
| argmax 1000000 | 97.9 us | 245.4 us | 0.40 |
| max axis1 1000x1000 | 103.1 us | 253.8 us | 0.41 |
| maximum 100000 | 20.0 us | 48.8 us | 0.41 |
| argmax 100000 | 10.2 us | 25.0 us | 0.41 |
| add 1000000 masked | 1.28 ms | 3.00 ms | 0.43 |
| fft2 256x256 | 564.7 us | 1.16 ms | 0.49 |
| polyfit deg 5, 10000 | 872.8 us | 1.77 ms | 0.49 |
| boolean mask 1000000 | 1.00 ms | 1.95 ms | 0.51 |
| cov 100x10000 | 20.74 ms | 39.58 ms | 0.52 |
| sort 100000 | 158.3 us | 297.2 us | 0.53 |
| corrcoef 100x10000 | 21.18 ms | 39.69 ms | 0.53 |
| transpose copy 1000x1000 | 689.3 us | 1.29 ms | 0.54 |
| maximum 1000000 | 367.0 us | 683.0 us | 0.54 |
| reshape copy 1000x1000 -> 500x2000 | 932.9 us | 1.73 ms | 0.54 |
| bincount 1000000 | 907.5 us | 1.64 ms | 0.55 |
| divide 100000 | 22.3 us | 39.9 us | 0.56 |
| cumsum 1000000 | 2.34 ms | 4.09 ms | 0.57 |
| fft 1048576 | 25.16 ms | 41.74 ms | 0.60 |
| fft 65536 | 495.9 us | 785.1 us | 0.63 |
| divide 1000000 | 347.3 us | 540.8 us | 0.64 |
| sum axis0 1000x1000 | 92.6 us | 139.9 us | 0.66 |
| histogram 1000000 100 bins | 7.40 ms | 10.82 ms | 0.68 |
| mean 1000000 | 131.4 us | 190.1 us | 0.69 |
| argsort 1000000 | 7.26 ms | 10.24 ms | 0.71 |
| median 1000000 | 3.67 ms | 5.14 ms | 0.71 |
| sqrt 1000000 masked | 3.86 ms | 5.19 ms | 0.74 |
| unique 100000 ints | 1.09 ms | 1.41 ms | 0.77 |
| multiply 100000 | 12.1 us | 15.7 us | 0.77 |
| maximum 1000 | 494 ns | 590 ns | 0.84 |
| absolute 1000000 | 142.2 us | 169.5 us | 0.84 |
| multiply 1000000 | 144.2 us | 167.0 us | 0.86 |
| default_rng integers 1000000 | 2.80 ms | 3.19 ms | 0.88 |
| add 100000 | 13.3 us | 15.1 us | 0.88 |
| add 1000000 | 145.5 us | 165.2 us | 0.88 |
| fft 1024 | 8.8 us | 9.7 us | 0.91 |
| std 100000 | 60.2 us | 65.9 us | 0.91 |
| mean 100000 | 16.0 us | 17.2 us | 0.93 |
| sqrt 100000 | 73.7 us | 78.5 us | 0.94 |
| percentile 1000000 | 4.66 ms | 4.91 ms | 0.95 |
| sqrt 1000000 | 748.1 us | 780.7 us | 0.96 |
| sin 100000 | 718.3 us | 734.3 us | 0.98 |

## broadcast

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add (1000,1000)+(1000,)  | 255.9 us | 141.6 us | 1.81 |
| multiply (1000,1)*(1,1000) | 354.1 us | 99.2 us | 3.57 |

## elementwise

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| absolute 1000 | 500 ns | 154 ns | 3.26 |
| absolute 100000 | 13.1 us | 13.0 us | 1.01 |
| absolute 1000000 | 142.2 us | 169.5 us | 0.84 |
| add 1000 | 506 ns | 239 ns | 2.11 |
| add 100000 | 13.3 us | 15.1 us | 0.88 |
| add 1000000 | 145.5 us | 165.2 us | 0.88 |
| add astype f32 1000000 | 104.5 us | 770.5 us | 0.14 |
| clip 1000 | 2.2 us | 284 ns | 7.91 |
| clip 100000 | 37.1 us | 23.7 us | 1.57 |
| clip 1000000 | 347.5 us | 287.6 us | 1.21 |
| divide 1000 | 633 ns | 486 ns | 1.30 |
| divide 100000 | 22.3 us | 39.9 us | 0.56 |
| divide 1000000 | 347.3 us | 540.8 us | 0.64 |
| exp 1000 | 949 ns | 4.2 us | 0.22 |
| exp 100000 | 53.4 us | 443.9 us | 0.12 |
| exp 1000000 | 532.0 us | 4.33 ms | 0.12 |
| isnan 1000000 | 78.3 us | 205.0 us | 0.38 |
| maximum 1000 | 494 ns | 590 ns | 0.84 |
| maximum 100000 | 20.0 us | 48.8 us | 0.41 |
| maximum 1000000 | 367.0 us | 683.0 us | 0.54 |
| multiply 1000 | 507 ns | 241 ns | 2.10 |
| multiply 100000 | 12.1 us | 15.7 us | 0.77 |
| multiply 1000000 | 144.2 us | 167.0 us | 0.86 |
| power 1000 | 2.4 us | 9.8 us | 0.24 |
| power 100000 | 176.6 us | 967.9 us | 0.18 |
| power 1000000 | 1.82 ms | 7.03 ms | 0.26 |
| sin 1000 | 7.7 us | 7.3 us | 1.06 |
| sin 100000 | 718.3 us | 734.3 us | 0.98 |
| sin 1000000 | 7.31 ms | 7.21 ms | 1.01 |
| sqrt 1000 | 1.1 us | 829 ns | 1.38 |
| sqrt 100000 | 73.7 us | 78.5 us | 0.94 |
| sqrt 1000000 | 748.1 us | 780.7 us | 0.96 |

## fft

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| fft 1000 (not a power of two) | 9.4 us | 82.8 us | 0.11 |
| fft 1024 | 8.8 us | 9.7 us | 0.91 |
| fft 1048576 | 25.16 ms | 41.74 ms | 0.60 |
| fft 65536 | 495.9 us | 785.1 us | 0.63 |
| fft2 256x256 | 564.7 us | 1.16 ms | 0.49 |
| rfft 1048576 | 7.82 ms | 20.66 ms | 0.38 |

## linalg

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| cholesky 256 | 1.58 ms | 999.4 us | 1.59 |
| det 256 | 1.79 ms | 1.26 ms | 1.42 |
| dot vectors 1000000 | 385.9 us | 278.0 us | 1.39 |
| eig 128 | 3.52 ms | 2.81 ms | 1.25 |
| eigh 256 | 11.52 ms | 6.09 ms | 1.89 |
| einsum ij,jk->ik 128 | 383.1 us | 275.2 us | 1.39 |
| einsum trace ii 1000 | 1.9 us | 133.2 us | 0.01 |
| inv 128 | 1.02 ms | 757.3 us | 1.35 |
| inv 256 | 7.50 ms | 5.12 ms | 1.47 |
| lstsq 200x50 | 353.3 us | 327.2 us | 1.08 |
| matmul 256 | 6.32 ms | 1.42 ms | 4.45 |
| matmul 512 | 47.54 ms | 7.43 ms | 6.40 |
| matmul 64 | 55.3 us | 45.9 us | 1.20 |
| norm 1000000 | 385.3 us | 2.59 ms | 0.15 |
| pinv 128 | 4.45 ms | 2.11 ms | 2.11 |
| qr 256 | 10.84 ms | 6.02 ms | 1.80 |
| solve 128 | 259.1 us | 234.0 us | 1.11 |
| solve 512 | 18.32 ms | 9.03 ms | 2.03 |
| svd 128 | 3.22 ms | 2.23 ms | 1.44 |

## ma

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| add 1000000 masked | 1.28 ms | 3.00 ms | 0.43 |
| divide 1000000 masked | 5.61 ms | 4.14 ms | 1.36 |
| filled 1000000 masked | 1.06 ms | 407.2 us | 2.60 |
| mean 1000000 masked | 1.32 ms | 788.7 us | 1.68 |
| sqrt 1000000 masked | 3.86 ms | 5.19 ms | 0.74 |
| sum 1000000 masked | 1.11 ms | 520.8 us | 2.13 |

## manipulation

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| boolean mask 1000000 | 1.00 ms | 1.95 ms | 0.51 |
| concatenate 2x1000000 | 798.3 us | 392.8 us | 2.03 |
| flip 1000000 | 235.7 us | 155.2 us | 1.52 |
| repeat 100000 x 5 | 150.4 us | 885.8 us | 0.17 |
| reshape copy 1000x1000 -> 500x2000 | 932.9 us | 1.73 ms | 0.54 |
| roll 1000000 | 152.1 us | 703.3 us | 0.22 |
| stack 2x1000000 | 661.8 us | 345.7 us | 1.91 |
| take 100000 of 1000000 | 84.3 us | 996.2 us | 0.08 |
| tile 1000 x 100 | 8.8 us | 6.0 us | 1.46 |
| transpose copy 1000x1000 | 689.3 us | 1.29 ms | 0.54 |
| where 1000000 | 637.0 us | 2.57 ms | 0.25 |

## nanfuncs

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| nanmax 1000000 | 70.4 us | 931.3 us | 0.08 |
| nanmean 1000000 | 1.45 ms | 1.08 ms | 1.34 |
| nansum 1000000 | 1.21 ms | 492.9 us | 2.46 |

## polynomial

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| polyfit deg 5, 10000 | 872.8 us | 1.77 ms | 0.49 |
| polyval deg 5, 1000000 | 7.86 ms | 1.15 ms | 6.85 |

## random

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| RandomState rand 1000000 | 4.96 ms | 3.90 ms | 1.27 |
| RandomState randn 1000000 | 14.09 ms | 12.86 ms | 1.10 |
| default_rng integers 1000000 | 2.80 ms | 3.19 ms | 0.88 |
| default_rng permutation 100000 | 1.04 ms | 793.4 us | 1.31 |
| default_rng random 1000000 | 2.87 ms | 1.09 ms | 2.64 |
| default_rng standard_normal 1000000 | 9.65 ms | 7.03 ms | 1.37 |

## reductions

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| any 100000 | 11.0 us | 52.1 us | 0.21 |
| any 1000000 | 97.1 us | 493.1 us | 0.20 |
| argmax 100000 | 10.2 us | 25.0 us | 0.41 |
| argmax 1000000 | 97.9 us | 245.4 us | 0.40 |
| cumsum 100000 | 233.1 us | 88.5 us | 2.63 |
| cumsum 1000000 | 2.34 ms | 4.09 ms | 0.57 |
| max 100000 | 6.1 us | 25.0 us | 0.24 |
| max 1000000 | 67.1 us | 244.3 us | 0.27 |
| max axis1 1000x1000 | 103.1 us | 253.8 us | 0.41 |
| mean 100000 | 16.0 us | 17.2 us | 0.93 |
| mean 1000000 | 131.4 us | 190.1 us | 0.69 |
| mean axis0 1000x1000 | 96.8 us | 290.9 us | 0.33 |
| min 100000 | 6.1 us | 25.1 us | 0.24 |
| min 1000000 | 67.1 us | 244.8 us | 0.27 |
| std 100000 | 60.2 us | 65.9 us | 0.91 |
| std 1000000 | 571.4 us | 1.52 ms | 0.38 |
| sum 100000 | 14.8 us | 7.2 us | 2.06 |
| sum 1000000 | 129.4 us | 96.9 us | 1.33 |
| sum axis0 1000x1000 | 92.6 us | 139.9 us | 0.66 |
| sum axis1 1000x1000 | 139.2 us | 95.7 us | 1.45 |
| var 100000 | 59.9 us | 53.7 us | 1.12 |
| var 1000000 | 558.7 us | 1.51 ms | 0.37 |

## sorting

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| argsort 100000 | 4.46 ms | 501.4 us | 8.90 |
| argsort 1000000 | 7.26 ms | 10.24 ms | 0.71 |
| partition 1000000 | 958.0 us | 6.11 ms | 0.16 |
| searchsorted 100000 in 1000000 | 1.42 ms | 6.15 ms | 0.23 |
| sort 100000 | 158.3 us | 297.2 us | 0.53 |
| sort 1000000 | 1.12 ms | 4.96 ms | 0.22 |
| unique 100000 ints | 1.09 ms | 1.41 ms | 0.77 |

## statistics

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| bincount 1000000 | 907.5 us | 1.64 ms | 0.55 |
| corrcoef 100x10000 | 21.18 ms | 39.69 ms | 0.53 |
| cov 100x10000 | 20.74 ms | 39.58 ms | 0.52 |
| histogram 1000000 100 bins | 7.40 ms | 10.82 ms | 0.68 |
| median 1000000 | 3.67 ms | 5.14 ms | 0.71 |
| percentile 1000000 | 4.66 ms | 4.91 ms | 0.95 |

## strings

| case | NumPy | num-rs | factor |
| --- | ---: | ---: | ---: |
| strings.add 100000 | 657.5 us | 5.19 ms | 0.13 |
| strings.find 100000 | 988.4 us | 3.24 ms | 0.31 |
| strings.upper 100000 | 17.74 ms | 5.92 ms | 3.00 |
