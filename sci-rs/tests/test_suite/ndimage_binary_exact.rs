//! Binary erosion and dilation against their definition, and `label` against a union-find count of the components.

use num_rs::ndarray::NdArray;
use sci_rs::ndimage::{binary_dilation, binary_erosion, label};

fn neighbours(shape: &[usize], connectivity: usize) -> Vec<Vec<isize>> {
    let nd = shape.len();
    (0..3usize.pow(nd as u32))
        .filter_map(|code| {
            let off: Vec<isize> = (0..nd)
                .map(|d| ((code / 3usize.pow(d as u32)) % 3) as isize - 1)
                .collect();
            let nonzero = off.iter().filter(|v| **v != 0).count();
            (nonzero > 0 && nonzero <= connectivity).then_some(off)
        })
        .collect()
}

/// The flat index of the neighbour of `flat` at `off`, if inside.
fn step(flat: usize, shape: &[usize], off: &[isize]) -> Option<usize> {
    let nd = shape.len();
    let mut at = 0;
    let mut stride = 1;
    for d in (0..nd).rev() {
        let pos = ((flat / stride) % shape[d]) as isize + off[d];
        if pos < 0 || pos >= shape[d] as isize {
            return None;
        }
        at += pos as usize * stride;
        stride *= shape[d];
    }
    Some(at)
}

fn random_mask(len: usize, salt: u64, density: u64) -> Vec<f64> {
    let mut state = salt;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            f64::from(u8::from((state >> 33) % 100 < density))
        })
        .collect()
}

#[test]
fn erosion_and_dilation_equal_the_definition() {
    for shape in [
        vec![17usize],
        vec![6, 9],
        vec![1, 7],
        vec![7, 1],
        vec![4, 5, 6],
        vec![2, 3, 2, 4],
    ] {
        let len: usize = shape.iter().product();
        for density in [30u64, 70, 95] {
            let data = random_mask(len, 17 + density, density);
            let a = NdArray::from_vec(data.clone(), &shape).expect("shape");
            for connectivity in 1..=shape.len() {
                let offs = neighbours(&shape, connectivity);
                let eroded = binary_erosion(&a, connectivity).expect("erosion").to_vec();
                let dilated = binary_dilation(&a, connectivity)
                    .expect("dilation")
                    .to_vec();
                for flat in 0..len {
                    let mut all = data[flat] != 0.0;
                    let mut any = data[flat] != 0.0;
                    for off in &offs {
                        match step(flat, &shape, off) {
                            Some(j) => {
                                all &= data[j] != 0.0;
                                any |= data[j] != 0.0;
                            }
                            None => all = false,
                        }
                    }
                    assert_eq!(
                        eroded[flat],
                        f64::from(u8::from(all)),
                        "erosion {shape:?} c={connectivity} at {flat}"
                    );
                    assert_eq!(
                        dilated[flat],
                        f64::from(u8::from(any)),
                        "dilation {shape:?} c={connectivity} at {flat}"
                    );
                }
            }
        }
    }
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

#[test]
fn label_numbers_the_components_in_scan_order() {
    for shape in [vec![30usize], vec![12, 15], vec![5, 6, 7]] {
        let len: usize = shape.iter().product();
        for density in [20u64, 50, 80] {
            let data = random_mask(len, 5 + density, density);
            let a = NdArray::from_vec(data.clone(), &shape).expect("shape");
            for connectivity in 1..=shape.len() {
                let offs = neighbours(&shape, connectivity);
                let (labels, count) = label(&a, connectivity).expect("label");
                let labels = labels.to_vec();
                let mut parent: Vec<usize> = (0..len).collect();
                for flat in 0..len {
                    if data[flat] == 0.0 {
                        continue;
                    }
                    for off in &offs {
                        if let Some(j) = step(flat, &shape, off)
                            && data[j] != 0.0
                        {
                            let (x, y) = (find(&mut parent, flat), find(&mut parent, j));
                            parent[x.max(y)] = x.min(y);
                        }
                    }
                }
                // the roots in scan order are the first elements of the components: they are numbered 1, 2, ...
                let mut number = vec![0usize; len];
                let mut expected = 0;
                for flat in 0..len {
                    if data[flat] != 0.0 {
                        let r = find(&mut parent, flat);
                        if number[r] == 0 {
                            expected += 1;
                            number[r] = expected;
                        }
                        assert_eq!(
                            labels[flat], number[r] as f64,
                            "{shape:?} c={connectivity} at {flat}"
                        );
                    } else {
                        assert_eq!(labels[flat], 0.0);
                    }
                }
                assert_eq!(count, expected);
            }
        }
    }
}

#[test]
fn label_statistics_equal_the_per_label_sums() {
    use sci_rs::ndimage::{mean_labels, sum_labels};
    let (h, w) = (23usize, 31usize);
    let mut state = 3u64;
    let mut next = move |m: u64| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) % m
    };
    let values: Vec<f64> = (0..h * w).map(|_| next(1000) as f64 / 37.0 - 8.0).collect();
    // labels 0..=6, a fractional one, and an index with a repeat, a gap and a label that does not occur
    let labels: Vec<f64> = (0..h * w)
        .map(|i| if i % 97 == 5 { 2.5 } else { next(7) as f64 })
        .collect();
    let a = NdArray::from_vec(values.clone(), &[h, w]).expect("shape");
    let l = NdArray::from_vec(labels.clone(), &[h, w]).expect("shape");
    for index in [
        vec![1usize, 2, 3, 4, 5, 6],
        vec![3, 3, 1, 9, 0],
        vec![5],
        vec![],
        vec![1_000_000, 2],
    ] {
        let sums = sum_labels(&a, &l, &index).expect("sum");
        let means = mean_labels(&a, &l, &index).expect("mean");
        for (slot, &i) in index.iter().enumerate() {
            let group: Vec<f64> = values
                .iter()
                .zip(&labels)
                .filter(|(_, lv)| **lv == i as f64)
                .map(|(v, _)| *v)
                .collect();
            let want: f64 = group.iter().sum();
            assert_eq!(sums[slot].to_bits(), want.to_bits(), "sum of label {i}");
            let want_mean = want / group.len() as f64;
            assert!(
                means[slot].to_bits() == want_mean.to_bits()
                    || (means[slot].is_nan() && want_mean.is_nan()),
                "mean of label {i}"
            );
        }
    }
}
