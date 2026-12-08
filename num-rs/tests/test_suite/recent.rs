//! Tests of recent behaviour changes: `isin` (sorted tests, a flag table, binary search), the `where=`/`initial=`/`keepdims`
//! reductions, the direct `einsum` kernels with `inner`/`vdot`, `cbrt`, and `into_data` with a view alive.
#![allow(clippy::all)]

use num_core::Complex;
use num_rs::prelude::*;

use super::properties::Rng;

fn v<T: Clone>(a: &NdArray<T>) -> Vec<T> {
    a.to_vec()
}

fn fv(items: &[f64]) -> NdArray<f64> {
    NdArray::from_values(items.to_vec())
}

fn iv(items: &[i64]) -> NdArray<i64> {
    NdArray::from_values(items.to_vec())
}

fn name<T>(r: Result<T>) -> &'static str {
    match r {
        Ok(_) => "ok",
        Err(e) => e.kind().name(),
    }
}

// ----------------------------------------------------------------------------------------------------------------
// isin

fn naive<T: PartialEq + Copy>(el: &[T], tests: &[T], invert: bool) -> Vec<bool> {
    el.iter().map(|x| tests.contains(x) != invert).collect()
}

#[test]
fn isin_matches_the_naive_search_on_random_ints() {
    let mut rng = Rng::new(21);
    for case in 0..500 {
        let n = rng.below(60);
        let m = rng.below(40);
        let span = [3, 50, 5000, 1 << 30][rng.below(4)];
        let el = rng.ints(n, -span, span);
        let tests = rng.ints(m, -span, span);
        for invert in [false, true] {
            let got = isin(&iv(&el), &iv(&tests), invert).unwrap();
            assert_eq!(
                v(&got),
                naive(&el, &tests, invert),
                "case {case} invert {invert}"
            );
        }
    }
}

#[test]
fn isin_matches_the_naive_search_on_floats_with_special_values() {
    let pool = [
        0.0,
        -0.0,
        1.0,
        -1.0,
        0.5,
        2.5,
        1e300,
        -1e300,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        5e-324,
        9007199254740992.0,
        9007199254740994.0,
        -3.0,
        4.0,
    ];
    let mut rng = Rng::new(22);
    for case in 0..500 {
        let el: Vec<f64> = (0..rng.below(30))
            .map(|_| pool[rng.below(pool.len())])
            .collect();
        let tests: Vec<f64> = (0..rng.below(12))
            .map(|_| pool[rng.below(pool.len())])
            .collect();
        for invert in [false, true] {
            let got = isin(&fv(&el), &fv(&tests), invert).unwrap();
            assert_eq!(
                v(&got),
                naive(&el, &tests, invert),
                "case {case} {el:?} in {tests:?} invert {invert}"
            );
        }
    }
}

#[test]
fn isin_nan_is_in_nothing_and_signed_zeros_are_equal() {
    let nan = f64::NAN;
    assert_eq!(
        v(&isin(&fv(&[nan]), &fv(&[nan, 1.0]), false).unwrap()),
        [false]
    );
    assert_eq!(
        v(&isin(&fv(&[nan]), &fv(&[nan, 1.0]), true).unwrap()),
        [true]
    );
    assert_eq!(
        v(&isin(&fv(&[0.0, -0.0]), &fv(&[-0.0]), false).unwrap()),
        [true, true]
    );
    assert_eq!(
        v(&isin(&fv(&[0.0, -0.0]), &fv(&[0.0]), false).unwrap()),
        [true, true]
    );
    let inf = f64::INFINITY;
    assert_eq!(
        v(&isin(&fv(&[inf, -inf, 1.0]), &fv(&[inf]), false).unwrap()),
        [true, false, false]
    );
}

#[test]
fn isin_empty_inputs_and_shapes() {
    let empty_i: NdArray<i64> = NdArray::from_values(vec![]);
    assert_eq!(isin(&empty_i, &iv(&[1, 2]), false).unwrap().shape(), [0]);
    assert_eq!(
        v(&isin(&iv(&[1, 2]), &empty_i, false).unwrap()),
        [false, false]
    );
    assert_eq!(
        v(&isin(&iv(&[1, 2]), &empty_i, true).unwrap()),
        [true, true]
    );
    let both = isin(&empty_i, &empty_i, true).unwrap();
    assert!(both.to_vec().is_empty());
    // the shape of `element` is kept, whatever the shape of the tests
    let m = iv(&[1, 2, 3, 4, 5, 6]).reshape(&[2, 3]).unwrap();
    let t = iv(&[2, 4, 6, 8]).reshape(&[2, 2]).unwrap();
    let got = isin(&m, &t, false).unwrap();
    assert_eq!(got.shape(), [2, 3]);
    assert_eq!(v(&got), [false, true, false, true, false, true]);
    // a non-contiguous element array is read in its own order
    let cols = m.t();
    assert_eq!(
        v(&isin(&cols, &t, false).unwrap()),
        [false, true, true, false, false, true]
    );
}

#[test]
fn isin_duplicates_in_the_tests_change_nothing() {
    let el = iv(&[1, 2, 3, 4, 5]);
    let a = isin(&el, &iv(&[2, 2, 2, 4, 4]), false).unwrap();
    let b = isin(&el, &iv(&[4, 2]), false).unwrap();
    assert_eq!(v(&a), v(&b));
    assert_eq!(v(&a), [false, true, false, true, false]);
}

#[test]
fn isin_large_ranges_use_the_search_not_the_table() {
    // a span too wide for the flag table
    let tests = iv(&[-(1 << 50), 0, 7, 1 << 50, 1 << 60]);
    let el = iv(&[-(1 << 50), 1, 7, (1 << 50) + 1, 1 << 60, (1 << 60) + 1, -5]);
    assert_eq!(
        v(&isin(&el, &tests, false).unwrap()),
        [true, false, true, false, true, false, false]
    );
    // elements beyond what a flag table could hold and tests inside it
    let small = iv(&[1, 2, 3]);
    assert_eq!(
        v(&isin(&iv(&[2, i64::MAX, i64::MIN, 4]), &small, false).unwrap()),
        [true, false, false, false]
    );
}

#[test]
fn isin_i64_extremes_are_exact() {
    let (lo, hi) = (i64::MIN, i64::MAX);
    let tests = iv(&[lo, hi, 0]);
    let el = iv(&[lo, hi, lo + 1, hi - 1, 0, 1]);
    assert_eq!(
        v(&isin(&el, &tests, false).unwrap()),
        [true, true, false, false, true, false]
    );
    assert_eq!(
        v(&isin(&el, &tests, true).unwrap()),
        [false, false, true, true, false, true]
    );
    // 2^53 and its neighbour are different integers although they are the same f64
    let big = iv(&[(1 << 53) + 1]);
    assert_eq!(
        v(&isin(&iv(&[1 << 53, (1 << 53) + 1]), &big, false).unwrap()),
        [false, true]
    );
    assert_eq!(
        v(&isin(&iv(&[(1 << 53) - 1, 1 << 53]), &iv(&[1 << 53]), false).unwrap()),
        [false, true]
    );
}

#[test]
fn isin_mixed_int_and_float() {
    let el = iv(&[1, 2, 3, 4]);
    let tests = fv(&[2.0, 4.0, 4.5, f64::NAN]);
    assert_eq!(
        v(&isin(&el, &tests, false).unwrap()),
        [false, true, false, true]
    );
    let el = fv(&[1.0, 2.5, 3.0]);
    assert_eq!(
        v(&isin(&el, &iv(&[1, 3]), false).unwrap()),
        [true, false, true]
    );
}

#[test]
fn isin_u8_and_f32() {
    let el: NdArray<u8> = NdArray::from_values(vec![0, 1, 255, 7]);
    let tests: NdArray<u8> = NdArray::from_values(vec![255, 7]);
    assert_eq!(
        v(&isin(&el, &tests, false).unwrap()),
        [false, false, true, true]
    );
    let el: NdArray<f32> = NdArray::from_values(vec![0.5, f32::NAN, -0.0, 3.0]);
    let tests: NdArray<f32> = NdArray::from_values(vec![0.0, 0.5, f32::NAN]);
    assert_eq!(
        v(&isin(&el, &tests, false).unwrap()),
        [true, false, true, false]
    );
}

// ----------------------------------------------------------------------------------------------------------------
// the where= / initial= / keepdims reductions

fn fa() -> NdArray<f64> {
    fv(&[1.5, -2.0, 4.0, 0.5, 3.0, -1.0])
        .reshape(&[2, 3])
        .unwrap()
}

fn ia() -> NdArray<i64> {
    iv(&[0, 1, 2, 3, 4, 5]).reshape(&[2, 3]).unwrap()
}

fn mask(items: &[bool], shape: &[isize]) -> NdArray<bool> {
    NdArray::from_values(items.to_vec()).reshape(shape).unwrap()
}

#[test]
fn where_sum_and_prod_with_empty_and_all_false_masks() {
    let none = mask(&[false; 6], &[2, 3]);
    // all false: the identity, or `initial`, per lane
    assert_eq!(
        v(&fa().sum_with(&Reduce::new().where_(&none)).unwrap()),
        [0.0]
    );
    assert_eq!(
        v(&fa()
            .sum_with(&Reduce::new().where_(&none).initial(7.0))
            .unwrap()),
        [7.0]
    );
    assert_eq!(
        v(&fa().prod_with(&Reduce::new().where_(&none)).unwrap()),
        [1.0]
    );
    assert_eq!(
        v(&ia()
            .prod_with(&Reduce::new().axis(0).where_(&none).initial(3))
            .unwrap()),
        [3, 3, 3]
    );
    let kept = ia()
        .sum_with(&Reduce::new().axis(1).where_(&none).keepdims(true))
        .unwrap();
    assert_eq!(kept.shape(), [2, 1]);
    assert_eq!(v(&kept), [0, 0]);
    // an empty array (and a mask of its shape)
    let empty: NdArray<f64> = NdArray::from_vec(vec![], &[0]).unwrap();
    let em = mask(&[], &[0]);
    assert_eq!(
        v(&empty.sum_with(&Reduce::new().where_(&em)).unwrap()),
        [0.0]
    );
    assert_eq!(
        v(&empty
            .sum_with(&Reduce::new().where_(&em).initial(2.5))
            .unwrap()),
        [2.5]
    );
    assert_eq!(
        v(&empty.prod_with(&Reduce::new().initial(4.0)).unwrap()),
        [4.0]
    );
    let wide: NdArray<f64> = NdArray::from_vec(vec![], &[2, 0]).unwrap();
    let r = wide
        .sum_with(&Reduce::new().axis(1).keepdims(true))
        .unwrap();
    assert_eq!((r.shape().to_vec(), v(&r)), (vec![2, 1], vec![0.0, 0.0]));
    // a mask that is true everywhere changes nothing
    let all = mask(&[true; 6], &[2, 3]);
    assert_eq!(
        v(&fa().sum_with(&Reduce::new().axis(0).where_(&all)).unwrap()),
        v(&fa().sum(Some(0)).unwrap())
    );
}

#[test]
fn initial_with_min_and_max() {
    let a = fa();
    assert_eq!(
        v(&a.max_with(&Reduce::new().initial(10.0)).unwrap()),
        [10.0]
    );
    assert_eq!(
        v(&a.max_with(&Reduce::new().initial(-10.0)).unwrap()),
        [4.0]
    );
    assert_eq!(v(&a.min_with(&Reduce::new().initial(0.0)).unwrap()), [-2.0]);
    assert_eq!(
        v(&a.min_with(&Reduce::new().initial(-9.0)).unwrap()),
        [-9.0]
    );
    assert_eq!(
        v(&a.min_with(&Reduce::new().axis(0).initial(0.0)).unwrap()),
        [0.0, -2.0, -1.0]
    );
    // with a mask: the selected elements and the initial
    let m = mask(&[true, false, true, true, true, false], &[2, 3]);
    assert_eq!(
        v(
            &a.max_with(&Reduce::new().axis(1).where_(&m).initial(-100.0))
                .unwrap()
        ),
        [4.0, 3.0]
    );
    assert_eq!(
        v(
            &a.min_with(&Reduce::new().axis(1).where_(&m).initial(100.0))
                .unwrap()
        ),
        [1.5, 0.5]
    );
    // nothing selected: the initial
    let none = mask(&[false; 6], &[2, 3]);
    assert_eq!(
        v(&a.max_with(&Reduce::new().where_(&none).initial(-5.0))
            .unwrap()),
        [-5.0]
    );
    assert_eq!(
        v(
            &a.min_with(&Reduce::new().axis(0).where_(&none).initial(5.0))
                .unwrap()
        ),
        [5.0, 5.0, 5.0]
    );
    // integers
    assert_eq!(
        v(&ia().max_with(&Reduce::new().axis(1).initial(3)).unwrap()),
        [3, 5]
    );
    assert_eq!(
        v(&ia().min_with(&Reduce::new().axis(1).initial(3)).unwrap()),
        [0, 3]
    );
    // a NaN still wins over the initial
    let n = fv(&[1.0, f64::NAN, 2.0]);
    assert!(v(&n.max_with(&Reduce::new().initial(0.0)).unwrap())[0].is_nan());
    assert!(v(&n.min_with(&Reduce::new().initial(0.0)).unwrap())[0].is_nan());
}

#[test]
fn reduction_kwargs_in_f32_i32_and_bool() {
    let f: NdArray<f32> = NdArray::from_values(vec![1.5, -2.0, 4.0, 0.5, 3.0, -1.0])
        .reshape(&[2, 3])
        .unwrap();
    let m = mask(&[true, false, true, true, true, false], &[2, 3]);
    assert_eq!(
        v(&f.sum_with(&Reduce::new().axis(1).where_(&m).initial(1.0))
            .unwrap()),
        [6.5, 4.5]
    );
    assert_eq!(
        v(&f.max_with(&Reduce::new().where_(&m).initial(0.0)).unwrap()),
        [4.0]
    );
    let i: NdArray<i32> = NdArray::from_values(vec![0, 1, 2, 3, 4, 5])
        .reshape(&[2, 3])
        .unwrap();
    let r = i
        .sum_with(&Reduce::new().axis(0).where_(&m).keepdims(true).initial(10))
        .unwrap();
    assert_eq!((r.shape().to_vec(), v(&r)), (vec![1, 3], vec![13, 14, 12]));
    assert_eq!(
        v(&i.prod_with(&Reduce::new().axis(1).where_(&m)).unwrap()),
        [0, 12]
    );
    // bool arrays: any / all with a mask, an empty selection being False / True
    let b = mask(&[true, false, false, true, true, true], &[2, 3]);
    assert_eq!(
        v(&b.any_with(&Reduce::new().axis(1).where_(&m)).unwrap()),
        [true, true]
    );
    assert_eq!(
        v(&b.all_with(&Reduce::new().axis(1).where_(&m)).unwrap()),
        [false, true]
    );
    let none = mask(&[false; 6], &[2, 3]);
    assert_eq!(
        v(&b.any_with(&Reduce::new().axis(0).where_(&none)).unwrap()),
        [false, false, false]
    );
    assert_eq!(
        v(&b.all_with(&Reduce::new().axis(0).where_(&none)).unwrap()),
        [true, true, true]
    );
    let kept = b.any_with(&Reduce::new().keepdims(true)).unwrap();
    assert_eq!((kept.shape().to_vec(), v(&kept)), (vec![1, 1], vec![true]));
}

#[test]
fn axis_combinations_with_where_and_keepdims() {
    let b = NdArray::from_vec((0..24_i64).collect(), &[2, 3, 4]).unwrap();
    let m = mask(&[true, false, true, true], &[4]); // broadcast over the last axis
    for (axis, shape) in [
        (0_isize, [3, 4].as_slice()),
        (1, &[2, 4]),
        (2, &[2, 3]),
        (-1, &[2, 3]),
        (-3, &[3, 4]),
    ] {
        let plain = b.sum_with(&Reduce::new().axis(axis).where_(&m)).unwrap();
        assert_eq!(plain.shape(), shape, "axis {axis}");
        let kept = b
            .sum_with(&Reduce::new().axis(axis).where_(&m).keepdims(true))
            .unwrap();
        let mut ks = vec![2, 3, 4];
        ks[(axis.rem_euclid(3)) as usize] = 1;
        assert_eq!(kept.shape(), ks.as_slice(), "axis {axis}");
        assert_eq!(v(&kept), v(&plain), "axis {axis}");
    }
    // the last axis with the mask: columns 0, 2, 3 of each row
    let r = b.sum_with(&Reduce::new().axis(2).where_(&m)).unwrap();
    assert_eq!(v(&r), [5, 17, 29, 41, 53, 65]);
    // the whole array
    assert_eq!(
        v(&b.sum_with(&Reduce::new().where_(&m)).unwrap()),
        [(0..24)
            .filter(|i| [0, 2, 3].contains(&(i % 4)))
            .sum::<i64>()]
    );
    let all = b
        .sum_with(&Reduce::new().keepdims(true).where_(&m))
        .unwrap();
    assert_eq!(all.shape(), [1, 1, 1]);
}

#[test]
fn reduction_kwargs_raise_what_numpy_raises() {
    let a = fa();
    let m = mask(&[true; 6], &[2, 3]);
    assert_eq!(name(a.sum_with(&Reduce::new().axis(2))), "AxisError");
    assert_eq!(
        name(a.sum_with(&Reduce::new().axis(-3).keepdims(true))),
        "AxisError"
    );
    assert_eq!(
        name(a.sum_with(&Reduce::new().where_(&mask(&[true; 4], &[4])))),
        "ValueError"
    );
    assert_eq!(
        name(a.sum_with(&Reduce::new().where_(&mask(&[true; 12], &[4, 3])))),
        "ValueError"
    );
    // min / max with a mask need initial; an empty lane without one has no identity
    assert_eq!(name(a.min_with(&Reduce::new().where_(&m))), "ValueError");
    assert_eq!(
        name(a.max_with(&Reduce::new().axis(0).where_(&m))),
        "ValueError"
    );
    let wide: NdArray<f64> = NdArray::from_vec(vec![], &[2, 0]).unwrap();
    assert_eq!(name(wide.max_with(&Reduce::new().axis(1))), "ValueError");
    assert_eq!(name(wide.min_with(&Reduce::new().axis(0))), "ok"); // an empty result needs no identity
    assert_eq!(
        name(wide.max_with(&Reduce::new().axis(1).initial(1.0))),
        "ok"
    );
    // any / all / mean take no initial
    assert_eq!(
        name(mask(&[true], &[1]).any_with(&Reduce::new().initial(true))),
        "TypeError"
    );
    assert_eq!(
        name(mask(&[true], &[1]).all_with(&Reduce::new().initial(true))),
        "TypeError"
    );
    assert_eq!(
        name(mean_with(&a, &Reduce::new().initial(1.0))),
        "TypeError"
    );
}

/// The `where=` reductions add the selected elements one after another from the left, as a plain loop would. NumPy adds
/// them pairwise (blocks of eight accumulators) once more than eight are selected, so the two can differ in the last
/// bit; this documents that, it is not a promise that NumPy's bits are reproduced.
#[test]
fn where_float_sums_add_sequentially_not_pairwise() {
    let n = 64;
    let mut data = vec![1.0_f64; n];
    data[0] = 1e16; // 1e16 + 1.0 rounds back to 1e16 (the spacing there is 2)
    let a = fv(&data);
    let all = NdArray::from_values(vec![true; n]);
    let sequential = data.iter().fold(0.0, |acc, &x| acc + x);
    let got = v(&a.sum_with(&Reduce::new().where_(&all)).unwrap())[0];
    assert_eq!(got.to_bits(), sequential.to_bits());
    assert_eq!(got, 1e16);
    // the pairwise sum of the same elements keeps the ones that the other eight lanes add up
    let pairwise = v(&a.sum(None).unwrap())[0];
    assert_eq!(pairwise, 1e16 + 56.0);
    assert_ne!(got, pairwise);
    // up to eight elements the two orders are the same
    let few = fv(&[1e16, 1.0, 1.0, 1.0]);
    let four = NdArray::from_values(vec![true; 4]);
    assert_eq!(
        v(&few.sum_with(&Reduce::new().where_(&four)).unwrap()),
        v(&few.sum(None).unwrap())
    );
}

// ----------------------------------------------------------------------------------------------------------------
// einsum kernels, inner, vdot

fn strided<T: Clone>(a: &NdArray<T>, axis: usize, step: isize) -> NdArray<T> {
    let idx: Vec<Idx> = (0..a.ndim())
        .map(|d| {
            if d == axis {
                Idx::slice(None, None, Some(step))
            } else {
                Idx::all()
            }
        })
        .collect();
    a.slice(&idx).unwrap()
}

fn eins<T: Copy + num_rs::promotion::Arith + num_rs::promotion::Number>(
    s: &str,
    ops: &[&NdArray<T>],
) -> Result<NdArray<T>> {
    einsum(s, ops)
}

#[test]
fn einsum_dot_outer_matvec_and_colsum_equal_their_definitions() {
    let mut rng = Rng::new(31);
    for case in 0..300 {
        let (n, m) = (rng.below(7), rng.below(7));
        let a = NdArray::from_vec(rng.ints(n, -20, 20), &[n]).unwrap();
        let b = NdArray::from_vec(rng.ints(n, -20, 20), &[n]).unwrap();
        let c = NdArray::from_vec(rng.ints(m, -20, 20), &[m]).unwrap();
        // i,i->
        let dot = eins("i,i->", &[&a, &b]).unwrap();
        assert_eq!(dot.shape(), [] as [usize; 0]);
        assert_eq!(
            v(&dot),
            [a.to_vec()
                .iter()
                .zip(b.to_vec())
                .map(|(x, y)| x * y)
                .sum::<i64>()],
            "case {case}"
        );
        // i,j->ij and j,i->ij
        let out = eins("i,j->ij", &[&a, &c]).unwrap();
        assert_eq!(out.shape(), [n, m]);
        let want: Vec<i64> = a
            .to_vec()
            .iter()
            .flat_map(|&x| c.to_vec().into_iter().map(move |y| x * y))
            .collect();
        assert_eq!(v(&out), want, "case {case}");
        let out = eins("j,i->ij", &[&c, &a]).unwrap();
        assert_eq!(out.shape(), [n, m]);
        assert_eq!(v(&out), want, "swapped, case {case}");
        let out = eins("i,j->ji", &[&a, &c]).unwrap();
        assert_eq!(out.shape(), [m, n]);
        assert_eq!(
            v(&out),
            v(&eins("i,j->ij", &[&a, &c]).unwrap().t().copy()),
            "case {case}"
        );
        // ij,j-> i and ij->j
        let mat = NdArray::from_vec(rng.ints(n * m, -20, 20), &[n, m]).unwrap();
        let mv = eins("ij,j->i", &[&mat, &c]).unwrap();
        let rows = mat.to_vec();
        let want: Vec<i64> = (0..n)
            .map(|i| (0..m).map(|j| rows[i * m + j] * c.to_vec()[j]).sum())
            .collect();
        assert_eq!(
            (mv.shape().to_vec(), v(&mv)),
            (vec![n], want),
            "case {case}"
        );
        let cs = eins("ij->j", &[&mat]).unwrap();
        let want: Vec<i64> = (0..m)
            .map(|j| (0..n).map(|i| rows[i * m + j]).sum())
            .collect();
        assert_eq!(
            (cs.shape().to_vec(), v(&cs)),
            (vec![m], want),
            "case {case}"
        );
    }
}

#[test]
fn einsum_kernels_on_transposed_and_strided_views() {
    let base = NdArray::from_vec((1..=24_i64).collect(), &[4, 6]).unwrap();
    let t = base.t(); // 6x4, not contiguous
    let s = strided(&base, 1, 2); // 4x3
    let x = strided(&iv(&(1..=12).collect::<Vec<_>>()), 0, 3); // 1, 4, 7, 10
    let y = strided(&iv(&(1..=12).collect::<Vec<_>>()), 0, -3); // 12, 9, 6, 3
    assert_eq!(v(&x), [1, 4, 7, 10]);
    assert_eq!(v(&y), [12, 9, 6, 3]);
    // each against the same operation on contiguous copies
    for (spec, ops) in [
        ("i,i->", vec![&x, &y]),
        ("ij->j", vec![&t]),
        ("ij->j", vec![&s]),
    ] {
        let views: Vec<&NdArray<i64>> = ops.clone();
        let copies: Vec<NdArray<i64>> = ops
            .iter()
            .map(|o| NdArray::from_vec(o.to_vec(), o.shape()).unwrap())
            .collect();
        let crefs: Vec<&NdArray<i64>> = copies.iter().collect();
        let (g, w) = (eins(spec, &views).unwrap(), eins(spec, &crefs).unwrap());
        assert_eq!(
            (g.shape().to_vec(), v(&g)),
            (w.shape().to_vec(), v(&w)),
            "{spec}"
        );
    }
    let r = eins("i,i->", &[&x, &y]).unwrap();
    assert_eq!(v(&r), [12 + 36 + 42 + 30]);
    let r = eins("i,j->ij", &[&x, &y]).unwrap();
    assert_eq!(v(&r)[..4], [12, 9, 6, 3]);
    let r = eins("j,i->ij", &[&x, &y]).unwrap(); // i runs over y, j over x
    assert_eq!(r.shape(), [4, 4]);
    assert_eq!(v(&r)[..4], [12, 48, 84, 120]);
    // ij,j->i: a transposed matrix and a strided vector
    let w = iv(&[1, 2, 3, 4]);
    let r = eins("ij,j->i", &[&t, &w]).unwrap();
    let rows = t.to_vec();
    let want: Vec<i64> = (0..6)
        .map(|i| (0..4).map(|j| rows[i * 4 + j] * (j as i64 + 1)).sum())
        .collect();
    assert_eq!(v(&r), want);
    let r = eins("ij,j->i", &[&s, &strided(&iv(&[5, 0, 6, 0, 7, 0]), 0, 2)]).unwrap();
    let rows = s.to_vec();
    let want: Vec<i64> = (0..4)
        .map(|i| rows[i * 3] * 5 + rows[i * 3 + 1] * 6 + rows[i * 3 + 2] * 7)
        .collect();
    assert_eq!(v(&r), want);
}

#[test]
fn einsum_kernels_with_size_one_and_empty_operands() {
    let one = iv(&[3]);
    let three = iv(&[1, 2, 3]);
    // size one: a plain product
    assert_eq!(v(&eins("i,i->", &[&one, &one]).unwrap()), [9]);
    assert_eq!(v(&eins("i,j->ij", &[&one, &three]).unwrap()), [3, 6, 9]);
    assert_eq!(eins("j,i->ij", &[&one, &three]).unwrap().shape(), [3, 1]);
    // NumPy broadcasts a length-one `i` against a longer one
    assert_eq!(v(&eins("i,i->", &[&one, &three]).unwrap()), [18]);
    assert_eq!(v(&eins("i,i->", &[&three, &one]).unwrap()), [18]);
    let m11 = iv(&[5]).reshape(&[1, 1]).unwrap();
    assert_eq!(v(&eins("ij,j->i", &[&m11, &one]).unwrap()), [15]);
    assert_eq!(v(&eins("ij->j", &[&m11]).unwrap()), [5]);
    // empty
    let e: NdArray<i64> = NdArray::from_vec(vec![], &[0]).unwrap();
    assert_eq!(v(&eins("i,i->", &[&e, &e]).unwrap()), [0]);
    let r = eins("i,j->ij", &[&e, &three]).unwrap();
    assert_eq!(r.shape(), [0, 3]);
    let r = eins("i,j->ij", &[&three, &e]).unwrap();
    assert_eq!(r.shape(), [3, 0]);
    let r = eins("j,i->ij", &[&e, &three]).unwrap();
    assert_eq!(r.shape(), [3, 0]);
    let zero_cols: NdArray<i64> = NdArray::from_vec(vec![], &[2, 0]).unwrap();
    assert_eq!(v(&eins("ij,j->i", &[&zero_cols, &e]).unwrap()), [0, 0]);
    assert_eq!(eins("ij->j", &[&zero_cols]).unwrap().shape(), [0]);
    let zero_rows: NdArray<i64> = NdArray::from_vec(vec![], &[0, 3]).unwrap();
    assert_eq!(v(&eins("ij->j", &[&zero_rows]).unwrap()), [0, 0, 0]);
    let r = eins("ij,j->i", &[&zero_rows, &three]).unwrap();
    assert_eq!(r.shape(), [0]);
}

#[test]
fn einsum_kernels_reject_mismatched_lengths() {
    let (a, b) = (iv(&[1, 2, 3]), iv(&[1, 2, 3, 4]));
    assert_eq!(name(eins("i,i->", &[&a, &b])), "ValueError");
    let m = NdArray::from_vec((0..6_i64).collect(), &[2, 3]).unwrap();
    assert_eq!(name(eins("ij,j->i", &[&m, &b])), "ValueError");
    assert_eq!(name(eins("ij,j->i", &[&m.t(), &a])), "ValueError");
    // operand count and dimension count must fit the subscripts
    assert_eq!(name(eins("i,i->", &[&a])), "ValueError");
    assert_eq!(name(eins("ij->j", &[&a])), "ValueError");
    assert_eq!(name(inner(&a, &b)), "ValueError");
    assert_eq!(name(vdot(&a, &b)), "ValueError");
    assert_eq!(name(inner(&m, &b)), "ValueError");
}

#[test]
fn einsum_kernels_for_floats_and_complex() {
    let x = fv(&[0.5, -1.5, 2.0, 4.0]);
    let y = fv(&[2.0, 2.0, -0.5, 0.25]);
    assert_eq!(
        v(&eins("i,i->", &[&x, &y]).unwrap()),
        [1.0 - 3.0 - 1.0 + 1.0]
    );
    let r = eins("i,j->ij", &[&x, &y]).unwrap();
    assert_eq!(v(&r)[4..8], [-3.0, -3.0, 0.75, -0.375]);
    let f32s: NdArray<f32> = NdArray::from_values(vec![1.0, 2.0, 3.0]);
    assert_eq!(v(&eins("i,i->", &[&f32s, &f32s]).unwrap()), [14.0]);
    let c = |re, im| Complex::new(re, im);
    let a = NdArray::from_values(vec![c(1.0, 2.0), c(0.0, -1.0), c(3.0, 0.5)]);
    let b = NdArray::from_values(vec![c(2.0, 0.0), c(1.0, 1.0), c(-1.0, 4.0)]);
    // no conjugation in einsum
    let want = c(1.0, 2.0) * c(2.0, 0.0) + c(0.0, -1.0) * c(1.0, 1.0) + c(3.0, 0.5) * c(-1.0, 4.0);
    assert_eq!(v(&eins("i,i->", &[&a, &b]).unwrap()), [want]);
    let r = eins("i,j->ij", &[&a, &b]).unwrap();
    assert_eq!(v(&r)[1], c(1.0, 2.0) * c(1.0, 1.0));
    let mat = NdArray::from_vec(
        vec![
            c(1.0, 1.0),
            c(2.0, 0.0),
            c(0.0, 3.0),
            c(1.0, -1.0),
            c(0.5, 0.5),
            c(2.0, 2.0),
        ],
        &[2, 3],
    )
    .unwrap();
    let r = eins("ij,j->i", &[&mat, &b]).unwrap();
    let rows = mat.to_vec();
    let bs = b.to_vec();
    assert_eq!(
        v(&r)[1],
        rows[3] * bs[0] + rows[4] * bs[1] + rows[5] * bs[2]
    );
    assert_eq!(v(&eins("ij->j", &[&mat]).unwrap())[2], rows[2] + rows[5]);
}

fn dot_def<T: Copy + std::ops::Mul<Output = T> + std::iter::Sum<T>>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

#[test]
fn inner_and_vdot_vector_paths_on_views() {
    let mut rng = Rng::new(32);
    for case in 0..300 {
        let n = rng.below(40);
        let (da, db) = (rng.ints(2 * n + 1, -30, 30), rng.ints(n, -30, 30));
        let big = iv(&da);
        let (a_strided, a_flat) = (
            strided(
                &big.slice(&[Idx::range(0, (2 * n) as isize)]).unwrap(),
                0,
                2,
            ),
            None::<i64>,
        );
        let _ = a_flat;
        let b = iv(&db);
        let a_vals = a_strided.to_vec();
        assert_eq!(a_vals.len(), n);
        let want = dot_def(&a_vals, &db);
        assert_eq!(
            v(&inner(&a_strided, &b).unwrap()),
            [want],
            "inner strided, case {case}"
        );
        assert_eq!(
            v(&inner(&b, &a_strided).unwrap()),
            [want],
            "inner swapped, case {case}"
        );
        assert_eq!(
            v(&vdot(&a_strided, &b).unwrap()),
            [want],
            "vdot strided, case {case}"
        );
        // reversed views and the transpose of a column
        let rev = strided(&b, 0, -1);
        let want_rev = dot_def(&a_vals, &rev.to_vec());
        assert_eq!(
            v(&inner(&a_strided, &rev).unwrap()),
            [want_rev],
            "case {case}"
        );
        assert_eq!(
            v(&vdot(&rev, &a_strided).unwrap()),
            [want_rev],
            "case {case}"
        );
        let col = NdArray::from_vec(db.clone(), &[n, 1]).unwrap();
        let flat = col.t().reshape(&[-1]).unwrap();
        assert_eq!(
            v(&vdot(&col.t(), &a_strided).unwrap()),
            [want],
            "case {case}"
        );
        assert_eq!(v(&inner(&flat, &a_strided).unwrap()), [want], "case {case}");
    }
}

#[test]
fn inner_and_vdot_scalar_results_and_edge_cases() {
    let e: NdArray<i64> = NdArray::from_vec(vec![], &[0]).unwrap();
    for r in [inner(&e, &e).unwrap(), vdot(&e, &e).unwrap()] {
        assert_eq!((r.shape().to_vec(), v(&r)), (vec![], vec![0]));
    }
    let one = iv(&[4]);
    assert_eq!(v(&inner(&one, &iv(&[5])).unwrap()), [20]);
    assert_eq!(v(&vdot(&one, &iv(&[5])).unwrap()), [20]);
    // mixed types go through the common type
    let r = inner(&iv(&[1, 2, 3]), &fv(&[0.5, 0.5, 0.5])).unwrap();
    assert_eq!(v(&r), [3.0]);
    let r = vdot(&fv(&[0.5, 0.5, 0.5]), &iv(&[1, 2, 3])).unwrap();
    assert_eq!(v(&r), [3.0]);
    // vdot flattens: a matrix against a vector of the same size
    let m = NdArray::from_vec((1..=6_i64).collect(), &[2, 3]).unwrap();
    assert_eq!(v(&vdot(&m, &iv(&[1, 1, 1, 1, 1, 1])).unwrap()), [21]);
    assert_eq!(v(&vdot(&m.t(), &iv(&[1, 0, 0, 0, 0, 1])).unwrap()), [1 + 6]);
    // inner of a matrix and a vector: one dot product per row
    assert_eq!(v(&inner(&m, &iv(&[1, 0, 1])).unwrap()), [4, 10]);
    // floats against the definition
    let x = fv(&[1.5, 2.5, -0.5, 4.0, 8.0]);
    let xs = strided(&x, 0, 2);
    assert_eq!(v(&inner(&xs, &xs).unwrap()), [1.5 * 1.5 + 0.25 + 64.0]);
    assert_eq!(v(&vdot(&xs, &xs).unwrap()), [1.5 * 1.5 + 0.25 + 64.0]);
}

#[test]
fn inner_and_vdot_complex() {
    let c = |re, im| Complex::new(re, im);
    let a = NdArray::from_values(vec![c(1.0, 2.0), c(3.0, -1.0)]);
    let b = NdArray::from_values(vec![c(0.5, 0.5), c(2.0, 1.0)]);
    let inn = c(1.0, 2.0) * c(0.5, 0.5) + c(3.0, -1.0) * c(2.0, 1.0);
    assert_eq!(v(&inner(&a, &b).unwrap()), [inn]);
    // vdot conjugates its first argument, as NumPy does; inner and dot do not
    let conj = c(1.0, -2.0) * c(0.5, 0.5) + c(3.0, 1.0) * c(2.0, 1.0);
    assert_eq!(v(&vdot(&a, &b).unwrap()), [conj]);
    assert_ne!(conj, inn);
    assert_eq!(v(&dot(&a, &b).unwrap()), [inn]);
    // vecdot conjugates the first argument too
    assert_eq!(v(&vecdot(&a, &b, -1).unwrap()), [conj]);
}

#[test]
fn vdot_complex_matches_the_definition_on_random_inputs() {
    // a small LCG: deterministic inputs without a dependency
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) as f64) / f64::from(1_u32 << 30) - 1.0
    };
    for n in [0_usize, 1, 2, 7, 8, 9, 17, 64, 101] {
        let a: Vec<Complex<f64>> = (0..n).map(|_| Complex::new(next(), next())).collect();
        let b: Vec<Complex<f64>> = (0..n).map(|_| Complex::new(next(), next())).collect();
        let (x, y) = (
            NdArray::from_values(a.clone()),
            NdArray::from_values(b.clone()),
        );
        let want = a
            .iter()
            .zip(&b)
            .fold(Complex::new(0.0, 0.0), |acc, (p, q)| acc + p.conj() * *q);
        let got = v(&vdot(&x, &y).unwrap())[0];
        assert!(
            (got.re - want.re).abs() <= 1e-12 && (got.im - want.im).abs() <= 1e-12,
            "n={n}: {got:?} vs {want:?}"
        );
        let got = v(&vecdot(&x, &y, -1).unwrap())[0];
        assert!(
            (got.re - want.re).abs() <= 1e-12 && (got.im - want.im).abs() <= 1e-12,
            "vecdot n={n}"
        );
        // vdot(b, a) is the conjugate of vdot(a, b)
        let back = v(&vdot(&y, &x).unwrap())[0];
        assert!(
            (back.re - want.re).abs() <= 1e-12 && (back.im + want.im).abs() <= 1e-12,
            "swap n={n}"
        );
    }
}

#[test]
fn vdot_complex_nan_inf_like_the_sum_of_conjugate_products() {
    let c = |re, im| Complex::new(re, im);
    let a = NdArray::from_values(vec![c(f64::NAN, 1.0), c(1.0, f64::INFINITY), c(2.0, 3.0)]);
    let b = NdArray::from_values(vec![c(2.0, 1.0), c(1.0, -1.0), c(f64::INFINITY, 0.0)]);
    let (av, bv) = (a.to_vec(), b.to_vec());
    let want = (0..3).fold(c(0.0, 0.0), |acc, i| acc + av[i].conj() * bv[i]);
    let got = v(&vdot(&a, &b).unwrap())[0];
    let same = |x: f64, y: f64| (x.is_nan() && y.is_nan()) || x == y;
    assert!(
        same(got.re, want.re) && same(got.im, want.im),
        "{got:?} vs {want:?}"
    );
}

#[test]
fn vdot_real_integer_and_mixed_are_unchanged() {
    let i = NdArray::from_values(vec![1_i64, 2, 3]);
    let j = NdArray::from_values(vec![4_i64, 5, 6]);
    assert_eq!(v(&vdot(&i, &j).unwrap()), [32]);
    let f = NdArray::from_values(vec![1.5_f64, 2.5]);
    let k = NdArray::from_values(vec![2_i64, 4]);
    assert_eq!(v(&vdot(&f, &k).unwrap()), [13.0]);
}

#[test]
fn ndarray_resize_pads_with_zeros_and_free_resize_repeats() {
    let a = NdArray::from_values(vec![1_i64, 2, 3]);
    assert_eq!(a.resize(&[5]).unwrap().to_vec(), [1, 2, 3, 0, 0]);
    assert_eq!(a.resize(&[2]).unwrap().to_vec(), [1, 2]);
    assert_eq!(a.resize(&[2, 2]).unwrap().shape(), [2, 2]);
    assert_eq!(a.resize(&[0]).unwrap().size(), 0);
    let e = NdArray::<i64>::from_values(vec![]);
    assert_eq!(e.resize(&[2]).unwrap().to_vec(), [0, 0]);
    assert_eq!(num_rs::resize(&a, &[5]).unwrap().to_vec(), [1, 2, 3, 1, 2]);
}

// ----------------------------------------------------------------------------------------------------------------
// cbrt

fn ulps(a: f64, b: f64) -> u64 {
    let key = |x: f64| {
        let bits = x.to_bits() as i64;
        if bits < 0 {
            i64::MIN.wrapping_sub(bits)
        } else {
            bits
        }
    };
    (key(a) as i128 - key(b) as i128).unsigned_abs() as u64
}

fn cb(x: f64) -> f64 {
    v(&cbrt(&fv(&[x])))[0]
}

#[test]
fn cbrt_special_values() {
    assert!(cb(f64::NAN).is_nan());
    assert_eq!(cb(f64::INFINITY), f64::INFINITY);
    assert_eq!(cb(f64::NEG_INFINITY), f64::NEG_INFINITY);
    assert_eq!(cb(0.0).to_bits(), 0.0_f64.to_bits());
    assert_eq!(cb(-0.0).to_bits(), (-0.0_f64).to_bits());
    for (x, want) in [
        (1.0, 1.0),
        (8.0, 2.0),
        (27.0, 3.0),
        (-8.0, -2.0),
        (-27.0, -3.0),
        (1000.0, 10.0),
        (0.125, 0.5),
        (-0.125, -0.5),
        (1e-300 * 1e-300 * 1e300 * 0.0 + 64.0, 4.0),
    ] {
        assert_eq!(cb(x), want, "cbrt({x})");
    }
}

#[test]
fn cbrt_subnormal_and_huge_values() {
    for x in [
        5e-324,
        1e-320,
        2.2250738585072009e-308,
        2.2250738585072014e-308,
        1e-310,
        3e-315,
    ] {
        assert!(
            ulps(cb(x), x.cbrt()) <= 1,
            "cbrt({x:e}) = {:e}, libm {:e}",
            cb(x),
            x.cbrt()
        );
        assert!(cb(x) > 0.0);
        assert_eq!(cb(-x), -cb(x));
    }
    for x in [f64::MAX, 1e308, 1e300, 1.7e308, 1e200, f64::MAX / 2.0] {
        assert!(cb(x).is_finite());
        assert!(ulps(cb(x), x.cbrt()) <= 1, "cbrt({x:e})");
        assert_eq!(cb(-x), -cb(x));
    }
    assert!((cb(f64::MAX) - 5.643803094122362e102).abs() < 1e90);
    // the result cubed is the argument, to a few ulps
    for x in [5e-324, 1e-310, 1e-100, 1e100, 1e300] {
        let r = cb(x);
        assert!(ulps(r * r * r, x) <= 8 || x < 1e-300, "{x:e}");
    }
}

#[test]
fn cbrt_is_within_one_ulp_of_libm_and_odd() {
    let mut rng = Rng::new(41);
    for i in 0..200_000 {
        // random bit patterns reach every exponent, subnormals included
        let x = f64::from_bits(rng.next_u64());
        if !x.is_finite() {
            continue;
        }
        let (g, w) = (cb(x), x.cbrt());
        assert!(ulps(g, w) <= 1, "case {i}: cbrt({x:e}) = {g:e}, libm {w:e}");
        assert_eq!(cb(-x).to_bits(), (-g).to_bits(), "odd symmetry at {x:e}");
    }
    // a dense sweep of ordinary magnitudes
    let mut x = 1e-12;
    while x < 1e12 {
        assert!(ulps(cb(x), x.cbrt()) <= 1, "cbrt({x:e})");
        assert_eq!(cb(-x), -cb(x));
        x *= 1.000_37;
    }
    // integers go through the float path
    assert_eq!(v(&cbrt(&iv(&[8, -27, 0, 1]))), [2.0, -3.0, 0.0, 1.0]);
    // arrays that are not contiguous
    let m = fv(&[8.0, 0.0, 27.0, 0.0, -64.0, 0.0]);
    assert_eq!(v(&cbrt(&strided(&m, 0, 2))), [2.0, 3.0, -4.0]);
    // f32
    let f: NdArray<f32> = NdArray::from_values(vec![8.0, -1.0, 0.0, 1e-40, 3.0e38]);
    let got = v(&cbrt(&f));
    for (g, x) in got.iter().zip([8.0_f32, -1.0, 0.0, 1e-40, 3.0e38]) {
        assert!(
            ((*g as f64) - (x as f64).cbrt()).abs() <= (x as f64).cbrt().abs() * 2e-7,
            "{x}"
        );
    }
}

// ----------------------------------------------------------------------------------------------------------------
// into_data

#[test]
fn into_data_copies_while_a_view_is_alive() {
    let a = arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap();
    let view = a.view();
    let mut data = a.into_data(); // the buffer is shared with `view`: it must be copied
    assert_eq!(data.shape(), [2, 3]);
    assert_eq!(data.as_slice(), [0, 1, 2, 3, 4, 5]);
    data.as_mut_slice()[0] = 99;
    assert_eq!(
        v(&view),
        [0, 1, 2, 3, 4, 5],
        "writing the data does not reach the view"
    );
    view.assign(&NdArray::from_vec(vec![7; 6], &[2, 3]).unwrap())
        .unwrap();
    assert_eq!(
        data.as_slice(),
        [99, 1, 2, 3, 4, 5],
        "writing the view does not reach the data"
    );
    // a slice of the array is a view as well
    let b = arange(0_i64, 6, 1).unwrap();
    let tail = b.slice(&[Idx::range(2, 6)]).unwrap();
    let d = b.into_data();
    assert_eq!(d.as_slice(), [0, 1, 2, 3, 4, 5]);
    tail.assign(&iv(&[0, 0, 0, 0])).unwrap();
    assert_eq!(d.as_slice(), [0, 1, 2, 3, 4, 5]);
    // once the views are gone the buffer is handed over: the same elements either way
    let c = arange(0.0_f64, 4.0, 1.0).unwrap();
    {
        let _v = c.view();
    }
    assert_eq!(c.into_data().as_slice(), [0.0, 1.0, 2.0, 3.0]);
    // a view into_data'd while its parent lives gives its own elements in C order
    let m = arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap();
    assert_eq!(m.t().into_data().as_slice(), [0, 3, 1, 4, 2, 5]);
    assert_eq!(v(&m), [0, 1, 2, 3, 4, 5]);
}
