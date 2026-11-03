//! `PythonArray` against CPython: every case of `tests/golden/generate.py` is written out here in Rust, by name, and what
//! it gives must be what Python gave (`tests/golden/list_cases.tsv`). A case missing on either side fails.

use std::collections::BTreeMap;

use python_array::prelude::*;

type Case = (&'static str, Box<dyn Fn() -> String>);

fn done<T: PyRepr>(r: python_array::Result<T>) -> String {
    match r {
        Ok(v) => v.py_repr(),
        Err(e) => e.kind().name().to_string(),
    }
}

fn item(v: Option<&i32>) -> String {
    v.map_or_else(|| "IndexError".to_string(), ToString::to_string)
}

fn after<T: PyRepr, U: PyRepr>(first: T, second: &U) -> String {
    format!("({}, {})", first.py_repr(), second.py_repr())
}

macro_rules! cases {
    ($($name:literal => $body:expr),* $(,)?) => {
        vec![$(($name, Box::new(|| -> String { $body }) as Box<dyn Fn() -> String>)),*]
    };
}

fn all_cases() -> Vec<Case> {
    cases![
        "append" => { let mut a = list![1, 2, 3, 4]; a.append(5); a.repr() },
        "extend" => { let mut a = list![1, 2]; a.extend([3, 4]); a.repr() },
        "extend_empty" => { let mut a = list![1, 2]; a.extend(Vec::new()); a.repr() },
        "insert_middle" => { let mut a = list![1, 2, 3, 4]; a.insert(2, 9); a.repr() },
        "insert_front" => { let mut a = list![1, 2, 3, 4]; a.insert(0, 9); a.repr() },
        "insert_past_end" => { let mut a = list![1, 2, 3, 4]; a.insert(10, 9); a.repr() },
        "insert_negative" => { let mut a = list![1, 2, 3, 4]; a.insert(-1, 9); a.repr() },
        "insert_far_negative" => { let mut a = list![1, 2, 3, 4]; a.insert(-10, 9); a.repr() },
        "remove_first_equal" => { let mut a = list![1, 2, 3, 2]; a.remove(&2).unwrap(); a.repr() },
        "remove_absent" => { let mut a = list![1, 2, 3]; done(a.remove(&9).map(|()| a.clone())) },
        "pop_last" => { let mut a = list![1, 2, 3]; let p = a.pop().unwrap(); after(p, &a) },
        "pop_empty" => { let mut a: PythonArray<i32> = list![]; done(a.pop()) },
        "pop_at" => { let mut a = list![1, 2, 3]; let p = a.pop_at(1).unwrap(); after(p, &a) },
        "pop_at_negative" => { let mut a = list![1, 2, 3]; let p = a.pop_at(-1).unwrap(); after(p, &a) },
        "pop_at_first_negative" => { let mut a = list![1, 2, 3]; let p = a.pop_at(-3).unwrap(); after(p, &a) },
        "pop_at_out_of_range" => { let mut a = list![1, 2, 3]; done(a.pop_at(9)) },
        "pop_at_empty" => { let mut a: PythonArray<i32> = list![]; done(a.pop_at(0)) },
        "clear" => { let mut a = list![1, 2, 3]; a.clear(); a.repr() },
        "index_found" => done(list![10, 2, 30].index_of(&2)),
        "index_absent" => done(list![10, 2, 30].index_of(&9)),
        "index_start" => done(list![1, 2, 3, 2, 1].index_in(&2, 2, 100)),
        "index_start_misses" => done(list![1, 2, 3].index_in(&1, 1, 100)),
        "index_negative_start" => done(list![1, 2, 3, 2].index_in(&2, -2, 100)),
        "index_start_stop" => done(list![1, 2, 3, 2, 1].index_in(&1, 1, 4)),
        "index_stop_misses" => done(list![1, 2, 3, 2, 1].index_in(&3, 0, 2)),
        "count" => list![1, 2, 2, 3, 3, 3].count(&3).to_string(),
        "count_none" => list![1, 2].count(&5).to_string(),
        "reverse" => { let mut a = list![1, 2, 3]; a.reverse(); a.repr() },
        "copy" => { let a = list![1, 2]; let mut b = a.copy(); b.append(3); after(a, &b) },
        "contains_true" => list![1, 2, 3].contains(&2).py_repr(),
        "contains_false" => list![1, 2, 3].contains(&5).py_repr(),

        "get_first" => list![1, 2, 3, 4][0].to_string(),
        "get_negative" => list![1, 2, 3, 4][-1].to_string(),
        "get_out_of_range" => item(list![1, 2, 3, 4].get(4)),
        "get_far_negative" => item(list![1, 2, 3].get(-4)),
        "get_empty" => item(list![0; 0].get(0)),
        "set_index" => { let mut a = list![1, 2, 3]; a.set(0, 9).unwrap(); a.repr() },
        "set_negative" => { let mut a = list![1, 2, 3]; a.set(-1, 9).unwrap(); a.repr() },
        "set_out_of_range" => { let mut a = list![1, 2, 3]; done(a.set(5, 0).map(|()| a.clone())) },
        "del_index" => { let mut a = list![1, 2, 3]; a.del(1).unwrap(); a.repr() },
        "del_negative" => { let mut a = list![1, 2, 3]; a.del(-1).unwrap(); a.repr() },
        "del_out_of_range" => { let mut a = list![1, 2, 3]; done(a.del(10).map(|()| a.clone())) },

        "add" => (list![1, 2] + list![3]).repr(),
        "add_empty" => (list![0; 0] + list![0; 0]).repr(),
        "mul" => (list![1, 2] * 2).repr(),
        "mul_zero" => { let n = std::hint::black_box(0); (list![1, 2] * n).repr() },
        "mul_negative" => (list![1, 2] * -1).repr(),
        "rmul" => (3_i32 * list![1_i32, 2]).repr(),
        "iadd" => { let mut a = list![1]; a += list![2, 3]; a.repr() },
        "imul" => { let mut a = list![1, 2]; a *= 2; a.repr() },
        "imul_zero" => { let mut a = list![1, 2]; a *= 0; a.repr() },
        "eq_true" => (list![1, 2] == list![1, 2]).py_repr(),
        "eq_false" => (list![1, 2] == list![1, 3]).py_repr(),
        "eq_length" => (list![1, 2] == list![1, 2, 3]).py_repr(),
        "lt_element" => (list![1, 2] < list![1, 3]).py_repr(),
        "lt_prefix" => (list![1, 2] < list![1, 2, 0]).py_repr(),
        "lt_empty" => (list![0; 0] < list![0]).py_repr(),
        "ge_first_element" => (list![2] >= list![1, 9]).py_repr(),
        "lt_nested" => (list![list![1], list![2]] < list![list![1], list![3]]).py_repr(),

        "sort" => { let mut a = list![3, 1, 2, 1]; a.sort(false); a.repr() },
        "sort_reverse" => { let mut a = list![3, 1, 2, 1]; a.sort(true); a.repr() },
        "sort_floats" => { let mut a = list![2.5, 1.5, -3.0, 0.0]; a.sort(false); a.repr() },
        "sort_strings" => { let mut a = list!["b", "a", "c", "ab"]; a.sort(false); a.repr() },
        "sort_key" => { let mut a = list![11, 12, 3, 13, 2]; a.sort_by(|x| x / 10, false); a.repr() },
        "sort_key_reverse_is_stable" => { let mut a = list![11, 12, 3, 13, 2]; a.sort_by(|x| x / 10, true); a.repr() },
        "sort_empty" => { let mut a: PythonArray<i32> = list![]; a.sort(false); a.repr() },
        "sorted_leaves_original" => { let a = list![3, 1, 2]; let b = a.sorted(false); after(a, &b) },
        "sorted_reverse" => sorted(&list![3, 1, 2], true).repr(),
        "sorted_key" => sorted_by(&list![-3, 1, -2], |x: &i32| x.abs(), false).repr(),

        "slice_basic" => done(list![1, 2, 3, 4, 5].slice(Slice::new(Some(1), Some(3), None))),
        "slice_open_end" => done(list![1, 2, 3, 4, 5].slice(2..)),
        "slice_open_start" => done(list![1, 2, 3, 4, 5].slice(..2)),
        "slice_all" => done(list![1, 2, 3].slice(..)),
        "slice_negative" => done(list![1, 2, 3, 4, 5].slice(Slice::new(Some(-3), Some(-1), None))),
        "slice_last_two" => done(list![1, 2, 3, 4, 5].slice(Slice::new(Some(-2), None, None))),
        "slice_step" => done(list![1, 2, 3, 4, 5].slice(Slice::all().by(2))),
        "slice_step_from" => done(list![1, 2, 3, 4, 5].slice(Slice::new(Some(1), None, Some(2)))),
        "slice_reverse" => done(list![1, 2, 3, 4, 5].slice(Slice::all().by(-1))),
        "slice_negative_step_bounds" => done(list![1, 2, 3, 4, 5].slice(Slice::new(Some(3), Some(0), Some(-1)))),
        "slice_negative_step_negative_bounds" => done(list![1, 2, 3, 4, 5].slice(Slice::new(Some(-1), Some(-4), Some(-2)))),
        "slice_negative_step_open_stop" => done(list![1, 2, 3, 4, 5].slice(Slice::new(Some(3), None, Some(-1)))),
        "slice_past_end" => done(list![1, 2, 3].slice(2..100)),
        "slice_before_start" => done(list![1, 2, 3].slice(Slice::new(Some(-100), Some(2), None))),
        "slice_empty_when_stop_before_start" => done(list![1, 2, 3, 4].slice(Slice::new(Some(3), Some(1), None))),
        "slice_of_empty" => done(list![0; 0].slice(Slice::all().by(-1))),
        "slice_zero_step" => done(list![1, 2, 3].slice(Slice::all().by(0))),
        "slice_assign_replace" => { let mut a = list![1, 2, 3, 4]; a.set_slice(1..3, [7, 8, 9]).unwrap(); a.repr() },
        "slice_assign_shrink" => { let mut a = list![1, 2, 3, 4]; a.set_slice(1..3, []).unwrap(); a.repr() },
        "slice_assign_insert" => { let mut a = list![1, 2, 3, 4]; a.set_slice(2..2, [7, 8]).unwrap(); a.repr() },
        "slice_assign_whole" => { let mut a = list![1, 2, 3]; a.set_slice(.., [9]).unwrap(); a.repr() },
        "slice_assign_past_end" => { let mut a = list![1, 2, 3]; a.set_slice(10.., [9]).unwrap(); a.repr() },
        "slice_assign_stop_before_start" => { let mut a = list![1, 2, 3, 4]; a.set_slice(Slice::new(Some(3), Some(1), None), [9]).unwrap(); a.repr() },
        "slice_assign_extended" => { let mut a = list![1, 2, 3, 4]; a.set_slice(Slice::all().by(2), [10, 20]).unwrap(); a.repr() },
        "slice_assign_extended_mismatch" => { let mut a = list![1, 2, 3, 4]; done(a.set_slice(Slice::all().by(2), [1]).map(|()| a.clone())) },
        "slice_assign_reverse" => { let mut a = list![1, 2, 3, 4]; a.set_slice(Slice::all().by(-1), [10, 20, 30, 40]).unwrap(); a.repr() },
        "slice_assign_zero_step" => { let mut a = list![1, 2, 3]; done(a.set_slice(Slice::all().by(0), [1]).map(|()| a.clone())) },
        "slice_del" => { let mut a = list![1, 2, 3, 4, 5]; a.del_slice(1..3).unwrap(); a.repr() },
        "slice_del_step" => { let mut a = list![1, 2, 3, 4, 5]; a.del_slice(Slice::all().by(2)).unwrap(); a.repr() },
        "slice_del_negative_step" => { let mut a = list![1, 2, 3, 4, 5]; a.del_slice(Slice::all().by(-2)).unwrap(); a.repr() },
        "slice_del_all" => { let mut a = list![1, 2, 3]; a.del_slice(..).unwrap(); a.repr() },
        "slice_del_empty_range" => { let mut a = list![1, 2, 3]; a.del_slice(Slice::new(Some(2), Some(1), None)).unwrap(); a.repr() },
        "slice_del_zero_step" => { let mut a = list![1, 2, 3]; done(a.del_slice(Slice::all().by(0)).map(|()| a.clone())) },

        "len" => len(&list![1, 2, 3]).to_string(),
        "min" => done(min(&list![3, 1, 2])),
        "min_empty" => done(min(&list![0; 0])),
        "max" => done(max(&list![3, 1, 2])),
        "max_empty" => done(max(&list![0; 0])),
        "min_first_of_equals" => done(min(&list![(1, 'a'), (1, 'b')]).map(|&(n, c)| (n, c.to_string()))),
        "sum_int" => sum(&list![1, 2, 3]).to_string(),
        "sum_float" => sum(&list![0.5, 0.25]).py_repr(),
        "sum_empty" => sum(&list![0; 0]).to_string(),
        "any_true" => any(list![0, 0, 1]).py_repr(),
        "any_empty" => any(list![0; 0]).py_repr(),
        "all_true" => all(list![1, 2]).py_repr(),
        "all_false" => all(list![1, 0]).py_repr(),
        "all_empty" => all(list![0; 0]).py_repr(),
        "zip" => zip(&list![1, 2, 3], &list!["a", "b"]).repr(),
        "enumerate" => enumerate(&list!["a", "b"], 1).repr(),
        "reversed" => reversed(&list![1, 2, 3]).repr(),
        "map" => map(&list![1, 2, 3], |x| x * 2).repr(),
        "filter" => filter(&list![1, 2, 3, 4], |x| x % 2 == 0).repr(),
        "reduce" => reduce(&list![1, 2, 3, 4], 1, |a, x| a * x).to_string(),
        "range" => range(5).repr(),
        "range_start_stop" => done(range_step(2, 6, 1)),
        "range_step" => done(range_step(2, 10, 3)),
        "range_negative_step" => done(range_step(5, 0, -2)),
        "range_empty" => done(range_step(5, 0, 1)),
        "range_zero_step" => done(range_step(0, 5, 0)),

        "repr_empty" => list![0; 0].repr(),
        "repr_ints" => list![1, -2, 300].repr(),
        "repr_floats" => list![
            1.0, 2.5, 1e16, 1e15, 1e-5, 0.0001, 0.1 + 0.2, -0.0, 1e22, 123_456_789_012_345_680.0, 1.5e-7,
            f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.001_000_404_357_910_156_2, 5e-324, 1.797_693_134_862_315_7e308, 3.0 * 5e-324
        ].repr(),
        "repr_strings" => list!["a", "it's", "say \"hi\"", "both ' and \"", "a\nb\t\\", ""].repr(),
        "repr_bools" => list![true, false].repr(),
        "repr_nested" => list![list![1, 2], list![0; 0], list![3]].repr(),
        "repr_tuples_and_none" => {
            // a list holds one type: tuples of different arity and None are shown one kind at a time and joined
            format!(
                "[{}, {}, {}, {}]",
                (1,).py_repr(), (1, "a").py_repr(), (1, 2, 3).py_repr(), None::<i32>.py_repr()
            )
        },
        "truthy_empty" => list![0; 0].truthy().py_repr(),
        "truthy_nonempty" => list![0].truthy().py_repr(),
    ]
}

fn golden() -> BTreeMap<String, String> {
    include_str!("../golden/list_cases.tsv")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let (name, result) = l.split_once('\t').expect("name<TAB>result");
            (name.to_string(), result.to_string())
        })
        .collect()
}

#[test]
fn every_case_is_on_both_sides() {
    let golden = golden();
    let ours: Vec<&str> = all_cases().iter().map(|(n, _)| *n).collect();
    let missing_here: Vec<_> = golden
        .keys()
        .filter(|k| !ours.contains(&k.as_str()))
        .collect();
    let missing_there: Vec<_> = ours.iter().filter(|n| !golden.contains_key(**n)).collect();
    assert!(
        missing_here.is_empty(),
        "in the golden file, not in Rust: {missing_here:?}"
    );
    assert!(
        missing_there.is_empty(),
        "in Rust, not in the golden file: {missing_there:?}"
    );
}

#[test]
fn matches_cpython() {
    let golden = golden();
    let failures: Vec<String> = all_cases()
        .iter()
        .filter_map(|(name, run)| {
            let got = run();
            let want = &golden[*name];
            (&got != want).then(|| format!("{name}: Python gives {want}, PythonArray gives {got}"))
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{} case(s) differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
