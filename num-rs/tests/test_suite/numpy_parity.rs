//! `num-rs` against NumPy: every case of `tests/golden/generate.py` is written out here in Rust, by name, and what it
//! gives must be what NumPy gave (`tests/golden/ndarray_cases.tsv`). A case missing on either side fails.

use std::collections::BTreeMap;

use num_rs::prelude::*;
use python_array::prelude::PyRepr;

type Case = (&'static str, Box<dyn Fn() -> String>);

/// `tolist()` of an array, as Python prints it (a zero-dimensional array is its element).
fn rep<T: PyRepr + Clone>(a: &NdArray<T>) -> String {
    fn level<T: PyRepr>(shape: &[usize], data: &[T], at: &mut usize) -> String {
        match shape {
            [] => {
                *at += 1;
                data[*at - 1].py_repr()
            }
            [n, rest @ ..] => {
                let items: Vec<String> = (0..*n).map(|_| level(rest, data, at)).collect();
                format!("[{}]", items.join(", "))
            }
        }
    }
    level(a.shape(), &a.to_vec(), &mut 0)
}

fn arr<T: PyRepr + Clone>(r: Result<NdArray<T>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| rep(&a))
}

fn arrs<T: PyRepr + Clone>(r: Result<Vec<NdArray<T>>>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |v| format!("[{}]", v.iter().map(rep).collect::<Vec<_>>().join(", ")),
    )
}

fn tup<N: ToString>(items: &[N]) -> String {
    match items {
        [one] => format!("({},)", one.to_string()),
        _ => format!(
            "({})",
            items
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn shape_of<T>(r: Result<NdArray<T>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| tup(a.shape()))
}

fn tupl(items: &[String]) -> String {
    match items {
        [one] => format!("({one},)"),
        _ => format!("({})", items.join(", ")),
    }
}

fn arrays_tuple<T: PyRepr + Clone>(r: Result<Vec<NdArray<T>>>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |v| tupl(&v.iter().map(rep).collect::<Vec<_>>()),
    )
}

fn pair<T: PyRepr + Clone>(p: &(NdArray<T>, NdArray<T>)) -> String {
    tupl(&[rep(&p.0), rep(&p.1)])
}

fn fail(e: &NumError) -> String {
    e.kind().name().to_string()
}

fn row_i(items: &[isize]) -> NdArray<isize> {
    array(items.to_vec())
}

fn nested<T: PyRepr + Clone>(n: &num_rs::ndarray::Nested<T>) -> String {
    match n {
        num_rs::ndarray::Nested::Item(x) => x.py_repr(),
        num_rs::ndarray::Nested::List(items) => format!(
            "[{}]",
            items.iter().map(nested).collect::<Vec<_>>().join(", ")
        ),
    }
}

trait ListRepr {
    fn py_repr_list(&self) -> String;
}

impl ListRepr for Vec<usize> {
    fn py_repr_list(&self) -> String {
        format!(
            "[{}]",
            self.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        )
    }
}

fn bytes_list(bytes: &[u8]) -> String {
    format!(
        "[{}]",
        bytes
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn f(items: &[f64]) -> NdArray<f64> {
    NdArray::from_values(items.to_vec())
}

fn int(items: &[i64]) -> NdArray<i64> {
    NdArray::from_values(items.to_vec())
}

/// Floats to 12 significant digits, as the Python side does for the `approx_` cases.
fn sg(a: &NdArray<f64>) -> String {
    rep(&a.map(|v| format!("{v:.11e}").parse::<f64>().unwrap_or(f64::NAN)))
}

fn sgr(r: Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| e.kind().name().to_string(), |a| sg(&a))
}

fn xs() -> NdArray<f64> {
    f(&[-2.5, -0.5, 0.0, 0.5, 1.0, 2.5])
}

fn us() -> NdArray<f64> {
    f(&[-1.0, -0.5, 0.0, 0.5, 1.0])
}

fn cs() -> NdArray<f64> {
    f(&[1.0, 2.0, 10.0])
}

fn ls() -> NdArray<f64> {
    f(&[0.0, -1.0, 0.5, 10.0])
}

fn es() -> NdArray<f64> {
    f(&[-20.0, -1.0, 0.0, 1.0, 20.0, 700.0])
}

fn is() -> NdArray<i64> {
    int(&[7, -7, 5, -5, 0])
}

fn pair2<T: PyRepr + Clone>(p: &(NdArray<T>, NdArray<T>)) -> String {
    tupl(&[rep(&p.0), rep(&p.1)])
}

fn list_of(r: Result<Vec<NdArray<f64>>>) -> String {
    r.map_or_else(
        |e| e.kind().name().to_string(),
        |v| {
            if v.len() == 1 {
                rep(&v[0])
            } else {
                tupl(&v.iter().map(rep).collect::<Vec<_>>())
            }
        },
    )
}

fn grid() -> NdArray<f64> {
    array2(vec![
        vec![1.0, 2.0, 4.0],
        vec![2.0, 4.0, 8.0],
        vec![4.0, 8.0, 16.0],
    ])
    .unwrap()
}

fn dt<T: num_rs::dtype::HasDType>(a: &NdArray<T>) -> String {
    format!("'{}'", a.dtype().name())
}

/// A float32 result as the double Python shows, to 6 significant digits (the `approx32_` cases).
fn sg32(a: &NdArray<f32>) -> String {
    rep(&a.map(|&v| {
        format!("{:.5e}", f64::from(v))
            .parse::<f64>()
            .unwrap_or(f64::NAN)
    }))
}

fn b(x: bool) -> String {
    x.py_repr()
}

fn a() -> NdArray<i64> {
    arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap()
}

fn cube() -> NdArray<i64> {
    arange(0_i64, 24, 1).unwrap().reshape(&[2, 3, 4]).unwrap()
}

fn v() -> NdArray<i64> {
    arange(0_i64, 5, 1).unwrap()
}

fn m3() -> NdArray<i64> {
    arange(0_i64, 9, 1).unwrap().reshape(&[3, 3]).unwrap()
}

fn row(items: &[i64]) -> NdArray<i64> {
    array(items.to_vec())
}

fn all() -> Idx {
    Idx::all()
}

fn from(start: isize) -> Idx {
    Idx::slice(Some(start), None, None)
}

macro_rules! cases {
    ($($name:literal => $body:expr),* $(,)?) => {
        vec![$(($name, Box::new(|| -> String { $body }) as Box<dyn Fn() -> String>)),*]
    };
}

#[allow(clippy::too_many_lines)]
fn all_cases() -> Vec<Case> {
    let mut all = cases![
        // --- creation
        "zeros" => rep(&zeros::<f64>(&[2, 3])),
        "ones_int" => rep(&ones::<i64>(&[2, 2])),
        "full" => rep(&full(&[2, 2], 7_i64)),
        "zeros_scalar_shape" => rep(&zeros::<f64>(&[])),
        "zeros_empty_axis" => rep(&zeros::<f64>(&[2, 0])),
        "eye" => rep(&eye::<f64>(3, None, 0)),
        "eye_k" => rep(&eye::<f64>(3, Some(4), 1)),
        "eye_negative_k" => rep(&eye::<f64>(3, None, -1)),
        "identity" => rep(&identity::<i64>(2)),
        "arange" => arr(arange(0_i64, 5, 1)),
        "arange_step" => arr(arange(2_i64, 10, 3)),
        "arange_float" => arr(arange(0.0_f64, 1.0, 0.25)),
        "arange_negative_step" => arr(arange(5_i64, 0, -2)),
        "arange_empty" => arr(arange(5_i64, 0, 1)),
        "linspace" => rep(&linspace(0.0, 1.0, 5, true)),
        "linspace_no_endpoint" => rep(&linspace(0.0, 1.0, 4, false)),
        "linspace_one" => rep(&linspace(2.0, 3.0, 1, true)),
        "linspace_zero" => rep(&linspace(2.0, 3.0, 0, true)),
        "diag_vector" => arr(diag(&row(&[1, 2, 3]), 0)),
        "diag_vector_k" => arr(diag(&row(&[1, 2]), 1)),
        "diag_vector_negative_k" => arr(diag(&row(&[1, 2]), -1)),
        "diag_matrix" => arr(diag(&m3(), 0)),
        "diag_matrix_k" => arr(diag(&m3(), 1)),
        "diag_matrix_negative_k" => arr(diag(&m3(), -1)),
        "diag_matrix_far" => arr(diag(&m3(), 5)),
        "tri" => rep(&tri::<i64>(3, None, 0)),
        "tri_k" => rep(&tri::<i64>(3, Some(4), 1)),
        "tril" => arr(tril(&m3(), 0)),
        "triu_k" => arr(triu(&m3(), 1)),
        "tril_negative" => arr(tril(&m3(), -1)),
        "meshgrid" => {
            let (x, y) = meshgrid(&row(&[1, 2, 3]), &row(&[4, 5]));
            format!("({}, {})", rep(&x), rep(&y))
        },
        "zeros_like" => rep(&zeros_like(&a())),
        "full_like" => rep(&full_like(&a(), 3_i64)),

        // --- attributes
        "shape" => tup(a().shape()),
        "ndim_size" => format!("({}, {})", a().ndim(), a().size()),
        "strides" => tup(&a().strides()),
        "strides_transposed" => tup(&a().t().strides()),
        "strides_sliced" => tup(&a().slice(&[all(), all().by(2)]).unwrap().strides()),
        "c_contiguous" => {
            let m = a();
            format!(
                "({}, {}, {}, {})",
                b(m.is_c_contiguous()),
                b(m.t().is_c_contiguous()),
                b(m.slice(&[all(), all().by(2)]).unwrap().is_c_contiguous()),
                b(m.slice(&[Idx::at(0)]).unwrap().is_c_contiguous())
            )
        },
        "itemsize_nbytes" => format!("({}, {})", a().itemsize(), a().nbytes()),
        "dtype_names" => format!(
            "('{}', '{}', '{}', '{}')",
            zeros::<f64>(&[1]).dtype().name(),
            zeros::<i32>(&[1]).dtype().name(),
            NdArray::from_values(vec![true]).dtype().name(),
            zeros::<u8>(&[1]).dtype().name()
        ),

        // --- indexing
        "get" => a().get(&[1, 2]).unwrap().to_string(),
        "get_negative" => a().get(&[-1, -1]).unwrap().to_string(),
        "get_out_of_bounds" => a().get(&[2, 0]).map_or_else(|e| e.kind().name().to_string(), |x| x.to_string()),
        "get_negative_out_of_bounds" => a().get(&[0, -4]).map_or_else(|e| e.kind().name().to_string(), |x| x.to_string()),
        "get_too_many" => a().get(&[0, 0, 0]).map_or_else(|e| e.kind().name().to_string(), |x| x.to_string()),
        "set" => { let m = a(); m.set(&[0, 1], 9).unwrap(); rep(&m) },
        "set_out_of_bounds" => { let m = a(); m.set(&[0, 3], 9).map_or_else(|e| e.kind().name().to_string(), |()| rep(&m)) },
        "slice_row" => arr(a().slice(&[Idx::at(1)])),
        "slice_column" => arr(a().slice(&[all(), Idx::at(1)])),
        "slice_block" => arr(a().slice(&[Idx::range(0, 1), from(1)])),
        "slice_step" => arr(a().slice(&[all(), all().by(2)])),
        "slice_reverse" => arr(a().slice(&[all().by(-1)])),
        "slice_reverse_both" => arr(a().slice(&[all().by(-1), all().by(-1)])),
        "slice_newaxis" => arr(a().slice(&[Idx::new_axis(), Idx::at(0)])),
        "slice_newaxis_end" => shape_of(a().slice(&[all(), all(), Idx::new_axis()])),
        "slice_ellipsis" => arr(cube().slice(&[Idx::ellipsis(), Idx::at(0)])),
        "slice_ellipsis_middle" => arr(cube().slice(&[Idx::at(0), Idx::ellipsis(), Idx::at(1)])),
        "slice_ellipsis_only" => shape_of(cube().slice(&[Idx::ellipsis()])),
        "slice_two_ellipsis" => arr(cube().slice(&[Idx::ellipsis(), Idx::ellipsis(), Idx::at(0)])),
        "slice_empty" => arr(a().slice(&[Idx::range(1, 1)])),
        "slice_empty_shape" => shape_of(a().slice(&[all(), from(3)])),
        "slice_out_of_range_slice" => arr(a().slice(&[all(), Idx::range(1, 100)])),
        "slice_zero_step" => arr(a().slice(&[all().by(0)])),
        "slice_integer_out_of_bounds" => arr(a().slice(&[Idx::at(5)])),
        "slice_too_many" => arr(a().slice(&[Idx::at(0), Idx::at(0), Idx::at(0)])),
        "slice_scalar_result" => arr(a().slice(&[Idx::at(1), Idx::at(2), Idx::ellipsis()])),
        "slice_diagonal" => arr(m3().diagonal(0)),
        "slice_diagonal_k" => arr(m3().diagonal(-1)),
        "write_through_slice" => { let m = a(); m.slice(&[Idx::at(0), all()]).unwrap().fill(9).unwrap(); rep(&m) },
        "write_through_transpose" => { let m = a(); let t = m.t(); m.set(&[0, 0], 7).unwrap(); rep(&t) },
        "write_through_reshape" => { let m = a(); let w = m.reshape(&[6]).unwrap(); w.set(&[5], 0).unwrap(); rep(&m) },
        "write_through_reversed" => { let x = v(); let w = x.slice(&[all().by(-1)]).unwrap(); w.set(&[0], 99).unwrap(); rep(&x) },
        "assign_broadcast" => { let m = a(); m.assign_at(&[all(), from(1)], &row(&[7, 8])).unwrap(); rep(&m) },
        "assign_scalar" => { let m = a(); m.slice(&[Idx::at(1)]).unwrap().fill(5).unwrap(); rep(&m) },
        "assign_mismatch" => { let m = a(); m.assign_at(&[all(), from(1)], &row(&[7, 8, 9])).map_or_else(|e| e.kind().name().to_string(), |()| rep(&m)) },
        "assign_overlap" => {
            let x = v();
            let source = x.slice(&[Idx::slice(None, Some(-1), None)]).unwrap();
            x.assign_at(&[from(1)], &source).unwrap();
            rep(&x)
        },
        "copy_is_independent" => { let m = a(); let c = m.copy(); c.set(&[0, 0], 99).unwrap(); format!("({}, {})", rep(&m), rep(&c)) },
        "fill" => { let m = a(); m.slice(&[all(), Idx::at(0)]).unwrap().fill(4).unwrap(); rep(&m) },
        "shares_memory" => {
            let m = a();
            format!(
                "({}, {}, {})",
                b(m.shares_memory_with(&m.t())),
                b(m.shares_memory_with(&m.copy())),
                b(m.shares_memory_with(&m.slice(&[Idx::at(0)]).unwrap()))
            )
        },

        // --- shape
        "reshape" => arr(a().reshape(&[3, 2])),
        "reshape_unknown" => arr(a().reshape(&[-1, 2])),
        "reshape_unknown_first" => arr(a().reshape(&[3, -1])),
        "reshape_flat" => arr(a().reshape(&[6])),
        "reshape_bad" => arr(a().reshape(&[4, 2])),
        "reshape_two_unknown" => arr(a().reshape(&[-1, -1])),
        "reshape_unknown_no_fit" => arr(a().reshape(&[4, -1])),
        "reshape_scalar" => arr(row(&[5]).reshape(&[])),
        "reshape_transposed" => arr(a().t().reshape(&[6])),
        "ravel" => rep(&a().ravel()),
        "ravel_transposed" => rep(&a().t().ravel()),
        "flatten" => rep(&cube().slice(&[Idx::at(0)]).unwrap().flatten()),
        "transpose" => rep(&a().t()),
        "transpose_axes" => shape_of(cube().transpose(Some(&[2, 0, 1]))),
        "transpose_axes_values" => cube().transpose(Some(&[1, 2, 0])).unwrap().get(&[1, 2, 0]).unwrap().to_string(),
        "transpose_negative_axes" => shape_of(cube().transpose(Some(&[-1, 0, 1]))),
        "transpose_wrong_count" => arr(a().transpose(Some(&[0]))),
        "transpose_repeated" => arr(a().transpose(Some(&[0, 0]))),
        "transpose_out_of_range" => arr(a().transpose(Some(&[0, 2]))),
        "swapaxes" => shape_of(cube().swapaxes(0, 2)),
        "swapaxes_values" => cube().swapaxes(0, 2).unwrap().get(&[3, 2, 1]).unwrap().to_string(),
        "swapaxes_out_of_range" => arr(a().swapaxes(0, 2)),
        "moveaxis" => shape_of(moveaxis(&cube(), &[0], &[-1])),
        "moveaxis_values" => moveaxis(&cube(), &[0], &[-1]).unwrap().get(&[2, 3, 1]).unwrap().to_string(),
        "moveaxis_many" => shape_of(moveaxis(&cube(), &[0, 1], &[-1, -2])),
        "moveaxis_mismatch" => arr(moveaxis(&cube(), &[0, 1], &[0])),
        "moveaxis_repeated" => arr(moveaxis(&cube(), &[0, 0], &[1, 2])),
        "moveaxis_out_of_range" => arr(moveaxis(&cube(), &[3], &[0])),
        "squeeze" => shape_of(squeeze(&zeros::<f64>(&[1, 3, 1]), None)),
        "squeeze_axis" => shape_of(squeeze(&zeros::<f64>(&[1, 3, 1]), Some(0))),
        "squeeze_all_ones" => shape_of(squeeze(&zeros::<f64>(&[1, 1]), None)),
        "squeeze_not_one" => arr(squeeze(&zeros::<f64>(&[1, 3, 1]), Some(1))),
        "squeeze_out_of_range" => arr(squeeze(&zeros::<f64>(&[1, 3, 1]), Some(3))),
        "expand_dims_front" => shape_of(expand_dims(&a(), 0)),
        "expand_dims_end" => shape_of(expand_dims(&a(), -1)),
        "expand_dims_middle" => shape_of(expand_dims(&a(), 1)),
        "expand_dims_out_of_range" => arr(expand_dims(&a(), 3)),
        "broadcast_to" => arr(broadcast_to(&row(&[1, 2, 3]), &[2, 3])),
        "broadcast_to_column" => arr(broadcast_to(&array2(vec![vec![1_i64], vec![2]]).unwrap(), &[2, 3])),
        "broadcast_to_bad" => arr(broadcast_to(&row(&[1, 2, 3]), &[2, 2])),
        "broadcast_to_fewer_dims" => arr(broadcast_to(&a(), &[3])),
        "broadcast_arrays" => broadcast_arrays(&[&row(&[1, 2, 3]), &array2(vec![vec![1_i64], vec![2]]).unwrap()])
            .map_or_else(|e| e.kind().name().to_string(), |v| format!("({})", v.iter().map(rep).collect::<Vec<_>>().join(", "))),
        "broadcast_shapes" => tup(&broadcast_shapes(&[&[2, 1], &[3], &[1, 1, 1]]).unwrap()),
        "broadcast_shapes_bad" => broadcast_shapes(&[&[2], &[3]]).map_or_else(|e| e.kind().name().to_string(), |s| tup(&s)),
        "atleast_1d" => format!("({}, {})", tup(atleast_1d(&row(&[5]).reshape(&[]).unwrap()).shape()), tup(atleast_1d(&row(&[0, 1, 2])).shape())),
        "atleast_2d" => format!(
            "({}, {}, {})",
            tup(atleast_2d(&row(&[5]).reshape(&[]).unwrap()).shape()),
            tup(atleast_2d(&row(&[0, 1, 2])).shape()),
            tup(atleast_2d(&zeros::<f64>(&[2, 3])).shape())
        ),
        "atleast_3d" => format!(
            "({}, {}, {}, {})",
            tup(atleast_3d(&row(&[5]).reshape(&[]).unwrap()).shape()),
            tup(atleast_3d(&row(&[0, 1, 2])).shape()),
            tup(atleast_3d(&zeros::<f64>(&[2, 3])).shape()),
            tup(atleast_3d(&zeros::<f64>(&[2, 3, 4])).shape())
        ),
        "atleast_2d_reversed" => rep(&atleast_2d(&row(&[0, 1, 2]).slice(&[all().by(-1)]).unwrap())),

        // --- joining
        "concatenate" => arr(concatenate(&[&row(&[0, 1, 2]), &row(&[0, 1])], 0)),
        "concatenate_axis0" => arr(concatenate(&[&a(), &(&a() + 10_i64)], 0)),
        "concatenate_axis1" => arr(concatenate(&[&a(), &(&a() + 10_i64)], 1)),
        "concatenate_negative_axis" => arr(concatenate(&[&a(), &(&a() + 10_i64)], -1)),
        "concatenate_3d_axis1" => shape_of(concatenate(&[&cube(), &cube()], 1)),
        "concatenate_transposed" => arr(concatenate(&[&a().t(), &a().t()], 1)),
        "concatenate_shape_mismatch" => arr(concatenate(&[&a(), &zeros::<i64>(&[3, 3])], 1)),
        "concatenate_ndim_mismatch" => arr(concatenate(&[&a(), &row(&[0, 1, 2])], 0)),
        "concatenate_axis_out_of_range" => arr(concatenate(&[&a(), &a()], 2)),
        "concatenate_scalars" => arr(concatenate(&[&row(&[1]).reshape(&[]).unwrap(), &row(&[2]).reshape(&[]).unwrap()], 0)),
        "concatenate_none" => arr(concatenate::<i64>(&[], 0)),
        "stack" => arr(stack(&[&row(&[0, 1, 2]), &row(&[10, 11, 12])], 0)),
        "stack_axis1" => arr(stack(&[&row(&[0, 1, 2]), &row(&[10, 11, 12])], 1)),
        "stack_last" => arr(stack(&[&row(&[0, 1, 2]), &row(&[10, 11, 12])], -1)),
        "stack_2d" => shape_of(stack(&[&a(), &a()], 1)),
        "stack_mismatch" => arr(stack(&[&row(&[0, 1, 2]), &row(&[0, 1])], 0)),
        "stack_axis_out_of_range" => arr(stack(&[&row(&[0, 1, 2]), &row(&[0, 1, 2])], 3)),
        "hstack_vectors" => arr(hstack(&[&row(&[0, 1]), &row(&[0, 1, 2])])),
        "hstack_matrices" => arr(hstack(&[&a(), &a()])),
        "hstack_scalars" => arr(hstack(&[&row(&[1]).reshape(&[]).unwrap(), &row(&[2]).reshape(&[]).unwrap()])),
        "vstack_vectors" => arr(vstack(&[&row(&[0, 1, 2]), &row(&[10, 11, 12])])),
        "vstack_matrices" => arr(vstack(&[&a(), &a()])),
        "vstack_mismatch" => arr(vstack(&[&row(&[0, 1, 2]), &row(&[0, 1])])),
        "dstack_vectors" => arr(dstack(&[&row(&[0, 1, 2]), &row(&[10, 11, 12])])),
        "dstack_matrices" => arr(dstack(&[&a(), &a()])),
        "column_stack_vectors" => arr(column_stack(&[&row(&[0, 1, 2]), &row(&[10, 11, 12])])),
        "column_stack_mixed" => arr(column_stack(&[&a(), &row(&[7, 8])])),
        "append_flat" => arr(append(&a(), &row(&[9, 9]), None)),
        "append_axis" => arr(append(&a(), &a(), Some(0))),
        "append_axis_mismatch" => arr(append(&a(), &array2(vec![vec![1_i64, 2]]).unwrap(), Some(0))),

        // --- splitting
        "split" => arrs(split(&arange(0_i64, 6, 1).unwrap(), 3, 0)),
        "split_2d_axis1" => arrs(split(&a(), 3, 1)),
        "split_uneven" => arrs(split(&arange(0_i64, 7, 1).unwrap(), 3, 0)),
        "split_at" => arrs(split_at(&arange(0_i64, 8, 1).unwrap(), &[2, 5], 0)),
        "split_at_negative" => arrs(split_at(&arange(0_i64, 8, 1).unwrap(), &[-3], 0)),
        "split_at_beyond" => arrs(split_at(&arange(0_i64, 8, 1).unwrap(), &[3, 20], 0)),
        "split_at_decreasing" => arrs(split_at(&arange(0_i64, 8, 1).unwrap(), &[5, 2], 0)),
        "split_at_empty_list" => arrs(split_at(&arange(0_i64, 4, 1).unwrap(), &[], 0)),
        "array_split" => arrs(array_split(&arange(0_i64, 10, 1).unwrap(), 4, 0)),
        "array_split_more_sections_than_elements" => arrs(array_split(&arange(0_i64, 2, 1).unwrap(), 4, 0)),
        "array_split_axis1" => arrs(array_split(&a(), 2, 1)),
        "array_split_zero" => arrs(array_split(&arange(0_i64, 2, 1).unwrap(), 0, 0)),
        "hsplit_vector" => arrs(hsplit(&arange(0_i64, 6, 1).unwrap(), 2)),
        "hsplit_matrix" => arrs(hsplit(&arange(0_i64, 8, 1).unwrap().reshape(&[2, 4]).unwrap(), 2)),
        "vsplit" => arrs(vsplit(&arange(0_i64, 8, 1).unwrap().reshape(&[4, 2]).unwrap(), 2)),
        "vsplit_vector" => arrs(vsplit(&arange(0_i64, 6, 1).unwrap(), 2)),
        "split_writes_through" => { let m = a(); let p = split(&m, 2, 0).unwrap(); p[1].set(&[0, 0], 99).unwrap(); rep(&m) },

        // --- tiling, repeating, flipping, rolling, taking
        "tile" => rep(&tile(&row(&[1, 2]), &[3])),
        "tile_2d" => rep(&tile(&a(), &[2, 2])),
        "tile_more_dims" => tup(tile(&row(&[1, 2]), &[2, 1, 2]).shape()),
        "tile_more_dims_values" => rep(&tile(&row(&[1, 2]), &[2, 1, 2])),
        "tile_fewer_reps" => rep(&tile(&a(), &[2])),
        "tile_zero" => rep(&tile(&row(&[1, 2]), &[0])),
        "repeat_flat" => arr(repeat(&a(), 2, None)),
        "repeat_axis0" => arr(repeat(&a(), 2, Some(0))),
        "repeat_axis1" => arr(repeat(&a(), 2, Some(1))),
        "repeat_zero" => arr(repeat(&arange(0_i64, 3, 1).unwrap(), 0, None)),
        "repeat_axis_out_of_range" => arr(repeat(&a(), 2, Some(2))),
        "flip" => arr(flip(&a(), None)),
        "flip_axis0" => arr(flip(&a(), Some(0))),
        "flip_axis1" => arr(flip(&a(), Some(1))),
        "flip_axis_out_of_range" => arr(flip(&a(), Some(2))),
        "fliplr" => arr(fliplr(&a())),
        "fliplr_vector" => arr(fliplr(&arange(0_i64, 3, 1).unwrap())),
        "flipud" => arr(flipud(&a())),
        "flip_writes_through" => { let x = v(); let f = flip(&x, None).unwrap(); f.set(&[0], 100).unwrap(); rep(&x) },
        "roll" => arr(roll(&v(), 2, None)),
        "roll_negative" => arr(roll(&v(), -1, None)),
        "roll_more_than_length" => arr(roll(&v(), 7, None)),
        "roll_axis0" => arr(roll(&a(), 1, Some(0))),
        "roll_axis1" => arr(roll(&a(), 1, Some(1))),
        "roll_flattened" => arr(roll(&a(), 1, None)),
        "roll_axis_out_of_range" => arr(roll(&a(), 1, Some(2))),
        "take" => arr(take(&(&arange(0_i64, 10, 1).unwrap() * 2_i64), &[1, 3, 3], None)),
        "take_negative" => arr(take(&arange(0_i64, 5, 1).unwrap(), &[-1, 0], None)),
        "take_axis" => arr(take(&a(), &[2, 0], Some(1))),
        "take_flat_of_matrix" => arr(take(&a(), &[5, 0], None)),
        "take_out_of_bounds" => arr(take(&arange(0_i64, 5, 1).unwrap(), &[5], None)),
        "take_axis_out_of_range" => arr(take(&a(), &[0], Some(2))),

        // --- reductions
        "sum" => arr(a().sum(None)),
        "sum_axis0" => arr(a().sum(Some(0))),
        "sum_axis1" => arr(a().sum(Some(1))),
        "sum_negative_axis" => shape_of(cube().sum(Some(-2))),
        "sum_3d_middle" => arr(cube().sum(Some(1))),
        "sum_axis_out_of_range" => arr(a().sum(Some(2))),
        "sum_empty" => arr(zeros::<f64>(&[0]).sum(None)),
        "sum_empty_axis" => arr(zeros::<f64>(&[2, 0]).sum(Some(1))),
        "sum_transposed" => arr(a().t().sum(Some(0))),
        "prod" => arr(arange(1_i64, 6, 1).unwrap().prod(None)),
        "prod_axis" => arr((&a() + 1_i64).prod(Some(1))),
        "min" => arr(a().min(None)),
        "min_axis" => arr((&a() * &(&a() - 3_i64)).min(Some(1))),
        "max" => arr(a().max(None)),
        "max_axis0" => arr(a().max(Some(0))),
        "min_empty" => arr(zeros::<f64>(&[0]).min(None)),
        "max_empty" => arr(zeros::<f64>(&[0]).max(None)),
        "argmax" => arr(row(&[3, 9, 2, 9]).argmax(None)),
        "argmin" => arr(row(&[3, 1, 2, 1]).argmin(None)),
        "argmax_axis" => arr((&a() * &(-&a() + 3_i64)).argmax(Some(1))),
        "argmin_axis0" => arr((&a() * &(-&a() + 3_i64)).argmin(Some(0))),
        "argmax_empty" => arr(zeros::<f64>(&[0]).argmax(None)),
        "mean" => arr(a().mean(None)),
        "mean_axis" => arr(a().mean(Some(0))),
        "any" => format!(
            "({}, {}, {})",
            rep(&row(&[0, 0, 1]).any(None).unwrap()),
            rep(&row(&[0, 0]).any(None).unwrap()),
            rep(&row(&[]).any(None).unwrap())
        ),
        "all" => format!(
            "({}, {}, {})",
            rep(&row(&[1, 2]).all(None).unwrap()),
            rep(&row(&[1, 0]).all(None).unwrap()),
            rep(&row(&[]).all(None).unwrap())
        ),
        "any_axis" => arr(array2(vec![vec![0_i64, 1], vec![0, 0]]).unwrap().any(Some(1))),
        "all_axis" => arr(array2(vec![vec![1_i64, 1], vec![0, 1]]).unwrap().all(Some(0))),

        // --- elementwise
        "add" => rep(&(&a() + &a())),
        "add_broadcast_row" => rep(&(&a() + &row(&[10, 20, 30]))),
        "add_broadcast_column" => rep(&(&a() + &array2(vec![vec![100_i64], vec![200]]).unwrap())),
        "add_broadcast_outer" => rep(&(&arange(0_i64, 3, 1).unwrap().reshape(&[3, 1]).unwrap() + &arange(0_i64, 2, 1).unwrap())),
        "add_scalar" => rep(&(&a() + 5_i64)),
        "sub" => rep(&(&a() - 1_i64)),
        "mul" => rep(&(&a() * &a())),
        "mul_scalar" => rep(&(&a() * 3_i64)),
        "div_float" => rep(&(&NdArray::from_values(vec![1.0, 2.0, 3.0]) / &NdArray::from_values(vec![2.0, 4.0, 8.0]))),
        "div_float_scalar" => rep(&(&NdArray::from_values(vec![1.0, 2.0]) / 4.0)),
        "rem" => rep(&(&row(&[7, 8, 9]) % &row(&[4, 3, 5]))),
        "neg" => rep(&(-&a())),
        "add_mismatch" => a().zip_with(&arange(0_i64, 4, 1).unwrap(), |x, y| x + y).map_or_else(|e| e.kind().name().to_string(), |r| rep(&r)),
        "add_transposed" => rep(&(&a().t() + &arange(0_i64, 2, 1).unwrap())),
        "equal" => arr(a().equal(&row(&[0, 9, 2]))),
        "not_equal" => arr(a().not_equal(&full(&[1], 3_i64))),
        "less" => arr(a().less(&array2(vec![vec![1_i64], vec![4]]).unwrap())),
        "less_equal" => arr(a().less_equal(&full(&[1], 2_i64))),
        "greater" => arr(a().greater(&full(&[1], 2_i64))),
        "greater_equal" => arr(a().greater_equal(&row(&[0, 5, 9]))),
        "compare_mismatch" => arr(a().less(&arange(0_i64, 4, 1).unwrap())),
        "astype_float" => arr(a().astype::<f64>()),
        "astype_int_truncates" => arr(NdArray::from_values(vec![1.5_f64, -1.5, 2.9]).astype::<i64>()),
        "astype_int_to_u8" => arr(row(&[1, 2, 255]).astype::<u8>()),
        "item" => row(&[5]).reshape(&[1, 1]).unwrap().item().unwrap().to_string(),
        "item_many" => row(&[0, 1]).item().map_or_else(|e| e.kind().name().to_string(), |x| x.to_string()),
        "equality_of_arrays" => b(a() == a().copy()),
        "len" => a().len().unwrap().to_string(),
        "len_scalar" => row(&[5]).reshape(&[]).unwrap().len().map_or_else(|e| e.kind().name().to_string(), |n| n.to_string()),

        // --- creation, more
        "logspace" => rep(&logspace(0.0, 2.0, 3, true, 10.0)),
        "logspace_base2" => rep(&logspace(0.0, 3.0, 4, true, 2.0)),
        "geomspace" => arr(geomspace(1.0, 1000.0, 4, true)),
        "geomspace_negative" => arr(geomspace(-1.0, -1000.0, 4, true)),
        "geomspace_no_endpoint" => arr(geomspace(1.0, 8.0, 3, false)),
        "geomspace_zero" => arr(geomspace(0.0, 10.0, 3, true)),
        "fromfunction" => rep(&fromfunction(&[2, 3], |ix| (ix[0] * 10 + ix[1]) as i64)),
        "diagflat" => arr(diagflat(&a().slice(&[all(), Idx::range(0, 2)]).unwrap(), 0)),
        "diagflat_k" => arr(diagflat(&row(&[1, 2]), 1)),
        "vander" => arr(vander(&row(&[1, 2, 3]), None, false)),
        "vander_increasing" => arr(vander(&row(&[1, 2, 3]), None, true)),
        "vander_columns" => arr(vander(&row(&[2, 3]), Some(4), false)),
        "vander_matrix" => arr(vander(&zeros::<f64>(&[2, 2]), None, false)),

        // --- indexing, more
        "nonzero" => arrays_tuple(nonzero(&array2(vec![vec![0_i64, 1, 0], vec![2, 0, 3]]).unwrap())),
        "nonzero_vector" => arrays_tuple(nonzero(&row(&[0, 5, 0, 6]))),
        "nonzero_scalar" => arrays_tuple(nonzero(&row(&[3]).reshape(&[]).unwrap())),
        "argwhere" => rep(&argwhere(&array2(vec![vec![0_i64, 1, 0], vec![2, 0, 3]]).unwrap())),
        "argwhere_none" => rep(&argwhere(&zeros::<f64>(&[2, 2]))),
        "where" => arr(r#where(&a().greater(&full(&[1], 2)).unwrap(), &a(), &-&a())),
        "where_broadcast" => arr(r#where(&a().greater(&full(&[1], 2)).unwrap(), &a(), &row(&[100, 200, 300]))),
        "where_scalar_branches" => arr(r#where(&a().greater(&full(&[1], 2)).unwrap(), &row(&[1]), &row(&[0]))),
        "where_mismatch" => arr(r#where(&a().greater(&full(&[1], 2)).unwrap(), &a(), &arange(0_i64, 4, 1).unwrap())),
        "indices" => rep(&indices(&[2, 3])),
        "indices_one" => rep(&indices(&[3])),
        "tril_indices" => pair(&tril_indices(3, 0, None)),
        "tril_indices_k" => pair(&tril_indices(3, -1, None)),
        "triu_indices" => pair(&triu_indices(3, 0, None)),
        "triu_indices_k_m" => pair(&triu_indices(3, 1, Some(4))),
        "tril_indices_from" => tril_indices_from(&a(), 0).map_or_else(|e| fail(&e), |p| pair(&p)),
        "triu_indices_from_bad" => triu_indices_from(&cube(), 0).map_or_else(|e| fail(&e), |p| pair(&p)),
        "diag_indices" => arrays_tuple(Ok(diag_indices(3, 2))),
        "diag_indices_3d" => arrays_tuple(Ok(diag_indices(2, 3))),
        "compress" => arr(compress(&[true, false, true], &a(), Some(1))),
        "compress_flat" => arr(compress(&[false, true, true], &a(), None)),
        "compress_axis0" => arr(compress(&[false, true], &a(), Some(0))),
        "unravel_index" => arrays_tuple(unravel_index(&[5, 7], &[2, 4])),
        "unravel_index_out_of_bounds" => arrays_tuple(unravel_index(&[8], &[2, 4])),
        "ravel_multi_index" => arr(ravel_multi_index(&[&[1, 1], &[1, 3]], &[2, 4])),
        "ravel_multi_index_bad" => arr(ravel_multi_index(&[&[2], &[0]], &[2, 4])),
        "take_along_axis" => arr(take_along_axis(&a(), &array2(vec![vec![2_usize], vec![0]]).unwrap(), 1)),
        "take_along_axis_argsort" => {
            let m = array2(vec![vec![3_i64, 1, 2], vec![9, 7, 8]]).unwrap();
            arr(take_along_axis(&m, &m.argsort(1).unwrap(), 1))
        },
        "take_along_axis_oob" => arr(take_along_axis(&a(), &array2(vec![vec![3_usize], vec![0]]).unwrap(), 1)),
        "put" => { let m = a().copy(); m.put(&[0, 5], &[90, 95]).unwrap(); rep(&m) },
        "put_repeats_values" => { let m = a().copy(); m.put(&[0, 1, 2, 3], &[7, 8]).unwrap(); rep(&m) },
        "put_negative" => { let m = a().copy(); m.put(&[-1], &[0]).unwrap(); rep(&m) },
        "put_out_of_bounds" => { let m = a().copy(); m.put(&[6], &[0]).map_or_else(|e| fail(&e), |()| rep(&m)) },
        "put_on_view" => { let m = a(); m.t().put(&[1], &[50]).unwrap(); rep(&m) },
        "putmask" => {
            let m = a().copy();
            let mask = m.greater(&full(&[1], 3)).unwrap();
            m.putmask(&mask, &[-1, -2]).unwrap();
            rep(&m)
        },
        "fill_diagonal" => { let m = m3(); m.fill_diagonal(0, false).unwrap(); rep(&m) },
        "fill_diagonal_wide" => { let m = a(); m.fill_diagonal(-1, false).unwrap(); rep(&m) },

        // --- manipulation, more
        "delete_flat" => arr(delete(&a(), &[1, 4], None)),
        "delete_axis" => arr(delete(&a(), &[1], Some(1))),
        "delete_negative" => arr(delete(&a(), &[-1], Some(0))),
        "delete_out_of_bounds" => arr(delete(&a(), &[3], Some(1))),
        "delete_repeated" => arr(delete(&v(), &[1, 1, 3], None)),
        "insert_flat" => arr(insert(&arange(0_i64, 4, 1).unwrap(), 2, &row(&[90, 91]), None)),
        "insert_scalar" => arr(insert(&arange(0_i64, 4, 1).unwrap(), 1, &row(&[9]).reshape(&[]).unwrap(), None)),
        "insert_end" => arr(insert(&arange(0_i64, 4, 1).unwrap(), 4, &row(&[9]).reshape(&[]).unwrap(), None)),
        "insert_negative" => arr(insert(&arange(0_i64, 4, 1).unwrap(), -1, &row(&[9]).reshape(&[]).unwrap(), None)),
        "insert_axis" => arr(insert(&a(), 1, &row(&[50]).reshape(&[]).unwrap(), Some(1))),
        "insert_axis_row" => arr(insert(&a(), 1, &row(&[7, 8, 9]), Some(0))),
        "insert_axis_column" => arr(insert(&a(), 2, &row(&[7, 8]).reshape(&[2, 1]).unwrap().t().reshape(&[2]).unwrap(), Some(1))),
        "insert_matrix_flat" => arr(insert(&a(), 2, &row(&[0]).reshape(&[]).unwrap(), None)),
        "insert_out_of_bounds" => arr(insert(&arange(0_i64, 4, 1).unwrap(), 5, &row(&[9]).reshape(&[]).unwrap(), None)),
        "rot90" => arr(rot90(&a(), 1, (0, 1))),
        "rot90_2" => arr(rot90(&a(), 2, (0, 1))),
        "rot90_3" => arr(rot90(&a(), 3, (0, 1))),
        "rot90_negative" => arr(rot90(&a(), -1, (0, 1))),
        "rot90_4" => arr(rot90(&a(), 4, (0, 1))),
        "rot90_axes" => shape_of(rot90(&cube(), 1, (1, 2))),
        "rot90_axes_values" => arr(rot90(&cube(), 1, (1, 2)).and_then(|r| r.slice(&[Idx::at(0)]))),
        "rot90_same_axes" => arr(rot90(&a(), 1, (0, 0))),
        "resize" => arr(resize(&a(), &[3, 3])),
        "resize_smaller" => arr(resize(&a(), &[2, 2])),
        "dsplit" => resize_dsplit_shape(),
        "dsplit_values" => arrs(dsplit(&arange(0_i64, 8, 1).unwrap().reshape(&[1, 2, 4]).unwrap(), 2)),
        "dsplit_matrix" => arrs(dsplit(&a(), 2)),
        "sort" => arr(sort(&row(&[3, 1, 2]), -1)),
        "sort_axis0" => arr(sort(&array2(vec![vec![3_i64, 1], vec![1, 2]]).unwrap(), 0)),
        "sort_axis1" => arr(sort(&array2(vec![vec![3_i64, 1, 2], vec![9, 7, 8]]).unwrap(), 1)),
        "sort_float" => arr(sort(&NdArray::from_values(vec![2.5_f64, -1.0, 0.0]), -1)),
        "sort_axis_out_of_range" => arr(sort(&row(&[3, 1]), 1)),
        "sort_in_place" => {
            let x = array2(vec![vec![3_i64, 1, 2], vec![9, 7, 8]]).unwrap();
            let y = x.slice(&[all(), all().by(-1)]).unwrap();
            y.sort(1).unwrap();
            rep(&x)
        },
        "argsort" => arr(argsort(&row(&[3, 1, 2]), -1)),
        "argsort_ties_stable" => arr(argsort(&row(&[2, 1, 2, 1]), -1)),
        "argsort_axis0" => arr(argsort(&array2(vec![vec![3_i64, 1], vec![1, 2]]).unwrap(), 0)),
        "searchsorted" => arr(row(&[1, 2, 2, 3]).searchsorted(&row(&[0, 2, 4]), false)),
        "searchsorted_right" => arr(row(&[1, 2, 2, 3]).searchsorted(&row(&[0, 2, 4]), true)),
        "searchsorted_2d" => arr(a().searchsorted(&row(&[1]), false)),

        // --- reductions, more
        "cumsum" => arr(v().cumsum(None)),
        "cumsum_axis0" => arr(a().cumsum(Some(0))),
        "cumsum_axis1" => arr(a().cumsum(Some(1))),
        "cumsum_flat" => arr(a().cumsum(None)),
        "cumsum_axis_out_of_range" => arr(a().cumsum(Some(2))),
        "cumsum_transposed" => arr(a().t().cumsum(Some(0))),
        "cumsum_empty" => arr(zeros::<f64>(&[0]).cumsum(None)),
        "cumprod" => arr(arange(1_i64, 6, 1).unwrap().cumprod(None)),
        "cumprod_axis" => arr((&a() + 1_i64).cumprod(Some(1))),
        "clip" => rep(&a().clip(&1, &4)),
        "clip_float" => rep(&NdArray::from_values(vec![-1.5_f64, 0.5, 9.0]).clip(&0.0, &1.0)),
        "trace" => m3().trace(0).unwrap().to_string(),
        "trace_offset" => m3().trace(1).unwrap().to_string(),
        "var" => arr(a().var(None)),
        "var_axis" => arr(a().var(Some(0))),
        "std" => arr(a().std(None)),
        "std_axis1" => arr((&a() * &a()).std(Some(1))),

        // --- the rest of creation, manipulation, indexing, sorting
        "asfortranarray" => {
            let f = asfortranarray(&a());
            format!("({}, {}, {}, {})", b(f.is_f_contiguous()), b(f.is_c_contiguous()), nested(&f.tolist()), tup(&f.strides()))
        },
        "asfortranarray_of_fortran" => {
            let m = a();
            let f = asfortranarray(&m.t());
            format!("({}, {})", b(f.is_f_contiguous()), b(f.shares_memory_with(&m)))
        },
        "fromiter" => arr(fromiter(0_i64..5, None)),
        "fromiter_count" => arr(fromiter(0_i64..10, Some(3))),
        "fromiter_short" => arr(fromiter(0_i64..3, Some(10))),
        "asarray_chkfinite" => arr(asarray_chkfinite(&NdArray::from_values(vec![1.0, 2.0]))),
        "asarray_chkfinite_nan" => arr(asarray_chkfinite(&NdArray::from_values(vec![1.0, f64::NAN]))),
        "asarray_chkfinite_inf" => arr(asarray_chkfinite(&NdArray::from_values(vec![f64::INFINITY]))),
        "require_c" => b(require(&a().t(), &[Requirement::CContiguous]).is_c_contiguous()),
        "require_f" => b(require(&a(), &[Requirement::FContiguous]).is_f_contiguous()),
        "require_noop_shares" => { let m = a(); b(require(&m, &[Requirement::CContiguous]).shares_memory_with(&m)) },
        "block_row" => arr(block(&Block::List(vec![Block::Array(&ones::<i64>(&[2, 1])), Block::Array(&zeros::<i64>(&[2, 2]))]))),
        "block_grid" => {
            let (x, y, z) = (ones::<i64>(&[1, 2]), zeros::<i64>(&[1, 1]), zeros::<i64>(&[2, 3]));
            arr(block(&Block::List(vec![
                Block::List(vec![Block::Array(&x), Block::Array(&y)]),
                Block::List(vec![Block::Array(&z)]),
            ])))
        },
        "block_vectors" => arr(block(&Block::List(vec![Block::Array(&row(&[0, 1])), Block::Array(&row(&[0, 1, 2]))]))),
        "block_column_of_vectors" => {
            let (x, y) = (row(&[0, 1]), row(&[5, 6]));
            arr(block(&Block::List(vec![Block::List(vec![Block::Array(&x)]), Block::List(vec![Block::Array(&y)])])))
        },
        "block_mismatch" => {
            let (x, y, z) = (ones::<f64>(&[1, 2]), zeros::<f64>(&[1, 1]), zeros::<f64>(&[1, 2]));
            arr(block(&Block::List(vec![
                Block::List(vec![Block::Array(&x), Block::Array(&y)]),
                Block::List(vec![Block::Array(&z)]),
            ])))
        },
        "block_single" => arr(block(&Block::Array(&row(&[0, 1, 2])))),
        "copyto" => { let d = zeros::<i64>(&[2, 3]); copyto(&d, &a()).unwrap(); rep(&d) },
        "copyto_broadcast" => { let d = zeros::<i64>(&[2, 3]); copyto(&d, &row(&[1, 2, 3])).unwrap(); rep(&d) },
        "copyto_mismatch" => { let d = zeros::<i64>(&[2, 3]); copyto(&d, &arange(0_i64, 4, 1).unwrap()).map_or_else(|e| fail(&e), |()| rep(&d)) },
        "matrix_transpose" => shape_of(matrix_transpose(&cube())),
        "matrix_transpose_values" => matrix_transpose(&cube()).unwrap().get(&[1, 2, 0]).unwrap().to_string(),
        "matrix_transpose_vector" => arr(matrix_transpose(&arange(0_i64, 3, 1).unwrap())),
        "pad_constant" => arr(pad(&row(&[1, 2, 3]), &[(2, 1)], &PadMode::Constant(0))),
        "pad_constant_value" => arr(pad(&row(&[1, 2, 3]), &[(1, 1)], &PadMode::Constant(9))),
        "pad_2d" => arr(pad(&a(), &[(1, 0), (0, 2)], &PadMode::Constant(0))),
        "pad_one_pair_for_all" => arr(pad(&a(), &[(1, 1)], &PadMode::Constant(0))),
        "pad_edge" => arr(pad(&row(&[1, 2, 3]), &[(2, 3)], &PadMode::Edge)),
        "pad_reflect" => arr(pad(&row(&[1, 2, 3]), &[(2, 3)], &PadMode::Reflect)),
        "pad_reflect_long" => arr(pad(&row(&[1, 2, 3]), &[(5, 6)], &PadMode::Reflect)),
        "pad_symmetric" => arr(pad(&row(&[1, 2, 3]), &[(4, 0)], &PadMode::Symmetric)),
        "pad_wrap" => arr(pad(&row(&[1, 2, 3]), &[(4, 4)], &PadMode::Wrap)),
        "pad_reflect_single" => arr(pad(&row(&[7]), &[(2, 2)], &PadMode::Reflect)),
        "pad_2d_reflect" => arr(pad(&a(), &[(1, 1)], &PadMode::Reflect)),
        "pad_empty_edge" => arr(pad(&row(&[]), &[(1, 1)], &PadMode::Edge)),
        "pad_wrong_widths" => arr(pad(&a(), &[(1, 1), (1, 1), (1, 1)], &PadMode::Constant(0))),
        "rollaxis" => shape_of(rollaxis(&cube(), 2, 0)),
        "rollaxis_to_end" => shape_of(rollaxis(&cube(), 0, 3)),
        "rollaxis_values" => rollaxis(&cube(), 2, 0).unwrap().get(&[3, 1, 2]).unwrap().to_string(),
        "rollaxis_noop" => shape_of(rollaxis(&cube(), 1, 1)),
        "rollaxis_negative" => shape_of(rollaxis(&cube(), -1, 0)),
        "rollaxis_bad_start" => arr(rollaxis(&cube(), 0, 5)),
        "rollaxis_bad_axis" => arr(rollaxis(&cube(), 3, 0)),
        "trim_zeros" => arr(trim_zeros(&row(&[0, 0, 1, 2, 0, 3, 0, 0]), "fb", None)),
        "trim_zeros_front" => arr(trim_zeros(&row(&[0, 0, 1, 2, 0]), "f", None)),
        "trim_zeros_back" => arr(trim_zeros(&row(&[0, 0, 1, 2, 0]), "b", None)),
        "trim_zeros_all_zero" => arr(trim_zeros(&row(&[0, 0, 0]), "fb", None)),
        "trim_zeros_2d" => arr(trim_zeros(&array2(vec![vec![0_i64, 0, 0, 0], vec![0, 1, 2, 0], vec![0, 0, 3, 0], vec![0, 0, 0, 0]]).unwrap(), "fb", None)),
        "trim_zeros_axis" => arr(trim_zeros(&array2(vec![vec![0_i64, 0, 0], vec![0, 1, 0], vec![0, 0, 0]]).unwrap(), "fb", Some(0))),
        "unstack" => arrays_tuple(unstack(&a(), 0)),
        "unstack_axis1" => arrays_tuple(unstack(&a(), 1)),
        "unstack_scalar" => arrs(unstack(&row(&[5]).reshape(&[]).unwrap(), 0)),
        "unstack_writes_through" => { let m = a(); let p = unstack(&m, 0).unwrap(); p[1].set(&[0], 99).unwrap(); rep(&m) },
        "choose" => arr(row_i(&[0, 1, 0, 1]).choose(&[&row(&[10, 11, 12, 13]), &row(&[20, 21, 22, 23])], Mode::Raise)),
        "choose_broadcast" => arr(array2(vec![vec![0_isize, 1], vec![1, 0]]).unwrap().choose(&[&row(&[1, 2]), &row(&[10, 20])], Mode::Raise)),
        "choose_invalid" => arr(row_i(&[0, 2]).choose(&[&row(&[1, 2]), &row(&[3, 4])], Mode::Raise)),
        "choose_wrap" => arr(row_i(&[0, 2, -1]).choose(&[&row(&[1, 2, 3]), &row(&[4, 5, 6])], Mode::Wrap)),
        "choose_clip" => arr(row_i(&[0, 2, -1]).choose(&[&row(&[1, 2, 3]), &row(&[4, 5, 6])], Mode::Clip)),
        "diag_indices_from" => arrays_tuple(diag_indices_from(&zeros::<f64>(&[3, 3]))),
        "diag_indices_from_not_square" => arrays_tuple(diag_indices_from(&a())),
        "diag_indices_from_vector" => arrays_tuple(diag_indices_from(&v())),
        "diagonal_free" => arr(diagonal(&a(), 1, 0, 1)),
        "diagonal_3d" => arr(diagonal(&cube(), 0, 1, 2)),
        "diagonal_3d_shape" => shape_of(diagonal(&cube(), 1, 0, 2)),
        "diagonal_negative_axes" => shape_of(diagonal(&cube(), 0, -1, -2)),
        "diagonal_same_axis" => arr(diagonal(&a(), 0, 1, 1)),
        "diagonal_vector" => arr(diagonal(&arange(0_i64, 3, 1).unwrap(), 0, 0, 1)),
        "fill_diagonal_tall" => { let m = zeros::<i64>(&[7, 3]); m.fill_diagonal(5, false).unwrap(); rep(&m) },
        "fill_diagonal_tall_wrap" => { let m = zeros::<i64>(&[7, 3]); m.fill_diagonal(5, true).unwrap(); rep(&m) },
        "fill_diagonal_3d" => { let m = zeros::<i64>(&[2, 2, 2]); m.fill_diagonal(1, false).unwrap(); rep(&m) },
        "fill_diagonal_3d_unequal" => { let m = zeros::<i64>(&[2, 2, 3]); m.fill_diagonal(1, false).map_or_else(|e| fail(&e), |()| rep(&m)) },
        "fill_diagonal_vector" => { let m = zeros::<i64>(&[3]); m.fill_diagonal(1, false).map_or_else(|e| fail(&e), |()| rep(&m)) },
        "ix_" => ix_(&[&row(&[0, 1]), &row(&[2, 4, 5])]).map_or_else(|e| fail(&e), |v| tupl(&v.iter().map(rep).collect::<Vec<_>>())),
        "ix_picks_block" => {
            let m = arange(0_i64, 30, 1).unwrap().reshape(&[5, 6]).unwrap();
            let mesh = ix_(&[&row(&[0, 2]), &row(&[1, 3])]).unwrap();
            rep(&NdArray::from_fn(&[2, 2], |ix| m.get(&[mesh[0].get(&[ix[0] as isize, 0]).unwrap() as isize, mesh[1].get(&[0, ix[1] as isize]).unwrap() as isize]).unwrap()))
        },
        "ix_not_1d" => ix_(&[&zeros::<f64>(&[2, 2])]).map_or_else(|e| fail(&e), |v| tupl(&v.iter().map(rep).collect::<Vec<_>>())),
        "mask_indices" => mask_indices(3, triu, 0).map_or_else(|e| fail(&e), |p| pair(&p)),
        "mask_indices_k" => mask_indices(3, triu, 1).map_or_else(|e| fail(&e), |p| pair(&p)),
        "mask_indices_tril" => mask_indices(3, tril, -1).map_or_else(|e| fail(&e), |p| pair(&p)),
        "place" => { let m = a().copy(); let mask = m.greater(&full(&[1], 2)).unwrap(); m.place(&mask, &[-1, -2]).unwrap(); rep(&m) },
        "place_empty_values" => { let m = a().copy(); let mask = m.greater(&full(&[1], 2)).unwrap(); m.place(&mask, &[]).map_or_else(|e| fail(&e), |()| rep(&m)) },
        "place_empty_values_no_match" => { let m = a().copy(); let mask = m.greater(&full(&[1], 20)).unwrap(); m.place(&mask, &[]).map_or_else(|e| fail(&e), |()| rep(&m)) },
        "place_size_mismatch" => { let m = a().copy(); m.place(&NdArray::from_values(vec![true]), &[1]).map_or_else(|e| fail(&e), |()| rep(&m)) },
        "put_along_axis" => { let m = a().copy(); put_along_axis(&m, &array2(vec![vec![2_isize], vec![0]]).unwrap(), &full(&[1], 99), 1).map_or_else(|e| fail(&e), |()| rep(&m)) },
        "put_along_axis_values" => {
            let m = a().copy();
            put_along_axis(&m, &array2(vec![vec![0_isize, 1], vec![2, 2]]).unwrap(), &array2(vec![vec![7_i64, 8], vec![9, 10]]).unwrap(), 1).map_or_else(|e| fail(&e), |()| rep(&m))
        },
        "put_along_axis_negative" => { let m = a().copy(); put_along_axis(&m, &array2(vec![vec![-1_isize], vec![-1]]).unwrap(), &full(&[1], 0), 1).map_or_else(|e| fail(&e), |()| rep(&m)) },
        "put_along_axis_oob" => { let m = a().copy(); put_along_axis(&m, &array2(vec![vec![3_isize], vec![0]]).unwrap(), &full(&[1], 0), 1).map_or_else(|e| fail(&e), |()| rep(&m)) },
        "take_along_axis_broadcast_rows" => arr(take_along_axis(&a(), &array2(vec![vec![1_usize, 0]]).unwrap(), 1)),
        "select" => {
            let m = a();
            let (c1, c2) = (m.less(&full(&[1], 2)).unwrap(), m.less(&full(&[1], 4)).unwrap());
            arr(select(&[&c1, &c2], &[&m, &(&m * 10_i64)], -1))
        },
        "select_broadcast" => { let m = a(); let c = m.less(&full(&[1], 2)).unwrap(); arr(select(&[&c], &[&row(&[7])], 0)) },
        "select_empty" => arr(select::<i64>(&[], &[], 0)),
        "select_mismatch" => { let m = a(); let c = m.less(&full(&[1], 2)).unwrap(); arr(select(&[&c], &[&m, &m], 0)) },
        "argmax_free_axis" => arr(argmax(&a(), Some(0))),
        "argmin_free" => arr(argmin(&a(), None)),
        "partition" => {
            let x = row(&[5, 1, 4, 2, 3, 9, 0]);
            let p = partition(&x, 3, -1).unwrap().to_vec();
            let s = sort(&x, -1).unwrap().to_vec();
            tupl(&[b(p[3] == s[3]), b(p[..3].iter().all(|&e| e <= p[3])), b(p[4..].iter().all(|&e| e >= p[3]))])
        },
        "partition_negative_kth" => { let x = row(&[5, 1, 4, 2, 3, 9, 0]); let p = partition(&x, -1, -1).unwrap().to_vec(); b(p[6] == 9) },
        "partition_axis" => {
            let x = array2(vec![vec![3_i64, 1, 2], vec![9, 7, 8]]).unwrap();
            let p = partition(&x, 1, 1).unwrap();
            let mid = p.slice(&[all(), Idx::at(1)]).unwrap();
            let lo = p.slice(&[all(), Idx::at(0)]).unwrap().less_equal(&mid).unwrap().to_vec().iter().all(|&e| e);
            let hi = p.slice(&[all(), Idx::at(2)]).unwrap().greater_equal(&mid).unwrap().to_vec().iter().all(|&e| e);
            tupl(&[rep(&mid), b(lo), b(hi)])
        },
        "partition_kth_out_of_bounds" => arr(partition(&row(&[1, 2, 3]), 3, -1)),
        "argpartition" => {
            let x = row(&[5, 1, 4, 2, 3, 9, 0]);
            let i = argpartition(&x, 3, -1).unwrap();
            let p: Vec<i64> = i.to_vec().iter().map(|&k| x.get(&[k as isize]).unwrap()).collect();
            let s = sort(&x, -1).unwrap().to_vec();
            let mut sorted_i = i.to_vec();
            sorted_i.sort_unstable();
            tupl(&[b(p[3] == s[3]), b(p[..3].iter().all(|&e| e <= p[3])), b(p[4..].iter().all(|&e| e >= p[3])), sorted_i.py_repr_list()])
        },
        "argpartition_kth_out_of_bounds" => arr(argpartition(&row(&[1, 2, 3]), -4, -1)),
        "count_nonzero" => arr(count_nonzero(&array2(vec![vec![0_i64, 1, 2], vec![0, 0, 3]]).unwrap(), None)),
        "count_nonzero_axis" => arr(count_nonzero(&array2(vec![vec![0_i64, 1, 2], vec![0, 0, 3]]).unwrap(), Some(0))),
        "count_nonzero_axis1" => arr(count_nonzero(&array2(vec![vec![0_i64, 1, 2], vec![0, 0, 3]]).unwrap(), Some(1))),
        "count_nonzero_axis_out_of_range" => arr(count_nonzero(&array2(vec![vec![0_i64, 1, 2], vec![0, 0, 3]]).unwrap(), Some(2))),
        "extract" => { let m = a(); let even = (&m % 2_i64).equal(&full(&[1], 0)).unwrap(); arr(extract(&even, &m)) },
        "extract_short_condition" => arr(extract(&NdArray::from_values(vec![true, false, true]), &a())),
        "extract_long_condition" => arr(extract(&NdArray::from_values(vec![true; 4]), &arange(0_i64, 3, 1).unwrap())),
        "flatnonzero" => rep(&flatnonzero(&array2(vec![vec![0_i64, 1], vec![2, 0]]).unwrap())),
        "lexsort" => {
            let (a1, b1) = (row(&[1, 5, 1, 4, 3, 4, 4]), row(&[9, 4, 0, 4, 0, 2, 1]));
            arr(lexsort(&[&b1, &a1], -1))
        },
        "lexsort_ties_stable" => arr(lexsort(&[&row(&[1, 1, 1])], -1)),
        "lexsort_axis0" => arr(lexsort(&[&array2(vec![vec![2_i64, 1], vec![1, 1], vec![3, 0]]).unwrap()], 0)),
        "lexsort_2d_keys" => {
            let k = array2(vec![vec![1_i64, 0, 1], vec![2, 2, 1]]).unwrap();
            let keys = unstack(&k, 0).unwrap();
            arr(lexsort(&keys.iter().collect::<Vec<_>>(), -1))
        },
        "lexsort_mismatch" => arr(lexsort(&[&row(&[1, 2]), &row(&[1, 2, 3])], -1)),
        "searchsorted_free" => arr(searchsorted(&row(&[1, 3, 5]), &row(&[3]), false)),
        "unique" => rep(&unique(&row(&[3, 1, 2, 3, 1])).values),
        "unique_all" => {
            let u = unique(&array2(vec![vec![3_i64, 1], vec![1, 2]]).unwrap());
            tupl(&[rep(&u.values), rep(&u.index), rep(&u.inverse), rep(&u.counts)])
        },
        "unique_float" => rep(&unique(&NdArray::from_values(vec![2.5_f64, 1.5, 2.5])).values),
        "unique_empty" => rep(&unique(&row(&[])).values),
        "unique_bool" => rep(&unique(&NdArray::from_values(vec![true, false, true])).values),
        "unique_index_first_occurrence" => { let u = unique(&row(&[7, 7, 7])); tupl(&[rep(&u.values), rep(&u.index)]) },
        "tolist_matrix" => nested(&a().tolist()),
        "tolist_scalar" => nested(&row(&[5]).reshape(&[]).unwrap().tolist()),
        "tolist_3d" => nested(&cube().slice(&[Idx::range(0, 1), Idx::range(0, 2), Idx::range(0, 2)]).unwrap().tolist()),
        "flags" => { let f = a().flags(); tupl(&[b(f.c_contiguous), b(f.f_contiguous)]) },
        "flags_view" => { let f = a().slice(&[all(), from(1)]).unwrap().flags(); tupl(&[b(f.c_contiguous), b(f.f_contiguous)]) },
        "flags_transposed" => { let f = a().t().flags(); tupl(&[b(f.c_contiguous), b(f.f_contiguous)]) },
        "flags_vector" => { let f = v().flags(); tupl(&[b(f.c_contiguous), b(f.f_contiguous)]) },
        "method_repeat" => arr(a().repeat(2, Some(1))),
        "method_take" => arr(a().take(&[2, 0], Some(1))),
        "method_compress" => arr(a().compress(&[true, false], Some(0))),
        "method_nonzero" => arrays_tuple(row(&[0, 3, 0, 4]).nonzero()),
        "method_choose" => arr(row_i(&[1, 0, 1]).choose(&[&row(&[1, 2, 3]), &row(&[4, 5, 6])], Mode::Raise)),
        "method_round" => rep(&NdArray::from_values(vec![0.5_f64, 1.5, 2.5, -0.5, 2.567]).round(0)),
        "method_round_decimals" => rep(&NdArray::from_values(vec![2.567_f64, 1.005, -3.14169]).round(2)),
        "method_round_negative_decimals" => rep(&NdArray::from_values(vec![1234.5_f64, 1250.0, 1350.0]).round(-2)),
        "method_resize" => arr(a().resize(&[2, 4])),
        "method_T" => nested(&a().T().tolist()),

        // --- buffers, text and files
        "frombuffer" => arr(frombuffer::<i32>(&[1, 0, 0, 0, 2, 0, 0, 0], None, 0)),
        "frombuffer_offset" => arr(frombuffer::<i32>(&[1, 0, 0, 0, 2, 0, 0, 0], None, 4)),
        "frombuffer_count" => arr(frombuffer::<i32>(&[1, 0, 0, 0, 2, 0, 0, 0], Some(1), 0)),
        "frombuffer_u8" => arr(frombuffer::<u8>(&[7, 8, 9], None, 0)),
        "frombuffer_f64" => arr(frombuffer::<f64>(&NdArray::from_values(vec![1.5_f64, -2.0]).tobytes(), None, 0)),
        "frombuffer_bool" => arr(frombuffer::<bool>(&[1, 0, 1], None, 0)),
        "frombuffer_not_multiple" => arr(frombuffer::<i32>(&[1, 0, 0, 0, 2], None, 0)),
        "frombuffer_bad_offset" => arr(frombuffer::<i32>(&[1, 0, 0, 0], None, 5)),
        "frombuffer_count_too_large" => arr(frombuffer::<i32>(&[1, 0, 0, 0], Some(2), 0)),
        "frombuffer_empty" => arr(frombuffer::<i32>(&[], None, 0)),
        "frombuffer_offset_at_end" => arr(frombuffer::<i32>(&[1, 0, 0, 0], None, 4)),
        "fromstring_floats" => arr(fromstring::<f64>("1 2 3", " ", None)),
        "fromstring_whitespace" => arr(fromstring::<f64>("1   2\n3", " ", None)),
        "fromstring_ints" => arr(fromstring::<i64>("1,2,3", ",", None)),
        "fromstring_spaces_around" => arr(fromstring::<f64>("1 , 2 ,3", ",", None)),
        "fromstring_count" => arr(fromstring::<f64>("1 2 3 4", " ", Some(2))),
        "fromstring_special" => arr(fromstring::<f64>("nan inf -inf", " ", None)),
        "fromstring_exponent" => arr(fromstring::<f64>("1e3 2.5E-2", " ", None)),
        "fromstring_empty" => arr(fromstring::<f64>("", ",", None)),
        "fromstring_binary_mode" => arr(fromstring::<u8>("abc", "", None)),
        "loadtxt" => arr(loadtxt_str::<f64>("1 2\n3 4", &LoadTxt::default())),
        "loadtxt_delimiter" => arr(loadtxt_str::<f64>("1,2\n3,4", &LoadTxt { delimiter: Some(','), ..LoadTxt::default() })),
        "loadtxt_comments" => arr(loadtxt_str::<f64>("# c\n1 2 # x\n3 4", &LoadTxt::default())),
        "loadtxt_skiprows" => arr(loadtxt_str::<f64>("h1 h2\n1 2\n3 4", &LoadTxt { skiprows: 1, ..LoadTxt::default() })),
        "loadtxt_usecols" => arr(loadtxt_str::<f64>("1 2 3\n4 5 6", &LoadTxt { usecols: Some(vec![0, 2]), ..LoadTxt::default() })),
        "loadtxt_usecols_single" => arr(loadtxt_str::<f64>("1 2 3\n4 5 6", &LoadTxt { usecols: Some(vec![1]), ..LoadTxt::default() })),
        "loadtxt_unpack" => arr(loadtxt_str::<f64>("1 2\n3 4\n5 6", &LoadTxt { unpack: true, ..LoadTxt::default() })),
        "loadtxt_single_row" => arr(loadtxt_str::<f64>("1 2 3", &LoadTxt::default())),
        "loadtxt_single_row_ndmin2" => arr(loadtxt_str::<f64>("1 2 3", &LoadTxt { ndmin: 2, ..LoadTxt::default() })),
        "loadtxt_single_column" => arr(loadtxt_str::<f64>("1\n2\n3", &LoadTxt::default())),
        "loadtxt_single_column_ndmin2" => arr(loadtxt_str::<f64>("1\n2\n3", &LoadTxt { ndmin: 2, ..LoadTxt::default() })),
        "loadtxt_scalar" => arr(loadtxt_str::<f64>("5", &LoadTxt::default())),
        "loadtxt_scalar_ndmin1" => arr(loadtxt_str::<f64>("5", &LoadTxt { ndmin: 1, ..LoadTxt::default() })),
        "loadtxt_max_rows" => arr(loadtxt_str::<f64>("1 2\n3 4\n5 6", &LoadTxt { max_rows: Some(2), ..LoadTxt::default() })),
        "loadtxt_int" => arr(loadtxt_str::<i64>("1 2\n3 4", &LoadTxt::default())),
        "loadtxt_int_rejects_float" => arr(loadtxt_str::<i64>("1.5 2", &LoadTxt::default())),
        "loadtxt_bad_token" => arr(loadtxt_str::<f64>("1 x", &LoadTxt::default())),
        "loadtxt_columns_change" => arr(loadtxt_str::<f64>("1 2 3\n4 5", &LoadTxt::default())),
        "loadtxt_empty" => shape_of(loadtxt_str::<f64>("", &LoadTxt::default())),
        "loadtxt_blank_lines" => arr(loadtxt_str::<f64>("1 2\n\n3 4\n", &LoadTxt::default())),
        "tobytes_i32" => bytes_list(&arange(0_i32, 3, 1).unwrap().tobytes()),
        "tobytes_f64" => bytes_list(&NdArray::from_values(vec![1.5_f64]).tobytes()),
        "tobytes_bool" => bytes_list(&NdArray::from_values(vec![true, false]).tobytes()),
        "tobytes_c_order_of_transposed" => bytes_list(&a().astype::<u8>().unwrap().t().tobytes()),
        "tobytes_roundtrip" => arr(frombuffer::<f64>(&NdArray::from_values(vec![1.5_f64, -2.5, 1e300]).tobytes(), None, 0)),
        "byteswap_i32" => arr(array(vec![1_i32, 256]).byteswap(false)),
        "byteswap_i16" => arr(array(vec![1_i16, -2]).byteswap(false)),
        "byteswap_u8" => arr(array(vec![1_u8, 2]).byteswap(false)),
        "byteswap_f64_twice" => arr(array(vec![1.5_f64, -2.0]).byteswap(false).and_then(|x| x.byteswap(false))),
        "byteswap_inplace" => {
            let x = array(vec![1_i32, 256]);
            let y = x.byteswap(true).unwrap();
            tupl(&[rep(&x), b(x.shares_memory_with(&y))])
        },
        "byteswap_leaves_original" => {
            let x = array(vec![1_i32, 256]);
            let y = x.byteswap(false).unwrap();
            tupl(&[rep(&x), rep(&y)])
        },
        "base_owner" => b(v().base().is_none()),
        "base_slice" => b(v().slice(&[from(1)]).unwrap().base().is_some()),
        "base_view" => b(v().view().base().is_some()),
        "base_copy" => b(v().copy().base().is_none()),
        "base_shares" => { let x = v(); b(x.slice(&[from(2)]).unwrap().base().unwrap().shares_memory_with(&x)) },
        "setflags_write_false" => { let x = v(); x.setflags(Some(false)); x.set(&[0], 9).map_or_else(|e| fail(&e), |()| rep(&x)) },
        "setflags_readonly_reads" => { let x = arange(0_i64, 3, 1).unwrap(); x.setflags(Some(false)); tupl(&[rep(&x), b(x.flags().writeable)]) },
        "setflags_view_of_readonly" => { let x = v(); x.setflags(Some(false)); let y = x.slice(&[from(1)]).unwrap(); y.set(&[0], 9).map_or_else(|e| fail(&e), |()| rep(&x)) },
        "setflags_view_taken_before" => { let x = arange(0_i64, 3, 1).unwrap(); let y = x.slice(&[from(1)]).unwrap(); x.setflags(Some(false)); y.set(&[0], 9).unwrap(); rep(&x) },
        "setflags_fill" => { let x = v(); x.setflags(Some(false)); x.fill(1).map_or_else(|e| fail(&e), |()| rep(&x)) },
        "setflags_sort" => { let x = arange(0_i64, 3, 1).unwrap().slice(&[all().by(-1)]).unwrap().copy(); x.setflags(Some(false)); x.sort(0).map_or_else(|e| fail(&e), |()| rep(&x)) },
        "setflags_put" => { let x = v(); x.setflags(Some(false)); x.put(&[0], &[5]).map_or_else(|e| fail(&e), |()| rep(&x)) },
        "setflags_restore" => { let x = arange(0_i64, 3, 1).unwrap(); x.setflags(Some(false)); x.setflags(Some(true)); x.set(&[0], 9).unwrap(); rep(&x) },
        "setflags_copy_is_writeable" => { let x = arange(0_i64, 3, 1).unwrap(); x.setflags(Some(false)); let y = x.copy(); y.set(&[0], 9).unwrap(); rep(&y) },

        "getfield_low_half" => arr(array(vec![1_i32, 65538]).getfield::<i16>(0)),
        "getfield_high_half" => arr(array(vec![1_i32, 65538]).getfield::<i16>(2)),
        "getfield_bytes" => arr(array(vec![258_i32]).getfield::<u8>(1)),
        "getfield_float_parts" => shape_of(array(vec![1.5_f64]).getfield::<f32>(4)),
        "getfield_2d_shape" => arr(a().astype::<i32>().unwrap().getfield::<i16>(0)),
        "getfield_too_far" => arr(array(vec![1_i32]).getfield::<i16>(3)),
        "getfield_too_big" => arr(array(vec![1_i16]).getfield::<i32>(0)),

        // --- mathematical functions: unary, exact
        "sqrt" => rep(&sqrt(&f(&[0.0, 1.0, 2.0, -1.0, 4.0]))),
        "floor" => rep(&floor(&xs())),
        "ceil" => rep(&ceil(&xs())),
        "trunc" => rep(&trunc(&xs())),
        "fix" => rep(&fix(&xs())),
        "rint" => rep(&rint(&xs())),
        "around" => rep(&around(&f(&[1.234, 2.345, -0.5, 0.5, 1.5]), 2)),
        "fabs" => rep(&fabs(&xs())),
        "absolute_float" => rep(&absolute(&f(&[-0.0, -2.5, 3.0]))),
        "absolute_int" => rep(&absolute(&is())),
        "absolute_int_min" => rep(&absolute(&array(vec![-128_i8]))),
        "sign_int" => rep(&sign(&is())),
        "sign_float" => rep(&sign(&f(&[-2.5, -0.0, 0.0, 3.0, f64::NAN, f64::INFINITY]))),
        "negative" => rep(&negative(&xs())),
        "positive_copies" => { let x = xs(); let y = positive(&x); y.set(&[0], 9.0).unwrap(); tupl(&[x.get(&[0]).unwrap().py_repr(), y.get(&[0]).unwrap().py_repr()]) },
        "square" => rep(&square(&xs())),
        "square_int" => rep(&square(&is())),
        "reciprocal" => rep(&reciprocal(&f(&[2.0, -4.0, 0.0, 0.5]))),
        "signbit" => rep(&signbit(&f(&[-1.0, -0.0, 0.0, 1.0, f64::NAN, -f64::NAN]))),
        "nan_to_num" => rep(&nan_to_num(&f(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.5]), 0.0, None, None)),
        "nan_to_num_values" => rep(&nan_to_num(&f(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1.5]), -1.0, Some(99.0), Some(-99.0))),
        "modf" => pair2(&modf(&f(&[-2.5, 0.0, 3.75, f64::INFINITY, f64::NEG_INFINITY]))),
        "frexp" => { let (m, e) = frexp(&f(&[0.0, 1.0, 8.0, -3.0, 0.1, 5e-324, f64::INFINITY])); tupl(&[rep(&m), rep(&e)]) },
        "ldexp" => arr(ldexp(&f(&[0.5, 1.0, -3.0]), &array(vec![3_i32, -2, 10]))),
        "ldexp_broadcast" => arr(ldexp(&array2(vec![vec![0.5_f64], vec![1.0]]).unwrap(), &array(vec![1_i32, 2, 3]))),
        "nextafter" => arr(nextafter(&f(&[1.0, 1.0, 0.0, -1.0, 5.0]), &f(&[2.0, 0.0, 1.0, 0.0, 5.0]))),
        "spacing" => rep(&spacing(&f(&[1.0, 1e10, 0.0, -1.0, 1e-310]))),

        // --- mathematical functions: binary
        "add_broadcast" => arr(add(&array2(vec![vec![1_i64], vec![2]]).unwrap(), &int(&[10, 20, 30]))),
        "subtract_arrays" => arr(subtract(&xs(), &f(&[1.0]))),
        "multiply_arrays" => arr(multiply(&xs(), &xs())),
        "divide_floats" => arr(divide(&f(&[1.0, -1.0, 0.0, 5.0]), &f(&[2.0, 0.0, 0.0, -4.0]))),
        "true_divide" => arr(true_divide(&f(&[1.0, 2.0]), &f(&[4.0, 8.0]))),
        "floor_divide_int" => arr(floor_divide(&int(&[7, -7, 7, -7, 5, 0]), &int(&[2, 2, -2, -2, 0, 3]))),
        "floor_divide_float" => arr(floor_divide(&f(&[7.5, -7.5, 7.5, -7.5, 1.0, 0.0, -0.0]), &f(&[2.0, 2.0, -2.0, -2.0, 0.0, -1.0, 3.0]))),
        "remainder_int" => arr(remainder(&int(&[7, -7, 7, -7, 5]), &int(&[3, 3, -3, -3, 0]))),
        "remainder_float" => arr(remainder(&f(&[7.5, -7.5, 7.5, -7.5, 1.0, 6.0, -6.0]), &f(&[2.0, 2.0, -2.0, -2.0, 0.0, 3.0, 3.0]))),
        "divmod_int" => divmod(&int(&[7, -7, 7, -7]), &int(&[2, 2, -2, -2])).map_or_else(|e| fail(&e), |p| pair2(&p)),
        "divmod_float" => divmod(&f(&[7.5, -7.5, 0.3]), &f(&[2.0, 2.0, 0.1])).map_or_else(|e| fail(&e), |p| pair2(&p)),
        "fmod" => arr(fmod(&f(&[7.5, -7.5, 7.5, -7.5, 1.0]), &f(&[2.0, 2.0, -2.0, -2.0, 0.0]))),
        "power_int" => arr(power_int(&int(&[2, 3, -2, 5, 0]), &int(&[3, 0, 3, 2, 0]))),
        "power_int_negative_exponent" => arr(power_int(&int(&[2, 3]), &int(&[-1, 2]))),
        "power_int_wraps" => arr(power_int(&int(&[3]), &int(&[50]))),
        "approx_power_float" => sgr(power(&f(&[2.0, 9.0, -8.0, 0.0, 2.0]), &f(&[0.5, 0.5, 3.0, 0.0, -2.0]))),
        "approx_float_power" => sgr(float_power(&f(&[2.0, 9.0, 10.0]), &f(&[0.5, -0.5, 3.0]))),
        "approx_pow_alias" => sgr(pow(&f(&[2.0, 9.0]), &f(&[3.0, 0.5]))),
        "maximum" => arr(maximum(&f(&[1.0, f64::NAN, 3.0, f64::NAN]), &f(&[2.0, 2.0, f64::NAN, f64::NAN]))),
        "minimum" => arr(minimum(&f(&[1.0, f64::NAN, 3.0, f64::NAN]), &f(&[2.0, 2.0, f64::NAN, f64::NAN]))),
        "maximum_int" => arr(maximum(&int(&[1, 5, 3]), &int(&[4, 2, 3]))),
        "fmax" => arr(fmax(&f(&[1.0, f64::NAN, 3.0, f64::NAN]), &f(&[2.0, 2.0, f64::NAN, f64::NAN]))),
        "fmin" => arr(fmin(&f(&[1.0, f64::NAN, 3.0, f64::NAN]), &f(&[2.0, 2.0, f64::NAN, f64::NAN]))),
        "approx_hypot" => sgr(hypot(&f(&[3.0, 5.0, 0.0, 1e200]), &f(&[4.0, 12.0, 0.0, 1e200]))),
        "approx_arctan2" => sgr(arctan2(&f(&[1.0, -1.0, 0.0, 0.0, -0.0]), &f(&[1.0, -1.0, -1.0, 1.0, -1.0]))),
        "approx_atan2_alias" => sgr(atan2(&f(&[1.0, -1.0]), &f(&[1.0, 1.0]))),
        "copysign" => arr(copysign(&f(&[1.0, -2.0, 3.0, 0.0]), &f(&[-1.0, 1.0, -0.0, -5.0]))),
        "heaviside" => arr(heaviside(&f(&[-2.0, 0.0, 3.0, f64::NAN]), &f(&[0.5, 0.5, 0.5, 0.5]))),
        "approx_logaddexp" => sgr(logaddexp(&f(&[0.0, 1.0, -1000.0, 1000.0, f64::INFINITY, f64::NEG_INFINITY]), &f(&[0.0, 2.0, -1000.0, 0.0, f64::INFINITY, f64::NEG_INFINITY]))),
        "approx_logaddexp2" => sgr(logaddexp2(&f(&[0.0, 1.0, -1000.0, 1000.0, f64::INFINITY]), &f(&[0.0, 2.0, -1000.0, 0.0, f64::INFINITY]))),
        "gcd" => arr(gcd(&int(&[12, -12, 0, 7, 0]), &int(&[18, 18, 5, 0, 0]))),
        "lcm" => arr(lcm(&int(&[4, -4, 0, 7, 3]), &int(&[6, 6, 5, 1, 0]))),
        "binary_mismatch" => arr(add(&xs(), &f(&[0.5, 1.0, 2.0, 10.0]))),

        // --- mathematical functions: reductions under other names, cumulative
        "amax" => arr(amax(&a(), Some(0))),
        "amin" => arr(amin(&a(), None)),
        "sum_free" => arr(sum(&a(), Some(1))),
        "prod_free" => arr(prod(&(&a() + 1_i64), Some(0))),
        "cumsum_free" => arr(cumsum(&a(), Some(1))),
        "cumprod_free" => arr(cumprod(&(&a() + 1_i64), None)),
        "clip_free" => rep(&clip(&a(), &1, &4)),
        "cumulative_sum" => arr(cumulative_sum(&arange(1_i64, 5, 1).unwrap(), None, false)),
        "cumulative_sum_initial" => arr(cumulative_sum(&arange(1_i64, 5, 1).unwrap(), None, true)),
        "cumulative_sum_axis" => arr(cumulative_sum(&a(), Some(1), true)),
        "cumulative_sum_needs_axis" => arr(cumulative_sum(&a(), None, false)),
        "cumulative_prod" => arr(cumulative_prod(&arange(1_i64, 5, 1).unwrap(), None, false)),
        "cumulative_prod_initial" => arr(cumulative_prod(&arange(1_i64, 5, 1).unwrap(), None, true)),

        // --- differences, gradients, integrals
        "diff" => arr(diff(&int(&[1, 4, 9, 16, 25]), 1, -1)),
        "diff_n2" => arr(diff(&int(&[1, 4, 9, 16, 25]), 2, -1)),
        "diff_n_too_big" => arr(diff(&int(&[1, 4, 9]), 5, -1)),
        "diff_n0" => arr(diff(&int(&[1, 4, 9]), 0, -1)),
        "diff_axis0" => arr(diff(&a(), 1, 0)),
        "diff_axis_last" => shape_of(diff(&cube(), 1, -1)),
        "diff_float" => arr(diff(&f(&[0.5, 0.75, 2.0]), 1, -1)),
        "diff_scalar" => arr(diff(&int(&[5]).reshape(&[]).unwrap(), 1, -1)),
        "diff_single" => arr(diff(&int(&[5]), 1, -1)),
        "ediff1d" => arr(ediff1d(&int(&[1, 2, 4, 7]), None, None)),
        "ediff1d_ends" => arr(ediff1d(&int(&[1, 2, 4, 7]), Some(&[99]), Some(&[-1, -2]))),
        "ediff1d_matrix" => arr(ediff1d(&a(), None, None)),
        "gradient" => list_of(gradient(&f(&[1.0, 4.0, 9.0, 16.0, 25.0]), &[], &[], 1)),
        "gradient_spacing" => list_of(gradient(&f(&[1.0, 4.0, 9.0, 16.0, 25.0]), &[Spacing::Uniform(2.0)], &[], 1)),
        "gradient_edge2" => list_of(gradient(&f(&[1.0, 4.0, 9.0, 16.0, 25.0]), &[], &[], 2)),
        "gradient_coords" => list_of(gradient(&f(&[1.0, 4.0, 9.0, 16.0]), &[Spacing::Coords(f(&[0.0, 1.0, 3.0, 4.0]))], &[], 1)),
        "gradient_coords_edge2" => list_of(gradient(&f(&[1.0, 4.0, 9.0, 16.0, 30.0]), &[Spacing::Coords(f(&[0.0, 1.0, 3.0, 4.0, 7.0]))], &[], 2)),
        "gradient_2d" => list_of(gradient(&grid(), &[], &[], 1)),
        "gradient_2d_axis" => list_of(gradient(&grid(), &[], &[1], 1)),
        "gradient_2d_spacings" => list_of(gradient(&grid(), &[Spacing::Uniform(2.0), Spacing::Uniform(0.5)], &[], 1)),
        "gradient_too_small" => list_of(gradient(&f(&[1.0]), &[], &[], 1)),
        "gradient_edge2_too_small" => list_of(gradient(&f(&[1.0, 2.0]), &[], &[], 2)),
        "gradient_bad_coords" => list_of(gradient(&f(&[1.0, 2.0, 3.0]), &[Spacing::Coords(f(&[0.0, 1.0]))], &[], 1)),
        "convolve_full" => arr(convolve(&f(&[1.0, 2.0, 3.0]), &f(&[0.0, 1.0, 0.5]), ConvolveMode::Full)),
        "convolve_same" => arr(convolve(&f(&[1.0, 2.0, 3.0]), &f(&[0.0, 1.0, 0.5]), ConvolveMode::Same)),
        "convolve_valid" => arr(convolve(&int(&[1, 2, 3, 4, 5]), &int(&[1, 1, 1]), ConvolveMode::Valid)),
        "convolve_swapped" => arr(convolve(&int(&[1, 1, 1]), &int(&[1, 2, 3, 4, 5]), ConvolveMode::Valid)),
        "convolve_same_even_kernel" => arr(convolve(&int(&[1, 2, 3, 4, 5]), &int(&[1, 1, 1, 1]), ConvolveMode::Same)),
        "convolve_same_short_first" => arr(convolve(&int(&[1, 1, 1, 1]), &int(&[1, 2, 3, 4, 5]), ConvolveMode::Same)),
        "convolve_int" => arr(convolve(&int(&[1, 2, 3]), &int(&[4, 5]), ConvolveMode::Full)),
        "convolve_empty" => arr(convolve(&f(&[]), &f(&[1.0]), ConvolveMode::Full)),
        "convolve_2d" => arr(convolve(&a(), &a(), ConvolveMode::Full)),
        "cross" => arr(cross(&int(&[1, 2, 3]), &int(&[4, 5, 6]))),
        "cross_batch" => arr(cross(&array2(vec![vec![1_i64, 0, 0], vec![0, 1, 0]]).unwrap(), &int(&[0, 0, 1]))),
        "cross_two_dim" => arr(cross(&int(&[1, 2]), &int(&[3, 4]))),
        "interp" => arr(interp(&f(&[0.0, 0.5, 1.5, 2.0, 3.0]), &f(&[0.0, 1.0, 2.0]), &f(&[0.0, 10.0, 0.0]), None, None)),
        "interp_left_right" => arr(interp(&f(&[-1.0, 5.0]), &f(&[0.0, 1.0]), &f(&[2.0, 3.0]), Some(-9.0), Some(9.0))),
        "interp_nan" => arr(interp(&f(&[f64::NAN, 0.5]), &f(&[0.0, 1.0]), &f(&[2.0, 3.0]), None, None)),
        "interp_single_point" => arr(interp(&f(&[0.0, 1.0, 2.0]), &f(&[1.0]), &f(&[7.0]), None, None)),
        "interp_length_mismatch" => arr(interp(&f(&[0.0]), &f(&[0.0, 1.0]), &f(&[1.0]), None, None)),
        "interp_empty" => arr(interp(&f(&[0.0]), &f(&[]), &f(&[]), None, None)),
        "trapezoid" => arr(trapezoid(&f(&[1.0, 2.0, 3.0, 4.0]), None, 1.0, -1)),
        "trapezoid_dx" => arr(trapezoid(&f(&[1.0, 2.0, 3.0, 4.0]), None, 0.5, -1)),
        "trapezoid_x" => arr(trapezoid(&f(&[1.0, 2.0, 3.0, 4.0]), Some(&f(&[0.0, 1.0, 3.0, 4.0])), 1.0, -1)),
        "trapezoid_axis" => arr(trapezoid(&array2(vec![vec![1.0_f64, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap(), None, 1.0, 0)),
        "trapezoid_axis1" => arr(trapezoid(&array2(vec![vec![1.0_f64, 2.0, 3.0], vec![4.0, 5.0, 6.0]]).unwrap(), None, 1.0, 1)),
        "trapezoid_single" => arr(trapezoid(&f(&[1.0]), None, 1.0, -1)),
        "unwrap" => arr(unwrap(&f(&[0.0, 3.0, 6.5, 0.2, -3.0]), None, -1, std::f64::consts::TAU)),
        "unwrap_period" => arr(unwrap(&f(&[0.0, 100.0, 260.0, 10.0]), None, -1, 360.0)),
        "unwrap_discont" => arr(unwrap(&f(&[0.0, 2.0, 4.0, 6.0]), Some(1.0), -1, std::f64::consts::TAU)),
        "unwrap_2d" => arr(unwrap(&array2(vec![vec![0.0_f64, 3.0, 6.5], vec![0.0, -3.0, -6.5]]).unwrap(), None, 1, std::f64::consts::TAU)),
        "unwrap_axis_out_of_range" => arr(unwrap(&f(&[0.0, 1.0]), None, 2, std::f64::consts::TAU)),

        // --- integers and float32 through the float functions
        "promote_sqrt_int64" => rep(&sqrt(&int(&[1, 4, 9]))),
        "promote_sqrt_uint32" => rep(&sqrt(&array(vec![1_u32, 4, 9]))),
        "approx_promote_sin_int32" => sg(&sin(&array(vec![0_i32, 1, 2]))),
        "approx_promote_exp_int64" => sg(&exp(&int(&[0, 1, -3]))),
        "approx32_promote_sin_f32" => sg32(&sin(&array(vec![0.5_f32, 1.0, 2.0]))),
        "approx32_promote_sin_uint16" => sg32(&sin(&array(vec![1_u16, 2]))),
        "approx32_promote_log_int16" => sg32(&log(&array(vec![1_i16, 10, 100]))),
        "dtype_sin_int64" => dt(&sin(&int(&[1]))),
        "dtype_sin_int32" => dt(&sin(&array(vec![1_i32]))),
        "dtype_sin_uint32" => dt(&sin(&array(vec![1_u32]))),
        "dtype_sin_int16" => dt(&sin(&array(vec![1_i16]))),
        "dtype_sin_uint16" => dt(&sin(&array(vec![1_u16]))),
        "dtype_sin_float32" => dt(&sin(&array(vec![1.0_f32]))),
        "dtype_sin_float64" => dt(&sin(&array(vec![1.0_f64]))),
        "dtype_divide_int32" => dt(&divide(&array(vec![1_i32]), &array(vec![2_i32])).unwrap()),
        "dtype_floor_int32" => dt(&floor(&array(vec![1_i32]))),
        "dtype_floor_float32" => dt(&floor(&array(vec![1.5_f32]))),
        "floor_int_unchanged" => rep(&floor(&int(&[3, -4]))),
        "ceil_int_unchanged" => rep(&ceil(&int(&[3, -4]))),
        "trunc_int_unchanged" => rep(&trunc(&int(&[3, -4]))),
        "fix_int_unchanged" => rep(&fix(&int(&[3, -4]))),
        "rint_int" => rep(&rint(&int(&[3, -4]))),
        "rint_f32_halves" => rep(&rint(&array(vec![0.5_f32, 1.5, 2.5, -0.5, -1.5])).map(|&v| f64::from(v))),
        "fabs_int" => rep(&fabs(&int(&[3, -4]))),
        "divide_ints" => arr(divide(&int(&[1, 2, 3]), &int(&[2, 2, 2]))),
        "divide_ints_by_zero" => arr(divide(&int(&[1, -1, 0]), &int(&[0, 0, 0]))),
        "approx_promote_hypot_int" => sgr(hypot(&int(&[3, 5]), &int(&[4, 12]))),
        "approx_promote_arctan2_int" => sgr(arctan2(&int(&[1, -1]), &int(&[1, 1]))),
        "promote_copysign_int" => arr(copysign(&int(&[1, 2]), &int(&[-1, 1]))),
        "promote_heaviside_int" => arr(heaviside(&int(&[-2, 0, 3]), &int(&[1, 1, 1]))),
        "approx_promote_sinc_int" => sg(&sinc(&int(&[0, 1, 2]))),
        "approx_promote_i0_int" => sg(&i0(&int(&[0, 1, 2]))),
        "approx_promote_float_power_int" => sgr(float_power(&int(&[2, 3]), &int(&[3, 2]))),
        "approx_promote_logaddexp_int" => sgr(logaddexp(&int(&[1, 2]), &int(&[1, 3]))),
        "promote_modf_int" => pair2(&modf(&int(&[3, -4]))),
        "promote_frexp_int" => { let (m, e) = frexp(&int(&[8, -3])); tupl(&[rep(&m), rep(&e)]) },
        "promote_spacing_int" => rep(&spacing(&int(&[1, 2]))),
        "promote_nextafter_int" => arr(nextafter(&int(&[1, 2]), &int(&[2, 1]))),
        "promote_ldexp_int" => arr(ldexp(&int(&[1, 3]), &array(vec![2_i32, 3]))),

        // --- str
        "str_vector" => arange(0_i64, 5, 1).unwrap().to_string().py_repr(),
        "str_matrix" => a().to_string().py_repr(),
        "str_matrix_widths" => array2(vec![vec![1_i64, 200], vec![30, 4]]).unwrap().to_string().py_repr(),
        "str_3d" => arange(0_i64, 8, 1).unwrap().reshape(&[2, 2, 2]).unwrap().to_string().py_repr(),
        "str_negative" => row(&[-1, 10, 2]).to_string().py_repr(),
        "str_bool" => NdArray::from_values(vec![true, false]).to_string().replace("true", "True").replace("false", "False").py_repr(),
        "str_scalar" => row(&[7]).reshape(&[]).unwrap().to_string().py_repr(),
        "str_transposed" => a().t().to_string().py_repr(),
    ];
    all.extend(approx_unary());
    all
}

fn resize_dsplit_shape() -> String {
    dsplit(&cube(), 2).map_or_else(|e| fail(&e), |v| tup(v[1].shape()))
}

type Unary = (
    &'static str,
    fn(&NdArray<f64>) -> NdArray<f64>,
    fn() -> NdArray<f64>,
);

fn approx_unary() -> Vec<Case> {
    let table: Vec<Unary> = vec![
        ("approx_sin", sin, xs),
        ("approx_cos", cos, xs),
        ("approx_tan", tan, xs),
        ("approx_arcsin", arcsin, us),
        ("approx_arccos", arccos, us),
        ("approx_arctan", arctan, xs),
        ("approx_sinh", sinh, xs),
        ("approx_cosh", cosh, xs),
        ("approx_tanh", tanh, xs),
        ("approx_arcsinh", arcsinh, xs),
        ("approx_arccosh", arccosh, cs),
        ("approx_arctanh", arctanh, us),
        ("approx_asin_alias", asin, us),
        ("approx_acosh_alias", acosh, cs),
        ("approx_exp", exp, es),
        ("approx_exp2", exp2, xs),
        ("approx_expm1", expm1, xs),
        ("approx_log", log, ls),
        ("approx_log2", log2, ls),
        ("approx_log10", log10, ls),
        ("approx_log1p", log1p, || f(&[-1.0, -0.5, 0.0, 1e-10, 3.0])),
        ("approx_cbrt", cbrt, xs),
        ("approx_degrees", degrees, xs),
        ("approx_radians", radians, xs),
        ("approx_rad2deg", rad2deg, xs),
        ("approx_deg2rad", deg2rad, xs),
        ("approx_sinc", sinc, xs),
        ("approx_i0", i0, || f(&[0.0, 0.5, 1.0, 5.0, -3.0, 20.0])),
    ];
    table
        .into_iter()
        .map(|(name, func, input)| {
            (
                name,
                Box::new(move || sg(&func(&input()))) as Box<dyn Fn() -> String>,
            )
        })
        .collect()
}

fn golden() -> BTreeMap<String, String> {
    include_str!("../golden/ndarray_cases.tsv")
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
fn matches_numpy() {
    let golden = golden();
    let failures: Vec<String> = all_cases()
        .iter()
        .filter_map(|(name, run)| {
            let got = run();
            let want = golden.get(*name)?;
            (&got != want).then(|| format!("{name}: NumPy gives {want}, num-rs gives {got}"))
        })
        .collect();
    assert!(
        failures.is_empty(),
        "{} case(s) differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
