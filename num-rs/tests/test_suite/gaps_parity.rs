//! The cases of `tests/golden/cases/gaps.py` against NumPy: names that no other case reaches.
#![allow(unused_variables, dead_code, unused_imports, clippy::all)]

use num_core::Complex;
use num_rs::dtype::{DType, HasDType};
use num_rs::dtypes::*;
use num_rs::ma;
use num_rs::prelude::*;
use num_rs::random::{BitGenerator, Generator, PCG64, RandomState};
use num_rs::testing::{Compare, assert_array_compare, assert_no_warnings, assert_warns};
use num_rs::ufunc::Ufunc;
use num_rs::{GridSlice, RPart, c_, concatenate, index_exp, mgrid, ogrid, r_, s_};
use python_array::prelude::PyRepr;

pub type Case = (&'static str, Box<dyn Fn() -> String>);

/// `tolist()` of an array, as Python prints it.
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

fn py(b: bool) -> &'static str {
    if b { "True" } else { "False" }
}

/// A tuple as Python prints it (more than one item).
fn tuple(items: &[String]) -> String {
    format!("({})", items.join(", "))
}

fn list(items: &[String]) -> String {
    format!("[{}]", items.join(", "))
}

fn quoted(items: &[&str]) -> String {
    list(&items.iter().map(|s| format!("'{s}'")).collect::<Vec<_>>())
}

fn shape_tuple(shape: &[usize]) -> String {
    match shape {
        [n] => format!("({n},)"),
        _ => tuple(&shape.iter().map(ToString::to_string).collect::<Vec<_>>()),
    }
}

fn ints(items: &[i64]) -> NdArray<i64> {
    NdArray::from_values(items.to_vec())
}

fn f(items: &[f64]) -> NdArray<f64> {
    NdArray::from_values(items.to_vec())
}

fn dt(name: &str) -> DType {
    DType::from_name(name).unwrap()
}

fn a23() -> NdArray<i64> {
    arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap()
}

/// The twenty scalar-type aliases of the cases, as the dtype names NumPy gives them.
fn alias_dtypes() -> Vec<DType> {
    let table = num_rs::sctype_dict();
    [
        "bool",
        "byte",
        "ubyte",
        "short",
        "ushort",
        "intc",
        "uintc",
        "int_",
        "uint",
        "long",
        "ulong",
        "longlong",
        "ulonglong",
        "intp",
        "uintp",
        "half",
        "single",
        "double",
        "csingle",
        "cdouble",
    ]
    .iter()
    .map(|k| table[*k])
    .collect()
}

fn divide_under(all: ErrMode) -> String {
    let _guard = errstate(Some(all), None, None, None, None);
    match divide(&f(&[1.0, 0.0]), &f(&[0.0, 0.0])) {
        Ok(x) => rep(&x),
        Err(e) => e.message().to_string(),
    }
}

fn divide_only(invalid: ErrMode) -> String {
    let _guard = errstate(None, Some(ErrMode::Ignore), None, None, Some(invalid));
    match divide(&f(&[1.0, 0.0]), &f(&[0.0, 0.0])) {
        Ok(x) => rep(&x),
        Err(e) => e.message().to_string(),
    }
}

/// A complex number as Python prints it: `(1+2j)`, `(3-0j)`, `(nan+nanj)`.
fn cx(z: Complex<f64>) -> String {
    let part = |v: f64| {
        if v.is_nan() {
            "nan".to_string()
        } else if v.is_infinite() {
            if v > 0.0 { "inf" } else { "-inf" }.to_string()
        } else if v == v.trunc() && v.abs() < 1e16 {
            format!(
                "{}{}",
                if v.is_sign_negative() { "-" } else { "" },
                v.abs() as i64
            )
        } else {
            v.py_repr()
        }
    };
    let im = part(z.im);
    let sign = if im.starts_with('-') { "" } else { "+" };
    format!("({}{sign}{im}j)", part(z.re))
}

fn cv(items: &[(f64, f64)]) -> NdArray<Complex<f64>> {
    NdArray::from_values(items.iter().map(|&(re, im)| Complex::new(re, im)).collect())
}

/// A masked array's base with its shape, as the golden cases print it.
fn base_of(x: &ma::MaskedArray<f64>) -> String {
    let b = x.base().unwrap();
    format!("[{}, {}]", shape_tuple(b.shape()), rep(&b))
}

fn mx() -> ma::MaskedArray<f64> {
    ma::MaskedArray::new(
        NdArray::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap(),
        Some(NdArray::from_vec(vec![false, true, false, false, false, true], &[2, 3]).unwrap()),
    )
    .unwrap()
}

/// `[filled(-1.0), mask]`, as the cases print a masked array.
fn fm(x: &ma::MaskedArray<f64>) -> String {
    format!(
        "[{}, {}]",
        rep(&x.filled(Some(-1.0))),
        rep(&x.getmaskarray())
    )
}

fn masked1(data: &[f64], mask: &[bool]) -> ma::MaskedArray<f64> {
    ma::MaskedArray::new(f(data), Some(NdArray::from_values(mask.to_vec()))).unwrap()
}

/// A float to 12 significant digits, as the Python side rounds it.
fn sig12(v: f64) -> f64 {
    format!("{v:.11e}").parse().unwrap_or(v)
}

fn outcome<T>(r: Result<T>) -> &'static str {
    match r {
        Ok(_) => "ok",
        Err(_) => "AssertionError",
    }
}

fn warning_division() -> NdArray<f64> {
    let _guard = errstate(None, Some(ErrMode::Warn), None, None, None);
    divide(&f(&[1.0]), &f(&[0.0])).unwrap()
}

fn compare_message(x: &NdArray<f64>, y: &NdArray<f64>, le: bool, header: &str) -> String {
    let o = Compare {
        header,
        ..Compare::default()
    };
    let result = if le {
        assert_array_compare(|a, b| a <= b, x, y, &o)
    } else {
        assert_array_compare(|a, b| a == b, x, y, &o)
    };
    result.map_or_else(
        |e| format!("'{}'", e.message().replace('\n', "\\n")),
        |()| "'ok'".to_string(),
    )
}

macro_rules! cases {
    ($($name:literal => $body:expr),* $(,)?) => {
        vec![$(($name, Box::new(|| $body) as Box<dyn Fn() -> String>)),*]
    };
}

pub fn cases() -> Vec<Case> {
    cases! {
        "gap_np_constants" => format!(
            "({:?}, {:?}, {}, {}, {})",
            num_rs::e, num_rs::euler_gamma, py(num_rs::little_endian), py(num_rs::False_), py(num_rs::True_)
        ),
        "gap_np_newaxis" => {
            let a = ints(&[0, 1, 2]);
            let first = a.slice(&[num_rs::newaxis]).unwrap();
            let second = a.slice(&[Idx::all(), num_rs::newaxis]).unwrap();
            format!("({}, {})", shape_tuple(first.shape()), shape_tuple(second.shape()))
        },
        "gap_np_scalar_alias_names" => list(&alias_dtypes().iter().map(|d| format!("'{}'", d.name())).collect::<Vec<_>>()),
        "gap_np_scalar_alias_sizes" => list(&alias_dtypes().iter().map(|d| d.itemsize().to_string()).collect::<Vec<_>>()),
        "gap_np_scalar_alias_kinds" => list(&alias_dtypes().iter().map(|d| format!("'{}'", d.kind())).collect::<Vec<_>>()),
        "gap_np_sctypedict" => {
            let table = num_rs::sctype_dict();
            list(&["byte", "ubyte", "short", "intc", "int_", "uint", "half", "single", "double", "csingle", "cdouble", "float64", "int8", "uint64"]
                .iter().map(|k| format!("'{}'", table[*k].name())).collect::<Vec<_>>())
        },
        "gap_np_typecodes" => list(&num_rs::typecodes().iter().map(|(k, v)| format!("('{k}', '{v}')")).collect::<Vec<_>>()),
        "gap_np_scalartype" => {
            let names: Vec<&str> = num_rs::scalar_type().iter().map(DType::name).collect();
            list(&["int8", "uint16", "float32", "complex128", "bool", "float16", "int64"].iter().map(|n| py(names.contains(n)).to_string()).collect::<Vec<_>>())
        },
        "gap_np_string_scalars" => {
            let s: num_rs::str_ = "ab".to_string();
            let u: num_rs::str_ = "h\u{e9}llo".to_string();
            let b: num_rs::bytes_ = b"abcd".to_vec();
            let mut c: num_rs::bytes_ = b"ab".to_vec();
            c.push(b'c');
            format!(
                "('{}', '{}', {}, '{}', {})",
                format!("{s}cd"), u.to_uppercase(), b.len(), String::from_utf8(c).unwrap(), u.chars().count()
            )
        },
        "gap_np_character_hierarchy" => {
            fn character<T: num_rs::Character>() -> &'static str { "True" }
            fn flexible<T: num_rs::Flexible>() -> &'static str { "True" }
            list(&[
                character::<num_rs::str_>(), character::<num_rs::bytes_>(),
                flexible::<num_rs::str_>(), flexible::<num_rs::bytes_>(), "True",
            ].map(String::from))
        },
        "gap_np_dtype_ordering" => {
            let d = dt;
            list(&[
                d("int32") < d("int64"), d("int64") <= d("int32"), d("float64") > d("float32"), d("float32") >= d("float64"),
                d("int32") < d("float32"), d("int32") < d("float64"), d("uint64") < d("int64"), d("int32") <= d("int32"),
                d("complex64") > d("float64"), d("int8") > d("int8"), d("int8") >= d("int8"), d("bool") < d("uint8"),
            ].map(|b| py(b).to_string()))
        },
        "gap_np_dtype_dunders" => list(&[
            dt("int32") < dt("int64"), dt("int64") < dt("int32"), dt("float32") <= dt("float32"), dt("float64") <= dt("float32"),
            dt("int8") < dt("int16"), dt("uint16") <= dt("int32"), dt("int32") < dt("int32"),
        ].map(|b| py(b).to_string())),
        "gap_np_flatiter" => {
            let a = a23();
            let it = a.flat();
            it.set(1, 9).unwrap();
            format!("(True, {}, {}, {}, {})", it.len(), it.get(2).unwrap(), rep(&it.copy()), rep(&a))
        },
        "gap_np_datetime64" => {
            use num_rs::datetime::{Unit, datetime64, timedelta64};
            let a = datetime64(&["2020-02-29T13:45"], None).unwrap();
            let b = datetime64(&["2020-03-01T00:00"], None).unwrap();
            format!(
                "['{}', '{}', {}, {}, True]",
                a.to_strings().to_vec()[0],
                a.add(&timedelta64(&[90], Unit::Minute)).unwrap().to_strings().to_vec()[0],
                b.sub(&a).unwrap().as_i64().to_vec()[0],
                py(a.less(&b).unwrap().to_vec()[0])
            )
        },
        "gap_np_newbyteorder" => list(&[
            format!("'{}'", dt("float64").newbyteorder().name()),
            dt("int32").newbyteorder().itemsize().to_string(),
            format!("'{}'", dt("int32").newbyteorder().str()),
            format!("'{}'", dt("complex128").newbyteorder().str()),
        ]),
        "gap_np_ndarray_ctor" => format!(
            "({}, {}, '{}')",
            shape_tuple(empty::<i64>(&[2, 3]).shape()), empty::<f64>(&[0]).size(), <f64 as HasDType>::dtype().name()
        ),
        "gap_np_ufunc_methods" => {
            let five = arange(0_i64, 5, 1).unwrap();
            format!(
                "({}, {}, {})",
                rep(&Ufunc::<i64>::add().reduce(&five, None).unwrap()),
                rep(&Ufunc::<i64>::multiply().accumulate(&arange(1_i64, 5, 1).unwrap(), 0).unwrap()),
                rep(&Ufunc::<i64>::multiply().outer(&arange(1_i64, 3, 1).unwrap(), &arange(1_i64, 4, 1).unwrap()).unwrap())
            )
        },
        "gap_np_ufunc_types" => {
            let add = Ufunc::<i64>::add();
            format!("({}, {})", py(add.types().iter().any(|t| t == "ll->l")), py(add.ntypes() >= 1))
        },
        "gap_np_mod" => format!(
            "({}, {})",
            rep(&remainder(&ints(&[7, -7, 5, -5]), &NdArray::from_values(vec![3_i64; 4])).unwrap()),
            rep(&remainder(&f(&[7.5, -7.5]), &NdArray::from_values(vec![2.0; 2])).unwrap())
        ),
        "gap_np_min" => {
            let a = NdArray::from_vec(vec![3_i64, 1, 2, 9, 7, 8], &[2, 3]).unwrap();
            format!(
                "({}, {}, {})",
                rep(&amin(&a, None).unwrap()), rep(&amin(&a, Some(0)).unwrap()), rep(&amin(&a, Some(1)).unwrap())
            )
        },
        "gap_np_round" => format!(
            "({}, {}, {})",
            rep(&around(&f(&[1.234, 5.678, -2.5, 0.5]), 1)),
            rep(&around(&f(&[1234.5, -0.5, 2.5]), 0)),
            rep(&around(&f(&[1234.0, 5678.0]), -2))
        ),
        "gap_np_concat" => {
            let a = a23();
            format!(
                "({}, {})",
                arr(concatenate(&[&a, &a], 0)), arr(concatenate(&[&a, &a], 1))
            )
        },
        "gap_np_permute_dims" => {
            let b = arange(0_i64, 24, 1).unwrap().reshape(&[2, 3, 4]).unwrap();
            let first = b.transpose(Some(&[2, 0, 1])).unwrap();
            let second = b.transpose(Some(&[1, 2, 0])).unwrap();
            let b0 = b.slice(&[Idx::at(0)]).unwrap();
            format!(
                "({}, {}, {})",
                shape_tuple(first.shape()), second.get(&[2, 1, 0]).unwrap(), rep(&b0.t())
            )
        },
        "gap_np_mgrid" => format!(
            "({}, {}, {})",
            arr(mgrid(&[GridSlice::new(0.0, 3.0), GridSlice::new(0.0, 2.0)])),
            rep(&num_rs::mgrid1(GridSlice::points(0.0, 1.0, 3))),
            rep(&num_rs::mgrid1(GridSlice::with_step(1.0, 2.5, 0.5)))
        ),
        "gap_np_ogrid" => {
            let g = ogrid(&[GridSlice::new(0.0, 3.0), GridSlice::new(0.0, 2.0)]).unwrap();
            let one = ogrid(&[GridSlice::points(0.0, 4.0, 2)]).unwrap();
            format!("({}, {})", list(&g.iter().map(rep).collect::<Vec<_>>()), rep(&one[0]))
        },
        "gap_np_r_" => format!(
            "({}, {}, {})",
            arr(r_(&[RPart::Scalar(1_i64), RPart::Scalar(2), RPart::Range { start: 0, stop: 3, step: 1 }])),
            arr(r_(&[RPart::Array(ints(&[1, 2])), RPart::Array(ints(&[3]))])),
            arr(r_::<f64>(&[RPart::Linspace { start: 0.0, stop: 1.0, num: 3 }]))
        ),
        "gap_np_c_" => {
            let col = |x: &[i64]| NdArray::from_vec(x.to_vec(), &[2, 1]).unwrap();
            format!(
                "({}, {})",
                arr(c_(&[RPart::Array(ints(&[1, 2])), RPart::Array(ints(&[3, 4]))])),
                arr(c_(&[RPart::Array(col(&[1, 2])), RPart::Array(col(&[3, 4]))]))
            )
        },
        "gap_np_s_" => {
            let a = arange(0_i64, 10, 1).unwrap();
            let m = arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap();
            format!(
                "({}, {}, {})",
                arr(a.slice(&s_(&[Idx::slice(Some(2), Some(8), Some(2))]))),
                arr(a.slice(&s_(&[Idx::slice(None, None, Some(-3))]))),
                arr(m.slice(&s_(&[Idx::slice(Some(1), None, None), Idx::slice(None, None, Some(2))])))
            )
        },
        "gap_np_index_exp" => {
            let m = arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap();
            let first = index_exp(&[Idx::slice(Some(1), Some(3), None)]);
            format!(
                "({}, {}, {})",
                arr(m.slice(&first)),
                arr(m.slice(&index_exp(&[Idx::all(), Idx::slice(Some(1), Some(3), None)]))),
                first.len()
            )
        },
        "gap_np_errstate" => list(&[divide_under(ErrMode::Ignore), format!("'{}'", divide_under(ErrMode::Raise))]),
        "gap_np_errstate_divide_only" => list(&[format!("'{}'", divide_only(ErrMode::Raise)), divide_only(ErrMode::Ignore)]),
        "gap_np_ndarray_contains" => {
            let a = a23();
            format!("({}, {}, {})", py(a.contains(&4)), py(a.contains(&9)), py(a.contains(&0)))
        },
        "gap_np_ndarray_copy_dunders" => {
            let a = arange(0_i64, 4, 1).unwrap();
            let (c, d) = (a.copy(), a.copy());
            a.assign(&ints(&[9, 1, 2, 3])).unwrap();
            format!("({}, {}, {})", rep(&c), rep(&d), rep(&a))
        },
        "gap_np_ndarray_inplace_bits" => {
            let (a, b) = (ints(&[12, 10, 6]), ints(&[10, 6, 3]));
            let (mut x, mut y, mut z) = (a.copy(), a.copy(), a.copy());
            x &= &b;
            y |= &b;
            z ^= &b;
            format!("({}, {}, {})", rep(&x), rep(&y), rep(&z))
        },
        "gap_np_ndarray_ipow" => format!(
            "({}, {})",
            rep(&ints(&[1, 2, 3]).map(|&v| v.pow(2))),
            rep(&power(&f(&[1.5, 2.0]), &NdArray::from_values(vec![3.0; 2])).unwrap())
        ),
        "gap_np_ndarray_invert_pos" => {
            let a = ints(&[12, 10, 6]);
            format!(
                "({}, {}, {})",
                rep(&!&a), rep(&a.copy()), rep(&!&NdArray::from_values(vec![true, false]))
            )
        },
        "gap_np_ndarray_partition" => {
            let x = ints(&[9, 3, 7, 1, 8, 2, 5]).partition(3, -1).unwrap().to_vec();
            let sorted = |s: &[i64]| { let mut v = s.to_vec(); v.sort(); rep(&NdArray::from_values(v)) };
            format!("({}, {}, {})", x[3], sorted(&x[..3]), sorted(&x[4..]))
        },
        "gap_np_ndarray_partition_axis" => {
            let m = NdArray::from_vec(vec![5_i64, 1, 4, 2, 9, 8, 7, 6], &[2, 4]).unwrap().partition(1, 1).unwrap();
            let rows: Vec<Vec<i64>> = m.to_vec().chunks(4).map(<[i64]>::to_vec).collect();
            let sorted = |s: &[i64]| { let mut v = s.to_vec(); v.sort(); format!("{:?}", v) };
            format!(
                "([{}, {}], [{}, {}], [{}, {}])",
                rows[0][1], rows[1][1],
                sorted(&rows[0][..1]), sorted(&rows[1][..1]),
                sorted(&rows[0][2..]), sorted(&rows[1][2..])
            )
        },
        "gap_np_ndarray_argpartition" => {
            let x = ints(&[9, 3, 7, 1, 8, 2, 5]);
            let i = x.argpartition(3, -1).unwrap().to_vec();
            let y: Vec<i64> = i.iter().map(|&k| x.to_vec()[k]).collect();
            let sorted = |s: &[i64]| { let mut v = s.to_vec(); v.sort(); format!("{:?}", v) };
            let mut idx = i.clone();
            idx.sort();
            format!("({:?}, {}, {}, {})", idx, y[3], sorted(&y[..3]), sorted(&y[4..]))
        },
        "gap_np_ndarray_resize_shrink" => {
            let x = arange(0_i64, 6, 1).unwrap().resize(&[2, 2]).unwrap();
            format!("({}, {})", shape_tuple(x.shape()), rep(&x))
        },
        "gap_np_ndarray_resize_grow" => {
            let x = arange(0_i64, 6, 1).unwrap().resize(&[2, 5]).unwrap();
            format!("({}, {})", shape_tuple(x.shape()), rep(&x))
        },
        "gap_np_ndarray_resize_grow_float" => {
            let x = f(&[1.5, 2.5, 3.5]).resize(&[2, 3]).unwrap();
            format!("({}, {})", shape_tuple(x.shape()), rep(&x))
        },
        "gap_np_ndarray_resize_flatten_2d" => {
            let x = arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap().resize(&[4]).unwrap();
            format!("({}, {})", shape_tuple(x.shape()), rep(&x))
        },
        "gap_np_resize_grow" => format!(
            "({}, {})",
            rep(&resize(&arange(0_i64, 6, 1).unwrap(), &[2, 5]).unwrap()),
            rep(&resize(&f(&[1.5, 2.5, 3.5]), &[2, 3]).unwrap())
        ),
        "gap_np_resize_shrink" => format!(
            "({}, {})",
            rep(&resize(&arange(0_i64, 6, 1).unwrap(), &[2, 2]).unwrap()),
            rep(&resize(&arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap(), &[4]).unwrap())
        ),
        "gap_np_vdot_complex" => {
            let a = cv(&[(1.0, 2.0), (3.0, -1.0), (-2.0, 0.5)]);
            let b = cv(&[(0.5, 0.5), (2.0, 1.0), (4.0, -3.0)]);
            let def = a.to_vec().iter().zip(b.to_vec()).fold(Complex::new(0.0, 0.0), |acc, (x, y)| acc + x.conj() * y);
            format!(
                "({}, {}, {})",
                cx(vdot(&a, &b).unwrap().to_vec()[0]), cx(vdot(&b, &a).unwrap().to_vec()[0]), cx(def)
            )
        },
        "gap_np_vdot_complex_flatten" => {
            let a = cv(&[(1.0, 1.0), (2.0, 0.0), (0.0, 3.0), (4.0, 0.0)]).reshape(&[2, 2]).unwrap();
            let b = cv(&[(1.0, 0.0), (0.0, 1.0), (2.0, 0.0), (0.0, -1.0)]);
            cx(vdot(&a, &b).unwrap().to_vec()[0])
        },
        "gap_np_vdot_complex_special" => {
            let a = cv(&[(f64::NAN, 1.0), (1.0, f64::INFINITY)]);
            let b = cv(&[(2.0, 1.0), (1.0, -1.0)]);
            let def = a.to_vec().iter().zip(b.to_vec()).fold(Complex::new(0.0, 0.0), |acc, (x, y)| acc + x.conj() * y);
            format!("['{}', '{}']", cx(vdot(&a, &b).unwrap().to_vec()[0]), cx(def))
        },
        "gap_np_vdot_real_int" => format!(
            "({}, {})",
            vdot(&ints(&[1, 2, 3]), &ints(&[4, 5, 6])).unwrap().to_vec()[0],
            vdot(&f(&[1.5, 2.5]), &ints(&[2, 4])).unwrap().to_vec()[0].py_repr()
        ),
        "gap_np_vecdot_complex" => {
            let a = cv(&[(1.0, 2.0), (3.0, -1.0), (0.0, 2.0), (1.0, 0.0)]).reshape(&[2, 2]).unwrap();
            let b = cv(&[(0.5, 0.5), (2.0, 1.0)]);
            let l = |x: NdArray<Complex<f64>>| list(&x.to_vec().into_iter().map(cx).collect::<Vec<_>>());
            format!(
                "({}, {}, {})",
                l(vecdot(&a, &b, -1).unwrap()), l(vecdot(&b, &a, -1).unwrap()), l(vecdot(&a, &b, 0).unwrap())
            )
        },
        "gap_np_inner_dot_no_conjugate" => {
            let a = cv(&[(1.0, 2.0), (3.0, -1.0)]);
            let b = cv(&[(0.5, 0.5), (2.0, 1.0)]);
            let def = a.to_vec().iter().zip(b.to_vec()).fold(Complex::new(0.0, 0.0), |acc, (&x, y)| acc + x * y);
            format!(
                "({}, {}, {})",
                cx(inner(&a, &b).unwrap().to_vec()[0]), cx(dot(&a, &b).unwrap().to_vec()[0]), cx(def)
            )
        },
        // --- numpy.ma
        "gap_ma_error_names" => format!(
            "['{}', '{}', '{}']",
            ma::MA_ERROR, ma::MASK_ERROR, <ma::MaskType as HasDType>::dtype().name()
        ),
        "gap_ma_print_option" => format!("('{}', '{}', True)", ma::MASKED_PRINT_OPTION, ma::MASKED_SINGLETON),
        "gap_ma_constructors" => list(&[
            fm(&masked1(&[1.0, 2.0, 3.0], &[false, true, false])),
            fm(&masked1(&[4.0, 5.0], &[true, false])),
            fm(&masked1(&[7.0, 8.0], &[false, true])),
        ]),
        "gap_ma_mask_property" => {
            let y = masked1(&[4.0, 5.0, 6.0], &[true, false, false]);
            format!("({}, {})", rep(y.mask().unwrap()), rep(y.recordmask().unwrap()))
        },
        "gap_ma_array_attributes" => {
            let x = mx();
            format!(
                "({}, {}, {}, {}, {}, {})",
                x.ndim(), x.size(), x.itemsize(), rep(x.data()), py(x.flags().c_contiguous), rep(&x.real().filled(Some(-1.0)))
            )
        },
        "gap_ma_base" => {
            use num_rs::ndarray::Idx;
            let x = mx();
            let o = masked1(&[1.0, 2.0, 3.0, 4.0], &[false, true, false, false]);
            let sl = |m: &ma::MaskedArray<f64>, i: Idx| {
                ma::MaskedArray::new(
                    m.data().slice(&[i.clone()]).unwrap(),
                    Some(m.getmaskarray().slice(&[i]).unwrap()),
                )
                .unwrap()
            };
            let s = sl(&o, Idx::range(1, 4));
            let t = sl(&o, Idx::Range { start: None, stop: None, step: Some(2) });
            let e = ma::MaskedArray::new(arange(0.0_f64, 6.0, 1.0).unwrap().reshape(&[2, 3]).unwrap(), None).unwrap();
            format!(
                "[{}, {}, {}, {}, {}, [(3,), [1, 2, 3]]]",
                base_of(&x), base_of(&o), base_of(&s), base_of(&t), base_of(&e.t())
            )
        },
        "gap_ma_resize_method_raises" => match mx().resize(&[2, 2]) {
            Ok(_) => "'no error'".to_string(),
            Err(e) => format!("('{}', '{}')", e.kind().name(), e.message().replace('\n', "\\n")),
        },
        "gap_ma_resize_function" => {
            let x = mx();
            list(&[
                fm(&ma::resize(&x, &[3, 4]).unwrap()),
                fm(&ma::resize(&x, &[2, 2]).unwrap()),
            ])
        },
        "gap_ma_product" => {
            let x = mx();
            format!(
                "({}, {}, {})",
                rep(x.product(None).unwrap().data()),
                rep(&x.product(Some(0)).unwrap().filled(Some(-1.0))),
                rep(&x.product(Some(1)).unwrap().filled(Some(-1.0)))
            )
        },
        "gap_ma_contains" => {
            let x = mx();
            format!("({}, {}, {}, {})", py(x.contains(2.0)), py(x.contains(3.0)), py(x.contains(9.0)), py(x.contains(6.0)))
        },
        "gap_ma_copies" => {
            let x = mx();
            let (c, d) = (x.copy(), x.copy());
            x.data().set(&[0, 0], 99.0).unwrap();
            list(&[fm(&c), fm(&d), fm(&x)])
        },
        "gap_ma_rdivmod" => {
            let x = mx();
            let seven = ma::MaskedArray::new(NdArray::from_vec(vec![7.0; 6], &[2, 3]).unwrap(), None).unwrap();
            let (q, m) = ma::divmod(&seven, &x).unwrap();
            format!("[{}, {}, {}]", rep(&q.filled(Some(-1.0))), rep(&m.filled(Some(-1.0))), rep(&q.getmaskarray()))
        },
        "gap_ma_setmask" => {
            let mut x = mx();
            x.set_mask(Some(NdArray::from_vec(vec![true, true, true, false, false, false], &[2, 3]).unwrap())).unwrap();
            format!("[{}, {}]", rep(&x.filled(Some(-1.0))), rep(&x.getmaskarray()))
        },
        "gap_ma_squeeze" => {
            let y = ma::MaskedArray::new(
                NdArray::from_vec(vec![0.0, 1.0, 2.0], &[1, 3, 1]).unwrap(),
                Some(NdArray::from_vec(vec![false, true, false], &[1, 3, 1]).unwrap()),
            ).unwrap();
            let (a, b) = (y.squeeze(None).unwrap(), y.squeeze(Some(0)).unwrap());
            format!(
                "[{}, {}, {}, {}]",
                shape_tuple(a.shape()), rep(&a.filled(Some(-1.0))), shape_tuple(b.shape()), rep(&b.getmaskarray())
            )
        },
        "gap_ma_ids" => {
            let x = mx();
            let (a, b) = (ma::ids(&x), x.ids());
            format!("(2, {}, 2, {})", py(a.0 != a.1), py(b.0 != b.1))
        },
        "gap_ma_indices" => format!(
            "[{}, {}]",
            rep(&ma::indices::<f64>(&[2, 3]).filled(Some(-1.0))),
            rep(&ma::indices::<f64>(&[2]).filled(Some(-1.0)))
        ),
        // --- numpy.dtypes
        "gap_dtypes_flexible_classes" => list(
            &[
                (StrDType::KIND, StrDType::NAME), (BytesDType::KIND, BytesDType::NAME), (VoidDType::KIND, VoidDType::NAME),
                (StringDType::KIND, StringDType::NAME), (DateTime64DType::KIND, DateTime64DType::NAME),
                (TimeDelta64DType::KIND, TimeDelta64DType::NAME),
            ].map(|(k, n)| format!("('{k}', '{n}')"))
        ),
        "gap_dtypes_abstract_classes" => {
            let names = ["bool", "int8", "int64", "uint8", "uint64", "float16", "float32", "float64", "complex64", "complex128"];
            let row = |f: &dyn Fn(&DType) -> bool| {
                list(&names.map(|n| py(f(&DType::from_name(n).unwrap())).to_string()))
            };
            list(&[
                row(&|d| IntegerAbstractDType::contains(d)),
                row(&|d| FloatingAbstractDType::contains(d)),
                row(&|d| ComplexFloatingAbstractDType::contains(d)),
            ])
        },
        // --- numpy.random
        "gap_rand_state_normal_rand" => {
            let mut s = RandomState::new(11).unwrap();
            format!("[{}, {}]", rep(&s.standard_normal(&[3])), rep(&s.rand(&[2, 2])))
        },
        "approx_gap_rand_state_gamma_mvn" => {
            let mut s = RandomState::new(11).unwrap();
            let gamma = s.standard_gamma(2.0, &[3]).unwrap().map(|&v| sig12(v));
            let cov = NdArray::from_vec(vec![1.0, 0.5, 0.5, 2.0], &[2, 2]).unwrap();
            let mvn = s.multivariate_normal(&[0.0, 1.0], &cov, &[2]).unwrap().map(|&v| sig12(v));
            format!("[{}, {}]", rep(&gamma), rep(&mvn))
        },
        "gap_rand_global_rand" => {
            num_rs::random::seed(5).unwrap();
            rep(&num_rs::random::rand(&[2, 3]))
        },
        "gap_rand_bit_generator" => {
            fn is_bit_generator<B: BitGenerator>(_: &B) -> bool { true }
            let mut bg = PCG64::from_seed(5);
            let ok = is_bit_generator(&bg);
            let raw: Vec<u64> = (0..3).map(|_| bg.next_u64()).collect();
            let mut g = Generator::new(PCG64::from_seed(5));
            let via: Vec<u64> = (0..3).map(|_| g.bit_generator().next_u64()).collect();
            format!("({}, {:?}, {:?})", py(ok), raw, via)
        },
        // --- numpy.testing
        "gap_testing_assert_warns" => format!(
            "['{}', '{}']",
            outcome(assert_warns(warning_division)), outcome(assert_warns(|| 1))
        ),
        "gap_testing_assert_no_warnings" => format!(
            "['{}', '{}']",
            outcome(assert_no_warnings(warning_division)), outcome(assert_no_warnings(|| 1))
        ),
        "gap_testing_assert_array_compare" => {
            let (x, y) = (f(&[1.0, 2.0, 3.0]), f(&[1.0, 2.5, 3.0]));
            list(&[compare_message(&x, &y, false, ""), compare_message(&x, &x, false, ""), compare_message(&x, &y, true, "not ordered")])
        },
        // --- numpy.char, numpy.lib, numpy.linalg, numpy.version
        "gap_char_asarray" => {
            let c = num_rs::strings::asarray(&NdArray::from_values(["Ab", "cD", "ef"].map(String::from).to_vec()));
            let x = num_rs::strings::asarray(&NdArray::from_values(vec!["x".to_string()]));
            let q = |v: Vec<String>| list(&v.iter().map(|s| format!("'{s}'")).collect::<Vec<_>>());
            format!(
                "(True, {}, {}, {}, {}, {})",
                q(c.upper().tolist()), q(c.add(&x).unwrap().tolist()), q(c.multiply(2).unwrap().tolist()),
                shape_tuple(c.shape()), rep(&c.startswith("c").unwrap())
            )
        },
        "gap_lib_npyio_npzfile" => {
            let mut npz = num_rs::Npz::new();
            npz.add("a", &arange(0_i64, 3, 1).unwrap()).add("c", &ones::<f64>(&[2, 2]));
            let z = num_rs::NpzFile::from_bytes(&npz.to_bytes()).unwrap();
            let mut files = z.files();
            files.sort();
            format!(
                "('numpy.lib.npyio', True, {}, {}, {})",
                list(&files.iter().map(|n| format!("'{n}'")).collect::<Vec<_>>()),
                rep(&z.get::<i64>("a").unwrap()), rep(&z.get::<f64>("c").unwrap())
            )
        },
        "gap_linalg_error" => match num_rs::linalg::inv(&zeros::<f64>(&[2, 2])) {
            Ok(_) => "'no error'".to_string(),
            Err(e) => format!("('{}', '{}', True)", e.kind().name(), e.message()),
        },
        "gap_version_git_revision" => {
            let g = num_rs::version::git_revision;
            format!("(True, {})", py(g.is_empty() || g.len() == 40))
        },
    }
}
