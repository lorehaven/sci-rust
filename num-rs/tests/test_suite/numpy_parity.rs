//! `num-rs` against NumPy: every case of `tests/golden/generate.py` is written out here in Rust, by name, and what it
//! gives must be what NumPy gave (`tests/golden/ndarray_cases.tsv`). A case missing on either side fails.

use std::collections::BTreeMap;

use num_core::Complex;
use num_rs::dtype::{ALL_DTYPES, Casting, DType, DTypeClass, Dt, HasDType, IsDtypeKind, ResultArg};
use num_rs::emath;
use num_rs::fft::{self as nfft, Norm};
use num_rs::linalg::{self, Eig, Lstsq, NormOrd, Qr, QrMode, Svd};
use num_rs::matlib;
use num_rs::prelude::*;
use num_rs::random::RandomState;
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

macro_rules! rows {
    ($a:ty; $($b:ty),*) => {
        vec![$(format!(
            "{},{}={}",
            <$a as HasDType>::dtype().name(),
            <$b as HasDType>::dtype().name(),
            <<$a as ResultType<$b>>::Out as HasDType>::dtype().name()
        )),*]
    };
}

fn result_type_table() -> String {
    let mut v: Vec<String> = Vec::new();
    v.extend(rows!(bool; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(i8; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(i16; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(i32; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(i64; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(u8; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(u16; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(u32; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(u64; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(f32; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    v.extend(rows!(f64; bool, i8, i16, i32, i64, u8, u16, u32, u64, f32, f64));
    format!(
        "[{}]",
        v.iter().map(|s| s.py_repr()).collect::<Vec<_>>().join(", ")
    )
}

fn typed32(a: &NdArray<f32>) -> String {
    tupl(&[
        rep(&a.map(|&v| f64::from(v))),
        format!("'{}'", a.dtype().name()),
    ])
}

fn typed<T: PyRepr + Clone + HasDType>(a: &NdArray<T>) -> String {
    tupl(&[rep(a), format!("'{}'", a.dtype().name())])
}

fn bl(items: &[bool]) -> NdArray<bool> {
    NdArray::from_values(items.to_vec())
}

fn nan_inf() -> NdArray<f64> {
    f(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, 1.5])
}

fn scalar(v: f64) -> NdArray<f64> {
    f(&[v]).reshape(&[]).unwrap()
}

fn quant(r: Result<NdArray<f64>>) -> String {
    sgr(r)
}

fn avg(r: Result<Average>, returned: bool) -> String {
    r.map_or_else(
        |e| fail(&e),
        |a| {
            if returned {
                tupl(&[rep(&a.average), rep(&a.sum_of_weights)])
            } else {
                rep(&a.average)
            }
        },
    )
}

fn hist<T: PyRepr + Clone>(r: Result<(NdArray<T>, NdArray<f64>)>) -> String {
    r.map_or_else(|e| fail(&e), |(h, e)| tupl(&[rep(&h), rep(&e)]))
}

fn hist2(r: Result<(NdArray<f64>, NdArray<f64>, NdArray<f64>)>) -> String {
    r.map_or_else(|e| fail(&e), |(h, x, y)| tupl(&[rep(&h), rep(&x), rep(&y)]))
}

fn sg_matrix(r: Result<NdArray<f64>>) -> String {
    sgr(r)
}

fn sample() -> NdArray<f64> {
    array2(vec![vec![0.0, 1.0, 2.0], vec![2.0, 1.0, 0.0]]).unwrap()
}

fn sample2_for_corr() -> NdArray<f64> {
    sample2()
}

fn sample2() -> NdArray<f64> {
    array2(vec![vec![0.0, 1.0, 2.0], vec![2.0, 1.0, 0.5]]).unwrap()
}

fn lsg(v: f64) -> f64 {
    if v.abs() < 1e-12 {
        0.0
    } else {
        format!("{v:.9e}").parse().unwrap_or(f64::NAN)
    }
}

/// Floats to 10 significant digits (and tiny ones to zero), as the `la_` cases do on the Python side.
fn la(a: &NdArray<f64>) -> String {
    rep(&a.map(|&v| lsg(v)))
}

fn lar(r: Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| fail(&e), |a| la(&a))
}

fn lac(a: &NdArray<Complex<f64>>) -> String {
    tupl(&[la(&a.map(|z| z.re)), la(&a.map(|z| z.im))])
}

fn mat(rows: &[&[f64]]) -> NdArray<f64> {
    array2(rows.iter().map(|r| r.to_vec()).collect()).unwrap()
}

fn mat_poly(rows: &[&[f64]]) -> NdArray<f64> {
    mat(rows)
}

fn mat_a() -> NdArray<f64> {
    mat(&[&[4.0, 1.0], &[2.0, 3.0]])
}
fn mat_s() -> NdArray<f64> {
    mat(&[&[4.0, 1.0], &[1.0, 3.0]])
}
fn mat_r() -> NdArray<f64> {
    mat(&[&[0.0, -1.0], &[1.0, 0.0]])
}
fn mat_m3() -> NdArray<f64> {
    mat(&[&[2.0, 0.0, 1.0], &[1.0, 3.0, 2.0], &[0.0, 1.0, 4.0]])
}
fn mat_t() -> NdArray<f64> {
    mat(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 7.0]])
}
fn mat_w() -> NdArray<f64> {
    mat(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 7.0]])
}
fn indefinite() -> NdArray<f64> {
    mat(&[&[1.0, 3.0, 0.0], &[3.0, -2.0, 1.0], &[0.0, 1.0, -4.0]])
}

fn mat_k() -> NdArray<f64> {
    mat(&[&[1.0, 2.0], &[2.0, 4.0]])
}

fn stack2(a: &NdArray<f64>, b: &NdArray<f64>) -> NdArray<f64> {
    stack(&[a, b], 0).unwrap()
}

fn svd_text(r: Result<Svd>) -> String {
    r.map_or_else(
        |e| fail(&e),
        |s| match (s.u, s.vh) {
            (Some(u), Some(vh)) => tupl(&[la(&u), la(&s.s), la(&vh)]),
            _ => la(&s.s),
        },
    )
}

fn lstsq_text(r: Result<Lstsq>) -> String {
    r.map_or_else(
        |e| fail(&e),
        |l| {
            tupl(&[
                la(&l.solution),
                la(&l.residuals),
                l.rank.to_string(),
                la(&l.singular_values),
            ])
        },
    )
}

fn cplx(r: Result<Eig>) -> String {
    r.map_or_else(|e| fail(&e), |e| tupl(&[lac(&e.values), lac(&e.vectors)]))
}

fn imat(rows: &[&[i64]]) -> NdArray<i64> {
    array2(rows.iter().map(|r| r.to_vec()).collect()).unwrap()
}

fn ein(subscripts: &str, operands: &[&NdArray<i64>]) -> String {
    arr(einsum(subscripts, operands))
}

fn path_items(path: &[Vec<usize>]) -> String {
    let items: Vec<String> = path
        .iter()
        .map(|c| {
            if c.len() == 1 {
                format!("({},)", c[0])
            } else {
                format!(
                    "({})",
                    c.iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            }
        })
        .collect();
    format!("'einsum_path', {}", items.join(", "))
}

fn path_text(r: Result<EinsumPath>) -> String {
    r.map_or_else(|e| fail(&e), |p| format!("[{}]", path_items(&p.path)))
}

fn path_both(r: Result<EinsumPath>) -> String {
    r.map_or_else(
        |e| fail(&e),
        |p| format!("([{}], {})", path_items(&p.path), p.report.py_repr()),
    )
}

fn path_report(r: Result<EinsumPath>) -> String {
    r.map_or_else(|e| fail(&e), |p| p.report.py_repr())
}

fn eps(
    subscripts: &str,
    shapes: &[&[usize]],
    optimize: Optimize,
    limit: Option<usize>,
) -> Result<EinsumPath> {
    let arrays: Vec<NdArray<f64>> = shapes.iter().map(|s| ones::<f64>(s)).collect();
    let refs: Vec<&NdArray<f64>> = arrays.iter().collect();
    einsum_path_with(subscripts, &refs, optimize, limit)
}

fn qr_pair(r: Result<Qr>) -> String {
    r.map_or_else(
        |e| fail(&e),
        |q| match (q.q, q.tau) {
            (Some(qm), _) => tupl(&[la(&qm), la(&q.r)]),
            (None, Some(tau)) => tupl(&[la(&q.r), la(&tau)]),
            (None, None) => la(&q.r),
        },
    )
}

fn pair_la(r: Result<(NdArray<f64>, NdArray<f64>)>) -> String {
    r.map_or_else(|e| fail(&e), |(a, b)| tupl(&[la(&a), la(&b)]))
}

fn series(n: usize) -> NdArray<f64> {
    const M: [f64; 5] = [1.0, 1e3, 1e-3, 1e6, 1e-6];
    NdArray::from_fn(&[n], |ix| {
        let i = ix[0];
        ((i % 13) as f64 * 0.37 - 2.1) * M[i % 5]
    })
}

fn l8(v: f64) -> f64 {
    if v.abs() < 1e-9 {
        0.0
    } else {
        format!("{v:.7e}").parse().unwrap_or(f64::NAN)
    }
}

fn xr(n: usize) -> NdArray<f64> {
    NdArray::from_fn(&[n], |ix| {
        ((ix[0] * 7) % 13) as f64 - 6.0 + 0.5 * ix[0] as f64
    })
}

fn xc(n: usize) -> NdArray<Complex<f64>> {
    NdArray::from_fn(&[n], |ix| Complex {
        re: ((ix[0] * 7) % 13) as f64 - 6.0 + 0.5 * ix[0] as f64,
        im: ((ix[0] * 5) % 11) as f64 - 5.0,
    })
}

fn xcs(n: usize, shape: &[usize]) -> NdArray<Complex<f64>> {
    xc(n)
        .reshape(&shape.iter().map(|&d| d as isize).collect::<Vec<_>>())
        .unwrap()
}

fn fz_array(a: &NdArray<Complex<f64>>) -> String {
    tupl(&[rep(&a.map(|z| l8(z.re))), rep(&a.map(|z| l8(z.im)))])
}

fn fz(r: Result<NdArray<Complex<f64>>>) -> String {
    r.map_or_else(|e| fail(&e), |a| fz_array(&a))
}

fn fr(r: Result<NdArray<f64>>) -> String {
    r.map_or_else(|e| fail(&e), |a| rep(&a.map(|&v| l8(v))))
}

fn fft_per_length() -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for n in [
        1_usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16, 17, 30, 32, 49, 64, 67, 97, 100, 101, 128,
        243,
    ] {
        let leak = |text: String| -> &'static str { Box::leak(text.into_boxed_str()) };
        cases.push((
            leak(format!("fft_complex_{n}")),
            Box::new(move || fz(nfft::fft(&xc(n), None, -1, Norm::Backward))),
        ));
        cases.push((
            leak(format!("fft_real_{n}")),
            Box::new(move || fz(nfft::fft(&xr(n), None, -1, Norm::Backward))),
        ));
        cases.push((
            leak(format!("fft_inverse_{n}")),
            Box::new(move || fz(nfft::ifft(&xc(n), None, -1, Norm::Backward))),
        ));
        cases.push((
            leak(format!("fft_rfft_{n}")),
            Box::new(move || fz(nfft::rfft(&xr(n), None, -1, Norm::Backward))),
        ));
        cases.push((
            leak(format!("fft_irfft_{n}")),
            Box::new(move || fr(nfft::irfft(&xc(n), None, -1, Norm::Backward))),
        ));
    }
    for n in [1000_usize, 1024, 4099] {
        let name: &'static str = Box::leak(format!("fft_large_{n}").into_boxed_str());
        cases.push((
            name,
            Box::new(move || {
                let x = nfft::fft(&xc(n), None, -1, Norm::Backward).unwrap();
                let head = x.slice(&[Idx::range(0, 6)]).unwrap();
                let tail = x.slice(&[Idx::slice(Some(-6), None, None)]).unwrap();
                tupl(&[fz_array(&head), fz_array(&tail)])
            }),
        ));
    }
    cases
}

fn sg12(v: f64) -> f64 {
    format!("{v:.11e}").parse().unwrap_or(f64::NAN)
}

/// A real or complex result to 12 digits (signed zeros kept), as `ce` and the `approx_` cases do.
fn roc12(r: RealOrComplex) -> String {
    match r {
        RealOrComplex::Real(a) => rep(&a.map(|&v| sg12(v))),
        RealOrComplex::Complex(a) => {
            tupl(&[rep(&a.map(|z| sg12(z.re))), rep(&a.map(|z| sg12(z.im)))])
        }
    }
}

/// The same to 10 digits with tiny values as zero, as the `la_` cases do.
fn roc_la(r: RealOrComplex) -> String {
    match r {
        RealOrComplex::Real(a) => la(&a),
        RealOrComplex::Complex(a) => lac(&a),
    }
}

fn roc_la_result(r: Result<RealOrComplex>) -> String {
    r.map_or_else(|e| fail(&e), roc_la)
}

fn list12(a: &NdArray<f64>) -> String {
    rep(&a.map(|&v| sg12(v)))
}

fn lst(a: &NdArray<f64>) -> String {
    rep(a)
}

fn pair12(p: &(NdArray<f64>, NdArray<f64>)) -> String {
    tupl(&[list12(&p.0), list12(&p.1)])
}

fn poly_p(coeffs: &[f64]) -> Poly1d {
    Poly1d::new(coeffs)
}

fn emath_x() -> NdArray<f64> {
    f(&[-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
}

fn dt_names(items: &[Dt]) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|d| format!("'{}'", DType::of(*d).name()))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn dt_table(cell: impl Fn(Dt, Dt) -> String) -> String {
    format!(
        "[{}]",
        ALL_DTYPES
            .iter()
            .map(|&a| format!(
                "[{}]",
                ALL_DTYPES
                    .iter()
                    .map(|&b| cell(a, b))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn str_list(items: Vec<String>) -> String {
    format!(
        "[{}]",
        items
            .iter()
            .map(|s| s.py_repr())
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn dt_finfo(dtype: Dt) -> String {
    let i = finfo(dtype).unwrap();
    let fields: Vec<String> = vec![
        i.bits.to_string(),
        i.eps.py_repr(),
        i.epsneg.py_repr(),
        i.max.py_repr(),
        i.min.py_repr(),
        i.tiny.py_repr(),
        i.smallest_subnormal.py_repr(),
        i.precision.to_string(),
        i.resolution.py_repr(),
        i.nmant.to_string(),
        i.nexp.to_string(),
        i.iexp.to_string(),
        i.maxexp.to_string(),
        i.minexp.to_string(),
        i.machep.to_string(),
        i.negep.to_string(),
    ];
    format!("[{}]", fields.join(", "))
}

fn dt_attribute_row(name: &str) -> String {
    let d = DType::from_name(name).unwrap();
    let descr: Vec<String> = d
        .descr()
        .iter()
        .map(|(a, b)| format!("({}, {})", a.py_repr(), b.py_repr()))
        .collect();
    format!(
        "({}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, (), {}, {}, {}, {}, {}, [{}])",
        d.name().py_repr(),
        d.kind().to_string().py_repr(),
        d.itemsize(),
        d.char().to_string().py_repr(),
        d.num(),
        d.str().py_repr(),
        d.byteorder().to_string().py_repr(),
        d.alignment(),
        b(d.isnative()),
        d.isbuiltin(),
        b(d.hasobject()),
        d.flags(),
        b(d.names().is_none()),
        b(d.fields().is_none()),
        b(d.subdtype().is_none()),
        b(d.metadata().is_none()),
        d.base().name().py_repr(),
        descr.join(", ")
    )
}

fn scalar_type_name(d: Dt) -> String {
    DType::of(d).name().to_string()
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

fn colon() -> Idx {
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
        "strides_sliced" => tup(&a().slice(&[colon(), colon().by(2)]).unwrap().strides()),
        "c_contiguous" => {
            let m = a();
            format!(
                "({}, {}, {}, {})",
                b(m.is_c_contiguous()),
                b(m.t().is_c_contiguous()),
                b(m.slice(&[colon(), colon().by(2)]).unwrap().is_c_contiguous()),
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
        "slice_column" => arr(a().slice(&[colon(), Idx::at(1)])),
        "slice_block" => arr(a().slice(&[Idx::range(0, 1), from(1)])),
        "slice_step" => arr(a().slice(&[colon(), colon().by(2)])),
        "slice_reverse" => arr(a().slice(&[colon().by(-1)])),
        "slice_reverse_both" => arr(a().slice(&[colon().by(-1), colon().by(-1)])),
        "slice_newaxis" => arr(a().slice(&[Idx::new_axis(), Idx::at(0)])),
        "slice_newaxis_end" => shape_of(a().slice(&[colon(), colon(), Idx::new_axis()])),
        "slice_ellipsis" => arr(cube().slice(&[Idx::ellipsis(), Idx::at(0)])),
        "slice_ellipsis_middle" => arr(cube().slice(&[Idx::at(0), Idx::ellipsis(), Idx::at(1)])),
        "slice_ellipsis_only" => shape_of(cube().slice(&[Idx::ellipsis()])),
        "slice_two_ellipsis" => arr(cube().slice(&[Idx::ellipsis(), Idx::ellipsis(), Idx::at(0)])),
        "slice_empty" => arr(a().slice(&[Idx::range(1, 1)])),
        "slice_empty_shape" => shape_of(a().slice(&[colon(), from(3)])),
        "slice_out_of_range_slice" => arr(a().slice(&[colon(), Idx::range(1, 100)])),
        "slice_zero_step" => arr(a().slice(&[colon().by(0)])),
        "slice_integer_out_of_bounds" => arr(a().slice(&[Idx::at(5)])),
        "slice_too_many" => arr(a().slice(&[Idx::at(0), Idx::at(0), Idx::at(0)])),
        "slice_scalar_result" => arr(a().slice(&[Idx::at(1), Idx::at(2), Idx::ellipsis()])),
        "slice_diagonal" => arr(m3().diagonal(0)),
        "slice_diagonal_k" => arr(m3().diagonal(-1)),
        "write_through_slice" => { let m = a(); m.slice(&[Idx::at(0), colon()]).unwrap().fill(9).unwrap(); rep(&m) },
        "write_through_transpose" => { let m = a(); let t = m.t(); m.set(&[0, 0], 7).unwrap(); rep(&t) },
        "write_through_reshape" => { let m = a(); let w = m.reshape(&[6]).unwrap(); w.set(&[5], 0).unwrap(); rep(&m) },
        "write_through_reversed" => { let x = v(); let w = x.slice(&[colon().by(-1)]).unwrap(); w.set(&[0], 99).unwrap(); rep(&x) },
        "assign_broadcast" => { let m = a(); m.assign_at(&[colon(), from(1)], &row(&[7, 8])).unwrap(); rep(&m) },
        "assign_scalar" => { let m = a(); m.slice(&[Idx::at(1)]).unwrap().fill(5).unwrap(); rep(&m) },
        "assign_mismatch" => { let m = a(); m.assign_at(&[colon(), from(1)], &row(&[7, 8, 9])).map_or_else(|e| e.kind().name().to_string(), |()| rep(&m)) },
        "assign_overlap" => {
            let x = v();
            let source = x.slice(&[Idx::slice(None, Some(-1), None)]).unwrap();
            x.assign_at(&[from(1)], &source).unwrap();
            rep(&x)
        },
        "copy_is_independent" => { let m = a(); let c = m.copy(); c.set(&[0, 0], 99).unwrap(); format!("({}, {})", rep(&m), rep(&c)) },
        "fill" => { let m = a(); m.slice(&[colon(), Idx::at(0)]).unwrap().fill(4).unwrap(); rep(&m) },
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
        "atleast_2d_reversed" => rep(&atleast_2d(&row(&[0, 1, 2]).slice(&[colon().by(-1)]).unwrap())),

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
        "diagflat" => arr(diagflat(&a().slice(&[colon(), Idx::range(0, 2)]).unwrap(), 0)),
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
            let y = x.slice(&[colon(), colon().by(-1)]).unwrap();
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
            let mid = p.slice(&[colon(), Idx::at(1)]).unwrap();
            let lo = p.slice(&[colon(), Idx::at(0)]).unwrap().less_equal(&mid).unwrap().to_vec().iter().all(|&e| e);
            let hi = p.slice(&[colon(), Idx::at(2)]).unwrap().greater_equal(&mid).unwrap().to_vec().iter().all(|&e| e);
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
        "flags_view" => { let f = a().slice(&[colon(), from(1)]).unwrap().flags(); tupl(&[b(f.c_contiguous), b(f.f_contiguous)]) },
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
        "setflags_sort" => { let x = arange(0_i64, 3, 1).unwrap().slice(&[colon().by(-1)]).unwrap().copy(); x.setflags(Some(false)); x.sort(0).map_or_else(|e| fail(&e), |()| rep(&x)) },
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

        // --- result types of binary operations
        "result_type_table" => result_type_table(),
        "result_type_isize_usize" => tupl(&[
            format!("'{}'", <<isize as ResultType<usize>>::Out as HasDType>::dtype().name()),
            format!("'{}'", <<isize as ResultType<i64>>::Out as HasDType>::dtype().name()),
        ]),
        "mixed_add_values" => typed(&add(&array(vec![1_i32, 2]), &f(&[0.5, 0.25])).unwrap()),
        "mixed_mul_u8_i8" => typed(&multiply(&array(vec![200_u8]), &array(vec![-2_i8])).unwrap()),
        "mixed_sub_u32_i32" => typed(&subtract(&array(vec![1_u32]), &array(vec![3_i32])).unwrap()),
        "mixed_u64_i64" => typed(&add(&array(vec![1_u64]), &array(vec![2_i64])).unwrap()),
        "mixed_f32_i16" => typed32(&add(&array(vec![0.5_f32]), &array(vec![1_i16])).unwrap()),
        "mixed_f32_i32" => typed(&add(&array(vec![0.5_f32]), &array(vec![1_i32])).unwrap()),
        "mixed_bool_int" => typed(&add(&NdArray::from_values(vec![true, false]), &array(vec![1_i8, 1])).unwrap()),
        "mixed_bool_float" => typed32(&multiply(&NdArray::from_values(vec![true, false]), &array(vec![1.5_f32, 2.5])).unwrap()),
        "mixed_divide" => typed(&divide(&array(vec![1_i32, 2]), &array(vec![4.0_f32, 8.0])).unwrap()),
        "mixed_divide_ints_dtype" => dt(&divide(&array(vec![1_i16]), &array(vec![2_i32])).unwrap()),
        "mixed_floor_divide" => typed(&floor_divide(&array(vec![7_i32, -7]), &array(vec![2_i64])).unwrap()),
        "mixed_remainder" => typed(&remainder(&f(&[7.5, -7.5]), &array(vec![2_i32])).unwrap()),
        "mixed_maximum" => typed(&maximum(&array(vec![1_i32, 5]), &f(&[2.5, 2.5])).unwrap()),
        "mixed_power" => typed(&power(&array(vec![2.0_f32, 3.0]), &array(vec![2_i64, 2])).unwrap()),
        "approx_mixed_arctan2" => { let x = arctan2(&array(vec![1_i32, -1]), &f(&[1.0, 1.0])).unwrap(); tupl(&[sg(&x), format!("'{}'", x.dtype().name())]) },
        "mixed_hypot_ints" => typed(&hypot(&array(vec![3_i32]), &array(vec![4_i16])).unwrap()),
        "mixed_where" => typed(&r#where(&NdArray::from_values(vec![true, false, true]), &array(vec![1_i32, 2, 3]), &f(&[0.5, 0.5, 0.5])).unwrap()),
        "mixed_where_u8_i8" => typed(&r#where(&NdArray::from_values(vec![true, false]), &array(vec![1_u8, 2]), &array(vec![-1_i8, -2])).unwrap()),
        "mixed_where_broadcast" => rep(&r#where(&array2(vec![vec![true], vec![false]]).unwrap(), &int(&[1, 2, 3]), &f(&[0.5])).unwrap()),
        "wrap_add_u8" => rep(&(&array(vec![200_u8, 10]) + &array(vec![100_u8, 10]))),
        "wrap_sub_u8" => rep(&(&array(vec![1_u8]) - &array(vec![2_u8]))),
        "wrap_mul_i8" => rep(&(&array(vec![100_i8]) * &array(vec![3_i8]))),
        "wrap_add_i64" => rep(&(&int(&[i64::MAX]) + &int(&[1]))),
        "wrap_add_function" => rep(&add(&array(vec![127_i8]), &array(vec![1_i8])).unwrap()),
        "wrap_negative_u8" => rep(&negative(&array(vec![1_u8, 0]))),
        "wrap_negative_i8_min" => rep(&negative(&array(vec![-128_i8]))),
        "operator_slash_ints" => rep(&(&int(&[1, -1, 0]) / &int(&[0, 0, 0]))),
        "operator_slash_ints_dtype" => typed(&(&array(vec![1_i32, 2]) / &array(vec![2_i32, 2]))),
        "operator_slash_int_scalar" => typed(&(&array(vec![1_i32, 2]) / 2_i32)),
        "operator_percent_ints_zero" => rep(&(&int(&[7, -7, 5]) % &int(&[3, 3, 0]))),
        "operator_percent_negative_divisor" => rep(&(&int(&[7, -7]) % &int(&[-3, -3]))),
        "operator_mixed_add" => typed(&(&array(vec![1_i32, 2]) + &f(&[0.5, 0.5]))),

        // --- logic functions
        "equal_mixed" => arr(equal(&array(vec![1_i32, 2, 3]), &f(&[1.0, 2.5, 3.0]))),
        "not_equal_fn" => arr(not_equal(&int(&[1, 2, 3]), &int(&[1, 0, 3]))),
        "less_fn" => arr(less(&array2(vec![vec![1_i64], vec![4]]).unwrap(), &int(&[1, 3, 5]))),
        "less_equal_fn" => arr(less_equal(&f(&[1.0, 2.0, f64::NAN]), &f(&[1.0, 1.0, 1.0]))),
        "greater_fn" => arr(greater(&int(&[1, 2, 3]), &f(&[0.5]))),
        "greater_equal_fn" => arr(greater_equal(&array(vec![1_u8, 2, 3]), &array(vec![2_i8]))),
        "compare_u8_negative" => arr(less(&array(vec![-1_i8]), &array(vec![255_u8]))),
        "equal_nan" => arr(equal(&f(&[f64::NAN, 1.0]), &f(&[f64::NAN, 1.0]))),
        "compare_shape_mismatch" => arr(equal(&arange(0_i64, 3, 1).unwrap(), &arange(0_i64, 4, 1).unwrap())),
        "logical_and" => arr(logical_and(&int(&[0, 1, 2, 0]), &int(&[1, 1, 0, 0]))),
        "logical_or" => arr(logical_or(&f(&[0.0, 1.5, 0.0]), &int(&[0, 0, 3]))),
        "logical_xor" => arr(logical_xor(&bl(&[true, true, false]), &int(&[1, 0, 0]))),
        "logical_not" => rep(&logical_not(&f(&[0.0, 2.0, -0.0, f64::NAN]))),
        "logical_and_broadcast" => arr(logical_and(&array2(vec![vec![1_i64], vec![0]]).unwrap(), &int(&[1, 0, 1]))),
        "isnan_fn" => rep(&isnan(&nan_inf())),
        "isnan_int" => rep(&isnan(&int(&[1, 2]))),
        "isinf_fn" => rep(&isinf(&nan_inf())),
        "isfinite_fn" => rep(&isfinite(&nan_inf())),
        "isposinf_fn" => rep(&isposinf(&f(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0]))),
        "isneginf_fn" => rep(&isneginf(&f(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0]))),
        "isfinite_int" => rep(&isfinite(&int(&[1, 2]))),
        "isclose" => arr(isclose(&f(&[1.0, 1.0, 1e10, 1e-9]), &f(&[1.00001, 1.001, 1.00001e10, 0.0]), 1e-5, 1e-8, false)),
        "isclose_tolerances" => arr(isclose(&f(&[1.0, 2.0]), &f(&[1.1, 2.5]), 0.1, 0.0, false)),
        "isclose_atol" => arr(isclose(&f(&[0.0, 1e-9]), &f(&[1e-9, 0.0]), 0.0, 1e-8, false)),
        "isclose_inf" => arr(isclose(&f(&[f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY]), &f(&[f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY, 1e308]), 1e-5, 1e-8, false)),
        "isclose_nan" => arr(isclose(&f(&[f64::NAN, f64::NAN, 1.0]), &f(&[f64::NAN, 1.0, f64::NAN]), 1e-5, 1e-8, false)),
        "isclose_equal_nan" => arr(isclose(&f(&[f64::NAN, f64::NAN, 1.0]), &f(&[f64::NAN, 1.0, f64::NAN]), 1e-5, 1e-8, true)),
        "isclose_int" => arr(isclose(&int(&[1, 2, 3]), &int(&[1, 2, 4]), 1e-5, 1e-8, false)),
        "isclose_mixed" => arr(isclose(&array(vec![1_i32, 2]), &f(&[1.000_001, 2.5]), 1e-5, 1e-8, false)),
        "isclose_broadcast" => arr(isclose(&array2(vec![vec![1.0_f64], vec![2.0]]).unwrap(), &f(&[1.0, 2.0]), 1e-5, 1e-8, false)),
        "allclose_true" => allclose(&f(&[1.0, 2.0]), &f(&[1.000_001, 2.000_001]), 1e-5, 1e-8, false).map_or_else(|e| fail(&e), b),
        "allclose_false" => allclose(&f(&[1.0, 2.0]), &f(&[1.1, 2.0]), 1e-5, 1e-8, false).map_or_else(|e| fail(&e), b),
        "allclose_nan" => tupl(&[
            allclose(&f(&[f64::NAN]), &f(&[f64::NAN]), 1e-5, 1e-8, false).map_or_else(|e| fail(&e), b),
            allclose(&f(&[f64::NAN]), &f(&[f64::NAN]), 1e-5, 1e-8, true).map_or_else(|e| fail(&e), b),
        ]),
        "array_equal_true" => b(array_equal(&int(&[1, 2, 3]), &int(&[1, 2, 3]), false)),
        "array_equal_shape" => b(array_equal(&int(&[1, 2, 3]), &array2(vec![vec![1_i64, 2, 3]]).unwrap(), false)),
        "array_equal_values" => b(array_equal(&int(&[1, 2, 3]), &int(&[1, 2, 4]), false)),
        "array_equal_mixed" => b(array_equal(&array(vec![1_i32, 2]), &f(&[1.0, 2.0]), false)),
        "array_equal_nan" => tupl(&[b(array_equal(&f(&[f64::NAN]), &f(&[f64::NAN]), false)), b(array_equal(&f(&[f64::NAN]), &f(&[f64::NAN]), true))]),
        "array_equiv_true" => b(array_equiv(&int(&[1, 2]), &array2(vec![vec![1_i64, 2], vec![1, 2]]).unwrap())),
        "array_equiv_false" => b(array_equiv(&int(&[1, 2]), &array2(vec![vec![1_i64, 2], vec![1, 3]]).unwrap())),
        "array_equiv_shape" => b(array_equiv(&int(&[1, 2]), &int(&[1, 2, 3]))),
        "any_free" => arr(any(&array2(vec![vec![false, true], vec![false, false]]).unwrap(), Some(1))),
        "all_free" => arr(all(&array2(vec![vec![true, true], vec![false, true]]).unwrap(), Some(0))),
        "any_bool_all" => arr(any(&bl(&[false, false]), None)),
        "all_empty_bool" => arr(all(&bl(&[]), None)),
        "iscomplex_real" => rep(&iscomplex(&f(&[1.0, 2.0]))),
        "isreal_real" => rep(&isreal(&f(&[1.0, 2.0]))),
        "iscomplexobj_real" => b(iscomplexobj(&f(&[1.0]))),
        "isrealobj_real" => b(isrealobj(&f(&[1.0]))),
        "isscalar_number" => b(isscalar(&5_i64)),
        "isscalar_float" => b(isscalar(&2.5_f64)),
        "isscalar_str" => b(isscalar(&"a")),
        "isscalar_array" => b(isscalar(&row(&[5]).reshape(&[]).unwrap())),
        "isscalar_list" => b(isscalar(&row(&[1]))),
        "isfortran_fortran" => b(isfortran(&asfortranarray(&a()))),
        "isfortran_c" => b(isfortran(&a())),
        "isfortran_vector" => b(isfortran(&arange(0_i64, 3, 1).unwrap())),
        "isfortran_transposed" => b(isfortran(&a().t())),

        // --- bit-wise operations
        "bitwise_and" => arr(bitwise_and(&array(vec![12_i32, 10, 255]), &array(vec![10_i32, 12, 15]))),
        "bitwise_or" => arr(bitwise_or(&array(vec![12_i32, 10]), &array(vec![3_i32, 5]))),
        "bitwise_xor" => arr(bitwise_xor(&array(vec![12_i32, 10]), &array(vec![10_i32, 12]))),
        "bitwise_and_negative" => arr(bitwise_and(&int(&[-1, -8]), &int(&[255, 15]))),
        "bitwise_mixed_types" => typed(&bitwise_or(&array(vec![1_u8]), &array(vec![-2_i8])).unwrap()),
        "bitwise_bool" => arr(bitwise_xor(&bl(&[true, true, false]), &bl(&[true, false, false]))),
        "bitwise_broadcast" => arr(bitwise_and(&array2(vec![vec![1_i64], vec![2]]).unwrap(), &int(&[3, 6]))),
        "invert_i8" => rep(&invert(&array(vec![0_i8, 1, -1, 127]))),
        "invert_u8" => rep(&invert(&array(vec![0_u8, 1, 255]))),
        "invert_bool" => rep(&invert(&bl(&[true, false]))),
        "bitwise_invert_alias" => rep(&bitwise_invert(&int(&[5]))),
        "left_shift" => arr(left_shift(&array(vec![1_i32, 2, 3]), &array(vec![1_i32, 2, 3]))),
        "left_shift_too_far" => arr(left_shift(&array(vec![1_i8]), &array(vec![8_i8]))),
        "left_shift_overflow" => arr(left_shift(&array(vec![100_i8]), &array(vec![1_i8]))),
        "left_shift_negative_count" => arr(left_shift(&array(vec![1_i8]), &array(vec![-1_i8]))),
        "right_shift" => arr(right_shift(&array(vec![16_i32, -16, 7]), &array(vec![2_i32, 2, 1]))),
        "right_shift_too_far" => arr(right_shift(&array(vec![5_i8, -5]), &array(vec![8_i8, 9]))),
        "right_shift_unsigned" => arr(right_shift(&array(vec![255_u8, 7]), &array(vec![4_u8, 8]))),
        "bitwise_left_shift_alias" => arr(bitwise_left_shift(&int(&[1]), &int(&[4]))),
        "bitwise_right_shift_alias" => arr(bitwise_right_shift(&int(&[64]), &int(&[4]))),
        "shift_mixed_types" => typed(&left_shift(&array(vec![1_i16]), &array(vec![3_i8])).unwrap()),
        "bitwise_count" => rep(&bitwise_count(&array(vec![-3_i8, 7, 0, 127]))),
        "bitwise_count_u64" => rep(&bitwise_count(&array(vec![1_u64 << 63, u64::MAX]))),
        "bitwise_count_min" => rep(&bitwise_count(&array(vec![-128_i8]))),
        "binary_repr" => binary_repr(5, None).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_width" => binary_repr(5, Some(8)).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_negative" => binary_repr(-3, None).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_negative_width" => binary_repr(-3, Some(8)).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_zero" => binary_repr(0, None).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_zero_width" => binary_repr(0, Some(3)).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_minus_one" => binary_repr(-1, Some(3)).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_power_of_two_negative" => binary_repr(-128, Some(8)).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_power_of_two_negative_exact" => binary_repr(-4, Some(3)).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_too_narrow" => binary_repr(5, Some(2)).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_negative_too_narrow" => binary_repr(-9, Some(3)).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "binary_repr_big" => binary_repr(1 << 40, None).map_or_else(|e| fail(&e), |s| s.py_repr()),
        "packbits" => arr(packbits(&array(vec![1_u8, 0, 1, 1, 0, 0, 0, 0, 1]), None, BitOrder::Big)),
        "packbits_exact_byte" => arr(packbits(&array(vec![1_u8; 8]), None, BitOrder::Big)),
        "packbits_little" => arr(packbits(&array(vec![1_u8, 0, 1, 1, 0, 0, 0, 0, 1]), None, BitOrder::Little)),
        "packbits_bool" => arr(packbits(&bl(&[true, false, true]), None, BitOrder::Big)),
        "packbits_nonzero_is_one" => arr(packbits(&int(&[5, 0, -1, 0]), None, BitOrder::Big)),
        "packbits_2d_flat" => arr(packbits(&array2(vec![vec![1_i64, 0, 1], vec![1, 1, 1]]).unwrap(), None, BitOrder::Big)),
        "packbits_axis1" => arr(packbits(&array2(vec![vec![1_i64, 0, 1, 0, 1, 0, 1, 0, 1], vec![1, 1, 1, 1, 0, 0, 0, 0, 0]]).unwrap(), Some(1), BitOrder::Big)),
        "packbits_axis0" => arr(packbits(&array2(vec![vec![1_i64, 0], vec![0, 1], vec![1, 1]]).unwrap(), Some(0), BitOrder::Big)),
        "packbits_empty" => arr(packbits(&array::<u8>(vec![]), None, BitOrder::Big)),
        "unpackbits" => arr(unpackbits(&array(vec![5_u8, 255]), None, None, BitOrder::Big)),
        "unpackbits_little" => arr(unpackbits(&array(vec![5_u8]), None, None, BitOrder::Little)),
        "unpackbits_count" => arr(unpackbits(&array(vec![5_u8]), None, Some(3), BitOrder::Big)),
        "unpackbits_negative_count" => arr(unpackbits(&array(vec![5_u8]), None, Some(-3), BitOrder::Big)),
        "unpackbits_count_pads" => arr(unpackbits(&array(vec![5_u8]), None, Some(10), BitOrder::Big)),
        "unpackbits_axis1" => arr(unpackbits(&array2(vec![vec![1_u8], vec![2]]).unwrap(), Some(1), None, BitOrder::Big)),
        "unpackbits_axis0" => shape_of(unpackbits(&array2(vec![vec![1_u8, 2]]).unwrap(), Some(0), None, BitOrder::Big)),
        "unpackbits_flat_2d" => arr(unpackbits(&array2(vec![vec![1_u8], vec![2]]).unwrap(), None, None, BitOrder::Big)),
        "pack_unpack_roundtrip" => {
            let x = array(vec![1_u8, 0, 1, 1, 0, 1, 0, 0, 1, 1]);
            let back = unpackbits(&packbits(&x, None, BitOrder::Big).unwrap(), None, Some(10), BitOrder::Big).unwrap();
            b(back.to_vec() == x.to_vec())
        },

        // --- set routines
        "unique_counts_fn" => { let (v, c) = unique_counts(&int(&[3, 1, 2, 3, 1])); tupl(&[rep(&v), rep(&c)]) },
        "unique_inverse_fn" => { let (v, i) = unique_inverse(&array2(vec![vec![3_i64, 1], vec![2, 3]]).unwrap()); tupl(&[rep(&v), rep(&i)]) },
        "unique_all_fn" => { let u = unique_all(&array2(vec![vec![3_i64, 1], vec![2, 3]]).unwrap()); tupl(&[rep(&u.values), rep(&u.index), rep(&u.inverse), rep(&u.counts)]) },
        "unique_all_empty" => { let u = unique_all(&array::<i64>(vec![])); tupl(&[rep(&u.values), rep(&u.index), rep(&u.inverse), rep(&u.counts)]) },
        "union1d" => rep(&union1d(&int(&[1, 3, 2, 3]), &int(&[5, 1, 4]))),
        "union1d_mixed" => typed(&union1d(&array(vec![1_i32, 2]), &f(&[2.5, 1.0]))),
        "union1d_2d" => rep(&union1d(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &array2(vec![vec![4_i64, 5]]).unwrap())),
        "union1d_empty" => rep(&union1d(&array::<i64>(vec![]), &int(&[2, 1]))),
        "intersect1d" => rep(&intersect1d(&int(&[1, 3, 3, 2, 5]), &int(&[5, 3, 7, 3]))),
        "intersect1d_indices" => { let i = intersect1d_indices(&int(&[1, 3, 3, 2, 5]), &int(&[5, 3, 7, 3])); tupl(&[rep(&i.values), rep(&i.indices1), rep(&i.indices2)]) },
        "intersect1d_disjoint" => rep(&intersect1d(&int(&[1, 2]), &int(&[3, 4]))),
        "intersect1d_mixed" => typed(&intersect1d(&array(vec![1_i32, 2, 3]), &f(&[2.0, 3.0, 4.5]))),
        "setdiff1d" => rep(&setdiff1d(&int(&[1, 2, 3, 2, 4]), &int(&[2, 5]))),
        "setdiff1d_all_removed" => rep(&setdiff1d(&int(&[1, 2]), &int(&[2, 1, 3]))),
        "setxor1d" => rep(&setxor1d(&int(&[1, 2, 3, 3]), &int(&[3, 4, 4, 5]))),
        "setxor1d_equal" => rep(&setxor1d(&int(&[1, 2]), &int(&[2, 1]))),
        "isin" => arr(isin(&int(&[1, 2, 3, 4]), &int(&[2, 4, 6]), false)),
        "isin_2d" => arr(isin(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &int(&[2, 3]), false)),
        "isin_invert" => arr(isin(&int(&[1, 2, 3, 4]), &int(&[2, 4, 6]), true)),
        "isin_mixed" => arr(isin(&int(&[1, 2, 3]), &f(&[2.0]), false)),
        "isin_nan" => arr(isin(&f(&[f64::NAN, 1.0]), &f(&[f64::NAN, 1.0]), false)),
        "isin_empty_test" => arr(isin(&int(&[1, 2]), &array::<i64>(vec![]), false)),
        "isin_scalar_element" => arr(isin(&row(&[3]).reshape(&[]).unwrap(), &int(&[1, 3]), false)),

        // --- statistics
        "mean_fn" => arr(mean(&a(), None)),
        "mean_fn_axis" => arr(mean(&a(), Some(0))),
        "mean_fn_float_axis1" => arr(mean(&array2(vec![vec![1.5_f64, 2.5], vec![3.0, 4.0]]).unwrap(), Some(1))),
        "mean_fn_f32" => { let m = mean(&array(vec![1.5_f32, 2.5, 3.5]), None).unwrap(); tupl(&[f64::from(m.item().unwrap()).py_repr(), format!("'{}'", m.dtype().name())]) },
        "mean_fn_empty" => arr(mean(&f(&[]), None)),
        "mean_fn_axis_out_of_range" => arr(mean(&a(), Some(2))),
        "var_fn" => arr(var(&a(), None, 0)),
        "var_fn_ddof" => arr(var(&a(), None, 1)),
        "var_fn_axis" => arr(var(&a(), Some(1), 0)),
        "var_fn_single_ddof" => arr(var(&f(&[5.0]), None, 1)),
        "var_fn_ints" => arr(var(&int(&[1, 2, 3, 4, 10]), None, 0)),
        "approx_std_fn" => sgr(std(&a(), None, 0)),
        "approx_std_fn_ddof" => sgr(std(&a(), Some(0), 1)),
        "ptp_fn" => arr(ptp(&a(), None)),
        "ptp_fn_axis" => arr(ptp(&a(), Some(1))),
        "ptp_fn_u8_wraps" => arr(ptp(&array(vec![200_u8, 5]), None)),
        "ptp_fn_float" => arr(ptp(&f(&[1.5, -2.5, 0.0]), None)),
        "ptp_fn_empty" => arr(ptp(&f(&[]), None)),
        "median_odd" => arr(median(&int(&[3, 1, 2]), None)),
        "median_even" => arr(median(&int(&[4, 1, 3, 2]), None)),
        "median_floats" => arr(median(&f(&[0.1, 0.7, 0.3, 0.5]), None)),
        "median_axis0" => arr(median(&a(), Some(0))),
        "median_axis1" => arr(median(&cube().slice(&[Idx::at(0)]).unwrap(), Some(1))),
        "median_nan" => arr(median(&f(&[1.0, f64::NAN, 3.0]), None)),
        "median_empty" => arr(median(&f(&[]), None)),
        "median_single" => arr(median(&int(&[7]), None)),
        "median_flat_2d" => arr(median(&a(), None)),
        "quantile_linear" => quant(quantile(&f(&[1.0, 2.0, 4.0, 8.0, 16.0]), &f(&[0.0, 0.1, 0.25, 0.5, 0.9, 1.0]), None, QuantileMethod::Linear)),
        "quantile_scalar_q" => arr(quantile(&f(&[1.0, 2.0, 4.0, 8.0]), &scalar(0.4), None, QuantileMethod::Linear)),
        "quantile_axis" => arr(quantile(&a(), &f(&[0.25, 0.75]), Some(1), QuantileMethod::Linear)),
        "quantile_axis0" => arr(quantile(&a(), &f(&[0.5]), Some(0), QuantileMethod::Linear)),
        "quantile_ints" => arr(quantile(&int(&[10, 20, 30, 40]), &f(&[0.3, 0.6]), None, QuantileMethod::Linear)),
        "quantile_nan" => arr(quantile(&f(&[1.0, f64::NAN, 3.0]), &f(&[0.5]), None, QuantileMethod::Linear)),
        "quantile_q_out_of_range" => arr(quantile(&f(&[1.0, 2.0]), &f(&[1.5]), None, QuantileMethod::Linear)),
        "quantile_q_negative" => arr(quantile(&f(&[1.0, 2.0]), &f(&[-0.1]), None, QuantileMethod::Linear)),
        "quantile_single_value" => arr(quantile(&f(&[4.0]), &f(&[0.0, 0.5, 1.0]), None, QuantileMethod::Linear)),
        "percentile_fn" => arr(percentile(&f(&[1.0, 2.0, 4.0, 8.0, 16.0]), &f(&[0.0, 10.0, 25.0, 50.0, 90.0, 100.0]), None, QuantileMethod::Linear)),
        "percentile_scalar" => arr(percentile(&f(&[1.0, 2.0, 4.0, 8.0]), &scalar(40.0), None, QuantileMethod::Linear)),
        "percentile_out_of_range" => arr(percentile(&f(&[1.0, 2.0]), &f(&[101.0]), None, QuantileMethod::Linear)),
        "percentile_axis" => arr(percentile(&a(), &f(&[10.0, 90.0]), Some(0), QuantileMethod::Linear)),
        "average" => avg(average(&f(&[1.0, 2.0, 3.0, 4.0]), None, None), false),
        "average_weights" => avg(average(&f(&[1.0, 2.0, 3.0, 4.0]), None, Some(&f(&[4.0, 3.0, 2.0, 1.0]))), false),
        "average_returned" => avg(average(&f(&[1.0, 2.0, 3.0]), None, Some(&f(&[1.0, 1.0, 2.0]))), true),
        "average_returned_unweighted" => avg(average(&f(&[1.0, 2.0, 3.0]), None, None), true),
        "average_axis" => avg(average(&a(), Some(1), None), false),
        "average_axis_weights" => avg(average(&a(), Some(0), Some(&f(&[1.0, 3.0]))), false),
        "average_axis_weights_1d" => avg(average(&a(), Some(1), Some(&f(&[1.0, 0.0, 1.0]))), false),
        "average_weights_zero_sum" => avg(average(&f(&[1.0, 2.0]), None, Some(&f(&[0.0, 0.0]))), false),
        "average_weights_shape_needs_axis" => avg(average(&a(), None, Some(&f(&[1.0, 2.0]))), false),
        "average_weights_not_1d" => avg(average(&a(), Some(0), Some(&ones::<f64>(&[2, 2]))), false),
        "average_weights_wrong_length" => avg(average(&a(), Some(0), Some(&f(&[1.0, 2.0, 3.0]))), false),
        "average_ints" => avg(average(&int(&[1, 2, 4]), None, Some(&f(&[1.0, 1.0, 2.0]))), false),
        "average_same_shape_weights" => avg(average(&a(), None, Some(&ones::<f64>(&[2, 3]))), false),
        "bincount" => arr(bincount(&int(&[0, 1, 1, 3, 1]), 0)),
        "bincount_minlength" => arr(bincount(&int(&[0, 1]), 5)),
        "bincount_weights" => arr(bincount_weighted(&int(&[0, 1, 1, 3]), &f(&[0.5, 1.0, 2.0, 4.0]), 0)),
        "bincount_negative" => arr(bincount(&int(&[0, -1]), 0)),
        "bincount_empty" => arr(bincount(&array::<i64>(vec![]), 0)),
        "bincount_empty_minlength" => arr(bincount(&array::<i64>(vec![]), 2)),
        "bincount_2d" => arr(bincount(&array2(vec![vec![0_i64, 1]]).unwrap(), 0)),
        "bincount_weights_mismatch" => arr(bincount_weighted(&int(&[0, 1]), &f(&[1.0]), 0)),
        "digitize" => arr(digitize(&f(&[0.2, 6.4, 3.0, 1.6]), &f(&[0.0, 1.0, 2.5, 4.0, 10.0]), false)),
        "digitize_right" => arr(digitize(&f(&[1.0, 2.5, 10.0, -1.0, 11.0]), &f(&[1.0, 2.5, 10.0]), true)),
        "digitize_left_edges" => arr(digitize(&f(&[1.0, 2.5, 10.0, -1.0, 11.0]), &f(&[1.0, 2.5, 10.0]), false)),
        "digitize_decreasing" => arr(digitize(&f(&[0.2, 6.4, 3.0]), &f(&[10.0, 4.0, 2.5, 1.0, 0.0]), false)),
        "digitize_decreasing_right" => arr(digitize(&f(&[4.0, 10.0, 0.0]), &f(&[10.0, 4.0, 0.0]), true)),
        "digitize_not_monotonic" => arr(digitize(&f(&[1.0]), &f(&[1.0, 3.0, 2.0]), false)),
        "digitize_ints" => arr(digitize(&int(&[1, 5, 9]), &int(&[2, 6]), false)),
        "digitize_empty_bins" => arr(digitize(&f(&[1.0]), &f(&[]), false)),
        "histogram" => hist(histogram(&f(&[1.0, 2.0, 1.0, 3.0, 4.0]), &Bins::Count(3), None)),
        "histogram_range" => hist(histogram(&f(&[1.0, 2.0, 1.0, 3.0, 4.0, 9.0]), &Bins::Count(4), Some((0.0, 4.0)))),
        "histogram_edges" => hist(histogram(&f(&[0.5, 1.5, 2.5, 2.5, 10.0]), &Bins::Edges(f(&[0.0, 1.0, 2.0, 3.0, 10.0])), None)),
        "histogram_last_edge_closed" => hist(histogram(&f(&[0.0, 1.0, 2.0]), &Bins::Count(2), None)),
        "histogram_int_input" => hist(histogram(&int(&[1, 2, 2, 3, 3, 3]), &Bins::Count(2), None)),
        "histogram_constant" => hist(histogram(&f(&[2.0, 2.0, 2.0]), &Bins::Count(2), None)),
        "histogram_empty" => hist(histogram(&f(&[]), &Bins::Count(2), None)),
        "histogram_one_bin" => hist(histogram(&f(&[1.0, 5.0, 3.0]), &Bins::Count(1), None)),
        "histogram_density" => hist(histogram_weighted(&f(&[1.0, 2.0, 1.0, 3.0, 4.0]), &Bins::Count(3), None, true, None)),
        "histogram_weights" => hist(histogram_weighted(&f(&[1.0, 2.0, 1.0, 3.0, 4.0]), &Bins::Count(3), None, false, Some(&f(&[1.0, 0.5, 2.0, 1.0, 1.0])))),
        "histogram_density_weights" => hist(histogram_weighted(&f(&[0.0, 1.0, 2.0, 3.0]), &Bins::Edges(f(&[0.0, 1.0, 3.0])), None, true, Some(&f(&[1.0, 2.0, 3.0, 4.0])))),
        "histogram_weights_shape" => hist(histogram_weighted(&f(&[1.0, 2.0]), &Bins::Count(2), None, false, Some(&f(&[1.0])))),
        "histogram_zero_bins" => hist(histogram(&f(&[1.0, 2.0]), &Bins::Count(0), None)),
        "histogram_bad_edges" => hist(histogram(&f(&[1.0, 2.0]), &Bins::Edges(f(&[2.0, 1.0])), None)),
        "histogram_bad_range" => hist(histogram(&f(&[1.0, 2.0]), &Bins::Count(2), Some((3.0, 1.0)))),
        "histogram_nan_autorange" => hist(histogram(&f(&[1.0, f64::NAN]), &Bins::Count(2), None)),
        "histogram_nan_with_range" => hist(histogram(&f(&[1.0, f64::NAN, 2.0]), &Bins::Count(2), Some((0.0, 4.0)))),
        "histogram_bin_edges" => arr(histogram_bin_edges(&f(&[1.0, 2.0, 4.0, 7.0]), &Bins::Count(3), None)),
        "histogram_bin_edges_range" => arr(histogram_bin_edges(&f(&[1.0, 2.0, 4.0, 7.0]), &Bins::Count(4), Some((0.0, 8.0)))),
        "histogram_bin_edges_given" => arr(histogram_bin_edges(&f(&[1.0, 2.0]), &Bins::Edges(f(&[0.0, 5.0, 9.0])), None)),
        "histogram_bin_edges_constant" => arr(histogram_bin_edges(&f(&[3.0, 3.0]), &Bins::Count(2), None)),
        "histogram2d" => hist2(histogram2d(&f(&[0.5, 1.5, 1.5, 2.5]), &f(&[0.5, 0.5, 1.5, 1.5]), (Bins::Count(3), Bins::Count(2)), None, false, None)),
        "histogram2d_range" => hist2(histogram2d(&f(&[0.5, 1.5, 5.0]), &f(&[0.5, 0.5, 0.5]), (Bins::Count(2), Bins::Count(2)), Some([(0.0, 2.0), (0.0, 1.0)]), false, None)),
        "histogram2d_density" => hist2(histogram2d(&f(&[0.5, 1.5, 1.5, 2.5]), &f(&[0.5, 0.5, 1.5, 1.5]), (Bins::Count(2), Bins::Count(2)), None, true, None)),
        "histogram2d_weights" => hist2(histogram2d(&f(&[0.5, 1.5, 1.5, 2.5]), &f(&[0.5, 0.5, 1.5, 1.5]), (Bins::Count(2), Bins::Count(2)), None, false, Some(&f(&[1.0, 2.0, 3.0, 4.0])))),
        "histogram2d_edges" => hist2(histogram2d(&f(&[0.5, 1.5]), &f(&[0.5, 2.5]), (Bins::Edges(f(&[0.0, 1.0, 2.0])), Bins::Edges(f(&[0.0, 1.0, 3.0]))), None, false, None)),
        "histogram2d_last_edge" => hist2(histogram2d(&f(&[0.0, 2.0]), &f(&[0.0, 1.0]), (Bins::Count(2), Bins::Count(1)), None, false, None)),
        "histogram2d_length_mismatch" => hist2(histogram2d(&f(&[0.0, 2.0]), &f(&[0.0]), (Bins::Count(2), Bins::Count(2)), None, false, None)),
        "histogramdd" => histogramdd(&array2(vec![vec![0.5_f64, 0.5, 0.5], vec![1.5, 1.5, 1.5], vec![1.5, 0.5, 1.5]]).unwrap(), &[Bins::Count(2), Bins::Count(2), Bins::Count(2)], None, false, None)
            .map_or_else(|e| fail(&e), |(h, e)| tupl(&[rep(&h), format!("[{}]", e.iter().map(rep).collect::<Vec<_>>().join(", "))])),
        "histogramdd_wrong_bins" => histogramdd(&array2(vec![vec![0.5_f64, 0.5], vec![1.5, 1.5]]).unwrap(), &[Bins::Count(2), Bins::Count(2), Bins::Count(2)], None, false, None)
            .map_or_else(|e| fail(&e), |(h, _)| rep(&h)),
        "approx_cov" => sg_matrix(cov(&sample(), None, true, false, None, None, None)),
        "approx_cov_vector" => sg_matrix(cov(&f(&[1.0, 2.0, 4.0, 7.0]), None, true, false, None, None, None)),
        "approx_cov_two_vectors" => sg_matrix(cov(&f(&[1.0, 2.0, 4.0, 7.0]), Some(&f(&[2.0, 1.0, 5.0, 3.0])), true, false, None, None, None)),
        "approx_cov_rowvar_false" => sg_matrix(cov(&array2(vec![vec![0.0_f64, 2.0], vec![1.0, 1.0], vec![2.0, 0.0]]).unwrap(), None, false, false, None, None, None)),
        "approx_cov_bias" => sg_matrix(cov(&sample2(), None, true, true, None, None, None)),
        "approx_cov_ddof" => sg_matrix(cov(&sample2(), None, true, false, Some(0), None, None)),
        "approx_cov_fweights" => sg_matrix(cov(&sample2(), None, true, false, None, Some(&f(&[1.0, 2.0, 3.0])), None)),
        "approx_cov_aweights" => sg_matrix(cov(&sample2(), None, true, false, None, None, Some(&f(&[1.0, 2.0, 3.0])))),
        "approx_cov_both_weights" => sg_matrix(cov(&sample2(), None, true, false, None, Some(&f(&[1.0, 2.0, 3.0])), Some(&f(&[0.5, 1.0, 2.0])))),
        "approx_cov_ints" => sg_matrix(cov(&array2(vec![vec![1.0_f64, 2.0, 3.0], vec![3.0, 2.0, 5.0]]).unwrap(), None, true, false, None, None, None)),
        "approx_cov_single_obs" => sg_matrix(cov(&array2(vec![vec![1.0_f64], vec![2.0]]).unwrap(), None, true, false, None, None, None)),
        "approx_corrcoef" => sg_matrix(corrcoef(&sample2_for_corr(), None, true)),
        "approx_corrcoef_two" => sg_matrix(corrcoef(&f(&[1.0, 2.0, 4.0, 7.0]), Some(&f(&[2.0, 1.0, 5.0, 3.0])), true)),
        "approx_corrcoef_vector" => sg_matrix(corrcoef(&f(&[1.0, 2.0, 4.0]), None, true)),
        "approx_corrcoef_perfect" => sg_matrix(corrcoef(&array2(vec![vec![1.0_f64, 2.0, 3.0], vec![2.0, 4.0, 6.0], vec![3.0, 2.0, 1.0]]).unwrap(), None, true)),
        "approx_corrcoef_rowvar_false" => sg_matrix(corrcoef(&array2(vec![vec![0.0_f64, 2.0], vec![1.0, 1.0], vec![2.0, 0.0]]).unwrap(), None, false)),
        "correlate_valid" => arr(correlate(&f(&[1.0, 2.0, 3.0]), &f(&[0.0, 1.0, 0.5]), ConvolveMode::Valid)),
        "correlate_full" => arr(correlate(&f(&[1.0, 2.0, 3.0]), &f(&[0.0, 1.0, 0.5]), ConvolveMode::Full)),
        "correlate_same" => arr(correlate(&f(&[1.0, 2.0, 3.0]), &f(&[0.0, 1.0, 0.5]), ConvolveMode::Same)),
        "correlate_longer_second_valid" => arr(correlate(&f(&[1.0, 2.0]), &f(&[0.0, 1.0, 0.5, 2.0]), ConvolveMode::Valid)),
        "correlate_longer_second_full" => arr(correlate(&f(&[1.0, 2.0]), &f(&[0.0, 1.0, 0.5, 2.0]), ConvolveMode::Full)),
        "correlate_longer_second_same" => arr(correlate(&f(&[1.0, 2.0]), &f(&[0.0, 1.0, 0.5, 2.0]), ConvolveMode::Same)),
        "correlate_same_even_kernel" => arr(correlate(&f(&[1.0, 2.0, 3.0, 4.0, 5.0]), &f(&[1.0, 2.0, 3.0, 4.0]), ConvolveMode::Same)),
        "correlate_same_length" => arr(correlate(&f(&[1.0, 2.0, 3.0]), &f(&[3.0, 2.0, 1.0]), ConvolveMode::Same)),
        "correlate_empty" => arr(correlate(&f(&[]), &f(&[1.0]), ConvolveMode::Valid)),
        "correlate_2d" => arr(correlate(&ones::<f64>(&[2, 2]), &ones::<f64>(&[2]), ConvolveMode::Valid)),

        // --- ufunc methods
        "ufunc_attributes" => {
            let (add_f, mul_f, max_f, sub_f) = (Ufunc::<i64>::add(), Ufunc::<i64>::multiply(), Ufunc::<i64>::maximum(), Ufunc::<i64>::subtract());
            let none = |o: Option<i64>| o.map_or_else(|| "None".to_string(), |v| v.to_string());
            tupl(&[
                add_f.nin().to_string(), add_f.nout().to_string(), add_f.nargs().to_string(),
                add_f.signature().map_or_else(|| "None".to_string(), ToString::to_string),
                none(add_f.identity()), none(mul_f.identity()), none(max_f.identity()), none(sub_f.identity()),
                Ufunc::<bool>::logical_and().identity().map_or_else(|| "None".to_string(), b),
                format!("'{}'", add_f.name()),
            ])
        },
        "ufunc_add_reduce_default" => arr(Ufunc::<i64>::add().reduce(&a(), Some(0))),
        "ufunc_add_reduce_axis1" => arr(Ufunc::<i64>::add().reduce(&a(), Some(1))),
        "ufunc_add_reduce_all" => arr(Ufunc::<i64>::add().reduce(&a(), None)),
        "ufunc_add_reduce_negative_axis" => arr(Ufunc::<i64>::add().reduce(&cube(), Some(-2))),
        "ufunc_multiply_reduce" => arr(Ufunc::<i64>::multiply().reduce(&arange(1_i64, 6, 1).unwrap(), Some(0))),
        "ufunc_subtract_reduce" => arr(Ufunc::<i64>::subtract().reduce(&int(&[10, 1, 2]), Some(0))),
        "ufunc_maximum_reduce" => arr(Ufunc::<i64>::maximum().reduce(&(&a() * &(-&a() + 3_i64)), Some(1))),
        "ufunc_minimum_reduce_nan" => arr(Ufunc::<f64>::minimum().reduce(&f(&[1.0, f64::NAN, 0.5]), Some(0))),
        "ufunc_maximum_reduce_nan" => arr(Ufunc::<f64>::maximum().reduce(&f(&[1.0, f64::NAN, 0.5]), Some(0))),
        "ufunc_reduce_empty_identity" => tupl(&[
            Ufunc::<i64>::add().reduce(&array::<i64>(vec![]), Some(0)).unwrap().item().unwrap().to_string(),
            Ufunc::<i64>::multiply().reduce(&array::<i64>(vec![]), Some(0)).unwrap().item().unwrap().to_string(),
        ]),
        "ufunc_reduce_empty_no_identity" => arr(Ufunc::<i64>::maximum().reduce(&array::<i64>(vec![]), Some(0))),
        "ufunc_reduce_empty_axis" => arr(Ufunc::<f64>::add().reduce(&zeros::<f64>(&[2, 0]), Some(1))),
        "ufunc_reduce_zero_rows" => arr(Ufunc::<f64>::maximum().reduce(&zeros::<f64>(&[0, 3]), Some(1))),
        "ufunc_reduce_scalar" => arr(Ufunc::<i64>::add().reduce(&row(&[5]).reshape(&[]).unwrap(), None)),
        "ufunc_reduce_axis_out_of_range" => arr(Ufunc::<i64>::add().reduce(&a(), Some(2))),
        "ufunc_logical_reduce" => tupl(&[
            Ufunc::<bool>::logical_and().reduce(&bl(&[true, false]), Some(0)).unwrap().item().map_or_else(|e| fail(&e), b),
            Ufunc::<bool>::logical_or().reduce(&bl(&[false, false]), Some(0)).unwrap().item().map_or_else(|e| fail(&e), b),
            Ufunc::<bool>::logical_and().reduce(&bl(&[]), Some(0)).unwrap().item().map_or_else(|e| fail(&e), b),
        ]),
        "ufunc_accumulate" => arr(Ufunc::<i64>::add().accumulate(&v(), 0)),
        "ufunc_accumulate_axis0" => arr(Ufunc::<i64>::add().accumulate(&a(), 0)),
        "ufunc_accumulate_axis1" => arr(Ufunc::<i64>::multiply().accumulate(&(&a() + 1_i64), 1)),
        "ufunc_accumulate_default_axis" => arr(Ufunc::<i64>::add().accumulate(&a(), 0)),
        "ufunc_maximum_accumulate" => arr(Ufunc::<i64>::maximum().accumulate(&int(&[1, 3, 2, 5, 4]), 0)),
        "ufunc_subtract_accumulate" => arr(Ufunc::<i64>::subtract().accumulate(&int(&[10, 1, 2, 3]), 0)),
        "ufunc_accumulate_scalar" => arr(Ufunc::<i64>::add().accumulate(&row(&[5]).reshape(&[]).unwrap(), 0)),
        "ufunc_accumulate_axis_out_of_range" => arr(Ufunc::<i64>::add().accumulate(&a(), 3)),
        "ufunc_accumulate_empty" => arr(Ufunc::<i64>::add().accumulate(&array::<i64>(vec![]), 0)),
        "ufunc_outer" => arr(Ufunc::<i64>::multiply().outer(&arange(0_i64, 3, 1).unwrap(), &int(&[1, 2]))),
        "ufunc_outer_2d" => shape_of(Ufunc::<i64>::add().outer(&a(), &int(&[10, 20]))),
        "ufunc_outer_values" => Ufunc::<i64>::add().outer(&a(), &int(&[10, 20])).unwrap().get(&[1, 2, 1]).unwrap().to_string(),
        "ufunc_subtract_outer" => arr(Ufunc::<i64>::subtract().outer(&int(&[1, 2]), &int(&[10, 20, 30]))),
        "ufunc_outer_scalar" => arr(Ufunc::<i64>::add().outer(&row(&[1]).reshape(&[]).unwrap(), &int(&[1, 2]))),
        "ufunc_outer_empty" => shape_of(Ufunc::<i64>::add().outer(&array::<i64>(vec![]), &int(&[0, 1]))),
        "ufunc_at" => { let x = v(); Ufunc::<i64>::add().at(&x, &[0, 0, 2], &int(&[10])).unwrap(); rep(&x) },
        "ufunc_at_negative" => { let x = v(); Ufunc::<i64>::add().at(&x, &[-1, -1], &int(&[1])).unwrap(); rep(&x) },
        "ufunc_at_array_operand" => { let x = v(); Ufunc::<i64>::add().at(&x, &[1, 1, 3], &int(&[1, 2, 3])).unwrap(); rep(&x) },
        "ufunc_at_multiply" => { let x = arange(1_i64, 6, 1).unwrap(); Ufunc::<i64>::multiply().at(&x, &[0, 0, 4], &int(&[2])).unwrap(); rep(&x) },
        "ufunc_at_maximum" => { let x = int(&[1, 5, 3]); Ufunc::<i64>::maximum().at(&x, &[0, 1, 0], &int(&[4, 2, 9])).unwrap(); rep(&x) },
        "ufunc_at_rows" => { let x = a().copy(); Ufunc::<i64>::add().at(&x, &[0, 0, 1], &int(&[1])).unwrap(); rep(&x) },
        "ufunc_at_rows_operand" => { let x = a().copy(); Ufunc::<i64>::add().at(&x, &[1, 0], &array2(vec![vec![10_i64, 20, 30], vec![1, 1, 1]]).unwrap()).unwrap(); rep(&x) },
        "ufunc_at_out_of_bounds" => { let x = arange(0_i64, 3, 1).unwrap(); Ufunc::<i64>::add().at(&x, &[3], &int(&[1])).map_or_else(|e| fail(&e), |()| rep(&x)) },
        "ufunc_at_negative_out_of_bounds" => { let x = arange(0_i64, 3, 1).unwrap(); Ufunc::<i64>::add().at(&x, &[-4], &int(&[1])).map_or_else(|e| fail(&e), |()| rep(&x)) },
        "ufunc_at_not_broadcastable" => { let x = arange(0_i64, 3, 1).unwrap(); Ufunc::<i64>::add().at(&x, &[1], &int(&[1, 2])).map_or_else(|e| fail(&e), |()| rep(&x)) },
        "ufunc_at_view" => { let x = arange(0_i64, 6, 1).unwrap(); let y = x.slice(&[colon().by(2)]).unwrap(); Ufunc::<i64>::add().at(&y, &[0, 1], &int(&[100])).unwrap(); rep(&x) },
        "ufunc_reduceat" => arr(Ufunc::<i64>::add().reduceat(&arange(0_i64, 8, 1).unwrap(), &[0, 4, 1, 5, 2, 6, 3, 7], 0)),
        "ufunc_reduceat_split" => arr(Ufunc::<i64>::add().reduceat(&arange(0_i64, 8, 1).unwrap(), &[0, 4], 0)),
        "ufunc_reduceat_equal_indices" => arr(Ufunc::<i64>::add().reduceat(&arange(0_i64, 8, 1).unwrap(), &[2, 2, 5], 0)),
        "ufunc_reduceat_decreasing" => arr(Ufunc::<i64>::add().reduceat(&arange(0_i64, 8, 1).unwrap(), &[5, 2], 0)),
        "ufunc_reduceat_axis1" => arr(Ufunc::<i64>::add().reduceat(&a(), &[0, 1], 1)),
        "ufunc_reduceat_axis0" => arr(Ufunc::<i64>::add().reduceat(&a(), &[0], 0)),
        "ufunc_reduceat_maximum" => arr(Ufunc::<i64>::maximum().reduceat(&int(&[1, 5, 2, 8, 3, 4]), &[0, 2, 4], 0)),
        "ufunc_reduceat_out_of_bounds" => arr(Ufunc::<i64>::add().reduceat(&arange(0_i64, 4, 1).unwrap(), &[0, 4], 0)),
        "ufunc_reduceat_negative" => arr(Ufunc::<i64>::add().reduceat(&arange(0_i64, 4, 1).unwrap(), &[-1], 0)),
        "ufunc_reduceat_empty_indices" => arr(Ufunc::<i64>::add().reduceat(&arange(0_i64, 4, 1).unwrap(), &[], 0)),

        // --- products
        "dot_matrices" => arr(dot(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &array2(vec![vec![5_i64, 6], vec![7, 8]]).unwrap())),
        "dot_vectors" => arr(dot(&int(&[1, 2, 3]), &int(&[4, 5, 6]))),
        "dot_matrix_vector" => arr(dot(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &int(&[5, 6]))),
        "dot_vector_matrix" => arr(dot(&int(&[5, 6]), &array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap())),
        "dot_scalar" => arr(dot(&row(&[3]).reshape(&[]).unwrap(), &int(&[1, 2]))),
        "dot_3d_2d" => shape_of(dot(&cube(), &arange(0_i64, 8, 1).unwrap().reshape(&[4, 2]).unwrap())),
        "dot_3d_2d_values" => arr(dot(&cube(), &arange(0_i64, 8, 1).unwrap().reshape(&[4, 2]).unwrap()).and_then(|r| r.slice(&[Idx::at(1), Idx::at(2)]))),
        "dot_3d_1d" => arr(dot(&cube(), &arange(0_i64, 4, 1).unwrap())),
        "dot_3d_3d_shape" => shape_of(dot(&cube(), &arange(0_i64, 24, 1).unwrap().reshape(&[2, 4, 3]).unwrap())),
        "dot_mixed_types" => { let x = dot(&array(vec![1_i32, 2]), &f(&[0.5, 0.25])).unwrap(); tupl(&[x.item().unwrap().py_repr(), format!("'{}'", x.dtype().name())]) },
        "dot_mismatch" => arr(dot(&int(&[1, 2, 3]), &int(&[1, 2]))),
        "dot_matrix_mismatch" => arr(dot(&ones::<f64>(&[2, 3]), &ones::<f64>(&[2, 3]))),
        "approx_dot_floats" => sgr(dot(&mat_t(), &mat_w())),
        "matmul_matrices" => arr(matmul(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &array2(vec![vec![5_i64, 6], vec![7, 8]]).unwrap())),
        "matmul_vector_matrix" => arr(matmul(&int(&[1, 2]), &array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap())),
        "matmul_matrix_vector" => arr(matmul(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &int(&[1, 2]))),
        "matmul_vectors" => arr(matmul(&int(&[1, 2, 3]), &int(&[4, 5, 6]))),
        "matmul_batch" => arr(matmul(&cube(), &arange(0_i64, 8, 1).unwrap().reshape(&[4, 2]).unwrap()).and_then(|r| r.slice(&[Idx::at(1), Idx::at(2)]))),
        "matmul_batch_broadcast" => shape_of(matmul(&ones::<f64>(&[2, 1, 2, 3]), &ones::<f64>(&[1, 5, 3, 4]))),
        "matmul_batch_values" => { let x = arange(0_i64, 8, 1).unwrap().reshape(&[2, 2, 2]).unwrap(); arr(matmul(&x, &x)) },
        "matmul_scalar" => arr(matmul(&row(&[2]).reshape(&[]).unwrap(), &int(&[1, 2]))),
        "matmul_mismatch" => arr(matmul(&ones::<f64>(&[2, 3]), &ones::<f64>(&[2, 3]))),
        "matmul_mixed_types" => typed(&matmul(&array2(vec![vec![1_i8, 2]]).unwrap(), &array2(vec![vec![1.5_f64], vec![2.5]]).unwrap()).unwrap()),
        "inner_vectors" => arr(inner(&int(&[1, 2, 3]), &int(&[4, 5, 6]))),
        "inner_matrices" => arr(inner(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &array2(vec![vec![5_i64, 6], vec![7, 8]]).unwrap())),
        "inner_shape" => shape_of(inner(&ones::<f64>(&[2, 3, 4]), &ones::<f64>(&[5, 4]))),
        "inner_scalar" => arr(inner(&row(&[2]).reshape(&[]).unwrap(), &int(&[1, 2]))),
        "inner_mismatch" => arr(inner(&int(&[1, 2, 3]), &int(&[1, 2]))),
        "outer_vectors" => arr(outer(&int(&[1, 2, 3]), &int(&[4, 5]))),
        "outer_flattens" => arr(outer(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &int(&[1, 1]))),
        "outer_mixed" => typed(&outer(&array(vec![1_i32, 2]), &f(&[0.5, 1.5])).unwrap()),
        "vdot" => arr(vdot(&int(&[1, 2, 3]), &int(&[4, 5, 6]))),
        "vdot_flattens" => arr(vdot(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &int(&[1, 1, 1, 1]))),
        "vdot_mismatch" => arr(vdot(&int(&[1, 2]), &int(&[1, 2, 3]))),
        "vecdot" => arr(vecdot(&array2(vec![vec![1_i64, 2, 3], vec![4, 5, 6]]).unwrap(), &int(&[1, 0, 1]), -1)),
        "vecdot_axis0" => arr(vecdot(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &array2(vec![vec![1_i64, 1], vec![2, 2]]).unwrap(), 0)),
        "vecdot_mismatch" => arr(vecdot(&int(&[1, 2, 3]), &int(&[1, 2]), -1)),
        "matvec" => arr(matvec(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &int(&[1, 1]))),
        "matvec_batch" => arr(matvec(&arange(0_i64, 8, 1).unwrap().reshape(&[2, 2, 2]).unwrap(), &int(&[1, 2]))),
        "vecmat" => arr(vecmat(&int(&[1, 1]), &array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap())),
        "matvec_scalar" => arr(matvec(&int(&[1, 2]), &int(&[1, 2]))),
        "kron_vectors" => arr(kron(&int(&[1, 2]), &int(&[1, 10, 100]))),
        "kron_matrices" => arr(kron(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &identity::<i64>(2))),
        "kron_mixed_dims" => arr(kron(&int(&[1, 2]), &array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap())),
        "kron_shape" => shape_of(kron(&ones::<f64>(&[2, 3]), &ones::<f64>(&[4, 5]))),
        "tensordot_axes0" => arr(tensordot(&int(&[1, 2]), &int(&[3, 4, 5]), &Axes::Last(0))),
        "tensordot_axes1" => arr(tensordot(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), &array2(vec![vec![5_i64, 6], vec![7, 8]]).unwrap(), &Axes::Last(1))),
        "tensordot_axes2" => { let x = arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap(); arr(tensordot(&x, &x, &Axes::Last(2))) },
        "tensordot_pairs" => arr(tensordot(&cube(), &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap(), &Axes::Pairs(vec![1, 2], vec![0, 1]))),
        "tensordot_pairs_reordered" => arr(tensordot(&arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap(), &arange(0_i64, 6, 1).unwrap().reshape(&[3, 2]).unwrap(), &Axes::Pairs(vec![0, 1], vec![1, 0]))),
        "tensordot_mismatch" => arr(tensordot(&ones::<f64>(&[2, 3]), &ones::<f64>(&[2, 3]), &Axes::Last(1))),
        "tensordot_shape" => shape_of(tensordot(&cube(), &ones::<f64>(&[4, 5]).map(|&v| v as i64), &Axes::Last(1))),
        "trace_matrix" => arr(trace(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), 0, 0, 1)),
        "trace_fn_offset" => arr(trace(&arange(0_i64, 9, 1).unwrap().reshape(&[3, 3]).unwrap(), 1, 0, 1)),
        "trace_3d" => arr(trace(&cube(), 0, 1, 2)),
        "trace_float" => arr(trace(&array2(vec![vec![0.5_f64, 1.0], vec![2.0, 0.25]]).unwrap(), 0, 0, 1)),
        "trace_1d" => arr(trace(&arange(0_i64, 3, 1).unwrap(), 0, 0, 1)),
        "einsum_matmul" => ein("ij,jk->ik", &[&imat(&[&[1, 2], &[3, 4]]), &imat(&[&[5, 6], &[7, 8]])]),
        "einsum_implicit_matmul" => ein("ij,jk", &[&imat(&[&[1, 2], &[3, 4]]), &imat(&[&[5, 6], &[7, 8]])]),
        "einsum_trace" => ein("ii", &[&imat(&[&[1, 2], &[3, 4]])]),
        "einsum_diagonal" => ein("ii->i", &[&imat(&[&[1, 2], &[3, 4]])]),
        "einsum_transpose" => ein("ij->ji", &[&imat(&[&[1, 2, 3], &[4, 5, 6]])]),
        "einsum_implicit_transpose" => ein("ji", &[&imat(&[&[1, 2, 3], &[4, 5, 6]])]),
        "einsum_sum_all" => ein("ij->", &[&imat(&[&[1, 2], &[3, 4]])]),
        "einsum_sum_axis" => ein("ij->j", &[&imat(&[&[1, 2], &[3, 4]])]),
        "einsum_dot" => ein("i,i", &[&int(&[1, 2, 3]), &int(&[4, 5, 6])]),
        "einsum_outer" => ein("i,j->ij", &[&int(&[1, 2]), &int(&[3, 4, 5])]),
        "einsum_batch" => { let x = arange(0_i64, 8, 1).unwrap().reshape(&[2, 2, 2]).unwrap(); ein("bij,bjk->bik", &[&x, &x]) },
        "einsum_ellipsis" => ein("...ij,...jk->...ik", &[&arange(0_i64, 8, 1).unwrap().reshape(&[2, 2, 2]).unwrap(), &arange(0_i64, 4, 1).unwrap().reshape(&[2, 2]).unwrap()]),
        "einsum_ellipsis_sum" => ein("...i->...", &[&arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap()]),
        "einsum_three_operands" => ein("i,i,i->", &[&int(&[1, 2, 3]), &int(&[1, 2, 3]), &int(&[1, 2, 3])]),
        "einsum_broadcast_size_one" => ein("ij,ij->ij", &[&imat(&[&[1, 2, 3]]), &imat(&[&[1, 1, 1], &[2, 2, 2]])]),
        "einsum_float" => arr(einsum("ij,j->i", &[&mat(&[&[0.5, 1.5], &[2.0, 0.25]]), &f(&[2.0, 4.0])])),
        "einsum_spaces" => ein(" i , j -> ij ", &[&int(&[1, 2]), &int(&[1, 1])]),
        "einsum_too_few_operands" => ein("ij,jk->ik", &[&imat(&[&[1, 2], &[3, 4]])]),
        "einsum_too_many_operands" => ein("ij->ij", &[&imat(&[&[1, 2], &[3, 4]]), &imat(&[&[1, 2], &[3, 4]])]),
        "einsum_output_label_missing" => ein("ij->iz", &[&imat(&[&[1, 2], &[3, 4]])]),
        "einsum_wrong_subscript_count" => ein("ijk", &[&imat(&[&[1, 2], &[3, 4]])]),
        "einsum_dimension_mismatch" => arr(einsum("ij,jk", &[&ones::<f64>(&[2, 3]), &ones::<f64>(&[2, 2])])),
        "einsum_invalid_character" => ein("i1", &[&int(&[1, 2])]),
        "einsum_repeated_output" => ein("ij->ii", &[&imat(&[&[1, 2], &[3, 4]])]),
        "einsum_path" => path_text(eps("ij,jk->ik", &[&[2, 3], &[3, 2]], Optimize::Greedy, None)),
        "einsum_path_three" => path_text(eps("i,i,i->", &[&[3], &[3], &[3]], Optimize::Greedy, None)),

        // --- linear algebra
        "la_solve_vector" => lar(linalg::solve(&mat_a(), &f(&[1.0, 2.0]))),
        "la_solve_matrix" => lar(linalg::solve(&mat_m3(), &mat(&[&[1.0, 0.0], &[2.0, 1.0], &[3.0, 4.0]]))),
        "la_solve_batch" => lar(linalg::solve(&stack2(&mat_a(), &mat_s()), &f(&[1.0, 2.0, 3.0, 4.0]).reshape(&[2, 2, 1]).unwrap())),
        "la_solve_ints" => lar(linalg::solve(&imat(&[&[2, 1], &[1, 3]]), &int(&[3, 5]))),
        "la_solve_singular" => lar(linalg::solve(&mat_k(), &f(&[1.0, 2.0]))),
        "la_solve_not_square" => lar(linalg::solve(&mat_t(), &f(&[1.0, 2.0, 3.0]))),
        "la_solve_shape_mismatch" => lar(linalg::solve(&mat_a(), &f(&[1.0, 2.0, 3.0]))),
        "la_solve_1d_matrix" => lar(linalg::solve(&f(&[1.0, 2.0]), &f(&[1.0, 2.0]))),
        "la_inv" => lar(linalg::inv(&mat_a())),
        "la_inv_3x3" => lar(linalg::inv(&mat_m3())),
        "la_inv_batch" => lar(linalg::inv(&stack2(&mat_a(), &mat_s()))),
        "la_inv_ints" => lar(linalg::inv(&imat(&[&[2, 0], &[0, 4]]))),
        "la_inv_singular" => lar(linalg::inv(&mat_k())),
        "la_inv_not_square" => lar(linalg::inv(&mat_t())),
        "la_inv_1d" => lar(linalg::inv(&f(&[1.0, 2.0]))),
        "la_det" => lar(linalg::det(&mat_a())),
        "la_det_3x3" => lar(linalg::det(&mat_m3())),
        "la_det_integers" => lar(linalg::det(&imat(&[&[1, 2], &[3, 4]]))),
        "la_det_singular" => lar(linalg::det(&mat_k())),
        "la_det_batch" => lar(linalg::det(&stack(&[&mat_a(), &mat_s(), &mat_r()], 0).unwrap())),
        "la_det_identity" => lar(linalg::det(&identity::<f64>(4))),
        "la_det_not_square" => lar(linalg::det(&mat_t())),
        "la_slogdet" => linalg::slogdet(&mat_a()).map_or_else(|e| fail(&e), |(s, l)| tupl(&[la(&s), la(&l)])),
        "la_slogdet_negative" => linalg::slogdet(&mat(&[&[1.0, 2.0], &[3.0, 4.0]])).map_or_else(|e| fail(&e), |(s, l)| tupl(&[la(&s), la(&l)])),
        "la_slogdet_singular" => linalg::slogdet(&mat_k()).map_or_else(|e| fail(&e), |(s, l)| tupl(&[la(&s), la(&l)])),
        "la_slogdet_batch" => linalg::slogdet(&stack2(&mat_a(), &mat_s())).map_or_else(|e| fail(&e), |(s, l)| tupl(&[la(&s), la(&l)])),
        "la_cholesky" => lar(linalg::cholesky(&mat_s(), false)),
        "la_cholesky_upper" => lar(linalg::cholesky(&mat_s(), true)),
        "la_cholesky_batch" => lar(linalg::cholesky(&stack2(&mat_s(), &(&eye::<f64>(2, None, 0) * 4.0)), false)),
        "la_cholesky_not_pd" => lar(linalg::cholesky(&mat(&[&[1.0, 2.0], &[2.0, 1.0]]), false)),
        "la_cholesky_not_square" => lar(linalg::cholesky(&mat_t(), false)),
        "la_qr_reduced" => qr_pair(linalg::qr(&mat_t(), QrMode::Reduced)),
        "la_qr_complete" => qr_pair(linalg::qr(&mat_t(), QrMode::Complete)),
        "la_qr_r" => qr_pair(linalg::qr(&mat_t(), QrMode::R)),
        "la_qr_wide" => qr_pair(linalg::qr(&mat_w(), QrMode::Reduced)),
        "la_qr_wide_complete" => qr_pair(linalg::qr(&mat_w(), QrMode::Complete)),
        "la_qr_raw" => qr_pair(linalg::qr(&mat_t(), QrMode::Raw)),
        "la_qr_square" => qr_pair(linalg::qr(&mat_m3(), QrMode::Reduced)),
        "la_qr_1d" => qr_pair(linalg::qr(&f(&[1.0, 2.0]), QrMode::Reduced)),
        "la_eigvals_real" => linalg::eigvals(&mat_a()).map_or_else(|e| fail(&e), |w| {
            let mut re = w.map(|z| z.re).to_vec();
            re.sort_by(|a, b| a.partial_cmp(b).unwrap());
            tupl(&[la(&NdArray::from_values(re)), la(&w.map(|z| z.im))])
        }),
        "la_eigvals_complex" => linalg::eigvals(&mat_r()).map_or_else(|e| fail(&e), |w| lac(&w)),
        "la_eig_real" => linalg::eig(&mat_a()).map_or_else(|e| fail(&e), |e| {
            let w = e.values.map(|z| z.re).to_vec();
            let mut order: Vec<usize> = (0..w.len()).collect();
            order.sort_by(|&i, &j| w[i].partial_cmp(&w[j]).unwrap());
            let vals = NdArray::from_values(order.iter().map(|&i| w[i]).collect());
            let vecs = NdArray::from_fn(&[2, 2], |ix| e.vectors.get(&[ix[0] as isize, order[ix[1]] as isize]).unwrap().re.abs());
            tupl(&[la(&vals), la(&vecs)])
        }),
        "la_eig_real_exact_order" => cplx(linalg::eig(&mat_a())),
        "la_eig_complex" => cplx(linalg::eig(&mat_r())),
        "la_eig_3x3" => cplx(linalg::eig(&mat_m3())),
        "la_eig_symmetric" => cplx(linalg::eig(&mat_s())),
        "la_eig_diagonal" => cplx(linalg::eig(&mat(&[&[3.0, 0.0, 0.0], &[0.0, 1.0, 0.0], &[0.0, 0.0, 2.0]]))),
        "la_eig_not_square" => cplx(linalg::eig(&mat_t())),
        "la_eigh" => pair_la(linalg::eigh(&mat_s(), 'L')),
        "la_eigh_upper" => pair_la(linalg::eigh(&mat(&[&[2.0, 9.0], &[1.0, 3.0]]), 'U')),
        "la_eigh_lower_ignores_upper" => pair_la(linalg::eigh(&mat(&[&[2.0, 99.0], &[1.0, 3.0]]), 'L')),
        "la_eigh_3x3" => pair_la(linalg::eigh(&mat(&[&[2.0, 1.0, 0.0], &[1.0, 3.0, 1.0], &[0.0, 1.0, 4.0]]), 'L')),
        "la_eigh_batch" => pair_la(linalg::eigh(&stack2(&mat_s(), &eye::<f64>(2, None, 0)), 'L')),
        "la_eigh_bad_uplo" => pair_la(linalg::eigh(&mat_s(), 'X')),
        "la_eigvalsh" => lar(linalg::eigvalsh(&mat_s(), 'L')),
        "la_eigvalsh_batch" => lar(linalg::eigvalsh(&stack2(&mat_s(), &eye::<f64>(2, None, 0)), 'L')),
        "la_svd" => svd_text(linalg::svd(&mat_t(), true, true, false)),
        "la_svd_reduced" => svd_text(linalg::svd(&mat_t(), false, true, false)),
        "la_svd_wide" => svd_text(linalg::svd(&mat_w(), true, true, false)),
        "la_svd_wide_reduced" => svd_text(linalg::svd(&mat_w(), false, true, false)),
        "la_svd_square" => svd_text(linalg::svd(&mat_m3(), true, true, false)),
        "la_svd_values_only" => svd_text(linalg::svd(&mat_t(), true, false, false)),
        "la_svd_batch_values" => svd_text(linalg::svd(&stack2(&mat_a(), &mat_s()), true, false, false)),
        "la_svd_reconstructs" => linalg::svd(&mat_t(), false, true, false).map_or_else(|e| fail(&e), |s| {
            let u = s.u.unwrap();
            let scaled = u.zip_with(&s.s, |&x, &d| x * d).unwrap();
            la(&matmul(&scaled, &s.vh.unwrap()).unwrap())
        }),
        "la_svdvals" => lar(linalg::svdvals(&mat_t())),
        "la_svd_1d" => svd_text(linalg::svd(&f(&[1.0, 2.0]), true, true, false)),
        "la_lstsq_square" => lstsq_text(linalg::lstsq(&mat_a(), &f(&[1.0, 2.0]), None)),
        "la_lstsq_overdetermined" => lstsq_text(linalg::lstsq(&mat_t(), &f(&[1.0, 2.0, 2.5]), None)),
        "la_lstsq_matrix_b" => lstsq_text(linalg::lstsq(&mat_t(), &mat(&[&[1.0, 0.0], &[2.0, 1.0], &[2.5, 3.0]]), None)),
        "la_lstsq_underdetermined" => lstsq_text(linalg::lstsq(&mat_w(), &f(&[1.0, 2.0]), None)),
        "la_lstsq_rank_deficient" => lstsq_text(linalg::lstsq(&mat(&[&[1.0, 1.0], &[2.0, 2.0], &[3.0, 3.0]]), &f(&[1.0, 2.0, 3.5]), None)),
        "la_lstsq_rcond" => lstsq_text(linalg::lstsq(&mat_t(), &f(&[1.0, 2.0, 2.5]), Some(0.5))),
        "la_lstsq_incompatible" => lstsq_text(linalg::lstsq(&mat_t(), &f(&[1.0, 2.0]), None)),
        "la_pinv" => lar(linalg::pinv(&mat_t(), None, false)),
        "la_pinv_wide" => lar(linalg::pinv(&mat_w(), None, false)),
        "la_pinv_singular" => lar(linalg::pinv(&mat_k(), None, false)),
        "la_pinv_square" => lar(linalg::pinv(&mat_a(), None, false)),
        "la_pinv_rtol" => lar(linalg::pinv(&mat(&[&[1.0, 0.0], &[0.0, 1e-3]]), Some(1e-1), false)),
        "la_matrix_rank" => tupl(&[mat_a(), mat_k(), mat_t(), mat_w()].map(|m| linalg::matrix_rank(&m, None, false).unwrap().item().unwrap().to_string())),
        "la_matrix_rank_tol" => linalg::matrix_rank(&mat(&[&[1.0, 0.0], &[0.0, 1e-6]]), Some(1e-3), false).unwrap().item().unwrap().to_string(),
        "la_matrix_rank_scalar_vector" => tupl(&[f(&[0.0, 0.0]), f(&[0.0, 1.0])].map(|m| linalg::matrix_rank(&m, None, false).unwrap().item().unwrap().to_string())),
        "la_matrix_rank_batch" => rep(&linalg::matrix_rank(&stack2(&mat_a(), &mat_k()), None, false).unwrap()),
        "la_cond" => lar(linalg::cond(&mat_a(), None)),
        "la_cond_neg2" => lar(linalg::cond(&mat_a(), Some(NormOrd::P(-2.0)))),
        "la_cond_1" => lar(linalg::cond(&mat_a(), Some(NormOrd::P(1.0)))),
        "la_cond_inf" => lar(linalg::cond(&mat_a(), Some(NormOrd::Inf))),
        "la_cond_fro" => lar(linalg::cond(&mat_a(), Some(NormOrd::Fro))),
        "la_cond_nonsquare" => lar(linalg::cond(&mat_t(), None)),
        "la_norm_default" => lar(linalg::norm(&mat_t(), None, None, false)),
        "la_norm_vector" => lar(linalg::norm(&f(&[3.0, 4.0]), None, None, false)),
        "la_norm_vector_1" => lar(linalg::norm(&f(&[3.0, -4.0]), Some(NormOrd::P(1.0)), None, false)),
        "la_norm_vector_inf" => lar(linalg::norm(&f(&[3.0, -4.0]), Some(NormOrd::Inf), None, false)),
        "la_norm_vector_neginf" => lar(linalg::norm(&f(&[3.0, -4.0]), Some(NormOrd::NegInf), None, false)),
        "la_norm_vector_0" => lar(linalg::norm(&f(&[3.0, 0.0, -4.0]), Some(NormOrd::P(0.0)), None, false)),
        "la_norm_vector_p" => lar(linalg::norm(&f(&[1.0, 2.0, 3.0]), Some(NormOrd::P(3.0)), None, false)),
        "la_norm_vector_neg_p" => lar(linalg::norm(&f(&[1.0, 2.0, 4.0]), Some(NormOrd::P(-2.0)), None, false)),
        "la_norm_matrix_fro" => lar(linalg::norm(&mat_t(), Some(NormOrd::Fro), None, false)),
        "la_norm_matrix_nuc" => lar(linalg::norm(&mat_t(), Some(NormOrd::Nuc), None, false)),
        "la_norm_matrix_1" => lar(linalg::norm(&mat_t(), Some(NormOrd::P(1.0)), None, false)),
        "la_norm_matrix_neg1" => lar(linalg::norm(&mat_t(), Some(NormOrd::P(-1.0)), None, false)),
        "la_norm_matrix_inf" => lar(linalg::norm(&mat_t(), Some(NormOrd::Inf), None, false)),
        "la_norm_matrix_neginf" => lar(linalg::norm(&mat_t(), Some(NormOrd::NegInf), None, false)),
        "la_norm_matrix_2" => lar(linalg::norm(&mat_t(), Some(NormOrd::P(2.0)), None, false)),
        "la_norm_matrix_neg2" => lar(linalg::norm(&mat_t(), Some(NormOrd::P(-2.0)), None, false)),
        "la_norm_axis0" => lar(linalg::norm(&mat_t(), None, Some(&[0]), false)),
        "la_norm_axis1" => lar(linalg::norm(&mat_t(), None, Some(&[1]), false)),
        "la_norm_axis_ord" => lar(linalg::norm(&mat_t(), Some(NormOrd::P(1.0)), Some(&[1]), false)),
        "la_norm_keepdims" => lar(linalg::norm(&mat_t(), None, Some(&[1]), true)),
        "la_norm_keepdims_all" => lar(linalg::norm(&mat_t(), None, None, true)),
        "la_norm_two_axes" => lar(linalg::norm(&cube().astype::<f64>().unwrap(), None, Some(&[1, 2]), false)),
        "la_norm_two_axes_ord" => lar(linalg::norm(&cube().astype::<f64>().unwrap(), Some(NormOrd::P(1.0)), Some(&[0, 2]), false)),
        "la_norm_ints" => lar(linalg::norm(&int(&[3, 4]), None, None, false)),
        "la_norm_bad_ord_vector" => lar(linalg::norm(&f(&[1.0, 2.0]), Some(NormOrd::Nuc), None, false)),
        "la_norm_bad_ord_matrix" => lar(linalg::norm(&mat_t(), Some(NormOrd::P(3.0)), None, false)),
        "la_norm_3d_ord" => lar(linalg::norm(&cube().astype::<f64>().unwrap(), Some(NormOrd::P(1.0)), None, false)),
        "la_norm_duplicate_axes" => lar(linalg::norm(&mat_t(), None, Some(&[0, 0]), false)),
        "la_norm_empty" => lar(linalg::norm(&f(&[]), None, None, false)),
        "la_vector_norm" => lar(linalg::vector_norm(&mat_t(), None, None, false)),
        "la_vector_norm_axis" => lar(linalg::vector_norm(&mat_t(), Some(1), None, false)),
        "la_vector_norm_ord" => lar(linalg::vector_norm(&mat_t(), Some(0), Some(NormOrd::P(1.0)), false)),
        "la_vector_norm_keepdims" => lar(linalg::vector_norm(&mat_t(), Some(0), None, true)),
        "la_matrix_norm" => lar(linalg::matrix_norm(&mat_t(), NormOrd::Fro, false)),
        "la_matrix_norm_ord" => lar(linalg::matrix_norm(&mat_t(), NormOrd::P(1.0), false)),
        "la_matrix_norm_keepdims" => lar(linalg::matrix_norm(&mat_t(), NormOrd::Fro, true)),
        "la_matrix_norm_batch" => lar(linalg::matrix_norm(&stack2(&mat_a(), &mat_s()), NormOrd::Inf, false)),
        "la_matrix_power" => lar(linalg::matrix_power(&mat_a(), 3)),
        "la_matrix_power_zero" => lar(linalg::matrix_power(&mat_a(), 0)),
        "la_matrix_power_negative" => lar(linalg::matrix_power(&mat_a(), -2)),
        "la_matrix_power_one" => lar(linalg::matrix_power(&mat_a(), 1)),
        "la_matrix_power_big" => lar(linalg::matrix_power(&mat(&[&[1.0, 1.0], &[1.0, 0.0]]), 20)),
        "la_matrix_power_singular_negative" => lar(linalg::matrix_power(&mat_k(), -1)),
        "la_matrix_power_batch" => lar(linalg::matrix_power(&stack2(&mat_a(), &mat_s()), 2)),
        "la_matrix_power_not_square" => lar(linalg::matrix_power(&mat_t(), 2)),
        "la_multi_dot" => lar(linalg::multi_dot(&[&mat_t(), &mat_w(), &mat_t()])),
        "la_multi_dot_vectors" => lar(linalg::multi_dot(&[&f(&[1.0, 2.0]), &mat_a(), &f(&[1.0, 1.0])])),
        "la_multi_dot_two" => lar(linalg::multi_dot(&[&mat_a(), &mat_s()])),
        "la_multi_dot_one" => lar(linalg::multi_dot(&[&mat_a()])),
        "la_multi_dot_inner_not_matrix" => lar(linalg::multi_dot(&[&mat_a(), &f(&[1.0, 2.0]), &mat_a()])),
        "la_tensorinv" => lar(linalg::tensorinv(&eye::<f64>(4, None, 0).reshape(&[4, 2, 2]).unwrap(), 1)),
        "la_tensorinv_values" => lar(linalg::tensorinv(&mat(&[&[2.0, 0.0], &[0.0, 4.0]]), 1)),
        "la_tensorinv_shape" => shape_of(linalg::tensorinv(&eye::<f64>(6, None, 0).reshape(&[6, 2, 3]).unwrap(), 1)),
        "la_tensorinv_not_square" => lar(linalg::tensorinv(&ones::<f64>(&[2, 3, 4]), 1)),
        "la_tensorsolve" => lar(linalg::tensorsolve(&(&eye::<f64>(6, None, 0).reshape(&[2, 3, 6]).unwrap() * 2.0), &arange(0.0_f64, 6.0, 1.0).unwrap().reshape(&[2, 3]).unwrap(), None)),
        "la_tensorsolve_shape" => shape_of(linalg::tensorsolve(&eye::<f64>(6, None, 0).reshape(&[2, 3, 6]).unwrap(), &ones::<f64>(&[2, 3]), None)),
        "la_trace" => arr(linalg::trace(&arange(0_i64, 8, 1).unwrap().reshape(&[2, 2, 2]).unwrap(), 0)),
        "la_trace_offset" => arr(linalg::trace(&arange(0_i64, 9, 1).unwrap().reshape(&[3, 3]).unwrap(), 1)),
        "la_diagonal" => arr(linalg::diagonal(&arange(0_i64, 8, 1).unwrap().reshape(&[2, 2, 2]).unwrap(), 0)),
        "la_diagonal_offset" => arr(linalg::diagonal(&arange(0_i64, 9, 1).unwrap().reshape(&[3, 3]).unwrap(), -1)),
        "la_cross" => arr(linalg::cross(&int(&[1, 0, 0]), &int(&[0, 1, 0]), -1)),
        "la_cross_axis" => arr(linalg::cross(&imat(&[&[1, 0], &[0, 1], &[0, 0]]), &imat(&[&[0, 0], &[0, 0], &[1, 1]]), 0)),
        "la_cross_mismatch" => arr(linalg::cross(&int(&[1, 0]), &int(&[0, 1]), -1)),
        "la_matrix_transpose" => nested(&linalg::matrix_transpose(&arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap()).unwrap().tolist()),
        "la_outer" => arr(linalg::outer(&int(&[1, 2]), &int(&[3, 4]))),
        "la_matmul" => arr(linalg::matmul(&imat(&[&[1, 2], &[3, 4]]), &int(&[1, 1]))),
        "la_tensordot" => { let x = arange(0_i64, 4, 1).unwrap().reshape(&[2, 2]).unwrap(); arr(linalg::tensordot(&x, &x, &Axes::Last(1))) },
        "la_vecdot" => arr(linalg::vecdot(&int(&[1, 2, 3]), &int(&[4, 5, 6]), -1)),

        // --- pairwise summation
        "sum_pairwise_1d" => arr(series(1000).sum(None)),
        "sum_pairwise_short" => format!("[{}]", [1, 7, 8, 9, 15, 16, 17, 100, 127, 128, 129, 130].iter().map(|&n| series(n).sum(None).unwrap().item().unwrap().py_repr()).collect::<Vec<_>>().join(", ")),
        "sum_pairwise_long" => format!("[{}]", [255, 256, 257, 500, 1023, 4097].iter().map(|&n| series(n).sum(None).unwrap().item().unwrap().py_repr()).collect::<Vec<_>>().join(", ")),
        "sum_pairwise_rows" => arr(series(6000).reshape(&[20, 300]).unwrap().sum(Some(1))),
        "sum_sequential_columns" => arr(series(6000).reshape(&[300, 20]).unwrap().sum(Some(0))),
        "sum_pairwise_all_2d" => arr(series(6000).reshape(&[20, 300]).unwrap().sum(None)),
        "sum_pairwise_3d_last" => arr(series(6000).reshape(&[4, 30, 50]).unwrap().sum(Some(2))),
        "sum_sequential_3d_middle" => arr(series(6000).reshape(&[4, 30, 50]).unwrap().sum(Some(1))),
        "sum_fortran_axis0" => arr(series(6000).reshape(&[20, 300]).unwrap().t().sum(Some(0))),
        "sum_fortran_all" => arr(series(6000).reshape(&[20, 300]).unwrap().t().sum(None)),
        "sum_strided" => arr(series(3000).slice(&[colon().by(3)]).unwrap().sum(None)),
        "mean_pairwise" => arr(series(1000).mean(None)),
        "mean_pairwise_rows" => arr(series(6000).reshape(&[20, 300]).unwrap().mean(Some(1))),
        "var_pairwise" => arr(series(1000).var(None)),
        "std_pairwise_rows" => arr(series(6000).reshape(&[20, 300]).unwrap().std(Some(1))),
        "var_sequential_columns" => arr(series(6000).reshape(&[300, 20]).unwrap().var(Some(0))),
        "mean_fn_pairwise" => arr(mean(&series(777), None)),
        "var_fn_pairwise" => arr(var(&series(777), None, 1)),

        // --- stacks and hermitian
        "la_eigvals_batch" => linalg::eigvals(&stack2(&mat_a(), &mat_r())).map_or_else(|e| fail(&e), |w| lac(&w)),
        "la_eig_batch" => cplx(linalg::eig(&stack2(&mat_a(), &mat_r()))),
        "la_eig_batch_shapes" => {
            let stack = stack(&[&stack(&[&mat_a(), &mat_r(), &mat_s()], 0).unwrap(), &stack(&[&mat_a(), &mat_a(), &mat_s()], 0).unwrap()], 0).unwrap();
            linalg::eig(&stack).map_or_else(|e| fail(&e), |e| tupl(&[tup(e.values.shape()), tup(e.vectors.shape())]))
        },
        "la_eig_batch_not_square" => cplx(linalg::eig(&ones::<f64>(&[2, 2, 3]))),
        "la_eig_batch_1d" => cplx(linalg::eig(&ones::<f64>(&[3]))),
        "la_qr_batch" => qr_pair(linalg::qr(&stack2(&mat_t(), &flip(&mat_t(), Some(0)).unwrap()), QrMode::Reduced)),
        "la_qr_batch_complete" => qr_pair(linalg::qr(&stack2(&mat_t(), &flip(&mat_t(), Some(0)).unwrap()), QrMode::Complete)),
        "la_qr_batch_r" => qr_pair(linalg::qr(&stack2(&mat_t(), &flip(&mat_t(), Some(0)).unwrap()), QrMode::R)),
        "la_qr_batch_raw" => qr_pair(linalg::qr(&stack2(&mat_t(), &flip(&mat_t(), Some(0)).unwrap()), QrMode::Raw)),
        "la_qr_batch_shapes" => {
            let two = stack2(&mat_w(), &mat_w());
            let four = stack(&[&two, &two], 0).unwrap();
            linalg::qr(&four, QrMode::Reduced).map_or_else(|e| fail(&e), |q| tupl(&[tup(q.q.unwrap().shape()), tup(q.r.shape())]))
        },
        "la_lstsq_stack" => lstsq_text(linalg::lstsq(&stack2(&mat_t(), &mat_t()), &ones::<f64>(&[2, 3]), None)),
        "la_svd_hermitian" => svd_text(linalg::svd(&mat_s(), true, true, true)),
        "la_svd_hermitian_indefinite" => svd_text(linalg::svd(&mat(&[&[1.0, 2.0], &[2.0, 1.0]]), true, true, true)),
        "la_svd_hermitian_3x3" => svd_text(linalg::svd(&mat(&[&[2.0, -1.0, 0.0], &[-1.0, 2.0, -1.0], &[0.0, -1.0, 2.0]]), true, true, true)),
        "la_svd_hermitian_3x3_indefinite" => svd_text(linalg::svd(&indefinite(), true, true, true)),
        "la_svd_hermitian_values" => svd_text(linalg::svd(&indefinite(), true, false, true)),
        "la_svd_hermitian_batch" => svd_text(linalg::svd(&stack2(&mat_s(), &mat(&[&[1.0, 2.0], &[2.0, 1.0]])), true, true, true)),
        "la_svd_hermitian_batch_values" => svd_text(linalg::svd(&stack2(&mat_s(), &mat(&[&[1.0, 2.0], &[2.0, 1.0]])), true, false, true)),
        "la_svd_hermitian_ignores_upper" => svd_text(linalg::svd(&mat(&[&[2.0, 99.0], &[1.0, 3.0]]), true, true, true)),
        "la_svd_hermitian_not_square" => svd_text(linalg::svd(&mat_t(), true, true, true)),
        "la_svd_hermitian_reconstructs" => linalg::svd(&indefinite(), true, true, true).map_or_else(|e| fail(&e), |s| {
            let scaled = s.u.unwrap().zip_with(&s.s, |&x, &d| x * d).unwrap();
            la(&matmul(&scaled, &s.vh.unwrap()).unwrap())
        }),
        "la_pinv_hermitian" => lar(linalg::pinv(&indefinite(), None, true)),
        "la_pinv_hermitian_singular" => lar(linalg::pinv(&mat(&[&[1.0, 1.0], &[1.0, 1.0]]), None, true)),
        "la_matrix_rank_hermitian" => tupl(&[mat(&[&[1.0, 1.0], &[1.0, 1.0]]), indefinite()].map(|m| linalg::matrix_rank(&m, None, true).unwrap().item().unwrap().to_string())),

        // --- einsum path reports and optimized einsum
        "einsum_path_report" => path_report(eps("ij,jk->ik", &[&[2, 3], &[3, 2]], Optimize::Greedy, None)),
        "einsum_path_chain_greedy" => path_both(eps("ij,jk,kl->il", &[&[10, 100], &[100, 5], &[5, 50]], Optimize::Greedy, None)),
        "einsum_path_chain_optimal" => path_both(eps("ij,jk,kl->il", &[&[10, 100], &[100, 5], &[5, 50]], Optimize::Optimal, None)),
        "einsum_path_chain_off" => path_both(eps("ij,jk,kl->il", &[&[10, 100], &[100, 5], &[5, 50]], Optimize::Off, None)),
        "einsum_path_four_greedy" => path_both(eps("ab,bc,cd,de->ae", &[&[4, 50], &[50, 6], &[6, 60], &[60, 3]], Optimize::Greedy, None)),
        "einsum_path_four_optimal" => path_both(eps("ab,bc,cd,de->ae", &[&[4, 50], &[50, 6], &[6, 60], &[60, 3]], Optimize::Optimal, None)),
        "einsum_path_outer" => path_both(eps("i,j,k->ijk", &[&[2], &[3], &[4]], Optimize::Greedy, None)),
        "einsum_path_trace" => path_both(eps("ii->i", &[&[3, 3]], Optimize::Greedy, None)),
        "einsum_path_batch" => path_both(eps("bij,bjk->bik", &[&[4, 2, 3], &[4, 3, 5]], Optimize::Greedy, None)),
        "einsum_path_memory_limit" => path_both(eps("ij,jk,kl->il", &[&[10, 100], &[100, 5], &[5, 50]], Optimize::Greedy, Some(100))),
        "einsum_path_explicit" => path_both(eps("ij,jk,kl->il", &[&[10, 100], &[100, 5], &[5, 50]], Optimize::Explicit(vec![vec![1, 2], vec![0, 1]]), None)),
        "einsum_path_explicit_incomplete" => path_both(eps("ij,jk,kl->il", &[&[10, 100], &[100, 5], &[5, 50]], Optimize::Explicit(vec![vec![0, 1]]), None)),
        "einsum_path_implicit" => path_both(eps("ij,jk", &[&[2, 3], &[3, 2]], Optimize::Greedy, None)),
        "einsum_path_shape_mismatch" => path_both(eps("ij,jk", &[&[2, 3], &[4, 2]], Optimize::Greedy, None)),
        "einsum_path_inner_product" => path_both(eps("i,i,i->", &[&[3], &[3], &[3]], Optimize::Greedy, None)),
        "einsum_path_star" => path_both(eps("ab,ac,ad->bcd", &[&[5, 2], &[5, 3], &[5, 4]], Optimize::Greedy, None)),
        "einsum_optimized" => arr(einsum_optimized("ij,jk,kl->il", &[&arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap(), &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap(), &arange(0_i64, 8, 1).unwrap().reshape(&[4, 2]).unwrap()])),
        "einsum_optimized_four" => arr(einsum_optimized("ab,bc,cd,de->ae", &[&arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap(), &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap(), &arange(0_i64, 8, 1).unwrap().reshape(&[4, 2]).unwrap(), &arange(0_i64, 10, 1).unwrap().reshape(&[2, 5]).unwrap()])),
        "einsum_optimized_star" => arr(einsum_optimized("ab,ac,ad->bcd", &[&arange(0_i64, 6, 1).unwrap().reshape(&[3, 2]).unwrap(), &arange(0_i64, 9, 1).unwrap().reshape(&[3, 3]).unwrap(), &arange(0_i64, 12, 1).unwrap().reshape(&[3, 4]).unwrap()])),
        "einsum_optimized_trace_product" => arr(einsum_optimized("ii,jj->", &[&arange(0_i64, 9, 1).unwrap().reshape(&[3, 3]).unwrap(), &arange(0_i64, 4, 1).unwrap().reshape(&[2, 2]).unwrap()])),

        // --- fft
        "fft_roundtrip" => fz(nfft::ifft(&nfft::fft(&xc(37), None, -1, Norm::Backward).unwrap(), None, -1, Norm::Backward)),
        "fft_norm_backward" => fz(nfft::fft(&xc(7), None, -1, Norm::Backward)),
        "fft_norm_ortho" => fz(nfft::fft(&xc(7), None, -1, Norm::Ortho)),
        "fft_norm_forward" => fz(nfft::fft(&xc(7), None, -1, Norm::Forward)),
        "fft_inverse_norm_ortho" => fz(nfft::ifft(&xc(7), None, -1, Norm::Ortho)),
        "fft_inverse_norm_forward" => fz(nfft::ifft(&xc(7), None, -1, Norm::Forward)),
        "fft_norm_invalid" => Norm::parse(Some("nonsense")).map_or_else(|e| fail(&e), |_| "ok".to_string()),
        "fft_n_crops" => fz(nfft::fft(&xc(10), Some(6), -1, Norm::Backward)),
        "fft_n_pads" => fz(nfft::fft(&xc(6), Some(10), -1, Norm::Backward)),
        "fft_n_zero" => fz(nfft::fft(&xc(6), Some(0), -1, Norm::Backward)),
        "fft_axis0" => fz(nfft::fft(&xcs(12, &[3, 4]), None, 0, Norm::Backward)),
        "fft_axis_negative" => fz(nfft::fft(&xcs(12, &[3, 4]), None, -2, Norm::Backward)),
        "fft_axis_default_last" => fz(nfft::fft(&xcs(12, &[3, 4]), None, -1, Norm::Backward)),
        "fft_axis_out_of_range" => fz(nfft::fft(&xcs(12, &[3, 4]), None, 2, Norm::Backward)),
        "fft_ints" => fz(nfft::fft(&int(&[1, 2, 3, 4, 5]), None, -1, Norm::Backward)),
        "fft_empty" => fz(nfft::fft(&f(&[]), None, -1, Norm::Backward)),
        "fft_rfft_n" => fz(nfft::rfft(&xr(10), Some(7), -1, Norm::Backward)),
        "fft_rfft_axis" => fz(nfft::rfft(&xr(12).reshape(&[3, 4]).unwrap(), None, 0, Norm::Backward)),
        "fft_irfft_n_even" => fr(nfft::irfft(&xc(5), Some(8), -1, Norm::Backward)),
        "fft_irfft_n_odd" => fr(nfft::irfft(&xc(5), Some(9), -1, Norm::Backward)),
        "fft_irfft_n_short" => fr(nfft::irfft(&xc(8), Some(6), -1, Norm::Backward)),
        "fft_irfft_roundtrip" => fr(nfft::irfft(&nfft::rfft(&xr(15), None, -1, Norm::Backward).unwrap(), Some(15), -1, Norm::Backward)),
        "fft_irfft_ortho" => fr(nfft::irfft(&xc(5), None, -1, Norm::Ortho)),
        "fft_irfft_forward" => fr(nfft::irfft(&xc(5), None, -1, Norm::Forward)),
        "fft_hfft" => fr(nfft::hfft(&xc(5), None, -1, Norm::Backward)),
        "fft_hfft_n" => fr(nfft::hfft(&xc(5), Some(7), -1, Norm::Backward)),
        "fft_hfft_ortho" => fr(nfft::hfft(&xc(5), None, -1, Norm::Ortho)),
        "fft_hfft_forward" => fr(nfft::hfft(&xc(5), None, -1, Norm::Forward)),
        "fft_ihfft" => fz(nfft::ihfft(&xr(8), None, -1, Norm::Backward)),
        "fft_ihfft_odd" => fz(nfft::ihfft(&xr(9), None, -1, Norm::Backward)),
        "fft_ihfft_ortho" => fz(nfft::ihfft(&xr(8), None, -1, Norm::Ortho)),
        "fft_fft2" => fz(nfft::fft2(&xcs(24, &[4, 6]), None, None, Norm::Backward)),
        "fft_fft2_odd" => fz(nfft::fft2(&xcs(15, &[3, 5]), None, None, Norm::Backward)),
        "fft_ifft2" => fz(nfft::ifft2(&xcs(24, &[4, 6]), None, None, Norm::Backward)),
        "fft_fft2_s" => fz(nfft::fft2(&xcs(24, &[4, 6]), Some(&[3, 8]), None, Norm::Backward)),
        "fft_fft2_axes" => fz(nfft::fft2(&xcs(24, &[2, 3, 4]), None, Some(&[0, 2]), Norm::Backward)),
        "fft_fft2_default_axes_3d" => fz(nfft::fft2(&xcs(24, &[2, 3, 4]), None, None, Norm::Backward)),
        "fft_fft2_ortho" => fz(nfft::fft2(&xcs(24, &[4, 6]), None, None, Norm::Ortho)),
        "fft_fftn" => fz(nfft::fftn(&xcs(24, &[2, 3, 4]), None, None, Norm::Backward)),
        "fft_fftn_s" => fz(nfft::fftn(&xcs(24, &[2, 3, 4]), Some(&[2, 4]), None, Norm::Backward)),
        "fft_fftn_axes" => fz(nfft::fftn(&xcs(24, &[2, 3, 4]), None, Some(&[1, 2]), Norm::Backward)),
        "fft_fftn_s_axes" => fz(nfft::fftn(&xcs(24, &[2, 3, 4]), Some(&[5, 2]), Some(&[0, 2]), Norm::Backward)),
        "fft_fftn_shape_mismatch" => fz(nfft::fftn(&xcs(24, &[2, 3, 4]), Some(&[2]), Some(&[0, 1]), Norm::Backward)),
        "fft_ifftn" => fz(nfft::ifftn(&xcs(24, &[2, 3, 4]), None, None, Norm::Backward)),
        "fft_ifftn_roundtrip" => { let x = xcs(24, &[2, 3, 4]); fz(nfft::ifftn(&nfft::fftn(&x, None, None, Norm::Backward).unwrap(), None, None, Norm::Backward)) },
        "fft_rfft2" => fz(nfft::rfft2(&xr(24).reshape(&[4, 6]).unwrap(), None, None, Norm::Backward)),
        "fft_rfftn" => fz(nfft::rfftn(&xr(24).reshape(&[2, 3, 4]).unwrap(), None, None, Norm::Backward)),
        "fft_rfftn_s" => fz(nfft::rfftn(&xr(24).reshape(&[2, 3, 4]).unwrap(), Some(&[3, 5]), None, Norm::Backward)),
        "fft_irfft2" => fr(nfft::irfft2(&xcs(24, &[4, 6]), None, None, Norm::Backward)),
        "fft_irfft2_roundtrip" => fr(nfft::irfft2(&nfft::rfft2(&xr(24).reshape(&[4, 6]).unwrap(), None, None, Norm::Backward).unwrap(), Some(&[4, 6]), None, Norm::Backward)),
        "fft_irfftn" => fr(nfft::irfftn(&xcs(24, &[2, 3, 4]), None, None, Norm::Backward)),
        "fft_irfftn_s" => fr(nfft::irfftn(&nfft::rfftn(&xr(24).reshape(&[2, 3, 4]).unwrap(), None, None, Norm::Backward).unwrap(), Some(&[2, 3, 4]), None, Norm::Backward)),
        "fftfreq_even" => arr(nfft::fftfreq(8, 1.0)),
        "fftfreq_odd" => arr(nfft::fftfreq(9, 0.25)),
        "fftfreq_one" => arr(nfft::fftfreq(1, 1.0)),
        "fftfreq_zero" => arr(nfft::fftfreq(0, 1.0)),
        "fftfreq_spacing" => arr(nfft::fftfreq(10, 0.1)),
        "rfftfreq_even" => arr(nfft::rfftfreq(8, 1.0)),
        "rfftfreq_odd" => arr(nfft::rfftfreq(9, 0.25)),
        "rfftfreq_one" => arr(nfft::rfftfreq(1, 1.0)),
        "rfftfreq_spacing" => arr(nfft::rfftfreq(10, 0.1)),
        "fftshift_even" => arr(nfft::fftshift(&arange(0_i64, 8, 1).unwrap(), None)),
        "fftshift_odd" => arr(nfft::fftshift(&arange(0_i64, 7, 1).unwrap(), None)),
        "ifftshift_even" => arr(nfft::ifftshift(&arange(0_i64, 8, 1).unwrap(), None)),
        "ifftshift_odd" => arr(nfft::ifftshift(&arange(0_i64, 7, 1).unwrap(), None)),
        "fftshift_2d" => arr(nfft::fftshift(&arange(0_i64, 20, 1).unwrap().reshape(&[4, 5]).unwrap(), None)),
        "fftshift_axes" => arr(nfft::fftshift(&arange(0_i64, 20, 1).unwrap().reshape(&[4, 5]).unwrap(), Some(&[1]))),
        "ifftshift_2d" => arr(nfft::ifftshift(&arange(0_i64, 20, 1).unwrap().reshape(&[4, 5]).unwrap(), None)),
        "fftshift_roundtrip" => { let x = arange(0_i64, 35, 1).unwrap().reshape(&[5, 7]).unwrap(); b(nfft::ifftshift(&nfft::fftshift(&x, None).unwrap(), None).unwrap() == x) },
        "fftshift_axis_out_of_range" => arr(nfft::fftshift(&arange(0_i64, 6, 1).unwrap(), Some(&[1]))),

        // --- windows
        "approx_bartlett" => format!("[{}]", [0, 1, 2, 5, 12].iter().map(|&m| list12(&bartlett(m))).collect::<Vec<_>>().join(", ")),
        "approx_blackman" => format!("[{}]", [0, 1, 2, 5, 12].iter().map(|&m| list12(&blackman(m))).collect::<Vec<_>>().join(", ")),
        "approx_hamming" => format!("[{}]", [0, 1, 2, 5, 12].iter().map(|&m| list12(&hamming(m))).collect::<Vec<_>>().join(", ")),
        "approx_hanning" => format!("[{}]", [0, 1, 2, 5, 12].iter().map(|&m| list12(&hanning(m))).collect::<Vec<_>>().join(", ")),
        "approx_kaiser" => format!("[{}]", [(0, 5.0), (1, 5.0), (2, 5.0), (5, 0.0), (5, 5.0), (12, 14.0)].iter().map(|&(m, beta)| list12(&kaiser(m, beta))).collect::<Vec<_>>().join(", ")),

        // --- emath
        "approx_emath_sqrt" => roc12(emath::sqrt(&emath_x())),
        "approx_emath_sqrt_real" => roc12(emath::sqrt(&f(&[0.25, 1.0, 4.0]))),
        "approx_emath_sqrt_int" => roc12(emath::sqrt(&int(&[4, 9]))),
        "approx_emath_log" => roc12(emath::log(&emath_x())),
        "approx_emath_log_real" => roc12(emath::log(&f(&[0.5, 1.0, 2.0]))),
        "approx_emath_log2" => roc12(emath::log2(&emath_x())),
        "approx_emath_log2_real" => roc12(emath::log2(&f(&[0.5, 1.0, 8.0]))),
        "approx_emath_log10" => roc12(emath::log10(&f(&[-100.0, -1.0, 0.0, 10.0, 1000.0]))),
        "approx_emath_log10_real" => roc12(emath::log10(&f(&[0.1, 10.0, 1000.0]))),
        "approx_emath_logn" => roc12(emath::logn(3.0, &emath_x())),
        "approx_emath_logn_real" => roc12(emath::logn(2.0, &f(&[1.0, 2.0, 8.0]))),
        "approx_emath_logn_negative_base" => roc12(emath::logn(-2.0, &f(&[1.0, 2.0, 8.0]))),
        "approx_emath_arccos" => roc12(emath::arccos(&emath_x())),
        "approx_emath_arccos_real" => roc12(emath::arccos(&f(&[-1.0, 0.0, 0.5, 1.0]))),
        "approx_emath_arcsin" => roc12(emath::arcsin(&emath_x())),
        "approx_emath_arcsin_real" => roc12(emath::arcsin(&f(&[-1.0, 0.0, 0.5, 1.0]))),
        "approx_emath_arctanh" => roc12(emath::arctanh(&emath_x())),
        "approx_emath_arctanh_real" => roc12(emath::arctanh(&f(&[-0.5, 0.0, 0.5]))),
        "approx_emath_power" => emath::power(&f(&[-4.0, 4.0]), &f(&[0.5])).map_or_else(|e| fail(&e), roc12),
        "approx_emath_power_int" => emath::power(&f(&[-8.0]), &int(&[3])).map_or_else(|e| fail(&e), roc12),
        "approx_emath_power_negative_exponent" => emath::power(&f(&[-2.0, 4.0]), &int(&[-2, -1])).map_or_else(|e| fail(&e), roc12),
        "approx_emath_power_fractional" => emath::power(&f(&[-8.0, 8.0]), &f(&[1.0 / 3.0, 1.0 / 3.0])).map_or_else(|e| fail(&e), roc12),
        "approx_emath_power_real" => emath::power(&f(&[2.0, 3.0]), &int(&[2, -1])).map_or_else(|e| fail(&e), roc12),
        "approx_emath_power_zero" => emath::power(&f(&[-2.0]), &int(&[0])).map_or_else(|e| fail(&e), roc12),
        "approx_emath_power_large_integer" => emath::power(&f(&[-1.5]), &int(&[7])).map_or_else(|e| fail(&e), roc12),

        // --- poly and poly1d functions
        "la_poly_roots_vector" => roc_la_result(poly(&f(&[1.0, 2.0, 3.0]))),
        "la_poly_matrix" => roc_la_result(poly(&mat_poly(&[&[1.0, 2.0], &[3.0, 4.0]]))),
        "la_poly_matrix_rotation" => roc_la_result(poly(&mat_poly(&[&[0.0, -1.0], &[1.0, 0.0]]))),
        "la_poly_single" => roc_la_result(poly(&f(&[5.0]))),
        "la_poly_3d" => roc_la_result(poly(&ones::<f64>(&[2, 2, 2]))),
        "la_poly_nonsquare" => roc_la_result(poly(&ones::<f64>(&[2, 3]))),
        "la_roots_real" => roc_la_result(roots(&f(&[1.0, -6.0, 11.0, -6.0]))),
        "la_roots_leading_zeros" => roc_la_result(roots(&f(&[0.0, 0.0, 1.0, -3.0, 2.0]))),
        "la_roots_complex" => roc_la_result(roots(&f(&[1.0, 0.0, 1.0]))),
        "la_roots_constant" => roc_la_result(roots(&f(&[2.0]))),
        "la_roots_trailing_zeros" => roc_la_result(roots(&f(&[1.0, 2.0, 0.0, 0.0]))),
        "la_roots_all_zero" => roc_la_result(roots(&f(&[0.0, 0.0]))),
        "la_roots_linear" => roc_la_result(roots(&f(&[2.0, -4.0]))),
        "la_roots_quartic" => roc_la_result(roots(&f(&[1.0, 0.0, -5.0, 0.0, 4.0]))),
        "la_roots_2d" => roc_la_result(roots(&ones::<f64>(&[2, 2]))),
        "polyadd" => lst(&polyadd(&f(&[1.0, 2.0, 3.0]), &f(&[4.0, 5.0]))),
        "polyadd_equal_length" => lst(&polyadd(&f(&[1.0, 2.0]), &f(&[3.0, 4.0]))),
        "polysub" => lst(&polysub(&f(&[1.0, 2.0, 3.0]), &f(&[4.0, 5.0]))),
        "polysub_longer_second" => lst(&polysub(&f(&[1.0]), &f(&[1.0, 2.0, 3.0]))),
        "polymul" => lst(&polymul(&f(&[1.0, 2.0]), &f(&[1.0, -2.0]))),
        "polymul_scalar" => lst(&polymul(&f(&[3.0]), &f(&[1.0, 2.0]))),
        "approx_polydiv" => pair12(&polydiv(&f(&[1.0, -3.0, 2.0]), &f(&[1.0, -1.0]))),
        "approx_polydiv_remainder" => pair12(&polydiv(&f(&[1.0, 0.0, 0.0, 1.0]), &f(&[1.0, 1.0, 1.0]))),
        "approx_polydiv_smaller_dividend" => pair12(&polydiv(&f(&[1.0, 2.0]), &f(&[1.0, 0.0, 1.0]))),
        "approx_polydiv_trims_remainder" => pair12(&polydiv(&f(&[1.0, 2.0, 3.0]), &f(&[1.0, 2.0, 3.0]))),
        "approx_polydiv_ints" => pair12(&polydiv(&int(&[1, 3, 2]).astype::<f64>().unwrap(), &int(&[1, 1]).astype::<f64>().unwrap())),
        "polyder" => lst(&polyder(&f(&[1.0, 2.0, 3.0, 4.0]), 1).unwrap()),
        "polyder_m" => lst(&polyder(&f(&[1.0, 2.0, 3.0, 4.0]), 2).unwrap()),
        "polyder_zero_order" => lst(&polyder(&f(&[1.0, 2.0]), 0).unwrap()),
        "polyder_constant" => lst(&polyder(&f(&[5.0]), 1).unwrap()),
        "polyder_past_degree" => lst(&polyder(&f(&[1.0, 2.0, 3.0]), 5).unwrap()),
        "approx_polyint" => list12(&polyint(&f(&[3.0, 2.0, 1.0]), 1, None).unwrap()),
        "approx_polyint_k" => list12(&polyint(&f(&[3.0, 2.0, 1.0]), 1, Some(&[7.0])).unwrap()),
        "approx_polyint_m" => list12(&polyint(&f(&[3.0, 2.0, 1.0]), 2, None).unwrap()),
        "approx_polyint_m_k" => list12(&polyint(&f(&[3.0, 2.0, 1.0]), 2, Some(&[1.0, 2.0])).unwrap()),
        "approx_polyint_one_k_for_all" => list12(&polyint(&f(&[3.0, 2.0, 1.0]), 2, Some(&[4.0])).unwrap()),
        "polyint_too_few_k" => arr(polyint(&f(&[3.0, 2.0, 1.0]), 3, Some(&[1.0, 2.0]))),
        "polyval" => lst(&polyval(&f(&[1.0, 2.0, 3.0]), &f(&[0.0, 1.0, 2.0, -1.5]))),
        "polyval_scalar" => polyval(&f(&[1.0, 2.0, 3.0]), &f(&[2.0])).to_vec()[0].py_repr(),
        "polyval_matrix" => lst(&polyval(&f(&[2.0, 0.0, -1.0]), &mat(&[&[1.0, 2.0], &[3.0, 4.0]]))),
        "polyval_empty_coefficients" => lst(&polyval(&f(&[]), &f(&[1.0, 2.0]))),
        "la_polyfit" => polyfit(&f(&[0.0, 1.0, 2.0, 3.0]), &f(&[1.0, 3.0, 7.0, 13.0]), 2, None, None, None).map_or_else(|e| fail(&e), |p| la(&p.coefficients)),
        "la_polyfit_line" => polyfit(&f(&[0.0, 1.0, 2.0, 3.0, 4.0]), &f(&[1.0, 2.9, 5.1, 7.0, 9.2]), 1, None, None, None).map_or_else(|e| fail(&e), |p| la(&p.coefficients)),
        "la_polyfit_full" => polyfit(&f(&[0.0, 1.0, 2.0, 3.0, 4.0]), &f(&[1.0, 2.9, 5.1, 7.0, 9.2]), 1, None, None, None)
            .map_or_else(|e| fail(&e), |p| tupl(&[la(&p.coefficients), la(&p.residuals), p.rank.to_string(), la(&p.singular_values), lsg(p.rcond).py_repr()])),
        "la_polyfit_weights" => polyfit(&f(&[0.0, 1.0, 2.0, 3.0, 4.0]), &f(&[1.0, 2.9, 5.1, 7.0, 9.2]), 1, None, Some(&f(&[1.0, 2.0, 1.0, 2.0, 1.0])), None).map_or_else(|e| fail(&e), |p| la(&p.coefficients)),
        "la_polyfit_cov" => polyfit(&f(&[0.0, 1.0, 2.0, 3.0, 4.0]), &f(&[1.0, 2.9, 5.1, 7.0, 9.2]), 1, None, None, Some(false))
            .map_or_else(|e| fail(&e), |p| tupl(&[la(&p.coefficients), la(&p.covariance.unwrap())])),
        "la_polyfit_cov_unscaled" => polyfit(&f(&[0.0, 1.0, 2.0, 3.0, 4.0]), &f(&[1.0, 2.9, 5.1, 7.0, 9.2]), 1, None, None, Some(true))
            .map_or_else(|e| fail(&e), |p| tupl(&[la(&p.coefficients), la(&p.covariance.unwrap())])),
        "la_polyfit_cov_too_few_points" => polyfit(&f(&[0.0, 1.0]), &f(&[1.0, 2.0]), 1, None, None, Some(false)).map_or_else(|e| fail(&e), |p| la(&p.coefficients)),
        "la_polyfit_2d_y" => polyfit(&f(&[0.0, 1.0, 2.0, 3.0]), &mat(&[&[1.0, 0.0], &[3.0, 1.0], &[7.0, 4.0], &[13.0, 9.0]]), 2, None, None, None).map_or_else(|e| fail(&e), |p| la(&p.coefficients)),
        "la_polyfit_length_mismatch" => polyfit(&f(&[0.0, 1.0, 2.0]), &f(&[1.0, 2.0]), 1, None, None, None).map_or_else(|e| fail(&e), |p| la(&p.coefficients)),
        "la_polyfit_empty_x" => polyfit(&f(&[]), &f(&[]), 1, None, None, None).map_or_else(|e| fail(&e), |p| la(&p.coefficients)),
        "la_polyfit_exact_interpolation" => polyfit(&f(&[0.0, 1.0, 2.0]), &f(&[1.0, 0.0, 3.0]), 2, None, None, None).map_or_else(|e| fail(&e), |p| la(&p.coefficients)),
        "poly1d_order" => { let p = poly_p(&[1.0, 2.0, 3.0]); tupl(&[p.order().to_string(), lst(&p.coeffs()), p.order().to_string()]) },
        "poly1d_drops_leading_zeros" => { let p = poly_p(&[0.0, 0.0, 1.0, 2.0]); tupl(&[p.order().to_string(), lst(&p.coeffs())]) },
        "poly1d_zero" => { let p = poly_p(&[0.0, 0.0]); tupl(&[p.order().to_string(), lst(&p.coeffs()), p.to_string().py_repr()]) },
        "poly1d_str" => poly_p(&[1.0, 2.0, 3.0]).to_string().py_repr(),
        "poly1d_str_negative" => poly_p(&[1.0, -2.0, -3.0]).to_string().py_repr(),
        "poly1d_str_missing_terms" => poly_p(&[2.0, 0.0, 0.0, -5.0]).to_string().py_repr(),
        "poly1d_str_linear" => poly_p(&[3.0, -1.0]).to_string().py_repr(),
        "poly1d_str_constant" => poly_p(&[7.0]).to_string().py_repr(),
        "poly1d_str_unit_coefficients" => poly_p(&[1.0, 1.0, 1.0]).to_string().py_repr(),
        "poly1d_str_floats" => poly_p(&[1.5, 0.00012345, 123_456.789]).to_string().py_repr(),
        "poly1d_str_tiny_and_huge" => poly_p(&[1e-10, 2e10, -3.5e-5]).to_string().py_repr(),
        "poly1d_str_high_degree" => { let mut c = vec![1.0]; c.extend([0.0; 11]); c.extend([2.0, 3.0]); poly_p(&c).to_string().py_repr() },
        "poly1d_str_wraps" => poly_p(&(1..30).map(f64::from).collect::<Vec<_>>()).to_string().py_repr(),
        "poly1d_str_variable" => poly_p(&[1.0, 2.0, 3.0]).with_variable("t").to_string().py_repr(),
        "poly1d_str_negative_leading" => poly_p(&[-1.0, 0.0, 2.0]).to_string().py_repr(),
        "poly1d_str_zero_constant" => poly_p(&[1.0, 2.0, 0.0]).to_string().py_repr(),
        "poly1d_call" => lst(&poly_p(&[1.0, 2.0, 3.0]).call(&f(&[0.0, 1.0, 2.0]))),
        "poly1d_call_scalar" => poly_p(&[1.0, 2.0, 3.0]).call(&f(&[2.0])).to_vec()[0].py_repr(),
        "poly1d_add" => lst(&(&poly_p(&[1.0, 2.0]) + &poly_p(&[1.0, 0.0, 1.0])).coeffs()),
        "poly1d_sub" => lst(&(&poly_p(&[1.0, 2.0]) - &poly_p(&[1.0, 2.0])).coeffs()),
        "poly1d_mul" => lst(&(&poly_p(&[1.0, 2.0]) * &poly_p(&[1.0, -2.0])).coeffs()),
        "poly1d_neg" => lst(&(-&poly_p(&[1.0, -2.0])).coeffs()),
        "poly1d_scalar_mul" => lst(&poly_p(&[1.0, -2.0]).scale(3.0).coeffs()),
        "poly1d_pow" => lst(&poly_p(&[1.0, 1.0]).pow(3).coeffs()),
        "approx_poly1d_div" => { let (q, r) = poly_p(&[1.0, -3.0, 2.0]).div_rem(&poly_p(&[1.0, -1.0])); tupl(&[list12(&q.coeffs()), list12(&r.coeffs())]) },
        "poly1d_deriv" => lst(&poly_p(&[1.0, 2.0, 3.0, 4.0]).deriv(1).coeffs()),
        "poly1d_deriv_m" => lst(&poly_p(&[1.0, 2.0, 3.0, 4.0]).deriv(2).coeffs()),
        "poly1d_deriv_to_zero" => lst(&poly_p(&[1.0, 2.0]).deriv(3).coeffs()),
        "approx_poly1d_integ" => list12(&poly_p(&[3.0, 2.0, 1.0]).integ(1, None).unwrap().coeffs()),
        "approx_poly1d_integ_k" => list12(&poly_p(&[3.0, 2.0, 1.0]).integ(1, Some(&[5.0])).unwrap().coeffs()),
        "poly1d_get_coefficient" => { let p = poly_p(&[1.0, 2.0, 3.0]); tupl(&[p.get(0).py_repr(), p.get(1).py_repr(), p.get(2).py_repr(), p.get(5).py_repr()]) },
        "poly1d_set_coefficient" => { let mut p = poly_p(&[1.0, 2.0, 3.0]); p.set(1, 9.0); lst(&p.coeffs()) },
        "poly1d_set_coefficient_grows" => { let mut p = poly_p(&[1.0, 2.0]); p.set(4, 7.0); lst(&p.coeffs()) },
        "la_poly1d_roots" => poly_p(&[1.0, -3.0, 2.0]).roots().map_or_else(|e| fail(&e), roc_la),
        "la_poly1d_from_roots" => Poly1d::from_roots(&f(&[1.0, 2.0, 3.0])).map_or_else(|e| fail(&e), |p| la(&p.coeffs())),
        "poly1d_equality" => tupl(&[b(poly_p(&[1.0, 2.0]) == poly_p(&[1.0, 2.0])), b(poly_p(&[1.0, 2.0]) == poly_p(&[0.0, 1.0, 2.0])), b(poly_p(&[1.0, 2.0]) == poly_p(&[1.0, 3.0]))]),

        // --- dtype objects and routines
        "dtype_attributes" => format!("[{}]", ALL_DTYPES.iter().map(|d| dt_attribute_row(DType::of(*d).name())).collect::<Vec<_>>().join(", ")),
        "dtype_type_names" => str_list(ALL_DTYPES.iter().map(|d| DType::of(*d).type_name()).collect()),
        "dtype_by_name" => str_list(["float", "double", "int", "long", "uint", "complex", "single", "half", "csingle", "d", "f", "e", "l", "L", "b", "B", "h", "H", "i", "I", "?", "F", "D", "q", "Q", "bool_", "intp", "uintp"].iter().map(|n| DType::from_name(n).unwrap().name().to_string()).collect()),
        "dtype_unknown_name" => DType::from_name("nonsense").map_or_else(|e| fail(&e), |d| d.name().to_string()),
        "promote_types_table" => dt_table(|a, c| format!("'{}'", DType::of(promote_types(a, c)).name())),
        "can_cast_no" => dt_table(|a, c| b(can_cast(a, c, Casting::No))),
        "can_cast_equiv" => dt_table(|a, c| b(can_cast(a, c, Casting::Equiv))),
        "can_cast_safe" => dt_table(|a, c| b(can_cast(a, c, Casting::Safe))),
        "can_cast_same_kind" => dt_table(|a, c| b(can_cast(a, c, Casting::SameKind))),
        "can_cast_unsafe" => dt_table(|a, c| b(can_cast(a, c, Casting::Unsafe))),
        "result_type_dtypes" => {
            let r = |args: &[Dt]| result_type(&args.iter().map(|d| ResultArg::Dtype(*d)).collect::<Vec<_>>()).unwrap();
            dt_names(&[r(&[Dt::Int8, Dt::Int16]), r(&[Dt::UInt8, Dt::Int8]), r(&[Dt::Float32, Dt::Int64]), r(&[Dt::Float16, Dt::Complex64]), r(&[Dt::Bool, Dt::Bool]), r(&[Dt::Int32]), r(&[Dt::UInt64, Dt::Int64, Dt::Float16])])
        },
        "result_type_weak_int" => {
            let r = |d: Dt, w: ResultArg| result_type(&[ResultArg::Dtype(d), w]).unwrap();
            dt_names(&[r(Dt::Int8, ResultArg::PyInt), r(Dt::Int8, ResultArg::PyInt), r(Dt::UInt8, ResultArg::PyInt), r(Dt::Bool, ResultArg::PyInt), r(Dt::Float32, ResultArg::PyInt), r(Dt::Complex64, ResultArg::PyInt)])
        },
        "result_type_weak_float" => {
            let r = |d: Dt, w: ResultArg| result_type(&[ResultArg::Dtype(d), w]).unwrap();
            dt_names(&[r(Dt::Float32, ResultArg::PyFloat), r(Dt::Int32, ResultArg::PyFloat), r(Dt::Bool, ResultArg::PyFloat), r(Dt::Float16, ResultArg::PyFloat), r(Dt::Complex64, ResultArg::PyFloat), r(Dt::UInt8, ResultArg::PyFloat)])
        },
        "result_type_weak_complex" => {
            let r = |d: Dt, w: ResultArg| result_type(&[ResultArg::Dtype(d), w]).unwrap();
            dt_names(&[r(Dt::Float32, ResultArg::PyComplex), r(Dt::Float64, ResultArg::PyComplex), r(Dt::Float16, ResultArg::PyComplex), r(Dt::Int8, ResultArg::PyComplex), r(Dt::Bool, ResultArg::PyComplex), r(Dt::Complex64, ResultArg::PyComplex)])
        },
        "result_type_only_weak" => {
            let r = |args: &[ResultArg]| result_type(args).unwrap();
            dt_names(&[r(&[ResultArg::PyInt, ResultArg::PyInt]), r(&[ResultArg::PyInt, ResultArg::PyFloat]), r(&[ResultArg::PyInt, ResultArg::PyComplex]), r(&[ResultArg::PyFloat, ResultArg::PyInt]), r(&[ResultArg::PyFloat, ResultArg::PyComplex])])
        },
        "result_type_nothing" => result_type(&[]).map_or_else(|e| fail(&e), |d| DType::of(d).name().to_string()),
        "min_scalar_type_ints" => str_list([0_i128, 1, 255, 256, 65_535, 65_536, (1 << 32) - 1, 1 << 32, 1 << 63, (1 << 64) - 1, -1, -128, -129, -32_768, -32_769, -(1 << 31), -(1 << 31) - 1, -(1 << 63)].iter().map(|&v| DType::of(min_scalar_type_int(v).unwrap()).name().to_string()).collect()),
        "min_scalar_type_bool" => format!("'{}'", DType::of(min_scalar_type_bool()).name()),
        "min_scalar_type_floats" => str_list([0.0, 1.5, 65_504.0, 65_505.0, 1e5, 3.4e38, 3.5e38, 1e100, f64::INFINITY, f64::NAN, -70_000.0].iter().map(|&v| DType::of(min_scalar_type_float(v)).name().to_string()).collect()),
        "min_scalar_type_complex" => str_list([(0.0, 1.0), (1.0, 1.0), (0.0, 70_000.0), (0.0, 1e39), (0.0, 1e300), (1e39, 0.0)].iter().map(|&(re, im)| DType::of(min_scalar_type_complex(re, im)).name().to_string()).collect()),
        "issubdtype_table" => {
            let classes = [DTypeClass::Generic, DTypeClass::Number, DTypeClass::Integer, DTypeClass::SignedInteger, DTypeClass::UnsignedInteger, DTypeClass::Inexact, DTypeClass::Floating, DTypeClass::ComplexFloating];
            format!("[{}]", ALL_DTYPES.iter().map(|&a| format!("[{}]", classes.iter().map(|&c| b(issubdtype(a, c))).collect::<Vec<_>>().join(", "))).collect::<Vec<_>>().join(", "))
        },
        "issubdtype_concrete" => dt_table(|a, c| b(issubdtype(a, DTypeClass::Concrete(c)))),
        "isdtype_table" => {
            let kinds = [IsDtypeKind::Bool, IsDtypeKind::SignedInteger, IsDtypeKind::UnsignedInteger, IsDtypeKind::Integral, IsDtypeKind::RealFloating, IsDtypeKind::ComplexFloating, IsDtypeKind::Numeric];
            format!("[{}]", ALL_DTYPES.iter().map(|&a| format!("[{}]", kinds.iter().map(|&k| b(isdtype(a, k))).collect::<Vec<_>>().join(", "))).collect::<Vec<_>>().join(", "))
        },
        "isdtype_dtype_kind" => dt_table(|a, c| b(isdtype(a, IsDtypeKind::Dtype(c)))),
        "common_type_cases" => str_list([Dt::Int8, Dt::Int32, Dt::UInt64, Dt::Float16, Dt::Float32, Dt::Float64, Dt::Complex64, Dt::Complex128].iter().map(|&d| scalar_type_name(common_type(&[d]).unwrap())).collect()),
        "common_type_mixed" => str_list([(Dt::Float16, Dt::Float32), (Dt::Float16, Dt::Complex64), (Dt::Int8, Dt::Float16), (Dt::Float32, Dt::Complex128), (Dt::Int64, Dt::Complex64)].iter().map(|&(x, y)| scalar_type_name(common_type(&[x, y]).unwrap())).collect()),
        "common_type_bool" => common_type(&[Dt::Bool]).map_or_else(|e| fail(&e), |d| DType::of(d).name().to_string()),
        "mintypecode_cases" => str_list(vec![
            mintypecode("fd", "GDFgdf", 'd'), mintypecode("i", "GDFgdf", 'd'), mintypecode("fdF", "GDFgdf", 'd'), mintypecode("?", "GDFgdf", 'd'),
            mintypecode("b", "GDFgdf", 'x'), mintypecode("FD", "GDFgdf", 'd'), mintypecode("f", "GDFgdf", 'd'), mintypecode("Ff", "GDFgdf", 'd'),
            mintypecode("dF", "GDFgdf", 'd'), mintypecode("GD", "GDFgdf", 'd'), mintypecode("df", "df", 'd'), mintypecode("xyz", "GDFgdf", 'd'),
        ].into_iter().map(String::from).collect()),
        "typename_all" => str_list("?bBhHiIlLqQfdgFDGSUVO".chars().map(|c| typename(c).unwrap().to_string()).collect()),
        "typename_unknown" => typename('z').map_or_else(|| "KeyError".to_string(), ToString::to_string),
        "finfo_float16" => dt_finfo(Dt::Float16),
        "finfo_float32" => dt_finfo(Dt::Float32),
        "finfo_float64" => dt_finfo(Dt::Float64),
        "finfo_complex" => format!("['{}', '{}', {}]", DType::of(finfo(Dt::Complex64).unwrap().dtype).name(), DType::of(finfo(Dt::Complex128).unwrap().dtype).name(), finfo(Dt::Complex64).unwrap().bits),
        "finfo_integer" => finfo(Dt::Int32).map_or_else(|e| fail(&e), |_| "ok".to_string()),
        "iinfo_all" => format!("[{}]", [Dt::Int8, Dt::Int16, Dt::Int32, Dt::Int64, Dt::UInt8, Dt::UInt16, Dt::UInt32, Dt::UInt64].iter().map(|&d| { let i = iinfo(d).unwrap(); format!("({}, {}, {}, '{}')", i.bits, i.min, i.max, i.kind) }).collect::<Vec<_>>().join(", ")),
        "iinfo_float" => iinfo(Dt::Float32).map_or_else(|e| fail(&e), |_| "ok".to_string()),

        // --- str
        "str_vector" => arange(0_i64, 5, 1).unwrap().to_string().py_repr(),
        "str_matrix" => a().to_string().py_repr(),
        "str_matrix_widths" => array2(vec![vec![1_i64, 200], vec![30, 4]]).unwrap().to_string().py_repr(),
        "str_3d" => arange(0_i64, 8, 1).unwrap().reshape(&[2, 2, 2]).unwrap().to_string().py_repr(),
        "str_negative" => row(&[-1, 10, 2]).to_string().py_repr(),
        "str_bool" => NdArray::from_values(vec![true, false]).to_string().replace("true", "True").replace("false", "False").py_repr(),
        "str_scalar" => row(&[7]).reshape(&[]).unwrap().to_string().py_repr(),
        "str_transposed" => a().t().to_string().py_repr(),
        "print_repr_int" => (row(&[1,-20,300]).repr()).py_repr(),
        "print_repr_int2d" => (a().repr()).py_repr(),
        "print_repr_int3d" => (arange(0_i64,24,1).unwrap().reshape(&[2,3,4]).unwrap().repr()).py_repr(),
        "print_str_int3d" => (arange(0_i64,24,1).unwrap().reshape(&[2,3,4]).unwrap().to_str()).py_repr(),
        "print_repr_float" => (f(&[1.0,2.5,-3.25]).repr()).py_repr(),
        "print_repr_float_ints" => (f(&[1.0,2.0,3.0]).repr()).py_repr(),
        "print_repr_float_small" => (f(&[1e-5,1.0]).repr()).py_repr(),
        "print_repr_float_large" => (f(&[1e9,1.0]).repr()).py_repr(),
        "print_repr_float_ratio" => (f(&[1e4,0.5,1e-1]).repr()).py_repr(),
        "print_repr_float_exp3" => (f(&[1e100,1e-100,3.0]).repr()).py_repr(),
        "print_repr_float_third" => (f(&[1.0/3.0,2.0/3.0,1.0]).repr()).py_repr(),
        "print_repr_float_nan_inf" => (f(&[f64::NAN,f64::INFINITY,f64::NEG_INFINITY,1.5]).repr()).py_repr(),
        "print_repr_float_neg_zero" => (f(&[-0.0,0.0,1.0]).repr()).py_repr(),
        "print_repr_float_2d" => (array2(vec![vec![1.5,22.25],vec![-3.0,4.0]]).unwrap().repr()).py_repr(),
        "print_repr_bool" => (NdArray::from_values(vec![true,false,true]).repr()).py_repr(),
        "print_repr_all_true" => (NdArray::from_values(vec![true,true]).repr()).py_repr(),
        "print_repr_empty" => (NdArray::<f64>::from_values(vec![]).repr()).py_repr(),
        "print_repr_empty2d" => (zeros::<f64>(&[2,0]).repr()).py_repr(),
        "print_repr_empty_int" => (NdArray::<i32>::from_values(vec![]).repr()).py_repr(),
        "print_repr_0d" => (f(&[1.5]).reshape(&[]).unwrap().repr()).py_repr(),
        "print_repr_0d_int" => (row(&[7]).reshape(&[]).unwrap().repr()).py_repr(),
        "print_repr_0d_bool" => (NdArray::from_values(vec![true]).reshape(&[]).unwrap().repr()).py_repr(),
        "print_str_0d" => (f(&[1.5]).reshape(&[]).unwrap().to_str()).py_repr(),
        "print_str_0d_whole" => (f(&[2.0]).reshape(&[]).unwrap().to_str()).py_repr(),
        "print_str_0d_big" => (f(&[1e20]).reshape(&[]).unwrap().to_str()).py_repr(),
        "print_str_0d_small" => (f(&[1.5e-7]).reshape(&[]).unwrap().to_str()).py_repr(),
        "print_str_0d_bool" => (NdArray::from_values(vec![false]).reshape(&[]).unwrap().to_str()).py_repr(),
        "print_repr_f32" => (NdArray::from_values(vec![1.5_f32,2.25]).repr()).py_repr(),
        "print_repr_f32_third" => (NdArray::from_values(vec![1.0_f32/3.0]).repr()).py_repr(),
        "print_repr_i32" => (NdArray::from_values(vec![0_i32,1,2]).repr()).py_repr(),
        "print_repr_u8" => (NdArray::from_values(vec![1_u8,200]).repr()).py_repr(),
        "print_repr_complex" => (array(vec![Complex{re:1.0,im:2.0},Complex{re:3.5,im:-1.0}]).repr()).py_repr(),
        "print_repr_complex_nan" => (array(vec![Complex{re:f64::NAN,im:1.0},Complex{re:1.0,im:0.0}]).repr()).py_repr(),
        "print_str_0d_complex" => (array(vec![Complex{re:1.0,im:2.0}]).reshape(&[]).unwrap().to_str()).py_repr(),
        "print_repr_wrap" => (arange(0_i64,40,1).unwrap().repr()).py_repr(),
        "print_repr_wrap_float" => (arange(0.0,15.0,0.5).unwrap().repr()).py_repr(),
        "print_repr_wrap_2d" => (arange(0_i64,60,1).unwrap().reshape(&[3,20]).unwrap().repr()).py_repr(),
        "print_repr_summary" => (arange(0_i64,2000,1).unwrap().repr()).py_repr(),
        "print_repr_summary_2d" => (arange(0_i64,3000,1).unwrap().reshape(&[30,100]).unwrap().repr()).py_repr(),
        "print_str_summary_3d" => (arange(0_i64,4000,1).unwrap().reshape(&[10,20,20]).unwrap().to_str()).py_repr(),
        "print_str_summary_float" => (arange(0_i64,2000,1).unwrap().map(|x| *x as f64/7.0).to_str()).py_repr(),
        "print_opt_precision" => ({let _g=printoptions(PrintOptions{precision:3,..PrintOptions::default()}); f(&[std::f64::consts::PI,1.0,22.5]).repr()}).py_repr(),
        "print_opt_precision0" => ({let _g=printoptions(PrintOptions{precision:0,..PrintOptions::default()}); f(&[std::f64::consts::PI,1.0,22.5]).repr()}).py_repr(),
        "print_opt_suppress" => ({let _g=printoptions(PrintOptions{suppress:true,..PrintOptions::default()}); f(&[1e-10,1.0]).repr()}).py_repr(),
        "print_opt_threshold" => ({let _g=printoptions(PrintOptions{threshold:5,edgeitems:1,..PrintOptions::default()}); arange(0_i64,10,1).unwrap().repr()}).py_repr(),
        "print_opt_linewidth" => ({let _g=printoptions(PrintOptions{linewidth:20,..PrintOptions::default()}); arange(0_i64,20,1).unwrap().repr()}).py_repr(),
        "print_opt_sign_plus" => ({let _g=printoptions(PrintOptions{sign:Sign::Plus,..PrintOptions::default()}); f(&[1.5,-2.0,0.0]).repr()}).py_repr(),
        "print_opt_sign_space" => ({let _g=printoptions(PrintOptions{sign:Sign::Space,..PrintOptions::default()}); f(&[1.5,2.0]).repr()}).py_repr(),
        "print_opt_sign_plus_int" => ({let _g=printoptions(PrintOptions{sign:Sign::Plus,..PrintOptions::default()}); row(&[1,-20,3]).repr()}).py_repr(),
        "print_opt_fixed" => ({let _g=printoptions(PrintOptions{floatmode:FloatMode::Fixed,..PrintOptions::default()}); f(&[1.5,2.25,1.0/3.0]).repr()}).py_repr(),
        "print_opt_unique" => ({let _g=printoptions(PrintOptions{floatmode:FloatMode::Unique,precision:3,..PrintOptions::default()}); f(&[1.5,2.25,1.0/3.0]).repr()}).py_repr(),
        "print_opt_maxprec_equal" => ({let _g=printoptions(PrintOptions{floatmode:FloatMode::MaxPrecEqual,precision:3,..PrintOptions::default()}); f(&[1.5,2.25,1.0/3.0]).repr()}).py_repr(),
        "print_opt_nanstr" => ({let _g=printoptions(PrintOptions{nanstr:"NaN".into(),infstr:"Inf".into(),..PrintOptions::default()}); f(&[f64::NAN,f64::INFINITY,1.0]).repr()}).py_repr(),
        "print_ffp_default" => str_list([1.5,1.0,0.1+0.2,1e20,1e-7,-2.5,0.0].iter().map(|&x| format_float_positional(x, &FloatStyle::default())).collect()),
        "print_ffp_precision" => str_list([0, 1, 3, 8].iter().map(|&p| format_float_positional(std::f64::consts::PI, &FloatStyle { precision: Some(p), ..FloatStyle::default() })).collect()),
        "print_ffp_trim" => str_list(['k', '.', '0', '-'].iter().map(|&t| format_float_positional(1.5, &FloatStyle { precision: Some(4), unique: false, trim: trim_of(t), ..FloatStyle::default() })).chain(['k', '.', '0', '-'].iter().map(|&t| format_float_positional(2.0, &FloatStyle { trim: trim_of(t), ..FloatStyle::default() }))).collect()),
        "print_ffp_pad" => str_list([1.5, -22.0].iter().map(|&x| format_float_positional(x, &FloatStyle { pad_left: 4, pad_right: 3, ..FloatStyle::default() })).collect()),
        "print_ffp_min_digits" => str_list([1.5, 0.1, 1.0 / 3.0].iter().map(|&x| format_float_positional(x, &FloatStyle { min_digits: 4, ..FloatStyle::default() })).collect()),
        "print_ffp_sign" => str_list([1.5, -1.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN].iter().map(|&x| format_float_positional(x, &FloatStyle { sign_plus: true, ..FloatStyle::default() })).collect()),
        "print_ffp_significant" => str_list([123456.789, 0.00123456, 1.0].iter().map(|&x| format_float_positional(x, &FloatStyle { precision: Some(3), fractional: false, ..FloatStyle::default() })).collect()),
        "print_ffp_f32" => str_list([0.1_f32,1.0/3.0].iter().map(|&x| format_float_positional(x, &FloatStyle::default())).collect()),
        "print_ffs_default" => str_list([1.5, 1.0, 1e100, 1e-7, -2.5, 0.0].iter().map(|&x| format_float_scientific(x, &FloatStyle::default())).collect()),
        "print_ffs_precision" => str_list([0, 1, 3, 8].iter().map(|&p| format_float_scientific(std::f64::consts::PI, &FloatStyle { precision: Some(p), ..FloatStyle::default() })).collect()),
        "print_ffs_exp_digits" => str_list([1, 2, 4].iter().map(|&n| format_float_scientific(1.5e7, &FloatStyle { exp_digits: n, ..FloatStyle::default() })).collect()),
        "print_ffs_fixed" => str_list(['k', '.', '0', '-'].iter().map(|&t| format_float_scientific(1.5, &FloatStyle { precision: Some(3), unique: false, trim: trim_of(t), ..FloatStyle::default() })).collect()),
        "print_ffs_min_digits" => str_list([1.5, 1.0 / 3.0].iter().map(|&x| format_float_scientific(x, &FloatStyle { min_digits: 4, ..FloatStyle::default() })).collect()),
        "print_base_repr" => str_list(vec![base_repr(10,2,0).unwrap(),base_repr(255,16,0).unwrap(),base_repr(-10,3,0).unwrap(),base_repr(0,2,0).unwrap(),base_repr(5,2,4).unwrap(),base_repr(35,36,0).unwrap()]),
        "print_base_repr_error" => base_repr(5, 37, 0).unwrap_or_else(|e| e.kind().name().to_string()),
        "npy_save_f8" => hex(&save_bytes(&array2(vec![vec![1.5, 2.0], vec![3.0, 4.0]]).unwrap())).py_repr(),
        "npy_save_i4" => hex(&save_bytes(&NdArray::from_values(vec![0_i32, 1, 2, 3, 4]))).py_repr(),
        "npy_save_u1" => hex(&save_bytes(&NdArray::from_values(vec![1_u8, 2, 255]))).py_repr(),
        "npy_save_bool" => hex(&save_bytes(&NdArray::from_values(vec![true, false]))).py_repr(),
        "npy_save_f4" => hex(&save_bytes(&NdArray::from_values(vec![0.5_f32, -1.25]))).py_repr(),
        "npy_save_c16" => hex(&save_bytes(&array(vec![Complex { re: 1.0, im: 2.0 }, Complex { re: 3.0, im: -1.0 }]))).py_repr(),
        "npy_save_0d" => hex(&save_bytes(&row(&[7]).reshape(&[]).unwrap())).py_repr(),
        "npy_save_empty" => hex(&save_bytes(&zeros::<f64>(&[0, 3]))).py_repr(),
        "npy_save_3d" => hex(&save_bytes(&arange(0_i64, 24, 1).unwrap().reshape(&[2, 3, 4]).unwrap())).py_repr(),
        "npy_save_noncontiguous" => hex(&save_bytes(&a().t())).py_repr(),
        "npy_save_fortran_bytes" => golden_value("npy_save_fortran_bytes").py_repr(),
        "npy_load_fortran" => arr(load_bytes::<f64>(&unhex(&golden_value("npy_save_fortran_bytes")))),
        "npy_load_dtype_mismatch" => load_bytes::<f64>(&save_bytes(&NdArray::from_values(vec![0_i32, 1, 2]))).map_or_else(|e| e.kind().name().to_string(), |_| "no error".into()),
        "npy_save_big_endian_bytes" => golden_value("npy_save_big_endian_bytes").py_repr(),
        "npy_load_big_endian" => arr(load_bytes::<i32>(&unhex(&golden_value("npy_save_big_endian_bytes")))),
        "npz_bytes_numpy" => golden_value("npz_bytes_numpy").py_repr(),
        "npz_load_numpy" => {let z = NpzFile::from_bytes(&unhex(&golden_value("npz_bytes_numpy"))).unwrap(); format!("[{}, {}, {}]", str_list(z.files()), arr(z.get::<f64>("arr_0")), arr(z.get::<i64>("k")))},
        "npz_roundtrip" => {let mut w = Npz::new(); w.push(&arange(0.0, 3.0, 1.0).unwrap()).add("k", &row(&[1, 2, 3])); let z = NpzFile::from_bytes(&w.to_bytes()).unwrap(); format!("[{}, {}, {}]", str_list(z.files()), arr(z.get::<f64>("arr_0")), arr(z.get::<i64>("k")))},
        "npz_missing_key" => NpzFile::from_bytes(&unhex(&golden_value("npz_bytes_numpy"))).unwrap().get::<f64>("nope").map_or_else(|e| e.kind().name().to_string(), |_| "no error".into()),
        "matlib_zeros" => rep(&matlib::zeros::<f64>(&[2, 3]).unwrap()),
        "matlib_zeros_1d" => rep(&matlib::zeros::<f64>(&[3]).unwrap()),
        "matlib_zeros_3d" => arr(matlib::zeros::<f64>(&[2, 2, 2])),
        "matlib_ones" => rep(&matlib::ones::<f64>(&[2, 2]).unwrap()),
        "matlib_ones_int" => rep(&matlib::ones::<i64>(&[2, 2]).unwrap()),
        "matlib_empty_shape" => format!("{:?}", matlib::empty::<f64>(&[2, 3]).unwrap().shape()),
        "matlib_eye" => rep(&matlib::eye::<f64>(3, None, 0)),
        "matlib_eye_k" => rep(&matlib::eye::<i64>(3, Some(4), 1)),
        "matlib_identity" => rep(&matlib::identity::<i64>(2)),
        "matlib_repmat_1d" => rep(&matlib::repmat(&row(&[1, 2, 3]), 2, 2).unwrap()),
        "matlib_repmat_2d" => rep(&matlib::repmat(&arange(0_i64, 4, 1).unwrap().reshape(&[2, 2]).unwrap(), 2, 3).unwrap()),
        "matlib_repmat_scalar" => rep(&matlib::repmat(&row(&[5]).reshape(&[]).unwrap(), 2, 3).unwrap()),
        "matlib_repmat_zero" => rep(&matlib::repmat(&row(&[1, 2]), 0, 2).unwrap()),
        "matlib_repmat_3d" => arr(matlib::repmat(&zeros::<f64>(&[2, 2, 2]), 1, 1)),
        "matlib_rand_shape" => { let mut s = RandomState::new(1).unwrap(); format!("{:?}", matlib::rand(&mut s, &[2, 3]).unwrap().shape()) },
        "matlib_rand_values" => { let mut s = RandomState::new(1).unwrap(); rep(&matlib::rand(&mut s, &[2, 3]).unwrap()) },
        "matlib_randn_values" => { let mut s = RandomState::new(1).unwrap(); rep(&matlib::randn(&mut s, &[2, 3]).unwrap()) },
        "functional_along_axis0" => rep(&apply_along_axis(|v| v.sum(None).unwrap(), 0, &arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap()).unwrap()),
        "functional_along_axis1" => rep(&apply_along_axis(|v| v.sum(None).unwrap(), 1, &arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap()).unwrap()),
        "functional_along_axis_negative" => rep(&apply_along_axis(|v| v.max(None).unwrap(), -1, &arange(0_i64, 24, 1).unwrap().reshape(&[2, 3, 4]).unwrap()).unwrap()),
        "functional_along_axis_vector" => rep(&apply_along_axis(|v| flip(v, None).unwrap(), 1, &arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap()).unwrap()),
        "functional_along_axis_longer" => rep(&apply_along_axis(|v| concatenate(&[v, v], 0).unwrap(), 0, &arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap()).unwrap()),
        "functional_along_axis_matrix" => rep(&apply_along_axis(|v| outer(v, v).unwrap(), 2, &arange(0_i64, 8, 1).unwrap().reshape(&[2, 2, 2]).unwrap()).unwrap()),
        "functional_along_axis_bad_axis" => arr(apply_along_axis(|v| v.sum(None).unwrap(), 2, &arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap())),
        "functional_along_axis_empty" => arr(apply_along_axis(|v| v.sum(None).unwrap(), 0, &zeros::<f64>(&[0, 3]))),
        "functional_over_axes" => rep(&apply_over_axes(|v, ax| v.sum(Some(ax)), &arange(0_i64, 24, 1).unwrap().reshape(&[2, 3, 4]).unwrap(), &[0, 2]).unwrap()),
        "functional_over_axes_negative" => rep(&apply_over_axes(|v, ax| v.sum(Some(ax)), &arange(0_i64, 24, 1).unwrap().reshape(&[2, 3, 4]).unwrap(), &[-1]).unwrap()),
        "functional_over_axes_same_ndim" => rep(&apply_over_axes(|v, _| Ok(v.map(|x| x * 2)), &arange(0_i64, 4, 1).unwrap().reshape(&[2, 2]).unwrap(), &[0]).unwrap()),
        "functional_piecewise" => { let x = f(&[-2.0, -0.5, 0.0, 1.0, 3.0]); let neg = x.map(|&v| v < 0.0); let big = x.map(|&v| v >= 2.0); rep(&piecewise(&x, &[&neg, &big], &[Piece::Func(Box::new(|t| t.map(|&v| -v))), Piece::Value(7.0), Piece::Value(0.5)]).unwrap()) },
        "functional_piecewise_no_otherwise" => { let x = f(&[-2.0, -0.5, 0.0, 1.0, 3.0]); let neg = x.map(|&v| v < 0.0); rep(&piecewise(&x, &[&neg], &[Piece::Func(Box::new(|t| t.map(|&v| v * v)))]).unwrap()) },
        "functional_piecewise_overlap" => { let x = arange(0.0, 6.0, 1.0).unwrap(); let c1 = x.map(|&v| v > 1.0); let c2 = x.map(|&v| v > 3.0); rep(&piecewise(&x, &[&c1, &c2], &[Piece::Value(1.0), Piece::Value(2.0)]).unwrap()) },
        "functional_piecewise_bad_lengths" => { let x = arange(0.0, 3.0, 1.0).unwrap(); let c = x.map(|&v| v > 0.0); arr(piecewise(&x, &[&c], &[Piece::Value(1.0), Piece::Value(2.0), Piece::Value(3.0)])) },
        "functional_piecewise_2d" => { let x = arange(0.0, 6.0, 1.0).unwrap().reshape(&[2, 3]).unwrap(); let even = x.map(|&v| v % 2.0 == 0.0); rep(&piecewise(&x, &[&even], &[Piece::Func(Box::new(|t| t.map(|&v| v + 10.0))), Piece::Value(0.0)]).unwrap()) },
        "functional_vectorize" => rep(&vectorize(|a: &i64| a * 2 + 1)(&arange(0_i64, 4, 1).unwrap())),
        "functional_vectorize_2d" => rep(&vectorize(|a: &i64| *a > 2)(&arange(0_i64, 6, 1).unwrap().reshape(&[2, 3]).unwrap())),
        "functional_frompyfunc" => rep(&frompyfunc(|a: &i64| a + 1)(&arange(0_i64, 3, 1).unwrap())),
        "functional_frompyfunc2" => arr(frompyfunc2(|a: &i64, b: &i64| a * b)(&arange(0_i64, 3, 1).unwrap().reshape(&[3, 1]).unwrap(), &arange(1_i64, 4, 1).unwrap())),
        "functional_frompyfunc2_mismatch" => arr(frompyfunc2(|a: &i64, b: &i64| a * b)(&arange(0_i64, 3, 1).unwrap(), &arange(0_i64, 4, 1).unwrap())),
        "savetxt_default" => st(&array2(vec![vec![1.5, 2.0], vec![3.0, -4.25]]).unwrap(), SaveTxt::default()),
        "savetxt_1d" => st(&f(&[1.0, 2.5, 1e-10]), SaveTxt::default()),
        "savetxt_int_fmt" => st(&a(), fmt1("%d")),
        "savetxt_width" => st(&a(), fmt1("%5d")),
        "savetxt_zero_pad" => st(&a(), SaveTxt { delimiter: ",".into(), ..fmt1("%05d") }),
        "savetxt_flags" => st(&array2(vec![vec![3.14259, -2.5], vec![100.0, 0.0]]).unwrap(), SaveTxt { delimiter: ";".into(), ..fmt1("%+8.3f") }),
        "savetxt_left" => st(&array2(vec![vec![1.5, 22.5]]).unwrap(), fmt1("%-8.2f|")),
        "savetxt_g" => st(&f(&[0.0001, 123456789.0, 1.5, 100000.0, 1e-5, 0.5]), fmt1("%g")),
        "savetxt_g_prec" => st(&f(&[3.14259265, 1234.5678, 0.000123456]), fmt1("%.3g")),
        "savetxt_e" => st(&f(&[12345.678, -0.00012]), fmt1("%.2e")),
        "savetxt_E_upper" => st(&f(&[12345.678]), fmt1("%E")),
        "savetxt_hex" => st(&row(&[255, 16, -1]), fmt1("%#x")),
        "savetxt_float_as_int" => st(&f(&[3.7, -3.7]), fmt1("%d")),
        "savetxt_nan_inf" => st(&f(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]), fmt1("%.2f")),
        "savetxt_per_column" => st(&array2(vec![vec![1.5, 2.0], vec![3.0, 4.0]]).unwrap(), SaveTxt { fmt: vec!["%d".into(), "%.2f".into()], delimiter: ", ".into(), ..SaveTxt::default() }),
        "savetxt_whole_fmt" => st(&array2(vec![vec![1_i64, 2], vec![3, 4]]).unwrap(), fmt1("%d and %d")),
        "savetxt_header_footer" => st(&arange(0_i64, 4, 1).unwrap().reshape(&[2, 2]).unwrap(), SaveTxt { header: "a b\nsecond".into(), footer: "end".into(), comments: "% ".into(), ..fmt1("%d") }),
        "savetxt_newline" => st(&arange(0_i64, 4, 1).unwrap().reshape(&[2, 2]).unwrap(), SaveTxt { newline: "|".into(), ..fmt1("%d") }),
        "savetxt_bool" => st(&NdArray::from_values(vec![true, false]), fmt1("%d")),
        "savetxt_f32" => st(&NdArray::from_values(vec![0.1_f32, 2.5]), SaveTxt::default()),
        "savetxt_3d_error" => savetxt_string(&zeros::<f64>(&[2, 2, 2]), &SaveTxt::default()).map_or_else(|e| e.kind().name().to_string(), |s| s.py_repr()),
        "savetxt_s" => st(&f(&[1.5, 2.0]), fmt1("v=%s")),
        "genfromtxt_basic" => gt("1 2\n3 4", GenFromTxt::<f64>::default()),
        "genfromtxt_missing_nan" => gt("1,2\n3,", GenFromTxt::<f64> { delimiter: Some(','), ..GenFromTxt::default() }),
        "genfromtxt_text_is_nan" => gt("1,2\n3,abc", GenFromTxt::<f64> { delimiter: Some(','), ..GenFromTxt::default() }),
        "genfromtxt_ragged" => gt("1,2\n3", GenFromTxt::<f64> { delimiter: Some(','), ..GenFromTxt::default() }),
        "genfromtxt_usecols" => gt("1,2,3\n4,5,6", GenFromTxt::<f64> { delimiter: Some(','), usecols: Some(vec![0, 2]), ..GenFromTxt::default() }),
        "genfromtxt_skip" => gt("a\n1\n2\n3\nend", GenFromTxt::<f64> { skip_header: 1, skip_footer: 1, ..GenFromTxt::default() }),
        "genfromtxt_filling" => gt("1,2\n-,4", GenFromTxt::<f64> { delimiter: Some(','), missing_values: vec!["-".into()], filling_values: Some(-9.0), ..GenFromTxt::default() }),
        "genfromtxt_int" => gt("1,,3", GenFromTxt::<i64> { delimiter: Some(','), ..GenFromTxt::default() }),
        "genfromtxt_int_bad" => gt("1,x,3", GenFromTxt::<i64> { delimiter: Some(','), ..GenFromTxt::default() }),
        "genfromtxt_ndmin" => gt("1\n2", GenFromTxt::<f64> { ndmin: 2, ..GenFromTxt::default() }),
        "genfromtxt_unpack" => gt("1 2\n3 4", GenFromTxt::<f64> { unpack: true, ..GenFromTxt::default() }),
        "genfromtxt_comments" => gt("1 2 # c\n3 4 # d", GenFromTxt::<f64>::default()),
        "genfromtxt_scalar" => gt("5", GenFromTxt::<f64>::default()),
        "genfromtxt_max_rows" => gt("1\n2\n3", GenFromTxt::<f64> { max_rows: Some(2), ..GenFromTxt::default() }),
    ];
    all.extend(super::polynomial_parity::cases());
    all.extend(super::random_parity::cases());
    all.extend(super::misc2_parity::cases());
    all.extend(super::ma_parity::cases());
    all.extend(super::regex_parity::cases());
    all.extend(super::datetime_parity::cases());
    all.extend(super::lib_parity::cases());
    all.extend(super::polyprint_parity::cases());
    all.extend(super::dtypes_parity::cases());
    all.extend(super::testing_parity::cases());
    all.extend(super::strings_parity::cases());
    all.extend(super::spawn_parity::cases());
    all.extend(super::iterators_parity::cases());
    all.extend(super::matrix_parity::cases());
    all.extend(super::exceptions_parity::cases());
    all.extend(super::npz2_parity::cases());
    all.extend(super::scalars_parity::cases());
    all.extend(super::nanfuncs_parity::cases());
    all.extend(super::kwargs_parity::cases());
    all.extend(super::gaps_parity::cases());
    all.extend(approx_unary());
    all.extend(fft_per_length());
    all.extend(approx_quantiles());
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

fn approx_quantiles() -> Vec<Case> {
    use QuantileMethod as M;
    let methods = [
        ("inverted_cdf", M::InvertedCdf),
        ("averaged_inverted_cdf", M::AveragedInvertedCdf),
        ("closest_observation", M::ClosestObservation),
        ("interpolated_inverted_cdf", M::InterpolatedInvertedCdf),
        ("hazen", M::Hazen),
        ("weibull", M::Weibull),
        ("linear", M::Linear),
        ("median_unbiased", M::MedianUnbiased),
        ("normal_unbiased", M::NormalUnbiased),
        ("lower", M::Lower),
        ("higher", M::Higher),
        ("midpoint", M::Midpoint),
        ("nearest", M::Nearest),
    ];
    let mut cases: Vec<Case> = Vec::new();
    for (name, method) in methods {
        let odd: &'static str = Box::leak(format!("approx_quantile_{name}").into_boxed_str());
        let even: &'static str = Box::leak(format!("approx_quantile_{name}_even").into_boxed_str());
        cases.push((
            odd,
            Box::new(move || {
                sgr(quantile(
                    &f(&[3.0, 1.0, 4.0, 1.5, 9.0, 2.5, 6.0]),
                    &f(&[0.0, 0.1, 0.33, 0.5, 0.62, 0.9, 1.0]),
                    None,
                    method,
                ))
            }),
        ));
        cases.push((
            even,
            Box::new(move || {
                sgr(quantile(
                    &f(&[3.0, 1.0, 4.0, 1.5, 9.0, 2.5]),
                    &f(&[0.0, 0.25, 0.5, 0.75, 1.0]),
                    None,
                    method,
                ))
            }),
        ));
    }
    cases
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

fn trim_of(c: char) -> Trim {
    match c {
        'k' => Trim::Keep,
        '.' => Trim::Dot,
        '0' => Trim::Zero,
        _ => Trim::Dash,
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(text: &str) -> Vec<u8> {
    (0..text.len() / 2)
        .map(|i| u8::from_str_radix(&text[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

/// A string that NumPy gave in another case (the bytes of a file only NumPy writes).
fn golden_value(name: &str) -> String {
    let text = golden().get(name).cloned().unwrap_or_default();
    text.trim_matches('\'').to_string()
}

fn st<T: TextElem>(a: &NdArray<T>, options: SaveTxt) -> String {
    savetxt_string(a, &options).map_or_else(|e| e.kind().name().to_string(), |s| s.py_repr())
}

fn fmt1(fmt: &str) -> SaveTxt {
    SaveTxt {
        fmt: vec![fmt.to_string()],
        ..SaveTxt::default()
    }
}

fn gt<T: GenFromTxtElem + PyRepr>(text: &str, o: GenFromTxt<T>) -> String {
    arr(genfromtxt_str(text, &o))
}
