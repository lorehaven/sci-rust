//! `numpy.testing`: the assertion functions, with NumPy's messages.
//!
//! Each returns `Ok(())` when the assertion holds and an `AssertionError` ([`ErrorKind::Assertion`]) with NumPy's text when it
//! does not.

use crate::error::{ErrorKind, NumError, Result};
use crate::ndarray::NdArray;
use crate::printing::{PrintElem, PrintOptions, array_repr, printoptions};

fn fail<T>(message: impl Into<String>) -> Result<T> {
    Err(NumError::new(ErrorKind::Assertion, message))
}

/// A number the assertions compare: integers and floats.
pub trait Comparable: PrintElem + PartialOrd {
    /// The value as a double.
    fn to_f64(self) -> f64;
    /// Whether the type is a floating-point type.
    const FLOAT: bool;
    /// Whether the type is an unsigned integer.
    const UNSIGNED: bool = false;
    /// `|self - other|` in the type's own arithmetic (wrapping for integers).
    fn abs_diff_(self, other: Self) -> Self;
    /// The largest of two values.
    fn max_(self, other: Self) -> Self;
}

macro_rules! comparable_float {
    ($($t:ty),*) => {$(impl Comparable for $t {
        fn to_f64(self) -> f64 { f64::from(self) }
        const FLOAT: bool = true;
        fn abs_diff_(self, other: Self) -> Self { (self - other).abs() }
        fn max_(self, other: Self) -> Self { if self.is_nan() || other > self { if self.is_nan() { self } else { other } } else { self } }
    })*};
}
comparable_float!(f32, f64);

macro_rules! comparable_signed {
    ($($t:ty),*) => {$(impl Comparable for $t {
        fn to_f64(self) -> f64 { self as f64 }
        const FLOAT: bool = false;
        fn abs_diff_(self, other: Self) -> Self { self.wrapping_sub(other).wrapping_abs() }
        fn max_(self, other: Self) -> Self { if other > self { other } else { self } }
    })*};
}
comparable_signed!(i8, i16, i32, i64, isize);

macro_rules! comparable_unsigned {
    ($($t:ty),*) => {$(impl Comparable for $t {
        fn to_f64(self) -> f64 { self as f64 }
        const FLOAT: bool = false;
        const UNSIGNED: bool = true;
        fn abs_diff_(self, other: Self) -> Self { if self > other { self - other } else { other - self } }
        fn max_(self, other: Self) -> Self { if other > self { other } else { self } }
    })*};
}
comparable_unsigned!(u8, u16, u32, u64, usize);

/// `numpy.testing.assert_(val, msg)`.
///
/// # Errors
/// `AssertionError` with `msg` when `val` is false.
pub fn assert_(val: bool, msg: &str) -> Result<()> {
    if val { Ok(()) } else { fail(msg) }
}

fn repr_with<T: PrintElem>(a: &NdArray<T>, precision: usize) -> String {
    let _guard = printoptions(PrintOptions {
        precision,
        ..crate::printing::get_printoptions()
    });
    array_repr(a)
}

/// `numpy.testing.build_err_msg(arrays, err_msg, header, verbose, names, precision)`.
#[must_use]
pub fn build_err_msg<T: PrintElem>(
    arrays: &[&NdArray<T>],
    err_msg: &str,
    header: &str,
    verbose: bool,
    names: [&str; 2],
    precision: usize,
) -> String {
    let reprs: Vec<String> = arrays.iter().map(|a| repr_with(a, precision)).collect();
    message_of(&reprs, err_msg, header, verbose, names)
}

/// `build_err_msg` for items that are shown with their `repr` (Python numbers, not arrays).
#[must_use]
pub fn build_err_msg_items(
    items: &[String],
    err_msg: &str,
    header: &str,
    verbose: bool,
    names: [&str; 2],
) -> String {
    message_of(items, err_msg, header, verbose, names)
}

fn message_of(
    reprs: &[String],
    err_msg: &str,
    header: &str,
    verbose: bool,
    names: [&str; 2],
) -> String {
    let mut msg = vec![format!("\n{header}")];
    if !err_msg.is_empty() {
        if !err_msg.contains('\n') && err_msg.chars().count() + header.chars().count() < 79 {
            msg = vec![format!("{} {err_msg}", msg[0])];
        } else {
            msg.push(err_msg.to_string());
        }
    }
    if verbose {
        for (i, r) in reprs.iter().enumerate() {
            let mut r = r.clone();
            if r.matches('\n').count() > 3 {
                r = r.lines().take(3).collect::<Vec<_>>().join("\n");
                r.push_str("...");
            }
            msg.push(format!(" {}: {r}", names[i]));
        }
    }
    msg.join("\n")
}

/// What `assert_array_compare` needs besides the two arrays.
#[derive(Clone, Debug)]
pub struct Compare<'a> {
    /// `err_msg`.
    pub err_msg: &'a str,
    /// `verbose`: put the arrays in the message.
    pub verbose: bool,
    /// `header`.
    pub header: &'a str,
    /// `precision` of the numbers in the message.
    pub precision: usize,
    /// `equal_nan`: NaNs in the same places are equal.
    pub equal_nan: bool,
    /// `equal_inf`: infinities of the same sign in the same places are equal.
    pub equal_inf: bool,
    /// `names` of the two arrays in the message.
    pub names: [&'a str; 2],
}

impl Default for Compare<'_> {
    fn default() -> Self {
        Self {
            err_msg: "",
            verbose: true,
            header: "",
            precision: 6,
            equal_nan: true,
            equal_inf: true,
            names: ["ACTUAL", "DESIRED"],
        }
    }
}

fn shape_text(shape: &[usize]) -> String {
    match shape {
        [one] => format!("({one},)"),
        many => format!(
            "({})",
            many.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn scalar_text<T: PrintElem>(v: T) -> String {
    v.scalar_str()
}

/// `array2string` of a zero-dimensional array: a number as arrays print it (precision 8).
fn array_text<T: PrintElem>(v: T) -> String {
    NdArray::from_values(vec![v]).reshape(&[]).map_or_else(
        |_| v.scalar_str(),
        |a| crate::printing::array2string(&a, None, " ", "", ""),
    )
}

/// `numpy.testing.assert_array_compare(comparison, x, y, ...)`: every element pair must satisfy `comparison`.
///
/// # Errors
/// `AssertionError` with NumPy's report of the mismatches.
#[allow(clippy::too_many_lines)]
pub fn assert_array_compare<T: Comparable>(
    comparison: impl Fn(T, T) -> bool,
    x: &NdArray<T>,
    y: &NdArray<T>,
    o: &Compare<'_>,
) -> Result<()> {
    let build = |extra: &str| {
        build_err_msg(
            &[x, y],
            &format!("{}{extra}", o.err_msg),
            o.header,
            o.verbose,
            o.names,
            o.precision,
        )
    };
    if !(x.ndim() == 0 || y.ndim() == 0 || x.shape() == y.shape()) {
        return fail(build(&format!(
            "\n(shapes {}, {} mismatch)",
            shape_text(x.shape()),
            shape_text(y.shape())
        )));
    }
    let shape = if x.ndim() == 0 {
        y.shape().to_vec()
    } else {
        x.shape().to_vec()
    };
    let xs = x.broadcast_to(&shape)?.to_vec();
    let ys = y.broadcast_to(&shape)?.to_vec();
    let size = xs.len();
    let mut flagged = vec![false; size];
    if T::FLOAT {
        let xf: Vec<f64> = xs.iter().map(|v| v.to_f64()).collect();
        let yf: Vec<f64> = ys.iter().map(|v| v.to_f64()).collect();
        if o.equal_nan {
            let (xn, yn): (Vec<bool>, Vec<bool>) = (
                xf.iter().map(|v| v.is_nan()).collect(),
                yf.iter().map(|v| v.is_nan()).collect(),
            );
            if xn != yn {
                return fail(build("\nnan location mismatch:"));
            }
            flagged = xn;
        }
        if o.equal_inf {
            let inf_of = |v: &[f64]| -> Vec<bool> {
                v.iter()
                    .zip(&flagged)
                    .map(|(a, f)| a.is_infinite() && !f)
                    .collect()
            };
            let (xi, yi) = (inf_of(&xf), inf_of(&yf));
            if xi != yi {
                return fail(build("\ninf location mismatch:"));
            }
            if (0..size).any(|i| xi[i] && xf[i] != yf[i]) {
                // NumPy reports only the elements that are infinite
                let (sx, sy): (Vec<T>, Vec<T>) = if shape.is_empty() {
                    (xs.clone(), ys.clone())
                } else {
                    (0..size).filter(|&i| xi[i]).map(|i| (xs[i], ys[i])).unzip()
                };
                let (ax, ay) = (NdArray::from_values(sx), NdArray::from_values(sy));
                let (ax, ay) = if shape.is_empty() {
                    (ax.reshape(&[])?, ay.reshape(&[])?)
                } else {
                    (ax, ay)
                };
                return fail(build_err_msg(
                    &[&ax, &ay],
                    &format!("{}\ninf values mismatch:", o.err_msg),
                    o.header,
                    o.verbose,
                    o.names,
                    o.precision,
                ));
            }
            for i in 0..size {
                flagged[i] |= xi[i];
            }
        }
    }
    let scalar_result = shape.is_empty();
    if scalar_result && flagged[0] {
        return Ok(());
    }
    let kept: Vec<usize> = (0..size).filter(|&i| !flagged[i]).collect();
    if !scalar_result && flagged.iter().any(|&f| f) && kept.is_empty() {
        return Ok(());
    }
    let valid: Vec<bool> = kept.iter().map(|&i| comparison(xs[i], ys[i])).collect();
    if valid.iter().all(|&v| v) {
        return Ok(());
    }
    let n_mismatch = valid.iter().filter(|&&v| !v).count();
    let n_elements = if flagged.iter().any(|&f| f) && !scalar_result {
        size
    } else {
        valid.len()
    };
    let percent = 100.0 * n_mismatch as f64 / n_elements as f64;
    let mut remarks = vec![format!(
        "Mismatched elements: {n_mismatch} / {n_elements} ({}%)",
        general3(percent)
    )];
    let invalid_positions: Vec<usize> = kept
        .iter()
        .zip(&valid)
        .filter(|(_, v)| !**v)
        .map(|(&i, _)| i)
        .collect();
    if !scalar_result {
        let index_text = |i: usize| -> String {
            let mut rest = i;
            let mut idx = vec![0; shape.len()];
            for (slot, &n) in idx.iter_mut().zip(&shape).rev() {
                *slot = rest % n;
                rest /= n;
            }
            format!("{idx:?}")
        };
        let line = |i: usize| {
            format!(
                " {}: {} ({}), {} ({})",
                index_text(i),
                scalar_text(xs[i]),
                o.names[0],
                scalar_text(ys[i]),
                o.names[1]
            )
        };
        let s = invalid_positions
            .iter()
            .take(5)
            .map(|&i| line(i))
            .collect::<Vec<_>>()
            .join("\n");
        remarks.push(match invalid_positions.len() {
            1 => format!("Mismatch at index:\n{s}"),
            2..=5 => format!("Mismatch at indices:\n{s}"),
            _ => format!("First 5 mismatches are at indices:\n{s}"),
        });
    }
    // the largest absolute and relative differences among the violations
    let err_of = |i: usize| -> T { xs[i].abs_diff_(ys[i]) };
    if let Some(first) = invalid_positions.first() {
        let mut max_abs = err_of(*first);
        for &i in &invalid_positions {
            max_abs = max_abs.max_(err_of(i));
        }
        remarks.push(format!(
            "Max absolute difference among violations: {}",
            array_text(max_abs)
        ));
        let nonzero_invalid: Vec<usize> = invalid_positions
            .iter()
            .copied()
            .filter(|&i| ys[i].to_f64() != 0.0)
            .collect();
        let max_rel = if nonzero_invalid.is_empty() {
            f64::INFINITY
        } else {
            nonzero_invalid
                .iter()
                .map(|&i| err_of(i).to_f64() / ys[i].to_f64().abs())
                .fold(
                    f64::NEG_INFINITY,
                    |a, b| if b.is_nan() || b > a { b } else { a },
                )
        };
        remarks.push(format!(
            "Max relative difference among violations: {}",
            array_text(max_rel)
        ));
    }
    let err = format!("{}\n{}", o.err_msg, remarks.join("\n"));
    fail(build_err_msg(
        &[x, y],
        &err,
        o.header,
        o.verbose,
        o.names,
        o.precision,
    ))
}

/// Python's `format(x, '.3g')`.
fn general3(x: f64) -> String {
    crate::textio::printf("%.3g", &[crate::textio::FormatArg::Float(x)]).unwrap_or_default()
}

/// `numpy.testing.assert_array_equal(actual, desired, err_msg, verbose)`.
///
/// # Errors
/// `AssertionError` if the shapes or any elements differ.
pub fn assert_array_equal<T: Comparable>(
    actual: &NdArray<T>,
    desired: &NdArray<T>,
    err_msg: &str,
    verbose: bool,
) -> Result<()> {
    assert_array_compare(
        |a, b| a == b,
        actual,
        desired,
        &Compare {
            err_msg,
            verbose,
            header: "Arrays are not equal",
            ..Compare::default()
        },
    )
}

/// `numpy.testing.assert_equal(actual, desired)` for arrays (a scalar is a zero-dimensional array).
///
/// # Errors
/// `AssertionError` if the shapes or any elements differ.
pub fn assert_equal<T: Comparable>(
    actual: &NdArray<T>,
    desired: &NdArray<T>,
    err_msg: &str,
    verbose: bool,
) -> Result<()> {
    assert_array_equal(actual, desired, err_msg, verbose)
}

/// `numpy.testing.assert_equal(actual, desired)` for two numbers: NaNs are equal to each other, and `0.0` differs from `-0.0`.
///
/// # Errors
/// `AssertionError` if they differ.
pub fn assert_equal_scalar<T: Comparable>(
    actual: T,
    desired: T,
    err_msg: &str,
    verbose: bool,
) -> Result<()> {
    let (a, d) = (actual.to_f64(), desired.to_f64());
    let msg = || {
        build_err_msg_items(
            &[actual.scalar_str(), desired.scalar_str()],
            err_msg,
            "Items are not equal:",
            verbose,
            ["ACTUAL", "DESIRED"],
        )
        .pipe(Ok::<String, NumError>)
    };
    if T::FLOAT && a.is_nan() && d.is_nan() {
        return Ok(());
    }
    if T::FLOAT && a == 0.0 && d == 0.0 && a.is_sign_negative() != d.is_sign_negative() {
        return fail(msg()?);
    }
    if actual == desired {
        Ok(())
    } else {
        fail(msg()?)
    }
}

trait Pipe: Sized {
    fn pipe<R>(self, f: impl FnOnce(Self) -> R) -> R {
        f(self)
    }
}
impl<T> Pipe for T {}

/// `numpy.testing.assert_array_less(x, y)`: every element of `x` is strictly below the one of `y`.
///
/// # Errors
/// `AssertionError` if some are not.
pub fn assert_array_less<T: Comparable>(
    x: &NdArray<T>,
    y: &NdArray<T>,
    err_msg: &str,
    verbose: bool,
) -> Result<()> {
    assert_array_compare(
        |a, b| a < b,
        x,
        y,
        &Compare {
            err_msg,
            verbose,
            header: "Arrays are not strictly ordered `x < y`",
            equal_inf: false,
            names: ["x", "y"],
            ..Compare::default()
        },
    )
}

/// `numpy.testing.assert_array_almost_equal(actual, desired, decimal)`: `abs(desired - actual) < 1.5 * 10**-decimal`.
///
/// # Errors
/// `AssertionError` if some elements differ by more.
pub fn assert_array_almost_equal<T: Comparable>(
    actual: &NdArray<T>,
    desired: &NdArray<T>,
    decimal: i32,
    err_msg: &str,
    verbose: bool,
) -> Result<()> {
    let header = format!("Arrays are not almost equal to {decimal} decimals");
    let limit = 1.5 * 10.0_f64.powi(-decimal);
    assert_array_compare(
        |x, y| x.abs_diff_(y).to_f64() < limit,
        actual,
        desired,
        &Compare {
            err_msg,
            verbose,
            header: &header,
            precision: usize::try_from(decimal.max(0)).unwrap_or(0),
            ..Compare::default()
        },
    )
}

/// `numpy.testing.assert_almost_equal(actual, desired, decimal)` for two numbers.
///
/// # Errors
/// `AssertionError` if they differ by `1.5 * 10**-decimal` or more.
pub fn assert_almost_equal(
    actual: f64,
    desired: f64,
    decimal: i32,
    err_msg: &str,
    verbose: bool,
) -> Result<()> {
    let header = format!("Arrays are not almost equal to {decimal} decimals");
    let msg = || {
        build_err_msg_items(
            &[actual.scalar_str(), desired.scalar_str()],
            err_msg,
            &header,
            verbose,
            ["ACTUAL", "DESIRED"],
        )
    };
    if !(desired.is_finite() && actual.is_finite()) {
        if desired.is_nan() || actual.is_nan() {
            if !(desired.is_nan() && actual.is_nan()) {
                return fail(msg());
            }
        } else if desired != actual {
            return fail(msg());
        }
        return Ok(());
    }
    if (desired - actual).abs() >= 1.5 * 10.0_f64.powi(-decimal) {
        fail(msg())
    } else {
        Ok(())
    }
}

/// `numpy.testing.assert_approx_equal(actual, desired, significant)`.
///
/// # Errors
/// `AssertionError` if they differ in the first `significant` digits.
pub fn assert_approx_equal(
    actual: f64,
    desired: f64,
    significant: i32,
    err_msg: &str,
    verbose: bool,
) -> Result<()> {
    if desired == actual {
        return Ok(());
    }
    let scale = 0.5 * (desired.abs() + actual.abs());
    let scale = 10.0_f64.powf(scale.log10().floor());
    let sc_desired = if scale == 0.0 { 0.0 } else { desired / scale };
    let sc_actual = if scale == 0.0 { 0.0 } else { actual / scale };
    let header = format!("Items are not equal to {significant} significant digits:");
    let msg = build_err_msg_items(
        &[actual.scalar_str(), desired.scalar_str()],
        err_msg,
        &header,
        verbose,
        ["ACTUAL", "DESIRED"],
    );
    if !(desired.is_finite() && actual.is_finite()) {
        if desired.is_nan() || actual.is_nan() {
            if !(desired.is_nan() && actual.is_nan()) {
                return fail(msg);
            }
        } else if desired != actual {
            return fail(msg);
        }
        return Ok(());
    }
    if (sc_desired - sc_actual).abs() >= 10.0_f64.powi(-(significant - 1)) {
        fail(msg)
    } else {
        Ok(())
    }
}

/// `numpy.testing.assert_allclose(actual, desired, rtol, atol, equal_nan)`.
///
/// # Errors
/// `AssertionError` if some elements are not close.
pub fn assert_allclose(
    actual: &NdArray<f64>,
    desired: &NdArray<f64>,
    rtol: f64,
    atol: f64,
    equal_nan: bool,
    err_msg: &str,
    verbose: bool,
) -> Result<()> {
    let header = format!(
        "Not equal to tolerance rtol={}, atol={}",
        general6(rtol),
        general6(atol)
    );
    assert_array_compare(
        |x, y| {
            if x.is_nan() || y.is_nan() {
                return equal_nan && x.is_nan() && y.is_nan();
            }
            if x == y {
                return true;
            }
            x.is_finite() && y.is_finite() && (x - y).abs() <= atol + rtol * y.abs()
        },
        actual,
        desired,
        &Compare {
            err_msg,
            verbose,
            header: &header,
            equal_nan,
            ..Compare::default()
        },
    )
}

/// Python's `format(x, 'g')`.
fn general6(x: f64) -> String {
    crate::textio::printf("%g", &[crate::textio::FormatArg::Float(x)]).unwrap_or_default()
}

fn integer_repr_f64(x: f64) -> i64 {
    let bits = x.to_bits() as i64;
    if bits < 0 { i64::MIN - bits } else { bits }
}

/// `numpy.testing.nulp_diff(x, y)`: the distance in representable doubles between two numbers.
#[must_use]
pub fn nulp_diff(x: f64, y: f64) -> f64 {
    (integer_repr_f64(x) as f64 - integer_repr_f64(y) as f64).abs()
}

/// `numpy.testing.assert_array_max_ulp(a, b, maxulp)`.
///
/// # Errors
/// `AssertionError` if some pair is farther apart than `maxulp`.
pub fn assert_array_max_ulp(
    a: &NdArray<f64>,
    b: &NdArray<f64>,
    maxulp: f64,
) -> Result<NdArray<f64>> {
    let diffs = a.zip_with(b, |&x, &y| {
        if x.is_nan() && y.is_nan() {
            0.0
        } else {
            nulp_diff(x, y)
        }
    })?;
    let worst = diffs.to_vec().into_iter().fold(0.0_f64, f64::max);
    if worst > maxulp {
        return fail(format!(
            "Arrays are not almost equal up to {} ULP (max difference is {} ULP)",
            general6(maxulp),
            general6(worst)
        ));
    }
    Ok(diffs)
}

/// `numpy.testing.assert_array_almost_equal_nulp(x, y, nulp)`.
///
/// # Errors
/// `AssertionError` if some pair differs by more than `nulp` units in the last place.
pub fn assert_array_almost_equal_nulp(x: &NdArray<f64>, y: &NdArray<f64>, nulp: f64) -> Result<()> {
    let ok = x
        .to_vec()
        .iter()
        .zip(y.broadcast_to(x.shape())?.to_vec().iter())
        .all(|(&a, &b)| {
            let larger = if a.abs() > b.abs() { a.abs() } else { b.abs() };
            (a - b).abs() <= nulp * spacing(larger)
        });
    if ok {
        return Ok(());
    }
    let max = x
        .to_vec()
        .iter()
        .zip(y.to_vec().iter())
        .map(|(&a, &b)| nulp_diff(a, b))
        .fold(0.0, f64::max);
    fail(format!(
        "Arrays are not equal to {} ULP (max is {})",
        general6(nulp),
        general6(max)
    ))
}

fn spacing(x: f64) -> f64 {
    let bits = x.to_bits();
    f64::from_bits(bits + 1) - x
}

/// `numpy.testing.assert_string_equal(actual, desired)`.
///
/// # Errors
/// `AssertionError` listing the differing lines.
pub fn assert_string_equal(actual: &str, desired: &str) -> Result<()> {
    if actual == desired {
        return Ok(());
    }
    let (a, d): (Vec<&str>, Vec<&str>) = (
        actual.split_inclusive('\n').collect(),
        desired.split_inclusive('\n').collect(),
    );
    let mut lines = String::new();
    for i in 0..a.len().max(d.len()) {
        let (x, y) = (
            a.get(i).copied().unwrap_or(""),
            d.get(i).copied().unwrap_or(""),
        );
        if x != y {
            if !x.is_empty() {
                lines.push_str(&format!("- {x}"));
                if !x.ends_with('\n') {
                    lines.push('\n');
                }
            }
            if !y.is_empty() {
                lines.push_str(&format!("+ {y}"));
                if !y.ends_with('\n') {
                    lines.push('\n');
                }
            }
        }
    }
    fail(format!("Differences in strings:\n{}", lines.trim_end()))
}

/// `numpy.testing.print_assert_equal(test_string, actual, desired)`.
///
/// # Errors
/// `AssertionError` with both values written out.
pub fn print_assert_equal<T: PartialEq + std::fmt::Debug>(
    test_string: &str,
    actual: &T,
    desired: &T,
) -> Result<()> {
    if actual == desired {
        return Ok(());
    }
    fail(format!(
        "{test_string} failed\nACTUAL: \n{actual:?}\nDESIRED: \n{desired:?}\n"
    ))
}

/// `numpy.testing.assert_warns(...)`: runs `f` and checks that it recorded a floating-point warning (see `errstate`).
///
/// # Errors
/// `AssertionError` if no warning was recorded.
pub fn assert_warns<R>(f: impl FnOnce() -> R) -> Result<R> {
    drop(crate::take_warnings());
    let value = f();
    if crate::take_warnings().is_empty() {
        return fail("No warning raised");
    }
    Ok(value)
}

/// `numpy.testing.assert_no_warnings(...)`: runs `f` and checks that it recorded no warning.
///
/// # Errors
/// `AssertionError` listing the warnings that were recorded.
pub fn assert_no_warnings<R>(f: impl FnOnce() -> R) -> Result<R> {
    drop(crate::take_warnings());
    let value = f();
    let warnings = crate::take_warnings();
    if warnings.is_empty() {
        Ok(value)
    } else {
        fail(format!(
            "Got warnings when calling function: [{}]",
            warnings.join(", ")
        ))
    }
}
