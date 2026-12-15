//! The functions of `numpy.ma.core`: constructors from conditions, masks, and the masked ufuncs.

use crate::error::{NumError, Result};
use crate::ndarray::NdArray;

use super::{MaFloat, MaskedArray, default_fill_value};

/// `numpy.ma.getdata(a)`.
pub fn getdata<F: MaFloat>(a: &MaskedArray<F>) -> NdArray<F> {
    a.data().copy()
}

/// `numpy.ma.getmask(a)`: `None` for `nomask`.
pub fn getmask<F: MaFloat>(a: &MaskedArray<F>) -> Option<NdArray<bool>> {
    a.mask().map(NdArray::copy)
}

/// `numpy.ma.getmaskarray(a)`.
pub fn getmaskarray<F: MaFloat>(a: &MaskedArray<F>) -> NdArray<bool> {
    a.getmaskarray()
}

/// `numpy.ma.filled(a, fill_value)`.
pub fn filled<F: MaFloat>(a: &MaskedArray<F>, fill_value: Option<F>) -> NdArray<F> {
    a.filled(fill_value)
}

/// `numpy.ma.compressed(a)`.
pub fn compressed<F: MaFloat>(a: &MaskedArray<F>) -> NdArray<F> {
    a.compressed()
}

/// `numpy.ma.count_masked(a, axis)`.
///
/// # Errors
/// `AxisError` if out of range.
pub fn count_masked<F: MaFloat>(a: &MaskedArray<F>, axis: Option<isize>) -> Result<NdArray<usize>> {
    a.count_masked(axis)
}

/// `numpy.ma.is_masked(a)`.
pub fn is_masked<F: MaFloat>(a: &MaskedArray<F>) -> bool {
    a.is_masked()
}

/// `numpy.ma.is_mask(m)`: always true of a boolean array.
pub fn is_mask(_m: &NdArray<bool>) -> bool {
    true
}

/// `numpy.ma.make_mask(m, shrink)`: `None` (`nomask`) if nothing is set and `shrink`.
pub fn make_mask(m: &NdArray<bool>, shrink: bool) -> Option<NdArray<bool>> {
    if shrink && !m.to_vec().contains(&true) {
        None
    } else {
        Some(m.copy())
    }
}

/// `numpy.ma.make_mask_none(shape)`: a mask with nothing set.
pub fn make_mask_none(shape: &[usize]) -> NdArray<bool> {
    NdArray::from_fn(shape, |_| false)
}

/// `numpy.ma.mask_or(m1, m2, shrink)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn mask_or(
    m1: Option<&NdArray<bool>>,
    m2: Option<&NdArray<bool>>,
    shrink: bool,
) -> Result<Option<NdArray<bool>>> {
    let out = match (m1, m2) {
        (None, None) => return Ok(None),
        (Some(a), None) | (None, Some(a)) => a.copy(),
        (Some(a), Some(b)) => a.zip_with(b, |&x, &y| x || y)?,
    };
    Ok(if shrink {
        make_mask(&out, true)
    } else {
        Some(out)
    })
}

/// `numpy.ma.masked_where(condition, a)`: `a` masked where the condition holds (and where it already was).
///
/// # Errors
/// `IndexError` if the shapes differ.
pub fn masked_where<F: MaFloat>(
    condition: &NdArray<bool>,
    a: &MaskedArray<F>,
) -> Result<MaskedArray<F>> {
    if condition.shape() != a.shape() {
        return Err(NumError::index(format!(
            "Inconsistent shape between the condition and the input (got {} and {})",
            crate::ndarray::shape_repr(condition.shape()),
            crate::ndarray::shape_repr(a.shape())
        )));
    }
    let both = condition.zip_with(&a.getmaskarray(), |&c, &m| c || m)?;
    let mut out = a.copy();
    out.set_mask(None)?;
    out.mask = make_mask(&both, true);
    Ok(out)
}

fn plain<F: MaFloat>(x: &NdArray<F>) -> MaskedArray<F> {
    MaskedArray {
        data: x.copy(),
        mask: None,
        fill_value: default_fill_value(),
        hardmask: false,
    }
}

fn masked_cmp<F: MaFloat>(x: &NdArray<F>, test: impl Fn(F) -> bool) -> Result<MaskedArray<F>> {
    masked_where(&x.map(|&v| test(v)), &plain(x))
}

/// `numpy.ma.masked_greater(x, value)`.
///
/// # Errors
/// Never in practice.
pub fn masked_greater<F: MaFloat>(x: &NdArray<F>, value: F) -> Result<MaskedArray<F>> {
    masked_cmp(x, |v| v > value)
}

/// `numpy.ma.masked_greater_equal(x, value)`.
///
/// # Errors
/// Never in practice.
pub fn masked_greater_equal<F: MaFloat>(x: &NdArray<F>, value: F) -> Result<MaskedArray<F>> {
    masked_cmp(x, |v| v >= value)
}

/// `numpy.ma.masked_less(x, value)`.
///
/// # Errors
/// Never in practice.
pub fn masked_less<F: MaFloat>(x: &NdArray<F>, value: F) -> Result<MaskedArray<F>> {
    masked_cmp(x, |v| v < value)
}

/// `numpy.ma.masked_less_equal(x, value)`.
///
/// # Errors
/// Never in practice.
pub fn masked_less_equal<F: MaFloat>(x: &NdArray<F>, value: F) -> Result<MaskedArray<F>> {
    masked_cmp(x, |v| v <= value)
}

/// `numpy.ma.masked_not_equal(x, value)`.
///
/// # Errors
/// Never in practice.
pub fn masked_not_equal<F: MaFloat>(x: &NdArray<F>, value: F) -> Result<MaskedArray<F>> {
    masked_cmp(x, |v| v != value)
}

/// `numpy.ma.masked_equal(x, value)`: the fill value becomes `value`.
///
/// # Errors
/// Never in practice.
pub fn masked_equal<F: MaFloat>(x: &NdArray<F>, value: F) -> Result<MaskedArray<F>> {
    Ok(masked_cmp(x, |v| v == value)?.with_fill_value(value))
}

/// `numpy.ma.masked_inside(x, v1, v2)`: masked in the closed interval.
///
/// # Errors
/// Never in practice.
pub fn masked_inside<F: MaFloat>(x: &NdArray<F>, v1: F, v2: F) -> Result<MaskedArray<F>> {
    let (lo, hi) = if v1 > v2 { (v2, v1) } else { (v1, v2) };
    masked_cmp(x, |v| v >= lo && v <= hi)
}

/// `numpy.ma.masked_outside(x, v1, v2)`: masked outside the closed interval.
///
/// # Errors
/// Never in practice.
pub fn masked_outside<F: MaFloat>(x: &NdArray<F>, v1: F, v2: F) -> Result<MaskedArray<F>> {
    let (lo, hi) = if v1 > v2 { (v2, v1) } else { (v1, v2) };
    masked_cmp(x, |v| v < lo || v > hi)
}

/// `numpy.ma.masked_invalid(a)`: masked where not finite; the mask is a full array.
///
/// # Errors
/// Never in practice.
pub fn masked_invalid<F: MaFloat>(x: &NdArray<F>) -> Result<MaskedArray<F>> {
    let bad = x.map(|v| !v.is_finite());
    let mut out = plain(x);
    out.mask = Some(bad);
    Ok(out)
}

/// `numpy.ma.masked_values(x, value, rtol, atol)`: masked where close to `value`; the fill value becomes `value`.
///
/// # Errors
/// Never in practice.
pub fn masked_values<F: MaFloat>(
    x: &NdArray<F>,
    value: F,
    rtol: F,
    atol: F,
) -> Result<MaskedArray<F>> {
    let close = |v: F| (v - value).abs() <= atol + rtol * value.abs();
    let mut out = masked_cmp(x, close)?.with_fill_value(value);
    out.shrink_mask();
    Ok(out)
}

/// `numpy.ma.fix_invalid(a, fill_value)`: non-finite entries are masked and replaced by the fill value.
pub fn fix_invalid<F: MaFloat>(a: &MaskedArray<F>, fill_value: Option<F>) -> MaskedArray<F> {
    let invalid = a.data().map(|v| !v.is_finite());
    if !invalid.to_vec().contains(&true) {
        return a.copy();
    }
    let fill = fill_value.unwrap_or(a.fill_value());
    let data = a
        .data()
        .zip_with(&invalid, |&d, &bad| if bad { fill } else { d })
        .unwrap_or_else(|_| unreachable!("same shape"));
    let mask = a
        .getmaskarray()
        .zip_with(&invalid, |&m, &bad| m || bad)
        .unwrap_or_else(|_| unreachable!("same shape"));
    MaskedArray {
        data,
        mask: Some(mask),
        fill_value: a.fill_value(),
        hardmask: a.hardmask(),
    }
}

/// `numpy.ma.zeros(shape)`.
pub fn zeros<F: MaFloat>(shape: &[usize]) -> MaskedArray<F> {
    plain(&NdArray::from_fn(shape, |_| F::zero()))
}

/// `numpy.ma.ones(shape)`.
pub fn ones<F: MaFloat>(shape: &[usize]) -> MaskedArray<F> {
    plain(&NdArray::from_fn(shape, |_| F::one()))
}

/// `numpy.ma.empty(shape)` (zeros here: there is no uninitialized memory).
pub fn empty<F: MaFloat>(shape: &[usize]) -> MaskedArray<F> {
    zeros(shape)
}

/// `numpy.ma.masked_all(shape)`: everything masked.
pub fn masked_all<F: MaFloat>(shape: &[usize]) -> MaskedArray<F> {
    let mut out = zeros::<F>(shape);
    out.mask = Some(NdArray::from_fn(shape, |_| true));
    out
}

/// `numpy.ma.masked_all_like(a)`.
pub fn masked_all_like<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    masked_all(a.shape())
}

/// `numpy.ma.array(data, mask)`.
///
/// # Errors
/// `ValueError` if the mask differs in size.
pub fn array<F: MaFloat>(data: NdArray<F>, mask: Option<NdArray<bool>>) -> Result<MaskedArray<F>> {
    MaskedArray::new(data, mask)
}

/// `numpy.ma.asarray(a)`.
pub fn asarray<F: MaFloat>(a: &MaskedArray<F>) -> MaskedArray<F> {
    a.view()
}

/// `numpy.ma.set_fill_value(a, v)`.
pub fn set_fill_value<F: MaFloat>(a: &mut MaskedArray<F>, v: F) {
    a.set_fill_value(v);
}

/// `numpy.ma.get_fill_value(a)`.
pub fn get_fill_value<F: MaFloat>(a: &MaskedArray<F>) -> F {
    a.fill_value()
}

/// `numpy.ma.common_fill_value(a, b)`: the fill value if both agree.
pub fn common_fill_value<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Option<F> {
    (a.fill_value() == b.fill_value()).then(|| a.fill_value())
}

/// `numpy.ma.harden_mask(a)`.
pub fn harden_mask<F: MaFloat>(a: &mut MaskedArray<F>) {
    a.harden_mask();
}

/// `numpy.ma.soften_mask(a)`.
pub fn soften_mask<F: MaFloat>(a: &mut MaskedArray<F>) {
    a.soften_mask();
}

fn combined_mask<F: MaFloat>(
    a: &MaskedArray<F>,
    b: &MaskedArray<F>,
) -> Result<Option<NdArray<bool>>> {
    mask_or(a.mask(), b.mask(), false)
}

/// A binary ufunc on masked arrays: masked where either is; the data keeps `a`'s value there.
fn binary<F: MaFloat>(
    a: &MaskedArray<F>,
    b: &MaskedArray<F>,
    f: impl Fn(F, F) -> F,
) -> Result<MaskedArray<F>> {
    let mask = combined_mask(a, b)?;
    // equal shapes (the common case): one pass over the two data arrays and the mask, writing the result once. Masked places
    // keep `a`'s value and are not computed, which is what the general path below ends with too.
    let fast = match &mask {
        Some(m) if a.data().shape() == b.data().shape() && m.shape() == a.data().shape() => {
            let (ad, bd, md) = (a.data().c_data(), b.data().c_data(), m.c_data());
            let data: Vec<F> = ad
                .iter()
                .zip(bd.iter())
                .zip(md.iter())
                .map(|((&x, &y), &masked)| if masked { x } else { f(x, y) })
                .collect();
            Some(NdArray::from_vec(data, a.data().shape())?)
        }
        _ => None,
    };
    if let Some(data) = fast {
        let mut out = a.rebuilt(data, mask);
        out.hardmask = a.hardmask();
        return Ok(out);
    }
    let result = a.data().zip_with(b.data(), |&x, &y| f(x, y))?;
    let data = match &mask {
        None => result,
        Some(m) => {
            let da = a.data().broadcast_to(result.shape())?;
            let masked = m.broadcast_to(result.shape())?;
            result
                .zip_with(&da, |&r, &d| (r, d))?
                .zip_with(&masked, |&(r, d), &m| if m { d } else { r })?
        }
    };
    let mut out = a.rebuilt(data, mask);
    out.hardmask = a.hardmask();
    Ok(out)
}

macro_rules! binary_op {
    ($($(#[$doc:meta])* $name:ident => $f:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// `ValueError` if the shapes do not broadcast.
        pub fn $name<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
            binary(a, b, $f)
        }
    )*};
}

binary_op! {
    /// `numpy.ma.add(a, b)`.
    add => |x, y| x + y;
    /// `numpy.ma.subtract(a, b)`.
    subtract => |x, y| x - y;
    /// `numpy.ma.multiply(a, b)`.
    multiply => |x, y| x * y;
    /// `numpy.ma.power(a, b)`.
    power => |x: F, y: F| x.powf(y);
    /// `numpy.ma.arctan2(a, b)`.
    arctan2 => |x: F, y: F| x.atan2(y);
    /// `numpy.ma.hypot(a, b)`.
    hypot => |x: F, y: F| x.hypot(y);
}

/// A division whose result is masked where the divisor is (nearly) zero or the quotient is not finite.
fn domained<F: MaFloat>(
    a: &MaskedArray<F>,
    b: &MaskedArray<F>,
    f: impl Fn(F, F) -> F,
    bad: impl Fn(F, F) -> bool,
) -> Result<MaskedArray<F>> {
    let shape = a.data().shape();
    let plain_masks = [a.mask(), b.mask()]
        .into_iter()
        .flatten()
        .all(|m| m.shape() == shape);
    if shape == b.data().shape() && plain_masks {
        // equal shapes: one pass writing the data and the mask once; masked places keep `a`'s value
        let (ad, bd) = (a.data().c_data(), b.data().c_data());
        let (am, bm) = (a.mask().map(NdArray::c_data), b.mask().map(NdArray::c_data));
        let mut data = Vec::with_capacity(ad.len());
        let mut flags = Vec::with_capacity(ad.len());
        for (i, (&x, &y)) in ad.iter().zip(bd.iter()).enumerate() {
            let r = f(x, y);
            let inherited = am.as_ref().is_some_and(|m| m[i]) || bm.as_ref().is_some_and(|m| m[i]);
            let masked = inherited || bad(x, y) || !r.is_finite();
            data.push(if masked { x } else { r });
            flags.push(masked);
        }
        let m = NdArray::from_vec(flags, shape)?;
        return Ok(a.rebuilt(NdArray::from_vec(data, shape)?, Some(m)));
    }
    let result = a.data().zip_with(b.data(), |&x, &y| f(x, y))?;
    let domain = a.data().zip_with(b.data(), |&x, &y| bad(x, y))?;
    let finite = result.map(|v| !v.is_finite());
    let mut m = domain.zip_with(&finite, |&p, &q| p || q)?;
    for src in [a.mask(), b.mask()].into_iter().flatten() {
        m = m.zip_with(src, |&p, &q| p || q)?;
    }
    let da = a.data().broadcast_to(result.shape())?;
    let db_masked = m.clone();
    // numpy: result is zeroed where masked and the first operand added back
    let data = result
        .zip_with(&db_masked, |&r, &masked| if masked { F::zero() } else { r })?
        .zip_with(
            &da.zip_with(&db_masked, |&d, &masked| if masked { d } else { F::zero() })?,
            |&r, &d| r + d,
        )?;
    Ok(a.rebuilt(data, Some(m)))
}

/// `numpy.ma.divide(a, b)` (true division): masked where `b` is zero.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn divide<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let tiny = F::min_positive_value();
    domained(a, b, |x, y| x / y, move |x, y| x.abs() * tiny >= y.abs())
}

/// `numpy.ma.true_divide(a, b)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn true_divide<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    divide(a, b)
}

/// `numpy.ma.floor_divide(a, b)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn floor_divide<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let tiny = F::min_positive_value();
    domained(
        a,
        b,
        |x, y| (x / y).floor(),
        move |x, y| x.abs() * tiny >= y.abs(),
    )
}

/// `numpy.ma.mod(a, b)` / `remainder`: sign of the divisor, as Python.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn remainder<F: MaFloat>(a: &MaskedArray<F>, b: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    let tiny = F::min_positive_value();
    domained(
        a,
        b,
        |x, y| {
            let r = x % y;
            if r != F::zero() && (r < F::zero()) != (y < F::zero()) {
                r + y
            } else {
                r
            }
        },
        move |x, y| x.abs() * tiny >= y.abs(),
    )
}

/// A unary ufunc: masked where the argument is; with a domain, also where the argument is `outside` it or the result is
/// not finite. Masked entries keep the argument's value.
fn unary<F: MaFloat>(
    a: &MaskedArray<F>,
    f: impl Fn(F) -> F,
    outside: Option<impl Fn(F) -> bool>,
) -> Result<MaskedArray<F>> {
    unary_by(a, |xs| xs.iter().map(|&x| f(x)).collect(), &f, outside)
}

/// [`unary`] with `all`, the function over a whole slice (`f` one element at a time).
fn unary_by<F: MaFloat>(
    a: &MaskedArray<F>,
    all: impl Fn(&[F]) -> Vec<F>,
    f: impl Fn(F) -> F,
    outside: Option<impl Fn(F) -> bool>,
) -> Result<MaskedArray<F>> {
    let shape = a.data().shape();
    if a.mask().is_none_or(|m| m.shape() == shape) {
        // the function over all the data first and the masked entries put back after: two loops the compiler can vectorise,
        // and no temporary arrays
        let ad = a.data().c_data();
        let am = a.mask().map(NdArray::c_data);
        let mut data = all(&ad);
        let flags = match (&outside, am.as_deref()) {
            (Some(out), am) => {
                let mut flags = Vec::with_capacity(ad.len());
                for (i, (r, &x)) in data.iter_mut().zip(ad.iter()).enumerate() {
                    let masked = am.is_some_and(|m| m[i]) | out(x) | !r.is_finite();
                    if masked {
                        *r = x;
                    }
                    flags.push(masked);
                }
                Some(flags)
            }
            (None, Some(m)) => {
                for ((r, &x), &masked) in data.iter_mut().zip(ad.iter()).zip(m) {
                    *r = if masked { x } else { *r };
                }
                Some(m.to_vec())
            }
            (None, None) => None,
        };
        let data = NdArray::from_vec(data, shape)?;
        let mask = flags.map(|f| NdArray::from_vec(f, shape)).transpose()?;
        return Ok(a.rebuilt(data, mask));
    }
    let result = a.data().map(|&v| f(v));
    let Some(outside) = outside else {
        let data = match a.mask() {
            None => result,
            Some(m) => result
                .zip_with(a.data(), |&r, &d| (r, d))?
                .zip_with(m, |&(r, d), &masked| if masked { d } else { r })?,
        };
        return Ok(a.rebuilt(data, a.mask().map(NdArray::copy)));
    };
    let bad = a
        .data()
        .zip_with(&result, |&d, &r| outside(d) || !r.is_finite())?;
    let m = match a.mask() {
        Some(am) => bad.zip_with(am, |&p, &q| p || q)?,
        None => bad,
    };
    let data = result
        .zip_with(a.data(), |&r, &d| (r, d))?
        .zip_with(&m, |&(r, d), &masked| if masked { d } else { r })?;
    Ok(a.rebuilt(data, Some(m)))
}

macro_rules! unary_op {
    ($($(#[$doc:meta])* $name:ident => $f:expr, $dom:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// Never in practice.
        pub fn $name<F: MaFloat>(a: &MaskedArray<F>) -> Result<MaskedArray<F>> {
            unary(a, $f, $dom)
        }
    )*};
}

/// `numpy.ma.exp(a)`.
///
/// # Errors
/// Never in practice.
pub fn exp<F: MaFloat>(a: &MaskedArray<F>) -> Result<MaskedArray<F>> {
    unary_by(a, F::exp_all, |x: F| x.exp(), None::<fn(F) -> bool>)
}

unary_op! {
    /// `numpy.ma.sqrt(a)`: masked where negative.
    sqrt => |x: F| x.sqrt(), Some(|x: F| x < F::zero());
    /// `numpy.ma.log(a)`: masked where not positive.
    log => |x: F| x.ln(), Some(|x: F| x <= F::zero());
    /// `numpy.ma.log2(a)`.
    log2 => |x: F| x.log2(), Some(|x: F| x <= F::zero());
    /// `numpy.ma.log10(a)`.
    log10 => |x: F| x.log10(), Some(|x: F| x <= F::zero());
    /// `numpy.ma.sin(a)`.
    sin => |x: F| x.sin(), None::<fn(F) -> bool>;
    /// `numpy.ma.cos(a)`.
    cos => |x: F| x.cos(), None::<fn(F) -> bool>;
    /// `numpy.ma.tan(a)`: masked where `|cos x|` is tiny.
    tan => |x: F| x.tan(), Some(|x: F| x.cos().abs() < F::from(1e-35).unwrap_or_else(F::epsilon));
    /// `numpy.ma.arcsin(a)`: masked outside `[-1, 1]`.
    arcsin => |x: F| x.asin(), Some(|x: F| x > F::one() || x < -F::one());
    /// `numpy.ma.arccos(a)`: masked outside `[-1, 1]`.
    arccos => |x: F| x.acos(), Some(|x: F| x > F::one() || x < -F::one());
    /// `numpy.ma.arctan(a)`.
    arctan => |x: F| x.atan(), None::<fn(F) -> bool>;
    /// `numpy.ma.sinh(a)`.
    sinh => |x: F| x.sinh(), None::<fn(F) -> bool>;
    /// `numpy.ma.cosh(a)`.
    cosh => |x: F| x.cosh(), None::<fn(F) -> bool>;
    /// `numpy.ma.tanh(a)`.
    tanh => |x: F| x.tanh(), None::<fn(F) -> bool>;
    /// `numpy.ma.arcsinh(a)`.
    arcsinh => |x: F| x.asinh(), None::<fn(F) -> bool>;
    /// `numpy.ma.arccosh(a)`: masked below 1.
    arccosh => |x: F| x.acosh(), Some(|x: F| x < F::one());
    /// `numpy.ma.arctanh(a)`: masked where `|x| >= 1`.
    arctanh => |x: F| x.atanh(), Some(|x: F| x > F::one() - F::from(1e-15).unwrap_or_else(F::epsilon) || x < -F::one() + F::from(1e-15).unwrap_or_else(F::epsilon));
    /// `numpy.ma.absolute(a)`.
    absolute => |x: F| x.abs(), None::<fn(F) -> bool>;
    /// `numpy.ma.negative(a)`.
    negative => |x: F| -x, None::<fn(F) -> bool>;
    /// `numpy.ma.floor(a)`.
    floor => |x: F| x.floor(), None::<fn(F) -> bool>;
    /// `numpy.ma.ceil(a)`.
    ceil => |x: F| x.ceil(), None::<fn(F) -> bool>;
    /// `numpy.ma.fabs(a)`.
    fabs => |x: F| x.abs(), None::<fn(F) -> bool>;
    /// `numpy.ma.conjugate(a)`.
    conjugate => |x: F| x, None::<fn(F) -> bool>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nd(v: &[f64]) -> NdArray<f64> {
        NdArray::from_values(v.to_vec())
    }

    #[test]
    fn masked_where_combines_with_existing_mask() {
        let a = MaskedArray::new(
            nd(&[1.0, 2.0, 3.0]),
            Some(NdArray::from_values(vec![true, false, false])),
        )
        .unwrap();
        let cond = NdArray::from_values(vec![false, true, false]);
        let out = masked_where(&cond, &a).unwrap();
        assert_eq!(out.mask().unwrap().to_vec(), [true, true, false]);
    }

    #[test]
    fn masked_where_checks_the_shape() {
        let a = MaskedArray::new(nd(&[1.0, 2.0, 3.0]), None).unwrap();
        let cond = NdArray::from_values(vec![true, false]);
        assert_eq!(
            masked_where(&cond, &a).unwrap_err().kind().name(),
            "IndexError"
        );
    }

    #[test]
    fn masked_equal_sets_the_fill_value() {
        let out = masked_equal(&nd(&[1.0, 2.0, 2.0]), 2.0).unwrap();
        assert_eq!(out.fill_value(), 2.0);
        assert_eq!(out.mask().unwrap().to_vec(), [false, true, true]);
    }

    #[test]
    fn masked_inside_takes_the_bounds_in_either_order() {
        let x = nd(&[0.0, 1.0, 2.0, 3.0]);
        let a = masked_inside(&x, 1.0, 2.0).unwrap();
        let b = masked_inside(&x, 2.0, 1.0).unwrap();
        assert_eq!(a.mask().unwrap().to_vec(), b.mask().unwrap().to_vec());
        assert_eq!(a.mask().unwrap().to_vec(), [false, true, true, false]);
    }

    #[test]
    fn masked_invalid_masks_nan_and_inf() {
        let out = masked_invalid(&nd(&[1.0, f64::NAN, f64::INFINITY])).unwrap();
        assert_eq!(out.mask().unwrap().to_vec(), [false, true, true]);
    }

    #[test]
    fn masked_values_uses_a_tolerance() {
        let out = masked_values(&nd(&[1.1, 1.1000001, 2.0]), 1.1, 1e-5, 1e-8).unwrap();
        assert_eq!(out.mask().unwrap().to_vec(), [true, true, false]);
    }

    #[test]
    fn fix_invalid_replaces_and_masks() {
        let a = MaskedArray::new(nd(&[1.0, f64::NAN]), None).unwrap();
        let out = fix_invalid(&a, Some(-1.0));
        assert_eq!(out.data().to_vec(), [1.0, -1.0]);
        assert_eq!(out.mask().unwrap().to_vec(), [false, true]);
    }

    #[test]
    fn mask_or_shrinks_to_nomask() {
        let m = NdArray::from_values(vec![false, false]);
        assert!(mask_or(Some(&m), Some(&m), true).unwrap().is_none());
        assert!(mask_or(Some(&m), Some(&m), false).unwrap().is_some());
    }

    #[test]
    fn domain_masks_division_by_zero_and_keeps_the_numerator() {
        let a = MaskedArray::new(nd(&[1.0, 4.0]), None).unwrap();
        let b = MaskedArray::new(nd(&[2.0, 0.0]), None).unwrap();
        let q = divide(&a, &b).unwrap();
        assert_eq!(q.mask().unwrap().to_vec(), [false, true]);
        assert_eq!(q.data().to_vec(), [0.5, 4.0]);
    }

    #[test]
    fn sqrt_masks_negatives_and_keeps_their_data() {
        let a = MaskedArray::new(nd(&[4.0, -9.0]), None).unwrap();
        let r = sqrt(&a).unwrap();
        assert_eq!(r.data().to_vec(), [2.0, -9.0]);
        assert_eq!(r.mask().unwrap().to_vec(), [false, true]);
    }

    #[test]
    fn exp_overflow_is_not_masked() {
        let a = MaskedArray::new(nd(&[1000.0]), None).unwrap();
        let r = exp(&a).unwrap();
        assert!(r.mask().is_none());
        assert!(r.data().to_vec()[0].is_infinite());
    }

    #[test]
    fn binary_ops_keep_the_first_operands_data_under_the_mask() {
        let a = MaskedArray::new(
            nd(&[1.0, 2.0]),
            Some(NdArray::from_values(vec![false, true])),
        )
        .unwrap();
        let b = MaskedArray::new(nd(&[10.0, 20.0]), None).unwrap();
        let s = add(&a, &b).unwrap();
        assert_eq!(s.data().to_vec(), [11.0, 2.0]);
        assert_eq!(s.mask().unwrap().to_vec(), [false, true]);
    }

    #[test]
    fn nomask_stays_nomask() {
        let a = MaskedArray::new(nd(&[1.0, 2.0]), None).unwrap();
        assert!(add(&a, &a).unwrap().mask().is_none());
        assert!(
            !masked_all::<f64>(&[2])
                .getmaskarray()
                .to_vec()
                .contains(&false)
        );
    }
}

#[cfg(test)]
mod unary_tests {
    use super::*;

    #[test]
    fn exp_keeps_masked_entries_across_block_boundaries() {
        for n in [0, 1, 255, 256, 257, 1000] {
            let data: Vec<f64> = (0..n)
                .map(|i| {
                    if i % 11 == 3 {
                        f64::NAN
                    } else {
                        i as f64 * 0.7 - 80.0
                    }
                })
                .collect();
            let mask: Vec<bool> = (0..n).map(|i| i % 7 == 0).collect();
            let a = MaskedArray::new(
                NdArray::from_values(data.clone()),
                Some(NdArray::from_values(mask.clone())),
            )
            .unwrap();
            let got = exp(&a).unwrap();
            for (i, (&g, &x)) in got.data().to_vec().iter().zip(&data).enumerate() {
                if mask[i] {
                    assert_eq!(g.to_bits(), x.to_bits(), "{n} {i}");
                } else if x.is_nan() {
                    assert!(g.is_nan());
                } else {
                    assert!((g - x.exp()).abs() <= 4e-16 * x.exp(), "{n} {i}");
                }
            }
        }
    }
}
