//! Array printing: `array2string`, `array_str`, `array_repr`, the print options, and `format_float_positional`,
//! `format_float_scientific` and `base_repr`.
//!
//! The layout follows `numpy.core.arrayprint`: elements in one column width, long rows wrapped at the line width, large
//! arrays summarised with `...`, floats in positional or scientific notation by the size of their values.

use std::cell::RefCell;

use num_core::Complex;

use crate::dtype::HasDType;
use crate::error::{NumError, Result};
use crate::ndarray::NdArray;

/// The `sign` option: how the sign of numbers is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sign {
    /// `'-'`: only negative numbers have a sign.
    Minus,
    /// `'+'`: all numbers have a sign.
    Plus,
    /// `' '`: positive numbers have a space in place of the sign.
    Space,
}

/// The `floatmode` option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatMode {
    /// Always `precision` digits after the point.
    Fixed,
    /// The fewest digits that tell the value apart, however many.
    Unique,
    /// As [`FloatMode::Unique`] but at most `precision` digits.
    MaxPrec,
    /// As [`FloatMode::MaxPrec`], and all numbers have as many digits as the longest.
    MaxPrecEqual,
}

/// What `numpy.get_printoptions()` returns.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PrintOptions {
    /// Digits after the point (8).
    pub precision: usize,
    /// Number of elements from which an array is summarised (1000).
    pub threshold: usize,
    /// Elements shown at each end of a summarised axis (3).
    pub edgeitems: usize,
    /// Characters per line (75).
    pub linewidth: usize,
    /// Print tiny numbers as zero in positional notation (false).
    pub suppress: bool,
    /// How NaN is written ("nan").
    pub nanstr: String,
    /// How infinity is written ("inf").
    pub infstr: String,
    /// The sign option.
    pub sign: Sign,
    /// The float mode.
    pub floatmode: FloatMode,
}

impl Default for PrintOptions {
    fn default() -> Self {
        Self {
            precision: 8,
            threshold: 1000,
            edgeitems: 3,
            linewidth: 75,
            suppress: false,
            nanstr: "nan".into(),
            infstr: "inf".into(),
            sign: Sign::Minus,
            floatmode: FloatMode::MaxPrec,
        }
    }
}

thread_local! {
    static OPTIONS: RefCell<PrintOptions> = RefCell::new(PrintOptions::default());
}

/// `numpy.get_printoptions()`.
#[must_use]
pub fn get_printoptions() -> PrintOptions {
    OPTIONS.with(|o| o.borrow().clone())
}

/// `numpy.set_printoptions(...)`: replaces the options (change what [`get_printoptions`] gives and pass it back).
pub fn set_printoptions(options: PrintOptions) {
    OPTIONS.with(|o| *o.borrow_mut() = options);
}

/// The guard of [`printoptions`]: puts the previous options back when dropped.
#[derive(Debug)]
pub struct PrintOptionsGuard {
    old: PrintOptions,
}

impl Drop for PrintOptionsGuard {
    fn drop(&mut self) {
        set_printoptions(self.old.clone());
    }
}

/// `numpy.printoptions(...)`: the options hold until the guard is dropped.
#[must_use]
pub fn printoptions(options: PrintOptions) -> PrintOptionsGuard {
    let old = get_printoptions();
    set_printoptions(options);
    PrintOptionsGuard { old }
}

// ---------------------------------------------------------------------------------------------------------------------
// Float formatting (FloatStyle4 as NumPy uses it, on top of Rust's exact float formatting).
// ---------------------------------------------------------------------------------------------------------------------

/// The `trim` argument of the float formatting functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trim {
    /// `'k'`: keep trailing zeros and the point.
    Keep,
    /// `'.'`: trim trailing zeros, keep the point.
    Dot,
    /// `'0'`: trim trailing zeros, leave one zero after the point.
    Zero,
    /// `'-'`: trim trailing zeros and the point.
    Dash,
}

/// A float type that can be printed.
pub trait PrintFloat: Copy + PartialOrd {
    /// The exact value as `f64`.
    fn to_f64(self) -> f64;
    /// Shortest `{:e}` text of the magnitude (`precision` None) or with that many digits after the point.
    fn sci(self, precision: Option<usize>) -> String;
    /// Shortest positional text of the magnitude (`precision` None) or with that many digits after the point.
    fn pos(self, precision: Option<usize>) -> String;
}

macro_rules! print_float {
    ($($t:ty),*) => {$(impl PrintFloat for $t {
        fn to_f64(self) -> f64 { f64::from(self) }
        fn sci(self, precision: Option<usize>) -> String {
            let x = self.abs();
            precision.map_or_else(|| format!("{x:e}"), |p| format!("{x:.p$e}"))
        }
        fn pos(self, precision: Option<usize>) -> String {
            let x = self.abs();
            precision.map_or_else(|| format!("{x}"), |p| format!("{x:.p$}"))
        }
    })*};
}
print_float!(f32, f64);

/// The arguments of [`format_float_positional`] and [`format_float_scientific`] (the defaults are NumPy's).
#[derive(Clone, Debug)]
pub struct FloatStyle {
    /// Shortest digits that tell the value apart (`true`), or exactly `precision` digits.
    pub unique: bool,
    /// Digits after the point (significant digits when not `fractional`); None for no limit.
    pub precision: Option<usize>,
    /// `precision` counts digits after the point, not significant digits (positional only).
    pub fractional: bool,
    /// Fewest digits after the point.
    pub min_digits: usize,
    /// Trailing zeros and the point.
    pub trim: Trim,
    /// Always write the sign.
    pub sign_plus: bool,
    /// Pad with spaces until this many characters are left of the point.
    pub pad_left: usize,
    /// Pad with spaces until this many characters are right of the point.
    pub pad_right: usize,
    /// Fewest digits of the exponent (scientific only).
    pub exp_digits: usize,
}

impl Default for FloatStyle {
    fn default() -> Self {
        Self {
            unique: true,
            precision: None,
            fractional: true,
            min_digits: 0,
            trim: Trim::Keep,
            sign_plus: false,
            pad_left: 0,
            pad_right: 0,
            exp_digits: 2,
        }
    }
}

/// The significant digits (without trailing zeros) and decimal exponent of a `{:e}` text.
fn parse_sci(text: &str) -> (String, i32) {
    let (mantissa, exp) = text.split_once('e').unwrap_or((text, "0"));
    let mut digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    while digits.len() > 1 && digits.ends_with('0') {
        digits.pop();
    }
    (digits, exp.parse().unwrap_or(0))
}

fn split_point(text: &str) -> (String, String) {
    text.split_once('.').map_or_else(
        || (text.to_string(), String::new()),
        |(a, b)| (a.to_string(), b.to_string()),
    )
}

fn trim_zeros(frac: &mut String) {
    while frac.ends_with('0') {
        frac.pop();
    }
}

impl FloatStyle {
    /// The digits before and after the point of the magnitude.
    fn positional_parts<F: PrintFloat>(&self, x: F) -> (String, String) {
        if !self.fractional {
            let sig = self.precision.unwrap_or(0).max(1);
            let (mut digits, exp) = if self.unique {
                let (d, e) = parse_sci(&x.sci(None));
                if d.len() > sig {
                    parse_sci(&x.sci(Some(sig - 1)))
                } else {
                    (d, e)
                }
            } else {
                parse_sci(&x.sci(Some(sig - 1)))
            };
            if !self.unique {
                while digits.len() < sig {
                    digits.push('0');
                }
            }
            return layout(&digits, exp);
        }
        if !self.unique {
            return split_point(&x.pos(Some(self.precision.unwrap_or(0))));
        }
        let (digits, exp) = parse_sci(&x.sci(None));
        let (mut int, mut frac) = layout(&digits, exp);
        if let Some(p) = self.precision
            && frac.len() > p
        {
            (int, frac) = split_point(&x.pos(Some(p)));
            trim_zeros(&mut frac);
        }
        if frac.len() < self.min_digits {
            (int, frac) = split_point(&x.pos(Some(self.min_digits)));
        }
        (int, frac)
    }

    fn scientific_parts<F: PrintFloat>(&self, x: F) -> (String, String, i32) {
        let (digits, exp) = if self.unique {
            let (d, e) = parse_sci(&x.sci(None));
            match self.precision {
                Some(p) if d.len() > p + 1 => parse_sci(&x.sci(Some(p))),
                _ => (d, e),
            }
        } else {
            let (mut d, e) = parse_sci(&x.sci(Some(self.precision.unwrap_or(0))));
            while d.len() < self.precision.unwrap_or(0) + 1 {
                d.push('0');
            }
            (d, e)
        };
        let mut frac = digits[1..].to_string();
        let mut exp = exp;
        let mut first = digits[..1].to_string();
        if self.unique && frac.len() < self.min_digits {
            let (d, e) = parse_sci(&x.sci(Some(self.min_digits)));
            first = d[..1].to_string();
            frac = d[1..].to_string();
            while frac.len() < self.min_digits {
                frac.push('0');
            }
            exp = e;
        }
        (first, frac, exp)
    }

    fn trimmed(&self, mut frac: String) -> (String, bool) {
        match self.trim {
            Trim::Keep => (frac, true),
            Trim::Dot => {
                trim_zeros(&mut frac);
                (frac, true)
            }
            Trim::Zero => {
                trim_zeros(&mut frac);
                if frac.is_empty() {
                    frac.push('0');
                }
                (frac, true)
            }
            Trim::Dash => {
                trim_zeros(&mut frac);
                let point = !frac.is_empty();
                (frac, point)
            }
        }
    }

    fn sign_of<F: PrintFloat>(&self, x: F) -> &'static str {
        if x.to_f64().is_sign_negative() {
            "-"
        } else if self.sign_plus {
            "+"
        } else {
            ""
        }
    }

    fn positional<F: PrintFloat>(&self, x: F) -> String {
        let (int, frac) = self.positional_parts(x);
        let (frac, point) = self.trimmed(frac);
        let left = format!("{}{int}", self.sign_of(x));
        let right = format!("{frac:<width$}", width = self.pad_right);
        format!(
            "{left:>width$}{}{right}",
            if point { "." } else { "" },
            width = self.pad_left
        )
    }

    fn scientific<F: PrintFloat>(&self, x: F) -> String {
        let (first, frac, exp) = self.scientific_parts(x);
        let (frac, point) = self.trimmed(frac);
        let left = format!("{}{first}", self.sign_of(x));
        let exponent = format!(
            "e{}{:0width$}",
            if exp < 0 { '-' } else { '+' },
            exp.unsigned_abs(),
            width = self.exp_digits
        );
        let right = format!(
            "{:<width$}",
            format!("{frac}{exponent}"),
            width = self.pad_right
        );
        format!(
            "{left:>width$}{}{right}",
            if point { "." } else { "" },
            width = self.pad_left
        )
    }
}

fn layout(digits: &str, exp: i32) -> (String, String) {
    if exp >= 0 {
        let n = usize::try_from(exp).unwrap_or(0) + 1;
        if digits.len() >= n {
            (digits[..n].to_string(), digits[n..].to_string())
        } else {
            (
                format!("{digits}{}", "0".repeat(n - digits.len())),
                String::new(),
            )
        }
    } else {
        (
            "0".to_string(),
            format!(
                "{}{digits}",
                "0".repeat(usize::try_from(-exp - 1).unwrap_or(0))
            ),
        )
    }
}

fn special<F: PrintFloat>(x: F, plus: bool) -> Option<String> {
    let v = x.to_f64();
    if v.is_nan() {
        Some("nan".into())
    } else if v.is_infinite() {
        Some(format!(
            "{}inf",
            if v < 0.0 {
                "-"
            } else if plus {
                "+"
            } else {
                ""
            }
        ))
    } else {
        None
    }
}

/// `numpy.format_float_positional(x, ...)`.
#[must_use]
pub fn format_float_positional<F: PrintFloat>(x: F, style: &FloatStyle) -> String {
    special(x, style.sign_plus).unwrap_or_else(|| style.positional(x))
}

/// `numpy.format_float_scientific(x, ...)`.
#[must_use]
pub fn format_float_scientific<F: PrintFloat>(x: F, style: &FloatStyle) -> String {
    special(x, style.sign_plus).unwrap_or_else(|| style.scientific(x))
}

/// `numpy.base_repr(number, base, padding)`: the digits of an integer in a base from 2 to 36.
///
/// # Errors
/// `ValueError` if the base is out of range.
pub fn base_repr(number: i64, base: u32, padding: usize) -> Result<String> {
    if !(2..=36).contains(&base) {
        return Err(NumError::value(
            "Bases greater than 36 not handled in base_repr.",
        ));
    }
    let digit = |d: u32| char::from_digit(d, base).map_or('?', |c| c.to_ascii_uppercase());
    let mut n = number.unsigned_abs();
    let mut out = Vec::new();
    while n > 0 {
        out.push(digit(u32::try_from(n % u64::from(base)).unwrap_or(0)));
        n /= u64::from(base);
    }
    out.extend(std::iter::repeat_n('0', padding));
    if out.is_empty() {
        out.push('0');
    }
    if number < 0 {
        out.push('-');
    }
    Ok(out.iter().rev().collect())
}

// ---------------------------------------------------------------------------------------------------------------------
// Element formats
// ---------------------------------------------------------------------------------------------------------------------

/// How NumPy's `FloatingFormat` writes the elements of one array.
struct FloatFormat {
    exp_format: bool,
    dragon: FloatStyle,
    nanstr: String,
    infstr: String,
    plus: bool,
}

impl FloatFormat {
    fn new<F: PrintFloat>(data: &[F], o: &PrintOptions, sign: Sign) -> Self {
        let fixed = o.floatmode == FloatMode::Fixed;
        let plus = sign == Sign::Plus;
        let precision = if o.floatmode == FloatMode::Unique {
            None
        } else {
            Some(o.precision)
        };
        let finite: Vec<F> = data
            .iter()
            .copied()
            .filter(|x| x.to_f64().is_finite())
            .collect();
        let mut format = Self {
            exp_format: false,
            dragon: FloatStyle {
                unique: !fixed,
                precision,
                trim: if fixed { Trim::Keep } else { Trim::Dot },
                sign_plus: plus,
                ..FloatStyle::default()
            },
            nanstr: o.nanstr.clone(),
            infstr: o.infstr.clone(),
            plus,
        };
        let abs: Vec<f64> = finite
            .iter()
            .map(|x| x.to_f64().abs())
            .filter(|v| *v != 0.0)
            .collect();
        if !abs.is_empty() {
            let max = abs.iter().copied().fold(f64::MIN, f64::max);
            let min = abs.iter().copied().fold(f64::MAX, f64::min);
            if max >= 1e8 || (!o.suppress && (min < 1e-4 || max / min > 1000.0)) {
                format.exp_format = true;
            }
        }
        if finite.is_empty() {
            format.dragon.pad_left = 0;
            format.dragon.pad_right = 0;
        } else if format.exp_format {
            let probe = FloatStyle {
                exp_digits: 2,
                ..FloatStyle {
                    unique: !fixed,
                    precision,
                    trim: if fixed { Trim::Keep } else { Trim::Dot },
                    sign_plus: plus,
                    ..FloatStyle::default()
                }
            };
            let strings: Vec<String> = finite.iter().map(|&x| probe.scientific(x)).collect();
            let mut exp_size = 0;
            let mut int_len = 0;
            let mut frac_len = 0;
            for s in &strings {
                let (mant, exp) = s.split_once('e').unwrap_or((s, ""));
                exp_size = exp_size.max(exp.len() - 1);
                let (int, frac) = split_point(mant);
                int_len = int_len.max(int.len());
                frac_len = frac_len.max(frac.len());
            }
            format.dragon = FloatStyle {
                unique: !fixed,
                precision: Some(frac_len),
                min_digits: frac_len,
                trim: Trim::Keep,
                sign_plus: plus,
                pad_left: int_len,
                pad_right: exp_size + 2 + frac_len,
                exp_digits: exp_size,
                ..FloatStyle::default()
            };
        } else {
            let strings: Vec<String> = finite
                .iter()
                .map(|&x| format.dragon.positional(x))
                .collect();
            let mut int_len = 0;
            let mut frac_len = 0;
            for s in &strings {
                let (int, frac) = split_point(s);
                int_len = int_len.max(int.len());
                frac_len = frac_len.max(frac.len());
            }
            format.dragon.pad_left = int_len;
            format.dragon.pad_right = frac_len;
            if matches!(o.floatmode, FloatMode::Fixed | FloatMode::MaxPrecEqual) {
                format.dragon.precision = Some(frac_len);
                format.dragon.min_digits = frac_len;
                format.dragon.trim = Trim::Keep;
            }
        }
        if sign == Sign::Space && !finite.iter().any(|x| x.to_f64().is_sign_negative()) {
            format.dragon.pad_left += 1;
        }
        if finite.len() != data.len() {
            let neginf = usize::from(
                sign != Sign::Minus || data.iter().any(|x| x.to_f64() == f64::NEG_INFINITY),
            );
            let offset = format.dragon.pad_right + 1;
            let need = o
                .nanstr
                .len()
                .saturating_sub(offset)
                .max((o.infstr.len() + neginf).saturating_sub(offset));
            format.dragon.pad_left = format.dragon.pad_left.max(need);
        }
        format
    }

    fn call<F: PrintFloat>(&self, x: F) -> String {
        let v = x.to_f64();
        if v.is_finite() {
            return if self.exp_format {
                self.dragon.scientific(x)
            } else {
                self.dragon.positional(x)
            };
        }
        let text = if v.is_nan() {
            format!("{}{}", if self.plus { "+" } else { "" }, self.nanstr)
        } else {
            format!(
                "{}{}",
                if v < 0.0 {
                    "-"
                } else if self.plus {
                    "+"
                } else {
                    ""
                },
                self.infstr
            )
        };
        let width = self.dragon.pad_left + self.dragon.pad_right + 1;
        format!("{text:>width$}")
    }
}

/// A boxed element formatter.
pub type ElementFormat<T> = Box<dyn Fn(T) -> String>;

/// An element type that [`array2string`] can print.
pub trait PrintElem: Copy + HasDType {
    /// The formatter for an array whose shown elements are `shown`; `zero_d` for a 0-d array.
    fn format_function(shown: &[Self], zero_d: bool, options: &PrintOptions)
    -> ElementFormat<Self>;
    /// `str()` of the scalar (the text of `str(array)` for a 0-d array).
    fn scalar_str(self) -> String;
}

macro_rules! print_int {
    ($($t:ty),*) => {$(impl PrintElem for $t {
        fn format_function(shown: &[Self], _zero_d: bool, options: &PrintOptions) -> ElementFormat<Self> {
            let width = shown
                .iter()
                .max()
                .into_iter()
                .chain(shown.iter().min())
                .map(|v| v.to_string().len())
                .max()
                .unwrap_or(0);
            let sign = options.sign;
            Box::new(move |x| {
                let body = x.to_string();
                let body = match sign {
                    Sign::Plus if !body.starts_with('-') => format!("+{body}"),
                    Sign::Space if !body.starts_with('-') => format!(" {body}"),
                    _ => body,
                };
                format!("{body:>width$}")
            })
        }
        fn scalar_str(self) -> String { self.to_string() }
    })*};
}
print_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl PrintElem for bool {
    fn format_function(
        _shown: &[Self],
        zero_d: bool,
        _options: &PrintOptions,
    ) -> ElementFormat<Self> {
        Box::new(move |x| {
            if x {
                if zero_d { "True" } else { " True" }
            } else {
                "False"
            }
            .to_string()
        })
    }
    fn scalar_str(self) -> String {
        if self { "True" } else { "False" }.into()
    }
}

/// `str()` of a float scalar as NumPy writes it: positional from `1e-4` to below `1e16`, else scientific.
fn float_scalar_str<F: PrintFloat>(x: F) -> String {
    if let Some(s) = special(x, false) {
        return s;
    }
    let sign = if x.to_f64().is_sign_negative() {
        "-"
    } else {
        ""
    };
    let (digits, exp) = parse_sci(&x.sci(None));
    if (-5 < exp && exp < 16) || x.to_f64() == 0.0 {
        let (int, mut frac) = layout(&digits, exp);
        if frac.is_empty() {
            frac.push('0');
        }
        format!("{sign}{int}.{frac}")
    } else {
        let mantissa = if digits.len() > 1 {
            format!("{}.{}", &digits[..1], &digits[1..])
        } else {
            digits
        };
        format!(
            "{sign}{mantissa}e{}{:02}",
            if exp < 0 { '-' } else { '+' },
            exp.unsigned_abs()
        )
    }
}

macro_rules! print_float_elem {
    ($($t:ty),*) => {$(impl PrintElem for $t {
        fn format_function(shown: &[Self], _zero_d: bool, options: &PrintOptions) -> ElementFormat<Self> {
            let format = FloatFormat::new(shown, options, options.sign);
            Box::new(move |x| format.call(x))
        }
        fn scalar_str(self) -> String { float_scalar_str(self) }
    })*};
}
print_float_elem!(f32, f64);

impl<F: PrintFloat + num_core::Float> PrintElem for Complex<F>
where
    Complex<F>: HasDType,
{
    fn format_function(
        shown: &[Self],
        _zero_d: bool,
        options: &PrintOptions,
    ) -> ElementFormat<Self> {
        let re: Vec<F> = shown.iter().map(|z| z.re).collect();
        let im: Vec<F> = shown.iter().map(|z| z.im).collect();
        let real = FloatFormat::new(&re, options, options.sign);
        let imag = FloatFormat::new(&im, options, Sign::Plus);
        Box::new(move |z| {
            let r = real.call(z.re);
            let mut i = imag.call(z.im);
            let at = i.trim_end().len();
            i.insert(at, 'j');
            r + &i
        })
    }
    fn scalar_str(self) -> String {
        let part = |x: F| {
            let s = float_scalar_str(x);
            s.strip_suffix(".0").map_or(s.clone(), str::to_string)
        };
        let im = part(self.im);
        let sign = if im.starts_with('-') { "" } else { "+" };
        if self.re.to_f64() == 0.0 && !self.re.to_f64().is_sign_negative() {
            return format!("{im}j");
        }
        format!("({}{sign}{im}j)", part(self.re))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Layout of the nested brackets
// ---------------------------------------------------------------------------------------------------------------------

struct Layout<'a, T> {
    values: &'a [T],
    shape: &'a [usize],
    strides: Vec<usize>,
    format: &'a dyn Fn(T) -> String,
    separator: &'a str,
    edgeitems: usize,
    summary: bool,
    line_width: isize,
}

fn extend_line(s: &mut String, line: &mut String, word: &str, width: isize, prefix: &str) {
    let mut wrap = (line.len() + word.len()) as isize > width;
    if line.len() <= prefix.len() {
        wrap = false;
    }
    if wrap {
        s.push_str(line.trim_end());
        s.push('\n');
        *line = prefix.to_string();
    }
    line.push_str(word);
}

impl<T: Copy> Layout<'_, T> {
    fn recurse(&self, axis: usize, offset: usize, hanging: &str, width: isize) -> String {
        let axes_left = self.shape.len() - axis;
        if axes_left == 0 {
            return (self.format)(self.values[offset]);
        }
        let next_hanging = format!("{hanging} ");
        let next_width = width - 1;
        let len = self.shape[axis];
        let show_summary = self.summary && 2 * self.edgeitems < len;
        let (leading, trailing) = if show_summary {
            (self.edgeitems, self.edgeitems)
        } else {
            (0, len)
        };
        let at = |i: usize| offset + i * self.strides[axis];
        let mut s = String::new();
        if axes_left == 1 {
            let elem_width = width - self.separator.trim_end().len().max(1) as isize;
            let mut line = hanging.to_string();
            for i in 0..leading {
                let word = self.recurse(axis + 1, at(i), &next_hanging, next_width);
                extend_line(&mut s, &mut line, &word, elem_width, hanging);
                line.push_str(self.separator);
            }
            if show_summary {
                extend_line(&mut s, &mut line, "...", elem_width, hanging);
                line.push_str(self.separator);
            }
            for i in (len - trailing)..len.saturating_sub(1) {
                let word = self.recurse(axis + 1, at(i), &next_hanging, next_width);
                extend_line(&mut s, &mut line, &word, elem_width, hanging);
                line.push_str(self.separator);
            }
            let word = self.recurse(axis + 1, at(len - 1), &next_hanging, next_width);
            extend_line(&mut s, &mut line, &word, elem_width, hanging);
            s.push_str(&line);
        } else {
            let line_sep = format!(
                "{}{}",
                self.separator.trim_end(),
                "\n".repeat(axes_left - 1)
            );
            for i in 0..leading {
                let nested = self.recurse(axis + 1, at(i), &next_hanging, next_width);
                s.push_str(&format!("{hanging}{nested}{line_sep}"));
            }
            if show_summary {
                s.push_str(&format!("{hanging}...{line_sep}"));
            }
            for i in (len - trailing)..len.saturating_sub(1) {
                let nested = self.recurse(axis + 1, at(i), &next_hanging, next_width);
                s.push_str(&format!("{hanging}{nested}{line_sep}"));
            }
            let nested = self.recurse(axis + 1, at(len - 1), &next_hanging, next_width);
            s.push_str(&format!("{hanging}{nested}"));
        }
        format!("[{}]", &s[hanging.len()..])
    }
}

/// The elements `array2string` looks at to make the formats (all, or the edges of a summarised array).
fn shown_elements<T: Copy>(
    values: &[T],
    shape: &[usize],
    strides: &[usize],
    edge: usize,
    summary: bool,
) -> Vec<T> {
    // The index lists of the axes: all, or the edges of a summarised long axis.
    let axes: Vec<Vec<usize>> = shape
        .iter()
        .map(|&len| {
            if summary && len > 2 * edge {
                (0..edge).chain(len - edge..len).collect()
            } else {
                (0..len).collect()
            }
        })
        .collect();
    let mut offsets = vec![0_usize];
    for (axis, indices) in axes.iter().enumerate() {
        offsets = offsets
            .iter()
            .flat_map(|base| indices.iter().map(move |i| base + i * strides[axis]))
            .collect();
    }
    offsets.into_iter().map(|o| values[o]).collect()
}

/// `numpy.array2string(a, ..., separator, prefix, suffix)` with the options in `options` (the current ones when `None`).
#[must_use]
pub fn array2string<T: PrintElem>(
    a: &NdArray<T>,
    options: Option<&PrintOptions>,
    separator: &str,
    prefix: &str,
    suffix: &str,
) -> String {
    let current = get_printoptions();
    let o = options.unwrap_or(&current);
    if a.size() == 0 {
        return "[]".into();
    }
    let values = a.to_vec();
    let shape = a.shape().to_vec();
    let mut strides = vec![1_usize; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * shape[k + 1];
    }
    let summary = a.size() > o.threshold;
    let shown = shown_elements(&values, &shape, &strides, o.edgeitems, summary);
    let format = T::format_function(&shown, shape.is_empty(), o);
    let layout = Layout {
        values: &values,
        shape: &shape,
        strides,
        format: &*format,
        separator,
        edgeitems: o.edgeitems,
        summary,
        line_width: o.linewidth as isize - suffix.len() as isize,
    };
    let hanging = format!(" {}", " ".repeat(prefix.len()));
    layout.recurse(0, 0, &hanging, layout.line_width)
}

/// `numpy.array_str(a)`.
#[must_use]
pub fn array_str<T: PrintElem>(a: &NdArray<T>) -> String {
    if a.ndim() == 0 {
        return a.to_vec()[0].scalar_str();
    }
    array2string(a, None, " ", "", "")
}

/// `numpy.array_repr(a)`.
#[must_use]
pub fn array_repr<T: PrintElem>(a: &NdArray<T>) -> String {
    let options = get_printoptions();
    let prefix = "array(";
    let body = array2string(a, Some(&options), ", ", prefix, ")");
    let name = T::dtype().name();
    let implied = matches!(name, "int64" | "float64" | "complex128" | "bool");
    let shape_text = || match a.shape() {
        [one] => format!("({one},)"),
        many => format!(
            "({})",
            many.iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut extras = Vec::new();
    if (a.size() == 0 && a.shape() != [0]) || a.size() > options.threshold {
        extras.push(format!("shape={}", shape_text()));
    }
    if !implied || a.size() == 0 {
        extras.push(format!("dtype={name}"));
    }
    if extras.is_empty() {
        return format!("{prefix}{body})");
    }
    let text = format!("{prefix}{body},");
    let extra = format!("{})", extras.join(", "));
    let last_line = text.len() - text.rfind('\n').map_or(0, |i| i + 1);
    let spacer = if last_line + extra.len() + 1 > options.linewidth {
        format!("\n{}", " ".repeat(prefix.len()))
    } else {
        " ".into()
    };
    format!("{text}{spacer}{extra}")
}

impl<T: PrintElem> NdArray<T> {
    /// `repr(a)`.
    #[must_use]
    pub fn repr(&self) -> String {
        array_repr(self)
    }

    /// `str(a)`.
    #[must_use]
    pub fn to_str(&self) -> String {
        array_str(self)
    }
}
