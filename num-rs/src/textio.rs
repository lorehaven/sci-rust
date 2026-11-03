//! `savetxt`, with the C-style `%` formats NumPy takes for `fmt`.

use std::fs;
use std::path::Path;

use crate::error::{ErrorKind, NumError, Result};
use crate::ndarray::NdArray;

/// A value a `%` format can print: an integer or a float.
#[derive(Clone, Copy, Debug)]
pub enum FormatArg {
    /// An integer.
    Int(i128),
    /// A float.
    Float(f64),
}

/// An element type `savetxt` can write.
pub trait TextElem: Copy {
    /// The value handed to the format.
    fn format_arg(self) -> FormatArg;
}

macro_rules! text_int {
    ($($t:ty),*) => {$(impl TextElem for $t { fn format_arg(self) -> FormatArg { FormatArg::Int(i128::from(self)) } })*};
}
text_int!(i8, i16, i32, i64, u8, u16, u32, u64);

impl TextElem for isize {
    fn format_arg(self) -> FormatArg {
        FormatArg::Int(self as i128)
    }
}
impl TextElem for usize {
    fn format_arg(self) -> FormatArg {
        FormatArg::Int(self as i128)
    }
}
impl TextElem for bool {
    fn format_arg(self) -> FormatArg {
        FormatArg::Int(i128::from(self))
    }
}
impl TextElem for f32 {
    fn format_arg(self) -> FormatArg {
        FormatArg::Float(f64::from(self))
    }
}
impl TextElem for f64 {
    fn format_arg(self) -> FormatArg {
        FormatArg::Float(self)
    }
}

#[derive(Default)]
struct Spec {
    left: bool,
    plus: bool,
    space: bool,
    zero: bool,
    alt: bool,
    width: usize,
    precision: Option<usize>,
}

fn c_exponent(text: &str, upper: bool) -> String {
    let (mantissa, exp) = text.split_once('e').unwrap_or((text, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let e = if upper { 'E' } else { 'e' };
    format!(
        "{mantissa}{e}{}{:02}",
        if exp < 0 { '-' } else { '+' },
        exp.abs()
    )
}

fn trim_g(text: &str) -> String {
    let (mantissa, rest) = text
        .find(['e', 'E'])
        .map_or((text, ""), |i| (&text[..i], &text[i..]));
    if mantissa.contains('.') {
        format!(
            "{}{rest}",
            mantissa.trim_end_matches('0').trim_end_matches('.')
        )
    } else {
        text.to_string()
    }
}

fn float_body(x: f64, conv: char, spec: &Spec) -> String {
    let x = x.abs();
    let upper = conv.is_ascii_uppercase();
    if x.is_nan() {
        return if upper { "NAN" } else { "nan" }.into();
    }
    if x.is_infinite() {
        return if upper { "INF" } else { "inf" }.into();
    }
    let p = spec.precision.unwrap_or(6);
    match conv.to_ascii_lowercase() {
        'f' => {
            let s = format!("{x:.p$}");
            if spec.alt && p == 0 {
                format!("{s}.")
            } else {
                s
            }
        }
        'e' => c_exponent(&format!("{x:.p$e}"), upper),
        _ => {
            let p = if p == 0 { 1 } else { p };
            let exp: i32 = format!("{x:.*e}", p - 1)
                .split_once('e')
                .map_or(0, |(_, e)| e.parse().unwrap_or(0));
            let s = if x == 0.0 {
                format!("{:.*}", p - 1, 0.0)
            } else if exp >= -4 && exp < i32::try_from(p).unwrap_or(i32::MAX) {
                format!(
                    "{x:.*}",
                    usize::try_from(i32::try_from(p).unwrap_or(0) - 1 - exp).unwrap_or(0)
                )
            } else {
                c_exponent(&format!("{x:.*e}", p - 1), upper)
            };
            if spec.alt { s } else { trim_g(&s) }
        }
    }
}

fn pad(sign: &str, body: String, spec: &Spec, zero_ok: bool) -> String {
    let len = sign.len() + body.len();
    if len >= spec.width {
        return format!("{sign}{body}");
    }
    let fill = spec.width - len;
    if spec.left {
        format!("{sign}{body}{}", " ".repeat(fill))
    } else if spec.zero && zero_ok {
        format!("{sign}{}{body}", "0".repeat(fill))
    } else {
        format!("{}{sign}{body}", " ".repeat(fill))
    }
}

fn convert(arg: FormatArg, conv: char, spec: &Spec) -> Result<String> {
    let sign_of = |negative: bool| {
        if negative {
            "-"
        } else if spec.plus {
            "+"
        } else if spec.space {
            " "
        } else {
            ""
        }
    };
    match conv {
        'd' | 'i' | 'u' | 'x' | 'X' | 'o' => {
            let n = match arg {
                FormatArg::Int(n) => n,
                FormatArg::Float(f) if f.is_finite() => f.trunc() as i128,
                FormatArg::Float(_) => {
                    return Err(NumError::value("cannot convert float NaN to integer"));
                }
            };
            let magnitude = n.unsigned_abs();
            let mut body = match conv {
                'x' => format!("{magnitude:x}"),
                'X' => format!("{magnitude:X}"),
                'o' => format!("{magnitude:o}"),
                _ => magnitude.to_string(),
            };
            if let Some(p) = spec.precision {
                body = format!("{body:0>p$}");
            }
            let prefix = match (spec.alt, conv) {
                (true, 'x') => "0x",
                (true, 'X') => "0X",
                (true, 'o') => "0",
                _ => "",
            };
            let sign = format!("{}{prefix}", sign_of(n < 0));
            Ok(pad(&sign, body, spec, spec.precision.is_none()))
        }
        'e' | 'E' | 'f' | 'F' | 'g' | 'G' => {
            let x = match arg {
                FormatArg::Int(n) => n as f64,
                FormatArg::Float(f) => f,
            };
            let body = float_body(x, conv, spec);
            Ok(pad(
                sign_of(x.is_sign_negative() && !x.is_nan()),
                body,
                spec,
                x.is_finite(),
            ))
        }
        's' | 'r' => {
            let text = match arg {
                FormatArg::Int(n) => n.to_string(),
                FormatArg::Float(f) => format!("{f:?}"),
            };
            let text = spec
                .precision
                .map_or(text.clone(), |p| text.chars().take(p).collect());
            Ok(pad("", text, spec, false))
        }
        c => Err(NumError::value(format!(
            "unsupported format character '{c}'"
        ))),
    }
}

/// `fmt % args` for the C-style formats `%d %i %u %x %X %o %e %E %f %F %g %G %s` with flags, width and precision.
///
/// # Errors
/// `ValueError` for a format character that is not supported or too few arguments; `TypeError`-like mistakes are
/// reported as `ValueError` too.
pub fn printf(fmt: &str, args: &[FormatArg]) -> Result<String> {
    let mut out = String::new();
    let mut chars = fmt.chars().peekable();
    let mut next = args.iter();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let mut spec = Spec::default();
        while let Some(&f) = chars.peek() {
            match f {
                '-' => spec.left = true,
                '+' => spec.plus = true,
                ' ' => spec.space = true,
                '0' => spec.zero = true,
                '#' => spec.alt = true,
                _ => break,
            }
            chars.next();
        }
        let mut width = String::new();
        while let Some(d) = chars.next_if(char::is_ascii_digit) {
            width.push(d);
        }
        spec.width = width.parse().unwrap_or(0);
        if chars.next_if_eq(&'.').is_some() {
            let mut p = String::new();
            while let Some(d) = chars.next_if(char::is_ascii_digit) {
                p.push(d);
            }
            spec.precision = Some(p.parse().unwrap_or(0));
        }
        let conv = chars
            .next()
            .ok_or_else(|| NumError::value("incomplete format"))?;
        if conv == '%' {
            out.push('%');
            continue;
        }
        let arg = next
            .next()
            .ok_or_else(|| NumError::value("not enough arguments for format string"))?;
        out.push_str(&convert(*arg, conv, &spec)?);
    }
    Ok(out)
}

/// The options of [`savetxt`] (the defaults are NumPy's).
#[derive(Clone, Debug)]
pub struct SaveTxt {
    /// `fmt`: one format for every column, or one per column.
    pub fmt: Vec<String>,
    /// Between columns.
    pub delimiter: String,
    /// After each row.
    pub newline: String,
    /// Text before the data.
    pub header: String,
    /// Text after the data.
    pub footer: String,
    /// Put before header and footer lines.
    pub comments: String,
}

impl Default for SaveTxt {
    fn default() -> Self {
        Self {
            fmt: vec!["%.18e".into()],
            delimiter: " ".into(),
            newline: "\n".into(),
            header: String::new(),
            footer: String::new(),
            comments: "# ".into(),
        }
    }
}

/// `numpy.savetxt(...)` as text: a one- or two-dimensional array, one row per line.
///
/// # Errors
/// `ValueError` for more than two dimensions, a wrong number of formats or a format that cannot print the value.
pub fn savetxt_string<T: TextElem>(a: &NdArray<T>, options: &SaveTxt) -> Result<String> {
    let (rows, cols) = match a.shape() {
        [n] => (*n, 1),
        [r, c] => (*r, *c),
        _ => {
            return Err(NumError::value(format!(
                "Expected 1D or 2D array, got {}D array instead",
                a.ndim()
            )));
        }
    };
    let formats: Vec<String> = match options.fmt.len() {
        1 if cols > 0 => {
            let one = &options.fmt[0];
            if one.matches('%').count() == cols && cols > 1 && one.contains(&options.delimiter) {
                vec![one.clone()]
            } else {
                vec![one.clone(); cols]
            }
        }
        n if n == cols => options.fmt.clone(),
        _ => {
            return Err(NumError::value(format!(
                "fmt has wrong number of % formats: {}",
                options.fmt.join(", ")
            )));
        }
    };
    let line = if formats.len() == 1 && cols > 1 {
        formats[0].clone()
    } else {
        formats.join(&options.delimiter)
    };
    let values = a.to_vec();
    let comment_lines = |text: &str| -> String {
        let joined = text.replace('\n', &format!("\n{}", options.comments));
        format!("{}{joined}{}", options.comments, options.newline)
    };
    let mut out = String::new();
    if !options.header.is_empty() {
        out.push_str(&comment_lines(&options.header));
    }
    for r in 0..rows {
        let args: Vec<FormatArg> = (0..cols)
            .map(|c| values[r * cols + c].format_arg())
            .collect();
        out.push_str(&printf(&line, &args)?);
        out.push_str(&options.newline);
    }
    if !options.footer.is_empty() {
        out.push_str(&comment_lines(&options.footer));
    }
    Ok(out)
}

/// `numpy.savetxt(fname, X, ...)`.
///
/// # Errors
/// `OSError` if the file cannot be written, `ValueError` as for [`savetxt_string`].
pub fn savetxt<T: TextElem>(
    file: impl AsRef<Path>,
    a: &NdArray<T>,
    options: &SaveTxt,
) -> Result<()> {
    let text = savetxt_string(a, options)?;
    fs::write(file, text).map_err(|e| NumError::new(ErrorKind::Os, e.to_string()))
}

/// An element type `genfromtxt` can read: the value that stands in for a missing field.
pub trait GenFromTxtElem: std::str::FromStr + Clone {
    /// The default filling value (`nan` for floats, `-1` for integers, `true` for booleans).
    fn default_fill() -> Self;
}

macro_rules! fill_float {
    ($($t:ty),*) => {$(impl GenFromTxtElem for $t { fn default_fill() -> Self { <$t>::NAN } })*};
}
fill_float!(f32, f64);
macro_rules! fill_int {
    ($($t:ty),*) => {$(impl GenFromTxtElem for $t { fn default_fill() -> Self { (0 as $t).wrapping_sub(1) } })*};
}
fill_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);
impl GenFromTxtElem for bool {
    fn default_fill() -> Self {
        true
    }
}

/// The options of [`genfromtxt_str`] (the defaults are NumPy's).
#[derive(Clone, Debug)]
pub struct GenFromTxt<T> {
    /// The field separator; `None` is any white space.
    pub delimiter: Option<char>,
    /// The text that starts a comment.
    pub comments: String,
    /// Lines to skip first.
    pub skip_header: usize,
    /// Lines to skip at the end.
    pub skip_footer: usize,
    /// The columns to read.
    pub usecols: Option<Vec<usize>>,
    /// Fields that mean "missing" (empty fields always do).
    pub missing_values: Vec<String>,
    /// What replaces a missing field (the type's default if `None`).
    pub filling_values: Option<T>,
    /// At most this many data rows.
    pub max_rows: Option<usize>,
    /// Each column is one array (transposed).
    pub unpack: bool,
    /// At least this many dimensions.
    pub ndmin: usize,
}

impl<T> Default for GenFromTxt<T> {
    fn default() -> Self {
        Self {
            delimiter: None,
            comments: "#".into(),
            skip_header: 0,
            skip_footer: 0,
            usecols: None,
            missing_values: Vec::new(),
            filling_values: None,
            max_rows: None,
            unpack: false,
            ndmin: 0,
        }
    }
}

/// `numpy.genfromtxt(text, ...)` for numbers: like `loadtxt`, but missing fields are filled in.
///
/// # Errors
/// `ValueError` for rows with different numbers of columns (a field that does not parse counts as missing);
/// `IndexError` for a column that is not there.
pub fn genfromtxt_str<T: GenFromTxtElem>(text: &str, o: &GenFromTxt<T>) -> Result<NdArray<T>> {
    let lines: Vec<&str> = text.lines().skip(o.skip_header).collect();
    let lines = &lines[..lines.len().saturating_sub(o.skip_footer)];
    let fill = o.filling_values.clone().unwrap_or_else(T::default_fill);
    let mut rows: Vec<Vec<T>> = Vec::new();
    for line in lines {
        let line = if o.comments.is_empty() {
            line
        } else {
            line.split(o.comments.as_str()).next().unwrap_or("")
        };
        if line.trim().is_empty() {
            continue;
        }
        if o.max_rows.is_some_and(|m| rows.len() >= m) {
            break;
        }
        let fields: Vec<&str> = match o.delimiter {
            None => line.split_whitespace().collect(),
            Some(d) => line.split(d).map(str::trim).collect(),
        };
        let chosen: Vec<&str> = match &o.usecols {
            None => fields,
            Some(cols) => cols
                .iter()
                .map(|&c| {
                    fields
                        .get(c)
                        .copied()
                        .ok_or_else(|| NumError::index(format!("invalid column index {c}")))
                })
                .collect::<Result<_>>()?,
        };
        let row = chosen
            .iter()
            .map(|f| {
                if f.is_empty() || o.missing_values.iter().any(|m| m == f) {
                    return Ok(fill.clone());
                }
                Ok(f.parse::<T>().unwrap_or_else(|_| fill.clone()))
            })
            .collect::<Result<Vec<T>>>()?;
        if let Some(first) = rows.first()
            && first.len() != row.len()
        {
            return Err(NumError::value(format!(
                "Some errors were detected !\n    Line #{} (got {} columns instead of {})",
                rows.len() + 1,
                row.len(),
                first.len()
            )));
        }
        rows.push(row);
    }
    let (r, c) = (rows.len(), rows.first().map_or(0, Vec::len));
    let table = NdArray::from_vec(rows.into_iter().flatten().collect(), &[r, c])?;
    let table = if o.unpack { table.t().copy() } else { table };
    if o.ndmin >= 2 {
        return Ok(table);
    }
    let kept: Vec<isize> = table
        .shape()
        .iter()
        .filter(|&&n| n != 1)
        .map(|&n| isize::try_from(n).unwrap_or(0))
        .collect();
    let squeezed = if r == 0 {
        table.reshape(&[0])?
    } else {
        table.reshape(&kept)?
    };
    if o.ndmin == 1 && squeezed.ndim() == 0 {
        squeezed.reshape(&[1])
    } else {
        Ok(squeezed)
    }
}

/// `numpy.genfromtxt(fname, ...)`.
///
/// # Errors
/// `OSError` if the file cannot be read; otherwise the errors of [`genfromtxt_str`].
pub fn genfromtxt<T: GenFromTxtElem>(
    file: impl AsRef<Path>,
    o: &GenFromTxt<T>,
) -> Result<NdArray<T>> {
    let text = fs::read_to_string(file).map_err(|e| NumError::new(ErrorKind::Os, e.to_string()))?;
    genfromtxt_str(&text, o)
}
