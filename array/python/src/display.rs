//! `repr` and `str` of a list: `[1, 2.5, 'a', True, [3]]`.

use std::fmt::{self, Write as _};

use crate::array::PythonArray;

/// What Python's `repr` gives for a value. A list prints the `repr` of its elements.
pub trait PyRepr {
    /// The text `repr(value)` gives in Python.
    fn py_repr(&self) -> String;
}

macro_rules! impl_repr_display {
    ($($t:ty),*) => {$(
        impl PyRepr for $t {
            fn py_repr(&self) -> String {
                self.to_string()
            }
        }
    )*};
}

impl_repr_display!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);

impl PyRepr for bool {
    fn py_repr(&self) -> String {
        if *self { "True" } else { "False" }.to_string()
    }
}

/// A float as Python prints it: the shortest text that reads back as the same number, `.0` on whole numbers, an exponent
/// (`1e+16`, `1.5e-07`) below `1e-4` and from `1e16`.
fn float_repr(special: Option<&str>, scientific: &str) -> String {
    if let Some(s) = special {
        return s.to_string();
    }
    // `scientific` is Rust's shortest form: `-1.2345e-5`
    let (mantissa, exp) = scientific.split_once('e').unwrap_or((scientific, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let (sign, mantissa) = mantissa
        .strip_prefix('-')
        .map_or(("", mantissa), |m| ("-", m));
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    let point = exp + 1; // where the decimal point sits, counted from the first digit
    let body = if -4 < point && point <= 16 {
        let n = digits.len();
        match usize::try_from(point) {
            Ok(p) if p >= n => format!("{digits}{}.0", "0".repeat(p - n)),
            Ok(p) if p > 0 => format!("{}.{}", &digits[..p], &digits[p..]),
            _ => format!(
                "0.{}{digits}",
                "0".repeat(usize::try_from(-point).unwrap_or(0))
            ),
        }
    } else {
        let rest = if digits.len() > 1 {
            format!(".{}", &digits[1..])
        } else {
            String::new()
        };
        let e = point - 1;
        format!(
            "{}{rest}e{}{:02}",
            &digits[..1],
            if e < 0 { '-' } else { '+' },
            e.abs()
        )
    };
    format!("{sign}{body}")
}

/// Rust and Python both print the shortest digits that read back as the same number, but when two such digit strings are
/// equally close (the exact value lies halfway between them) Python takes the even one and Rust the larger. Corrects
/// `shortest` (Rust's `{:e}`) to Python's choice, if that also reads back as `value`.
fn python_tie(exact: f64, shortest: &str, reads_back: impl Fn(&str) -> bool) -> String {
    let (mantissa, exp) = shortest.split_once('e').unwrap_or((shortest, "0"));
    let negative = mantissa.starts_with('-');
    let digits: String = mantissa.chars().filter(char::is_ascii_digit).collect();
    let n = digits.len();
    let wide = format!("{exact:.60e}");
    let (wide_mantissa, wide_exp) = wide.split_once('e').unwrap_or((&wide, "0"));
    let wide_digits: String = wide_mantissa.chars().filter(char::is_ascii_digit).collect();
    if wide_exp.parse::<i32>().ok() != exp.parse::<i32>().ok() || wide_digits.len() <= n {
        return shortest.to_string();
    }
    let tail = &wide_digits[n..];
    let tie = tail.starts_with('5') && tail[1..].bytes().all(|b| b == b'0');
    if !tie {
        return shortest.to_string();
    }
    let down = &wide_digits[..n];
    let up = (down.parse::<u128>().unwrap_or(0) + 1).to_string();
    let chosen = if down.as_bytes()[n - 1].is_multiple_of(2) {
        down.to_string()
    } else {
        up
    };
    if chosen.len() != n || chosen == digits {
        return shortest.to_string();
    }
    let rebuilt = format!(
        "{}{}{}e{exp}",
        if negative { "-" } else { "" },
        &chosen[..1],
        if n > 1 {
            format!(".{}", &chosen[1..])
        } else {
            String::new()
        }
    );
    if reads_back(&rebuilt) {
        rebuilt
    } else {
        shortest.to_string()
    }
}

macro_rules! impl_repr_float {
    ($($t:ty),*) => {$(
        impl PyRepr for $t {
            fn py_repr(&self) -> String {
                let special = if self.is_nan() {
                    Some("nan")
                } else if self.is_infinite() {
                    Some(if *self < 0.0 { "-inf" } else { "inf" })
                } else if *self == 0.0 {
                    Some(if self.is_sign_negative() { "-0.0" } else { "0.0" })
                } else {
                    None
                };
                let shortest = format!("{self:e}");
                let text = if special.is_none() {
                    python_tie(f64::from(*self), &shortest, |t| t.parse::<$t>().is_ok_and(|p| p.to_bits() == self.to_bits()))
                } else {
                    shortest
                };
                float_repr(special, &text)
            }
        }
    )*};
}

impl_repr_float!(f32, f64);

/// Whether Python's `str.isprintable()` is true of the character (a space is printable).
fn is_printable(c: char) -> bool {
    let cp = c as u32;
    if cp == 0x20 {
        return true;
    }
    super::printable::NOT_PRINTABLE
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_err()
}

/// A string as Python prints it: single quotes, unless it holds a `'` and no `"`.
fn str_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if !is_printable(c) => {
                let cp = c as u32;
                let _ = if cp < 0x100 {
                    write!(out, "\\x{cp:02x}")
                } else if cp < 0x1_0000 {
                    write!(out, "\\u{cp:04x}")
                } else {
                    write!(out, "\\U{cp:08x}")
                };
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

impl PyRepr for str {
    fn py_repr(&self) -> String {
        str_repr(self)
    }
}

impl PyRepr for String {
    fn py_repr(&self) -> String {
        str_repr(self)
    }
}

impl PyRepr for char {
    fn py_repr(&self) -> String {
        str_repr(&self.to_string())
    }
}

impl<T: PyRepr + ?Sized> PyRepr for &T {
    fn py_repr(&self) -> String {
        (**self).py_repr()
    }
}

/// `None` for `None`, the value's `repr` otherwise.
impl<T: PyRepr> PyRepr for Option<T> {
    fn py_repr(&self) -> String {
        self.as_ref()
            .map_or_else(|| "None".to_string(), PyRepr::py_repr)
    }
}

impl PyRepr for () {
    fn py_repr(&self) -> String {
        "None".to_string()
    }
}

impl<A: PyRepr> PyRepr for (A,) {
    fn py_repr(&self) -> String {
        format!("({},)", self.0.py_repr())
    }
}

impl<A: PyRepr, B: PyRepr> PyRepr for (A, B) {
    fn py_repr(&self) -> String {
        format!("({}, {})", self.0.py_repr(), self.1.py_repr())
    }
}

impl<A: PyRepr, B: PyRepr, C: PyRepr> PyRepr for (A, B, C) {
    fn py_repr(&self) -> String {
        format!(
            "({}, {}, {})",
            self.0.py_repr(),
            self.1.py_repr(),
            self.2.py_repr()
        )
    }
}

impl<T: PyRepr> PyRepr for PythonArray<T> {
    fn py_repr(&self) -> String {
        let items: Vec<String> = self.iter().map(PyRepr::py_repr).collect();
        format!("[{}]", items.join(", "))
    }
}

impl<T: PyRepr> PythonArray<T> {
    /// `repr(a)`.
    #[must_use]
    pub fn repr(&self) -> String {
        self.py_repr()
    }
}

impl<T: PyRepr> fmt::Display for PythonArray<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.py_repr())
    }
}
