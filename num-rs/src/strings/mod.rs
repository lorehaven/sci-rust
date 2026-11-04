//! `numpy.strings`: vectorised string operations on arrays of strings (`NdArray<String>`).
//!
//! The semantics are Python's `str` methods, applied to every element: positions count characters (code points), case
//! mapping is Unicode's full mapping, and the character tests (`isalpha`, `isdigit`, ...) use Python's definitions
//! (tables made with Python's `unicodedata`).
//!
//! NumPy takes arrays for all the arguments, broadcast against each other; the string and integer arguments that matter
//! most take arrays here too (anything that is [`AsStrs`] or [`AsInts`]: a `&str`, a `&NdArray<String>`, an `i64`, ...).

mod tables;

mod packed;

pub use packed::StringArray;

use crate::error::{ErrorKind, NumError, Result};
use crate::ndarray::NdArray;

// ---- arguments -------------------------------------------------------------------------------------------------------

/// A string argument: a string (one value) or an array of them (broadcast).
pub trait AsStrs {
    /// The argument as an array.
    fn as_strs(&self) -> NdArray<String>;
}

impl AsStrs for &str {
    fn as_strs(&self) -> NdArray<String> {
        NdArray::from_values(vec![(*self).to_string()])
    }
}

impl AsStrs for String {
    fn as_strs(&self) -> NdArray<String> {
        NdArray::from_values(vec![self.clone()])
    }
}

impl AsStrs for &String {
    fn as_strs(&self) -> NdArray<String> {
        NdArray::from_values(vec![(*self).clone()])
    }
}

impl AsStrs for &NdArray<String> {
    fn as_strs(&self) -> NdArray<String> {
        self.view()
    }
}

impl AsStrs for NdArray<String> {
    fn as_strs(&self) -> NdArray<String> {
        self.view()
    }
}

/// An integer argument: an integer (one value) or an array of them (broadcast).
pub trait AsInts {
    /// The argument as an array.
    fn as_ints(&self) -> NdArray<i64>;
}

impl AsInts for i64 {
    fn as_ints(&self) -> NdArray<i64> {
        NdArray::from_values(vec![*self])
    }
}

impl AsInts for &NdArray<i64> {
    fn as_ints(&self) -> NdArray<i64> {
        self.view()
    }
}

impl AsInts for NdArray<i64> {
    fn as_ints(&self) -> NdArray<i64> {
        self.view()
    }
}

/// `numpy.array(["a", "b"])`: an array of strings from a list.
#[must_use]
pub fn str_array<S: AsRef<str>>(items: &[S]) -> NdArray<String> {
    NdArray::from_values(items.iter().map(|s| s.as_ref().to_string()).collect())
}

fn type_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Type, message)
}

// ---- character classes (Python's definitions) ------------------------------------------------------------------------

fn in_table(table: &[(u32, u32)], c: char) -> bool {
    let cp = c as u32;
    table
        .binary_search_by(|&(lo, hi)| {
            if cp < lo {
                std::cmp::Ordering::Greater
            } else if cp > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

fn is_alpha(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    in_table(&tables::ALPHA, c)
}
fn is_decimal(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    in_table(&tables::DECIMAL, c)
}
fn is_digit(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    in_table(&tables::DIGIT, c)
}
fn is_numeric(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    in_table(&tables::NUMERIC, c)
}
fn is_space(c: char) -> bool {
    if c.is_ascii() {
        // Python's: space, \t \n \x0b \x0c \r and the separators \x1c to \x1f
        return matches!(c, ' ' | '\t'..='\r' | '\x1c'..='\x1f');
    }
    in_table(&tables::SPACE, c)
}
fn is_titlecase_char(c: char) -> bool {
    in_table(&tables::TITLECASE, c)
}
fn is_cased(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    in_table(&tables::CASED, c)
}
fn is_case_ignorable(c: char) -> bool {
    in_table(&tables::CASE_IGNORABLE, c)
}

// ---- case mapping ----------------------------------------------------------------------------------------------------

fn upper_of(s: &str) -> String {
    s.chars().flat_map(char::to_uppercase).collect()
}

/// The lowercase mapping of the character at `i`, with the final-sigma rule (which looks at its neighbours).
fn lower_at(chars: &[char], i: usize, out: &mut String) {
    let c = chars[i];
    if c == '\u{3A3}' {
        let before = chars[..i]
            .iter()
            .rev()
            .find(|&&p| !is_case_ignorable(p))
            .is_some_and(|&p| is_cased(p));
        let after = chars[i + 1..]
            .iter()
            .find(|&&n| !is_case_ignorable(n))
            .is_some_and(|&n| is_cased(n));
        out.push(if before && !after {
            '\u{3C2}'
        } else {
            '\u{3C3}'
        });
    } else {
        out.extend(c.to_lowercase());
    }
}

/// `str.lower()`: full lowercase mapping with the final-sigma rule.
fn lower_of(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for i in 0..chars.len() {
        lower_at(&chars, i, &mut out);
    }
    out
}

fn title_char(c: char) -> String {
    let cp = c as u32;
    tables::TITLE_DIFFERS
        .binary_search_by_key(&cp, |&(k, _)| k)
        .map_or_else(
            |_| c.to_uppercase().collect(),
            |i| tables::TITLE_DIFFERS[i].1.to_string(),
        )
}

fn title_of(s: &str) -> String {
    let all: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut previous_cased = false;
    for (i, &c) in all.iter().enumerate() {
        if previous_cased {
            lower_at(&all, i, &mut out);
        } else {
            out.push_str(&title_char(c));
        }
        previous_cased = is_cased(c);
    }
    out
}

fn capitalize_of(s: &str) -> String {
    let all: Vec<char> = s.chars().collect();
    let Some(&first) = all.first() else {
        return String::new();
    };
    let mut out = title_char(first);
    for i in 1..all.len() {
        lower_at(&all, i, &mut out);
    }
    out
}

fn swapcase_of(s: &str) -> String {
    let all: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (i, &c) in all.iter().enumerate() {
        if c.is_uppercase() {
            lower_at(&all, i, &mut out);
        } else if c.is_lowercase() {
            out.extend(c.to_uppercase());
        } else {
            out.push(c);
        }
    }
    out
}

// ---- elementwise plumbing --------------------------------------------------------------------------------------------

fn map1<U: Clone>(a: &NdArray<String>, f: impl Fn(&str) -> U) -> NdArray<U> {
    a.map(|s| f(s))
}

fn map2<U: Clone>(
    a: &NdArray<String>,
    b: &NdArray<String>,
    f: impl Fn(&str, &str) -> U,
) -> Result<NdArray<U>> {
    a.zip_with(b, |x, y| f(x, y))
}

fn broadcast3<A: Clone, B: Clone, C: Clone, U: Clone>(
    a: &NdArray<A>,
    b: &NdArray<B>,
    c: &NdArray<C>,
    f: impl Fn(&A, &B, &C) -> U,
) -> Result<NdArray<U>> {
    let shape = crate::ndarray::broadcast_shapes(&[a.shape(), b.shape(), c.shape()])?;
    let (x, y, z) = (
        a.broadcast_to(&shape)?.to_vec(),
        b.broadcast_to(&shape)?.to_vec(),
        c.broadcast_to(&shape)?.to_vec(),
    );
    let data = x
        .iter()
        .zip(&y)
        .zip(&z)
        .map(|((p, q), r)| f(p, q, r))
        .collect();
    NdArray::from_vec(data, &shape)
}

fn chars(s: &str) -> Vec<char> {
    s.chars().collect()
}

fn string_of(v: &[char]) -> String {
    v.iter().collect()
}

// ---- the functions ---------------------------------------------------------------------------------------------------

/// `numpy.strings.add(x1, x2)`: concatenation, elementwise.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn add(x1: &NdArray<String>, x2: impl AsStrs) -> Result<NdArray<String>> {
    map2(x1, &x2.as_strs(), |a, b| {
        let mut joined = String::with_capacity(a.len() + b.len());
        joined.push_str(a);
        joined.push_str(b);
        joined
    })
}

/// `numpy.strings.multiply(a, i)`: the strings repeated; a negative count gives the empty string.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn multiply(a: &NdArray<String>, i: impl AsInts) -> Result<NdArray<String>> {
    a.zip_with(&i.as_ints(), |s, &n| {
        s.repeat(usize::try_from(n.max(0)).unwrap_or(0))
    })
}

/// `numpy.strings.mod(a, values)`: `a % values` with C-style formats, one value per string (broadcast).
///
/// # Errors
/// `ValueError` for a format that cannot print its value, or shapes that do not broadcast.
pub fn mod_(
    a: &NdArray<String>,
    values: &NdArray<crate::textio::FormatArg>,
) -> Result<NdArray<String>> {
    let shape = crate::ndarray::broadcast_shapes(&[a.shape(), values.shape()])?;
    let (x, y) = (
        a.broadcast_to(&shape)?.to_vec(),
        values.broadcast_to(&shape)?.to_vec(),
    );
    let data = x
        .iter()
        .zip(&y)
        .map(|(f, v)| crate::textio::printf(f, std::slice::from_ref(v)))
        .collect::<Result<Vec<_>>>()?;
    NdArray::from_vec(data, &shape)
}

/// `numpy.strings.str_len(a)`: the number of characters.
#[must_use]
pub fn str_len(a: &NdArray<String>) -> NdArray<usize> {
    map1(a, |s| s.chars().count())
}

macro_rules! compare {
    ($($(#[$doc:meta])* $name:ident, |$x:ident, $y:ident| $body:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// `ValueError` if the shapes do not broadcast.
        pub fn $name(x1: &NdArray<String>, x2: impl AsStrs) -> Result<NdArray<bool>> {
            map2(x1, &x2.as_strs(), |$x, $y| $body)
        }
    )*};
}

compare! {
    /// `numpy.strings.equal(x1, x2)`.
    equal, |x, y| x == y;
    /// `numpy.strings.not_equal(x1, x2)`.
    not_equal, |x, y| x != y;
    /// `numpy.strings.less(x1, x2)`: by code point.
    less, |x, y| x < y;
    /// `numpy.strings.less_equal(x1, x2)`.
    less_equal, |x, y| x <= y;
    /// `numpy.strings.greater(x1, x2)`.
    greater, |x, y| x > y;
    /// `numpy.strings.greater_equal(x1, x2)`.
    greater_equal, |x, y| x >= y;
}

macro_rules! predicate {
    ($($(#[$doc:meta])* $name:ident, $one:ident, |$s:ident| $body:expr;)*) => {$(
        $(#[$doc])*
        #[must_use]
        pub fn $name(x: &NdArray<String>) -> NdArray<bool> {
            map1(x, $one)
        }

        /// The same test on one string.
        pub(super) fn $one($s: &str) -> bool {
            $body
        }
    )*};
}

predicate! {
    /// `numpy.strings.isalpha(x)`: non-empty and all letters.
    isalpha, isalpha_str, |s| !s.is_empty() && s.chars().all(is_alpha);
    /// `numpy.strings.isalnum(x)`: non-empty and all letters or numbers.
    isalnum, isalnum_str, |s| !s.is_empty() && s.chars().all(|c| is_alpha(c) || is_decimal(c) || is_digit(c) || is_numeric(c));
    /// `numpy.strings.isdecimal(x)`: non-empty and all decimal digits.
    isdecimal, isdecimal_str, |s| !s.is_empty() && s.chars().all(is_decimal);
    /// `numpy.strings.isdigit(x)`: non-empty and all digits.
    isdigit, isdigit_str, |s| !s.is_empty() && s.chars().all(is_digit);
    /// `numpy.strings.isnumeric(x)`: non-empty and all numeric characters.
    isnumeric, isnumeric_str, |s| !s.is_empty() && s.chars().all(is_numeric);
    /// `numpy.strings.isspace(x)`: non-empty and all white space.
    isspace, isspace_str, |s| !s.is_empty() && s.chars().all(is_space);
    /// `numpy.strings.islower(x)`: has a cased character and no upper- or title-case one.
    islower, islower_str, |s| s.chars().any(is_cased) && !s.chars().any(|c| c.is_uppercase() || is_titlecase_char(c));
    /// `numpy.strings.isupper(x)`: has a cased character and no lower- or title-case one.
    isupper, isupper_str, |s| s.chars().any(is_cased) && !s.chars().any(|c| c.is_lowercase() || is_titlecase_char(c));
    /// `numpy.strings.istitle(x)`: words start with an upper- or title-case letter and go on in lower case.
    istitle, istitle_str, |s| is_title(s);
}

fn is_title(s: &str) -> bool {
    let mut cased = false;
    let mut previous_cased = false;
    for c in s.chars() {
        if c.is_uppercase() || is_titlecase_char(c) {
            if previous_cased {
                return false;
            }
            previous_cased = true;
            cased = true;
        } else if c.is_lowercase() {
            if !previous_cased {
                return false;
            }
            previous_cased = true;
            cased = true;
        } else {
            previous_cased = false;
        }
    }
    cased
}

macro_rules! mapping {
    ($($(#[$doc:meta])* $name:ident, $f:ident;)*) => {$(
        $(#[$doc])*
        #[must_use]
        pub fn $name(a: &NdArray<String>) -> NdArray<String> {
            map1(a, $f)
        }
    )*};
}

mapping! {
    /// `numpy.strings.upper(a)`.
    upper, upper_of;
    /// `numpy.strings.lower(a)`.
    lower, lower_of;
    /// `numpy.strings.swapcase(a)`.
    swapcase, swapcase_of;
    /// `numpy.strings.capitalize(a)`: the first character in title case and the rest in lower case.
    capitalize, capitalize_of;
    /// `numpy.strings.title(a)`: each word capitalised.
    title, title_of;
}

fn find_in(h: &[char], n: &[char], start: i64, end: Option<i64>, last: bool) -> i64 {
    let len = h.len() as i64;
    let clamp = |i: i64| {
        let j = if i < 0 { i + len } else { i };
        j.clamp(0, len)
    };
    let (s, e) = (clamp(start), end.map_or(len, clamp));
    if e - s < n.len() as i64 {
        return -1;
    }
    let (s, e) = (s as usize, e as usize);
    let hit = |i: usize| h[i..i + n.len()] == *n;
    if last {
        (s..=e - n.len())
            .rev()
            .find(|&i| hit(i))
            .map_or(-1, |i| i as i64)
    } else {
        (s..=e - n.len()).find(|&i| hit(i)).map_or(-1, |i| i as i64)
    }
}

/// `numpy.strings.find(a, sub, start, end)`: the lowest index where `sub` is found, -1 if not.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn find(
    a: &NdArray<String>,
    sub: impl AsStrs,
    start: i64,
    end: Option<i64>,
) -> Result<NdArray<i64>> {
    map2(a, &sub.as_strs(), |h, n| find_text(h, n, start, end, false))
}

/// [`find_in`] on text: ASCII is searched as bytes with the standard library's substring search, anything else by characters.
/// Where `n` is in `h` (the last place if `last`), for ASCII text. Short haystacks are searched by a plain loop: the library's
/// searcher is built for long ones and its set-up costs more than the whole search of a few characters.
pub(super) fn find_ascii(h: &str, n: &str, last: bool) -> Option<usize> {
    let (hb, nb) = (h.as_bytes(), n.as_bytes());
    if hb.len() > 256 {
        return if last { h.rfind(n) } else { h.find(n) };
    }
    if nb.is_empty() {
        return Some(if last { hb.len() } else { 0 });
    }
    if hb.len() < nb.len() {
        return None;
    }
    let fits = |i: &usize| hb[*i] == nb[0] && hb[*i..*i + nb.len()] == *nb;
    let starts = 0..=hb.len() - nb.len();
    if last {
        starts.rev().find(fits)
    } else {
        starts.into_iter().find(fits)
    }
}

fn find_text(h: &str, n: &str, start: i64, end: Option<i64>, last: bool) -> i64 {
    if !(h.is_ascii() && n.is_ascii()) {
        return find_in(&chars(h), &chars(n), start, end, last);
    }
    let len = h.len() as i64;
    let clamp = |i: i64| (if i < 0 { i + len } else { i }).clamp(0, len);
    let (s, e) = (clamp(start), end.map_or(len, clamp));
    if e - s < n.len() as i64 {
        return -1;
    }
    let window = &h[s as usize..e as usize];
    find_ascii(window, n, last).map_or(-1, |i| i as i64 + s)
}

/// `numpy.strings.rfind(a, sub, start, end)`: the highest index where `sub` is found, -1 if not.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn rfind(
    a: &NdArray<String>,
    sub: impl AsStrs,
    start: i64,
    end: Option<i64>,
) -> Result<NdArray<i64>> {
    map2(a, &sub.as_strs(), |h, n| find_text(h, n, start, end, true))
}

/// `numpy.strings.index(a, sub, start, end)`: like [`find`], but a missing substring is an error.
///
/// # Errors
/// `ValueError` ("substring not found") if some string does not contain `sub`.
pub fn index(
    a: &NdArray<String>,
    sub: impl AsStrs,
    start: i64,
    end: Option<i64>,
) -> Result<NdArray<i64>> {
    let r = find(a, sub, start, end)?;
    if r.to_vec().contains(&-1) {
        return Err(NumError::value("substring not found"));
    }
    Ok(r)
}

/// `numpy.strings.rindex(a, sub, start, end)`: like [`rfind`], but a missing substring is an error.
///
/// # Errors
/// `ValueError` ("substring not found") if some string does not contain `sub`.
pub fn rindex(
    a: &NdArray<String>,
    sub: impl AsStrs,
    start: i64,
    end: Option<i64>,
) -> Result<NdArray<i64>> {
    let r = rfind(a, sub, start, end)?;
    if r.to_vec().contains(&-1) {
        return Err(NumError::value("substring not found"));
    }
    Ok(r)
}

/// `numpy.strings.count(a, sub, start, end)`: non-overlapping occurrences of `sub`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn count(
    a: &NdArray<String>,
    sub: impl AsStrs,
    start: i64,
    end: Option<i64>,
) -> Result<NdArray<usize>> {
    map2(a, &sub.as_strs(), |h, n| {
        let (h, n) = (chars(h), chars(n));
        let len = h.len() as i64;
        let clamp = |i: i64| (if i < 0 { i + len } else { i }).clamp(0, len) as usize;
        let (s, e) = (clamp(start), end.map_or(h.len(), clamp));
        if s > e {
            return 0;
        }
        let window = &h[s..e];
        if n.is_empty() {
            return window.len() + 1;
        }
        let (mut total, mut i) = (0, 0);
        while i + n.len() <= window.len() {
            if window[i..i + n.len()] == *n {
                total += 1;
                i += n.len();
            } else {
                i += 1;
            }
        }
        total
    })
}

fn bounded(h: &[char], start: i64, end: Option<i64>) -> Option<Vec<char>> {
    let len = h.len() as i64;
    let clamp = |i: i64| (if i < 0 { i + len } else { i }).max(0);
    let s = clamp(start);
    let e = end.map_or(len, |e| clamp(e).min(len));
    if s > len || s > e {
        return None;
    }
    Some(h[s as usize..e as usize].to_vec())
}

/// `numpy.strings.startswith(a, prefix, start, end)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn startswith(
    a: &NdArray<String>,
    prefix: impl AsStrs,
    start: i64,
    end: Option<i64>,
) -> Result<NdArray<bool>> {
    map2(a, &prefix.as_strs(), |h, p| {
        bounded(&chars(h), start, end).is_some_and(|w| w.starts_with(&chars(p)))
    })
}

/// `numpy.strings.endswith(a, suffix, start, end)`.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn endswith(
    a: &NdArray<String>,
    suffix: impl AsStrs,
    start: i64,
    end: Option<i64>,
) -> Result<NdArray<bool>> {
    map2(a, &suffix.as_strs(), |h, p| {
        bounded(&chars(h), start, end).is_some_and(|w| w.ends_with(&chars(p)))
    })
}

fn just(s: &str, width: i64, fill: &str, mode: Just) -> Result<String> {
    let mut fc = fill.chars();
    let (Some(f), None) = (fc.next(), fc.next()) else {
        return Err(type_error(
            "The fill character must be exactly one character long",
        ));
    };
    let len = s.chars().count() as i64;
    if width <= len {
        return Ok(s.to_string());
    }
    let pad = (width - len) as usize;
    let left = match mode {
        Just::Left => 0,
        Just::Right => pad,
        Just::Center => pad / 2 + (pad & (width as usize) & 1),
    };
    let fill_str = |n: usize| std::iter::repeat_n(f, n).collect::<String>();
    Ok(format!("{}{s}{}", fill_str(left), fill_str(pad - left)))
}

#[derive(Clone, Copy)]
enum Just {
    Left,
    Right,
    Center,
}

fn justify(
    a: &NdArray<String>,
    width: impl AsInts,
    fillchar: impl AsStrs,
    mode: Just,
) -> Result<NdArray<String>> {
    let out = broadcast3(a, &width.as_ints(), &fillchar.as_strs(), |s, &w, f| {
        just(s, w, f, mode)
    })?;
    let data = out.to_vec().into_iter().collect::<Result<Vec<String>>>()?;
    NdArray::from_vec(data, out.shape())
}

/// `numpy.strings.center(a, width, fillchar)`.
///
/// # Errors
/// `TypeError` unless the fill character is one character long.
pub fn center(
    a: &NdArray<String>,
    width: impl AsInts,
    fillchar: impl AsStrs,
) -> Result<NdArray<String>> {
    justify(a, width, fillchar, Just::Center)
}

/// `numpy.strings.ljust(a, width, fillchar)`.
///
/// # Errors
/// `TypeError` unless the fill character is one character long.
pub fn ljust(
    a: &NdArray<String>,
    width: impl AsInts,
    fillchar: impl AsStrs,
) -> Result<NdArray<String>> {
    justify(a, width, fillchar, Just::Left)
}

/// `numpy.strings.rjust(a, width, fillchar)`.
///
/// # Errors
/// `TypeError` unless the fill character is one character long.
pub fn rjust(
    a: &NdArray<String>,
    width: impl AsInts,
    fillchar: impl AsStrs,
) -> Result<NdArray<String>> {
    justify(a, width, fillchar, Just::Right)
}

/// `numpy.strings.zfill(a, width)`: padded on the left with zeros, after a sign.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn zfill(a: &NdArray<String>, width: impl AsInts) -> Result<NdArray<String>> {
    a.zip_with(&width.as_ints(), |s, &w| {
        let len = s.chars().count() as i64;
        if w <= len {
            return s.clone();
        }
        let pad = "0".repeat((w - len) as usize);
        match s.chars().next() {
            Some(sign @ ('+' | '-')) => format!("{sign}{pad}{}", &s[1..]),
            _ => format!("{pad}{s}"),
        }
    })
}

fn strip_with(s: &str, chars_set: Option<&str>, left: bool, right: bool) -> String {
    let drop = |c: char| chars_set.map_or_else(|| is_space(c), |set| set.contains(c));
    let mut t = s;
    if left {
        t = t.trim_start_matches(drop);
    }
    if right {
        t = t.trim_end_matches(drop);
    }
    t.to_string()
}

macro_rules! stripper {
    ($($(#[$doc:meta])* $name:ident, $left:expr, $right:expr;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// `ValueError` if the shapes do not broadcast.
        pub fn $name(a: &NdArray<String>, chars: Option<&NdArray<String>>) -> Result<NdArray<String>> {
            match chars {
                None => Ok(map1(a, |s| strip_with(s, None, $left, $right))),
                Some(c) => map2(a, c, |s, set| strip_with(s, Some(set), $left, $right)),
            }
        }
    )*};
}

stripper! {
    /// `numpy.strings.strip(a, chars)`: leading and trailing white space (or the given characters) removed.
    strip, true, true;
    /// `numpy.strings.lstrip(a, chars)`.
    lstrip, true, false;
    /// `numpy.strings.rstrip(a, chars)`.
    rstrip, false, true;
}

/// `numpy.strings.replace(a, old, new, count)`: at most `count` replacements (all when negative).
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn replace(
    a: &NdArray<String>,
    old: impl AsStrs,
    new: impl AsStrs,
    count: impl AsInts,
) -> Result<NdArray<String>> {
    let (old, new) = (old.as_strs(), new.as_strs());
    let n = broadcast3(a, &old, &new, |s, o, w| (s.clone(), o.clone(), w.clone()))?;
    let counts = count.as_ints();
    n.zip_with(&counts, |(s, o, w), &c| {
        if c < 0 {
            s.replace(o.as_str(), w)
        } else {
            s.replacen(o.as_str(), w, usize::try_from(c).unwrap_or(0))
        }
    })
}

fn partition_of(s: &str, sep: &str, last: bool) -> [String; 3] {
    let (h, n) = (chars(s), chars(sep));
    let pos = find_in(&h, &n, 0, None, last);
    if pos < 0 || n.is_empty() {
        return if last {
            [String::new(), String::new(), s.to_string()]
        } else {
            [s.to_string(), String::new(), String::new()]
        };
    }
    let p = pos as usize;
    [
        string_of(&h[..p]),
        sep.to_string(),
        string_of(&h[p + n.len()..]),
    ]
}

fn partitioned(a: &NdArray<String>, sep: impl AsStrs, last: bool) -> Result<[NdArray<String>; 3]> {
    if sep.as_strs().to_vec().iter().any(String::is_empty) {
        return Err(NumError::value("empty separator"));
    }
    let parts = map2(a, &sep.as_strs(), |s, p| partition_of(s, p, last))?;
    let shape = parts.shape().to_vec();
    let v = parts.to_vec();
    let col = |k: usize| NdArray::from_vec(v.iter().map(|p| p[k].clone()).collect(), &shape);
    Ok([col(0)?, col(1)?, col(2)?])
}

/// `numpy.strings.partition(a, sep)`: the part before the first `sep`, `sep`, and the part after.
///
/// # Errors
/// `ValueError` for an empty separator.
pub fn partition(a: &NdArray<String>, sep: impl AsStrs) -> Result<[NdArray<String>; 3]> {
    partitioned(a, sep, false)
}

/// `numpy.strings.rpartition(a, sep)`: split at the last `sep`.
///
/// # Errors
/// `ValueError` for an empty separator.
pub fn rpartition(a: &NdArray<String>, sep: impl AsStrs) -> Result<[NdArray<String>; 3]> {
    partitioned(a, sep, true)
}

/// `numpy.strings.expandtabs(a, tabsize)`: tabs replaced by spaces up to the next tab stop.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn expandtabs(a: &NdArray<String>, tabsize: impl AsInts) -> Result<NdArray<String>> {
    a.zip_with(&tabsize.as_ints(), |s, &t| {
        let mut out = String::new();
        let mut column = 0_i64;
        for c in s.chars() {
            match c {
                '\t' => {
                    if t > 0 {
                        let n = t - column % t;
                        out.push_str(&" ".repeat(n as usize));
                        column += n;
                    }
                }
                '\n' | '\r' => {
                    out.push(c);
                    column = 0;
                }
                _ => {
                    out.push(c);
                    column += 1;
                }
            }
        }
        out
    })
}

/// `numpy.strings.slice(a, start, stop, step)`: `s[start:stop:step]` of every string.
///
/// # Errors
/// `ValueError` for a zero step.
pub fn slice(
    a: &NdArray<String>,
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
) -> Result<NdArray<String>> {
    if step == 0 {
        return Err(NumError::value("slice step cannot be zero"));
    }
    Ok(map1(a, |s| {
        let c = chars(s);
        let len = c.len() as i64;
        let norm = |i: i64, lo: i64, hi: i64| (if i < 0 { i + len } else { i }).clamp(lo, hi);
        let (s0, e0) = if step > 0 {
            (
                start.map_or(0, |v| norm(v, 0, len)),
                stop.map_or(len, |v| norm(v, 0, len)),
            )
        } else {
            (
                start.map_or(len - 1, |v| norm(v, -1, len - 1)),
                stop.map_or(-1, |v| norm(v, -1, len - 1)),
            )
        };
        let mut out = String::new();
        let mut i = s0;
        while (step > 0 && i < e0) || (step < 0 && i > e0) {
            out.push(c[i as usize]);
            i += step;
        }
        out
    }))
}

/// `numpy.strings.translate(a, table, deletechars)`: every character whose code is an index of `table` is replaced by that
/// character of the table; characters in `deletechars` are removed first.
///
/// # Errors
/// Never; kept as a `Result` for the other functions' sake.
pub fn translate(
    a: &NdArray<String>,
    table: &str,
    deletechars: Option<&str>,
) -> Result<NdArray<String>> {
    let t = chars(table);
    Ok(map1(a, |s| {
        s.chars()
            .filter(|c| deletechars.is_none_or(|d| !d.contains(*c)))
            .map(|c| t.get(c as usize).copied().unwrap_or(c))
            .collect()
    }))
}

/// `numpy.strings.encode(a, encoding)`: UTF-8 bytes (the only encoding here).
///
/// # Errors
/// `UnicodeEncodeError` for a character the encoding cannot hold, `ValueError` for another encoding.
pub fn encode(a: &NdArray<String>, encoding: Option<&str>) -> Result<NdArray<Vec<u8>>> {
    match encoding.map(str::to_ascii_lowercase).as_deref() {
        None | Some("utf-8" | "utf8" | "u8") => Ok(a.map(|s| s.as_bytes().to_vec())),
        Some("ascii" | "us-ascii") => a
            .to_vec()
            .iter()
            .map(|s| {
                if s.is_ascii() {
                    Ok(s.as_bytes().to_vec())
                } else {
                    Err(NumError::new(
                        ErrorKind::UnicodeEncode,
                        "'ascii' codec can't encode character",
                    ))
                }
            })
            .collect::<Result<Vec<_>>>()
            .and_then(|v| NdArray::from_vec(v, a.shape())),
        Some("latin-1" | "latin1" | "iso-8859-1") => a
            .to_vec()
            .iter()
            .map(|s| {
                s.chars()
                    .map(|c| {
                        u8::try_from(c as u32).map_err(|_| {
                            NumError::new(
                                ErrorKind::UnicodeEncode,
                                "'latin-1' codec can't encode character",
                            )
                        })
                    })
                    .collect::<Result<Vec<u8>>>()
            })
            .collect::<Result<Vec<_>>>()
            .and_then(|v| NdArray::from_vec(v, a.shape())),
        Some(other) => Err(NumError::value(format!("unknown encoding: {other}"))),
    }
}

/// `numpy.strings.decode(a, encoding)`: strings from UTF-8 (or ASCII, or Latin-1) bytes.
///
/// # Errors
/// `UnicodeDecodeError` for bytes that are not valid in the encoding.
pub fn decode(a: &NdArray<Vec<u8>>, encoding: Option<&str>) -> Result<NdArray<String>> {
    let decoded = a
        .to_vec()
        .iter()
        .map(|b| match encoding.map(str::to_ascii_lowercase).as_deref() {
            None | Some("utf-8" | "utf8" | "u8") => String::from_utf8(b.clone()).map_err(|e| {
                NumError::new(
                    ErrorKind::UnicodeDecode,
                    format!("'utf-8' codec can't decode bytes: {e}"),
                )
            }),
            Some("ascii" | "us-ascii") => {
                if b.is_ascii() {
                    Ok(b.iter().map(|&x| char::from(x)).collect())
                } else {
                    Err(NumError::new(
                        ErrorKind::UnicodeDecode,
                        "'ascii' codec can't decode byte",
                    ))
                }
            }
            Some("latin-1" | "latin1" | "iso-8859-1") => {
                Ok(b.iter().map(|&x| char::from(x)).collect())
            }
            Some(other) => Err(NumError::value(format!("unknown encoding: {other}"))),
        })
        .collect::<Result<Vec<_>>>()?;
    NdArray::from_vec(decoded, a.shape())
}

// ---- numpy.char only -------------------------------------------------------------------------------------------------

/// `str.splitlines()` of one string: lines split at Python's line boundaries.
fn splitlines_of(s: &str, keepends: bool) -> Vec<String> {
    let c = chars(s);
    let mut lines = Vec::new();
    let (mut start, mut i) = (0, 0);
    while i < c.len() {
        let is_break = matches!(
            c[i],
            '\n' | '\r'
                | '\u{b}'
                | '\u{c}'
                | '\u{1c}'
                | '\u{1d}'
                | '\u{1e}'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_break {
            let mut end = i + 1;
            if c[i] == '\r' && c.get(i + 1) == Some(&'\n') {
                end += 1;
            }
            lines.push(string_of(&c[start..if keepends { end } else { i }]));
            start = end;
            i = end;
        } else {
            i += 1;
        }
    }
    if start < c.len() {
        lines.push(string_of(&c[start..]));
    }
    lines
}

/// `numpy.char.splitlines(a, keepends)`: a list of lines for every string.
#[must_use]
pub fn splitlines(a: &NdArray<String>, keepends: bool) -> NdArray<Vec<String>> {
    map1(a, |s| splitlines_of(s, keepends))
}

fn split_of(s: &str, sep: Option<&str>, maxsplit: i64, from_right: bool) -> Result<Vec<String>> {
    let limit = if maxsplit < 0 {
        usize::MAX
    } else {
        usize::try_from(maxsplit).unwrap_or(usize::MAX)
    };
    match sep {
        None => {
            let words: Vec<&str> = s.split(is_space).filter(|w| !w.is_empty()).collect();
            if limit >= words.len() {
                return Ok(words.iter().map(|w| (*w).to_string()).collect());
            }
            // split at most `limit` times: the rest stays whole, white space and all
            let c = chars(s);
            if from_right {
                let mut parts = Vec::new();
                let mut end = c.len();
                while parts.len() < limit {
                    while end > 0 && is_space(c[end - 1]) {
                        end -= 1;
                    }
                    if end == 0 {
                        break;
                    }
                    let mut start = end;
                    while start > 0 && !is_space(c[start - 1]) {
                        start -= 1;
                    }
                    parts.push(string_of(&c[start..end]));
                    end = start;
                }
                while end > 0 && is_space(c[end - 1]) {
                    end -= 1;
                }
                if end > 0 {
                    parts.push(string_of(&c[..end]));
                }
                parts.reverse();
                Ok(parts)
            } else {
                let mut parts = Vec::new();
                let mut i = 0;
                while parts.len() < limit {
                    while i < c.len() && is_space(c[i]) {
                        i += 1;
                    }
                    if i >= c.len() {
                        break;
                    }
                    let start = i;
                    while i < c.len() && !is_space(c[i]) {
                        i += 1;
                    }
                    parts.push(string_of(&c[start..i]));
                }
                while i < c.len() && is_space(c[i]) {
                    i += 1;
                }
                if i < c.len() {
                    parts.push(string_of(&c[i..]));
                }
                Ok(parts)
            }
        }
        Some("") => Err(NumError::value("empty separator")),
        Some(sep) => {
            let pieces: Vec<&str> = if from_right {
                let mut v: Vec<&str> = s.rsplitn(limit.saturating_add(1), sep).collect();
                v.reverse();
                v
            } else {
                s.splitn(limit.saturating_add(1), sep).collect()
            };
            Ok(pieces.iter().map(|p| (*p).to_string()).collect())
        }
    }
}

/// `numpy.char.split(a, sep, maxsplit)`: a list of the words of every string.
///
/// # Errors
/// `ValueError` for an empty separator.
pub fn split(
    a: &NdArray<String>,
    sep: Option<&str>,
    maxsplit: i64,
) -> Result<NdArray<Vec<String>>> {
    let parts = a
        .to_vec()
        .iter()
        .map(|s| split_of(s, sep, maxsplit, false))
        .collect::<Result<Vec<_>>>()?;
    NdArray::from_vec(parts, a.shape())
}

/// `numpy.char.rsplit(a, sep, maxsplit)`: like [`split`], splitting from the right.
///
/// # Errors
/// `ValueError` for an empty separator.
pub fn rsplit(
    a: &NdArray<String>,
    sep: Option<&str>,
    maxsplit: i64,
) -> Result<NdArray<Vec<String>>> {
    let parts = a
        .to_vec()
        .iter()
        .map(|s| split_of(s, sep, maxsplit, true))
        .collect::<Result<Vec<_>>>()?;
    NdArray::from_vec(parts, a.shape())
}

/// `numpy.char.join(sep, seq)`: every string of `seq` split into characters and joined with the separator.
///
/// # Errors
/// `ValueError` if the shapes do not broadcast.
pub fn join(sep: impl AsStrs, seq: &NdArray<String>) -> Result<NdArray<String>> {
    map2(seq, &sep.as_strs(), |s, p| {
        s.chars().map(String::from).collect::<Vec<_>>().join(p)
    })
}

/// `numpy.char.compare_chararrays(a1, a2, cmp, rstrip)`: `cmp` is one of `==`, `!=`, `<`, `<=`, `>`, `>=`.
///
/// # Errors
/// `ValueError` for another operator or shapes that do not broadcast.
pub fn compare_chararrays(
    a1: &NdArray<String>,
    a2: &NdArray<String>,
    cmp: &str,
    rstrip: bool,
) -> Result<NdArray<bool>> {
    let trim = |s: &str| {
        if rstrip {
            s.trim_end_matches(is_space).to_string()
        } else {
            s.to_string()
        }
    };
    let f: fn(&str, &str) -> bool = match cmp {
        "==" => |x, y| x == y,
        "!=" => |x, y| x != y,
        "<" => |x, y| x < y,
        "<=" => |x, y| x <= y,
        ">" => |x, y| x > y,
        ">=" => |x, y| x >= y,
        _ => {
            return Err(NumError::value(
                "comparison must be '==', '!=', '<', '>', '<=', '>='",
            ));
        }
    };
    map2(a1, a2, |x, y| f(&trim(x), &trim(y)))
}

/// `numpy.strings.mod(a, values)` for text values: `a % values` where each format has `%s` placeholders.
///
/// # Errors
/// `ValueError` for a format with a placeholder that is not `%s` or `%%`, or shapes that do not broadcast.
pub fn mod_strings(a: &NdArray<String>, values: &NdArray<String>) -> Result<NdArray<String>> {
    let out = map2(a, values, |f, v| {
        let mut out = String::new();
        let mut it = f.chars();
        while let Some(c) = it.next() {
            if c != '%' {
                out.push(c);
                continue;
            }
            match it.next() {
                Some('s') => out.push_str(v),
                Some('%') => out.push('%'),
                _ => return Err(NumError::value("unsupported format character")),
            }
        }
        Ok(out)
    })?;
    let data = out.to_vec().into_iter().collect::<Result<Vec<_>>>()?;
    NdArray::from_vec(data, out.shape())
}

/// `numpy.char.chararray`: an array of strings whose operators and methods are the string ones (`+` joins, `*` repeats,
/// `%` formats, comparisons are by code point), and whose trailing white space is ignored in comparisons.
#[derive(Clone, Debug, PartialEq)]
pub struct CharArray {
    data: NdArray<String>,
}

/// `numpy.char.array(obj)`: a character array from strings.
#[must_use]
pub fn array<S: AsRef<str>>(items: &[S]) -> CharArray {
    CharArray {
        data: str_array(items),
    }
}

/// `numpy.char.asarray(obj)`: a character array over an array of strings, without copying.
#[must_use]
pub fn asarray(a: &NdArray<String>) -> CharArray {
    CharArray { data: a.view() }
}

impl CharArray {
    /// `chararray.shape`.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        self.data.shape()
    }

    /// The strings as an array.
    #[must_use]
    pub fn as_array(&self) -> &NdArray<String> {
        &self.data
    }

    /// `chararray.tolist()`, flattened.
    #[must_use]
    pub fn tolist(&self) -> Vec<String> {
        self.data.to_vec()
    }

    fn rstripped(&self) -> NdArray<String> {
        self.data.map(|s| s.trim_end_matches(is_space).to_string())
    }

    /// `a == b` with trailing white space ignored.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn equal(&self, other: &Self) -> Result<NdArray<bool>> {
        equal(&self.rstripped(), other.rstripped())
    }

    /// `a + b`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn add(&self, other: &Self) -> Result<Self> {
        Ok(Self {
            data: add(&self.data, &other.data)?,
        })
    }

    /// `a * n`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn multiply(&self, n: impl AsInts) -> Result<Self> {
        Ok(Self {
            data: multiply(&self.data, n)?,
        })
    }

    /// `a.upper()`.
    #[must_use]
    pub fn upper(&self) -> Self {
        Self {
            data: upper(&self.data),
        }
    }

    /// `a.lower()`.
    #[must_use]
    pub fn lower(&self) -> Self {
        Self {
            data: lower(&self.data),
        }
    }

    /// `a.title()`.
    #[must_use]
    pub fn title(&self) -> Self {
        Self {
            data: title(&self.data),
        }
    }

    /// `a.capitalize()`.
    #[must_use]
    pub fn capitalize(&self) -> Self {
        Self {
            data: capitalize(&self.data),
        }
    }

    /// `a.swapcase()`.
    #[must_use]
    pub fn swapcase(&self) -> Self {
        Self {
            data: swapcase(&self.data),
        }
    }

    /// `a.strip()` (white space; the trailing one is removed by the method, not kept as padding).
    #[must_use]
    pub fn strip(&self) -> Self {
        Self {
            data: strip(&self.data, None).unwrap_or_else(|_| unreachable!("no second operand")),
        }
    }

    /// `a.count(sub)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn count(&self, sub: impl AsStrs) -> Result<NdArray<usize>> {
        count(&self.data, sub, 0, None)
    }

    /// `a.find(sub)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn find(&self, sub: impl AsStrs) -> Result<NdArray<i64>> {
        find(&self.data, sub, 0, None)
    }

    /// `a.replace(old, new)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn replace(&self, old: impl AsStrs, new: impl AsStrs) -> Result<Self> {
        Ok(Self {
            data: replace(&self.data, old, new, -1_i64)?,
        })
    }

    /// `a.startswith(prefix)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn startswith(&self, prefix: impl AsStrs) -> Result<NdArray<bool>> {
        startswith(&self.data, prefix, 0, None)
    }

    /// `a.endswith(suffix)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes do not broadcast.
    pub fn endswith(&self, suffix: impl AsStrs) -> Result<NdArray<bool>> {
        endswith(&self.data, suffix, 0, None)
    }
}

/// `numpy.char`: the functions of `numpy.strings` and the ones only `numpy.char` has.
pub mod chars {
    #[doc(inline)]
    pub use super::{
        CharArray, add, array, asarray, capitalize, center, compare_chararrays, count, decode,
        encode, endswith, equal, expandtabs, find, greater, greater_equal, index, isalnum, isalpha,
        isdecimal, isdigit, islower, isnumeric, isspace, istitle, isupper, join, less, less_equal,
        ljust, lower, lstrip, mod_, multiply, not_equal, partition, replace, rfind, rindex, rjust,
        rpartition, rsplit, rstrip, split, splitlines, startswith, str_len, strip, swapcase, title,
        translate, upper, zfill,
    };
}
