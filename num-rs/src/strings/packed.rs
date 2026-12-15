//! `StringArray`: strings packed into one buffer, the way NumPy lays out a `U` array, for the operations that run over a whole
//! array.
//!
//! An `NdArray<String>` owns one heap string per element, so a function that makes a new string for every element (`add`,
//! `upper`) allocates and frees once per element. A `StringArray` keeps all the text in one `String` and the end of each
//! element in a vector, and its functions write their results into one buffer as well. They give the same results as the
//! functions on `NdArray<String>`; ASCII text takes the byte-wise route, other text the same character-wise code.

use crate::error::{NumError, Result};
use crate::ndarray::NdArray;

use super::{
    capitalize_of, find_text, isalnum_str, isalpha_str, isdecimal_str, isdigit_str, islower_str,
    isnumeric_str, isspace_str, istitle_str, isupper_str, lower_of, swapcase_of, title_of,
    upper_of,
};

/// An array of strings in one buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StringArray {
    shape: Vec<usize>,
    /// `ends[i]` is where element `i` ends in `text` (it starts where element `i - 1` ends).
    ends: Vec<usize>,
    text: String,
}

/// Builds an array element by element into one buffer.
struct Builder {
    ends: Vec<usize>,
    text: String,
}

impl Builder {
    fn new(count: usize, text_hint: usize) -> Self {
        Self {
            ends: Vec::with_capacity(count),
            text: String::with_capacity(text_hint),
        }
    }

    fn finish_element(&mut self) {
        self.ends.push(self.text.len());
    }
}

impl StringArray {
    fn from_builder(shape: &[usize], b: Builder) -> Self {
        Self {
            shape: shape.to_vec(),
            ends: b.ends,
            text: b.text,
        }
    }

    /// The strings of an `NdArray<String>`, packed.
    #[must_use]
    pub fn from_array(a: &NdArray<String>) -> Self {
        let values = a.to_vec();
        let mut b = Builder::new(values.len(), values.iter().map(String::len).sum());
        for s in &values {
            b.text.push_str(s);
            b.finish_element();
        }
        Self::from_builder(a.shape(), b)
    }

    /// A one-dimensional array of these strings.
    #[must_use]
    pub fn from_strs<S: AsRef<str>>(items: &[S]) -> Self {
        let mut b = Builder::new(items.len(), items.iter().map(|s| s.as_ref().len()).sum());
        for s in items {
            b.text.push_str(s.as_ref());
            b.finish_element();
        }
        Self::from_builder(&[items.len()], b)
    }

    /// The strings as an `NdArray<String>`.
    #[must_use]
    pub fn to_array(&self) -> NdArray<String> {
        let values = self.iter().map(str::to_string).collect();
        NdArray::from_vec(values, &self.shape).unwrap_or_else(|_| unreachable!("the shape fits"))
    }

    /// The shape.
    #[must_use]
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    /// The number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.ends.len()
    }

    /// Whether there are no elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.ends.is_empty()
    }

    /// Element `i` in C order.
    #[must_use]
    pub fn get(&self, i: usize) -> Option<&str> {
        let end = *self.ends.get(i)?;
        let start = if i == 0 { 0 } else { self.ends[i - 1] };
        Some(&self.text[start..end])
    }

    /// The elements in C order.
    pub fn iter(&self) -> impl Iterator<Item = &str> + '_ {
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let s = &self.text[start..end];
            start = end;
            s
        })
    }

    /// The bytes of each element, in C order (their order is that of the code points).
    fn byte_elements(&self) -> impl Iterator<Item = &[u8]> + '_ {
        let bytes = self.text.as_bytes();
        let mut start = 0;
        self.ends.iter().map(move |&end| {
            let s = &bytes[start..end];
            start = end;
            s
        })
    }

    /// `numpy.strings.str_len(a)`: the number of characters of each element.
    #[must_use]
    pub fn str_len(&self) -> NdArray<usize> {
        let counts = if self.text.is_ascii() {
            // one byte a character: the lengths are the differences of the ends, checked once for the whole text
            let mut lengths = self.ends.clone();
            for (length, &before) in lengths.iter_mut().skip(1).zip(&self.ends) {
                *length -= before;
            }
            lengths
        } else {
            self.iter().map(|s| s.chars().count()).collect()
        };
        NdArray::from_vec(counts, &self.shape).unwrap_or_else(|_| unreachable!("the shape fits"))
    }

    fn map_text(&self, ascii: impl Fn(&str, &mut String), other: impl Fn(&str) -> String) -> Self {
        let mut b = Builder::new(self.len(), self.text.len());
        for s in self.iter() {
            if s.is_ascii() {
                ascii(s, &mut b.text);
            } else {
                b.text.push_str(&other(s));
            }
            b.finish_element();
        }
        Self::from_builder(&self.shape, b)
    }

    /// `numpy.strings.upper(a)`.
    #[must_use]
    pub fn upper(&self) -> Self {
        self.map_text(
            |s, out| {
                // the whole element is copied, then changed in place: both vectorise
                let start = out.len();
                out.push_str(s);
                out[start..].make_ascii_uppercase();
            },
            upper_of,
        )
    }

    /// `numpy.strings.lower(a)`.
    #[must_use]
    pub fn lower(&self) -> Self {
        self.map_text(
            |s, out| {
                // the whole element is copied, then changed in place: both vectorise
                let start = out.len();
                out.push_str(s);
                out[start..].make_ascii_lowercase();
            },
            lower_of,
        )
    }

    /// The array broadcast against another of the same shape or of one element: each pair of elements, in C order.
    fn pairs<'a>(&'a self, other: &'a Self) -> Result<Vec<(&'a str, &'a str)>> {
        if other.len() == 1 {
            let b = other.get(0).unwrap_or_default();
            Ok(self.iter().map(|a| (a, b)).collect())
        } else if self.len() == 1 && other.len() != 1 {
            let a = self.get(0).unwrap_or_default();
            Ok(other.iter().map(|b| (a, b)).collect())
        } else if self.shape == other.shape {
            Ok(self.iter().zip(other.iter()).collect())
        } else {
            Err(NumError::value(format!(
                "operands could not be broadcast together with shapes {:?} {:?}",
                self.shape, other.shape
            )))
        }
    }

    fn result_shape(&self, other: &Self) -> Vec<usize> {
        if self.len() == 1 && other.len() != 1 {
            other.shape.clone()
        } else {
            self.shape.clone()
        }
    }

    /// `numpy.strings.add(a, b)`: the elements joined; `b` has the shape of `a` or one element.
    ///
    /// # Errors
    /// `ValueError` if the shapes differ.
    pub fn add(&self, other: &Self) -> Result<Self> {
        if self.shape == other.shape && self.text.is_ascii() && other.text.is_ascii() {
            // ASCII text of equal shapes (the common case): bytes, checked once at the end
            let (x, y) = (self.text.as_bytes(), other.text.as_bytes());
            let mut out = Vec::with_capacity(x.len() + y.len());
            let mut ends = Vec::with_capacity(self.len());
            let (mut sx, mut sy) = (0, 0);
            for (&ex, &ey) in self.ends.iter().zip(&other.ends) {
                out.extend_from_slice(&x[sx..ex]);
                out.extend_from_slice(&y[sy..ey]);
                ends.push(out.len());
                (sx, sy) = (ex, ey);
            }
            if let Ok(text) = String::from_utf8(out) {
                return Ok(Self {
                    shape: self.shape.clone(),
                    ends,
                    text,
                });
            }
        }
        if self.shape == other.shape {
            // the common case, with no list of pairs made first
            let mut b = Builder::new(self.len(), self.text.len() + other.text.len());
            for (x, y) in self.iter().zip(other.iter()) {
                b.text.push_str(x);
                b.text.push_str(y);
                b.finish_element();
            }
            return Ok(Self::from_builder(&self.shape, b));
        }
        let pairs = self.pairs(other)?;
        let mut b = Builder::new(pairs.len(), self.text.len() + other.text.len());
        for (x, y) in pairs {
            b.text.push_str(x);
            b.text.push_str(y);
            b.finish_element();
        }
        Ok(Self::from_builder(&self.result_shape(other), b))
    }

    /// `f` of the bytes of each pair of elements: UTF-8 orders as the code points do.
    fn compare(&self, other: &Self, f: impl Fn(&[u8], &[u8]) -> bool) -> Result<NdArray<bool>> {
        if self.shape == other.shape {
            // no list of pairs made first
            let flags = self
                .byte_elements()
                .zip(other.byte_elements())
                .map(|(x, y)| f(x, y))
                .collect();
            return NdArray::from_vec(flags, &self.shape);
        }
        let flags = self
            .pairs(other)?
            .into_iter()
            .map(|(x, y)| f(x.as_bytes(), y.as_bytes()))
            .collect();
        NdArray::from_vec(flags, &self.result_shape(other))
    }

    /// `numpy.strings.equal(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes differ.
    pub fn equal(&self, other: &Self) -> Result<NdArray<bool>> {
        self.compare(other, |x, y| x == y)
    }

    /// `numpy.strings.not_equal(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes differ.
    pub fn not_equal(&self, other: &Self) -> Result<NdArray<bool>> {
        self.compare(other, |x, y| x != y)
    }

    /// `numpy.strings.find(a, sub, start, end)`.
    #[must_use]
    pub fn find(&self, sub: &str, start: i64, end: Option<i64>) -> NdArray<i64> {
        self.search(sub, start, end, false)
    }

    /// `numpy.strings.rfind(a, sub, start, end)`.
    #[must_use]
    pub fn rfind(&self, sub: &str, start: i64, end: Option<i64>) -> NdArray<i64> {
        self.search(sub, start, end, true)
    }

    fn search(&self, sub: &str, start: i64, end: Option<i64>, last: bool) -> NdArray<i64> {
        let at = |p: Option<usize>| p.map_or(-1, |p| i64::try_from(p).unwrap_or(i64::MAX));
        let v = match *sub.as_bytes() {
            // one ASCII character in whole elements of ASCII text: a byte scan, with nothing to check element by element
            [byte] if start == 0 && end.is_none() && self.text.is_ascii() => {
                if last {
                    self.byte_elements()
                        .map(|s| at(s.iter().rposition(|&c| c == byte)))
                        .collect()
                } else {
                    self.byte_elements()
                        .map(|s| at(s.iter().position(|&c| c == byte)))
                        .collect()
                }
            }
            _ => self
                .iter()
                .map(|s| find_text(s, sub, start, end, last))
                .collect(),
        };
        NdArray::from_vec(v, &self.shape).unwrap_or_else(|_| unreachable!("the shape fits"))
    }

    fn bools(&self, f: impl Fn(&str) -> bool) -> NdArray<bool> {
        let v = self.iter().map(f).collect();
        NdArray::from_vec(v, &self.shape).unwrap_or_else(|_| unreachable!("the shape fits"))
    }

    fn rebuilt(&self, mut f: impl FnMut(&str, &mut String)) -> Self {
        let mut b = Builder::new(self.len(), self.text.len());
        for s in self.iter() {
            f(s, &mut b.text);
            b.finish_element();
        }
        Self::from_builder(&self.shape, b)
    }

    /// [`Self::rebuilt`] on bytes, for an array of ASCII text and a function that makes ASCII text: no check of where characters
    /// begin for each element, and one check of the whole result at the end. `None` if the text is not ASCII (or the function
    /// made something that is not), and the caller then does it by characters.
    fn rebuilt_ascii(&self, mut f: impl FnMut(&[u8], &mut Vec<u8>)) -> Option<Self> {
        if !self.text.is_ascii() {
            return None;
        }
        let bytes = self.text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        let mut ends = Vec::with_capacity(self.ends.len());
        let mut start = 0;
        for &end in &self.ends {
            f(&bytes[start..end], &mut out);
            ends.push(out.len());
            start = end;
        }
        let text = String::from_utf8(out).ok()?;
        Some(Self {
            shape: self.shape.clone(),
            ends,
            text,
        })
    }

    /// `numpy.strings.capitalize(a)`.
    #[must_use]
    pub fn capitalize(&self) -> Self {
        self.rebuilt(|s, out| {
            if s.is_ascii() {
                let mut bytes = s.bytes();
                if let Some(first) = bytes.next() {
                    out.push(char::from(first.to_ascii_uppercase()));
                }
                out.extend(bytes.map(|c| char::from(c.to_ascii_lowercase())));
            } else {
                out.push_str(&capitalize_of(s));
            }
        })
    }

    /// `numpy.strings.title(a)`.
    #[must_use]
    pub fn title(&self) -> Self {
        self.rebuilt(|s, out| out.push_str(&title_of(s)))
    }

    /// `numpy.strings.swapcase(a)`.
    #[must_use]
    pub fn swapcase(&self) -> Self {
        self.rebuilt(|s, out| {
            if s.is_ascii() {
                out.extend(s.bytes().map(|c| {
                    char::from(if c.is_ascii_uppercase() {
                        c.to_ascii_lowercase()
                    } else {
                        c.to_ascii_uppercase()
                    })
                }));
            } else {
                out.push_str(&swapcase_of(s));
            }
        })
    }

    /// `numpy.strings.strip(a, chars)`: white space, or the given characters, off both ends.
    #[must_use]
    pub fn strip(&self, chars: Option<&str>) -> Self {
        if chars.is_none()
            && let Some(done) =
                self.rebuilt_ascii(|s, out| out.extend_from_slice(trim_space(s, true, true)))
        {
            return done;
        }
        self.rebuilt(|s, out| out.push_str(trimmed(s, chars, true, true)))
    }

    /// `numpy.strings.lstrip(a, chars)`.
    #[must_use]
    pub fn lstrip(&self, chars: Option<&str>) -> Self {
        if chars.is_none()
            && let Some(done) =
                self.rebuilt_ascii(|s, out| out.extend_from_slice(trim_space(s, true, false)))
        {
            return done;
        }
        self.rebuilt(|s, out| out.push_str(trimmed(s, chars, true, false)))
    }

    /// `numpy.strings.rstrip(a, chars)`.
    #[must_use]
    pub fn rstrip(&self, chars: Option<&str>) -> Self {
        if chars.is_none()
            && let Some(done) =
                self.rebuilt_ascii(|s, out| out.extend_from_slice(trim_space(s, false, true)))
        {
            return done;
        }
        self.rebuilt(|s, out| out.push_str(trimmed(s, chars, false, true)))
    }

    /// `numpy.strings.multiply(a, n)`: each element repeated `n` times (none for a negative `n`).
    #[must_use]
    pub fn multiply(&self, n: i64) -> Self {
        let times = usize::try_from(n.max(0)).unwrap_or(0);
        self.rebuilt(|s, out| {
            for _ in 0..times {
                out.push_str(s);
            }
        })
    }

    /// `numpy.strings.zfill(a, width)`: padded on the left with zeros, after a sign.
    #[must_use]
    pub fn zfill(&self, width: i64) -> Self {
        let wide = usize::try_from(width.max(0)).unwrap_or(0);
        let ascii = self.rebuilt_ascii(|s, out| {
            if wide <= s.len() {
                out.extend_from_slice(s);
                return;
            }
            let rest = match s {
                [sign @ (b'+' | b'-'), rest @ ..] => {
                    out.push(*sign);
                    rest
                }
                _ => s,
            };
            out.resize(out.len() + wide - s.len(), b'0');
            out.extend_from_slice(rest);
        });
        if let Some(done) = ascii {
            return done;
        }
        self.rebuilt(|s, out| {
            let len = s.chars().count() as i64;
            if width <= len {
                out.push_str(s);
                return;
            }
            let pad = (width - len) as usize;
            let (sign, rest) = match s.chars().next() {
                Some(sign @ ('+' | '-')) => (Some(sign), &s[1..]),
                _ => (None, s),
            };
            out.extend(sign);
            out.extend(std::iter::repeat_n('0', pad));
            out.push_str(rest);
        })
    }

    fn justified(&self, width: i64, fill: &str, mode: Just) -> Result<Self> {
        let mut fc = fill.chars();
        let (Some(f), None) = (fc.next(), fc.next()) else {
            return Err(NumError::new(
                crate::error::ErrorKind::Type,
                "The fill character must be exactly one character long",
            ));
        };
        // `fill` repeated, to push the padding of an element with one copy of a slice of it
        const BLOCK: usize = 64;
        let block: String = std::iter::repeat_n(f, BLOCK).collect();
        let push_fill = |out: &mut String, n: usize| {
            let mut left = n;
            while left > 0 {
                let k = left.min(BLOCK);
                out.push_str(&block[..k * f.len_utf8()]);
                left -= k;
            }
        };
        let place = move |len: i64| {
            if width <= len {
                return None;
            }
            let pad = (width - len) as usize;
            let left = match mode {
                Just::Left => 0,
                Just::Right => pad,
                Just::Center => pad / 2 + (pad & (width as usize) & 1),
            };
            Some((left, pad - left))
        };
        if f.is_ascii()
            && let Some(done) = self.rebuilt_ascii(|s, out| {
                if let Some((before, after)) = place(s.len() as i64) {
                    out.resize(out.len() + before, f as u8);
                    out.extend_from_slice(s);
                    out.resize(out.len() + after, f as u8);
                } else {
                    out.extend_from_slice(s);
                }
            })
        {
            return Ok(done);
        }
        Ok(self.rebuilt(|s, out| {
            let len = if s.is_ascii() {
                s.len()
            } else {
                s.chars().count()
            } as i64;
            if width <= len {
                out.push_str(s);
                return;
            }
            let pad = (width - len) as usize;
            let left = match mode {
                Just::Left => 0,
                Just::Right => pad,
                Just::Center => pad / 2 + (pad & (width as usize) & 1),
            };
            push_fill(out, left);
            out.push_str(s);
            push_fill(out, pad - left);
        }))
    }

    /// `numpy.strings.center(a, width, fillchar)`.
    ///
    /// # Errors
    /// `TypeError` unless the fill character is one character long.
    pub fn center(&self, width: i64, fill: &str) -> Result<Self> {
        self.justified(width, fill, Just::Center)
    }

    /// `numpy.strings.ljust(a, width, fillchar)`.
    ///
    /// # Errors
    /// `TypeError` unless the fill character is one character long.
    pub fn ljust(&self, width: i64, fill: &str) -> Result<Self> {
        self.justified(width, fill, Just::Left)
    }

    /// `numpy.strings.rjust(a, width, fillchar)`.
    ///
    /// # Errors
    /// `TypeError` unless the fill character is one character long.
    pub fn rjust(&self, width: i64, fill: &str) -> Result<Self> {
        self.justified(width, fill, Just::Right)
    }

    /// `numpy.strings.replace(a, old, new, count)`: at most `count` replacements (all when negative).
    #[must_use]
    pub fn replace(&self, old: &str, new: &str, count: i64) -> Self {
        let limit = usize::try_from(count).unwrap_or(usize::MAX);
        self.rebuilt(|s, out| {
            if old.is_empty() {
                // the library's rule for an empty pattern (between every character)
                out.push_str(&s.replacen(old, new, limit));
                return;
            }
            // the pieces between the matches go straight into the result, with no string made for each element
            let mut done = 0;
            for (n, (at, _)) in s.match_indices(old).enumerate() {
                if n == limit {
                    break;
                }
                out.push_str(&s[done..at]);
                out.push_str(new);
                done = at + old.len();
            }
            out.push_str(&s[done..]);
        })
    }

    /// `numpy.strings.count(a, sub, start, end)`: non-overlapping occurrences.
    #[must_use]
    pub fn count(&self, sub: &str, start: i64, end: Option<i64>) -> NdArray<usize> {
        let needle: Vec<char> = sub.chars().collect();
        let v = self
            .iter()
            .map(|s| {
                if !sub.is_empty() && start == 0 && end.is_none() {
                    // the whole string: the standard library counts non-overlapping matches, in bytes or characters alike
                    count_whole(s, sub)
                } else if s.is_ascii() && sub.is_ascii() {
                    count_in(s.as_bytes(), sub.as_bytes(), start, end)
                } else {
                    count_in(&s.chars().collect::<Vec<_>>(), &needle, start, end)
                }
            })
            .collect();
        NdArray::from_vec(v, &self.shape).unwrap_or_else(|_| unreachable!("the shape fits"))
    }

    /// `numpy.strings.index(a, sub, start, end)`: like [`StringArray::find`], but a missing substring is an error.
    ///
    /// # Errors
    /// `ValueError` ("substring not found") if some element does not contain `sub`.
    pub fn index(&self, sub: &str, start: i64, end: Option<i64>) -> Result<NdArray<i64>> {
        let r = self.find(sub, start, end);
        if r.to_vec().contains(&-1) {
            return Err(NumError::value("substring not found"));
        }
        Ok(r)
    }

    /// `numpy.strings.rindex(a, sub, start, end)`.
    ///
    /// # Errors
    /// `ValueError` ("substring not found") if some element does not contain `sub`.
    pub fn rindex(&self, sub: &str, start: i64, end: Option<i64>) -> Result<NdArray<i64>> {
        let r = self.rfind(sub, start, end);
        if r.to_vec().contains(&-1) {
            return Err(NumError::value("substring not found"));
        }
        Ok(r)
    }

    /// `numpy.strings.less(a, b)` (by code point, as Python compares strings).
    ///
    /// # Errors
    /// `ValueError` if the shapes differ.
    pub fn less(&self, other: &Self) -> Result<NdArray<bool>> {
        self.compare(other, |x, y| x < y)
    }

    /// `numpy.strings.less_equal(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes differ.
    pub fn less_equal(&self, other: &Self) -> Result<NdArray<bool>> {
        self.compare(other, |x, y| x <= y)
    }

    /// `numpy.strings.greater(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes differ.
    pub fn greater(&self, other: &Self) -> Result<NdArray<bool>> {
        self.compare(other, |x, y| x > y)
    }

    /// `numpy.strings.greater_equal(a, b)`.
    ///
    /// # Errors
    /// `ValueError` if the shapes differ.
    pub fn greater_equal(&self, other: &Self) -> Result<NdArray<bool>> {
        self.compare(other, |x, y| x >= y)
    }

    /// `numpy.strings.isalpha(a)`.
    #[must_use]
    pub fn isalpha(&self) -> NdArray<bool> {
        self.bools(isalpha_str)
    }

    /// `numpy.strings.isalnum(a)`.
    #[must_use]
    pub fn isalnum(&self) -> NdArray<bool> {
        self.bools(isalnum_str)
    }

    /// `numpy.strings.isdecimal(a)`.
    #[must_use]
    pub fn isdecimal(&self) -> NdArray<bool> {
        self.bools(isdecimal_str)
    }

    /// `numpy.strings.isdigit(a)`.
    #[must_use]
    pub fn isdigit(&self) -> NdArray<bool> {
        self.bools(isdigit_str)
    }

    /// `numpy.strings.isnumeric(a)`.
    #[must_use]
    pub fn isnumeric(&self) -> NdArray<bool> {
        self.bools(isnumeric_str)
    }

    /// `numpy.strings.isspace(a)`.
    #[must_use]
    pub fn isspace(&self) -> NdArray<bool> {
        self.bools(isspace_str)
    }

    /// `numpy.strings.islower(a)`.
    #[must_use]
    pub fn islower(&self) -> NdArray<bool> {
        self.bools(islower_str)
    }

    /// `numpy.strings.isupper(a)`.
    #[must_use]
    pub fn isupper(&self) -> NdArray<bool> {
        self.bools(isupper_str)
    }

    /// `numpy.strings.istitle(a)`.
    #[must_use]
    pub fn istitle(&self) -> NdArray<bool> {
        self.bools(istitle_str)
    }

    /// `numpy.strings.startswith(a, prefix)` (from the start of each element).
    #[must_use]
    pub fn startswith(&self, prefix: &str) -> NdArray<bool> {
        let v = self.iter().map(|s| s.starts_with(prefix)).collect();
        NdArray::from_vec(v, &self.shape).unwrap_or_else(|_| unreachable!("the shape fits"))
    }

    /// `numpy.strings.endswith(a, suffix)` (to the end of each element).
    #[must_use]
    pub fn endswith(&self, suffix: &str) -> NdArray<bool> {
        let v = self.iter().map(|s| s.ends_with(suffix)).collect();
        NdArray::from_vec(v, &self.shape).unwrap_or_else(|_| unreachable!("the shape fits"))
    }
}

#[derive(Clone, Copy)]
enum Just {
    Left,
    Right,
    Center,
}

/// `s` with white space (or the characters of `set`) cut off the ends, as a slice of `s`.
/// `s` without the white space at the ends asked for (ASCII bytes: Python's set, as `strings::is_space` for ASCII).
fn trim_space(s: &[u8], left: bool, right: bool) -> &[u8] {
    let space = |c: u8| matches!(c, b' ' | b'\t'..=b'\r' | 0x1c..=0x1f);
    let (mut from, mut to) = (0, s.len());
    while left && from < to && space(s[from]) {
        from += 1;
    }
    while right && to > from && space(s[to - 1]) {
        to -= 1;
    }
    &s[from..to]
}

fn trimmed<'a>(s: &'a str, set: Option<&str>, left: bool, right: bool) -> &'a str {
    if set.is_none() && s.is_ascii() {
        // white space only: a byte loop (a character test for each end costs more than the string)
        let b = s.as_bytes();
        let (mut from, mut to) = (0, b.len());
        let space = |c: u8| matches!(c, b' ' | b'\t'..=b'\r' | 0x1c..=0x1f);
        while left && from < to && space(b[from]) {
            from += 1;
        }
        while right && to > from && space(b[to - 1]) {
            to -= 1;
        }
        return &s[from..to];
    }
    let drop = |c: char| set.map_or_else(|| super::is_space(c), |set| set.contains(c));
    let mut t = s;
    if left {
        t = t.trim_start_matches(drop);
    }
    if right {
        t = t.trim_end_matches(drop);
    }
    t
}

/// Non-overlapping occurrences of the non-empty `sub` in `s`, left to right. A short ASCII string is scanned by a plain loop (the
/// library's searcher costs more to set up than the whole scan); anything else by the library.
fn count_whole(s: &str, sub: &str) -> usize {
    let (h, n) = (s.as_bytes(), sub.as_bytes());
    if h.len() > 256 || !s.is_ascii() || !sub.is_ascii() {
        return s.matches(sub).count();
    }
    let (mut i, mut found) = (0, 0);
    while i + n.len() <= h.len() {
        if h[i] == n[0] && h[i..i + n.len()] == *n {
            found += 1;
            i += n.len();
        } else {
            i += 1;
        }
    }
    found
}

/// Non-overlapping occurrences of `n` in `h[start..end]`, positions counted in elements (Python's `count`).
fn count_in<T: PartialEq>(h: &[T], n: &[T], start: i64, end: Option<i64>) -> usize {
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
}

#[cfg(test)]
mod tests {
    use super::super::{self as strings, str_array};
    use super::*;

    fn samples() -> Vec<&'static str> {
        vec![
            "",
            "a",
            "abc",
            "Hello World",
            "  padded  ",
            "ǆ dz",
            "straße",
            "ΑΣ",
            "İstanbul",
            "日本語",
            "abcabcabc",
            "ab\tc",
            "MiXeD 123",
            "ß",
            "ǅ",
        ]
    }

    fn pair() -> (NdArray<String>, StringArray) {
        let a = str_array(&samples());
        let p = StringArray::from_array(&a);
        (a, p)
    }

    #[test]
    fn round_trips() {
        let (a, p) = pair();
        assert_eq!(p.to_array().to_vec(), a.to_vec());
        assert_eq!(p.len(), samples().len());
        assert_eq!(p.get(3), Some("Hello World"));
        assert_eq!(p.get(99), None);
        let grid = NdArray::from_vec(
            vec!["a".to_string(), "bc".into(), String::new(), "déf".into()],
            &[2, 2],
        )
        .unwrap();
        let q = StringArray::from_array(&grid);
        assert_eq!(q.shape(), [2, 2]);
        assert_eq!(q.to_array().to_vec(), grid.to_vec());
    }

    #[test]
    fn case_mapping_matches_the_array_functions() {
        let (a, p) = pair();
        assert_eq!(p.upper().to_array().to_vec(), strings::upper(&a).to_vec());
        assert_eq!(p.lower().to_array().to_vec(), strings::lower(&a).to_vec());
    }

    #[test]
    fn lengths_and_searches_match() {
        let (a, p) = pair();
        assert_eq!(p.str_len().to_vec(), strings::str_len(&a).to_vec());
        for sub in ["", "a", "abc", "ß", "語", "zz", " "] {
            for (s, e) in [
                (0, None),
                (1, None),
                (-3, None),
                (0, Some(2)),
                (2, Some(-1)),
                (50, None),
            ] {
                assert_eq!(
                    p.find(sub, s, e).to_vec(),
                    strings::find(&a, sub, s, e).unwrap().to_vec(),
                    "find {sub:?} {s} {e:?}"
                );
                assert_eq!(
                    p.rfind(sub, s, e).to_vec(),
                    strings::rfind(&a, sub, s, e).unwrap().to_vec(),
                    "rfind {sub:?}"
                );
            }
        }
        for t in ["", "H", "Hello", "日", "c", "ß"] {
            assert_eq!(
                p.startswith(t).to_vec(),
                strings::startswith(&a, t, 0, None).unwrap().to_vec()
            );
            assert_eq!(
                p.endswith(t).to_vec(),
                strings::endswith(&a, t, 0, None).unwrap().to_vec()
            );
        }
    }

    #[test]
    fn add_and_comparisons_match_and_broadcast() {
        let (a, p) = pair();
        assert_eq!(
            p.add(&p).unwrap().to_array().to_vec(),
            strings::add(&a, &a).unwrap().to_vec()
        );
        let one = StringArray::from_strs(&["-x"]);
        assert_eq!(
            p.add(&one).unwrap().to_array().to_vec(),
            strings::add(&a, "-x").unwrap().to_vec()
        );
        assert_eq!(one.add(&p).unwrap().get(2), Some("-xabc"));
        let eq = p.equal(&p).unwrap().to_vec();
        assert!(eq.iter().all(|&b| b));
        assert_eq!(
            p.not_equal(&one).unwrap().to_vec(),
            strings::not_equal(&a, "-x").unwrap().to_vec()
        );
        let short = StringArray::from_strs(&["a", "b"]);
        assert_eq!(p.add(&short).unwrap_err().kind().name(), "ValueError");
    }

    #[test]
    fn the_rest_matches_the_array_functions() {
        let (a, p) = pair();
        let same = |packed: StringArray, array: NdArray<String>, what: &str| {
            assert_eq!(packed.to_array().to_vec(), array.to_vec(), "{what}");
        };
        same(p.capitalize(), strings::capitalize(&a), "capitalize");
        same(p.title(), strings::title(&a), "title");
        same(p.swapcase(), strings::swapcase(&a), "swapcase");
        same(p.strip(None), strings::strip(&a, None).unwrap(), "strip");
        same(p.lstrip(None), strings::lstrip(&a, None).unwrap(), "lstrip");
        same(p.rstrip(None), strings::rstrip(&a, None).unwrap(), "rstrip");
        let set = str_array(&["a b"]);
        same(
            p.strip(Some("a b")),
            strings::strip(&a, Some(&set)).unwrap(),
            "strip chars",
        );
        for n in [-1, 0, 1, 3] {
            same(p.multiply(n), strings::multiply(&a, n).unwrap(), "multiply");
        }
        for w in [0, 3, 8, 15] {
            same(p.zfill(w), strings::zfill(&a, w).unwrap(), "zfill");
            same(
                p.center(w, "*").unwrap(),
                strings::center(&a, w, "*").unwrap(),
                "center",
            );
            same(
                p.ljust(w, "é").unwrap(),
                strings::ljust(&a, w, "é").unwrap(),
                "ljust",
            );
            same(
                p.rjust(w, "-").unwrap(),
                strings::rjust(&a, w, "-").unwrap(),
                "rjust",
            );
        }
        assert_eq!(p.center(5, "ab").unwrap_err().kind().name(), "TypeError");
        for (o, n, c) in [
            ("a", "XY", -1),
            ("b", "", -1),
            ("", "-", -1),
            ("abc", "z", 1),
            ("ß", "ss", -1),
            ("a", "b", 0),
        ] {
            same(
                p.replace(o, n, c),
                strings::replace(&a, o, n, c).unwrap(),
                "replace",
            );
        }
        for sub in ["", "a", "abc", "ß", "日"] {
            for (s, e) in [
                (0, None),
                (1, None),
                (-3, None),
                (0, Some(2)),
                (3, Some(1)),
                (50, None),
            ] {
                assert_eq!(
                    p.count(sub, s, e).to_vec(),
                    strings::count(&a, sub, s, e).unwrap().to_vec(),
                    "count {sub:?}"
                );
            }
        }
        assert!(p.index("a", 0, None).is_err());
        let found = StringArray::from_strs(&["xay", "a"]);
        assert_eq!(found.index("a", 0, None).unwrap().to_vec(), [1, 0]);
        assert_eq!(found.rindex("a", 0, None).unwrap().to_vec(), [1, 0]);
        let q = StringArray::from_strs(&[
            "b",
            "abc",
            "Hello World",
            "",
            "ǅ",
            "a",
            "ΑΣ",
            "z",
            "ab\tc",
            "ß",
            "x",
            "y",
            "p",
            "q",
            "r",
        ]);
        assert_eq!(
            p.less(&q).unwrap().to_vec(),
            strings::less(&a, q.to_array()).unwrap().to_vec()
        );
        assert_eq!(
            p.less_equal(&q).unwrap().to_vec(),
            strings::less_equal(&a, q.to_array()).unwrap().to_vec()
        );
        assert_eq!(
            p.greater(&q).unwrap().to_vec(),
            strings::greater(&a, q.to_array()).unwrap().to_vec()
        );
        assert_eq!(
            p.greater_equal(&q).unwrap().to_vec(),
            strings::greater_equal(&a, q.to_array()).unwrap().to_vec()
        );
    }

    #[test]
    fn ascii_text_takes_the_byte_paths_and_agrees() {
        let long = "xab".repeat(200);
        let items = vec![
            "",
            "a",
            "ab",
            "abc",
            " ",
            "  x  ",
            "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f",
            "Hello World",
            "x\x0b",
            "\x1fy",
            "abcabcabc",
            "aaaa",
            "MiXeD 123",
            "UPPER",
            "lower",
            "Title Case",
            "12",
            "a1",
            "ab ab",
            "ba",
            &long,
        ];
        let a = str_array(&items);
        let p = StringArray::from_array(&a);
        let same = |packed: StringArray, array: NdArray<String>, what: &str| {
            assert_eq!(packed.to_array().to_vec(), array.to_vec(), "{what}");
        };
        same(p.strip(None), strings::strip(&a, None).unwrap(), "strip");
        same(p.lstrip(None), strings::lstrip(&a, None).unwrap(), "lstrip");
        same(p.rstrip(None), strings::rstrip(&a, None).unwrap(), "rstrip");
        for w in [0, 1, 2, 5, 9, 300] {
            same(
                p.center(w, "*").unwrap(),
                strings::center(&a, w, "*").unwrap(),
                "center",
            );
            same(
                p.ljust(w, " ").unwrap(),
                strings::ljust(&a, w, " ").unwrap(),
                "ljust",
            );
            same(
                p.rjust(w, "é").unwrap(),
                strings::rjust(&a, w, "é").unwrap(),
                "rjust with a wide fill",
            );
        }
        for (o, n, c) in [
            ("a", "XY", -1),
            ("ab", "", -1),
            ("", "-", 3),
            ("aa", "b", 1),
            ("x", "yy", 0),
            ("abc", "abc", -1),
        ] {
            same(
                p.replace(o, n, c),
                strings::replace(&a, o, n, c).unwrap(),
                "replace",
            );
        }
        for sub in ["", "a", "ab", "aa", "abc", "xab", "zz", " ", "xabx"] {
            for (s, e) in [
                (0, None),
                (1, None),
                (-3, None),
                (0, Some(2)),
                (2, Some(100)),
                (7, Some(3)),
            ] {
                assert_eq!(
                    p.count(sub, s, e).to_vec(),
                    strings::count(&a, sub, s, e).unwrap().to_vec(),
                    "count {sub:?} {s} {e:?}"
                );
                assert_eq!(
                    p.find(sub, s, e).to_vec(),
                    strings::find(&a, sub, s, e).unwrap().to_vec(),
                    "find {sub:?} {s} {e:?}"
                );
                assert_eq!(
                    p.rfind(sub, s, e).to_vec(),
                    strings::rfind(&a, sub, s, e).unwrap().to_vec(),
                    "rfind {sub:?} {s} {e:?}"
                );
            }
        }
        assert_eq!(
            p.add(&p).unwrap().to_array().to_vec(),
            strings::add(&a, &a).unwrap().to_vec()
        );
        for (what, got, want) in [
            ("isalpha", p.isalpha(), strings::isalpha(&a)),
            ("isalnum", p.isalnum(), strings::isalnum(&a)),
            ("isdigit", p.isdigit(), strings::isdigit(&a)),
            ("isdecimal", p.isdecimal(), strings::isdecimal(&a)),
            ("isnumeric", p.isnumeric(), strings::isnumeric(&a)),
            ("isspace", p.isspace(), strings::isspace(&a)),
            ("islower", p.islower(), strings::islower(&a)),
            ("isupper", p.isupper(), strings::isupper(&a)),
        ] {
            assert_eq!(got.to_vec(), want.to_vec(), "{what}");
        }
    }

    #[test]
    fn the_ascii_shortcuts_of_the_character_classes_equal_the_tables() {
        use super::super::{in_table, tables};
        for c in (0..128_u32).filter_map(char::from_u32) {
            assert_eq!(
                super::super::is_alpha(c),
                in_table(&tables::ALPHA, c),
                "alpha {c:?}"
            );
            assert_eq!(
                super::super::is_decimal(c),
                in_table(&tables::DECIMAL, c),
                "decimal {c:?}"
            );
            assert_eq!(
                super::super::is_digit(c),
                in_table(&tables::DIGIT, c),
                "digit {c:?}"
            );
            assert_eq!(
                super::super::is_numeric(c),
                in_table(&tables::NUMERIC, c),
                "numeric {c:?}"
            );
            assert_eq!(
                super::super::is_space(c),
                in_table(&tables::SPACE, c),
                "space {c:?}"
            );
            assert_eq!(
                super::super::is_cased(c),
                in_table(&tables::CASED, c),
                "cased {c:?}"
            );
        }
    }

    #[test]
    fn character_tests_match() {
        let mut more = samples();
        more.extend([
            "123",
            "٣٤",
            "²",
            "½",
            "ABC",
            "abc",
            "Title Case",
            "Hello World!",
            " \n",
            "ǅ x",
            "Ab Cd",
            "aB",
        ]);
        let a = str_array(&more);
        let p = StringArray::from_array(&a);
        assert_eq!(p.isalpha().to_vec(), strings::isalpha(&a).to_vec());
        assert_eq!(p.isalnum().to_vec(), strings::isalnum(&a).to_vec());
        assert_eq!(p.isdecimal().to_vec(), strings::isdecimal(&a).to_vec());
        assert_eq!(p.isdigit().to_vec(), strings::isdigit(&a).to_vec());
        assert_eq!(p.isnumeric().to_vec(), strings::isnumeric(&a).to_vec());
        assert_eq!(p.isspace().to_vec(), strings::isspace(&a).to_vec());
        assert_eq!(p.islower().to_vec(), strings::islower(&a).to_vec());
        assert_eq!(p.isupper().to_vec(), strings::isupper(&a).to_vec());
        assert_eq!(p.istitle().to_vec(), strings::istitle(&a).to_vec());
    }
}

#[cfg(test)]
mod shortcut_tests {
    use super::*;

    #[test]
    fn byte_shortcuts_agree_on_empty_ascii_and_other_text() {
        for items in [
            vec![],
            vec![""],
            vec!["", "y", "xyzy", "+12", "-", "abc"],
            vec!["é", "yé", "", "+é", "漢字y"],
        ] {
            let a = StringArray::from_strs(&items);
            let lengths: Vec<usize> = items.iter().map(|s| s.chars().count()).collect();
            assert_eq!(a.str_len().to_vec(), lengths);
            let position =
                |b: Option<usize>, s: &str| b.map_or(-1, |b| s[..b].chars().count() as i64);
            assert_eq!(
                a.find("y", 0, None).to_vec(),
                items
                    .iter()
                    .map(|s| position(s.find('y'), s))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                a.rfind("y", 0, None).to_vec(),
                items
                    .iter()
                    .map(|s| position(s.rfind('y'), s))
                    .collect::<Vec<_>>()
            );
            let filled: Vec<String> = items
                .iter()
                .map(|s| {
                    let zeros = "0".repeat(4_usize.saturating_sub(s.chars().count()));
                    match s.strip_prefix(['+', '-']) {
                        Some(rest) => format!("{}{zeros}{rest}", &s[..1]),
                        None => format!("{zeros}{s}"),
                    }
                })
                .collect();
            assert_eq!(a.zfill(4), StringArray::from_strs(&filled));
            let mut turned = items.clone();
            turned.reverse();
            let b = StringArray::from_strs(&turned);
            let pairs = || items.iter().zip(&turned);
            assert_eq!(
                a.less(&b).unwrap().to_vec(),
                pairs().map(|(x, y)| x < y).collect::<Vec<_>>()
            );
            assert_eq!(
                a.equal(&b).unwrap().to_vec(),
                pairs().map(|(x, y)| x == y).collect::<Vec<_>>()
            );
        }
    }
}
