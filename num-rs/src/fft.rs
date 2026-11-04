//! `numpy.fft`: discrete Fourier transforms in pure Rust.
//!
//! Lengths that are powers of two use an iterative radix-2 transform; other lengths split off their smallest prime factor
//! recursively, and primes above 64 go through Bluestein's algorithm, so every length costs `O(n log n)`. Twiddle factors
//! are taken from an eighth of the circle to keep them accurate. Results agree with NumPy's pocketfft to rounding error.

use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::rc::Rc;

use num_core::Complex;

use crate::dtype::Promote;
use crate::error::{NumError, Result};
use crate::ndarray::NdArray;

type C = Complex<f64>;

fn c(re: f64, im: f64) -> C {
    Complex { re, im }
}

fn mul(a: C, b: C) -> C {
    c(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

fn conj(a: C) -> C {
    c(a.re, -a.im)
}

/// How a transform is scaled (`norm=` in NumPy).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Norm {
    /// No scaling forward, `1/n` backward (the default).
    #[default]
    Backward,
    /// `1/sqrt(n)` both ways: unitary.
    Ortho,
    /// `1/n` forward, none backward.
    Forward,
}

impl Norm {
    /// `norm="backward" | "ortho" | "forward"` (or `None` for the default).
    ///
    /// # Errors
    /// `ValueError` for any other text.
    pub fn parse(text: Option<&str>) -> Result<Self> {
        match text {
            None | Some("backward") => Ok(Self::Backward),
            Some("ortho") => Ok(Self::Ortho),
            Some("forward") => Ok(Self::Forward),
            Some(other) => Err(NumError::value(format!(
                "Invalid norm value {other}; should be \"backward\", \"ortho\" or \"forward\"."
            ))),
        }
    }

    fn factor(self, n: usize, inverse: bool) -> f64 {
        let n = n as f64;
        match (self, inverse) {
            (Self::Backward, false) | (Self::Forward, true) => 1.0,
            (Self::Backward, true) | (Self::Forward, false) => 1.0 / n,
            (Self::Ortho, _) => 1.0 / n.sqrt(),
        }
    }
}

/// Element types a transform accepts: real numbers and complex numbers.
pub trait FftInput: Copy {
    /// The value as a complex number.
    fn to_complex(self) -> Complex<f64>;
}

impl FftInput for Complex<f64> {
    fn to_complex(self) -> Complex<f64> {
        self
    }
}

impl<T: Promote<Float = f64>> FftInput for T {
    fn to_complex(self) -> Complex<f64> {
        c(self.promote(), 0.0)
    }
}

/// `exp(-2 pi i j / n)`, from an eighth of the circle.
fn twiddle(j: usize, n: usize) -> C {
    let j = j % n;
    // reduce to the angle 2 pi j / n in [0, 2 pi) and fold by symmetry into [0, pi / 4]
    let (num, den) = (8 * j, n); // angle in eighths of a turn is num / den ... (j / n) * 8 = num / den
    let octant = num / den;
    let rem = num % den; // fraction of an octant is rem / den
    let (sin_t, cos_t);
    let frac = |r: usize| PI / 4.0 * (r as f64 / den as f64);
    match octant {
        0 => {
            (sin_t, cos_t) = frac(rem).sin_cos();
        }
        1 => {
            let (s, co) = frac(den - rem).sin_cos();
            sin_t = co;
            cos_t = s;
        }
        2 => {
            let (s, co) = frac(rem).sin_cos();
            sin_t = co;
            cos_t = -s;
        }
        3 => {
            let (s, co) = frac(den - rem).sin_cos();
            sin_t = s;
            cos_t = -co;
        }
        4 => {
            let (s, co) = frac(rem).sin_cos();
            sin_t = -s;
            cos_t = -co;
        }
        5 => {
            let (s, co) = frac(den - rem).sin_cos();
            sin_t = -co;
            cos_t = -s;
        }
        6 => {
            let (s, co) = frac(rem).sin_cos();
            sin_t = -co;
            cos_t = s;
        }
        _ => {
            let (s, co) = frac(den - rem).sin_cos();
            sin_t = -s;
            cos_t = co;
        }
    }
    c(cos_t, -sin_t)
}

fn smallest_factor(n: usize) -> usize {
    if n.is_multiple_of(2) {
        return 2;
    }
    let mut p = 3;
    while p * p <= n {
        if n.is_multiple_of(p) {
            return p;
        }
        p += 2;
    }
    n
}

/// The twiddle tables by (length of the circle, entries).
type TwiddleCache = HashMap<(usize, usize), Rc<Vec<C>>>;

thread_local! {
    /// The twiddle tables made so far, by (length of the circle, entries): the sines and cosines are the cost of a small
    /// transform, and the same lengths come again and again.
    static TWIDDLES: RefCell<TwiddleCache> = RefCell::new(HashMap::new());
}

/// `twiddle(j, n)` for `j` in `0..count`, from the cache.
fn twiddles(n: usize, count: usize) -> Rc<Vec<C>> {
    TWIDDLES.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some(table) = cache.get(&(n, count)) {
            return Rc::clone(table);
        }
        if cache.len() >= 32 {
            cache.clear();
        }
        let table: Rc<Vec<C>> = Rc::new((0..count).map(|k| twiddle(k, n)).collect());
        cache.insert((n, count), Rc::clone(&table));
        table
    })
}

/// The radices a length splits into (fours first, then a two, then the odd primes up to 13), or `None` if it has a larger
/// prime factor.
fn radices(mut n: usize) -> Option<Vec<usize>> {
    let mut out = Vec::new();
    while n.is_multiple_of(4) {
        out.push(4);
        n /= 4;
    }
    if n.is_multiple_of(2) {
        out.push(2);
        n /= 2;
    }
    for p in [3, 5, 7, 11, 13] {
        while n.is_multiple_of(p) {
            out.push(p);
            n /= p;
        }
    }
    (n == 1).then_some(out)
}

/// `a * i` and `a * -i`.
fn times_i(a: C) -> C {
    c(-a.im, a.re)
}

fn times_minus_i(a: C) -> C {
    c(a.im, -a.re)
}

fn add(a: C, b: C) -> C {
    c(a.re + b.re, a.im + b.im)
}

fn sub(a: C, b: C) -> C {
    c(a.re - b.re, a.im - b.im)
}

fn scale(a: C, k: f64) -> C {
    c(a.re * k, a.im * k)
}

/// The transform of three values.
#[inline(always)]
fn dft3(a: C, b: C, cc: C) -> [C; 3] {
    let (t, d) = (add(b, cc), sub(b, cc));
    let half = sub(a, scale(t, 0.5));
    let rot = scale(times_minus_i(d), 3.0_f64.sqrt() / 2.0);
    [add(a, t), add(half, rot), sub(half, rot)]
}

/// The transform of five values.
#[inline(always)]
fn dft5(a: C, b: C, cc: C, d: C, e: C) -> [C; 5] {
    let (c1, c2) = (
        (2.0 * std::f64::consts::PI / 5.0).cos(),
        (4.0 * std::f64::consts::PI / 5.0).cos(),
    );
    let (s1, s2) = (
        (2.0 * std::f64::consts::PI / 5.0).sin(),
        (4.0 * std::f64::consts::PI / 5.0).sin(),
    );
    let (t1, t2, d1, d2) = (add(b, e), add(cc, d), sub(b, e), sub(cc, d));
    let a1 = add(a, add(scale(t1, c1), scale(t2, c2)));
    let a2 = add(a, add(scale(t1, c2), scale(t2, c1)));
    let b1 = times_minus_i(add(scale(d1, s1), scale(d2, s2)));
    let b2 = times_minus_i(sub(scale(d1, s2), scale(d2, s1)));
    [
        add(a, add(t1, t2)),
        add(a1, b1),
        add(a2, b2),
        sub(a2, b2),
        sub(a1, b1),
    ]
}

/// The forward transform of `v` (the length of the radix), in place, for the radices 2 to 5.
fn small_dft(v: &mut [C]) {
    match *v {
        [a, b] => {
            v[0] = add(a, b);
            v[1] = sub(a, b);
        }
        [a, b, cc, d] => {
            let (apc, amc, bpd, jbmd) = (add(a, cc), sub(a, cc), add(b, d), times_i(sub(b, d)));
            v[0] = add(apc, bpd);
            v[1] = sub(amc, jbmd);
            v[2] = sub(apc, bpd);
            v[3] = add(amc, jbmd);
        }
        [a, b, cc] => v.copy_from_slice(&dft3(a, b, cc)),
        [a, b, cc, d, e] => v.copy_from_slice(&dft5(a, b, cc, d, e)),
        _ => {}
    }
}

/// The forward transform of a length whose prime factors are at most 13, by the Stockham autosort algorithm: each stage
/// reads the buffer in order and writes interleaved runs to the other, so there is no bit reversal and every pass is
/// sequential. A stage handles one radix (four for two binary stages at once); the radices 2 to 5 have their own butterflies,
/// the others sum directly.
fn stockham_into(x: &mut [C], radix_list: &[usize], table: &[C], y: &mut [C]) -> bool {
    let n = x.len();
    // `table` holds the roots of unity of the whole length: the stage over `cur` values uses `table[k * s]` for exp(-2 pi i k / cur)
    // `cur` values per sub-transform, `s` interleaved sub-transforms; the data is in `x` on entry to each stage
    let (mut cur, mut s) = (n, 1);
    let mut in_x = true;
    let mut v: Vec<C> = Vec::new();
    for &radix in radix_list {
        let (src, dst): (&[C], &mut [C]) = if in_x { (&*x, &mut *y) } else { (&*y, &mut *x) };
        let m = cur / radix;
        if radix == 4 {
            for p in 0..m {
                let (w1, w2, w3) = (table[p * s], table[2 * p * s], table[3 * p * s]);
                let a = &src[p * s..(p + 1) * s];
                let b = &src[(p + m) * s..(p + m + 1) * s];
                let cc = &src[(p + 2 * m) * s..(p + 2 * m + 1) * s];
                let d = &src[(p + 3 * m) * s..(p + 3 * m + 1) * s];
                let (o0, rest) = dst[4 * p * s..(4 * p + 4) * s].split_at_mut(s);
                let (o1, rest) = rest.split_at_mut(s);
                let (o2, o3) = rest.split_at_mut(s);
                for q in 0..s {
                    let (u, v1, w, z) = (a[q], b[q], cc[q], d[q]);
                    let apc = add(u, w);
                    let amc = sub(u, w);
                    let bpd = add(v1, z);
                    let jbmd = times_i(sub(v1, z));
                    o0[q] = add(apc, bpd);
                    o1[q] = mul(sub(amc, jbmd), w1);
                    o2[q] = mul(sub(apc, bpd), w2);
                    o3[q] = mul(add(amc, jbmd), w3);
                }
            }
        } else if radix <= 5 {
            // the small radices on whole runs of `s` values, like the radix four above, with no gather
            for p in 0..m {
                let mut w = [c(1.0, 0.0); 5];
                for (k, slot) in w.iter_mut().enumerate().take(radix).skip(1) {
                    *slot = table[p * k * s];
                }
                let out = &mut dst[radix * p * s..(radix * p + radix) * s];
                let at = |r: usize| &src[(p + r * m) * s..(p + r * m + 1) * s];
                match radix {
                    2 => {
                        let (a, b) = (at(0), at(1));
                        let (o0, o1) = out.split_at_mut(s);
                        for q in 0..s {
                            o0[q] = add(a[q], b[q]);
                            o1[q] = mul(sub(a[q], b[q]), w[1]);
                        }
                    }
                    3 => {
                        let (a, b, cc) = (at(0), at(1), at(2));
                        let (o0, rest) = out.split_at_mut(s);
                        let (o1, o2) = rest.split_at_mut(s);
                        for q in 0..s {
                            let r = dft3(a[q], b[q], cc[q]);
                            o0[q] = r[0];
                            o1[q] = mul(r[1], w[1]);
                            o2[q] = mul(r[2], w[2]);
                        }
                    }
                    _ => {
                        let (a, b, cc, d, e) = (at(0), at(1), at(2), at(3), at(4));
                        let (o0, rest) = out.split_at_mut(s);
                        let (o1, rest) = rest.split_at_mut(s);
                        let (o2, rest) = rest.split_at_mut(s);
                        let (o3, o4) = rest.split_at_mut(s);
                        for q in 0..s {
                            let r = dft5(a[q], b[q], cc[q], d[q], e[q]);
                            o0[q] = r[0];
                            o1[q] = mul(r[1], w[1]);
                            o2[q] = mul(r[2], w[2]);
                            o3[q] = mul(r[3], w[3]);
                            o4[q] = mul(r[4], w[4]);
                        }
                    }
                }
            }
        } else {
            let roots: Vec<C> = (0..radix * radix)
                .map(|i| table[(i / radix) * (i % radix) % radix * (n / radix)])
                .collect();
            v.resize(radix, c(0.0, 0.0));
            for p in 0..m {
                for q in 0..s {
                    for (r, slot) in v.iter_mut().enumerate() {
                        *slot = src[q + s * (p + r * m)];
                    }
                    if radix <= 5 {
                        small_dft(&mut v);
                    } else {
                        let input = v.clone();
                        for (k, slot) in v.iter_mut().enumerate() {
                            let mut acc = c(0.0, 0.0);
                            for (r, &z) in input.iter().enumerate() {
                                acc = add(acc, mul(z, roots[r * radix + k]));
                            }
                            *slot = acc;
                        }
                    }
                    for (k, &z) in v.iter().enumerate() {
                        dst[q + s * (radix * p + k)] =
                            if k == 0 { z } else { mul(z, table[p * k * s]) };
                    }
                }
            }
        }
        in_x = !in_x;
        cur = m;
        s *= radix;
    }
    // the result is in `y` when the stages were an odd number
    !in_x
}

/// [`stockham_into`] with a table and scratch of its own, the result left in `x`.
fn stockham(x: &mut [C], radix_list: &[usize]) {
    let table = twiddles(x.len(), x.len());
    let mut y = vec![c(0.0, 0.0); x.len()];
    if stockham_into(x, radix_list, &table, &mut y) {
        x.copy_from_slice(&y);
    }
}

/// The transform of an owned vector of a smooth length, without copying the result back.
fn stockham_owned(mut x: Vec<C>, radix_list: &[usize]) -> Vec<C> {
    let table = twiddles(x.len(), x.len());
    let mut y = vec![c(0.0, 0.0); x.len()];
    if stockham_into(&mut x, radix_list, &table, &mut y) {
        y
    } else {
        x
    }
}

/// The forward transform of a power-of-two length, in place.
fn radix2(x: &mut [C]) {
    let n = x.len();
    if n <= 1 {
        return;
    }
    if n >= 64
        && let Some(list) = radices(n)
    {
        return stockham(x, &list);
    }
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            x.swap(i, j);
        }
    }
    if n == 2 {
        let (a, b) = (x[0], x[1]);
        x[0] = c(a.re + b.re, a.im + b.im);
        x[1] = c(a.re - b.re, a.im - b.im);
        return;
    }
    let table = twiddles(n, n / 2);
    let factors = stage_factors(2, n, n, &table);
    butterflies(x, 2, &factors);
}

/// The twiddle factors of each stage of lengths `from..=to` (powers of two) of a transform of length `n`.
fn stage_factors(from: usize, to: usize, n: usize, table: &[C]) -> Vec<Vec<C>> {
    let mut out = Vec::new();
    let mut len = from;
    while len <= to {
        let step = n / len;
        out.push((0..len / 2).map(|k| table[k * step]).collect());
        len *= 2;
    }
    out
}

/// The stages that start at length `from`, with their factors, over `x`.
fn butterflies(x: &mut [C], from: usize, factors: &[Vec<C>]) {
    let mut len = from;
    for w in factors {
        let half = len / 2;
        for block in x.chunks_exact_mut(len) {
            let (lo, hi) = block.split_at_mut(half);
            for ((a, b), &w) in lo.iter_mut().zip(hi.iter_mut()).zip(w) {
                let t = mul(*b, w);
                let u = *a;
                *a = c(u.re + t.re, u.im + t.im);
                *b = c(u.re - t.re, u.im - t.im);
            }
        }
        len *= 2;
    }
}

/// [`dft`] of a vector that is not needed afterwards (a power of two is transformed in place).
fn dft_vec(mut v: Vec<C>) -> Vec<C> {
    if v.len() >= 64
        && let Some(list) = radices(v.len())
    {
        return stockham_owned(v, &list);
    }
    if v.len() > 1 && v.len().is_power_of_two() {
        radix2(&mut v);
        v
    } else {
        dft(&v)
    }
}

/// The forward transform of any length.
fn dft(input: &[C]) -> Vec<C> {
    let n = input.len();
    if n <= 1 {
        return input.to_vec();
    }
    if n.is_power_of_two() {
        let mut v = input.to_vec();
        radix2(&mut v);
        return v;
    }
    if n >= 6
        && let Some(list) = radices(n)
    {
        let mut v = input.to_vec();
        stockham(&mut v, &list);
        return v;
    }
    let p = smallest_factor(n);
    if p == n {
        return if n <= 64 {
            naive(input)
        } else {
            bluestein(input)
        };
    }
    let table = twiddles(n, n);
    let mut out = vec![c(0.0, 0.0); n];
    let mut scratch = Vec::new();
    mixed(input, 1, n, &mut out, &table, n, &mut scratch);
    out
}

/// The transform of the `n` values `input[0], input[stride], ...` into `out`, by splitting off the smallest prime factor `p`
/// and combining the `p` transforms of `m = n / p` values; `table` holds the roots of unity of the whole length `total`.
fn mixed(
    input: &[C],
    stride: usize,
    n: usize,
    out: &mut [C],
    table: &[C],
    total: usize,
    scratch: &mut Vec<C>,
) {
    if n == 1 {
        out[0] = input[0];
        return;
    }
    let p = smallest_factor(n);
    if p == n {
        if n <= 64 {
            // a small prime: the sums themselves, read in place from the table of the whole length
            let unit = total / n;
            for (j, slot) in out.iter_mut().enumerate().take(n) {
                let mut acc = c(0.0, 0.0);
                for l in 0..n {
                    let z = mul(input[l * stride], table[j * l % n * unit]);
                    acc = c(acc.re + z.re, acc.im + z.im);
                }
                *slot = acc;
            }
        } else {
            let gathered: Vec<C> = (0..n).map(|j| input[j * stride]).collect();
            out.copy_from_slice(&bluestein(&gathered));
        }
        return;
    }
    let m = n / p;
    for r in 0..p {
        mixed(
            &input[r * stride..],
            stride * p,
            m,
            &mut out[r * m..(r + 1) * m],
            table,
            total,
            scratch,
        );
    }
    let unit = total / n;
    let at = |e: usize| table[e * unit % total];
    let roots: Vec<C> = (0..p * p).map(|i| at((i / p) * (i % p) * m)).collect();
    scratch.clear();
    scratch.resize(p, c(0.0, 0.0));
    for k in 0..m {
        for r in 0..p {
            scratch[r] = mul(out[r * m + k], at(r * k));
        }
        if p == 2 {
            let (a, b) = (scratch[0], scratch[1]);
            out[k] = c(a.re + b.re, a.im + b.im);
            out[k + m] = c(a.re - b.re, a.im - b.im);
            continue;
        }
        for q in 0..p {
            let mut acc = c(0.0, 0.0);
            for (r, &tr) in scratch.iter().enumerate() {
                let z = mul(tr, roots[r * p + q]);
                acc = c(acc.re + z.re, acc.im + z.im);
            }
            out[k + q * m] = acc;
        }
    }
}

fn naive(input: &[C]) -> Vec<C> {
    let n = input.len();
    let w = twiddles(n, n);
    (0..n)
        .map(|k| {
            input.iter().enumerate().fold(c(0.0, 0.0), |acc, (j, &x)| {
                let z = mul(x, w[(j * k) % n]);
                c(acc.re + z.re, acc.im + z.im)
            })
        })
        .collect()
}

/// Bluestein's algorithm: a transform of any length from a power-of-two convolution.
fn bluestein(input: &[C]) -> Vec<C> {
    let n = input.len();
    let m = (2 * n - 1).next_power_of_two();
    let chirp: Vec<C> = (0..n).map(|k| twiddle_half((k * k) % (2 * n), n)).collect();
    let mut a = vec![c(0.0, 0.0); m];
    for k in 0..n {
        a[k] = mul(input[k], chirp[k]);
    }
    let mut b = vec![c(0.0, 0.0); m];
    b[0] = conj(chirp[0]);
    for k in 1..n {
        b[k] = conj(chirp[k]);
        b[m - k] = conj(chirp[k]);
    }
    radix2(&mut a);
    radix2(&mut b);
    let mut product: Vec<C> = a.iter().zip(&b).map(|(&x, &y)| mul(x, y)).collect();
    // inverse transform via conjugation
    for z in &mut product {
        *z = conj(*z);
    }
    radix2(&mut product);
    (0..n)
        .map(|k| mul(conj(product[k]), chirp[k]))
        .map(|z| c(z.re / m as f64, z.im / m as f64))
        .collect()
}

/// `exp(-i pi j / n)` for `j` in `0..2n`.
fn twiddle_half(j: usize, n: usize) -> C {
    twiddle(j, 2 * n)
}

/// A transform of `x` (forward, or inverse without the scaling).
fn transform(x: &[C], inverse: bool) -> Vec<C> {
    if inverse {
        let conjugated: Vec<C> = x.iter().map(|&z| conj(z)).collect();
        dft(&conjugated).into_iter().map(conj).collect()
    } else {
        dft(x)
    }
}

/// NumPy's FFT functions raise `IndexError` for an axis out of range.
fn fft_axis(axis: isize, ndim: usize) -> Result<usize> {
    crate::ndarray::normalize_axis_public(axis, ndim).map_err(|_| {
        NumError::index(format!(
            "axis {axis} is out of bounds for array of dimension {ndim}"
        ))
    })
}

fn check_points(n: usize) -> Result<()> {
    if n < 1 {
        return Err(NumError::value(format!(
            "Invalid number of FFT data points ({n}) specified."
        )));
    }
    Ok(())
}

/// Applies `f` to every lane of `a` along `axis` after cutting or zero-padding the lane to `n` entries.
fn along<F>(
    a: &NdArray<C>,
    n: Option<usize>,
    axis: isize,
    out_len: impl Fn(usize) -> usize,
    f: F,
) -> Result<NdArray<C>>
where
    F: Fn(&[C]) -> Vec<C>,
{
    let ax = fft_axis(axis, a.ndim())?;
    let wanted = n.unwrap_or(a.shape()[ax]);
    check_points(wanted)?;
    let produced = out_len(wanted);
    if a.ndim() == 1 {
        // one lane: no moving of axes, no copies beyond the padded input
        let mut padded = a.to_vec();
        padded.resize(wanted, c(0.0, 0.0));
        return NdArray::from_vec(f(&padded), &[produced]);
    }
    a.along_axis(ax, produced, |lane| {
        let mut padded = lane.to_vec();
        padded.resize(wanted, c(0.0, 0.0));
        f(&padded)
    })
}

fn scaled(v: Vec<C>, factor: f64) -> Vec<C> {
    if (factor - 1.0).abs() < f64::EPSILON {
        v
    } else {
        v.into_iter()
            .map(|z| c(z.re * factor, z.im * factor))
            .collect()
    }
}

fn complex_input<T: FftInput>(a: &NdArray<T>) -> NdArray<C> {
    a.map(|&v| v.to_complex())
}

/// The transform of every lane of `a` along `axis` (cut or zero-padded to `n` values if given), forward or inverse, scaled by
/// `norm`.
fn transform_axis(
    a: &NdArray<C>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
    inverse: bool,
) -> Result<NdArray<C>> {
    let ax = fft_axis(axis, a.ndim())?;
    if n.is_none_or(|m| m == a.shape()[ax])
        && let Some(done) = lanes_smooth(a, ax, norm, inverse)
    {
        return done;
    }
    along(
        a,
        n,
        axis,
        |m| m,
        |lane| scaled(transform(lane, inverse), norm.factor(lane.len(), inverse)),
    )
}

/// [`transform_axis`] when the lanes have a length with no prime factor above 13: the lanes are gathered into one buffer
/// and transformed in place with one table and one scratch buffer for all of them.
fn lanes_smooth(
    a: &NdArray<C>,
    ax: usize,
    norm: Norm,
    inverse: bool,
) -> Option<Result<NdArray<C>>> {
    let n = a.shape()[ax];
    let list = if n >= 2 { radices(n)? } else { return None };
    let last = a.ndim() - 1;
    let to = |v: usize| isize::try_from(v).unwrap_or(0);
    let moved = a.moveaxis(&[to(ax)], &[to(last)]).ok()?;
    let mut buf = moved.to_vec();
    let table = twiddles(n, n);
    let mut scratch = vec![c(0.0, 0.0); n];
    let factor = norm.factor(n, inverse);
    for lane in buf.chunks_exact_mut(n) {
        if inverse {
            lane.iter_mut().for_each(|z| *z = conj(*z));
        }
        if stockham_into(lane, &list, &table, &mut scratch) {
            lane.copy_from_slice(&scratch);
        }
        // the inverse is the conjugate of the transform of the conjugate; the scale is applied at the same time
        for z in lane.iter_mut() {
            let v = if inverse { conj(*z) } else { *z };
            *z = if (factor - 1.0).abs() < f64::EPSILON {
                v
            } else {
                c(v.re * factor, v.im * factor)
            };
        }
    }
    let out = NdArray::from_vec(buf, moved.shape()).ok()?;
    Some(if ax == last {
        Ok(out)
    } else {
        out.moveaxis(&[to(last)], &[to(ax)]).map(|v| v.copy())
    })
}

/// `numpy.fft.fft(a, n, axis, norm)`: the one-dimensional discrete Fourier transform.
///
/// # Errors
/// `ValueError` for `n < 1`; `AxisError`.
pub fn fft<T: FftInput>(
    a: &NdArray<T>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
) -> Result<NdArray<C>> {
    transform_axis(&complex_input(a), n, axis, norm, false)
}

/// `numpy.fft.ifft(a, n, axis, norm)`: the inverse of [`fft`].
///
/// # Errors
/// `ValueError` for `n < 1`; `AxisError`.
pub fn ifft<T: FftInput>(
    a: &NdArray<T>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
) -> Result<NdArray<C>> {
    transform_axis(&complex_input(a), n, axis, norm, true)
}

/// `numpy.fft.rfft(a, n, axis, norm)`: the transform of real input, only the `n / 2 + 1` non-negative frequencies.
///
/// # Errors
/// `ValueError` for `n < 1`; `AxisError`.
pub fn rfft(a: &NdArray<f64>, n: Option<usize>, axis: isize, norm: Norm) -> Result<NdArray<C>> {
    if a.ndim() == 1 {
        let ax = fft_axis(axis, 1)?;
        let wanted = n.unwrap_or(a.shape()[ax]);
        check_points(wanted)?;
        if wanted.is_multiple_of(2) && wanted >= 4 {
            let data = a.c_data();
            let half = if data.len() == wanted {
                packed_rfft(&data)
            } else {
                let mut real = data.to_vec();
                real.resize(wanted, 0.0);
                packed_rfft(&real)
            };
            return NdArray::from_vec(scaled(half, norm.factor(wanted, false)), &[wanted / 2 + 1]);
        }
    }
    along(
        &complex_input(a),
        n,
        axis,
        |m| m / 2 + 1,
        |lane| {
            let n = lane.len();
            let half = if n.is_multiple_of(2) && n >= 4 {
                packed_rfft(&lane.iter().map(|z| z.re).collect::<Vec<_>>())
            } else {
                transform(lane, false)[..n / 2 + 1].to_vec()
            };
            scaled(half, norm.factor(n, false))
        },
    )
}

/// The first `n / 2 + 1` frequencies of a real input of even length, from one complex transform of half the length: the
/// even samples are the real parts and the odd ones the imaginary parts, and the two spectra are told apart afterwards.
fn packed_rfft(lane: &[f64]) -> Vec<C> {
    let n = lane.len();
    let m = n / 2;
    let z: Vec<C> = (0..m).map(|k| c(lane[2 * k], lane[2 * k + 1])).collect();
    let zf = dft_vec(z);
    let w = twiddles(n, m + 1);
    let mut out = Vec::with_capacity(m + 1);
    for k in 0..=m {
        let a = zf[k % m];
        let b = conj(zf[(m - k) % m]);
        // even part (a + b) / 2, odd part (a - b) / 2i
        let even = c((a.re + b.re) * 0.5, (a.im + b.im) * 0.5);
        let odd = c((a.im - b.im) * 0.5, -(a.re - b.re) * 0.5);
        let t = mul(odd, w[k]);
        out.push(c(even.re + t.re, even.im + t.im));
    }
    out
}

/// The Hermitian-symmetric full spectrum of length `n` from its first `n / 2 + 1` entries.
fn hermitian_extend(half: &[C], n: usize) -> Vec<C> {
    let mut full = vec![c(0.0, 0.0); n];
    for (k, slot) in full.iter_mut().enumerate() {
        *slot = if k <= n / 2 {
            half.get(k).copied().unwrap_or(c(0.0, 0.0))
        } else {
            conj(half.get(n - k).copied().unwrap_or(c(0.0, 0.0)))
        };
    }
    // the imaginary parts of the zero-frequency and Nyquist terms do not count
    full[0].im = 0.0;
    if n.is_multiple_of(2) {
        full[n / 2].im = 0.0;
    }
    full
}

/// `numpy.fft.irfft(a, n, axis, norm)`: the inverse of [`rfft`], real output of length `n` (default `2 (m - 1)`).
///
/// # Errors
/// `ValueError` for `n < 1`; `AxisError`.
pub fn irfft(a: &NdArray<C>, n: Option<usize>, axis: isize, norm: Norm) -> Result<NdArray<f64>> {
    let ax = fft_axis(axis, a.ndim())?;
    let out_n = n.unwrap_or_else(|| 2 * (a.shape()[ax].max(1) - 1));
    check_points(out_n)?;
    let spectrum = along(
        a,
        Some(out_n / 2 + 1),
        axis,
        |_| out_n,
        |lane| {
            let full = hermitian_extend(lane, out_n);
            scaled(transform(&full, true), norm.factor(out_n, true))
        },
    )?;
    Ok(spectrum.map(|z| z.re))
}

/// `numpy.fft.hfft(a, n, axis, norm)`: the transform of a Hermitian-symmetric signal (real spectrum).
///
/// # Errors
/// `ValueError` for `n < 1`; `AxisError`.
pub fn hfft(a: &NdArray<C>, n: Option<usize>, axis: isize, norm: Norm) -> Result<NdArray<f64>> {
    let ax = fft_axis(axis, a.ndim())?;
    let out_n = n.unwrap_or_else(|| 2 * (a.shape()[ax].max(1) - 1));
    check_points(out_n)?;
    let flipped = match norm {
        Norm::Backward => Norm::Forward,
        Norm::Forward => Norm::Backward,
        Norm::Ortho => Norm::Ortho,
    };
    irfft(&a.map(|&z| conj(z)), Some(out_n), axis, flipped)
}

/// `numpy.fft.ihfft(a, n, axis, norm)`: the inverse of [`hfft`].
///
/// # Errors
/// `ValueError` for `n < 1`; `AxisError`.
pub fn ihfft(a: &NdArray<f64>, n: Option<usize>, axis: isize, norm: Norm) -> Result<NdArray<C>> {
    let flipped = match norm {
        Norm::Backward => Norm::Forward,
        Norm::Forward => Norm::Backward,
        Norm::Ortho => Norm::Ortho,
    };
    Ok(rfft(a, n, axis, flipped)?.map(|&z| conj(z)))
}

fn axes_or_default(ndim: usize, axes: Option<&[isize]>, default: &[isize]) -> Result<Vec<isize>> {
    let list: Vec<isize> = match axes {
        Some(a) => a.to_vec(),
        None if default.is_empty() => (0..ndim).map(|d| isize::try_from(d).unwrap_or(0)).collect(),
        None => default.to_vec(),
    };
    for &a in &list {
        fft_axis(a, ndim)?;
    }
    Ok(list)
}

fn sizes_for(s: Option<&[usize]>, axes: &[isize]) -> Result<Vec<Option<usize>>> {
    match s {
        None => Ok(vec![None; axes.len()]),
        Some(s) if s.len() == axes.len() => Ok(s.iter().map(|&n| Some(n)).collect()),
        Some(_) => Err(NumError::value("Shape and axes have different lengths.")),
    }
}

/// `numpy.fft.fftn(a, s, axes, norm)`: the transform over several axes (all by default), the last one first.
///
/// # Errors
/// `ValueError` for a bad `s` or `n < 1`; `AxisError`.
pub fn fftn<T: FftInput>(
    a: &NdArray<T>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<C>> {
    nd(complex_input(a), s, axes, &[], norm, false)
}

/// `numpy.fft.ifftn(a, s, axes, norm)`.
///
/// # Errors
/// `ValueError` for a bad `s` or `n < 1`; `AxisError`.
pub fn ifftn<T: FftInput>(
    a: &NdArray<T>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<C>> {
    nd(complex_input(a), s, axes, &[], norm, true)
}

/// `numpy.fft.fft2(a, s, axes, norm)`: the transform over the last two axes.
///
/// # Errors
/// `ValueError` for a bad `s` or `n < 1`; `AxisError`.
pub fn fft2<T: FftInput>(
    a: &NdArray<T>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<C>> {
    nd(complex_input(a), s, axes, &[-2, -1], norm, false)
}

/// `numpy.fft.ifft2(a, s, axes, norm)`.
///
/// # Errors
/// `ValueError` for a bad `s` or `n < 1`; `AxisError`.
pub fn ifft2<T: FftInput>(
    a: &NdArray<T>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<C>> {
    nd(complex_input(a), s, axes, &[-2, -1], norm, true)
}

fn nd(
    a: NdArray<C>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    default: &[isize],
    norm: Norm,
    inverse: bool,
) -> Result<NdArray<C>> {
    let axes = match (s, axes) {
        (Some(s), None) if default.is_empty() => (0..s.len())
            .map(|d| a.ndim() as isize - s.len() as isize + d as isize)
            .collect(),
        _ => axes_or_default(a.ndim(), axes, default)?,
    };
    let sizes = sizes_for(s, &axes)?;
    let mut out = a;
    for (&axis, &n) in axes.iter().zip(&sizes).rev() {
        out = transform_axis(&out, n, axis, norm, inverse)?;
    }
    Ok(out)
}

/// `numpy.fft.rfftn(a, s, axes, norm)`: real input; the last axis keeps only its non-negative frequencies.
///
/// # Errors
/// `ValueError` for a bad `s` or `n < 1`; `AxisError`.
pub fn rfftn(
    a: &NdArray<f64>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<C>> {
    rnd(a, s, axes, &[], norm)
}

/// `numpy.fft.rfft2(a, s, axes, norm)`.
///
/// # Errors
/// `ValueError` for a bad `s` or `n < 1`; `AxisError`.
pub fn rfft2(
    a: &NdArray<f64>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<C>> {
    rnd(a, s, axes, &[-2, -1], norm)
}

fn rnd(
    a: &NdArray<f64>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    default: &[isize],
    norm: Norm,
) -> Result<NdArray<C>> {
    let axes = match (s, axes) {
        (Some(s), None) if default.is_empty() => (0..s.len())
            .map(|d| a.ndim() as isize - s.len() as isize + d as isize)
            .collect(),
        _ => axes_or_default(a.ndim(), axes, default)?,
    };
    let sizes = sizes_for(s, &axes)?;
    let last = axes.len() - 1;
    let mut out = rfft(a, sizes[last], axes[last], norm)?;
    for (&axis, &n) in axes[..last].iter().zip(&sizes[..last]).rev() {
        out = fft(&out, n, axis, norm)?;
    }
    Ok(out)
}

/// `numpy.fft.irfftn(a, s, axes, norm)`: the inverse of [`rfftn`]; real output.
///
/// # Errors
/// `ValueError` for a bad `s` or `n < 1`; `AxisError`.
pub fn irfftn(
    a: &NdArray<C>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    irnd(a, s, axes, &[], norm)
}

/// `numpy.fft.irfft2(a, s, axes, norm)`.
///
/// # Errors
/// `ValueError` for a bad `s` or `n < 1`; `AxisError`.
pub fn irfft2(
    a: &NdArray<C>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    irnd(a, s, axes, &[-2, -1], norm)
}

fn irnd(
    a: &NdArray<C>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    default: &[isize],
    norm: Norm,
) -> Result<NdArray<f64>> {
    let axes = match (s, axes) {
        (Some(s), None) if default.is_empty() => (0..s.len())
            .map(|d| a.ndim() as isize - s.len() as isize + d as isize)
            .collect(),
        _ => axes_or_default(a.ndim(), axes, default)?,
    };
    let sizes = sizes_for(s, &axes)?;
    let last = axes.len() - 1;
    let mut out = a.copy();
    for (&axis, &n) in axes[..last].iter().zip(&sizes[..last]) {
        out = ifft(&out, n, axis, norm)?;
    }
    irfft(&out, sizes[last], axes[last], norm)
}

/// `numpy.fft.fftfreq(n, d)`: the sample frequencies `[0, 1, ..., -n/2, ..., -1] / (d n)`.
///
/// # Errors
/// `ZeroDivisionError` for `n = 0`.
pub fn fftfreq(n: usize, d: f64) -> Result<NdArray<f64>> {
    if n == 0 {
        return Err(NumError::new(
            crate::error::ErrorKind::ZeroDivision,
            "float division by zero",
        ));
    }
    let val = 1.0 / (n as f64 * d);
    let half = n.div_ceil(2);
    let ints: Vec<f64> = (0..half)
        .map(|k| k as f64)
        .chain((0..n / 2).map(|k| -((n / 2) as f64) + k as f64))
        .collect();
    Ok(NdArray::from_values(
        ints.into_iter().map(|k| k * val).collect(),
    ))
}

/// `numpy.fft.rfftfreq(n, d)`: the non-negative sample frequencies for [`rfft`].
///
/// # Errors
/// `ZeroDivisionError` for `n = 0`.
pub fn rfftfreq(n: usize, d: f64) -> Result<NdArray<f64>> {
    if n == 0 {
        return Err(NumError::new(
            crate::error::ErrorKind::ZeroDivision,
            "float division by zero",
        ));
    }
    let val = 1.0 / (n as f64 * d);
    Ok(NdArray::from_values(
        (0..=n / 2).map(|k| k as f64 * val).collect(),
    ))
}

/// `numpy.fft.fftshift(x, axes)`: moves the zero frequency to the middle (all axes by default).
///
/// # Errors
/// `AxisError` for an axis out of range.
pub fn fftshift<T: Clone>(x: &NdArray<T>, axes: Option<&[isize]>) -> Result<NdArray<T>> {
    shift(x, axes, |n| isize::try_from(n / 2).unwrap_or(0))
}

/// `numpy.fft.ifftshift(x, axes)`: the inverse of [`fftshift`].
///
/// # Errors
/// `AxisError` for an axis out of range.
pub fn ifftshift<T: Clone>(x: &NdArray<T>, axes: Option<&[isize]>) -> Result<NdArray<T>> {
    shift(x, axes, |n| -isize::try_from(n / 2).unwrap_or(0))
}

fn shift<T: Clone>(
    x: &NdArray<T>,
    axes: Option<&[isize]>,
    by: impl Fn(usize) -> isize,
) -> Result<NdArray<T>> {
    let axes = axes_or_default(x.ndim(), axes, &[])?;
    let mut out = x.copy();
    for axis in axes {
        let ax = fft_axis(axis, x.ndim())?;
        out = crate::roll(&out, by(x.shape()[ax]), Some(axis))?;
    }
    Ok(out)
}
