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
    /// Whether the values are real numbers (a transform of them is conjugate-symmetric and costs about half).
    const REAL: bool;

    /// The value as a complex number.
    fn to_complex(self) -> Complex<f64>;
}

impl FftInput for Complex<f64> {
    const REAL: bool = false;

    fn to_complex(self) -> Complex<f64> {
        self
    }
}

impl<T: Promote<Float = f64>> FftInput for T {
    const REAL: bool = true;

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
fn stockham_into(
    x: &mut [C],
    radix_list: &[usize],
    table: &[C],
    y: &mut [C],
    lanes: usize,
) -> bool {
    // with `lanes` transforms side by side, laid out as `[position][lane]`, one pass does them all: the data runs are `lanes` times
    // as long, and the roots of unity are those of the length of one transform
    let n = x.len() / lanes;
    // `table` holds the roots of unity of the whole length: the stage over `cur` values uses `table[k * s]` for exp(-2 pi i k / cur)
    // `cur` values per sub-transform, `s` interleaved sub-transforms; the data is in `x` on entry to each stage
    let (mut cur, mut s) = (n, 1);
    let mut in_x = true;
    let mut v: Vec<C> = Vec::new();
    for &radix in radix_list {
        let (src, dst): (&[C], &mut [C]) = if in_x { (&*x, &mut *y) } else { (&*y, &mut *x) };
        let m = cur / radix;
        let big = s * lanes;
        if radix == 4 {
            for p in 0..m {
                let (w1, w2, w3) = (table[p * s], table[2 * p * s], table[3 * p * s]);
                let a = &src[p * big..(p + 1) * big];
                let b = &src[(p + m) * big..(p + m + 1) * big];
                let cc = &src[(p + 2 * m) * big..(p + 2 * m + 1) * big];
                let d = &src[(p + 3 * m) * big..(p + 3 * m + 1) * big];
                let (o0, rest) = dst[4 * p * big..(4 * p + 4) * big].split_at_mut(big);
                let (o1, rest) = rest.split_at_mut(big);
                let (o2, o3) = rest.split_at_mut(big);
                for q in 0..big {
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
                let out = &mut dst[radix * p * big..(radix * p + radix) * big];
                let at = |r: usize| &src[(p + r * m) * big..(p + r * m + 1) * big];
                match radix {
                    2 => {
                        let (a, b) = (at(0), at(1));
                        let (o0, o1) = out.split_at_mut(big);
                        for q in 0..big {
                            o0[q] = add(a[q], b[q]);
                            o1[q] = mul(sub(a[q], b[q]), w[1]);
                        }
                    }
                    3 => {
                        let (a, b, cc) = (at(0), at(1), at(2));
                        let (o0, rest) = out.split_at_mut(big);
                        let (o1, o2) = rest.split_at_mut(big);
                        for q in 0..big {
                            let r = dft3(a[q], b[q], cc[q]);
                            o0[q] = r[0];
                            o1[q] = mul(r[1], w[1]);
                            o2[q] = mul(r[2], w[2]);
                        }
                    }
                    _ => {
                        let (a, b, cc, d, e) = (at(0), at(1), at(2), at(3), at(4));
                        let (o0, rest) = out.split_at_mut(big);
                        let (o1, rest) = rest.split_at_mut(big);
                        let (o2, rest) = rest.split_at_mut(big);
                        let (o3, o4) = rest.split_at_mut(big);
                        for q in 0..big {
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
                for q in 0..big {
                    for (r, slot) in v.iter_mut().enumerate() {
                        *slot = src[q + big * (p + r * m)];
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
                        dst[q + big * (radix * p + k)] =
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

/// The butterflies of [`stockham_soa`]: each takes every slice as a parameter of its own, so that the compiler knows they do not
/// overlap (a `&mut` parameter is `noalias`) and needs no runtime checks to vectorise the loop over the `big` elements.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn bfly3(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    cr: &[f64],
    ci: &[f64],
    o0r: &mut [f64],
    o0i: &mut [f64],
    o1r: &mut [f64],
    o1i: &mut [f64],
    o2r: &mut [f64],
    o2i: &mut [f64],
    w1: C,
    w2: C,
    k3: f64,
) {
    let len = ar.len();
    let (ai, br, bi, cr, ci) = (&ai[..len], &br[..len], &bi[..len], &cr[..len], &ci[..len]);
    let (o0r, o0i, o1r, o1i, o2r, o2i) = (
        &mut o0r[..len],
        &mut o0i[..len],
        &mut o1r[..len],
        &mut o1i[..len],
        &mut o2r[..len],
        &mut o2i[..len],
    );
    for q in 0..len {
        let (t_r, t_i) = (br[q] + cr[q], bi[q] + ci[q]);
        let (d_r, d_i) = (br[q] - cr[q], bi[q] - ci[q]);
        let (h_r, h_i) = (ar[q] - t_r * 0.5, ai[q] - t_i * 0.5);
        // times -i, then the scale
        let (rot_r, rot_i) = (d_i * k3, -d_r * k3);
        o0r[q] = ar[q] + t_r;
        o0i[q] = ai[q] + t_i;
        let (x1r, x1i) = (h_r + rot_r, h_i + rot_i);
        o1r[q] = x1r * w1.re - x1i * w1.im;
        o1i[q] = x1r * w1.im + x1i * w1.re;
        let (x2r, x2i) = (h_r - rot_r, h_i - rot_i);
        o2r[q] = x2r * w2.re - x2i * w2.im;
        o2i[q] = x2r * w2.im + x2i * w2.re;
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn bfly5(
    ar: &[f64],
    ai: &[f64],
    br: &[f64],
    bi: &[f64],
    cr: &[f64],
    ci: &[f64],
    dr: &[f64],
    di: &[f64],
    er: &[f64],
    ei: &[f64],
    o0r: &mut [f64],
    o0i: &mut [f64],
    o1r: &mut [f64],
    o1i: &mut [f64],
    o2r: &mut [f64],
    o2i: &mut [f64],
    o3r: &mut [f64],
    o3i: &mut [f64],
    o4r: &mut [f64],
    o4i: &mut [f64],
    w: [C; 5],
    k: [f64; 4],
) {
    let [c1, c2, s1, s2] = k;
    let len = ar.len();
    let (ai, br, bi, cr, ci) = (&ai[..len], &br[..len], &bi[..len], &cr[..len], &ci[..len]);
    let (dr, di, er, ei) = (&dr[..len], &di[..len], &er[..len], &ei[..len]);
    let (o0r, o0i, o1r, o1i, o2r) = (
        &mut o0r[..len],
        &mut o0i[..len],
        &mut o1r[..len],
        &mut o1i[..len],
        &mut o2r[..len],
    );
    let (o2i, o3r, o3i, o4r, o4i) = (
        &mut o2i[..len],
        &mut o3r[..len],
        &mut o3i[..len],
        &mut o4r[..len],
        &mut o4i[..len],
    );
    for q in 0..len {
        let (t1r, t1i) = (br[q] + er[q], bi[q] + ei[q]);
        let (t2r, t2i) = (cr[q] + dr[q], ci[q] + di[q]);
        let (d1r, d1i) = (br[q] - er[q], bi[q] - ei[q]);
        let (d2r, d2i) = (cr[q] - dr[q], ci[q] - di[q]);
        let a1r = ar[q] + (t1r * c1 + t2r * c2);
        let a1i = ai[q] + (t1i * c1 + t2i * c2);
        let a2r = ar[q] + (t1r * c2 + t2r * c1);
        let a2i = ai[q] + (t1i * c2 + t2i * c1);
        // times -i of d1 s1 + d2 s2 and of d1 s2 - d2 s1
        let (u1r, u1i) = (d1r * s1 + d2r * s2, d1i * s1 + d2i * s2);
        let (b1r, b1i) = (u1i, -u1r);
        let (u2r, u2i) = (d1r * s2 - d2r * s1, d1i * s2 - d2i * s1);
        let (b2r, b2i) = (u2i, -u2r);
        o0r[q] = ar[q] + (t1r + t2r);
        o0i[q] = ai[q] + (t1i + t2i);
        let (x1r, x1i) = (a1r + b1r, a1i + b1i);
        o1r[q] = x1r * w[1].re - x1i * w[1].im;
        o1i[q] = x1r * w[1].im + x1i * w[1].re;
        let (x2r, x2i) = (a2r + b2r, a2i + b2i);
        o2r[q] = x2r * w[2].re - x2i * w[2].im;
        o2i[q] = x2r * w[2].im + x2i * w[2].re;
        let (x3r, x3i) = (a2r - b2r, a2i - b2i);
        o3r[q] = x3r * w[3].re - x3i * w[3].im;
        o3i[q] = x3r * w[3].im + x3i * w[3].re;
        let (x4r, x4i) = (a1r - b1r, a1i - b1i);
        o4r[q] = x4r * w[4].re - x4i * w[4].im;
        o4i[q] = x4r * w[4].im + x4i * w[4].re;
    }
}

/// One radix-2 pass over the `[position][lane]` arrays, all of it in one function (the loop over `p` inside, the loop over the `big`
/// values of a butterfly inline) so that nothing is set up for each butterfly but the slices; `sr`, `si` and `dr`, `di` are separate
/// parameters, so that the compiler knows they do not overlap.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn pass2_soa(
    sr: &[f64],
    si: &[f64],
    dr: &mut [f64],
    di: &mut [f64],
    table: &[C],
    m: usize,
    s: usize,
    big: usize,
) {
    for p in 0..m {
        let w1 = table[p * s];
        let a = p * big;
        let (ar, ai) = (&sr[a..a + big], &si[a..a + big]);
        let b = (p + m) * big;
        let (br, bi) = (&sr[b..b + big], &si[b..b + big]);
        let o = 2 * p * big;
        let (o0r, o1r) = dr[o..o + 2 * big].split_at_mut(big);
        let (o0i, o1i) = di[o..o + 2 * big].split_at_mut(big);
        for q in 0..big {
            o0r[q] = ar[q] + br[q];
            o0i[q] = ai[q] + bi[q];
            let (xr, xi) = (ar[q] - br[q], ai[q] - bi[q]);
            o1r[q] = xr * w1.re - xi * w1.im;
            o1i[q] = xr * w1.im + xi * w1.re;
        }
    }
}

/// One radix-4 pass over the `[position][lane]` arrays, as [`pass2_soa`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn pass4_soa(
    sr: &[f64],
    si: &[f64],
    dr: &mut [f64],
    di: &mut [f64],
    table: &[C],
    m: usize,
    s: usize,
    big: usize,
) {
    for p in 0..m {
        let (w1, w2, w3) = (table[p * s], table[2 * p * s], table[3 * p * s]);
        let a = p * big;
        let (ar, ai) = (&sr[a..a + big], &si[a..a + big]);
        let b = (p + m) * big;
        let (br, bi) = (&sr[b..b + big], &si[b..b + big]);
        let c = (p + 2 * m) * big;
        let (cr, ci) = (&sr[c..c + big], &si[c..c + big]);
        let d = (p + 3 * m) * big;
        let (er, ei) = (&sr[d..d + big], &si[d..d + big]);
        let o = 4 * p * big;
        let (o0r, rest) = dr[o..o + 4 * big].split_at_mut(big);
        let (o1r, rest) = rest.split_at_mut(big);
        let (o2r, o3r) = rest.split_at_mut(big);
        let (o0i, rest) = di[o..o + 4 * big].split_at_mut(big);
        let (o1i, rest) = rest.split_at_mut(big);
        let (o2i, o3i) = rest.split_at_mut(big);
        for q in 0..big {
            let (apc_r, apc_i) = (ar[q] + cr[q], ai[q] + ci[q]);
            let (amc_r, amc_i) = (ar[q] - cr[q], ai[q] - ci[q]);
            let (bpd_r, bpd_i) = (br[q] + er[q], bi[q] + ei[q]);
            let (t_r, t_i) = (br[q] - er[q], bi[q] - ei[q]);
            let (jr, ji) = (-t_i, t_r);
            o0r[q] = apc_r + bpd_r;
            o0i[q] = apc_i + bpd_i;
            let (x1r, x1i) = (amc_r - jr, amc_i - ji);
            o1r[q] = x1r * w1.re - x1i * w1.im;
            o1i[q] = x1r * w1.im + x1i * w1.re;
            let (x2r, x2i) = (apc_r - bpd_r, apc_i - bpd_i);
            o2r[q] = x2r * w2.re - x2i * w2.im;
            o2i[q] = x2r * w2.im + x2i * w2.re;
            let (x3r, x3i) = (amc_r + jr, amc_i + ji);
            o3r[q] = x3r * w3.re - x3i * w3.im;
            o3i[q] = x3r * w3.im + x3i * w3.re;
        }
    }
}

/// The index in the data of the value at `pos` of lane `b` of a tile of eight lanes: the lanes are rows of `n` values when `ROWS` (the
/// transform is along the last axis), else they are adjacent values `inner` apart along the positions.
#[inline(always)]
fn tile_at<const ROWS: bool>(base: usize, n: usize, inner: usize, b: usize, pos: usize) -> usize {
    if ROWS {
        base + b * n + pos
    } else {
        base + pos * inner + b
    }
}

/// Which way [`tile_at`] lays the lanes of a tile out, as a value, for the kernels generic over it.
#[derive(Clone, Copy)]
struct Rows<const ROWS: bool>;

/// The first radix-4 pass of a transform of eight lanes at once, reading the data itself (`buf`, the imaginary parts times `sign`)
/// instead of the tile that a gather would have made, and writing the tile `[position][lane]` the next pass reads. The arithmetic is
/// that of [`pass4_soa`] on the gathered tile.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn first4<const ROWS: bool>(
    _rows: Rows<ROWS>,
    buf: &[C],
    base: usize,
    n: usize,
    inner: usize,
    sign: f64,
    table: &[C],
    yr: &mut [f64],
    yi: &mut [f64],
) {
    const W: usize = 8;
    let m = n / 4;
    for p in 0..m {
        let (w1, w2, w3) = (table[p], table[2 * p], table[3 * p]);
        let o = 4 * p * W;
        let (o0r, rest) = yr[o..o + 4 * W].split_at_mut(W);
        let (o1r, rest) = rest.split_at_mut(W);
        let (o2r, o3r) = rest.split_at_mut(W);
        let (o0i, rest) = yi[o..o + 4 * W].split_at_mut(W);
        let (o1i, rest) = rest.split_at_mut(W);
        let (o2i, o3i) = rest.split_at_mut(W);
        for b in 0..W {
            let at = |pos: usize| buf[tile_at::<ROWS>(base, n, inner, b, pos)];
            let (a, bb, cc, d) = (at(p), at(p + m), at(p + 2 * m), at(p + 3 * m));
            let (ar, ai) = (a.re, a.im * sign);
            let (br, bi) = (bb.re, bb.im * sign);
            let (cr, ci) = (cc.re, cc.im * sign);
            let (er, ei) = (d.re, d.im * sign);
            let (apc_r, apc_i) = (ar + cr, ai + ci);
            let (amc_r, amc_i) = (ar - cr, ai - ci);
            let (bpd_r, bpd_i) = (br + er, bi + ei);
            let (t_r, t_i) = (br - er, bi - ei);
            let (jr, ji) = (-t_i, t_r);
            o0r[b] = apc_r + bpd_r;
            o0i[b] = apc_i + bpd_i;
            let (x1r, x1i) = (amc_r - jr, amc_i - ji);
            o1r[b] = x1r * w1.re - x1i * w1.im;
            o1i[b] = x1r * w1.im + x1i * w1.re;
            let (x2r, x2i) = (apc_r - bpd_r, apc_i - bpd_i);
            o2r[b] = x2r * w2.re - x2i * w2.im;
            o2i[b] = x2r * w2.im + x2i * w2.re;
            let (x3r, x3i) = (amc_r + jr, amc_i + ji);
            o3r[b] = x3r * w3.re - x3i * w3.im;
            o3i[b] = x3r * w3.im + x3i * w3.re;
        }
    }
}

/// As [`first4`] for a radix-2 first pass.
#[inline(never)]
#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
fn first2<const ROWS: bool>(
    _rows: Rows<ROWS>,
    buf: &[C],
    base: usize,
    n: usize,
    inner: usize,
    sign: f64,
    table: &[C],
    yr: &mut [f64],
    yi: &mut [f64],
) {
    const W: usize = 8;
    let m = n / 2;
    for p in 0..m {
        let w1 = table[p];
        let o = 2 * p * W;
        let (o0r, o1r) = yr[o..o + 2 * W].split_at_mut(W);
        let (o0i, o1i) = yi[o..o + 2 * W].split_at_mut(W);
        for b in 0..W {
            let at = |pos: usize| buf[tile_at::<ROWS>(base, n, inner, b, pos)];
            let (a, bb) = (at(p), at(p + m));
            let (ar, ai) = (a.re, a.im * sign);
            let (br, bi) = (bb.re, bb.im * sign);
            o0r[b] = ar + br;
            o0i[b] = ai + bi;
            let (xr, xi) = (ar - br, ai - bi);
            o1r[b] = xr * w1.re - xi * w1.im;
            o1i[b] = xr * w1.im + xi * w1.re;
        }
    }
}

/// How a transformed value goes back into the data: the imaginary part times `sign` (the inverse is the conjugate of the transform of
/// the conjugate), then the factor of the normalisation unless that is one.
#[derive(Clone, Copy)]
struct Out {
    sign: f64,
    factor: f64,
    unit: bool,
}

impl Out {
    #[inline(always)]
    fn put(self, re: f64, im: f64) -> C {
        let im = im * self.sign;
        if self.unit {
            c(re, im)
        } else {
            c(re * self.factor, im * self.factor)
        }
    }
}

/// The last radix-4 pass of a transform of eight lanes at once (one butterfly position, `p = 0`), reading the tile `sr`, `si`
/// (`[position][lane]`) and writing each result into its place in `buf` directly, scaled by `out`, instead of into a tile that a
/// scatter would then copy. The arithmetic is that of [`pass4_soa`] followed by the scatter.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn last4<const ROWS: bool>(
    _rows: Rows<ROWS>,
    sr: &[f64],
    si: &[f64],
    buf: &mut [C],
    base: usize,
    n: usize,
    inner: usize,
    out: Out,
    table: &[C],
) {
    const W: usize = 8;
    let s = n / 4;
    let big = s * W;
    // the twiddles of the only butterfly position, p = 0
    let (w1, w2, w3) = (table[0], table[0], table[0]);
    for qq in 0..s {
        let q = qq * W;
        let (ar, ai) = (&sr[q..q + W], &si[q..q + W]);
        let (br, bi) = (&sr[big + q..big + q + W], &si[big + q..big + q + W]);
        let (cr, ci) = (
            &sr[2 * big + q..2 * big + q + W],
            &si[2 * big + q..2 * big + q + W],
        );
        let (er, ei) = (
            &sr[3 * big + q..3 * big + q + W],
            &si[3 * big + q..3 * big + q + W],
        );
        let mut re = [[0.0_f64; W]; 4];
        let mut im = [[0.0_f64; W]; 4];
        for b in 0..W {
            let (apc_r, apc_i) = (ar[b] + cr[b], ai[b] + ci[b]);
            let (amc_r, amc_i) = (ar[b] - cr[b], ai[b] - ci[b]);
            let (bpd_r, bpd_i) = (br[b] + er[b], bi[b] + ei[b]);
            let (t_r, t_i) = (br[b] - er[b], bi[b] - ei[b]);
            let (jr, ji) = (-t_i, t_r);
            re[0][b] = apc_r + bpd_r;
            im[0][b] = apc_i + bpd_i;
            let (x1r, x1i) = (amc_r - jr, amc_i - ji);
            re[1][b] = x1r * w1.re - x1i * w1.im;
            im[1][b] = x1r * w1.im + x1i * w1.re;
            let (x2r, x2i) = (apc_r - bpd_r, apc_i - bpd_i);
            re[2][b] = x2r * w2.re - x2i * w2.im;
            im[2][b] = x2r * w2.im + x2i * w2.re;
            let (x3r, x3i) = (amc_r + jr, amc_i + ji);
            re[3][b] = x3r * w3.re - x3i * w3.im;
            im[3][b] = x3r * w3.im + x3i * w3.re;
        }
        for k in 0..4 {
            for b in 0..W {
                buf[tile_at::<ROWS>(base, n, inner, b, k * s + qq)] = out.put(re[k][b], im[k][b]);
            }
        }
    }
}

/// As [`last4`] for a radix-2 last pass.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn last2<const ROWS: bool>(
    _rows: Rows<ROWS>,
    sr: &[f64],
    si: &[f64],
    buf: &mut [C],
    base: usize,
    n: usize,
    inner: usize,
    out: Out,
    table: &[C],
) {
    const W: usize = 8;
    let s = n / 2;
    let big = s * W;
    let w1 = table[0];
    for qq in 0..s {
        let q = qq * W;
        let (ar, ai) = (&sr[q..q + W], &si[q..q + W]);
        let (br, bi) = (&sr[big + q..big + q + W], &si[big + q..big + q + W]);
        let mut re = [[0.0_f64; W]; 2];
        let mut im = [[0.0_f64; W]; 2];
        for b in 0..W {
            re[0][b] = ar[b] + br[b];
            im[0][b] = ai[b] + bi[b];
            let (xr, xi) = (ar[b] - br[b], ai[b] - bi[b]);
            re[1][b] = xr * w1.re - xi * w1.im;
            im[1][b] = xr * w1.im + xi * w1.re;
        }
        for k in 0..2 {
            for b in 0..W {
                buf[tile_at::<ROWS>(base, n, inner, b, k * s + qq)] = out.put(re[k][b], im[k][b]);
            }
        }
    }
}

/// [`stockham_into`] on `lanes` transforms side by side with the real and imaginary parts in separate arrays, each laid out as
/// `[position][lane]`: the butterflies are then plain loops over long runs of `f64` with the same operation on every element, which
/// the compiler turns into vector instructions. The arithmetic is that of the version on complex numbers, operation for operation.
/// The result is in `yr`, `yi` if this returns `true`, else in `xr`, `xi`.
fn stockham_soa(
    xr: &mut [f64],
    xi: &mut [f64],
    radix_list: &[usize],
    table: &[C],
    yr: &mut [f64],
    yi: &mut [f64],
    lanes: usize,
) -> bool {
    let n = xr.len() / lanes;
    let (_, _, in_x) = soa_passes(xr, xi, radix_list, table, yr, yi, lanes, (n, 1, true));
    !in_x
}

/// The passes `radix_list` of [`stockham_soa`], from the state `(cur, s, in_x)` that earlier passes left (`(n, 1, true)` at the start;
/// `in_x` says whether the data is in `xr`, `xi`), and the state after them.
#[allow(clippy::too_many_arguments)]
fn soa_passes(
    xr: &mut [f64],
    xi: &mut [f64],
    radix_list: &[usize],
    table: &[C],
    yr: &mut [f64],
    yi: &mut [f64],
    lanes: usize,
    state: (usize, usize, bool),
) -> (usize, usize, bool) {
    let n = xr.len() / lanes;
    let (mut cur, mut s, mut in_x) = state;
    let (k3, c1, c2, s1, s2) = (
        3.0_f64.sqrt() / 2.0,
        (2.0 * std::f64::consts::PI / 5.0).cos(),
        (4.0 * std::f64::consts::PI / 5.0).cos(),
        (2.0 * std::f64::consts::PI / 5.0).sin(),
        (4.0 * std::f64::consts::PI / 5.0).sin(),
    );
    for &radix in radix_list {
        let (sr, si, dr, di): (&[f64], &[f64], &mut [f64], &mut [f64]) = if in_x {
            (&*xr, &*xi, &mut *yr, &mut *yi)
        } else {
            (&*yr, &*yi, &mut *xr, &mut *xi)
        };
        let m = cur / radix;
        let big = s * lanes;
        let roots: Vec<C> = if radix > 5 {
            (0..radix * radix)
                .map(|i| table[(i / radix) * (i % radix) % radix * (n / radix)])
                .collect()
        } else {
            Vec::new()
        };
        if radix == 2 || radix == 4 {
            if radix == 4 {
                pass4_soa(sr, si, dr, di, table, m, s, big);
            } else {
                pass2_soa(sr, si, dr, di, table, m, s, big);
            }
            in_x = !in_x;
            cur = m;
            s *= radix;
            continue;
        }
        for p in 0..m {
            let mut w = [c(1.0, 0.0); 5];
            for (k, slot) in w.iter_mut().enumerate().take(radix.min(5)).skip(1) {
                *slot = table[p * k * s];
            }
            let at = |r: usize| (p + r * m) * big..(p + r * m + 1) * big;
            let out_r = &mut dr[radix * p * big..(radix * p + radix) * big];
            let out_i = &mut di[radix * p * big..(radix * p + radix) * big];
            match radix {
                3 => {
                    let (o0r, rest) = out_r.split_at_mut(big);
                    let (o1r, o2r) = rest.split_at_mut(big);
                    let (o0i, rest) = out_i.split_at_mut(big);
                    let (o1i, o2i) = rest.split_at_mut(big);
                    bfly3(
                        &sr[at(0)],
                        &si[at(0)],
                        &sr[at(1)],
                        &si[at(1)],
                        &sr[at(2)],
                        &si[at(2)],
                        o0r,
                        o0i,
                        o1r,
                        o1i,
                        o2r,
                        o2i,
                        w[1],
                        w[2],
                        k3,
                    );
                }
                5 => {
                    let (o0r, rest) = out_r.split_at_mut(big);
                    let (o1r, rest) = rest.split_at_mut(big);
                    let (o2r, rest) = rest.split_at_mut(big);
                    let (o3r, o4r) = rest.split_at_mut(big);
                    let (o0i, rest) = out_i.split_at_mut(big);
                    let (o1i, rest) = rest.split_at_mut(big);
                    let (o2i, rest) = rest.split_at_mut(big);
                    let (o3i, o4i) = rest.split_at_mut(big);
                    bfly5(
                        &sr[at(0)],
                        &si[at(0)],
                        &sr[at(1)],
                        &si[at(1)],
                        &sr[at(2)],
                        &si[at(2)],
                        &sr[at(3)],
                        &si[at(3)],
                        &sr[at(4)],
                        &si[at(4)],
                        o0r,
                        o0i,
                        o1r,
                        o1i,
                        o2r,
                        o2i,
                        o3r,
                        o3i,
                        o4r,
                        o4i,
                        w,
                        [c1, c2, s1, s2],
                    );
                }
                _ => {
                    // the other radices (7, 11, 13): the sums directly, one position at a time
                    for q in 0..big {
                        let mut vr = [0.0_f64; 13];
                        let mut vi = [0.0_f64; 13];
                        for r in 0..radix {
                            vr[r] = sr[q + big * (p + r * m)];
                            vi[r] = si[q + big * (p + r * m)];
                        }
                        for k in 0..radix {
                            let (mut accr, mut acci) = (0.0, 0.0);
                            for r in 0..radix {
                                let rt = roots[r * radix + k];
                                accr += vr[r] * rt.re - vi[r] * rt.im;
                                acci += vr[r] * rt.im + vi[r] * rt.re;
                            }
                            let (zr, zi) = if k == 0 {
                                (accr, acci)
                            } else {
                                let tw = table[p * k * s];
                                (accr * tw.re - acci * tw.im, accr * tw.im + acci * tw.re)
                            };
                            out_r[q + big * k] = zr;
                            out_i[q + big * k] = zi;
                        }
                    }
                }
            }
        }
        in_x = !in_x;
        cur = m;
        s *= radix;
    }
    (cur, s, in_x)
}

/// [`stockham_into`] with a table and scratch of its own, the result left in `x`.
fn stockham(x: &mut [C], radix_list: &[usize]) {
    let table = twiddles(x.len(), x.len());
    let mut y = vec![c(0.0, 0.0); x.len()];
    if stockham_into(x, radix_list, &table, &mut y, 1) {
        x.copy_from_slice(&y);
    }
}

/// The transform of an owned vector of a smooth length, without copying the result back.
fn stockham_owned(mut x: Vec<C>, radix_list: &[usize]) -> Vec<C> {
    let table = twiddles(x.len(), x.len());
    let mut y = vec![c(0.0, 0.0); x.len()];
    if stockham_into(&mut x, radix_list, &table, &mut y, 1) {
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
    // a large prime factor makes the splitting expensive (a Bluestein transform for each of the pieces): one convolution of the
    // whole length costs less
    let (mut rest, mut largest) = (n, p);
    while rest > 1 {
        let q = smallest_factor(rest);
        largest = largest.max(q);
        rest /= q;
    }
    if largest > 64 {
        return bluestein(input);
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

/// What Bluestein's algorithm needs for one length: the chirp, the length of the convolution (the next number of the form
/// 2^a 3^b 5^c not below 2n - 1), and the transform of the chirp's kernel, which does not depend on the data.
struct BluesteinPlan {
    m: usize,
    chirp: Vec<C>,
    kernel: Vec<C>,
    radices: Vec<usize>,
}

thread_local! {
    /// The plans made so far, for the lengths that come again and again.
    static BLUESTEIN: RefCell<Vec<(usize, Rc<BluesteinPlan>)>> = const { RefCell::new(Vec::new()) };
}

fn bluestein_plan(n: usize) -> Rc<BluesteinPlan> {
    BLUESTEIN.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((_, plan)) = cache.iter().find(|(len, _)| *len == n) {
            return Rc::clone(plan);
        }
        let mut m = 2 * n - 1;
        let list = loop {
            if let Some(list) = radices(m)
                && list.iter().all(|&r| r <= 5)
            {
                break list;
            }
            m += 1;
        };
        let chirp: Vec<C> = (0..n).map(|k| twiddle_half((k * k) % (2 * n), n)).collect();
        let mut kernel = vec![c(0.0, 0.0); m];
        kernel[0] = conj(chirp[0]);
        for k in 1..n {
            kernel[k] = conj(chirp[k]);
            kernel[m - k] = conj(chirp[k]);
        }
        stockham(&mut kernel, &list);
        let plan = Rc::new(BluesteinPlan {
            m,
            chirp,
            kernel,
            radices: list,
        });
        if cache.len() >= 8 {
            cache.remove(0);
        }
        cache.push((n, Rc::clone(&plan)));
        plan
    })
}

/// Bluestein's algorithm: a transform of any length from a convolution of a length with small prime factors.
fn bluestein(input: &[C]) -> Vec<C> {
    let n = input.len();
    let plan = bluestein_plan(n);
    let m = plan.m;
    let mut a = vec![c(0.0, 0.0); m];
    for k in 0..n {
        a[k] = mul(input[k], plan.chirp[k]);
    }
    stockham(&mut a, &plan.radices);
    // the product with the transform of the kernel, conjugated: the inverse transform is the forward one of the conjugate
    for (z, &w) in a.iter_mut().zip(&plan.kernel) {
        *z = conj(mul(*z, w));
    }
    stockham(&mut a, &plan.radices);
    (0..n)
        .map(|k| mul(conj(a[k]), plan.chirp[k]))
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
    a: NdArray<C>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
    inverse: bool,
) -> Result<NdArray<C>> {
    let ax = fft_axis(axis, a.ndim())?;
    if n.is_none_or(|m| m == a.shape()[ax])
        && a.shape()[ax] >= 2
        && radices(a.shape()[ax]).is_some()
    {
        let shape = a.shape().to_vec();
        let mut buf = a.into_data().into_parts().0;
        // the length was checked above
        lanes_in_place(&mut buf, &shape, ax, norm, inverse);
        return NdArray::from_vec(buf, &shape);
    }
    along(
        &a,
        n,
        axis,
        |m| m,
        |lane| scaled(transform(lane, inverse), norm.factor(lane.len(), inverse)),
    )
}

/// The transforms of the lanes along `ax` of the C-order data `buf` of the given shape, in place, when their length has no prime factor
/// above 13; `None` (and `buf` untouched) otherwise. One lane (a vector) goes through [`stockham`] in place. Several: the array stays
/// in its own layout and a few lanes at a time (a tile) are gathered, as separate real and imaginary parts laid out
/// `[position][lane]`, and transformed together by [`stockham_soa`], with one table and one scratch buffer for all the tiles. Along the
/// last axis the gather reads consecutive rows; along another axis it copies runs of contiguous elements and needs no transpose.
fn lanes_in_place(
    buf: &mut [C],
    shape: &[usize],
    ax: usize,
    norm: Norm,
    inverse: bool,
) -> Option<()> {
    /// The lanes in a tile.
    const TILE: usize = 8;
    let n = shape[ax];
    let list = if n >= 2 { radices(n)? } else { return None };
    let outer: usize = shape[..ax].iter().product();
    let inner: usize = shape[ax + 1..].iter().product();
    let factor = norm.factor(n, inverse);
    let unit = (factor - 1.0).abs() < f64::EPSILON;
    // the sign of the imaginary part going in and out: the inverse is the conjugate of the transform of the conjugate
    let sign = if inverse { -1.0 } else { 1.0 };
    let lane_count = outer * inner;
    if lane_count == 1 {
        if inverse {
            buf.iter_mut().for_each(|z| *z = conj(*z));
        }
        stockham(buf, &list);
        for z in buf.iter_mut() {
            let v = if inverse { conj(*z) } else { *z };
            *z = if unit {
                v
            } else {
                c(v.re * factor, v.im * factor)
            };
        }
        return Some(());
    }
    let table = twiddles(n, n);
    let width = TILE.min(lane_count);
    let (mut xr, mut xi) = (vec![0.0; width * n], vec![0.0; width * n]);
    let (mut yr, mut yi) = (vec![0.0; width * n], vec![0.0; width * n]);
    let run =
        |xr: &mut Vec<f64>, xi: &mut Vec<f64>, yr: &mut Vec<f64>, yi: &mut Vec<f64>, w: usize| {
            let len = n * w;
            let in_y = stockham_soa(
                &mut xr[..len],
                &mut xi[..len],
                &list,
                &table,
                &mut yr[..len],
                &mut yi[..len],
                w,
            );
            if in_y {
                xr[..len].copy_from_slice(&yr[..len]);
                xi[..len].copy_from_slice(&yi[..len]);
            }
        };
    // a full tile whose first and last passes are of radix 2 or 4 (and which has others between them, or at least two passes) is done
    // with the first pass reading the data and the last writing it, in place of a gather and a scatter
    let first = list[0];
    let last = list[list.len() - 1];
    let fusable = list.len() >= 2 && matches!(first, 2 | 4) && matches!(last, 2 | 4);
    let out = Out { sign, factor, unit };
    let fused = |buf: &mut [C],
                 xr: &mut Vec<f64>,
                 xi: &mut Vec<f64>,
                 yr: &mut Vec<f64>,
                 yi: &mut Vec<f64>,
                 rows: bool,
                 base: usize,
                 inner: usize| {
        let len = n * TILE;
        let (a, b) = (&mut yr[..len], &mut yi[..len]);
        match (rows, first) {
            (true, 4) => first4(Rows::<true>, buf, base, n, inner, sign, &table, a, b),
            (true, _) => first2(Rows::<true>, buf, base, n, inner, sign, &table, a, b),
            (false, 4) => first4(Rows::<false>, buf, base, n, inner, sign, &table, a, b),
            (false, _) => first2(Rows::<false>, buf, base, n, inner, sign, &table, a, b),
        }
        // the data is now in y
        let (_, _, in_x) = soa_passes(
            &mut xr[..len],
            &mut xi[..len],
            &list[1..list.len() - 1],
            &table,
            &mut yr[..len],
            &mut yi[..len],
            TILE,
            (n / first, first, false),
        );
        let (sr, si) = if in_x {
            (&xr[..len], &xi[..len])
        } else {
            (&yr[..len], &yi[..len])
        };
        match (rows, last) {
            (true, 4) => last4(Rows::<true>, sr, si, buf, base, n, inner, out, &table),
            (true, _) => last2(Rows::<true>, sr, si, buf, base, n, inner, out, &table),
            (false, 4) => last4(Rows::<false>, sr, si, buf, base, n, inner, out, &table),
            (false, _) => last2(Rows::<false>, sr, si, buf, base, n, inner, out, &table),
        }
    };
    let scale_out = |re: f64, im: f64| -> C {
        let (re, im) = (re, im * sign);
        if unit {
            c(re, im)
        } else {
            c(re * factor, im * factor)
        }
    };
    if inner == 1 {
        let rows = buf.len() / n;
        let mut r0 = 0;
        while r0 < rows {
            let w = TILE.min(rows - r0);
            if fusable && w == TILE {
                fused(buf, &mut xr, &mut xi, &mut yr, &mut yi, true, r0 * n, 1);
                r0 += w;
                continue;
            }
            // for long rows, blocks of eight positions: each row gives eight consecutive values and the tile is written in one run of
            // `8 * w` values, instead of every row walking the whole tile with a stride of `w` (the same cache lines again and again,
            // and the same cache sets for lengths that are a power of two)
            let block = if n >= 512 { 8 } else { n };
            let mut i0 = 0;
            while i0 < n {
                let i1 = (i0 + block).min(n);
                for b in 0..w {
                    let row = &buf[(r0 + b) * n + i0..(r0 + b) * n + i1];
                    for (d, v) in row.iter().enumerate() {
                        xr[(i0 + d) * w + b] = v.re;
                        xi[(i0 + d) * w + b] = v.im * sign;
                    }
                }
                i0 = i1;
            }
            run(&mut xr, &mut xi, &mut yr, &mut yi, w);
            let mut i0 = 0;
            while i0 < n {
                let i1 = (i0 + block).min(n);
                for b in 0..w {
                    let row = &mut buf[(r0 + b) * n + i0..(r0 + b) * n + i1];
                    for (d, v) in row.iter_mut().enumerate() {
                        *v = scale_out(xr[(i0 + d) * w + b], xi[(i0 + d) * w + b]);
                    }
                }
                i0 = i1;
            }
            r0 += w;
        }
    } else {
        for o in 0..outer {
            let base = o * n * inner;
            let mut j0 = 0;
            while j0 < inner {
                let w = TILE.min(inner - j0);
                if fusable && w == TILE {
                    fused(
                        buf,
                        &mut xr,
                        &mut xi,
                        &mut yr,
                        &mut yi,
                        false,
                        base + j0,
                        inner,
                    );
                    j0 += w;
                    continue;
                }
                for i in 0..n {
                    let src = base + i * inner + j0;
                    for (b, v) in buf[src..src + w].iter().enumerate() {
                        xr[i * w + b] = v.re;
                        xi[i * w + b] = v.im * sign;
                    }
                }
                run(&mut xr, &mut xi, &mut yr, &mut yi, w);
                for i in 0..n {
                    let dst = base + i * inner + j0;
                    for (b, v) in buf[dst..dst + w].iter_mut().enumerate() {
                        *v = scale_out(xr[i * w + b], xi[i * w + b]);
                    }
                }
                j0 += w;
            }
        }
    }
    Some(())
}

/// The transforms of `a` along the axes of `plan` in order (an axis with the length it has, or cut or padded to `n`), forward or
/// inverse. When every axis has a smooth length they are done one after the other in place on one copy of the data; otherwise one
/// axis at a time.
fn transform_axes(
    a: NdArray<C>,
    plan: &[(isize, Option<usize>)],
    norm: Norm,
    inverse: bool,
) -> Result<NdArray<C>> {
    let shape = a.shape().to_vec();
    let mut resolved = Vec::with_capacity(plan.len());
    let mut in_place = !plan.is_empty();
    for &(axis, n) in plan {
        let ax = fft_axis(axis, shape.len())?;
        if n.is_some_and(|m| m != shape[ax]) || shape[ax] < 2 || radices(shape[ax]).is_none() {
            in_place = false;
        }
        resolved.push(ax);
    }
    if in_place {
        let mut buf = a.into_data().into_parts().0;
        for &ax in &resolved {
            // the lengths were checked above
            lanes_in_place(&mut buf, &shape, ax, norm, inverse);
        }
        return NdArray::from_vec(buf, &shape);
    }
    let mut out = a;
    for &(axis, n) in plan {
        out = transform_axis(out, n, axis, norm, inverse)?;
    }
    Ok(out)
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
    if T::REAL
        && let Some(done) = real_input_fft(a, n, axis, norm)
    {
        return done;
    }
    transform_axis(complex_input(a), n, axis, norm, false)
}

/// The forward transform of real input along one axis: the real transform (about half the work) and the conjugate-symmetric half
/// filled in. `None` where the real transform has no advantage (odd or tiny lengths) or the arguments are wrong, which the general
/// path then reports.
fn real_input_fft<T: FftInput>(
    a: &NdArray<T>,
    n: Option<usize>,
    axis: isize,
    norm: Norm,
) -> Option<Result<NdArray<C>>> {
    // of a single line only: the lanes of an array go through the batched complex kernel, which is faster than the real transform and
    // the completion for lengths this short
    if a.ndim() != 1 {
        return None;
    }
    let ax = fft_axis(axis, a.ndim()).ok()?;
    let wanted = n.unwrap_or(a.shape()[ax]);
    if wanted < 4 || !wanted.is_multiple_of(2) {
        return None;
    }
    let real = a.map(|v| v.to_complex().re);
    Some(rfft(&real, n, axis, norm).and_then(|half| hermitian_complete(&half, wanted, ax, &[])))
}

/// For each position (in C order) in a block of the axes `dims`, which are the array's axes from `first_axis` on, the position with
/// the index of every axis in `negate` negated.
fn partner_lines(dims: &[usize], negate: &[usize], first_axis: usize) -> Vec<usize> {
    let mut out = vec![0];
    for (d, &len) in dims.iter().enumerate() {
        let flip = negate.contains(&(first_axis + d));
        out = out
            .iter()
            .flat_map(|&code| {
                (0..len).map(move |i| code * len + if flip { (len - i) % len } else { i })
            })
            .collect();
    }
    out
}

/// The full spectrum of `full_len` points along `axis` from the `full_len / 2 + 1` non-negative frequencies `half` of real data: the
/// frequency `k` beyond them is the conjugate of the frequency `full_len - k`, taken (in a transform over several axes) at the
/// negated index of each axis in `negate`.
fn hermitian_complete(
    half: &NdArray<C>,
    full_len: usize,
    axis: usize,
    negate: &[usize],
) -> Result<NdArray<C>> {
    let shape = half.shape().to_vec();
    let h = shape[axis];
    let data = half.c_data();
    let inner: usize = shape[axis + 1..].iter().product();
    let outer: usize = shape[..axis].iter().product();
    let mut out_shape = shape.clone();
    out_shape[axis] = full_len;
    if inner == 1 {
        // the axis is the innermost: each line is its half followed by the conjugate of the partner line read backwards
        let partners = partner_lines(&shape[..axis], negate, 0);
        let mut out = Vec::with_capacity(outer * full_len);
        for (o, &po) in partners.iter().enumerate() {
            out.extend_from_slice(&data[o * h..(o + 1) * h]);
            // the frequencies h .. full_len are the conjugates of those at full_len - h down to 1
            let partner = &data[po * h + 1..po * h + full_len - h + 1];
            out.extend(partner.iter().rev().map(|&z| conj(z)));
        }
        return NdArray::from_vec(out, &out_shape);
    }
    let mut out = vec![c(0.0, 0.0); outer * full_len * inner];
    // the partner of each line position among the lines before the axis and among those after it, worked out once
    let partner_before = partner_lines(&shape[..axis], negate, 0);
    let partner_after = partner_lines(&shape[axis + 1..], negate, axis + 1);
    for (o, &po) in partner_before.iter().enumerate() {
        for (i, &pi) in partner_after.iter().enumerate() {
            let (base, partner) = (o * h * inner + i, po * h * inner + pi);
            let out_base = o * full_len * inner + i;
            for k in 0..h {
                out[out_base + k * inner] = data[base + k * inner];
            }
            for k in h..full_len {
                let z = data[partner + (full_len - k) * inner];
                out[out_base + k * inner] = c(z.re, -z.im);
            }
        }
    }
    NdArray::from_vec(out, &out_shape)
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
    transform_axis(complex_input(a), n, axis, norm, true)
}

/// `numpy.fft.rfft(a, n, axis, norm)`: the transform of real input, only the `n / 2 + 1` non-negative frequencies.
///
/// # Errors
/// `ValueError` for `n < 1`; `AxisError`.
pub fn rfft(a: &NdArray<f64>, n: Option<usize>, axis: isize, norm: Norm) -> Result<NdArray<C>> {
    if a.ndim() > 1
        && let Ok(ax) = fft_axis(axis, a.ndim())
        && ax == a.ndim() - 1
        && n.is_none_or(|m| m == a.shape()[ax])
        && let Some(done) = rfft_rows(a, norm)
    {
        return done;
    }
    // another axis: the lanes made rows by a transposed copy, which costs less than the generic lane-by-lane path
    if a.ndim() > 1
        && let Ok(ax) = fft_axis(axis, a.ndim())
        && ax + 1 < a.ndim()
        && n.is_none_or(|m| m == a.shape()[ax])
        && a.shape()[ax] >= 4
        && a.shape()[ax].is_multiple_of(2)
        && a.size() >= 1 << 14
        && let Ok(moved) = crate::manipulation::moveaxis(a, &[ax as isize], &[-1])
        && let Some(done) = rfft_rows(&moved, norm)
    {
        let rows = done?;
        let back = crate::manipulation::moveaxis(&rows, &[-1], &[ax as isize])?;
        return Ok(back);
    }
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

/// [`rfft`] of every lane of an array along its last axis, for an even length whose half is smooth: the packed algorithm of
/// [`packed_rfft`] with one table and one scratch buffer for all the lanes and no allocation per lane.
fn rfft_rows(a: &NdArray<f64>, norm: Norm) -> Option<Result<NdArray<C>>> {
    const W: usize = 8;
    let n = *a.shape().last()?;
    if n < 4 || !n.is_multiple_of(2) {
        return None;
    }
    let m = n / 2;
    let list = radices(m)?;
    let data = a.c_data();
    let table = twiddles(m, m);
    let w = twiddles(n, m + 1);
    let factor = norm.factor(n, false);
    let unit = (factor - 1.0).abs() < f64::EPSILON;
    let rows = data.len() / n;
    // appended to in the order of the rows: no pass over a zeroed output first
    let mut out: Vec<C> = Vec::with_capacity(rows * (m + 1));
    let tiles = rows / W;
    if tiles > 0 {
        let (mut xr, mut xi) = (vec![0.0; W * m], vec![0.0; W * m]);
        let (mut yr, mut yi) = (vec![0.0; W * m], vec![0.0; W * m]);
        let mut tile_out = vec![c(0.0, 0.0); W * (m + 1)];
        for t in 0..tiles {
            let r0 = t * W;
            // the even samples of each row as real parts and the odd ones as imaginary parts, in the tile [position][lane]
            let mut k0 = 0;
            while k0 < m {
                let k1 = (k0 + 8).min(m);
                for b in 0..W {
                    let row = &data[(r0 + b) * n + 2 * k0..(r0 + b) * n + 2 * k1];
                    for d in 0..k1 - k0 {
                        xr[(k0 + d) * W + b] = row[2 * d];
                        xi[(k0 + d) * W + b] = row[2 * d + 1];
                    }
                }
                k0 = k1;
            }
            let in_y = stockham_soa(&mut xr, &mut xi, &list, &table, &mut yr, &mut yi, W);
            let (zr, zi) = if in_y { (&yr, &yi) } else { (&xr, &xi) };
            // the spectra of the even and of the odd samples told apart, for the eight rows at once
            for k in 0..=m {
                let (k1, k2) = (k % m, (m - k) % m);
                let (xr_k, xi_k) = (&zr[k1 * W..k1 * W + W], &zi[k1 * W..k1 * W + W]);
                let (yr_k, yi_k) = (&zr[k2 * W..k2 * W + W], &zi[k2 * W..k2 * W + W]);
                let wk = w[k];
                let mut vr = [0.0_f64; W];
                let mut vi = [0.0_f64; W];
                for b in 0..W {
                    // x = z[k], y = conj(z[m - k]); even part (x + y) / 2, odd part (x - y) / 2i
                    let (xre, xim, yre, yim) = (xr_k[b], xi_k[b], yr_k[b], -yi_k[b]);
                    let even = c((xre + yre) * 0.5, (xim + yim) * 0.5);
                    let odd = c((xim - yim) * 0.5, -(xre - yre) * 0.5);
                    let tw = mul(odd, wk);
                    vr[b] = even.re + tw.re;
                    vi[b] = even.im + tw.im;
                }
                for b in 0..W {
                    tile_out[b * (m + 1) + k] = if unit {
                        c(vr[b], vi[b])
                    } else {
                        c(vr[b] * factor, vi[b] * factor)
                    };
                }
            }
            out.extend_from_slice(&tile_out);
        }
    }
    // the rows after the full tiles, one at a time
    let mut scratch = vec![c(0.0, 0.0); m];
    let mut z = vec![c(0.0, 0.0); m];
    for r in tiles * W..rows {
        let lane = &data[r * n..(r + 1) * n];
        for (k, slot) in z.iter_mut().enumerate() {
            *slot = c(lane[2 * k], lane[2 * k + 1]);
        }
        if stockham_into(&mut z, &list, &table, &mut scratch, 1) {
            z.copy_from_slice(&scratch);
        }
        for k in 0..=m {
            let x = z[k % m];
            let y = conj(z[(m - k) % m]);
            // even part (x + y) / 2, odd part (x - y) / 2i
            let even = c((x.re + y.re) * 0.5, (x.im + y.im) * 0.5);
            let odd = c((x.im - y.im) * 0.5, -(x.re - y.re) * 0.5);
            let t = mul(odd, w[k]);
            let v = c(even.re + t.re, even.im + t.im);
            out.push(if unit {
                v
            } else {
                c(v.re * factor, v.im * factor)
            });
        }
    }
    let mut shape = a.shape().to_vec();
    *shape.last_mut()? = m + 1;
    Some(NdArray::from_vec(out, &shape))
}

/// The first `n / 2 + 1` frequencies of a real input of even length, from one complex transform of half the length: the
/// even samples are the real parts and the odd ones the imaginary parts, and the two spectra are told apart afterwards.
fn packed_rfft(lane: &[f64]) -> Vec<C> {
    let n = lane.len();
    let m = n / 2;
    let z: Vec<C> = (0..m).map(|k| c(lane[2 * k], lane[2 * k + 1])).collect();
    let zf = dft_vec(z);
    let w = twiddles(n, m + 1);
    // the terms k and m - k use the same two values of `zf`: both are made in one pass, from the ends towards the middle
    let term = |a: C, b: C, w: C| -> C {
        let b = conj(b);
        // even part (a + b) / 2, odd part (a - b) / 2i
        let even = c((a.re + b.re) * 0.5, (a.im + b.im) * 0.5);
        let odd = c((a.im - b.im) * 0.5, -(a.re - b.re) * 0.5);
        let t = mul(odd, w);
        c(even.re + t.re, even.im + t.im)
    };
    let mut out = vec![c(0.0, 0.0); m + 1];
    out[0] = term(zf[0], zf[0], w[0]);
    out[m] = term(zf[0], zf[0], w[m]);
    for k in 1..=m / 2 {
        let (a, b) = (zf[k], zf[m - k]);
        out[k] = term(a, b, w[k]);
        out[m - k] = term(b, a, w[m - k]);
    }
    out
}

/// The real signal of even length `n` whose first `n / 2 + 1` frequencies are `half` (the imaginary parts of the zero-frequency and
/// Nyquist terms do not count), from one complex transform of half the length: the inverse of [`packed_rfft`]. The values are
/// those of the unnormalised inverse transform of length `n`.
fn packed_irfft(half: &[C], n: usize) -> Vec<f64> {
    let m = n / 2;
    let w = twiddles(n, m + 1);
    let get = |k: usize| -> C {
        let v = half.get(k).copied().unwrap_or(c(0.0, 0.0));
        if k == 0 || k == m { c(v.re, 0.0) } else { v }
    };
    // the terms k and m - k use the same two values of the spectrum: both are made in one pass
    let term = |x: C, y: C, w: C| -> C {
        let y = conj(y);
        let even = c((x.re + y.re) * 0.5, (x.im + y.im) * 0.5);
        // odd part (x - y) conj(w) / 2
        let odd = mul(c((x.re - y.re) * 0.5, (x.im - y.im) * 0.5), conj(w));
        // the transform of the even samples plus i times that of the odd ones; the inverse is taken as the conjugate of the
        // transform of the conjugate
        conj(c(even.re - odd.im, even.im + odd.re))
    };
    let mut z = vec![c(0.0, 0.0); m];
    z[0] = term(get(0), get(m), w[0]);
    for k in 1..=m / 2 {
        let (x, y) = (get(k), get(m - k));
        z[k] = term(x, y, w[k]);
        z[m - k] = term(y, x, w[m - k]);
    }
    let raw = dft_vec(z);
    let mut out = Vec::with_capacity(n);
    for v in raw {
        let v = conj(v);
        out.push(2.0 * v.re);
        out.push(2.0 * v.im);
    }
    out
}

/// [`irfft`] of an array of more than one dimension along its last axis, for an even output length `n >= 4` whose half has a smooth
/// length and input rows of exactly `n / 2 + 1` values: full tiles of eight rows through the lane passes (the arithmetic of
/// [`packed_irfft`], operation for operation), the other rows one at a time. `None` where this does not apply.
fn irfft_rows(a: &NdArray<C>, n: usize, norm: Norm) -> Option<Result<NdArray<f64>>> {
    const W: usize = 8;
    let m = n / 2;
    if n < 4 || !n.is_multiple_of(2) || a.ndim() < 2 || *a.shape().last()? != m + 1 {
        return None;
    }
    let list = radices(m)?;
    let half = a.c_data();
    let table = twiddles(m, m);
    let w = twiddles(n, m + 1);
    let factor = norm.factor(n, true);
    let unit = (factor - 1.0).abs() < f64::EPSILON;
    let rows = half.len() / (m + 1);
    let mut out: Vec<f64> = Vec::with_capacity(rows * n);
    let tiles = rows / W;
    // the zero-frequency and Nyquist terms count only by their real parts
    let get = |row: usize, k: usize| -> C {
        let v = half[row * (m + 1) + k];
        if k == 0 || k == m { c(v.re, 0.0) } else { v }
    };
    if tiles > 0 {
        let (mut xr, mut xi) = (vec![0.0; W * m], vec![0.0; W * m]);
        let (mut yr, mut yi) = (vec![0.0; W * m], vec![0.0; W * m]);
        let mut tile_out = vec![0.0; W * n];
        for t in 0..tiles {
            let r0 = t * W;
            // the transform of the even samples plus i times that of the odd ones, from the frequencies k and m - k; the inverse is
            // taken as the conjugate of the transform of the conjugate
            for k in 0..m {
                let wk = conj(w[k]);
                for b in 0..W {
                    let x = get(r0 + b, k);
                    let y = conj(get(r0 + b, m - k));
                    let even = c((x.re + y.re) * 0.5, (x.im + y.im) * 0.5);
                    let odd = mul(c((x.re - y.re) * 0.5, (x.im - y.im) * 0.5), wk);
                    let z = conj(c(even.re - odd.im, even.im + odd.re));
                    xr[k * W + b] = z.re;
                    xi[k * W + b] = z.im;
                }
            }
            let in_y = stockham_soa(&mut xr, &mut xi, &list, &table, &mut yr, &mut yi, W);
            let (zr, zi) = if in_y { (&yr, &yi) } else { (&xr, &xi) };
            for k in 0..m {
                for b in 0..W {
                    // conj of the transform, twice the real and the imaginary part: the samples 2k and 2k + 1
                    let (re, im) = (2.0 * zr[k * W + b], 2.0 * -zi[k * W + b]);
                    let at = b * n + 2 * k;
                    tile_out[at] = if unit { re } else { re * factor };
                    tile_out[at + 1] = if unit { im } else { im * factor };
                }
            }
            out.extend_from_slice(&tile_out);
        }
    }
    for r in tiles * W..rows {
        let lane = &half[r * (m + 1)..(r + 1) * (m + 1)];
        let samples = packed_irfft(lane, n);
        out.extend(samples.iter().map(|&v| if unit { v } else { v * factor }));
    }
    let mut shape = a.shape().to_vec();
    *shape.last_mut()? = n;
    Some(NdArray::from_vec(out, &shape))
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
    if ax + 1 == a.ndim()
        && let Some(done) = irfft_rows(a, out_n, norm)
    {
        return done;
    }
    if a.ndim() == 1 && out_n >= 4 && out_n.is_multiple_of(2) {
        // the frequencies the signal does not have count as zero, those beyond its length not at all
        let mut samples = packed_irfft(&a.c_data(), out_n);
        let factor = norm.factor(out_n, true);
        if (factor - 1.0).abs() >= f64::EPSILON {
            samples.iter_mut().for_each(|v| *v *= factor);
        }
        return NdArray::from_vec(samples, &[out_n]);
    }
    let spectrum = along(
        a,
        Some(out_n / 2 + 1),
        axis,
        |_| out_n,
        |lane| {
            if out_n >= 4 && out_n.is_multiple_of(2) {
                let samples = packed_irfft(lane, out_n)
                    .into_iter()
                    .map(|v| c(v, 0.0))
                    .collect();
                return scaled(samples, norm.factor(out_n, true));
            }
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
    if T::REAL
        && let Some(done) = real_input_fftn(a, s, axes, &[], norm)
    {
        return done;
    }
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
    if T::REAL
        && let Some(done) = real_input_fftn(a, s, axes, &[-2, -1], norm)
    {
        return done;
    }
    nd(complex_input(a), s, axes, &[-2, -1], norm, false)
}

/// [`real_input_fft`] for the transform over several axes: the real transform over them (the last of the axes is the real one) and
/// the full spectrum from its non-negative half. `None` as there.
fn real_input_fftn<T: FftInput>(
    a: &NdArray<T>,
    s: Option<&[usize]>,
    axes: Option<&[isize]>,
    default: &[isize],
    norm: Norm,
) -> Option<Result<NdArray<C>>> {
    let ndim = a.ndim();
    // below about 2^18 values the full complex transform is as fast (the completion and the odd-width lanes cost what the real
    // transform saves)
    if a.shape().iter().product::<usize>() < 1 << 12 {
        return None;
    }
    let resolved = match (s, axes) {
        (Some(s), None) if default.is_empty() => (0..s.len())
            .map(|d| ndim as isize - s.len() as isize + d as isize)
            .collect(),
        _ => axes_or_default(ndim, axes, default).ok()?,
    };
    let sizes = sizes_for(s, &resolved).ok()?;
    let positions: Vec<usize> = resolved
        .iter()
        .map(|&ax| fft_axis(ax, ndim).ok())
        .collect::<Option<_>>()?;
    let last = positions.len().checked_sub(1)?;
    // with more axes the transforms over the others run on lanes of an odd width (the half spectrum), which the tiles handle worse
    // than the full complex transform
    if positions.len() > 2 {
        return None;
    }
    let mut distinct = positions.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() != positions.len() {
        return None;
    }
    let wanted = sizes[last].unwrap_or(a.shape()[positions[last]]);
    if wanted < 4 || !wanted.is_multiple_of(2) {
        return None;
    }
    let real = a.map(|v| v.to_complex().re);
    let half = match rnd(&real, s, axes, default, norm) {
        Ok(half) => half,
        Err(e) => return Some(Err(e)),
    };
    Some(hermitian_complete(
        &half,
        wanted,
        positions[last],
        &positions[..last],
    ))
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
    let plan: Vec<(isize, Option<usize>)> = axes
        .iter()
        .zip(&sizes)
        .rev()
        .map(|(&axis, &n)| (axis, n))
        .collect();
    transform_axes(a, &plan, norm, inverse)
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
    let out = rfft(a, sizes[last], axes[last], norm)?;
    let plan: Vec<(isize, Option<usize>)> = axes[..last]
        .iter()
        .zip(&sizes[..last])
        .rev()
        .map(|(&axis, &n)| (axis, n))
        .collect();
    transform_axes(out, &plan, norm, false)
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
    let mut shifts = vec![0; x.ndim()];
    for axis in axes {
        let ax = fft_axis(axis, x.ndim())?;
        // an axis named twice is shifted twice
        shifts[ax] += by(x.shape()[ax]);
    }
    crate::manipulation::roll_axes(x, &shifts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples(n: usize) -> Vec<C> {
        (0..n)
            .map(|i| c((i as f64 * 0.37).sin(), (i as f64 * 0.011).cos() - 0.3))
            .collect()
    }

    #[test]
    fn rfft_along_an_inner_axis_equals_the_transform_of_each_lane() {
        // 3 x 128 x 100: 38 400 elements, past the size from which the transposed fast path is used
        let (d0, d1, d2) = (3, 128, 100);
        let data: Vec<f64> = (0..d0 * d1 * d2)
            .map(|i| (i as f64 * 0.013).sin() + (i % 7) as f64 * 0.1)
            .collect();
        let a = NdArray::from_vec(data.clone(), &[d0, d1, d2]).unwrap();
        for norm in [Norm::Backward, Norm::Ortho, Norm::Forward] {
            let got = rfft(&a, None, 1, norm).unwrap();
            assert_eq!(got.shape(), &[d0, d1 / 2 + 1, d2]);
            let got = got.to_vec();
            for i in 0..d0 {
                for k in 0..d2 {
                    let lane: Vec<f64> = (0..d1).map(|j| data[(i * d1 + j) * d2 + k]).collect();
                    let want = rfft(&NdArray::from_vec(lane, &[d1]).unwrap(), None, 0, norm)
                        .unwrap()
                        .to_vec();
                    for (j, w) in want.iter().enumerate() {
                        let g = got[(i * (d1 / 2 + 1) + j) * d2 + k];
                        assert!(
                            (g.re - w.re).abs() <= 1e-12 * (1.0 + w.re.abs())
                                && (g.im - w.im).abs() <= 1e-12 * (1.0 + w.im.abs()),
                            "{i} {j} {k}: {g:?} vs {w:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn irfft_of_a_vector_cuts_and_pads_the_spectrum() {
        let half = samples(9);
        for n in [4, 16, 40] {
            let got = irfft(
                &NdArray::from_values(half.clone()),
                Some(n),
                0,
                Norm::Backward,
            )
            .unwrap()
            .to_vec();
            let full = hermitian_extend(&half[..half.len().min(n / 2 + 1)], n);
            let want = transform(&full, true);
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b.re / n as f64).abs() <= 1e-12, "{n}");
            }
        }
    }

    #[test]
    fn real_input_over_two_axes_matches_the_complex_transform() {
        for shape in [[2, 4], [5, 8], [9, 64], [64, 32], [300, 400], [1, 1 << 18]] {
            let n = shape[0] * shape[1];
            let data: Vec<f64> = (0..n).map(|i| (i as f64 * 0.73).sin() + 0.1).collect();
            let a = NdArray::from_vec(data, &shape).unwrap();
            let want = fft2(&a.map(|&v| c(v, 0.0)), None, None, Norm::Ortho)
                .unwrap()
                .to_vec();
            let got = fft2(&a, None, None, Norm::Ortho).unwrap();
            assert_eq!(got.shape(), shape);
            let scale = want.iter().map(|z| z.re.hypot(z.im)).fold(1.0, f64::max);
            for (x, y) in got.to_vec().iter().zip(&want) {
                assert!(
                    (x.re - y.re).hypot(x.im - y.im) <= 1e-13 * scale,
                    "{shape:?}"
                );
            }
        }
    }

    #[test]
    fn real_input_over_any_two_axes_matches_the_complex_transform() {
        let shape = [18, 20, 16];
        let data: Vec<f64> = (0..18 * 20 * 16).map(|i| (i as f64 * 0.41).cos()).collect();
        let a = NdArray::from_vec(data, &shape).unwrap();
        let z = a.map(|&v| c(v, 0.0));
        for axes in [[0, 1], [1, 0], [0, 2], [2, 1]] {
            let got = fftn(&a, None, Some(&axes), Norm::Backward)
                .unwrap()
                .to_vec();
            let want = fftn(&z, None, Some(&axes), Norm::Backward)
                .unwrap()
                .to_vec();
            for (x, y) in got.iter().zip(&want) {
                assert!((x.re - y.re).hypot(x.im - y.im) <= 1e-10, "{axes:?}");
            }
        }
    }
}
