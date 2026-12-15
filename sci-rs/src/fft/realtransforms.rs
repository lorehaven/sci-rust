//! The discrete cosine and sine transforms of types 1 to 4, through complex transforms of length `O(n)`.

use std::f64::consts::PI;

use num_core::Complex;
use num_rs::fft::{self, Norm};
use num_rs::ndarray::NdArray;

use crate::{NumError, Result};

type C = Complex<f64>;

fn c(re: f64, im: f64) -> C {
    Complex { re, im }
}

fn cis(angle: f64) -> C {
    c(angle.cos(), angle.sin())
}

/// A complex transform of one lane.
fn cfft(v: Vec<C>, inverse: bool) -> Result<Vec<C>> {
    let n = v.len();
    let a = NdArray::from_values(v);
    let out = if inverse {
        // unnormalised inverse
        fft::ifft(&a, None, 0, Norm::Forward)?
    } else {
        fft::fft(&a, None, 0, Norm::Backward)?
    };
    debug_assert_eq!(out.size(), n);
    Ok(out.into_data().into_parts().0)
}

/// The kind of transform: cosine or sine.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Cos,
    Sin,
}

/// The plain transform of one lane (the definition's scaling, with the factor 2): `y_k = 2 sum ...`.
fn raw_lane(kind: Kind, ty: usize, x: &[f64]) -> Result<Vec<f64>> {
    let n = x.len();
    match (kind, ty) {
        (Kind::Cos, 1) => {
            if n < 2 {
                return Err(NumError::new(
                    crate::ErrorKind::Runtime,
                    "invalid number of data points (1) specified",
                ));
            }
            let mut v: Vec<C> = x.iter().map(|&r| c(r, 0.0)).collect();
            v.extend(x[1..n - 1].iter().rev().map(|&r| c(r, 0.0)));
            Ok(cfft(v, false)?.iter().take(n).map(|z| z.re).collect())
        }
        (Kind::Cos, 2) => {
            // Makhoul's algorithm: a real transform of length n of the even-odd reordered input
            let mut v = vec![0.0; n];
            for i in 0..n.div_ceil(2) {
                v[i] = x[2 * i];
            }
            for i in 0..n / 2 {
                v[n - 1 - i] = x[2 * i + 1];
            }
            let half = crate::fft::take(fft::rfft(
                &NdArray::from_values(v),
                None,
                -1,
                Norm::Backward,
            )?);
            Ok((0..n)
                .map(|k| {
                    let z = if k < half.len() {
                        half[k]
                    } else {
                        c(half[n - k].re, -half[n - k].im)
                    };
                    let w = cis(-PI * k as f64 / (2.0 * n as f64));
                    2.0 * (z.re * w.re - z.im * w.im)
                })
                .collect())
        }
        (Kind::Cos, 3) => {
            let mut a = vec![c(0.0, 0.0); 2 * n];
            for (i, &r) in x.iter().enumerate() {
                let f = if i == 0 { 1.0 } else { 2.0 };
                let w = cis(PI * i as f64 / (2.0 * n as f64));
                a[i] = c(f * r * w.re, f * r * w.im);
            }
            let out = cfft(a, true)?;
            Ok(out.iter().take(n).map(|z| z.re).collect())
        }
        (Kind::Cos, 4) => {
            let mut a = vec![c(0.0, 0.0); 2 * n];
            for (i, &r) in x.iter().enumerate() {
                let w = cis(-PI * i as f64 / (2.0 * n as f64));
                a[i] = c(r * w.re, r * w.im);
            }
            let big = cfft(a, false)?;
            Ok((0..n)
                .map(|k| {
                    let w = cis(-PI * (2 * k + 1) as f64 / (4.0 * n as f64));
                    2.0 * (big[k].re * w.re - big[k].im * w.im)
                })
                .collect())
        }
        (Kind::Sin, 1) => {
            let mut v = vec![c(0.0, 0.0)];
            v.extend(x.iter().map(|&r| c(r, 0.0)));
            v.push(c(0.0, 0.0));
            v.extend(x.iter().rev().map(|&r| c(-r, 0.0)));
            let big = cfft(v, false)?;
            Ok((1..=n).map(|k| -big[k].im).collect())
        }
        (Kind::Sin, 2) => {
            let alt: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(i, &r)| if i % 2 == 0 { r } else { -r })
                .collect();
            let mut y = raw_lane(Kind::Cos, 2, &alt)?;
            y.reverse();
            Ok(y)
        }
        (Kind::Sin, 3) => {
            let rev: Vec<f64> = x.iter().rev().copied().collect();
            let y = raw_lane(Kind::Cos, 3, &rev)?;
            Ok(y.iter()
                .enumerate()
                .map(|(k, &v)| if k % 2 == 0 { v } else { -v })
                .collect())
        }
        (Kind::Sin, 4) => {
            let alt: Vec<f64> = x
                .iter()
                .enumerate()
                .map(|(i, &r)| if i % 2 == 0 { r } else { -r })
                .collect();
            let mut y = raw_lane(Kind::Cos, 4, &alt)?;
            y.reverse();
            Ok(y)
        }
        _ => Err(NumError::new(
            crate::ErrorKind::Value,
            format!("Invalid DCT/DST type {ty}, must be 1, 2, 3 or 4"),
        )),
    }
}

/// `exp(sign * 2 pi i k / denom)` for `k < count`: two small tables of `sqrt(count)` entries (computed with `sin` and `cos`) and
/// one product per entry, which keeps the error at a couple of rounding errors and saves a `sin` and a `cos` per entry.
fn roots(count: usize, denom: usize, sign: f64) -> Vec<C> {
    let direct = |k: usize| cis(sign * 2.0 * PI * (k % denom) as f64 / denom as f64);
    if count < 64 {
        return (0..count).map(direct).collect();
    }
    let step = (count as f64).sqrt().ceil() as usize;
    let fine: Vec<C> = (0..step).map(direct).collect();
    let coarse: Vec<C> = (0..count.div_ceil(step))
        .map(|a| direct(a * step))
        .collect();
    (0..count)
        .map(|k| {
            let (u, v) = (coarse[k / step], fine[k % step]);
            c(u.re * v.re - u.im * v.im, u.re * v.im + u.im * v.re)
        })
        .collect()
}

/// A root table with the (count, denominator, kind) it was made for.
type CachedRoots = ((usize, usize, u8), std::rc::Rc<Vec<C>>);

thread_local! {
    /// The root tables made so far: the same lengths come again and again, and a table costs about as much as the transform it serves.
    static ROOTS: std::cell::RefCell<Vec<CachedRoots>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`roots`] from the cache: `kind` 0 is the table for `sign = -1`, 1 the one for `sign = +1`, and 2 the table for `-1` multiplied by
/// `cis(-pi / (2 denom))`, which type 4 needs after its complex transform.
fn roots_cached(count: usize, denom: usize, kind: u8) -> std::rc::Rc<Vec<C>> {
    ROOTS.with(|cache| {
        let mut cache = cache.borrow_mut();
        if let Some((_, table)) = cache.iter().find(|(k, _)| *k == (count, denom, kind)) {
            return std::rc::Rc::clone(table);
        }
        let table = match kind {
            0 => roots(count, denom, -1.0),
            1 => roots(count, denom, 1.0),
            _ => {
                let shift = cis(-PI / (2.0 * denom as f64));
                roots(count, denom, -1.0)
                    .iter()
                    .map(|&w| cmul(w, shift))
                    .collect()
            }
        };
        let table = std::rc::Rc::new(table);
        if cache.len() >= 12 {
            cache.remove(0);
        }
        cache.push(((count, denom, kind), std::rc::Rc::clone(&table)));
        table
    })
}

fn conj(z: C) -> C {
    c(z.re, -z.im)
}

fn cmul(a: C, b: C) -> C {
    c(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// The plain transform (the definition's scaling, with the factor 2) of every lane of `data` (lanes of `n` values, one after the
/// other), all lanes at once: real transforms of the whole batch, with the twiddle factors computed once.
fn raw_batch(kind: Kind, ty: usize, data: &[f64], n: usize) -> Result<Vec<f64>> {
    let lanes = data.len() / n;
    let real_rows = |rows: Vec<f64>, len: usize| -> Result<Vec<C>> {
        Ok(fft::rfft(
            &NdArray::from_vec(rows, &[lanes, len])?,
            None,
            -1,
            Norm::Backward,
        )?
        .into_data()
        .into_parts()
        .0)
    };
    match (kind, ty) {
        (Kind::Cos, 1) => {
            if n < 2 {
                return Err(NumError::new(
                    crate::ErrorKind::Runtime,
                    "invalid number of data points (1) specified",
                ));
            }
            // the even extension of length 2n - 2 has a real spectrum
            let big = 2 * n - 2;
            let mut v = Vec::with_capacity(lanes * big);
            for x in data.chunks_exact(n) {
                v.extend_from_slice(x);
                v.extend(x[1..n - 1].iter().rev());
            }
            let half = big / 2 + 1;
            let spec = real_rows(v, big)?;
            Ok((0..lanes)
                .flat_map(|l| {
                    spec[l * half..l * half + n]
                        .iter()
                        .map(|z| z.re)
                        .collect::<Vec<_>>()
                })
                .collect())
        }
        (Kind::Cos, 2) => {
            // Makhoul's algorithm: a real transform of length n of the even-odd reordered input
            let mut v = vec![0.0; data.len()];
            for (x, vl) in data.chunks_exact(n).zip(v.chunks_exact_mut(n)) {
                for i in 0..n.div_ceil(2) {
                    vl[i] = x[2 * i];
                }
                for i in 0..n / 2 {
                    vl[n - 1 - i] = x[2 * i + 1];
                }
            }
            let half = n / 2 + 1;
            let spec = real_rows(v, n)?;
            let w = roots_cached(n, 4 * n, 0);
            let mut out = vec![0.0; data.len()];
            let lo = half.min(n);
            for (l, o) in out.chunks_exact_mut(n).enumerate() {
                let z = &spec[l * half..(l + 1) * half];
                // the frequencies up to the half, then those of the conjugate half
                for ((ok, zk), wk) in o[..lo].iter_mut().zip(z).zip(&w[..lo]) {
                    *ok = 2.0 * (zk.re * wk.re - zk.im * wk.im);
                }
                for k in lo..n {
                    let (zk, wk) = (conj(z[n - k]), w[k]);
                    o[k] = 2.0 * (zk.re * wk.re - zk.im * wk.im);
                }
            }
            Ok(out)
        }
        (Kind::Cos, 3) => {
            // the transpose of type 2: the half spectrum (x_k - i x_(n-k)) e^(i pi k / 2n) of the input, an inverse real transform of
            // length n, and the even-odd reordering undone
            let half = n / 2 + 1;
            let phase = roots_cached(half, 4 * n, 1);
            let mut spec = Vec::with_capacity(lanes * half);
            for x in data.chunks_exact(n) {
                spec.push(c(x[0], 0.0));
                for k in 1..half {
                    spec.push(cmul(c(x[k], -x[n - k]), phase[k]));
                }
            }
            let u = fft::irfft(
                &NdArray::from_vec(spec, &[lanes, half])?,
                Some(n),
                -1,
                Norm::Forward,
            )?
            .into_data()
            .into_parts()
            .0;
            let mut out = vec![0.0; data.len()];
            for (ul, y) in u.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
                for i in 0..n.div_ceil(2) {
                    y[2 * i] = ul[i];
                }
                for i in 0..n / 2 {
                    y[2 * i + 1] = ul[n - 1 - i];
                }
            }
            Ok(out)
        }
        (Kind::Cos, 4) if n.is_multiple_of(2) => {
            // a complex transform of length n / 2 of the pairs (x_2p, x_(n-1-2p)), between two sets of phases
            let m = n / 2;
            let pre = roots_cached(m, 2 * n, 0);
            let post = roots_cached(m, 2 * n, 2);
            let mut d = Vec::with_capacity(lanes * m);
            for x in data.chunks_exact(n) {
                for p in 0..m {
                    d.push(cmul(c(x[2 * p], x[n - 1 - 2 * p]), pre[p]));
                }
            }
            let big = fft::fft(
                &NdArray::from_vec(d, &[lanes, m])?,
                None,
                -1,
                Norm::Backward,
            )?
            .into_data()
            .into_parts()
            .0;
            let mut out = vec![0.0; data.len()];
            for (bl, y) in big.chunks_exact(m).zip(out.chunks_exact_mut(n)) {
                for q in 0..m {
                    let u = cmul(bl[q], post[q]);
                    y[2 * q] = 2.0 * u.re;
                    y[n - 1 - 2 * q] = -2.0 * u.im;
                }
            }
            Ok(out)
        }
        (Kind::Sin, 1) => {
            // the odd extension of length 2n + 2 has an imaginary spectrum
            let big = 2 * n + 2;
            let mut v = Vec::with_capacity(lanes * big);
            for x in data.chunks_exact(n) {
                v.push(0.0);
                v.extend_from_slice(x);
                v.push(0.0);
                v.extend(x.iter().rev().map(|r| -r));
            }
            let half = big / 2 + 1;
            let spec = real_rows(v, big)?;
            Ok((0..lanes)
                .flat_map(|l| {
                    spec[l * half + 1..l * half + 1 + n]
                        .iter()
                        .map(|z| -z.im)
                        .collect::<Vec<_>>()
                })
                .collect())
        }
        (Kind::Sin, 2) => {
            let alt: Vec<f64> = data
                .iter()
                .enumerate()
                .map(|(i, &r)| if (i % n).is_multiple_of(2) { r } else { -r })
                .collect();
            let mut y = raw_batch(Kind::Cos, 2, &alt, n)?;
            y.chunks_exact_mut(n).for_each(<[f64]>::reverse);
            Ok(y)
        }
        (Kind::Sin, 3) => {
            let rev: Vec<f64> = data
                .chunks_exact(n)
                .flat_map(|x| x.iter().rev().copied().collect::<Vec<_>>())
                .collect();
            let mut y = raw_batch(Kind::Cos, 3, &rev, n)?;
            y.iter_mut().enumerate().for_each(|(i, v)| {
                if (i % n) % 2 == 1 {
                    *v = -*v;
                }
            });
            Ok(y)
        }
        (Kind::Sin, 4) => {
            let alt: Vec<f64> = data
                .iter()
                .enumerate()
                .map(|(i, &r)| if (i % n).is_multiple_of(2) { r } else { -r })
                .collect();
            let mut y = raw_batch(Kind::Cos, 4, &alt, n)?;
            y.chunks_exact_mut(n).for_each(<[f64]>::reverse);
            Ok(y)
        }
        // the cosine transform of type 4 of an odd length: lane by lane, through a complex transform of length 2n
        (Kind::Cos, 4) => {
            let mut out = Vec::with_capacity(data.len());
            for x in data.chunks_exact(n) {
                out.extend(raw_lane(kind, ty, x)?);
            }
            Ok(out)
        }
        _ => Err(NumError::new(
            crate::ErrorKind::Value,
            format!("Invalid DCT/DST type {ty}, must be 1, 2, 3 or 4"),
        )),
    }
}

/// The scaling of a lane of `n` points: the "effective" length of the definition's normalisation.
fn eff_len(kind: Kind, ty: usize, n: usize) -> f64 {
    match (kind, ty) {
        (Kind::Cos, 1) => 2.0 * (n as f64 - 1.0),
        (Kind::Sin, 1) => 2.0 * (n as f64 + 1.0),
        _ => 2.0 * n as f64,
    }
}

/// Every lane of `data` (lanes of `n` values), `inverse` meaning the inverse transform (the transform of the partner type, scaled as
/// `norm` says).
fn lanes(
    kind: Kind,
    ty: usize,
    data: &[f64],
    n: usize,
    norm: Norm,
    inverse: bool,
) -> Result<Vec<f64>> {
    if n == 0 {
        return Err(NumError::new(
            crate::ErrorKind::Value,
            "Invalid number of data points (0) specified",
        ));
    }
    if !(1..=4).contains(&ty) {
        return Err(NumError::new(
            crate::ErrorKind::Value,
            format!("Invalid DCT/DST type {ty}, must be 1, 2, 3 or 4"),
        ));
    }
    let ty = if inverse { [0, 1, 3, 2, 4][ty] } else { ty };
    let nf = n as f64;
    if norm != Norm::Ortho {
        let mut y = raw_batch(kind, ty, data, n)?;
        let eff = eff_len(kind, ty, n);
        let f = match (norm, inverse) {
            (Norm::Backward, false) | (Norm::Forward, true) => 1.0,
            _ => 1.0 / eff,
        };
        if f != 1.0 {
            y.iter_mut().for_each(|e| *e *= f);
        }
        return Ok(y);
    }
    let r2 = 2.0_f64.sqrt();
    // orthonormal scaling: before and after the plain transform
    let (mut all, mut first_out, mut last_out) = (1.0 / (2.0 * nf).sqrt(), 1.0, 1.0);
    let mut v = data.to_vec();
    match (kind, ty) {
        (Kind::Cos, 1) => {
            for l in v.chunks_exact_mut(n) {
                l[0] *= r2;
                l[n - 1] *= r2;
            }
            all = 1.0 / (2.0 * (nf - 1.0)).sqrt();
            first_out = 1.0 / r2;
            last_out = 1.0 / r2;
        }
        (Kind::Cos, 2) => first_out = 1.0 / r2,
        (Kind::Sin, 2) => last_out = 1.0 / r2,
        (Kind::Cos, 3) => {
            for (l, x) in v.chunks_exact_mut(n).zip(data.chunks_exact(n)) {
                l.iter_mut().for_each(|e| *e *= all);
                l[0] = x[0] / nf.sqrt();
            }
            all = 1.0;
        }
        (Kind::Sin, 3) => {
            for (l, x) in v.chunks_exact_mut(n).zip(data.chunks_exact(n)) {
                l.iter_mut().for_each(|e| *e *= all);
                l[n - 1] = x[n - 1] / nf.sqrt();
            }
            all = 1.0;
        }
        (Kind::Sin, 1) => all = 1.0 / (2.0 * (nf + 1.0)).sqrt(),
        _ => {}
    }
    let mut y = raw_batch(kind, ty, &v, n)?;
    for l in y.chunks_exact_mut(n) {
        l.iter_mut().for_each(|e| *e *= all);
        l[0] *= first_out;
        l[n - 1] *= last_out;
    }
    Ok(y)
}

/// Applies a transform of all the lanes along an axis.
fn along(
    x: &NdArray<f64>,
    axis: isize,
    f: impl Fn(&[f64], usize) -> Result<Vec<f64>>,
) -> Result<NdArray<f64>> {
    let nd = x.ndim();
    let ax = if axis < 0 { axis + nd as isize } else { axis };
    if ax < 0 || ax >= nd as isize {
        return Err(NumError::new(
            crate::ErrorKind::Axis,
            format!("axis {axis} is out of bounds for array of dimension {nd}"),
        ));
    }
    let len = x.shape()[ax as usize];
    let ax = ax as usize;
    // lanes along the last axis are contiguous and go through as they are; others are moved there and back
    if ax == nd - 1 {
        let out = f(&x.to_vec(), len.max(1))?;
        return NdArray::from_vec(out, x.shape());
    }
    // the array as (outer, len, inner): each outer slice is transposed to (inner, len) and back, in blocks
    let data = x.to_vec();
    let inner: usize = x.shape()[ax + 1..].iter().product();
    let outer: usize = x.shape()[..ax].iter().product();
    let slab = len * inner;
    if slab == 0 {
        return NdArray::from_vec(f(&data, len.max(1))?, x.shape());
    }
    let mut moved = vec![0.0; data.len()];
    for (s, d) in data.chunks_exact(slab).zip(moved.chunks_exact_mut(slab)) {
        transpose_blocked(s, d, len, inner);
    }
    debug_assert_eq!(data.len(), outer * slab);
    let out = f(&moved, len)?;
    for (s, d) in out.chunks_exact(slab).zip(moved.chunks_exact_mut(slab)) {
        transpose_blocked(s, d, inner, len);
    }
    NdArray::from_vec(moved, x.shape())
}

/// `dst` (`cols x rows`) = the transpose of `src` (`rows x cols`). Tiles of 16 x 16 go through a small local array so that the reads
/// and the writes are whole cache lines (a power-of-two row length would otherwise map a tile's lines onto the same cache sets).
#[inline(never)]
fn transpose_blocked(src: &[f64], dst: &mut [f64], rows: usize, cols: usize) {
    const B: usize = 16;
    let (src, dst) = (&src[..rows * cols], &mut dst[..rows * cols]);
    let (full_r, full_c) = (rows - rows % B, cols - cols % B);
    for r0 in (0..full_r).step_by(B) {
        for c0 in (0..full_c).step_by(B) {
            let mut tile = [[0.0_f64; B]; B];
            for (i, t) in tile.iter_mut().enumerate() {
                t.copy_from_slice(&src[(r0 + i) * cols + c0..(r0 + i) * cols + c0 + B]);
            }
            for j in 0..B {
                let out = &mut dst[(c0 + j) * rows + r0..(c0 + j) * rows + r0 + B];
                for (o, t) in out.iter_mut().zip(&tile) {
                    *o = t[j];
                }
            }
        }
    }
    // the right and bottom edges
    for r in 0..rows {
        let c_start = if r < full_r { full_c } else { 0 };
        for cc in c_start..cols {
            dst[cc * rows + r] = src[r * cols + cc];
        }
    }
}

macro_rules! real_transform {
    ($name:ident, $inv:ident, $kind:expr, $doc:literal, $idoc:literal) => {
        #[doc = $doc]
        ///
        /// # Errors
        /// `ValueError` for an unknown type or an empty lane; `RuntimeError` for a lane of one point in type 1 of the cosine; `AxisError`.
        pub fn $name(x: &NdArray<f64>, ty: usize, axis: isize, norm: Norm) -> Result<NdArray<f64>> {
            along(x, axis, |d, n| lanes($kind, ty, d, n, norm, false))
        }

        #[doc = $idoc]
        ///
        /// # Errors
        /// As the forward transform.
        pub fn $inv(x: &NdArray<f64>, ty: usize, axis: isize, norm: Norm) -> Result<NdArray<f64>> {
            along(x, axis, |d, n| lanes($kind, ty, d, n, norm, true))
        }
    };
}

real_transform!(
    dct,
    idct,
    Kind::Cos,
    "`scipy.fft.dct(x, type, axis, norm)`: the discrete cosine transform of type 1 to 4.",
    "`scipy.fft.idct(x, type, axis, norm)`: the inverse discrete cosine transform."
);
real_transform!(
    dst,
    idst,
    Kind::Sin,
    "`scipy.fft.dst(x, type, axis, norm)`: the discrete sine transform of type 1 to 4.",
    "`scipy.fft.idst(x, type, axis, norm)`: the inverse discrete sine transform."
);

fn over_axes(
    x: &NdArray<f64>,
    axes: Option<&[isize]>,
    f: impl Fn(&NdArray<f64>, isize) -> Result<NdArray<f64>>,
) -> Result<NdArray<f64>> {
    let nd = x.ndim() as isize;
    let all: Vec<isize> = (0..nd).collect();
    let mut out = x.clone();
    for &a in axes.unwrap_or(&all) {
        out = f(&out, a)?;
    }
    Ok(out)
}

/// `scipy.fft.dctn(x, type, axes, norm)`: the cosine transform over several axes (all by default).
///
/// # Errors
/// As [`dct`].
pub fn dctn(
    x: &NdArray<f64>,
    ty: usize,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    over_axes(x, axes, |a, ax| dct(a, ty, ax, norm))
}

/// `scipy.fft.idctn(x, type, axes, norm)`.
///
/// # Errors
/// As [`dct`].
pub fn idctn(
    x: &NdArray<f64>,
    ty: usize,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    over_axes(x, axes, |a, ax| idct(a, ty, ax, norm))
}

/// `scipy.fft.dstn(x, type, axes, norm)`: the sine transform over several axes (all by default).
///
/// # Errors
/// As [`dst`].
pub fn dstn(
    x: &NdArray<f64>,
    ty: usize,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    over_axes(x, axes, |a, ax| dst(a, ty, ax, norm))
}

/// `scipy.fft.idstn(x, type, axes, norm)`.
///
/// # Errors
/// As [`dst`].
pub fn idstn(
    x: &NdArray<f64>,
    ty: usize,
    axes: Option<&[isize]>,
    norm: Norm,
) -> Result<NdArray<f64>> {
    over_axes(x, axes, |a, ax| idst(a, ty, ax, norm))
}

#[cfg(test)]
mod axis_tests {
    use super::*;

    #[test]
    fn blocked_transpose_matches_indexing() {
        for (r, cc) in [(1, 1), (1, 70), (70, 1), (33, 65), (64, 64)] {
            let src: Vec<f64> = (0..r * cc).map(|i| i as f64).collect();
            let mut dst = vec![0.0; r * cc];
            transpose_blocked(&src, &mut dst, r, cc);
            for i in 0..r {
                for j in 0..cc {
                    assert_eq!(dst[j * r + i], src[i * cc + j]);
                }
            }
        }
    }

    #[test]
    fn dct_along_inner_axes_matches_the_last_axis() {
        let (a, b, c) = (3_usize, 5_usize, 4_usize);
        let v: Vec<f64> = (0..a * b * c)
            .map(|i| ((i * 7) % 11) as f64 - 3.0)
            .collect();
        let x = NdArray::from_vec(v.clone(), &[a, b, c]).unwrap();
        for ty in 1..=4 {
            for ax in [0_isize, 1] {
                let got = dct(&x, ty, ax, Norm::Backward).unwrap().to_vec();
                // reference: each lane along `ax` on its own
                let n = x.shape()[ax as usize];
                let mut want = vec![0.0; v.len()];
                let stride = if ax == 0 { b * c } else { c };
                for start in 0..v.len() {
                    let pos = (start / stride) % n;
                    if pos != 0 {
                        continue;
                    }
                    let lane: Vec<f64> = (0..n).map(|k| v[start + k * stride]).collect();
                    let lane_arr = NdArray::from_vec(lane, &[n]).unwrap();
                    let y = dct(&lane_arr, ty, 0, Norm::Backward).unwrap().to_vec();
                    for (k, yk) in y.iter().enumerate() {
                        want[start + k * stride] = *yk;
                    }
                }
                for (g, w) in got.iter().zip(&want) {
                    assert!((g - w).abs() < 1e-12, "type {ty} axis {ax}");
                }
            }
        }
    }

    #[test]
    fn size_one_lane_and_empty() {
        let x = NdArray::from_vec(vec![2.0, 3.0], &[2, 1]).unwrap();
        let y = dct(&x, 2, 0, Norm::Backward).unwrap().to_vec();
        assert_eq!(y.len(), 2);
        assert!(
            (y[0] - 10.0).abs() < 1e-12
                && (y[1] - 2.0 * (2.0 - 3.0) * (PI / 4.0).cos()).abs() < 1e-12
        );
        let e = NdArray::from_vec(Vec::<f64>::new(), &[0]).unwrap();
        assert!(dct(&e, 2, 0, Norm::Backward).unwrap().to_vec().is_empty());
    }
}
