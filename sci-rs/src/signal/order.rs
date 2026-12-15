//! Filter-order selection (`buttord`, `cheb1ord`, `cheb2ord`, `ellipord`) and the resampling helpers `upfirdn`, `resample_poly`
//! and `lfiltic`.

#![allow(clippy::needless_range_loop)]

use std::f64::consts::PI;

use super::misc::firwin;
use super::windows::Window;
use crate::optimize::fminbound;
use crate::special::{ellipk, ellipkm1};
use crate::{ErrorKind, NumError, Result};

fn value_error(message: impl Into<String>) -> NumError {
    NumError::new(ErrorKind::Value, message)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Butter,
    Cheby,
    Ellip,
}

fn pow10m1(x: f64) -> f64 {
    (std::f64::consts::LN_10 * x).exp_m1()
}

/// The natural frequency of the low-pass prototype and the (possibly adjusted) pass-band edges.
fn find_nat_freq(
    stopb: &[f64],
    passb: &[f64],
    gpass: f64,
    gstop: f64,
    filter_type: u8,
    kind: Kind,
) -> Result<(f64, Vec<f64>)> {
    let mut passb = passb.to_vec();
    let nat: Vec<f64> = match filter_type {
        1 => vec![stopb[0] / passb[0]],
        2 => vec![passb[0] / stopb[0]],
        3 => {
            let obj = |wp: f64, ind: usize| -> f64 {
                let mut p = passb.clone();
                p[ind] = wp;
                let nat = stopb
                    .iter()
                    .map(|s| (s * (p[0] - p[1]) / (s * s - p[0] * p[1])).abs())
                    .fold(f64::INFINITY, f64::min);
                match kind {
                    Kind::Butter => {
                        ((10f64.powf(0.1 * gstop.abs()) - 1.0)
                            / (10f64.powf(0.1 * gpass.abs()) - 1.0))
                            .log10()
                            / (2.0 * nat.log10())
                    }
                    Kind::Cheby => {
                        (((10f64.powf(0.1 * gstop.abs()) - 1.0)
                            / (10f64.powf(0.1 * gpass.abs()) - 1.0))
                            .sqrt())
                        .acosh()
                            / nat.acosh()
                    }
                    Kind::Ellip => {
                        let (gs, gp) = (10f64.powf(0.1 * gstop), 10f64.powf(0.1 * gpass));
                        let arg1 = ((gp - 1.0) / (gs - 1.0)).sqrt();
                        let arg0 = 1.0 / nat;
                        let d0 = (ellipk(arg0 * arg0), ellipk(1.0 - arg0 * arg0));
                        let d1 = (ellipk(arg1 * arg1), ellipk(1.0 - arg1 * arg1));
                        d0.0 * d1.1 / (d0.1 * d1.0)
                    }
                }
            };
            let wp0 = fminbound(|w| obj(w, 0), passb[0], stopb[0] - 1e-12, 1e-5, 500)?.x;
            let wp1 = fminbound(|w| obj(w, 1), stopb[1] + 1e-12, passb[1], 1e-5, 500)?.x;
            passb = vec![wp0, wp1];
            stopb
                .iter()
                .map(|s| s * (passb[0] - passb[1]) / (s * s - passb[0] * passb[1]))
                .collect()
        }
        _ => stopb
            .iter()
            .map(|s| (s * s - passb[0] * passb[1]) / (s * (passb[0] - passb[1])))
            .collect(),
    };
    Ok((
        nat.iter().map(|v| v.abs()).fold(f64::INFINITY, f64::min),
        passb,
    ))
}

struct Spec {
    filter_type: u8,
    passb: Vec<f64>,
    stopb: Vec<f64>,
}

fn prepare(
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
    fs: Option<f64>,
) -> Result<Spec> {
    if gpass <= 0.0 {
        return Err(value_error("gpass should be larger than 0.0"));
    }
    if gstop <= 0.0 {
        return Err(value_error("gstop should be larger than 0.0"));
    }
    if gpass > gstop {
        return Err(value_error("gpass should be smaller than gstop"));
    }
    if fs.is_some() && analog {
        return Err(value_error("fs cannot be specified for an analog filter"));
    }
    if wp.is_empty() || wp.len() > 2 || wp.len() != ws.len() {
        return Err(value_error(
            "wp and ws must have one or two elements, the same number",
        ));
    }
    let scale =
        |v: &[f64]| -> Vec<f64> { v.iter().map(|x| fs.map_or(*x, |f| 2.0 * x / f)).collect() };
    let (wp, ws) = (scale(wp), scale(ws));
    let mut filter_type = 2 * (wp.len() as u8 - 1) + 1;
    if wp[0] >= ws[0] {
        filter_type += 1;
    }
    let warp = |v: &[f64]| -> Vec<f64> {
        v.iter()
            .map(|x| if analog { *x } else { (PI * x / 2.0).tan() })
            .collect()
    };
    Ok(Spec {
        filter_type,
        passb: warp(&wp),
        stopb: warp(&ws),
    })
}

fn postprocess(w: &[f64], analog: bool, fs: Option<f64>) -> Vec<f64> {
    w.iter()
        .map(|x| {
            let v = if analog { *x } else { x.atan() * 2.0 / PI };
            fs.map_or(v, |f| v * f / 2.0)
        })
        .collect()
}

/// `scipy.signal.buttord(wp, ws, gpass, gstop, analog, fs)`: the order and natural frequencies of the Butterworth filter that
/// meets the specification.
///
/// # Errors
/// `ValueError` for inconsistent arguments.
pub fn buttord(
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
    fs: Option<f64>,
) -> Result<(usize, Vec<f64>)> {
    let s = prepare(wp, ws, gpass, gstop, analog, fs)?;
    let (nat, passb) = find_nat_freq(
        &s.stopb,
        &s.passb,
        gpass,
        gstop,
        s.filter_type,
        Kind::Butter,
    )?;
    let gs = 10f64.powf(0.1 * gstop.abs());
    let gp = 10f64.powf(0.1 * gpass.abs());
    let ord = (((gs - 1.0) / (gp - 1.0)).log10() / (2.0 * nat.log10())).ceil() as usize;
    let w0 = (gp - 1.0).powf(-1.0 / (2.0 * ord as f64));
    let wn: Vec<f64> = match s.filter_type {
        1 => vec![w0 * passb[0]],
        2 => vec![passb[0] / w0],
        3 => {
            let d = passb[1] - passb[0];
            let discr = (d * d + 4.0 * w0 * w0 * passb[0] * passb[1]).sqrt();
            let mut v = vec![
                ((d + discr) / (2.0 * w0)).abs(),
                ((d - discr) / (2.0 * w0)).abs(),
            ];
            v.sort_by(f64::total_cmp);
            v
        }
        _ => {
            let d = passb[1] - passb[0];
            let mut v: Vec<f64> = [-w0, w0]
                .iter()
                .map(|w| (-w * d / 2.0 + (w * w / 4.0 * d * d + passb[0] * passb[1]).sqrt()).abs())
                .collect();
            v.sort_by(f64::total_cmp);
            v
        }
    };
    Ok((ord, postprocess(&wn, analog, fs)))
}

/// `scipy.signal.cheb1ord(wp, ws, gpass, gstop, analog, fs)`.
///
/// # Errors
/// As [`buttord`].
pub fn cheb1ord(
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
    fs: Option<f64>,
) -> Result<(usize, Vec<f64>)> {
    let s = prepare(wp, ws, gpass, gstop, analog, fs)?;
    let (nat, passb) = find_nat_freq(&s.stopb, &s.passb, gpass, gstop, s.filter_type, Kind::Cheby)?;
    let gs = 10f64.powf(0.1 * gstop.abs());
    let gp = 10f64.powf(0.1 * gpass.abs());
    let v = ((gs - 1.0) / (gp - 1.0)).sqrt().acosh();
    Ok((
        (v / nat.acosh()).ceil() as usize,
        postprocess(&passb, analog, fs),
    ))
}

/// `scipy.signal.cheb2ord(wp, ws, gpass, gstop, analog, fs)`.
///
/// # Errors
/// As [`buttord`].
pub fn cheb2ord(
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
    fs: Option<f64>,
) -> Result<(usize, Vec<f64>)> {
    let s = prepare(wp, ws, gpass, gstop, analog, fs)?;
    let (nat, passb) = find_nat_freq(&s.stopb, &s.passb, gpass, gstop, s.filter_type, Kind::Cheby)?;
    let gs = 10f64.powf(0.1 * gstop.abs());
    let gp = 10f64.powf(0.1 * gpass.abs());
    let v = ((gs - 1.0) / (gp - 1.0)).sqrt().acosh();
    let ord = (v / nat.acosh()).ceil() as usize;
    let nf = 1.0 / (v / ord as f64).cosh();
    let nat: Vec<f64> = match s.filter_type {
        1 => vec![passb[0] / nf],
        2 => vec![passb[0] * nf],
        3 => {
            let n0 = nf / 2.0 * (passb[0] - passb[1])
                + (nf * nf * (passb[1] - passb[0]).powi(2) / 4.0 + passb[1] * passb[0]).sqrt();
            vec![n0, passb[1] * passb[0] / n0]
        }
        _ => {
            let n0 = 1.0 / (2.0 * nf) * (passb[0] - passb[1])
                + ((passb[1] - passb[0]).powi(2) / (4.0 * nf * nf) + passb[1] * passb[0]).sqrt();
            vec![n0, passb[0] * passb[1] / n0]
        }
    };
    Ok((ord, postprocess(&nat, analog, fs)))
}

/// `scipy.signal.ellipord(wp, ws, gpass, gstop, analog, fs)`.
///
/// # Errors
/// As [`buttord`].
pub fn ellipord(
    wp: &[f64],
    ws: &[f64],
    gpass: f64,
    gstop: f64,
    analog: bool,
    fs: Option<f64>,
) -> Result<(usize, Vec<f64>)> {
    let s = prepare(wp, ws, gpass, gstop, analog, fs)?;
    let (nat, passb) = find_nat_freq(&s.stopb, &s.passb, gpass, gstop, s.filter_type, Kind::Ellip)?;
    let arg1_sq = pow10m1(0.1 * gpass) / pow10m1(0.1 * gstop);
    let arg0 = 1.0 / nat;
    let (d0, d0c) = (ellipk(arg0 * arg0), ellipkm1(arg0 * arg0));
    let (d1, d1c) = (ellipk(arg1_sq), ellipkm1(arg1_sq));
    let ord = (d0 * d1c / (d0c * d1)).ceil() as usize;
    Ok((ord, postprocess(&passb, analog, fs)))
}

/// `scipy.signal.upfirdn(h, x, up, down)`: upsample by `up`, filter with `h`, downsample by `down`.
///
/// # Errors
/// `ValueError` for `up` or `down` below one, or an empty `h`.
pub fn upfirdn(h: &[f64], x: &[f64], up: usize, down: usize) -> Result<Vec<f64>> {
    if up < 1 || down < 1 {
        return Err(value_error("up and down must be positive"));
    }
    if h.is_empty() {
        return Err(value_error("h must not be empty"));
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let full = (x.len() - 1) * up + h.len();
    let out_len = (full - 1) / down + 1;
    let mut out = vec![0.0; out_len];
    // the filter split by phase, each part reversed so that it runs forwards along `x`
    let phases: Vec<Vec<f64>> = (0..up.min(h.len()))
        .map(|p| {
            let mut c: Vec<f64> = h[p..].iter().step_by(up).copied().collect();
            c.reverse();
            c
        })
        .collect();
    // outputs `up` apart share a phase, and their inputs are `down` apart: eight of them go through one loop, each summed in
    // the order of the inputs as one alone is
    const L: usize = 8;
    for base in (0..out_len).step_by(L * up) {
        for k in base..(base + up).min(out_len) {
            let n = k * down;
            let taps = phases.get(n % up).map_or(&[][..], Vec::as_slice);
            let len = taps.len();
            // whether all `L` use every tap of the phase (no end of `x` cuts them short)
            let inside = len > 0
                && k + (L - 1) * up < out_len
                && n / up + 1 >= len
                && n / up + (L - 1) * down < x.len();
            if inside {
                let first = n / up + 1 - len;
                let inputs: [&[f64]; L] =
                    std::array::from_fn(|t| &x[first + t * down..first + t * down + len]);
                let mut acc = [0.0; L];
                for (q, &c) in taps.iter().enumerate() {
                    for (a, xs) in acc.iter_mut().zip(&inputs) {
                        *a += xs[q] * c;
                    }
                }
                for (t, a) in acc.into_iter().enumerate() {
                    out[k + t * up] = a;
                }
            } else {
                for k in (k..out_len).step_by(up).take(L) {
                    out[k] = upfirdn_at(h, x, up, k * down);
                }
            }
        }
    }
    Ok(out)
}

/// The value of [`upfirdn`] at position `n` of the upsampled signal.
#[inline]
fn upfirdn_at(h: &[f64], x: &[f64], up: usize, n: usize) -> f64 {
    // the inputs i with i * up <= n < i * up + h.len(), in ascending i
    let lo = if n + 1 > h.len() {
        (n + 1 - h.len()).div_ceil(up)
    } else {
        0
    };
    let hi = (n / up).min(x.len() - 1);
    let mut acc = 0.0;
    if lo <= hi {
        for (i, &xv) in x[lo..=hi].iter().enumerate() {
            acc += xv * h[n - (lo + i) * up];
        }
    }
    acc
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `scipy.signal.resample_poly(x, up, down)` with the default Kaiser window (`beta = 5`).
///
/// # Errors
/// `ValueError` for `up` or `down` below one.
pub fn resample_poly(x: &[f64], up: usize, down: usize) -> Result<Vec<f64>> {
    if up < 1 || down < 1 {
        return Err(value_error("up and down must be >= 1"));
    }
    let g = gcd(up, down);
    let (up, down) = (up / g, down / g);
    if up == 1 && down == 1 {
        return Ok(x.to_vec());
    }
    let n_in = x.len();
    let n_out = (n_in * up).div_ceil(down);
    let max_rate = up.max(down);
    let half_len = 10 * max_rate;
    let h: Vec<f64> = firwin(
        2 * half_len + 1,
        &[1.0 / max_rate as f64],
        Window::Kaiser(5.0),
        true,
        true,
        None,
    )?
    .iter()
    .map(|v| v * up as f64)
    .collect();
    let n_pre_pad = down - half_len % down;
    let n_pre_remove = (half_len + n_pre_pad) / down;
    let out_len = |len_h: usize| ((n_in.saturating_sub(1)) * up + len_h - 1) / down + 1;
    let mut n_post_pad = 0;
    while out_len(h.len() + n_pre_pad + n_post_pad) < n_out + n_pre_remove {
        n_post_pad += 1;
    }
    let mut hp = vec![0.0; n_pre_pad];
    hp.extend_from_slice(&h);
    hp.extend(std::iter::repeat_n(0.0, n_post_pad));
    let y = upfirdn(&hp, x, up, down)?;
    Ok(y[n_pre_remove..n_pre_remove + n_out].to_vec())
}

/// `scipy.signal.lfiltic(b, a, y, x)`: the initial state of `lfilter` for past outputs `y` and inputs `x` (most recent first).
///
/// # Errors
/// `ValueError` for a zero leading `a`.
pub fn lfiltic(b: &[f64], a: &[f64], y: &[f64], x: Option<&[f64]>) -> Result<Vec<f64>> {
    if a.first().is_none_or(|v| *v == 0.0) {
        return Err(value_error("a[0] must be nonzero"));
    }
    let (n, m) = (a.len() - 1, b.len() - 1);
    let k = n.max(m);
    let a0 = a[0];
    let (b, a): (Vec<f64>, Vec<f64>) = (
        b.iter().map(|v| v / a0).collect(),
        a.iter().map(|v| v / a0).collect(),
    );
    let pad = |v: &[f64], len: usize| -> Vec<f64> {
        let mut o = v.to_vec();
        o.resize(len, 0.0);
        o
    };
    let xs = pad(x.unwrap_or(&[]), m);
    let ys = pad(y, n);
    let mut zi = vec![0.0; k];
    for i in 0..m {
        zi[i] = (i + 1..=m).map(|j| b[j] * xs[j - i - 1]).sum();
    }
    for i in 0..n {
        zi[i] -= (i + 1..=n).map(|j| a[j] * ys[j - i - 1]).sum::<f64>();
    }
    Ok(zi)
}

#[cfg(test)]
mod upfirdn_lane_tests {
    use super::*;

    #[test]
    fn grouped_outputs_have_the_bits_of_single_ones() {
        for (nh, nx, up, down) in [
            (31, 500, 3, 2),
            (7, 100, 1, 1),
            (5, 90, 8, 3),
            (2, 40, 5, 7),
            (64, 9, 4, 1),
        ] {
            let h: Vec<f64> = (0..nh).map(|i| f64::from(i).sin() / 3.0).collect();
            let x: Vec<f64> = (0..nx).map(|i| (f64::from(i) * 0.7).cos() * 1e3).collect();
            let y = upfirdn(&h, &x, up, down).unwrap();
            for (k, v) in y.iter().enumerate() {
                let one = upfirdn_at(&h, &x, up, k * down);
                assert_eq!(v.to_bits(), one.to_bits(), "{nh} {nx} {up} {down} {k}");
            }
        }
    }
}
