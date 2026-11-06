//! FITPACK's `surfit` (scattered-data tensor-product spline surfaces), ported routine by routine from the C source of
//! SciPy 1.18.1: `fpsurf` with `fporde`, `fprank`, `fpdisc`, `fpbspl`, `fpback`, `fpgivs`, `fprota` and `fprati`.
//!
//! The control flow, the 1-based panel bookkeeping and the order of every floating-point operation follow the C code so
//! that the knots, coefficients and residuals agree with SciPy's.

#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::many_single_char_names)]
#![allow(unused_assignments)]
#![allow(clippy::explicit_counter_loop)]
#![allow(clippy::manual_memcpy)]

/// The result of one `surfit` call.
#[derive(Clone, Debug)]
pub(crate) struct SurfitOutput {
    /// Number of knots in x.
    pub nx: usize,
    /// Knots in x (length `nx`).
    pub tx: Vec<f64>,
    /// Number of knots in y.
    pub ny: usize,
    /// Knots in y (length `ny`).
    pub ty: Vec<f64>,
    /// The `(nx-kx-1)*(ny-ky-1)` coefficients, x index first.
    pub c: Vec<f64>,
    /// The weighted sum of squared residuals.
    pub fp: f64,
    /// FITPACK's return code.
    pub ier: i32,
}

/// Applies a Givens rotation to the pair `(a, b)`.
pub(crate) fn fprota(c: f64, s: f64, a: &mut f64, b: &mut f64) {
    let temp = c * *a - s * *b;
    *b = c * *b + s * *a;
    *a = temp;
}

/// The parameters of the Givens transformation eliminating `piv` against `ww`; `ww` becomes the new diagonal.
pub(crate) fn fpgivs(piv: f64, ww: &mut f64) -> (f64, f64) {
    let store = piv.abs();
    let dd = if store >= *ww {
        store * (1.0 + (*ww / piv) * (*ww / piv)).sqrt()
    } else {
        *ww * (1.0 + (piv / *ww) * (piv / *ww)).sqrt()
    };
    let cos = *ww / dd;
    let sin = piv / dd;
    *ww = dd;
    (cos, sin)
}

/// The `k+1` non-zero B-splines of degree `k` at `x` with `t[l-1] <= x < t[l]` (`l` is 1-based).
pub(crate) fn fpbspl(t: &[f64], k: usize, x: f64, l: usize, h: &mut [f64]) {
    let mut hh = [0.0_f64; 19];
    h[0] = 1.0;
    for j in 1..=k {
        hh[..j].copy_from_slice(&h[..j]);
        h[0] = 0.0;
        for i in 1..=j {
            let li = l + i;
            let lj = li - j;
            if t[li - 1] != t[lj - 1] {
                let f = hh[i - 1] / (t[li - 1] - t[lj - 1]);
                h[i - 1] += f * (t[li - 1] - x);
                h[i] = f * (x - t[lj - 1]);
            } else {
                h[i] = 0.0;
            }
        }
    }
}

/// Back substitution for the upper-triangular banded system `a c = z` (`a` is `nest` by `k`, column-major).
pub(crate) fn fpback(a: &[f64], z: &[f64], n: usize, k: usize, c: &mut [f64], nest: usize) {
    c[n - 1] = z[n - 1] / a[n - 1];
    if n == 1 {
        return;
    }
    let k1 = k - 1;
    let mut i = n - 1;
    for j in 2..=n {
        let mut store = z[i - 1];
        let i1 = if j <= k1 { j - 1 } else { k1 };
        let mut m = i;
        for l in 1..=i1 {
            m += 1;
            store -= c[m - 1] * a[(i - 1) + l * nest];
        }
        c[i - 1] = store / a[i - 1];
        i -= 1;
    }
}

/// The discontinuity jumps of the `k`-th derivative of the B-splines at the interior knots.
pub(crate) fn fpdisc(t: &[f64], n: usize, k2: usize, b: &mut [f64], nest: usize) {
    let k1 = k2 - 1;
    let k = k1 - 1;
    let nk1 = n - k1;
    let nrint = nk1 - k;
    let an = nrint as f64;
    let fac = an / (t[nk1] - t[k1 - 1]);
    let mut h = [0.0_f64; 12];
    for l in k2..=nk1 {
        let lmk = l - k1;
        for j in 1..=k1 {
            let ik = j + k1;
            let lj = l + j;
            let lk = lj - k2;
            h[j - 1] = t[l - 1] - t[lk - 1];
            h[ik - 1] = t[l - 1] - t[lj - 1];
        }
        for j in 1..=k2 {
            let lp = lmk + j - 1;
            let mut jk = j;
            let mut prod = h[j - 1];
            for _ in 1..=k {
                jk += 1;
                prod = prod * h[jk - 1] * fac;
            }
            let lk = lp + k1;
            b[(lmk - 1) + (j - 1) * nest] = (t[lk - 1] - t[lp - 1]) / prod;
        }
    }
}

/// Sorts the data points into the panels of the knot grid: `index[panel]` heads a stack linked through `nummer`.
pub(crate) fn fporde(
    x: &[f64],
    y: &[f64],
    m: usize,
    kx: usize,
    ky: usize,
    tx: &[f64],
    nx: usize,
    ty: &[f64],
    ny: usize,
    nummer: &mut [usize],
    index: &mut [usize],
    nreg: usize,
) {
    let kx1 = kx + 1;
    let ky1 = ky + 1;
    let nk1x = nx - kx1;
    let nk1y = ny - ky1;
    let nyy = nk1y - ky;
    for i in 0..nreg {
        index[i] = 0;
    }
    for im in 1..=m {
        let xi = x[im - 1];
        let yi = y[im - 1];
        let mut l = kx1;
        let mut l1 = l + 1;
        while !(xi < tx[l1 - 1] || l == nk1x) {
            l = l1;
            l1 = l + 1;
        }
        let mut k = ky1;
        let mut k1 = k + 1;
        while !(yi < ty[k1 - 1] || k == nk1y) {
            k = k1;
            k1 = k + 1;
        }
        let num = (l - kx1) * nyy + k - ky;
        nummer[im - 1] = index[num - 1];
        index[num - 1] = im;
    }
}

/// The minimum-norm least-squares solution of a rank-deficient banded triangular system. Returns `(sq, rank)`.
pub(crate) fn fprank(
    a: &mut [f64],
    f: &mut [f64],
    n: usize,
    m: usize,
    na: usize,
    tol: f64,
    c: &mut [f64],
) -> (f64, usize) {
    let m1 = m - 1;
    let mut nl = 0usize;
    let mut sq = 0.0_f64;
    let mut h = vec![0.0_f64; m + 1];
    for i in 1..=n {
        if a[i - 1] > tol {
            continue;
        }
        nl += 1;
        if i == n {
            continue;
        }
        let mut yi = f[i - 1];
        for j in 1..=m1 {
            h[j - 1] = a[(i - 1) + j * na];
        }
        h[m - 1] = 0.0;
        for ii in (i + 1)..=n {
            let i2 = (n - ii).min(m1);
            let piv = h[0];
            if piv == 0.0 {
                if i2 == 0 {
                    break;
                }
                for j in 1..=i2 {
                    h[j - 1] = h[j];
                }
                h[i2] = 0.0;
                continue;
            }
            let (cos, sin) = fpgivs(piv, &mut a[ii - 1]);
            fprota(cos, sin, &mut yi, &mut f[ii - 1]);
            if i2 == 0 {
                break;
            }
            for j in 1..=i2 {
                fprota(cos, sin, &mut h[j], &mut a[(ii - 1) + j * na]);
                h[j - 1] = h[j];
            }
            h[i2] = 0.0;
        }
        sq += yi * yi;
    }
    let rank = n - nl;

    let mut aa = vec![0.0_f64; n * m.max(1)];
    let mut ff = vec![0.0_f64; n + 1];
    let mut ii = 0usize;
    for i in 1..=n {
        if a[i - 1] <= tol {
            continue;
        }
        ii += 1;
        ff[ii - 1] = f[i - 1];
        aa[ii - 1] = a[i - 1];
        let mut jj = ii;
        let mut kk = 1usize;
        let mut j = i;
        let j1 = (j - 1).min(m1);
        if j1 == 0 {
            continue;
        }
        for k in 1..=j1 {
            j -= 1;
            if a[j - 1] <= tol {
                continue;
            }
            kk += 1;
            jj -= 1;
            aa[(jj - 1) + (kk - 1) * n] = a[(j - 1) + k * na];
        }
    }

    ii = 0;
    for i in 1..=n {
        if a[i - 1] > tol {
            ii += 1;
            continue;
        }
        if ii == 0 {
            continue;
        }
        let mut jj = 1usize;
        let mut j = i;
        let j1 = (j - 1).min(m1);
        for k in 1..=j1 {
            j -= 1;
            if a[j - 1] <= tol {
                continue;
            }
            h[jj - 1] = a[(j - 1) + k * na];
            jj += 1;
        }
        for kk in jj..=m {
            h[kk - 1] = 0.0;
        }
        jj = ii;
        for _ in 1..=ii {
            let j1 = (jj - 1).min(m1);
            let piv = h[0];
            if piv != 0.0 {
                let (cos, sin) = fpgivs(piv, &mut aa[jj - 1]);
                if j1 == 0 {
                    break;
                }
                let mut kk = jj;
                for j2 in 1..=j1 {
                    kk -= 1;
                    fprota(cos, sin, &mut h[j2], &mut aa[(kk - 1) + j2 * n]);
                    h[j2 - 1] = h[j2];
                }
            } else {
                if j1 == 0 {
                    break;
                }
                for j2 in 1..=j1 {
                    h[j2 - 1] = h[j2];
                }
            }
            jj -= 1;
            h[j1] = 0.0;
        }
    }

    ff[rank - 1] /= aa[rank - 1];
    let mut i = rank - 1;
    if i != 0 {
        for j in 2..=rank {
            let mut store = ff[i - 1];
            let i1 = (j - 1).min(m1);
            let mut k = i;
            for ii in 1..=i1 {
                k += 1;
                store -= ff[k - 1] * aa[(i - 1) + ii * n];
            }
            ff[i - 1] = store / aa[i - 1];
            i -= 1;
        }
    }

    ff[0] /= aa[0];
    if rank > 1 {
        for j in 2..=rank {
            let mut store = ff[j - 1];
            let i1 = (j - 1).min(m1);
            let mut k = j;
            for ii in 1..=i1 {
                k -= 1;
                store -= ff[k - 1] * aa[(k - 1) + ii * n];
            }
            ff[j - 1] = store / aa[j - 1];
        }
    }

    let mut k = 0usize;
    for i in 1..=n {
        let mut store = 0.0_f64;
        if a[i - 1] > tol {
            k += 1;
        }
        let j1 = i.min(m);
        let mut kk = k;
        let mut ij = i + 1;
        for j in 1..=j1 {
            ij -= 1;
            if a[ij - 1] <= tol {
                continue;
            }
            store += a[(ij - 1) + (j - 1) * na] * ff[kk - 1];
            kk -= 1;
        }
        c[i - 1] = store;
    }

    let mut stor3 = 0.0_f64;
    for i in 1..=n {
        if a[i - 1] > tol {
            continue;
        }
        let mut store = f[i - 1];
        let i1 = (n - i).min(m1);
        if i1 != 0 {
            for j in 1..=i1 {
                let ij = i + j;
                store -= c[ij - 1] * a[(i - 1) + j * na];
            }
        }
        stor3 += (a[i - 1] * c[i - 1]) * ((a[i - 1] * c[i - 1]) - store - store);
    }
    sq += stor3;
    (sq, rank)
}

/// The rational-interpolation step of the smoothing-parameter iteration; adjusts `p1, f1, p3, f3` as FITPACK does.
pub(crate) fn fprati(
    p1: &mut f64,
    f1: &mut f64,
    p2: f64,
    f2: f64,
    p3: &mut f64,
    f3: &mut f64,
) -> f64 {
    let p = if *p3 > 0.0 {
        let h1 = *f1 * (f2 - *f3);
        let h2 = f2 * (*f3 - *f1);
        let h3 = *f3 * (*f1 - f2);
        -(*p1 * p2 * h3 + p2 * *p3 * h1 + *p3 * *p1 * h2) / (*p1 * h1 + p2 * h2 + *p3 * h3)
    } else {
        (*p1 * (*f1 - *f3) * f2 - p2 * (f2 - *f3) * *f1) / ((*f1 - f2) * *f3)
    };
    if f2 < 0.0 {
        *p3 = p2;
        *f3 = f2;
    } else {
        *p1 = p2;
        *f1 = f2;
    }
    p
}

/// `surfit`: a weighted least-squares (`iopt = -1`, knots given) or smoothing (`iopt = 0`) spline surface of degrees
/// `kx`, `ky` for scattered data. `tx` and `ty` are the buffers of length `nmax` (holding the interior knots for
/// `iopt = -1`, with `nx`, `ny` the knot counts).
pub(crate) fn surfit(
    iopt: i32,
    x: &[f64],
    y: &[f64],
    z: &[f64],
    w: &[f64],
    xb: f64,
    xe: f64,
    yb: f64,
    ye: f64,
    kx: usize,
    ky: usize,
    s: f64,
    nxest: usize,
    nyest: usize,
    eps: f64,
    nx_in: usize,
    ny_in: usize,
    tx_in: &[f64],
    ty_in: &[f64],
) -> SurfitOutput {
    let nmax = nxest.max(nyest);
    let m = x.len();
    let mut out = SurfitOutput {
        nx: nx_in,
        tx: Vec::new(),
        ny: ny_in,
        ty: Vec::new(),
        c: Vec::new(),
        fp: 0.0,
        ier: 10,
    };
    let maxit = 20;
    let tol = 0.001;

    // data check
    if eps <= 0.0 || eps >= 1.0 {
        return out;
    }
    if kx == 0 || kx > 5 || ky == 0 || ky > 5 {
        return out;
    }
    let kx1 = kx + 1;
    let ky1 = ky + 1;
    if !(-1..=1).contains(&iopt) {
        return out;
    }
    if m < kx1 * ky1 {
        return out;
    }
    let nminx = 2 * kx1;
    if nxest < nminx || nxest > nmax {
        return out;
    }
    let nminy = 2 * ky1;
    if nyest < nminy || nyest > nmax {
        return out;
    }
    if xb >= xe || yb >= ye {
        return out;
    }
    for i in 0..m {
        if w[i] <= 0.0 || x[i] < xb || x[i] > xe || y[i] < yb || y[i] > ye {
            return out;
        }
    }
    let mut tx = vec![0.0_f64; nmax + 1];
    let mut ty = vec![0.0_f64; nmax + 1];
    tx[..tx_in.len().min(nmax)].copy_from_slice(&tx_in[..tx_in.len().min(nmax)]);
    ty[..ty_in.len().min(nmax)].copy_from_slice(&ty_in[..ty_in.len().min(nmax)]);
    if iopt < 0 {
        if nx_in < nminx || nx_in > nxest {
            return out;
        }
        let nxk = nx_in - kx1;
        tx[kx1 - 1] = xb;
        tx[nxk] = xe;
        for i in kx1..=nxk {
            if tx[i] <= tx[i - 1] {
                return out;
            }
        }
        if ny_in < nminy || ny_in > nyest {
            return out;
        }
        let nyk = ny_in - ky1;
        ty[ky1 - 1] = yb;
        ty[nyk] = ye;
        for i in ky1..=nyk {
            if ty[i] <= ty[i - 1] {
                return out;
            }
        }
    } else if s < 0.0 {
        return out;
    }
    out.ier = 0;

    let nxk_est = nxest - kx1;
    let nyk_est = nyest - ky1;
    let ncest = nxk_est * nyk_est;
    let nmx = nxest - nminx + 1;
    let nmy = nyest - nminy + 1;
    let nrint_est = nmx + nmy;
    let nreg_est = nmx * nmy;
    let mut ib1 = kx * nyk_est + ky1;
    let jb1 = ky * nxk_est + kx1;
    let mut ib3 = kx1 * nyk_est + 1;
    if ib1 > jb1 {
        ib1 = jb1;
        ib3 = ky1 * nxk_est + 1;
    }
    let km1 = kx.max(ky) + 1;
    let km2 = km1 + 1;
    let nest = nmax;
    let nc = ncest;

    // working storage of fpsurf
    let mut xs = x.to_vec();
    let mut ys = y.to_vec();
    let mut fp0 = 0.0_f64;
    let mut fp = 0.0_f64;
    let mut fpint = vec![0.0_f64; nrint_est.max(1)];
    let mut coord = vec![0.0_f64; nrint_est.max(1)];
    let mut f = vec![0.0_f64; nc.max(1)];
    let mut ff = vec![0.0_f64; nc.max(1)];
    let ia = ib1.max(ib3) + 1;
    let mut a = vec![0.0_f64; nc.max(1) * ia];
    let mut q = vec![0.0_f64; nc.max(1) * ia];
    let mut bx = vec![0.0_f64; nest * km2];
    let mut by = vec![0.0_f64; nest * km2];
    let mut spx = vec![0.0_f64; m * km1];
    let mut spy = vec![0.0_f64; m * km1];
    let mut h = vec![0.0_f64; ia + 1];
    let mut index = vec![0usize; nreg_est.max(1)];
    let mut nummer = vec![0usize; m];
    let mut c = vec![0.0_f64; nc.max(1)];
    let mut ier = 0i32;
    let mut nx;
    let mut ny;

    let mut ichang: i32 = -1;
    let mut x0 = xb;
    let mut x1 = xe;
    let mut y0 = yb;
    let mut y1 = ye;
    let mut kx = kx;
    let mut ky = ky;
    let mut kx1 = kx1;
    let mut ky1 = ky1;
    let mut nxe = nxest;
    let mut nye = nyest;
    let eps = eps.sqrt();
    let mut acc = 0.0_f64;
    let (mut nxx, mut nyy);
    let (mut nk1x, mut nk1y, mut ncof);
    let mut iband = 0usize;
    let mut iband1 = 0usize;
    let mut nreg = 0usize;
    let mut nrint = 0usize;
    let mut rank;
    let mut fpms = 0.0_f64;

    if iopt < 0 {
        nx = nx_in;
        ny = ny_in;
    } else {
        // iopt == 0 (iopt == 1 is not reachable from the wrappers)
        acc = tol * s;
        nx = nminx;
        ny = nminy;
        ier = -2;
    }
    nxx = 0;
    nyy = 0;
    nk1x = 0;
    nk1y = 0;
    ncof = 0;
    rank = 0;

    'interp: {
        // part 1
        for _iter in 1..=m {
            let mut l = nx;
            for i in 1..=kx1 {
                tx[i - 1] = x0;
                tx[l - 1] = x1;
                l -= 1;
            }
            l = ny;
            for i in 1..=ky1 {
                ty[i - 1] = y0;
                ty[l - 1] = y1;
                l -= 1;
            }
            nxx = nx - 2 * kx1 + 1;
            nyy = ny - 2 * ky1 + 1;
            nrint = nxx + nyy;
            nreg = nxx * nyy;

            iband1 = kx * (ny - ky1) + ky;
            let l2 = ky * (nx - kx1) + kx;
            if iband1 > l2 {
                iband1 = l2;
                ichang = -ichang;
                std::mem::swap(&mut xs, &mut ys);
                std::mem::swap(&mut x0, &mut y0);
                std::mem::swap(&mut x1, &mut y1);
                let n = nx.min(ny);
                for i in 0..n {
                    std::mem::swap(&mut tx[i], &mut ty[i]);
                }
                if nx < ny {
                    tx[n..ny].copy_from_slice(&ty[n..ny]);
                } else if nx > ny {
                    ty[n..nx].copy_from_slice(&tx[n..nx]);
                }
                std::mem::swap(&mut nx, &mut ny);
                std::mem::swap(&mut nxe, &mut nye);
                std::mem::swap(&mut nxx, &mut nyy);
                std::mem::swap(&mut kx, &mut ky);
                kx1 = kx + 1;
                ky1 = ky + 1;
            }
            iband = iband1 + 1;

            fporde(
                &xs,
                &ys,
                m,
                kx,
                ky,
                &tx,
                nx,
                &ty,
                ny,
                &mut nummer,
                &mut index,
                nreg,
            );
            nk1x = nx - kx1;
            nk1y = ny - ky1;
            ncof = nk1x * nk1y;

            for i in 1..=ncof {
                f[i - 1] = 0.0;
                for j in 1..=iband {
                    a[(i - 1) + (j - 1) * nc] = 0.0;
                }
            }
            fp = 0.0;

            let mut hx = [0.0_f64; 6];
            let mut hy = [0.0_f64; 6];
            for num in 1..=nreg {
                let num1 = num - 1;
                let lx = num1 / nyy;
                let l1 = lx + kx1;
                let ly = num1 - lx * nyy;
                let l2 = ly + ky1;
                let jrot = lx * nk1y + ly;
                let mut inn = index[num - 1];
                while inn != 0 {
                    let wi = w[inn - 1];
                    let zi0 = z[inn - 1] * wi;
                    let mut zi = zi0;
                    fpbspl(&tx, kx, xs[inn - 1], l1, &mut hx);
                    fpbspl(&ty, ky, ys[inn - 1], l2, &mut hy);
                    for i in 1..=kx1 {
                        spx[(inn - 1) + (i - 1) * m] = hx[i - 1];
                    }
                    for i in 1..=ky1 {
                        spy[(inn - 1) + (i - 1) * m] = hy[i - 1];
                    }
                    for i in 1..=iband {
                        h[i - 1] = 0.0;
                    }
                    let mut i1 = 0usize;
                    for i in 1..=kx1 {
                        let hxi = hx[i - 1];
                        let mut j1 = i1;
                        for j in 1..=ky1 {
                            j1 += 1;
                            h[j1 - 1] = hxi * hy[j - 1] * wi;
                        }
                        i1 += nk1y;
                    }
                    let mut irot = jrot;
                    for i in 1..=iband {
                        irot += 1;
                        let piv = h[i - 1];
                        if piv == 0.0 {
                            continue;
                        }
                        let (cos, sin) = fpgivs(piv, &mut a[irot - 1]);
                        fprota(cos, sin, &mut zi, &mut f[irot - 1]);
                        if i == iband {
                            break;
                        }
                        let mut i2 = 1usize;
                        for j in (i + 1)..=iband {
                            i2 += 1;
                            fprota(cos, sin, &mut h[j - 1], &mut a[(irot - 1) + (i2 - 1) * nc]);
                        }
                    }
                    fp += zi * zi;
                    inn = nummer[inn - 1];
                }
            }

            let mut dmax = 0.0_f64;
            for i in 1..=ncof {
                if a[i - 1] > dmax {
                    dmax = a[i - 1];
                }
            }
            let sigma = eps * dmax;
            let rank_deficient = (1..=ncof).any(|i| a[i - 1] <= sigma);
            if rank_deficient {
                for i in 1..=ncof {
                    ff[i - 1] = f[i - 1];
                    for j in 1..=iband {
                        q[(i - 1) + (j - 1) * nc] = a[(i - 1) + (j - 1) * nc];
                    }
                }
                let (sq, rk) = fprank(&mut q, &mut ff, ncof, iband, nc, sigma, &mut c);
                rank = rk;
                for i in 1..=ncof {
                    q[i - 1] /= dmax;
                }
                fp += sq;
            } else {
                fpback(&a, &f, ncof, iband, &mut c, nc);
                rank = ncof;
                for i in 1..=ncof {
                    q[i - 1] = a[i - 1] / dmax;
                }
            }
            if ier == -2 {
                fp0 = fp;
            }

            if iopt < 0 {
                if ncof != rank {
                    ier = -(rank as i32);
                }
                break 'interp;
            }
            fpms = fp - s;
            if fpms.abs() <= acc {
                if fp <= 0.0 {
                    ier = -1;
                    fp = 0.0;
                }
                if ncof != rank {
                    ier = -(rank as i32);
                }
                break 'interp;
            }
            if fpms < 0.0 {
                break;
            }
            if ncof > m {
                ier = 4;
                break 'interp;
            }
            ier = 0;

            for i in 1..=nrint {
                fpint[i - 1] = 0.0;
                coord[i - 1] = 0.0;
            }
            for num in 1..=nreg {
                let num1 = num - 1;
                let lx = num1 / nyy;
                let l1 = lx + 1;
                let ly = num1 - lx * nyy;
                let l2 = ly + 1 + nxx;
                let jrot = lx * nk1y + ly;
                let mut inn = index[num - 1];
                while inn != 0 {
                    let mut store = 0.0_f64;
                    let mut i1 = jrot;
                    for i in 1..=kx1 {
                        let hxi = spx[(inn - 1) + (i - 1) * m];
                        let mut j1 = i1;
                        for j in 1..=ky1 {
                            j1 += 1;
                            store += hxi * spy[(inn - 1) + (j - 1) * m] * c[j1 - 1];
                        }
                        i1 += nk1y;
                    }
                    let wz = w[inn - 1] * (z[inn - 1] - store);
                    store = wz.powi(2);
                    fpint[l1 - 1] += store;
                    coord[l1 - 1] += store * xs[inn - 1];
                    fpint[l2 - 1] += store;
                    coord[l2 - 1] += store * ys[inn - 1];
                    inn = nummer[inn - 1];
                }
            }

            // where to add a knot
            loop {
                let mut lbest = 0usize;
                let mut fpmax = 0.0_f64;
                let mut l1 = 1usize;
                let mut l2 = nrint;
                if nx == nxe {
                    l1 = nxx + 1;
                }
                if ny == nye {
                    l2 = nxx;
                }
                if l1 > l2 {
                    ier = 1;
                    break 'interp;
                }
                for i in l1..=l2 {
                    if fpmax < fpint[i - 1] {
                        lbest = i;
                        fpmax = fpint[i - 1];
                    }
                }
                if lbest == 0 {
                    ier = 5;
                    break 'interp;
                }
                let arg = coord[lbest - 1] / fpint[lbest - 1];
                if lbest <= nxx {
                    let jxy = lbest + kx1;
                    fpint[lbest - 1] = 0.0;
                    let fac1 = tx[jxy - 1] - arg;
                    let fac2 = arg - tx[jxy - 2];
                    if fac1 > 10.0 * fac2 || fac2 > 10.0 * fac1 {
                        continue;
                    }
                    let mut j = nx;
                    for _ in jxy..=nx {
                        tx[j] = tx[j - 1];
                        j -= 1;
                    }
                    tx[jxy - 1] = arg;
                    nx += 1;
                    break;
                }
                let jxy = lbest + ky1 - nxx;
                fpint[lbest - 1] = 0.0;
                let fac1 = ty[jxy - 1] - arg;
                let fac2 = arg - ty[jxy - 2];
                if fac1 > 10.0 * fac2 || fac2 > 10.0 * fac1 {
                    continue;
                }
                let mut j = ny;
                for _ in jxy..=ny {
                    ty[j] = ty[j - 1];
                    j -= 1;
                }
                ty[jxy - 1] = arg;
                ny += 1;
                break;
            }
        }

        if ier == -2 {
            break 'interp;
        }

        // part 2: the smoothing spline
        let kx2 = kx1 + 1;
        if nk1x != kx1 {
            fpdisc(&tx, nx, kx2, &mut bx, nmax);
        }
        let ky2 = ky1 + 1;
        if nk1y != ky1 {
            fpdisc(&ty, ny, ky2, &mut by, nmax);
        }

        let mut p1 = 0.0_f64;
        let mut f1 = fp0 - s;
        let mut p3 = -1.0_f64;
        let mut f3 = fpms;
        let mut p = 0.0_f64;
        for i in 1..=ncof {
            p += a[i - 1];
        }
        p = ncof as f64 / p;

        let iband3 = kx1 * nk1y;
        let iband4 = iband3 + 1;
        let mut ich1 = 0;
        let mut ich3 = 0;

        for iter in 1..=maxit {
            let pinv = 1.0 / p;
            for i in 1..=ncof {
                ff[i - 1] = f[i - 1];
                for j in 1..=iband {
                    q[(i - 1) + (j - 1) * nc] = a[(i - 1) + (j - 1) * nc];
                }
                for j in (iband + 1)..=iband4 {
                    q[(i - 1) + (j - 1) * nc] = 0.0;
                }
            }
            let mut zi;
            if nk1y != ky1 {
                for i in ky2..=nk1y {
                    let ii = i - ky1;
                    for j in 1..=nk1x {
                        for l in 0..iband {
                            h[l] = 0.0;
                        }
                        for l in 0..ky2 {
                            h[l] = by[(ii - 1) + l * nmax] * pinv;
                        }
                        zi = 0.0_f64;
                        let jrot = (j - 1) * nk1y + ii;
                        for irot in jrot..=ncof {
                            let piv = h[0];
                            let i2 = iband1.min(ncof - irot);
                            if piv != 0.0 {
                                let (cos, sin) = fpgivs(piv, &mut q[irot - 1]);
                                fprota(cos, sin, &mut zi, &mut ff[irot - 1]);
                                if i2 == 0 {
                                    break;
                                }
                                for l in 1..=i2 {
                                    fprota(cos, sin, &mut h[l], &mut q[(irot - 1) + l * nc]);
                                }
                            } else if i2 == 0 {
                                break;
                            }
                            for l in 0..i2 {
                                h[l] = h[l + 1];
                            }
                            h[i2] = 0.0;
                        }
                    }
                }
            }
            if nk1x != kx1 {
                for i in kx2..=nk1x {
                    let ii = i - kx1;
                    for j in 1..=nk1y {
                        for l in 0..iband4 {
                            h[l] = 0.0;
                        }
                        let mut j1 = 1usize;
                        for l in 1..=kx2 {
                            h[j1 - 1] = bx[(ii - 1) + (l - 1) * nmax] * pinv;
                            j1 += nk1y;
                        }
                        zi = 0.0_f64;
                        let jrot = (i - kx2) * nk1y + j;
                        for irot in jrot..=ncof {
                            let piv = h[0];
                            let i2 = iband3.min(ncof - irot);
                            if piv != 0.0 {
                                let (cos, sin) = fpgivs(piv, &mut q[irot - 1]);
                                fprota(cos, sin, &mut zi, &mut ff[irot - 1]);
                                if i2 == 0 {
                                    break;
                                }
                                for l in 1..=i2 {
                                    fprota(cos, sin, &mut h[l], &mut q[(irot - 1) + l * nc]);
                                }
                            } else if i2 == 0 {
                                break;
                            }
                            for l in 0..i2 {
                                h[l] = h[l + 1];
                            }
                            h[i2] = 0.0;
                        }
                    }
                }
            }

            let mut dmax = 0.0_f64;
            for i in 1..=ncof {
                if q[i - 1] > dmax {
                    dmax = q[i - 1];
                }
            }
            let sigma = eps * dmax;
            let rank_deficient = (1..=ncof).any(|i| q[i - 1] <= sigma);
            if rank_deficient {
                let (_sq, rk) = fprank(&mut q, &mut ff, ncof, iband4, nc, sigma, &mut c);
                rank = rk;
            } else {
                fpback(&q, &ff, ncof, iband4, &mut c, nc);
                rank = ncof;
            }
            for i in 0..ncof {
                q[i] /= dmax;
            }

            fp = 0.0;
            for num in 1..=nreg {
                let num1 = num - 1;
                let lx = num1 / nyy;
                let ly = num1 - lx * nyy;
                let jrot = lx * nk1y + ly;
                let mut inn = index[num - 1];
                while inn != 0 {
                    let mut store = 0.0_f64;
                    let mut i1 = jrot;
                    for i in 1..=kx1 {
                        let hxi = spx[(inn - 1) + (i - 1) * m];
                        let mut j1 = i1;
                        for j in 1..=ky1 {
                            j1 += 1;
                            store += hxi * spy[(inn - 1) + (j - 1) * m] * c[j1 - 1];
                        }
                        i1 += nk1y;
                    }
                    let wz = w[inn - 1] * (z[inn - 1] - store);
                    fp += wz.powi(2);
                    inn = nummer[inn - 1];
                }
            }

            fpms = fp - s;
            if fpms.abs() <= acc {
                if ncof != rank {
                    ier = -(rank as i32);
                }
                break 'interp;
            }
            if iter == maxit {
                ier = 3;
                break 'interp;
            }
            let p2 = p;
            let f2 = fpms;
            if ich3 == 0 {
                if (f2 - f3) > acc {
                    if f2 < 0.0 {
                        ich3 = 1;
                    }
                } else {
                    p3 = p2;
                    f3 = f2;
                    p *= 0.04;
                    if p <= p1 {
                        p = p1 * 0.9 + p2 * 0.1;
                    }
                    continue;
                }
            }
            if ich1 == 0 {
                if (f1 - f2) > acc {
                    if f2 > 0.0 {
                        ich1 = 1;
                    }
                } else {
                    p1 = p2;
                    f1 = f2;
                    p /= 0.04;
                    if p3 >= 0.0 && p >= p3 {
                        p = p2 * 0.1 + p3 * 0.9;
                    }
                    continue;
                }
            }
            if f2 >= f1 || f2 <= f3 {
                ier = 2;
                break 'interp;
            }
            p = fprati(&mut p1, &mut f1, p2, f2, &mut p3, &mut f3);
        }
    }

    // interpolating_solution: restore the original orientation
    if ichang >= 0 {
        let mut l1 = 1usize;
        for i in 1..=nk1x {
            let mut l2 = i;
            for _ in 1..=nk1y {
                f[l2 - 1] = c[l1 - 1];
                l1 += 1;
                l2 += nk1x;
            }
        }
        c[..ncof].copy_from_slice(&f[..ncof]);
        let n = nx.min(ny);
        for i in 0..n {
            std::mem::swap(&mut tx[i], &mut ty[i]);
        }
        if nx < ny {
            tx[n..ny].copy_from_slice(&ty[n..ny]);
        } else if nx > ny {
            ty[n..nx].copy_from_slice(&tx[n..nx]);
        }
        std::mem::swap(&mut nx, &mut ny);
        std::mem::swap(&mut kx, &mut ky);
    }

    out.nx = nx;
    out.ny = ny;
    out.tx = tx[..nx].to_vec();
    out.ty = ty[..ny].to_vec();
    out.c = c[..ncof.min(c.len())].to_vec();
    out.fp = fp;
    out.ier = ier;
    let _ = (kx, ky, kx1, ky1);
    out
}
