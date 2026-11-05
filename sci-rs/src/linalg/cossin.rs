//! `scipy.linalg.cossin`: the cosine-sine decomposition of a partitioned orthogonal matrix, by LAPACK's `dorcsd`.

use fortran_array::prelude::*;
use lapack_rs::options::{Signs, Trans};
use num_rs::ndarray::NdArray;

use super::glue::{
    dim, dims, finite, from_fortran, from_lapack, ints, lin_alg, to_fortran, value_error, work,
};
use crate::Result;

fn block(x: &NdArray<f64>, r0: usize, r1: usize, c0: usize, c1: usize) -> Result<NdArray<f64>> {
    let (_, n) = dims(x)?;
    let d = x.to_vec();
    let mut out = Vec::with_capacity((r1 - r0) * (c1 - c0));
    for i in r0..r1 {
        out.extend_from_slice(&d[i * n + c0..i * n + c1]);
    }
    NdArray::from_vec(out, &[r1 - r0, c1 - c0])
}

/// Places `b` (row-major `br x bc`) at `(r0, c0)` of the row-major `m x m` data.
fn put(dst: &mut [f64], m: usize, r0: usize, c0: usize, b: &NdArray<f64>) -> Result<()> {
    let (br, bc) = dims(b)?;
    let d = b.to_vec();
    for i in 0..br {
        for j in 0..bc {
            dst[(r0 + i) * m + c0 + j] = d[i * bc + j];
        }
    }
    Ok(())
}

struct Csd {
    theta: Vec<f64>,
    u1: FortranArray<f64>,
    u2: FortranArray<f64>,
    v1t: FortranArray<f64>,
    v2t: FortranArray<f64>,
}

fn flip(t: Trans) -> Trans {
    if t == Trans::NoTranspose {
        Trans::Transpose
    } else {
        Trans::NoTranspose
    }
}

fn flip_signs(s: Signs) -> Signs {
    if s == Signs::Default {
        Signs::Other
    } else {
        Signs::Default
    }
}

/// LAPACK's `dorcsd`, with its two reductions (swapping the roles of rows and columns, and of the last columns) done here so that
/// the routine itself is only called in the configuration that does not recurse.
fn csd_rec(
    m: usize,
    p: usize,
    q: usize,
    x: [&mut FortranArray<f64>; 4],
    ld: [i32; 4],
    trans: Trans,
    signs: Signs,
) -> Result<Csd> {
    let [x11, x12, x21, x22] = x;
    let (mp, mq) = (m - p, m - q);
    if p.min(mp) < q.min(mq) {
        let c = csd_rec(
            m,
            q,
            p,
            [x11, x21, x12, x22],
            [ld[0], ld[2], ld[1], ld[3]],
            flip(trans),
            flip_signs(signs),
        )?;
        return Ok(Csd {
            theta: c.theta,
            u1: c.v1t,
            u2: c.v2t,
            v1t: c.u1,
            v2t: c.u2,
        });
    }
    if mq < q {
        let c = csd_rec(
            m,
            mp,
            mq,
            [x22, x21, x12, x11],
            [ld[3], ld[2], ld[1], ld[0]],
            trans,
            flip_signs(signs),
        )?;
        return Ok(Csd {
            theta: c.theta,
            u1: c.u2,
            u2: c.u1,
            v1t: c.v2t,
            v2t: c.v1t,
        });
    }
    let r = p.min(q).min(mp).min(mq);
    let mut theta = work(r);
    let mut u1 = FortranArray::from_vec(vec![0.0; p * p], &[p, p][..]);
    let mut u2 = FortranArray::from_vec(vec![0.0; mp * mp], &[mp, mp][..]);
    let mut v1t = FortranArray::from_vec(vec![0.0; q * q], &[q, q][..]);
    let mut v2t = FortranArray::from_vec(vec![0.0; mq * mq], &[mq, mq][..]);
    let (ldu1, ldu2, ldv1, ldv2) = (dim(p.max(1)), dim(mp.max(1)), dim(q.max(1)), dim(mq.max(1)));
    let lwork = lapack_rs::csd::dorcsd_work_size(
        true,
        true,
        true,
        true,
        trans,
        signs,
        dim(m),
        dim(p),
        dim(q),
        ld[0],
        ld[1],
        ld[2],
        ld[3],
        ldu1,
        ldu2,
        ldv1,
        ldv2,
    )
    .map_err(|e| from_lapack(&e))?;
    let mut w = work(usize::try_from(lwork).unwrap_or(1).max(1) + 100 * m + 4200);
    let mut iwork = ints(m);
    let info = lapack_rs::csd::dorcsd(
        true,
        true,
        true,
        true,
        trans,
        signs,
        dim(m),
        dim(p),
        dim(q),
        x11,
        ld[0],
        x12,
        ld[1],
        x21,
        ld[2],
        x22,
        ld[3],
        &mut theta,
        &mut u1,
        ldu1,
        &mut u2,
        ldu2,
        &mut v1t,
        ldv1,
        &mut v2t,
        ldv2,
        &mut w,
        &mut iwork,
    )
    .map_err(|e| from_lapack(&e))?;
    if info > 0 {
        return Err(lin_alg(format!("dorcsd did not converge: {info}")));
    }
    Ok(Csd {
        theta: theta.get_data().iter().take(r).copied().collect(),
        u1,
        u2,
        v1t,
        v2t,
    })
}

/// `scipy.linalg.cossin(X, p, q, swap_sign)`: `X = U CS VDH` for an orthogonal `X` split after `p` rows and `q` columns; returns
/// `(U, CS, VDH)`, all square of the order of `X`.
///
/// # Errors
/// `ValueError` unless `X` is square and `0 < p, q < m`; `LinAlgError` if the iteration does not converge.
pub fn cossin(
    x: &NdArray<f64>,
    p: usize,
    q: usize,
    swap_sign: bool,
) -> Result<(NdArray<f64>, NdArray<f64>, NdArray<f64>)> {
    finite(x)?;
    let (m, n) = dims(x)?;
    if m != n {
        return Err(value_error(format!(
            "Cosine Sine decomposition only supports square matrices, got ({m}, {n})"
        )));
    }
    if p == 0 || p >= m {
        return Err(value_error(format!("invalid p={p}, 0<p<{m} must hold")));
    }
    if q == 0 || q >= m {
        return Err(value_error(format!("invalid q={q}, 0<q<{m} must hold")));
    }
    let (mp, mq) = (m - p, m - q);
    let mut x11 = to_fortran(&block(x, 0, p, 0, q)?)?;
    let mut x12 = to_fortran(&block(x, 0, p, q, m)?)?;
    let mut x21 = to_fortran(&block(x, p, m, 0, q)?)?;
    let mut x22 = to_fortran(&block(x, p, m, q, m)?)?;
    let r = p.min(q).min(mp).min(mq);
    let signs = if swap_sign {
        Signs::Other
    } else {
        Signs::Default
    };
    let ld = [dim(p), dim(p), dim(mp), dim(mp)];
    let Csd {
        theta,
        u1,
        u2,
        v1t,
        v2t,
    } = csd_rec(
        m,
        p,
        q,
        [&mut x11, &mut x12, &mut x21, &mut x22],
        ld,
        Trans::NoTranspose,
        signs,
    )?;
    let th: Vec<f64> = theta;
    let mut u = vec![0.0; m * m];
    put(&mut u, m, 0, 0, &from_fortran(&u1, p, p, p)?)?;
    put(&mut u, m, p, p, &from_fortran(&u2, mp, mp, mp)?)?;
    let mut vdh = vec![0.0; m * m];
    put(&mut vdh, m, 0, 0, &from_fortran(&v1t, q, q, q)?)?;
    put(&mut vdh, m, q, q, &from_fortran(&v2t, mq, mq, mq)?)?;
    // the middle factor, with the identity blocks of the rectangular cases
    let (n11, n12) = (p.min(q) - r, p.min(mq) - r);
    let (n21, n22) = (mp.min(q) - r, mp.min(mq) - r);
    let mut cs = vec![0.0; m * m];
    let mut set = |i: usize, j: usize, v: f64| cs[i * m + j] = v;
    for k in 0..n11 {
        set(k, k, 1.0);
    }
    for k in 0..n12 {
        set(
            n11 + r + k,
            n11 + n21 + n22 + 2 * r + k,
            if swap_sign { 1.0 } else { -1.0 },
        );
    }
    for k in 0..n21 {
        set(
            p + n22 + r + k,
            n11 + r + k,
            if swap_sign { -1.0 } else { 1.0 },
        );
    }
    for k in 0..n22 {
        set(p + k, q + k, 1.0);
    }
    for (k, &angle) in th.iter().enumerate().take(r) {
        let (c, s) = (angle.cos(), angle.sin());
        set(n11 + k, n11 + k, c);
        set(p + n22 + k, n11 + r + n21 + n22 + k, c);
        set(
            n11 + k,
            n11 + n21 + n22 + r + k,
            if swap_sign { s } else { -s },
        );
        set(p + n22 + k, n11 + k, if swap_sign { -s } else { s });
    }
    Ok((
        NdArray::from_vec(u, &[m, m])?,
        NdArray::from_vec(cs, &[m, m])?,
        NdArray::from_vec(vdh, &[m, m])?,
    ))
}
