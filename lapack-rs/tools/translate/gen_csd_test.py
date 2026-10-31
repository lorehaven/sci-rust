helper = '''
fn rand_unitary<T, R>(m: usize, rng: &mut Rng) -> Vec<T>
where
    T: Elem + Scalar<Real = R>,
    R: RealScalar + Number,
{
    let mut a: Vec<T> = (0..m * m).map(|_| <T as Elem>::sample(rng)).collect();
    for j in 0..m {
        for k in 0..j {
            let mut r = T::zero();
            for i in 0..m {
                r = r + a[i + k * m].conjugate() * a[i + j * m];
            }
            for i in 0..m {
                let t = a[i + k * m] * r;
                a[i + j * m] = a[i + j * m] - t;
            }
        }
        let mut nrm = R::zero();
        for i in 0..m {
            nrm = nrm + (a[i + j * m].conjugate() * a[i + j * m]).real_part();
        }
        let s = R::one() / nrm.sqrt();
        for i in 0..m {
            a[i + j * m] = a[i + j * m].scale_real(s);
        }
    }
    a
}

/// The `r x c` block of the `m x m` matrix `x` starting at `(i0, j0)` with leading dimension `ld`.
fn sub_block<T: Copy + Default>(x: &[T], m: usize, i0: usize, j0: usize, r: usize, c: usize, ld: usize) -> Vec<T> {
    let mut out = vec![T::default(); ld.max(1) * c.max(1)];
    for j in 0..c {
        for i in 0..r {
            out[i + j * ld] = x[(i0 + i) + (j0 + j) * m];
        }
    }
    out
}
'''
t2 = '''
fn check_csd2_@P@(name: &str, seed: u64) {
    use lapack_rs::csd as q;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    for (m, p, qq) in [(6usize, 3usize, 3usize), (8, 4, 3), (8, 3, 4), (10, 6, 2), (10, 2, 6), (9, 4, 4), (12, 5, 5), (12, 7, 3), (12, 3, 8), (15, 8, 6)] {
        for (ju1, ju2, jv1, jc) in [(true, true, true, "YYY"), (false, true, false, "NYN"), (true, false, true, "YNY")] {
            let mut rng = Rng::new(seed + (m * 31 + p * 7 + qq) as u64 + jc.len() as u64 * jc.as_bytes()[0] as u64);
            let x = rand_unitary::<T, R>(m, &mut rng);
            let (ldx11, ldx21) = (p + 1, m - p + 1);
            let x11 = sub_block(&x, m, 0, 0, p, qq, ldx11);
            let x21 = sub_block(&x, m, p, 0, m - p, qq, ldx21);
            let r = p.min(m - p).min(qq).min(m - qq);
            let (ldu1, ldu2, ldv1t) = (p.max(1), (m - p).max(1), qq.max(1));
            let (u10, u20, v10) = (vec![zt; ldu1 * p.max(1)], vec![zt; ldu2 * (m - p).max(1)], vec![zt; ldv1t * qq.max(1)]);
            let (mi, pi, qi) = (m as i32, p as i32, qq as i32);
            let (l11, l21, lu1, lu2, lv) = (ldx11 as i32, ldx21 as i32, ldu1 as i32, ldu2 as i32, ldv1t as i32);
            let ch = |b: bool| (if b { b'Y' } else { b'N' }) as std::os::raw::c_char;
            let (c1, c2, c3) = (ch(ju1), ch(ju2), ch(jv1));
@QUERY@
            let (mut x11_r, mut x21_r, mut th_r, mut u1_r, mut u2_r, mut v1_r, mut w_r, mut iw_r) = (
                FortranArray::new(&x11, &[ldx11, qq.max(1)]),
                FortranArray::new(&x21, &[ldx21, qq.max(1)]),
                FortranArray::new(&vec![-1.0 as R; r.max(1)], &[r.max(1)]),
                FortranArray::new(&u10, &[ldu1, p.max(1)]),
                FortranArray::new(&u20, &[ldu2, (m - p).max(1)]),
                FortranArray::new(&v10, &[ldv1t, qq.max(1)]),
                FortranArray::new(&vec![zt; lw], &[lw]),
                FortranArray::new(&vec![0i32; m.max(1)], &[m.max(1)]),
            );
@RCALL@
            let (mut x11_f, mut x21_f, mut th_f, mut u1_f, mut u2_f, mut v1_f) = (x11.clone(), x21.clone(), vec![-1.0 as R; r.max(1)], u10.clone(), u20.clone(), v10.clone());
            let mut w_f = vec![zt; lw];
            let mut iw_f = vec![0i32; m.max(1)];
            let mut info_f = 0i32;
@FCALL@
            let cs = format!("{name} m={m} p={p} q={qq} {jc}");
            assert_eq!(info_r, info_f, "info {cs}");
            cnt += usize::from(info_f == 0);
            assert_bit_exact(x11_r.get_data(), &x11_f, "csd2 x11", &cs);
            assert_bit_exact(x21_r.get_data(), &x21_f, "csd2 x21", &cs);
            assert_bit_exact(th_r.get_data(), &th_f, "csd2 theta", &cs);
            assert_bit_exact(u1_r.get_data(), &u1_f, "csd2 u1", &cs);
            assert_bit_exact(u2_r.get_data(), &u2_f, "csd2 u2", &cs);
            assert_bit_exact(v1_r.get_data(), &v1_f, "csd2 v1t", &cs);
            assert_bit_exact(&w_r.get_data()[..1], &w_f[..1], "csd2 work1", &cs);
        }
    }
    assert!(cnt > 15, "{name}: vacuous");
}
'''
real_q = '''            let mut q_w = vec![zt; 1];
            let (mut q_x11, mut q_x21, mut q_th, mut q_u1, mut q_u2, mut q_v) = (x11.clone(), x21.clone(), vec![0.0 as R; r.max(1)], u10.clone(), u20.clone(), v10.clone());
            let mut q_iw = vec![0i32; m.max(1)];
            let mut q_info = 0i32;
            unsafe { ffi_gen::@P@orcsd2by1_(&c1, &c2, &c3, &mi, &pi, &qi, q_x11.as_mut_ptr(), &l11, q_x21.as_mut_ptr(), &l21, q_th.as_mut_ptr(), q_u1.as_mut_ptr(), &lu1, q_u2.as_mut_ptr(), &lu2, q_v.as_mut_ptr(), &lv, q_w.as_mut_ptr(), &-1, q_iw.as_mut_ptr(), &mut q_info, 1, 1, 1) };
            let lw = q_w[0].real_part() as usize;
            let lwi = lw as i32;'''
real_r = '''            let info_r = q::@P@orcsd2by1(ju1, ju2, jv1, mi, pi, qi, &mut x11_r, l11, &mut x21_r, l21, &mut th_r, &mut u1_r, lu1, &mut u2_r, lu2, &mut v1_r, lv, &mut w_r, &mut iw_r).unwrap();'''
real_f = '''            unsafe { ffi_gen::@P@orcsd2by1_(&c1, &c2, &c3, &mi, &pi, &qi, x11_f.as_mut_ptr(), &l11, x21_f.as_mut_ptr(), &l21, th_f.as_mut_ptr(), u1_f.as_mut_ptr(), &lu1, u2_f.as_mut_ptr(), &lu2, v1_f.as_mut_ptr(), &lv, w_f.as_mut_ptr(), &lwi, iw_f.as_mut_ptr(), &mut info_f, 1, 1, 1) };'''
cplx_q = '''            let mut q_w = vec![zt; 1];
            let mut q_rw = vec![0.0 as R; 1];
            let (mut q_x11, mut q_x21, mut q_th, mut q_u1, mut q_u2, mut q_v) = (x11.clone(), x21.clone(), vec![0.0 as R; r.max(1)], u10.clone(), u20.clone(), v10.clone());
            let mut q_iw = vec![0i32; m.max(1)];
            let mut q_info = 0i32;
            unsafe { ffi_gen::@P@uncsd2by1_(&c1, &c2, &c3, &mi, &pi, &qi, q_x11.as_mut_ptr(), &l11, q_x21.as_mut_ptr(), &l21, q_th.as_mut_ptr(), q_u1.as_mut_ptr(), &lu1, q_u2.as_mut_ptr(), &lu2, q_v.as_mut_ptr(), &lv, q_w.as_mut_ptr(), &-1, q_rw.as_mut_ptr(), &-1, q_iw.as_mut_ptr(), &mut q_info, 1, 1, 1) };
            let lw = q_w[0].real_part() as usize;
            let lwi = lw as i32;
            let lrw = (q_rw[0] as usize).max(1);
            let lrwi = lrw as i32;'''
cplx_r = '''            let mut rw_r = FortranArray::new(&vec![0.0 as R; lrw], &[lrw]);
            let info_r = q::@P@uncsd2by1(ju1, ju2, jv1, mi, pi, qi, &mut x11_r, l11, &mut x21_r, l21, &mut th_r, &mut u1_r, lu1, &mut u2_r, lu2, &mut v1_r, lv, &mut w_r, &mut rw_r, &mut iw_r).unwrap();'''
cplx_f = '''            let mut rw_f = vec![0.0 as R; lrw];
            unsafe { ffi_gen::@P@uncsd2by1_(&c1, &c2, &c3, &mi, &pi, &qi, x11_f.as_mut_ptr(), &l11, x21_f.as_mut_ptr(), &l21, th_f.as_mut_ptr(), u1_f.as_mut_ptr(), &lu1, u2_f.as_mut_ptr(), &lu2, v1_f.as_mut_ptr(), &lv, w_f.as_mut_ptr(), &lwi, rw_f.as_mut_ptr(), &lrwi, iw_f.as_mut_ptr(), &mut info_f, 1, 1, 1) };'''
def inst(tm, p, t, r, q, rr, f):
    s = tm.replace('@QUERY@', q).replace('@RCALL@', rr).replace('@FCALL@', f)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r)
out = helper
out += inst(t2,'s','f32','f32',real_q,real_r,real_f)+inst(t2,'d','f64','f64',real_q,real_r,real_f)+inst(t2,'c','Complex<f32>','f32',cplx_q,cplx_r,cplx_f)+inst(t2,'z','Complex<f64>','f64',cplx_q,cplx_r,cplx_f)
out += '''
#[test]
fn parity_csd_2by1() {
    check_csd2_s("s", 24100);
    check_csd2_d("d", 24200);
    check_csd2_c("c", 24300);
    check_csd2_z("z", 24400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
