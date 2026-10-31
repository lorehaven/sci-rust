t4 = '''
fn check_csd4_@P@(name: &str, seed: u64) {
    use lapack_rs::csd as q;
    use lapack_rs::options::{Signs, Trans};
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    for (m, p, qq) in [(6usize, 3usize, 3usize), (8, 4, 3), (8, 3, 4), (10, 6, 2), (9, 4, 4), (12, 5, 5), (12, 7, 3), (12, 3, 8), (15, 8, 6)] {
        for (trans, tc) in [(Trans::NoTranspose, b'N'), (Trans::Transpose, b'T')] {
            for (signs, sc) in [(Signs::Default, b'D'), (Signs::Other, b'O')] {
                let mut rng = Rng::new(seed + (m * 31 + p * 7 + qq) as u64 + tc as u64 + sc as u64);
                let mut x = rand_unitary::<T, R>(m, &mut rng);
                if tc == b'T' {
                    let xc = x.clone();
                    for i in 0..m { for j in 0..m { x[i + j * m] = xc[j + i * m]; } }
                }
                // X11 is p x q (q x p when transposed), and so on
                let (r11, c11, r12, c12, r21, c21, r22, c22) = if tc == b'N' {
                    (p, qq, p, m - qq, m - p, qq, m - p, m - qq)
                } else {
                    (qq, p, m - qq, p, qq, m - p, m - qq, m - p)
                };
                let (i12, j12, i21, j21, i22, j22) = if tc == b'N' { (0, qq, p, 0, p, qq) } else { (0, 0, 0, 0, 0, 0) };
                let _ = (i12, j12, i21, j21, i22, j22);
                let xs = |ri: usize, ci: usize, r: usize, c: usize, ld: usize| sub_block(&x, m, ri, ci, r, c, ld);
                let (lx11, lx12, lx21, lx22) = (r11 + 1, r12 + 1, r21 + 1, r22 + 1);
                let (b11, b12, b21, b22) = if tc == b'N' {
                    (xs(0, 0, r11, c11, lx11), xs(0, qq, r12, c12, lx12), xs(p, 0, r21, c21, lx21), xs(p, qq, r22, c22, lx22))
                } else {
                    (xs(0, 0, r11, c11, lx11), xs(qq, 0, r12, c12, lx12), xs(0, p, r21, c21, lx21), xs(qq, p, r22, c22, lx22))
                };
                let r = p.min(m - p).min(qq).min(m - qq);
                let (ldu1, ldu2, ldv1, ldv2) = (p.max(1), (m - p).max(1), qq.max(1), (m - qq).max(1));
                let (u10, u20, v10, v20) = (vec![zt; ldu1 * p.max(1)], vec![zt; ldu2 * (m - p).max(1)], vec![zt; ldv1 * qq.max(1)], vec![zt; ldv2 * (m - qq).max(1)]);
                let (mi, pi, qi) = (m as i32, p as i32, qq as i32);
                let (l11, l12, l21, l22, lu1, lu2, lv1, lv2) = (lx11 as i32, lx12 as i32, lx21 as i32, lx22 as i32, ldu1 as i32, ldu2 as i32, ldv1 as i32, ldv2 as i32);
                let y = b'Y' as std::os::raw::c_char;
                let (tch, sch) = (tc as std::os::raw::c_char, sc as std::os::raw::c_char);
@QUERY@
                let (mut x11_r, mut x12_r, mut x21_r, mut x22_r, mut th_r, mut u1_r, mut u2_r, mut v1_r, mut v2_r, mut w_r, mut iw_r) = (
                    FortranArray::new(&b11, &[lx11, c11.max(1)]),
                    FortranArray::new(&b12, &[lx12, c12.max(1)]),
                    FortranArray::new(&b21, &[lx21, c21.max(1)]),
                    FortranArray::new(&b22, &[lx22, c22.max(1)]),
                    FortranArray::new(&vec![-1.0 as R; r.max(1)], &[r.max(1)]),
                    FortranArray::new(&u10, &[ldu1, p.max(1)]),
                    FortranArray::new(&u20, &[ldu2, (m - p).max(1)]),
                    FortranArray::new(&v10, &[ldv1, qq.max(1)]),
                    FortranArray::new(&v20, &[ldv2, (m - qq).max(1)]),
                    FortranArray::new(&vec![zt; lw], &[lw]),
                    FortranArray::new(&vec![0i32; m.max(1)], &[m.max(1)]),
                );
@RCALL@
                let (mut x11_f, mut x12_f, mut x21_f, mut x22_f, mut th_f, mut u1_f, mut u2_f, mut v1_f, mut v2_f) = (b11.clone(), b12.clone(), b21.clone(), b22.clone(), vec![-1.0 as R; r.max(1)], u10.clone(), u20.clone(), v10.clone(), v20.clone());
                let mut w_f = vec![zt; lw];
                let mut iw_f = vec![0i32; m.max(1)];
                let mut info_f = 0i32;
@FCALL@
                let cs = format!("{name} m={m} p={p} q={qq} {}{}", tc as char, sc as char);
                assert_eq!(info_r, info_f, "info {cs}");
                cnt += usize::from(info_f == 0);
                assert_bit_exact(x11_r.get_data(), &x11_f, "csd x11", &cs);
                assert_bit_exact(x12_r.get_data(), &x12_f, "csd x12", &cs);
                assert_bit_exact(x21_r.get_data(), &x21_f, "csd x21", &cs);
                assert_bit_exact(x22_r.get_data(), &x22_f, "csd x22", &cs);
                assert_bit_exact(th_r.get_data(), &th_f, "csd theta", &cs);
                assert_bit_exact(u1_r.get_data(), &u1_f, "csd u1", &cs);
                assert_bit_exact(u2_r.get_data(), &u2_f, "csd u2", &cs);
                assert_bit_exact(v1_r.get_data(), &v1_f, "csd v1t", &cs);
                assert_bit_exact(v2_r.get_data(), &v2_f, "csd v2t", &cs);
                assert_bit_exact(&w_r.get_data()[..1], &w_f[..1], "csd work1", &cs);
            }
        }
    }
    assert!(cnt > 20, "{name}: vacuous");
}
'''
real_q = '''                let mut q_w = vec![zt; 1];
                let (mut q_x11, mut q_x12, mut q_x21, mut q_x22, mut q_th, mut q_u1, mut q_u2, mut q_v1, mut q_v2) = (b11.clone(), b12.clone(), b21.clone(), b22.clone(), vec![0.0 as R; r.max(1)], u10.clone(), u20.clone(), v10.clone(), v20.clone());
                let mut q_iw = vec![0i32; m.max(1)];
                let mut q_info = 0i32;
                unsafe { ffi_gen::@P@orcsd_(&y, &y, &y, &y, &tch, &sch, &mi, &pi, &qi, q_x11.as_mut_ptr(), &l11, q_x12.as_mut_ptr(), &l12, q_x21.as_mut_ptr(), &l21, q_x22.as_mut_ptr(), &l22, q_th.as_mut_ptr(), q_u1.as_mut_ptr(), &lu1, q_u2.as_mut_ptr(), &lu2, q_v1.as_mut_ptr(), &lv1, q_v2.as_mut_ptr(), &lv2, q_w.as_mut_ptr(), &-1, q_iw.as_mut_ptr(), &mut q_info, 1, 1, 1, 1, 1, 1) };
                let lw = q_w[0].real_part() as usize;
                let lwi = lw as i32;'''
real_r = '''                let info_r = q::@P@orcsd(true, true, true, true, trans, signs, mi, pi, qi, &mut x11_r, l11, &mut x12_r, l12, &mut x21_r, l21, &mut x22_r, l22, &mut th_r, &mut u1_r, lu1, &mut u2_r, lu2, &mut v1_r, lv1, &mut v2_r, lv2, &mut w_r, &mut iw_r).unwrap();'''
real_f = '''                unsafe { ffi_gen::@P@orcsd_(&y, &y, &y, &y, &tch, &sch, &mi, &pi, &qi, x11_f.as_mut_ptr(), &l11, x12_f.as_mut_ptr(), &l12, x21_f.as_mut_ptr(), &l21, x22_f.as_mut_ptr(), &l22, th_f.as_mut_ptr(), u1_f.as_mut_ptr(), &lu1, u2_f.as_mut_ptr(), &lu2, v1_f.as_mut_ptr(), &lv1, v2_f.as_mut_ptr(), &lv2, w_f.as_mut_ptr(), &lwi, iw_f.as_mut_ptr(), &mut info_f, 1, 1, 1, 1, 1, 1) };'''
cplx_q = '''                let mut q_w = vec![zt; 1];
                let mut q_rw = vec![0.0 as R; 1];
                let (mut q_x11, mut q_x12, mut q_x21, mut q_x22, mut q_th, mut q_u1, mut q_u2, mut q_v1, mut q_v2) = (b11.clone(), b12.clone(), b21.clone(), b22.clone(), vec![0.0 as R; r.max(1)], u10.clone(), u20.clone(), v10.clone(), v20.clone());
                let mut q_iw = vec![0i32; m.max(1)];
                let mut q_info = 0i32;
                unsafe { ffi_gen::@P@uncsd_(&y, &y, &y, &y, &tch, &sch, &mi, &pi, &qi, q_x11.as_mut_ptr(), &l11, q_x12.as_mut_ptr(), &l12, q_x21.as_mut_ptr(), &l21, q_x22.as_mut_ptr(), &l22, q_th.as_mut_ptr(), q_u1.as_mut_ptr(), &lu1, q_u2.as_mut_ptr(), &lu2, q_v1.as_mut_ptr(), &lv1, q_v2.as_mut_ptr(), &lv2, q_w.as_mut_ptr(), &-1, q_rw.as_mut_ptr(), &-1, q_iw.as_mut_ptr(), &mut q_info, 1, 1, 1, 1, 1, 1) };
                let lw = q_w[0].real_part() as usize;
                let lwi = lw as i32;
                let lrw = (q_rw[0] as usize).max(1);
                let lrwi = lrw as i32;'''
cplx_r = '''                let mut rw_r = FortranArray::new(&vec![0.0 as R; lrw], &[lrw]);
                let info_r = q::@P@uncsd(true, true, true, true, trans, signs, mi, pi, qi, &mut x11_r, l11, &mut x12_r, l12, &mut x21_r, l21, &mut x22_r, l22, &mut th_r, &mut u1_r, lu1, &mut u2_r, lu2, &mut v1_r, lv1, &mut v2_r, lv2, &mut w_r, &mut rw_r, &mut iw_r).unwrap();'''
cplx_f = '''                let mut rw_f = vec![0.0 as R; lrw];
                unsafe { ffi_gen::@P@uncsd_(&y, &y, &y, &y, &tch, &sch, &mi, &pi, &qi, x11_f.as_mut_ptr(), &l11, x12_f.as_mut_ptr(), &l12, x21_f.as_mut_ptr(), &l21, x22_f.as_mut_ptr(), &l22, th_f.as_mut_ptr(), u1_f.as_mut_ptr(), &lu1, u2_f.as_mut_ptr(), &lu2, v1_f.as_mut_ptr(), &lv1, v2_f.as_mut_ptr(), &lv2, w_f.as_mut_ptr(), &lwi, rw_f.as_mut_ptr(), &lrwi, iw_f.as_mut_ptr(), &mut info_f, 1, 1, 1, 1, 1, 1) };'''
def inst(tm, p, t, r, q, rr, f):
    s = tm.replace('@QUERY@', q).replace('@RCALL@', rr).replace('@FCALL@', f)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r)
out = inst(t4,'s','f32','f32',real_q,real_r,real_f)+inst(t4,'d','f64','f64',real_q,real_r,real_f)+inst(t4,'c','Complex<f32>','f32',cplx_q,cplx_r,cplx_f)+inst(t4,'z','Complex<f64>','f64',cplx_q,cplx_r,cplx_f)
out += '''
#[test]
fn parity_csd_full() {
    check_csd4_s("s", 25100);
    check_csd4_d("d", 25200);
    check_csd4_c("c", 25300);
    check_csd4_z("z", 25400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
