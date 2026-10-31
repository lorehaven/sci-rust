head = '''
fn check_ggsvd3_@P@(name: &str, seed: u64) {
    use lapack_rs::gsvd as q;
    use lapack_rs::options::GsvdVec;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    for (m, n, p) in [(3usize, 3usize, 3usize), (5, 4, 3), (4, 6, 5), (10, 8, 6), (6, 10, 12), (20, 15, 10), (12, 12, 12)] {
        for (ju, jv, jq, jc) in [(GsvdVec::Compute, GsvdVec::Compute, GsvdVec::Compute, "UVQ"), (GsvdVec::None, GsvdVec::None, GsvdVec::None, "NNN"), (GsvdVec::Compute, GsvdVec::None, GsvdVec::Compute, "UNQ")] {
            for variant in 0..2u64 {
                let mut rng = Rng::new(seed + (m * 31 + n * 7 + p) as u64 + variant * 13);
                let (lda, ldb) = (m + 1, p + 1);
                let a0: Vec<T> = (0..lda * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                let mut b0: Vec<T> = (0..ldb * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                if variant == 1 && n > 2 { for i in 0..p { b0[i + (n - 1) * ldb] = b0[i]; } }
                let (ldu, ldv, ldq) = (m.max(1), p.max(1), n.max(1));
                let (mi, ni, pi, ldai, ldbi, ldui, ldvi, ldqi) = (m as i32, n as i32, p as i32, lda as i32, ldb as i32, ldu as i32, ldv as i32, ldq as i32);
                let ch = |c: u8| c as std::os::raw::c_char;
                let (cu, cv, cq) = (ch(jc.as_bytes()[0]), ch(jc.as_bytes()[1]), ch(jc.as_bytes()[2]));
@QUERY@
                let (mut a_r, mut b_r, mut al_r, mut be_r, mut u_r, mut v_r, mut q_r, mut w_r, mut iw_r) = (
                    FortranArray::new(&a0, &[lda, n]), FortranArray::new(&b0, &[ldb, n]),
                    FortranArray::new(&vec![-1.0 as R; n], &[n]), FortranArray::new(&vec![-1.0 as R; n], &[n]),
                    FortranArray::new(&vec![zt; ldu * m.max(1)], &[ldu, m.max(1)]), FortranArray::new(&vec![zt; ldv * p.max(1)], &[ldv, p.max(1)]),
                    FortranArray::new(&vec![zt; ldq * n], &[ldq, n]), FortranArray::new(&vec![zt; lw], &[lw]), FortranArray::new(&vec![0i32; n], &[n]),
                );
@RCALL@
                let (mut a_f, mut b_f, mut al_f, mut be_f, mut u_f, mut v_f, mut q_f, mut w_f, mut iw_f) = (a0.clone(), b0.clone(), vec![-1.0 as R; n], vec![-1.0 as R; n], vec![zt; ldu * m.max(1)], vec![zt; ldv * p.max(1)], vec![zt; ldq * n], vec![zt; lw], vec![0i32; n]);
                let (mut k_f, mut l_f, mut info_f) = (0i32, 0i32, 0i32);
@FCALL@
                let cs = format!("{name} {m}x{n} p={p} {jc} var={variant}");
                assert_eq!((k_r, l_r, info_r), (k_f, l_f, info_f), "k/l/info {cs}");
                cnt += usize::from(info_f == 0);
                assert_bit_exact(a_r.get_data(), &a_f, "ggsvd3 a", &cs);
                assert_bit_exact(b_r.get_data(), &b_f, "ggsvd3 b", &cs);
                assert_bit_exact(al_r.get_data(), &al_f, "ggsvd3 alpha", &cs);
                assert_bit_exact(be_r.get_data(), &be_f, "ggsvd3 beta", &cs);
                assert_bit_exact(u_r.get_data(), &u_f, "ggsvd3 u", &cs);
                assert_bit_exact(v_r.get_data(), &v_f, "ggsvd3 v", &cs);
                assert_bit_exact(q_r.get_data(), &q_f, "ggsvd3 q", &cs);
                assert_eq!(iw_r.get_data(), &iw_f[..], "iwork {cs}");
                assert_bit_exact(&w_r.get_data()[..1], &w_f[..1], "ggsvd3 work1", &cs);
            }
        }
    }
    assert!(cnt > 20, "{name}: vacuous");
}
'''
real_q = '''                let mut q_w = vec![zt; 1];
                let (mut qa, mut qb, mut qal, mut qbe, mut qu, mut qv, mut qq, mut qiw) = (a0.clone(), b0.clone(), vec![0.0 as R; n], vec![0.0 as R; n], vec![zt; ldu * m.max(1)], vec![zt; ldv * p.max(1)], vec![zt; ldq * n], vec![0i32; n]);
                let (mut qk, mut ql, mut qinfo) = (0i32, 0i32, 0i32);
                unsafe { ffi_gen::@P@ggsvd3_(&cu, &cv, &cq, &mi, &ni, &pi, &mut qk, &mut ql, qa.as_mut_ptr(), &ldai, qb.as_mut_ptr(), &ldbi, qal.as_mut_ptr(), qbe.as_mut_ptr(), qu.as_mut_ptr(), &ldui, qv.as_mut_ptr(), &ldvi, qq.as_mut_ptr(), &ldqi, q_w.as_mut_ptr(), &-1, qiw.as_mut_ptr(), &mut qinfo, 1, 1, 1) };
                let lw = q_w[0].real_part() as usize;
                let lwi = lw as i32;'''
real_r = '''                let (k_r, l_r, info_r) = q::@P@ggsvd3(ju, jv, jq, mi, ni, pi, &mut a_r, ldai, &mut b_r, ldbi, &mut al_r, &mut be_r, &mut u_r, ldui, &mut v_r, ldvi, &mut q_r, ldqi, &mut w_r, &mut iw_r).unwrap();'''
real_f = '''                unsafe { ffi_gen::@P@ggsvd3_(&cu, &cv, &cq, &mi, &ni, &pi, &mut k_f, &mut l_f, a_f.as_mut_ptr(), &ldai, b_f.as_mut_ptr(), &ldbi, al_f.as_mut_ptr(), be_f.as_mut_ptr(), u_f.as_mut_ptr(), &ldui, v_f.as_mut_ptr(), &ldvi, q_f.as_mut_ptr(), &ldqi, w_f.as_mut_ptr(), &lwi, iw_f.as_mut_ptr(), &mut info_f, 1, 1, 1) };'''
cplx_q = '''                let mut q_w = vec![zt; 1];
                let (mut qa, mut qb, mut qal, mut qbe, mut qu, mut qv, mut qq, mut qiw) = (a0.clone(), b0.clone(), vec![0.0 as R; n], vec![0.0 as R; n], vec![zt; ldu * m.max(1)], vec![zt; ldv * p.max(1)], vec![zt; ldq * n], vec![0i32; n]);
                let mut qrw = vec![0.0 as R; 2 * n];
                let (mut qk, mut ql, mut qinfo) = (0i32, 0i32, 0i32);
                unsafe { ffi_gen::@P@ggsvd3_(&cu, &cv, &cq, &mi, &ni, &pi, &mut qk, &mut ql, qa.as_mut_ptr(), &ldai, qb.as_mut_ptr(), &ldbi, qal.as_mut_ptr(), qbe.as_mut_ptr(), qu.as_mut_ptr(), &ldui, qv.as_mut_ptr(), &ldvi, qq.as_mut_ptr(), &ldqi, q_w.as_mut_ptr(), &-1, qrw.as_mut_ptr(), qiw.as_mut_ptr(), &mut qinfo, 1, 1, 1) };
                let lw = q_w[0].real_part() as usize;
                let lwi = lw as i32;'''
cplx_r = '''                let mut rw_r = FortranArray::new(&vec![0.0 as R; 2 * n], &[2 * n]);
                let (k_r, l_r, info_r) = q::@P@ggsvd3(ju, jv, jq, mi, ni, pi, &mut a_r, ldai, &mut b_r, ldbi, &mut al_r, &mut be_r, &mut u_r, ldui, &mut v_r, ldvi, &mut q_r, ldqi, &mut w_r, &mut rw_r, &mut iw_r).unwrap();'''
cplx_f = '''                let mut rw_f = vec![0.0 as R; 2 * n];
                unsafe { ffi_gen::@P@ggsvd3_(&cu, &cv, &cq, &mi, &ni, &pi, &mut k_f, &mut l_f, a_f.as_mut_ptr(), &ldai, b_f.as_mut_ptr(), &ldbi, al_f.as_mut_ptr(), be_f.as_mut_ptr(), u_f.as_mut_ptr(), &ldui, v_f.as_mut_ptr(), &ldvi, q_f.as_mut_ptr(), &ldqi, w_f.as_mut_ptr(), &lwi, rw_f.as_mut_ptr(), iw_f.as_mut_ptr(), &mut info_f, 1, 1, 1) };'''
def inst(p, t, r, qq, rr, f):
    s = head.replace('@QUERY@', qq).replace('@RCALL@', rr).replace('@FCALL@', f)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r)
out = inst('s','f32','f32',real_q,real_r,real_f)+inst('d','f64','f64',real_q,real_r,real_f)+inst('c','Complex<f32>','f32',cplx_q,cplx_r,cplx_f)+inst('z','Complex<f64>','f64',cplx_q,cplx_r,cplx_f)
out += '''
#[test]
fn parity_ggsvd3() {
    check_ggsvd3_s("s", 30100);
    check_ggsvd3_d("d", 30200);
    check_ggsvd3_c("c", 30300);
    check_ggsvd3_z("z", 30400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
