head = '''
fn check_gesvdq_@P@(name: &str, seed: u64) {
    use lapack_rs::gesvdq as q;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    for (m, n) in [(1usize, 1usize), (3, 3), (5, 3), (8, 8), (12, 7), (20, 12), (30, 30)] {
        for (jobs, jb) in [("ANNAA", 0u64), ("EPTSV", 1), ("LPNRR", 2), ("RNTFA", 3), ("NNNNN", 4), ("APNSN", 5)] {
            for variant in 0..2u64 {
                let mut rng = Rng::new(seed + (m * 31 + n * 7) as u64 + jb * 3 + variant * 11);
                let lda = m + 1;
                let mut a0: Vec<T> = (0..lda * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                if variant == 1 && n > 2 { for i in 0..m { a0[i + (n - 1) * lda] = a0[i]; } }
                let (ldu, ldv) = (m.max(1), n.max(1));
                let jb_ = jobs.as_bytes();
                let (joba, jobp, jobr, jobu, jobv) = (jb_[0] as char, jb_[1] as char, jb_[2] as char, jb_[3] as char, jb_[4] as char);
                let ucols = if jobu == 'A' { m } else if jobu == 'S' || jobu == 'R' { n } else { 1 };
                let vcols = if jobv == 'A' || jobv == 'V' || jobv == 'R' { n } else { 1 };
                let (mi, ni, ldai, ldui, ldvi) = (m as i32, n as i32, lda as i32, ldu as i32, ldv as i32);
                let cc = |c: char| (c as u8) as std::os::raw::c_char;
                let (c1, c2, c3, c4, c5) = (cc(joba), cc(jobp), cc(jobr), cc(jobu), cc(jobv));
@QUERY@
                let (mut a_r, mut s_r, mut u_r, mut v_r) = (
                    FortranArray::new(&a0, &[lda, n]), FortranArray::new(&vec![-1.0 as R; n], &[n]),
                    FortranArray::new(&vec![zt; ldu * ucols.max(1)], &[ldu, ucols.max(1)]), FortranArray::new(&vec![zt; ldv * vcols.max(1)], &[ldv, vcols.max(1)]),
                );
                let mut iw_r = FortranArray::new(&vec![0i32; liw], &[liw]);
@RCALL@
                let (mut a_f, mut s_f, mut u_f, mut v_f) = (a0.clone(), vec![-1.0 as R; n], vec![zt; ldu * ucols.max(1)], vec![zt; ldv * vcols.max(1)]);
                let mut iw_f = vec![0i32; liw];
                let (mut nr_f, mut info_f) = (0i32, 0i32);
@FCALL@
                let cs = format!("{name} {m}x{n} {jobs} var={variant}");
                assert_eq!((nr_r, info_r), (nr_f, info_f), "numrank/info {cs}");
                cnt += usize::from(info_f == 0);
                assert_bit_exact(a_r.get_data(), &a_f, "gesvdq a", &cs);
                assert_bit_exact(s_r.get_data(), &s_f, "gesvdq s", &cs);
                assert_bit_exact(u_r.get_data(), &u_f, "gesvdq u", &cs);
                assert_bit_exact(v_r.get_data(), &v_f, "gesvdq v", &cs);
                assert_eq!(iw_r.get_data(), &iw_f[..], "iwork {cs}");
                assert_bit_exact(&w_r.get_data()[..2.min(lw)], &w_f[..2.min(lw)], "gesvdq work", &cs);
            }
        }
    }
    assert!(cnt > 30, "{name}: vacuous");
}
'''
real_q = '''                let (mut qw, mut qrw, mut qiw) = (vec![zt; 2], vec![0.0 as R; 2], vec![0i32; 2]);
                let (mut qa, mut qs, mut qu, mut qv) = (a0.clone(), vec![0.0 as R; n], vec![zt; ldu * ucols.max(1)], vec![zt; ldv * vcols.max(1)]);
                let (mut qnr, mut qinfo) = (0i32, 0i32);
                unsafe { ffi_gen::@P@gesvdq_(&c1, &c2, &c3, &c4, &c5, &mi, &ni, qa.as_mut_ptr(), &ldai, qs.as_mut_ptr(), qu.as_mut_ptr(), &ldui, qv.as_mut_ptr(), &ldvi, &mut qnr, qiw.as_mut_ptr(), &-1, qw.as_mut_ptr(), &-1, qrw.as_mut_ptr(), &-1, &mut qinfo, 1, 1, 1, 1, 1) };
                let liw = (qiw[0] as usize).max(1);
                let lw = (qw[0] as usize).max(1);
                let lrw = (qrw[0] as usize).max(1);
                let (liwi, lwi, lrwi) = (liw as i32, lw as i32, lrw as i32);
                let mut w_r = FortranArray::new(&vec![zt; lw], &[lw]);
                let mut rw_r = FortranArray::new(&vec![0.0 as R; lrw], &[lrw]);'''
real_r = '''                let (nr_r, info_r) = q::@P@gesvdq(joba, jobp, jobr, jobu, jobv, mi, ni, &mut a_r, ldai, &mut s_r, &mut u_r, ldui, &mut v_r, ldvi, &mut iw_r, &mut w_r, &mut rw_r).unwrap();'''
real_f = '''                let (mut w_f, mut rw_f) = (vec![zt; lw], vec![0.0 as R; lrw]);
                unsafe { ffi_gen::@P@gesvdq_(&c1, &c2, &c3, &c4, &c5, &mi, &ni, a_f.as_mut_ptr(), &ldai, s_f.as_mut_ptr(), u_f.as_mut_ptr(), &ldui, v_f.as_mut_ptr(), &ldvi, &mut nr_f, iw_f.as_mut_ptr(), &liwi, w_f.as_mut_ptr(), &lwi, rw_f.as_mut_ptr(), &lrwi, &mut info_f, 1, 1, 1, 1, 1) };'''
cplx_q = '''                let (mut qw, mut qrw, mut qiw) = (vec![zt; 2], vec![0.0 as R; 2], vec![0i32; 2]);
                let (mut qa, mut qs, mut qu, mut qv) = (a0.clone(), vec![0.0 as R; n], vec![zt; ldu * ucols.max(1)], vec![zt; ldv * vcols.max(1)]);
                let (mut qnr, mut qinfo) = (0i32, 0i32);
                unsafe { ffi_gen::@P@gesvdq_(&c1, &c2, &c3, &c4, &c5, &mi, &ni, qa.as_mut_ptr(), &ldai, qs.as_mut_ptr(), qu.as_mut_ptr(), &ldui, qv.as_mut_ptr(), &ldvi, &mut qnr, qiw.as_mut_ptr(), &-1, qw.as_mut_ptr(), &-1, qrw.as_mut_ptr(), &-1, &mut qinfo, 1, 1, 1, 1, 1) };
                let liw = (qiw[0] as usize).max(1);
                let lw = (qw[0].real_part() as usize).max(1);
                let lrw = (qrw[0] as usize).max(1);
                let (liwi, lwi, lrwi) = (liw as i32, lw as i32, lrw as i32);
                let mut w_r = FortranArray::new(&vec![zt; lw], &[lw]);
                let mut rw_r = FortranArray::new(&vec![0.0 as R; lrw], &[lrw]);'''
cplx_r = real_r
cplx_f = real_f
def inst(p, t, r, qq, rr, f):
    s = head.replace('@QUERY@', qq).replace('@RCALL@', rr).replace('@FCALL@', f)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r)
out = inst('s','f32','f32',real_q,real_r,real_f)+inst('d','f64','f64',real_q,real_r,real_f)+inst('c','Complex<f32>','f32',cplx_q,cplx_r,cplx_f)+inst('z','Complex<f64>','f64',cplx_q,cplx_r,cplx_f)
out += '''
#[test]
fn parity_gesvdq() {
    check_gesvdq_s("s", 31100);
    check_gesvdq_d("d", 31200);
    check_gesvdq_c("c", 31300);
    check_gesvdq_z("z", 31400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
