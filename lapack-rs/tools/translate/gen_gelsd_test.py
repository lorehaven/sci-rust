head = '''
fn check_gelsd_@P@(name: &str, seed: u64) {
    use lapack_rs::gelsd as q;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut nz = 0usize;
    for (m, n, nrhs) in [(0usize, 0usize, 1usize), (1, 1, 1), (3, 3, 2), (6, 3, 2), (3, 6, 2), (9, 9, 4), (20, 7, 3), (7, 20, 3), (30, 30, 3), (40, 35, 2), (35, 40, 2), (60, 60, 3), (90, 30, 2)] {
        for variant in 0..4u64 {
            let mut rng = Rng::new(seed + (m * 31 + n * 7) as u64 + variant * 1000);
            let (lda, ldb) = (m.max(1) + (variant as usize % 2), m.max(n).max(1));
            let mut a0: Vec<T> = (0..lda * n.max(1)).map(|_| <T as Elem>::sample(&mut rng)).collect();
            let b0: Vec<T> = (0..ldb * nrhs).map(|_| <T as Elem>::sample(&mut rng)).collect();
            match variant {
                1 => { if n >= 2 { for i in 0..m { a0[i + (n - 1) * lda] = a0[i]; } } }
                2 => { for v in &mut a0 { *v = v.scale_real(<R as Elem>::from_f64(1e-30)); } }
                3 => { for v in &mut a0 { *v = v.scale_real(<R as Elem>::from_f64(1e30)); } }
                _ => {}
            }
            let (mi, ni, nrhsi, ldai, ldbi) = (m as i32, n as i32, nrhs as i32, lda as i32, ldb as i32);
            let rcond: R = if variant == 1 { -1.0 } else { 1e-3 };
            let mn = m.min(n);
            let mut q_w = vec![zt; 1];
            let mut q_iw = vec![0i32; 1];
            let mut q_info = 0i32;
            let mut s_q = vec![0.0 as R; mn.max(1)];
            let (mut dummy_a, mut dummy_b) = (a0.clone(), b0.clone());
            let mut rank_q = 0i32;
@QCALL@
            let lw = q_w[0].real_part() as usize;
            let liw = (q_iw[0] as usize).max(1);
@SIZES@
            let lwi = lw as i32;
            let (mut a_r, mut b_r) = (FortranArray::new(&a0, &[lda, n.max(1)]), FortranArray::new(&b0, &[ldb, nrhs]));
            let mut s_r = FortranArray::new(&vec![-1.0 as R; mn.max(1)], &[mn.max(1)]);
            let mut w_r = FortranArray::new(&vec![zt; lw], &[lw]);
            let mut iw_r = FortranArray::new(&vec![0i32; liw], &[liw]);
@RCALL@
            let (mut a_f, mut b_f) = (a0.clone(), b0.clone());
            let mut s_f = vec![-1.0 as R; mn.max(1)];
            let mut w_f = vec![zt; lw];
            let mut iw_f = vec![0i32; liw];
            let (mut rank_f, mut info_f) = (0i32, 0i32);
@FCALL@
            let cs = format!("{name} {m}x{n} nrhs={nrhs} var={variant} lw={lw}");
            assert_eq!(info_r, info_f, "info {cs}");
            assert_eq!(rank_r, rank_f, "rank {cs}");
            nz += usize::from(rank_f > 0);
            assert_bit_exact(a_r.get_data(), &a_f, "gelsd a", &cs);
            assert_bit_exact(b_r.get_data(), &b_f, "gelsd b", &cs);
            assert_bit_exact(s_r.get_data(), &s_f, "gelsd s", &cs);
            assert_bit_exact(&w_r.get_data()[..1], &w_f[..1], "gelsd work1", &cs);
        }
    }
    assert!(nz > 10, "{name}: vacuous");
}
'''
real_q = '''            unsafe { ffi_gen::@P@gelsd_(&mi, &ni, &nrhsi, dummy_a.as_mut_ptr(), &ldai, dummy_b.as_mut_ptr(), &ldbi, s_q.as_mut_ptr(), &rcond, &mut rank_q, q_w.as_mut_ptr(), &-1, q_iw.as_mut_ptr(), &mut q_info) };'''
real_sizes = ''
real_r = '''            let (rank_r, info_r) = q::@P@gelsd(mi, ni, nrhsi, &mut a_r, ldai, &mut b_r, ldbi, &mut s_r, rcond, &mut w_r, &mut iw_r).unwrap();'''
real_f = '''            unsafe { ffi_gen::@P@gelsd_(&mi, &ni, &nrhsi, a_f.as_mut_ptr(), &ldai, b_f.as_mut_ptr(), &ldbi, s_f.as_mut_ptr(), &rcond, &mut rank_f, w_f.as_mut_ptr(), &lwi, iw_f.as_mut_ptr(), &mut info_f) };'''
cplx_q = '''            let mut q_rw = vec![0.0 as R; 1];
            unsafe { ffi_gen::@P@gelsd_(&mi, &ni, &nrhsi, dummy_a.as_mut_ptr(), &ldai, dummy_b.as_mut_ptr(), &ldbi, s_q.as_mut_ptr(), &rcond, &mut rank_q, q_w.as_mut_ptr(), &-1, q_rw.as_mut_ptr(), q_iw.as_mut_ptr(), &mut q_info) };'''
cplx_sizes = '''            let lrw = (q_rw[0] as usize).max(1);'''
cplx_r = '''            let mut rw_r = FortranArray::new(&vec![0.0 as R; lrw], &[lrw]);
            let (rank_r, info_r) = q::@P@gelsd(mi, ni, nrhsi, &mut a_r, ldai, &mut b_r, ldbi, &mut s_r, rcond, &mut w_r, &mut rw_r, &mut iw_r).unwrap();'''
cplx_f = '''            let mut rw_f = vec![0.0 as R; lrw];
            unsafe { ffi_gen::@P@gelsd_(&mi, &ni, &nrhsi, a_f.as_mut_ptr(), &ldai, b_f.as_mut_ptr(), &ldbi, s_f.as_mut_ptr(), &rcond, &mut rank_f, w_f.as_mut_ptr(), &lwi, rw_f.as_mut_ptr(), iw_f.as_mut_ptr(), &mut info_f) };'''
def inst(p, t, r, q, sz, rr, f):
    s = head.replace('@QCALL@', q).replace('@SIZES@', sz).replace('@RCALL@', rr).replace('@FCALL@', f)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r)
out = inst('s','f32','f32',real_q,real_sizes,real_r,real_f)+inst('d','f64','f64',real_q,real_sizes,real_r,real_f)+inst('c','Complex<f32>','f32',cplx_q,cplx_sizes,cplx_r,cplx_f)+inst('z','Complex<f64>','f64',cplx_q,cplx_sizes,cplx_r,cplx_f)
out += '''
#[test]
fn parity_gelsd() {
    check_gelsd_s("s", 22100);
    check_gelsd_d("d", 22200);
    check_gelsd_c("c", 22300);
    check_gelsd_z("z", 22400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
