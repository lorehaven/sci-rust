head = '''
fn check_gelsy_@P@(name: &str, seed: u64) {
    use lapack_rs::gelsy as q;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut nz = 0usize;
    for (m, n, nrhs) in [(0usize, 0usize, 1usize), (1, 1, 1), (3, 3, 2), (6, 3, 2), (3, 6, 2), (9, 9, 4), (20, 7, 3), (7, 20, 3), (40, 30, 5)] {
        for variant in 0..5u64 {
            let mut rng = Rng::new(seed + (m * 31 + n * 7) as u64 + variant * 1000);
            let (lda, ldb) = (m.max(1) + (variant as usize % 2), m.max(n).max(1));
            let mut a0: Vec<T> = (0..lda * n.max(1)).map(|_| <T as Elem>::sample(&mut rng)).collect();
            let b0: Vec<T> = (0..ldb * nrhs).map(|_| <T as Elem>::sample(&mut rng)).collect();
            match variant {
                1 => {
                    if n >= 2 { for i in 0..m { a0[i + (n - 1) * lda] = a0[i]; } }
                }
                2 => { for v in &mut a0 { *v = v.scale_real(<R as Elem>::from_f64(1e-30)); } }
                3 => { for v in &mut a0 { *v = v.scale_real(<R as Elem>::from_f64(1e30)); } }
                _ => {}
            }
            let (mi, ni, nrhsi, ldai, ldbi) = (m as i32, n as i32, nrhs as i32, lda as i32, ldb as i32);
            let rcond: R = if variant == 4 { -1.0 } else { 1e-3 };
            let mn = m.min(n);
            let lwmin = if mn == 0 { 1 } else { mn + (2 * mn).max(n + 1).max(mn + nrhs) };
            // optimal size from the reference
            let mut q_w = vec![zt; 1];
            let mut q_info = 0i32;
            let mut jp = vec![0i32; n.max(1)];
            let mut dummy_a = a0.clone();
            let mut dummy_b = b0.clone();
            let mut rank_q = 0i32;
@QCALL@
            let lwopt = q_w[0].real_part() as usize;
            for lw in [lwopt, lwmin] {
                let lwi = lw as i32;
                let jp0: Vec<i32> = (0..n.max(1)).map(|i| if variant == 5 { 0 } else { i32::from(i % 3 == 0 && i < n) }).collect();
                let (mut a_r, mut b_r, mut j_r) = (
                    FortranArray::new(&a0, &[lda, n.max(1)]),
                    FortranArray::new(&b0, &[ldb, nrhs]),
                    FortranArray::new(&jp0, &[n.max(1)]),
                );
                let mut w_r = FortranArray::new(&vec![zt; lw], &[lw]);
@RCALL@
                let (mut a_f, mut b_f, mut j_f) = (a0.clone(), b0.clone(), jp0.clone());
                let mut w_f = vec![zt; lw];
                let (mut rank_f, mut info_f) = (0i32, 0i32);
@FCALL@
                let cs = format!("{name} {m}x{n} nrhs={nrhs} var={variant} lw={lw}");
                assert_eq!(info_f, 0);
                assert_eq!(rank_r, rank_f, "rank {cs}");
                nz += usize::from(rank_f > 0);
                assert_bit_exact(a_r.get_data(), &a_f, "gelsy a", &cs);
                assert_bit_exact(b_r.get_data(), &b_f, "gelsy b", &cs);
                assert_eq!(j_r.get_data(), &j_f[..], "jpvt {cs}");
                assert_bit_exact(&w_r.get_data()[..1], &w_f[..1], "gelsy work1", &cs);
            }
        }
    }
    assert!(nz > 5, "{name}: vacuous");
}
'''
real_q = '''            unsafe { ffi_gen::@P@gelsy_(&mi, &ni, &nrhsi, dummy_a.as_mut_ptr(), &ldai, dummy_b.as_mut_ptr(), &ldbi, jp.as_mut_ptr(), &rcond, &mut rank_q, q_w.as_mut_ptr(), &-1, &mut q_info) };'''
real_r = '''                let rank_r = q::@P@gelsy(mi, ni, nrhsi, &mut a_r, ldai, &mut b_r, ldbi, &mut j_r, rcond, &mut w_r).unwrap();'''
real_f = '''                unsafe { ffi_gen::@P@gelsy_(&mi, &ni, &nrhsi, a_f.as_mut_ptr(), &ldai, b_f.as_mut_ptr(), &ldbi, j_f.as_mut_ptr(), &rcond, &mut rank_f, w_f.as_mut_ptr(), &lwi, &mut info_f) };'''
cplx_q = '''            let mut q_rw = vec![0.0 as R; 2 * n.max(1)];
            unsafe { ffi_gen::@P@gelsy_(&mi, &ni, &nrhsi, dummy_a.as_mut_ptr(), &ldai, dummy_b.as_mut_ptr(), &ldbi, jp.as_mut_ptr(), &rcond, &mut rank_q, q_w.as_mut_ptr(), &-1, q_rw.as_mut_ptr(), &mut q_info) };'''
cplx_r = '''                let mut rw_r = FortranArray::new(&vec![0.0 as R; 2 * n.max(1)], &[2 * n.max(1)]);
                let rank_r = q::@P@gelsy(mi, ni, nrhsi, &mut a_r, ldai, &mut b_r, ldbi, &mut j_r, rcond, &mut w_r, &mut rw_r).unwrap();'''
cplx_f = '''                let mut rw_f = vec![0.0 as R; 2 * n.max(1)];
                unsafe { ffi_gen::@P@gelsy_(&mi, &ni, &nrhsi, a_f.as_mut_ptr(), &ldai, b_f.as_mut_ptr(), &ldbi, j_f.as_mut_ptr(), &rcond, &mut rank_f, w_f.as_mut_ptr(), &lwi, rw_f.as_mut_ptr(), &mut info_f) };'''
def inst(p, t, r, q, rr, f):
    s = head.replace('@QCALL@', q).replace('@RCALL@', rr).replace('@FCALL@', f)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r)
out = inst('s','f32','f32',real_q,real_r,real_f)+inst('d','f64','f64',real_q,real_r,real_f)+inst('c','Complex<f32>','f32',cplx_q,cplx_r,cplx_f)+inst('z','Complex<f64>','f64',cplx_q,cplx_r,cplx_f)
out += '''
#[test]
fn parity_gelsy() {
    check_gelsy_s("s", 19100);
    check_gelsy_d("d", 19200);
    check_gelsy_c("c", 19300);
    check_gelsy_z("z", 19400);
}
'''
p = '/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs'
open(p, 'a').write(out)
