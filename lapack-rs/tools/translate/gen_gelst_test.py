head = '''
fn check_gelst_@P@(name: &str, seed: u64) {
    use lapack_rs::gelst as q;
    use lapack_rs::options::Trans;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut nz = 0usize;
    for (m, n, nrhs) in [(0usize, 0usize, 1usize), (1, 1, 1), (3, 3, 2), (6, 3, 2), (3, 6, 2), (9, 9, 4), (20, 7, 3), (7, 20, 3), (40, 30, 5), (70, 3, 2), (3, 70, 2)] {
        for variant in 0..4u64 {
            for (trans, tc) in [(Trans::NoTranspose, b'N'), (@TT@, @TC@)] {
                let mut rng = Rng::new(seed + (m * 31 + n * 7) as u64 + variant * 1000);
                let lda = m.max(1) + (variant as usize % 2);
                let ldb = m.max(n).max(1);
                let mut a0: Vec<T> = (0..lda * n.max(1)).map(|_| <T as Elem>::sample(&mut rng)).collect();
                let b0: Vec<T> = (0..ldb * nrhs).map(|_| <T as Elem>::sample(&mut rng)).collect();
                match variant {
                    2 => { for v in &mut a0 { *v = v.scale_real(<R as Elem>::from_f64(1e-30)); } }
                    3 => { for v in &mut a0 { *v = v.scale_real(<R as Elem>::from_f64(1e30)); } }
                    _ => {}
                }
                let (mi, ni, nrhsi, ldai, ldbi) = (m as i32, n as i32, nrhs as i32, lda as i32, ldb as i32);
                let tch = tc as std::os::raw::c_char;
                let mut q_w = vec![zt; 1];
                let mut q_info = 0i32;
                let (mut qa, mut qb) = (a0.clone(), b0.clone());
                unsafe { ffi_gen::@P@gelst_(&tch, &mi, &ni, &nrhsi, qa.as_mut_ptr(), &ldai, qb.as_mut_ptr(), &ldbi, q_w.as_mut_ptr(), &-1, &mut q_info, 1) };
                let lw = q_w[0].real_part() as usize;
                let lwi = lw as i32;
                let (mut a_r, mut b_r) = (FortranArray::new(&a0, &[lda, n.max(1)]), FortranArray::new(&b0, &[ldb, nrhs]));
                let mut w_r = FortranArray::new(&vec![zt; lw], &[lw]);
                let info_r = q::@P@gelst(trans, mi, ni, nrhsi, &mut a_r, ldai, &mut b_r, ldbi, &mut w_r).unwrap();
                let (mut a_f, mut b_f) = (a0.clone(), b0.clone());
                let mut w_f = vec![zt; lw];
                let mut info_f = 0i32;
                unsafe { ffi_gen::@P@gelst_(&tch, &mi, &ni, &nrhsi, a_f.as_mut_ptr(), &ldai, b_f.as_mut_ptr(), &ldbi, w_f.as_mut_ptr(), &lwi, &mut info_f, 1) };
                let cs = format!("{name} {m}x{n} nrhs={nrhs} var={variant} {} lw={lw}", tc as char);
                assert_eq!(info_r, info_f, "info {cs}");
                nz += usize::from(info_f == 0);
                assert_bit_exact(a_r.get_data(), &a_f, "gelst a", &cs);
                assert_bit_exact(b_r.get_data(), &b_f, "gelst b", &cs);
                assert_bit_exact(&w_r.get_data()[..1], &w_f[..1], "gelst work1", &cs);
            }
        }
    }
    assert!(nz > 20, "{name}: vacuous");
}
'''
def inst(p, t, r, tt, tc):
    return head.replace('@P@', p).replace('@T@', t).replace('@R@', r).replace('@TT@', tt).replace('@TC@', tc)
out = inst('s','f32','f32','Trans::Transpose',"b'T'")+inst('d','f64','f64','Trans::Transpose',"b'T'")+inst('c','Complex<f32>','f32','Trans::ConjugateTranspose',"b'C'")+inst('z','Complex<f64>','f64','Trans::ConjugateTranspose',"b'C'")
out += '''
#[test]
fn parity_gelst() {
    check_gelst_s("s", 21100);
    check_gelst_d("d", 21200);
    check_gelst_c("c", 21300);
    check_gelst_z("z", 21400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
