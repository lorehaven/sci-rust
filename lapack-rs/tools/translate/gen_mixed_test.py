head = '''
fn check_mixed_@P@(name: &str, seed: u64) {
    use lapack_rs::mixed as q;
    use lapack_rs::options::Uplo;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    for n in [0usize, 1, 2, 3, 5, 9, 20, 40] {
        for variant in 0..4u64 {
            let nrhs = 2usize;
            let mut rng = Rng::new(seed + (n * 31) as u64 + variant * 17);
            let lda = n.max(1) + (variant as usize % 2);
            let ldb = n.max(1);
            let mut a0: Vec<T> = (0..lda * n.max(1)).map(|_| <T as Elem>::sample(&mut rng)).collect();
            let b0: Vec<T> = (0..ldb * nrhs).map(|_| <T as Elem>::sample(&mut rng)).collect();
            if variant == 3 && n > 1 {
                // badly scaled: single precision cannot resolve it
                for j in 0..n { for i in 0..n { a0[i + j * lda] = a0[i + j * lda].scale_real(<R as Elem>::from_f64(10f64.powi((i as i32 % 9) - 4))); } }
            }
            for j in 0..n { a0[j + j * lda] = a0[j + j * lda] + <T as Elem>::from_f64(n as f64 + 2.0 * (variant % 3) as f64); }
            let (ni, nrhsi, ldai, ldbi) = (n as i32, nrhs as i32, lda as i32, ldb as i32);
@BODY@
        }
    }
    assert!(cnt > 8, "{name}: vacuous");
}
'''
gesv = '''            let mut rwk_f = vec![0.0 as R; n.max(1)];
            let mut rwk_r = FortranArray::new(&vec![0.0 as R; n.max(1)], &[n.max(1)]);
            // general
            {
                let (mut a_r, mut b_r, mut x_r, mut ip_r, mut w_r, mut sw_r) = (
                    FortranArray::new(&a0, &[lda, n.max(1)]), FortranArray::new(&b0, &[ldb, nrhs]),
                    FortranArray::new(&vec![zt; ldb * nrhs], &[ldb, nrhs]), FortranArray::new(&vec![0i32; n.max(1)], &[n.max(1)]),
                    FortranArray::new(&vec![zt; n.max(1) * nrhs], &[n.max(1), nrhs]), FortranArray::new(&vec![@ST@; (n * (n + nrhs)).max(1)], &[(n * (n + nrhs)).max(1)]),
                );
                let (iter_r, info_r) = q::@P@@S@gesv(ni, nrhsi, &mut a_r, ldai, &mut ip_r, &mut b_r, ldbi, &mut x_r, ldbi, &mut w_r, &mut sw_r@RWR@).unwrap();
                let (mut a_f, mut b_f, mut x_f, mut ip_f) = (a0.clone(), b0.clone(), vec![zt; ldb * nrhs], vec![0i32; n.max(1)]);
                let mut w_f = vec![zt; n.max(1) * nrhs];
                let mut sw_f = vec![@ST@; (n * (n + nrhs)).max(1)];
                let (mut iter_f, mut info_f) = (0i32, 0i32);
                unsafe { ffi_gen::@P@@S@gesv_(&ni, &nrhsi, a_f.as_mut_ptr(), &ldai, ip_f.as_mut_ptr(), b_f.as_mut_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, w_f.as_mut_ptr(), sw_f.as_mut_ptr()@RWF@, &mut iter_f, &mut info_f) };
                let cs = format!("{name} gesv n={n} var={variant}");
                assert_eq!((iter_r, info_r), (iter_f, info_f), "iter/info {cs}");
                cnt += usize::from(iter_f > 0);
                assert_bit_exact(a_r.get_data(), &a_f, "gesv a", &cs);
                assert_bit_exact(x_r.get_data(), &x_f, "gesv x", &cs);
                assert_bit_exact(b_r.get_data(), &b_f, "gesv b", &cs);
                assert_eq!(ip_r.get_data(), &ip_f[..], "gesv ipiv {cs}");
            }
            // positive definite
            for (uplo, uc) in [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')] {
                let mut pd = vec![zt; lda * n.max(1)];
                for j in 0..n { for i in 0..n {
                    let mut s = zt;
                    for k in 0..n { s = s + a0[i + k * lda] * a0[j + k * lda].conjugate(); }
                    pd[i + j * lda] = s;
                } }
                for j in 0..n { pd[j + j * lda] = <T as Elem>::from_f64(pd[j + j * lda].real_part() as f64 + 1.0); }
                let uch = uc as std::os::raw::c_char;
                let (mut a_r, mut b_r, mut x_r, mut w_r, mut sw_r) = (
                    FortranArray::new(&pd, &[lda, n.max(1)]), FortranArray::new(&b0, &[ldb, nrhs]),
                    FortranArray::new(&vec![zt; ldb * nrhs], &[ldb, nrhs]),
                    FortranArray::new(&vec![zt; n.max(1) * nrhs], &[n.max(1), nrhs]), FortranArray::new(&vec![@ST@; (n * (n + nrhs)).max(1)], &[(n * (n + nrhs)).max(1)]),
                );
                let (iter_r, info_r) = q::@P@@S@posv(uplo, ni, nrhsi, &mut a_r, ldai, &mut b_r, ldbi, &mut x_r, ldbi, &mut w_r, &mut sw_r@RWR@).unwrap();
                let (mut a_f, mut b_f, mut x_f) = (pd.clone(), b0.clone(), vec![zt; ldb * nrhs]);
                let mut w_f = vec![zt; n.max(1) * nrhs];
                let mut sw_f = vec![@ST@; (n * (n + nrhs)).max(1)];
                let (mut iter_f, mut info_f) = (0i32, 0i32);
                unsafe { ffi_gen::@P@@S@posv_(&uch, &ni, &nrhsi, a_f.as_mut_ptr(), &ldai, b_f.as_mut_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, w_f.as_mut_ptr(), sw_f.as_mut_ptr()@RWF@, &mut iter_f, &mut info_f, 1) };
                let cs = format!("{name} posv n={n} var={variant} {}", uc as char);
                assert_eq!((iter_r, info_r), (iter_f, info_f), "iter/info {cs}");
                cnt += usize::from(iter_f > 0);
                assert_bit_exact(a_r.get_data(), &a_f, "posv a", &cs);
                assert_bit_exact(x_r.get_data(), &x_f, "posv x", &cs);
                assert_bit_exact(b_r.get_data(), &b_f, "posv b", &cs);
            }
'''
def inst(p, t, r, s, st):
    cx = p == 'z'
    return head.replace('@BODY@', gesv).replace('@RWR@', ', &mut rwk_r' if cx else '').replace('@RWF@', ', rwk_f.as_mut_ptr()' if cx else '').replace('@P@', p).replace('@T@', t).replace('@R@', r).replace('@S@', s).replace('@ST@', st)
out = inst('d','f64','f64','s','0.0f32') + inst('z','Complex<f64>','f64','c','Complex::new(0.0f32, 0.0f32)')
out += '''
#[test]
fn parity_mixed() {
    check_mixed_d("d", 26100);
    check_mixed_z("z", 26200);
}
'''
open('gen_mixed_test.txt','w').write(out)
