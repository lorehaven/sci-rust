head = '''
fn check_trsyl3_@P@(name: &str, seed: u64) {
    use lapack_rs::options::{Diag, Trans, Uplo};
    use lapack_rs::trsyl3 as q;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    // ---- trsyl3
    for (m, n) in [(3usize, 4usize), (20, 17), (70, 60), (100, 5), (5, 100), (130, 130)] {
        for (isgn, trana, tranb) in [(1i32, Trans::NoTranspose, Trans::NoTranspose), (-1, Trans::NoTranspose, @TT@), (1, @TT@, Trans::NoTranspose), (-1, @TT@, @TT@)] {
            let mut rng = Rng::new(seed + (m * 31 + n * 7) as u64 + isgn.unsigned_abs() as u64);
            let (lda, ldb, ldc) = (m + 1, n + 1, m + 1);
            let mut a0: Vec<T> = (0..lda * m).map(|_| <T as Elem>::sample(&mut rng)).collect();
            let mut b0: Vec<T> = (0..ldb * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
            for j in 0..m { for i in j + 1..m { a0[i + j * lda] = zt; } a0[j + j * lda] = <T as Elem>::from_f64(2.0 + j as f64); }
            for j in 0..n { for i in j + 1..n { b0[i + j * ldb] = zt; } b0[j + j * ldb] = <T as Elem>::from_f64(2.0 + 0.5 * j as f64); }
            @BLOCKS@
            let c0: Vec<T> = (0..ldc * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
            let (mi, ni, ldai, ldbi, ldci) = (m as i32, n as i32, lda as i32, ldb as i32, ldc as i32);
            let tc = |t: Trans| (if t == Trans::NoTranspose { b'N' } else { @TCH@ }) as std::os::raw::c_char;
            let (c1, c2) = (tc(trana), tc(tranb));
@RUN@
        }
    }
    // ---- latrs3
    for n in [1usize, 2, 5, 9, 20, 40] {
        for nrhs in [1usize, 2, 5] {
            for (uplo, uc) in [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')] {
                for (trans, trc) in [(Trans::NoTranspose, b'N'), (Trans::Transpose, b'T'), (@TT@, @TCH@)] {
                    for (diag, dc) in [(Diag::NonUnit, b'N'), (Diag::Unit, b'U')] {
                        for variant in 0..3u64 {
                            let mut rng = Rng::new(seed + 900 + (n * 31 + nrhs * 7) as u64 + variant);
                            let lda = n + 1;
                            let mut a0: Vec<T> = (0..lda * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                            for j in 0..n { a0[j + j * lda] = a0[j + j * lda] + <T as Elem>::from_f64(0.5 + (variant as f64) * 0.1); }
                            if variant == 2 {
                                for j in 0..n { for i in 0..n { a0[i + j * lda] = a0[i + j * lda].scale_real(<R as Elem>::from_f64(if i == j { 1e-3 } else { 1.0 })); } }
                            }
                            let ldx = n.max(1);
                            let x0: Vec<T> = (0..ldx * nrhs).map(|_| <T as Elem>::sample(&mut rng)).collect();
                            let (ni, nrhsi, ldai, ldxi) = (n as i32, nrhs as i32, lda as i32, ldx as i32);
                            let (uch, tch, dch, nch) = (uc as std::os::raw::c_char, trc as std::os::raw::c_char, dc as std::os::raw::c_char, b'N' as std::os::raw::c_char);
@LRUN@
                        }
                    }
                }
            }
        }
    }
    assert!(cnt > 40, "{name}: vacuous");
}
'''
blocks_real = '''for j in (3..m.saturating_sub(1)).step_by(7) { a0[(j + 1) + j * lda] = -0.7; a0[j + (j + 1) * lda] = 0.5; a0[(j + 1) + (j + 1) * lda] = a0[j + j * lda]; }
            for j in (2..n.saturating_sub(1)).step_by(9) { b0[(j + 1) + j * ldb] = -0.6; b0[j + (j + 1) * ldb] = 0.9; b0[(j + 1) + (j + 1) * ldb] = b0[j + j * ldb]; }'''
real_run = '''            let liw0 = 1usize;
            let mut q_iw = vec![0i32; liw0];
            let mut q_sw = vec![0.0 as R; 4];
            let mut q_sc = 0.0 as R;
            let mut q_info = 0i32;
            let mut qc = c0.clone();
            unsafe { ffi_gen::@P@trsyl3_(&c1, &c2, &isgn, &mi, &ni, a0.as_ptr(), &ldai, b0.as_ptr(), &ldbi, qc.as_mut_ptr(), &ldci, &mut q_sc, q_iw.as_mut_ptr(), &-1, q_sw.as_mut_ptr(), &-1, &mut q_info, 1, 1) };
            let liw = q_iw[0] as usize;
            let ldsw = (q_sw[0] as usize).max(2);
            let ncols = (q_sw[1] as usize).max(1);
            let nsw = ldsw * ncols;
            let (mut c_r, mut iw_r, mut sw_r) = (FortranArray::new(&c0, &[ldc, n]), FortranArray::new(&vec![0i32; liw], &[liw]), FortranArray::new(&vec![0.0 as R; nsw], &[ldsw, ncols]));
            let (sc_r, info_r) = q::@P@trsyl3(trana, tranb, isgn, mi, ni, &FortranArray::new(&a0, &[lda, m]), ldai, &FortranArray::new(&b0, &[ldb, n]), ldbi, &mut c_r, ldci, &mut iw_r, &mut sw_r).unwrap();
            let mut c_f = c0.clone();
            let (mut iw_f, mut sw_f) = (vec![0i32; liw], vec![0.0 as R; nsw]);
            let (mut sc_f, mut info_f) = (0.0 as R, 0i32);
            let (liwi, ldswi) = (liw as i32, ldsw as i32);
            unsafe { ffi_gen::@P@trsyl3_(&c1, &c2, &isgn, &mi, &ni, a0.as_ptr(), &ldai, b0.as_ptr(), &ldbi, c_f.as_mut_ptr(), &ldci, &mut sc_f, iw_f.as_mut_ptr(), &liwi, sw_f.as_mut_ptr(), &ldswi, &mut info_f, 1, 1) };
            let cs = format!("{name} trsyl3 {m}x{n} isgn={isgn}");
            assert_eq!((info_r, sc_r.to_bits()), (info_f, sc_f.to_bits()), "scale/info {cs}");
            cnt += 1;
            assert_bit_exact(c_r.get_data(), &c_f, "trsyl3 c", &cs);
            assert_eq!(iw_r.get_data()[0], iw_f[0], "iwork1 {cs}");'''
cplx_run = '''            let mut q_sw = vec![0.0 as R; 4];
            let mut q_sc = 0.0 as R;
            let mut q_info = 0i32;
            let mut qc = c0.clone();
            unsafe { ffi_gen::@P@trsyl3_(&c1, &c2, &isgn, &mi, &ni, a0.as_ptr(), &ldai, b0.as_ptr(), &ldbi, qc.as_mut_ptr(), &ldci, &mut q_sc, q_sw.as_mut_ptr(), &-1, &mut q_info, 1, 1) };
            let ldsw = (q_sw[0] as usize).max(2);
            let ncols = q_sw[1] as usize;
            let nsw = ldsw * ncols;
            let (mut c_r, mut sw_r) = (FortranArray::new(&c0, &[ldc, n]), FortranArray::new(&vec![0.0 as R; nsw], &[ldsw, ncols]));
            let (sc_r, info_r) = q::@P@trsyl3(trana, tranb, isgn, mi, ni, &FortranArray::new(&a0, &[lda, m]), ldai, &FortranArray::new(&b0, &[ldb, n]), ldbi, &mut c_r, ldci, &mut sw_r).unwrap();
            let mut c_f = c0.clone();
            let mut sw_f = vec![0.0 as R; nsw];
            let (mut sc_f, mut info_f) = (0.0 as R, 0i32);
            let ldswi = ldsw as i32;
            unsafe { ffi_gen::@P@trsyl3_(&c1, &c2, &isgn, &mi, &ni, a0.as_ptr(), &ldai, b0.as_ptr(), &ldbi, c_f.as_mut_ptr(), &ldci, &mut sc_f, sw_f.as_mut_ptr(), &ldswi, &mut info_f, 1, 1) };
            let cs = format!("{name} trsyl3 {m}x{n} isgn={isgn}");
            assert_eq!((info_r, sc_r.to_bits()), (info_f, sc_f.to_bits()), "scale/info {cs}");
            cnt += 1;
            assert_bit_exact(c_r.get_data(), &c_f, "trsyl3 c", &cs);'''
real_lr = '''                            let mut q_w = vec![0.0 as R; 4];
                            let (mut qs, mut qcn, mut qx) = (vec![0.0 as R; nrhs], vec![0.0 as R; n], x0.clone());
                            let mut q_info = 0i32;
                            unsafe { ffi_gen::@P@latrs3_(&uch, &tch, &dch, &nch, &ni, &nrhsi, a0.as_ptr(), &ldai, qx.as_mut_ptr(), &ldxi, qs.as_mut_ptr(), qcn.as_mut_ptr(), q_w.as_mut_ptr(), &-1, &mut q_info, 1, 1, 1, 1) };
                            let lw = (q_w[0] as usize).max(1);
                            let lwi = lw as i32;
                            let (mut x_r, mut s_r, mut cn_r, mut w_r) = (FortranArray::new(&x0, &[ldx, nrhs]), FortranArray::new(&vec![0.0 as R; nrhs], &[nrhs]), FortranArray::new(&vec![0.0 as R; n], &[n]), FortranArray::new(&vec![0.0 as R; lw], &[lw]));
                            q::@P@latrs3(uplo, trans, diag, false, ni, nrhsi, &FortranArray::new(&a0, &[lda, n]), ldai, &mut x_r, ldxi, &mut s_r, &mut cn_r, &mut w_r).unwrap();
                            let (mut x_f, mut s_f, mut cn_f, mut w_f) = (x0.clone(), vec![0.0 as R; nrhs], vec![0.0 as R; n], vec![0.0 as R; lw]);
                            let mut info_f = 0i32;
                            unsafe { ffi_gen::@P@latrs3_(&uch, &tch, &dch, &nch, &ni, &nrhsi, a0.as_ptr(), &ldai, x_f.as_mut_ptr(), &ldxi, s_f.as_mut_ptr(), cn_f.as_mut_ptr(), w_f.as_mut_ptr(), &lwi, &mut info_f, 1, 1, 1, 1) };
                            let cs = format!("{name} latrs3 n={n} nrhs={nrhs} {}{}{} var={variant}", uc as char, trc as char, dc as char);
                            cnt += 1;
                            assert_bit_exact(x_r.get_data(), &x_f, "latrs3 x", &cs);
                            assert_bit_exact(s_r.get_data(), &s_f, "latrs3 scale", &cs);
                            assert_bit_exact(cn_r.get_data(), &cn_f, "latrs3 cnorm", &cs);'''
def inst(p, t, r, tt, tch, blocks, run, lr):
    s = head.replace('@RUN@', run).replace('@LRUN@', lr).replace('@BLOCKS@', blocks)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r).replace('@TT@', tt).replace('@TCH@', tch)
out = inst('s','f32','f32','Trans::Transpose',"b'T'",blocks_real,real_run,real_lr)+inst('d','f64','f64','Trans::Transpose',"b'T'",blocks_real,real_run,real_lr)+inst('c','Complex<f32>','f32','Trans::ConjugateTranspose',"b'C'",'',cplx_run,real_lr)+inst('z','Complex<f64>','f64','Trans::ConjugateTranspose',"b'C'",'',cplx_run,real_lr)
out += '''
#[test]
fn parity_trsyl3_latrs3() {
    check_trsyl3_s("s", 27100);
    check_trsyl3_d("d", 27200);
    check_trsyl3_c("c", 27300);
    check_trsyl3_z("z", 27400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
