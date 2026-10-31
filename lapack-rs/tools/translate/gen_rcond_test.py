tmpl = '''
fn check_rcond_@P@(name: &str, seed: u64) {
    use lapack_rs::la_rcond as q;
    use lapack_rs::options::{Trans, Uplo};
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let trs = [(Trans::NoTranspose, b'N'), (Trans::Transpose, b'T'), (Trans::ConjugateTranspose, b'C')];
    for n in [0usize, 1, 2, 3, 5, 9] {
        for variant in 0..3u64 {
            let mut rng = Rng::new(seed + (n * 31) as u64 + variant * 7);
            let lda = n.max(1) + 1;
            let ni = n as i32;
            let ldai = lda as i32;
            let w3 = (3 * n).max(1);
            let m: Vec<T> = (0..lda * n.max(1)).map(|_| <T as Elem>::sample(&mut rng)).collect();
            let bump = |v: &mut Vec<T>, add: f64| {
                for j in 0..n {
                    v[j + j * lda] = v[j + j * lda] + <T as Elem>::from_f64(add);
                }
            };
            // general
            let mut ge = m.clone();
            bump(&mut ge, n as f64 + 1.0);
            // symmetric / Hermitian indefinite and positive definite
            let mut sy = vec![zt; lda * n.max(1)];
            let mut he = vec![zt; lda * n.max(1)];
            let mut po = vec![zt; lda * n.max(1)];
            for j in 0..n {
                for i in 0..n {
                    sy[i + j * lda] = m[i + j * lda] + m[j + i * lda];
                    he[i + j * lda] = m[i + j * lda] + m[j + i * lda].conjugate();
                    let mut s = zt;
                    for k in 0..n {
                        s = s + m[i + k * lda] * m[j + k * lda].conjugate();
                    }
                    po[i + j * lda] = s;
                }
            }
            for j in 0..n {
                he[j + j * lda] = <T as Elem>::from_f64(he[j + j * lda].real_part() as f64);
                po[j + j * lda] = <T as Elem>::from_f64(po[j + j * lda].real_part() as f64 + n as f64 + 1.0);
                sy[j + j * lda] = sy[j + j * lda] + <T as Elem>::from_f64(variant as f64);
            }
            let cvec: Vec<R> = (0..n.max(1)).map(|_| 0.5 + <R as Elem>::sample(&mut rng).abs()).collect();
            let xvec: Vec<T> = (0..n.max(1)).map(|_| <T as Elem>::from_f64(1.5) + <T as Elem>::sample(&mut rng)).collect();
            let cmode = variant as i32 - 1;
            let capply = variant != 1;
            let capply_i = i32::from(capply);
            let cs0 = format!("{name} n={n} var={variant}");
            let ipiv0 = vec![0i32; n.max(1)];
            let mut info = 0i32;
            let lwk = (64 * n).max(8) as i32;
            // ---- factorizations (reference)
            let mut ge_f = ge.clone();
            let mut ge_ipiv = ipiv0.clone();
            unsafe { ffi_gen::@F@getrf_(&ni, &ni, ge_f.as_mut_ptr(), &ldai, ge_ipiv.as_mut_ptr(), &mut info) };
@BODY@
        }
    }
}
'''
body_real = '''
            let mut wk = vec![zt; w3];
            let mut iw = vec![0i32; n.max(1)];
            let mut wk_r = FortranArray::new(&vec![zt; w3], &[w3]);
            let mut iw_r = FortranArray::new(&vec![0i32; n.max(1)], &[n.max(1)]);
            // general
            for (trans, tc) in trs {
                if tc == b'C' { continue; }
                let tch = tc as std::os::raw::c_char;
                let r = q::@F@la_gercond(trans, ni, &FortranArray::new(&ge, &[lda, n.max(1)]), ldai, &FortranArray::new(&ge_f, &[lda, n.max(1)]), ldai,
                    &FortranArray::new(&ge_ipiv, &[n.max(1)]), cmode, &FortranArray::new(&cvec, &[n.max(1)]), &mut wk_r, &mut iw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_gercond_(&tch, &ni, ge.as_ptr(), &ldai, ge_f.as_ptr(), &ldai, ge_ipiv.as_ptr(), &cmode, cvec.as_ptr(), &mut info, wk.as_mut_ptr(), iw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_gercond", &format!("{cs0} {}", tc as char));
            }
            // band
            for (kl, ku) in [(0usize, 0usize), (1, 1), (2, 1), (1, 3)] {
                if n == 0 || kl > n - 1 || ku > n - 1 { continue; }
                let (ldab, ldafb) = (kl + ku + 2, 2 * kl + ku + 2);
                let mut ab = vec![zt; ldab * n];
                let mut afb = vec![zt; ldafb * n];
                for j in 0..n {
                    for i in j.saturating_sub(ku)..(j + kl + 1).min(n) {
                        let v = ge[i + j * lda];
                        ab[(ku + i - j) + j * ldab] = v;
                        afb[(kl + ku + i - j) + j * ldafb] = v;
                    }
                }
                let mut bip = vec![0i32; n];
                let (kli, kui, ldabi, ldafbi) = (kl as i32, ku as i32, ldab as i32, ldafb as i32);
                unsafe { ffi_gen::@F@gbtrf_(&ni, &ni, &kli, &kui, afb.as_mut_ptr(), &ldafbi, bip.as_mut_ptr(), &mut info) };
                for (trans, tc) in trs {
                    if tc == b'C' { continue; }
                    let tch = tc as std::os::raw::c_char;
                    let r = q::@F@la_gbrcond(trans, ni, kli, kui, &FortranArray::new(&ab, &[ldab, n]), ldabi, &FortranArray::new(&afb, &[ldafb, n]), ldafbi,
                        &FortranArray::new(&bip, &[n]), cmode, &FortranArray::new(&cvec, &[n]), &mut wk_r, &mut iw_r).unwrap();
                    let f = unsafe { ffi_gen::@F@la_gbrcond_(&tch, &ni, &kli, &kui, ab.as_ptr(), &ldabi, afb.as_ptr(), &ldafbi, bip.as_ptr(), &cmode, cvec.as_ptr(), &mut info, wk.as_mut_ptr(), iw.as_mut_ptr(), 1) };
                    assert_bit_exact(&[r], &[f], "la_gbrcond", &format!("{cs0} kl={kl} ku={ku} {}", tc as char));
                }
            }
            for (uplo, uc) in [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')] {
                let uch = uc as std::os::raw::c_char;
                // positive definite
                let mut po_f = po.clone();
                unsafe { ffi_gen::@F@potrf_(&uch, &ni, po_f.as_mut_ptr(), &ldai, &mut info, 1) };
                let r = q::@F@la_porcond(uplo, ni, &FortranArray::new(&po, &[lda, n.max(1)]), ldai, &FortranArray::new(&po_f, &[lda, n.max(1)]), ldai,
                    cmode, &FortranArray::new(&cvec, &[n.max(1)]), &mut wk_r, &mut iw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_porcond_(&uch, &ni, po.as_ptr(), &ldai, po_f.as_ptr(), &ldai, &cmode, cvec.as_ptr(), &mut info, wk.as_mut_ptr(), iw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_porcond", &format!("{cs0} {}", uc as char));
                // symmetric indefinite
                let mut sy_f = sy.clone();
                let mut sy_ip = ipiv0.clone();
                let mut tw = vec![zt; lwk as usize];
                unsafe { ffi_gen::@F@sytrf_(&uch, &ni, sy_f.as_mut_ptr(), &ldai, sy_ip.as_mut_ptr(), tw.as_mut_ptr(), &lwk, &mut info, 1) };
                let r = q::@F@la_syrcond(uplo, ni, &FortranArray::new(&sy, &[lda, n.max(1)]), ldai, &FortranArray::new(&sy_f, &[lda, n.max(1)]), ldai,
                    &FortranArray::new(&sy_ip, &[n.max(1)]), cmode, &FortranArray::new(&cvec, &[n.max(1)]), &mut wk_r, &mut iw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_syrcond_(&uch, &ni, sy.as_ptr(), &ldai, sy_f.as_ptr(), &ldai, sy_ip.as_ptr(), &cmode, cvec.as_ptr(), &mut info, wk.as_mut_ptr(), iw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_syrcond", &format!("{cs0} {}", uc as char));
            }
'''
body_cplx = '''
            let mut wk = vec![zt; w3];
            let mut rw = vec![0.0 as R; w3];
            let mut wk_r = FortranArray::new(&vec![zt; w3], &[w3]);
            let mut rw_r = FortranArray::new(&vec![0.0 as R; w3], &[w3]);
            for (trans, tc) in trs {
                let tch = tc as std::os::raw::c_char;
                let cs = format!("{cs0} {}", tc as char);
                let (a_r, af_r, ip_r) = (FortranArray::new(&ge, &[lda, n.max(1)]), FortranArray::new(&ge_f, &[lda, n.max(1)]), FortranArray::new(&ge_ipiv, &[n.max(1)]));
                let r = q::@F@la_gercond_c(trans, ni, &a_r, ldai, &af_r, ldai, &ip_r, &FortranArray::new(&cvec, &[n.max(1)]), capply, &mut wk_r, &mut rw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_gercond_c_(&tch, &ni, ge.as_ptr(), &ldai, ge_f.as_ptr(), &ldai, ge_ipiv.as_ptr(), cvec.as_ptr(), &capply_i, &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_gercond_c", &cs);
                let r = q::@F@la_gercond_x(trans, ni, &a_r, ldai, &af_r, ldai, &ip_r, &FortranArray::new(&xvec, &[n.max(1)]), &mut wk_r, &mut rw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_gercond_x_(&tch, &ni, ge.as_ptr(), &ldai, ge_f.as_ptr(), &ldai, ge_ipiv.as_ptr(), xvec.as_ptr(), &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_gercond_x", &cs);
            }
            for (kl, ku) in [(0usize, 0usize), (1, 1), (2, 1), (1, 3)] {
                if n == 0 || kl > n - 1 || ku > n - 1 { continue; }
                let (ldab, ldafb) = (kl + ku + 2, 2 * kl + ku + 2);
                let mut ab = vec![zt; ldab * n];
                let mut afb = vec![zt; ldafb * n];
                for j in 0..n {
                    for i in j.saturating_sub(ku)..(j + kl + 1).min(n) {
                        let v = ge[i + j * lda];
                        ab[(ku + i - j) + j * ldab] = v;
                        afb[(kl + ku + i - j) + j * ldafb] = v;
                    }
                }
                let mut bip = vec![0i32; n];
                let (kli, kui, ldabi, ldafbi) = (kl as i32, ku as i32, ldab as i32, ldafb as i32);
                unsafe { ffi_gen::@F@gbtrf_(&ni, &ni, &kli, &kui, afb.as_mut_ptr(), &ldafbi, bip.as_mut_ptr(), &mut info) };
                for (trans, tc) in trs {
                    let tch = tc as std::os::raw::c_char;
                    let cs = format!("{cs0} kl={kl} ku={ku} {}", tc as char);
                    let (a_r, af_r, ip_r) = (FortranArray::new(&ab, &[ldab, n]), FortranArray::new(&afb, &[ldafb, n]), FortranArray::new(&bip, &[n]));
                    let r = q::@F@la_gbrcond_c(trans, ni, kli, kui, &a_r, ldabi, &af_r, ldafbi, &ip_r, &FortranArray::new(&cvec, &[n]), capply, &mut wk_r, &mut rw_r).unwrap();
                    let f = unsafe { ffi_gen::@F@la_gbrcond_c_(&tch, &ni, &kli, &kui, ab.as_ptr(), &ldabi, afb.as_ptr(), &ldafbi, bip.as_ptr(), cvec.as_ptr(), &capply_i, &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                    assert_bit_exact(&[r], &[f], "la_gbrcond_c", &cs);
                    let r = q::@F@la_gbrcond_x(trans, ni, kli, kui, &a_r, ldabi, &af_r, ldafbi, &ip_r, &FortranArray::new(&xvec, &[n]), &mut wk_r, &mut rw_r).unwrap();
                    let f = unsafe { ffi_gen::@F@la_gbrcond_x_(&tch, &ni, &kli, &kui, ab.as_ptr(), &ldabi, afb.as_ptr(), &ldafbi, bip.as_ptr(), xvec.as_ptr(), &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                    assert_bit_exact(&[r], &[f], "la_gbrcond_x", &cs);
                }
            }
            for (uplo, uc) in [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')] {
                let uch = uc as std::os::raw::c_char;
                let cs = format!("{cs0} {}", uc as char);
                let n1 = FortranArray::new(&cvec, &[n.max(1)]);
                let x1 = FortranArray::new(&xvec, &[n.max(1)]);
                // Hermitian positive definite
                let mut po_f = po.clone();
                unsafe { ffi_gen::@F@potrf_(&uch, &ni, po_f.as_mut_ptr(), &ldai, &mut info, 1) };
                let (a_r, af_r) = (FortranArray::new(&po, &[lda, n.max(1)]), FortranArray::new(&po_f, &[lda, n.max(1)]));
                let r = q::@F@la_porcond_c(uplo, ni, &a_r, ldai, &af_r, ldai, &n1, capply, &mut wk_r, &mut rw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_porcond_c_(&uch, &ni, po.as_ptr(), &ldai, po_f.as_ptr(), &ldai, cvec.as_ptr(), &capply_i, &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_porcond_c", &cs);
                let r = q::@F@la_porcond_x(uplo, ni, &a_r, ldai, &af_r, ldai, &x1, &mut wk_r, &mut rw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_porcond_x_(&uch, &ni, po.as_ptr(), &ldai, po_f.as_ptr(), &ldai, xvec.as_ptr(), &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_porcond_x", &cs);
                // complex symmetric
                let mut tw = vec![zt; lwk as usize];
                let mut sy_f = sy.clone();
                let mut sy_ip = ipiv0.clone();
                unsafe { ffi_gen::@F@sytrf_(&uch, &ni, sy_f.as_mut_ptr(), &ldai, sy_ip.as_mut_ptr(), tw.as_mut_ptr(), &lwk, &mut info, 1) };
                let (a_r, af_r, ip_r) = (FortranArray::new(&sy, &[lda, n.max(1)]), FortranArray::new(&sy_f, &[lda, n.max(1)]), FortranArray::new(&sy_ip, &[n.max(1)]));
                let r = q::@F@la_syrcond_c(uplo, ni, &a_r, ldai, &af_r, ldai, &ip_r, &n1, capply, &mut wk_r, &mut rw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_syrcond_c_(&uch, &ni, sy.as_ptr(), &ldai, sy_f.as_ptr(), &ldai, sy_ip.as_ptr(), cvec.as_ptr(), &capply_i, &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_syrcond_c", &cs);
                let r = q::@F@la_syrcond_x(uplo, ni, &a_r, ldai, &af_r, ldai, &ip_r, &x1, &mut wk_r, &mut rw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_syrcond_x_(&uch, &ni, sy.as_ptr(), &ldai, sy_f.as_ptr(), &ldai, sy_ip.as_ptr(), xvec.as_ptr(), &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_syrcond_x", &cs);
                // Hermitian indefinite
                let mut he_f = he.clone();
                let mut he_ip = ipiv0.clone();
                unsafe { ffi_gen::@F@hetrf_(&uch, &ni, he_f.as_mut_ptr(), &ldai, he_ip.as_mut_ptr(), tw.as_mut_ptr(), &lwk, &mut info, 1) };
                let (a_r, af_r, ip_r) = (FortranArray::new(&he, &[lda, n.max(1)]), FortranArray::new(&he_f, &[lda, n.max(1)]), FortranArray::new(&he_ip, &[n.max(1)]));
                let r = q::@F@la_hercond_c(uplo, ni, &a_r, ldai, &af_r, ldai, &ip_r, &n1, capply, &mut wk_r, &mut rw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_hercond_c_(&uch, &ni, he.as_ptr(), &ldai, he_f.as_ptr(), &ldai, he_ip.as_ptr(), cvec.as_ptr(), &capply_i, &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_hercond_c", &cs);
                let r = q::@F@la_hercond_x(uplo, ni, &a_r, ldai, &af_r, ldai, &ip_r, &x1, &mut wk_r, &mut rw_r).unwrap();
                let f = unsafe { ffi_gen::@F@la_hercond_x_(&uch, &ni, he.as_ptr(), &ldai, he_f.as_ptr(), &ldai, he_ip.as_ptr(), xvec.as_ptr(), &mut info, wk.as_mut_ptr(), rw.as_mut_ptr(), 1) };
                assert_bit_exact(&[r], &[f], "la_hercond_x", &cs);
            }
'''
def inst(p, t, r, body):
    s = tmpl.replace('@BODY@', body)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r).replace('@F@', p)
out = inst('s', 'f32', 'f32', body_real) + inst('d', 'f64', 'f64', body_real) + inst('c', 'Complex<f32>', 'f32', body_cplx) + inst('z', 'Complex<f64>', 'f64', body_cplx)
out += '''
#[test]
fn parity_la_rcond() {
    check_rcond_s("s", 18100);
    check_rcond_d("d", 18200);
    check_rcond_c("c", 18300);
    check_rcond_z("z", 18400);
}
'''
p = '/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs'
s = open(p).read()
open(p, 'w').write(s + out)
