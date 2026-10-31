head = '''
fn check_gbbrd_@P@(name: &str, seed: u64) {
    use lapack_rs::gbbrd as q;
    use lapack_rs::options::BidiagVect;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    for (m, n, kl, ku, ncc) in [(0usize, 0usize, 0usize, 0usize, 0usize), (1, 1, 0, 0, 1), (4, 4, 1, 1, 0), (6, 6, 2, 1, 2), (6, 4, 2, 2, 1), (4, 6, 1, 2, 3), (9, 9, 3, 3, 0), (12, 7, 4, 2, 2), (7, 12, 2, 4, 2), (20, 20, 0, 3, 0), (20, 20, 3, 0, 1), (30, 25, 5, 5, 3)] {
        for (vect, vc) in [(BidiagVect::None, b'N'), (BidiagVect::Q, b'Q'), (BidiagVect::P, b'P'), (BidiagVect::Both, b'B')] {
            let mut rng = Rng::new(seed + (m * 31 + n * 7 + kl * 3 + ku) as u64 + vc as u64);
            let ldab = kl + ku + 1 + 1;
            let ab0: Vec<T> = (0..ldab * n.max(1)).map(|_| <T as Elem>::sample(&mut rng)).collect();
            let (ldq, ldpt, ldc) = (m.max(1), n.max(1), m.max(1));
            let mn = m.min(n);
            let c0: Vec<T> = (0..ldc * ncc.max(1)).map(|_| <T as Elem>::sample(&mut rng)).collect();
            let q0 = vec![zt; ldq * m.max(1)];
            let pt0 = vec![zt; ldpt * n.max(1)];
            let (mi, ni, nccu, kli, kui, ldabi, ldqi, ldpti, ldci) = (m as i32, n as i32, ncc as i32, kl as i32, ku as i32, ldab as i32, ldq as i32, ldpt as i32, ldc as i32);
            let vch = vc as std::os::raw::c_char;
            let wl = 2 * m.max(n).max(1);
            let (mut ab_r, mut d_r, mut e_r, mut q_r, mut pt_r, mut c_r, mut w_r) = (
                FortranArray::new(&ab0, &[ldab, n.max(1)]),
                FortranArray::new(&vec![-1.0 as R; mn.max(1)], &[mn.max(1)]),
                FortranArray::new(&vec![-1.0 as R; mn.max(2) - 1], &[mn.max(2) - 1]),
                FortranArray::new(&q0, &[ldq, m.max(1)]),
                FortranArray::new(&pt0, &[ldpt, n.max(1)]),
                FortranArray::new(&c0, &[ldc, ncc.max(1)]),
                FortranArray::new(&vec![zt; wl], &[wl]),
            );
@RCALL@
            let (mut ab_f, mut d_f, mut e_f, mut q_f, mut pt_f, mut c_f) = (ab0.clone(), vec![-1.0 as R; mn.max(1)], vec![-1.0 as R; mn.max(2) - 1], q0.clone(), pt0.clone(), c0.clone());
            let mut w_f = vec![zt; wl];
            let mut info_f = 0i32;
@FCALL@
            let cs = format!("{name} {m}x{n} kl={kl} ku={ku} ncc={ncc} {}", vc as char);
            assert_eq!(info_f, 0);
            cnt += 1;
            assert_bit_exact(ab_r.get_data(), &ab_f, "gbbrd ab", &cs);
            assert_bit_exact(d_r.get_data(), &d_f, "gbbrd d", &cs);
            assert_bit_exact(e_r.get_data(), &e_f, "gbbrd e", &cs);
            assert_bit_exact(q_r.get_data(), &q_f, "gbbrd q", &cs);
            assert_bit_exact(pt_r.get_data(), &pt_f, "gbbrd pt", &cs);
            assert_bit_exact(c_r.get_data(), &c_f, "gbbrd c", &cs);
        }
    }
    assert!(cnt > 40);
}
'''
real_r = '''            q::@P@gbbrd(vect, mi, ni, nccu, kli, kui, &mut ab_r, ldabi, &mut d_r, &mut e_r, &mut q_r, ldqi, &mut pt_r, ldpti, &mut c_r, ldci, &mut w_r).unwrap();'''
real_f = '''            unsafe { ffi_gen::@P@gbbrd_(&vch, &mi, &ni, &nccu, &kli, &kui, ab_f.as_mut_ptr(), &ldabi, d_f.as_mut_ptr(), e_f.as_mut_ptr(), q_f.as_mut_ptr(), &ldqi, pt_f.as_mut_ptr(), &ldpti, c_f.as_mut_ptr(), &ldci, w_f.as_mut_ptr(), &mut info_f, 1) };'''
cplx_r = '''            let mut rw_r = FortranArray::new(&vec![0.0 as R; wl], &[wl]);
            q::@P@gbbrd(vect, mi, ni, nccu, kli, kui, &mut ab_r, ldabi, &mut d_r, &mut e_r, &mut q_r, ldqi, &mut pt_r, ldpti, &mut c_r, ldci, &mut w_r, &mut rw_r).unwrap();'''
cplx_f = '''            let mut rw_f = vec![0.0 as R; wl];
            unsafe { ffi_gen::@P@gbbrd_(&vch, &mi, &ni, &nccu, &kli, &kui, ab_f.as_mut_ptr(), &ldabi, d_f.as_mut_ptr(), e_f.as_mut_ptr(), q_f.as_mut_ptr(), &ldqi, pt_f.as_mut_ptr(), &ldpti, c_f.as_mut_ptr(), &ldci, w_f.as_mut_ptr(), rw_f.as_mut_ptr(), &mut info_f, 1) };'''
def inst(p, t, r, rr, f):
    s = head.replace('@RCALL@', rr).replace('@FCALL@', f)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r)
out = inst('s','f32','f32',real_r,real_f)+inst('d','f64','f64',real_r,real_f)+inst('c','Complex<f32>','f32',cplx_r,cplx_f)+inst('z','Complex<f64>','f64',cplx_r,cplx_f)
out += '''
#[test]
fn parity_gbbrd() {
    check_gbbrd_s("s", 23100);
    check_gbbrd_d("d", 23200);
    check_gbbrd_c("c", 23300);
    check_gbbrd_z("z", 23400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
