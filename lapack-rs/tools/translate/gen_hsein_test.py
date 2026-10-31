head = '''
fn check_hsein_@P@(name: &str, seed: u64) {
    use lapack_rs::options::EigSide;
    use lapack_rs::trevc as q;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    for n in [1usize, 2, 3, 5, 8, 13, 24] {
        for variant in 0..2u64 {
            let mut rng = Rng::new(seed + (n * 31) as u64 + variant * 7);
            let ld = n + 1;
            let mut h0: Vec<T> = (0..ld * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
            for j in 0..n { for i in j + 2..n { h0[i + j * ld] = zt; } }
            let w_init: Vec<T> = (0..n.max(1)).map(|j| if j < n { h0[j + j * ld] + <T as Elem>::from_f64(0.05 * (j as f64 + 1.0)) } else { zt }).collect();
            for (side, sc) in [(EigSide::Right, b'R'), (EigSide::Left, b'L'), (EigSide::Both, b'B')] {
                for (eigsrc, ec) in [(false, b'N'), (true, b'Q')] {
                    for (initv, ic) in [(false, b'N'), (true, b'U')] {
                        let sel0: Vec<bool> = (0..n).map(|i| (i + variant as usize) % 2 == 0).collect();
                        let mm = n.max(1);
                        let vinit: Vec<T> = if initv { (0..ld * mm).map(|_| <T as Elem>::sample(&mut rng)).collect() } else { vec![zt; ld * mm] };
                        let (ni, ldi, mmi) = (n as i32, ld as i32, mm as i32);
                        let (sch, ech, ich) = (sc as std::os::raw::c_char, ec as std::os::raw::c_char, ic as std::os::raw::c_char);
                        let mut sel_r = sel0.clone();
                        let (mut vl_r, mut vr_r) = (FortranArray::new(&vinit, &[ld, mm]), FortranArray::new(&vinit, &[ld, mm]));
                        let (mut ifl_r, mut ifr_r) = (FortranArray::new(&vec![-1i32; mm], &[mm]), FortranArray::new(&vec![-1i32; mm], &[mm]));
                        let (mut ifl_f, mut ifr_f) = (vec![-1i32; mm], vec![-1i32; mm]);
@RUN@
                        let cs = format!("{name} hsein n={n} var={variant} {}{}{}", sc as char, ec as char, ic as char);
                        assert_eq!((m_r, info_r), (m_f, info_f), "m/info {cs}");
                        cnt += usize::from(m_f > 0);
                        assert_bit_exact(vl_r.get_data(), &vl_f, "hsein vl", &cs);
                        assert_bit_exact(vr_r.get_data(), &vr_f, "hsein vr", &cs);
                        assert_bit_exact(w_r.get_data(), &w_f, "hsein w", &cs);
                        assert_eq!(ifl_r.get_data(), &ifl_f[..], "ifaill {cs}");
                        assert_eq!(ifr_r.get_data(), &ifr_f[..], "ifailr {cs}");
@SELCMP@
                    }
                }
            }
        }
    }
    assert!(cnt > 20, "{name}: vacuous");
}
'''
real_run = '''                        let wi0 = vec![0.0 as R; n.max(1)];
                        let mut w_r = FortranArray::new(&w_init, &[n.max(1)]);
                        let mut wk_r = FortranArray::new(&vec![zt; (n + 2) * n.max(1)], &[(n + 2) * n.max(1)]);
                        let (m_r, info_r) = q::@P@hsein(side, eigsrc, initv, &mut sel_r, ni, &FortranArray::new(&h0, &[ld, n]), ldi, &mut w_r, &FortranArray::new(&wi0, &[n.max(1)]), &mut vl_r, ldi, &mut vr_r, ldi, mmi, &mut wk_r, &mut ifl_r, &mut ifr_r).unwrap();
                        let mut sel_f: Vec<i32> = sel0.iter().map(|&b| i32::from(b)).collect();
                        let (mut vl_f, mut vr_f, mut w_f, mut wk_f) = (vinit.clone(), vinit.clone(), w_init.clone(), vec![zt; (n + 2) * n.max(1)]);
                        let (mut m_f, mut info_f) = (0i32, 0i32);
                        unsafe { ffi_gen::@P@hsein_(&sch, &ech, &ich, sel_f.as_mut_ptr(), &ni, h0.as_ptr(), &ldi, w_f.as_mut_ptr(), wi0.as_ptr(), vl_f.as_mut_ptr(), &ldi, vr_f.as_mut_ptr(), &ldi, &mmi, &mut m_f, wk_f.as_mut_ptr(), ifl_f.as_mut_ptr(), ifr_f.as_mut_ptr(), &mut info_f, 1, 1, 1) };'''
real_sel = '''                        assert_eq!(sel_r.iter().map(|&b| i32::from(b)).collect::<Vec<_>>(), sel_f, "select {cs}");'''
cplx_run = '''                        let mut w_r = FortranArray::new(&w_init, &[n.max(1)]);
                        let mut wk_r = FortranArray::new(&vec![zt; n.max(1) * n.max(1)], &[n.max(1) * n.max(1)]);
                        let mut rw_r = FortranArray::new(&vec![0.0 as R; n.max(1)], &[n.max(1)]);
                        let (m_r, info_r) = q::@P@hsein(side, eigsrc, initv, &sel_r, ni, &FortranArray::new(&h0, &[ld, n]), ldi, &mut w_r, &mut vl_r, ldi, &mut vr_r, ldi, mmi, &mut wk_r, &mut rw_r, &mut ifl_r, &mut ifr_r).unwrap();
                        let sel_f: Vec<i32> = sel0.iter().map(|&b| i32::from(b)).collect();
                        let (mut vl_f, mut vr_f, mut w_f, mut wk_f) = (vinit.clone(), vinit.clone(), w_init.clone(), vec![zt; n.max(1) * n.max(1)]);
                        let mut rw_f = vec![0.0 as R; n.max(1)];
                        let (mut m_f, mut info_f) = (0i32, 0i32);
                        unsafe { ffi_gen::@P@hsein_(&sch, &ech, &ich, sel_f.as_ptr(), &ni, h0.as_ptr(), &ldi, w_f.as_mut_ptr(), vl_f.as_mut_ptr(), &ldi, vr_f.as_mut_ptr(), &ldi, &mmi, &mut m_f, wk_f.as_mut_ptr(), rw_f.as_mut_ptr(), ifl_f.as_mut_ptr(), ifr_f.as_mut_ptr(), &mut info_f, 1, 1, 1) };'''
def inst(p, t, r, run, sel):
    s = head.replace('@RUN@', run).replace('@SELCMP@', sel)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r)
out = inst('s','f32','f32',real_run,real_sel)+inst('d','f64','f64',real_run,real_sel)+inst('c','Complex<f32>','f32',cplx_run,'')+inst('z','Complex<f64>','f64',cplx_run,'')
out += '''
#[test]
fn parity_hsein() {
    check_hsein_s("s", 29100);
    check_hsein_d("d", 29200);
    check_hsein_c("c", 29300);
    check_hsein_z("z", 29400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
