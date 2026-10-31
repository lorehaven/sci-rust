head = '''
fn check_trevc_@P@(name: &str, seed: u64) {
    use lapack_rs::options::{EigSide, Howmny};
    use lapack_rs::trevc as q;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    for n in [1usize, 2, 3, 5, 8, 13, 24] {
        for variant in 0..2u64 {
            let mut rng = Rng::new(seed + (n * 31) as u64 + variant * 7);
            let ld = n + 1;
            let mut t0: Vec<T> = (0..ld * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
            for j in 0..n { for i in j + 1..n { t0[i + j * ld] = zt; } t0[j + j * ld] = <T as Elem>::from_f64(1.0 + j as f64 * 0.7); }
            @BLOCKS@
            let schur = rand_unitary::<T, R>(n, &mut rng);
            for (side, sc) in [(EigSide::Right, b'R'), (EigSide::Left, b'L'), (EigSide::Both, b'B')] {
                for (howmny, hc) in [(Howmny::All, b'A'), (Howmny::Backtransform, b'B'), (Howmny::Selected, b'S')] {
                    let sel0: Vec<bool> = (0..n).map(|i| (i + variant as usize) % 2 == 0).collect();
                    let mm = n.max(1);
                    let (vl0, vr0) = if hc == b'B' {
                        (sub_block(&schur, n, 0, 0, n, n, ld), sub_block(&schur, n, 0, 0, n, n, ld))
                    } else {
                        (vec![zt; ld * mm], vec![zt; ld * mm])
                    };
                    let (ni, ldi, mmi) = (n as i32, ld as i32, mm as i32);
                    let (sch, hch) = (sc as std::os::raw::c_char, hc as std::os::raw::c_char);
                    let mut sel_r = sel0.clone();
                    let (mut vl_r, mut vr_r) = (FortranArray::new(&vl0, &[ld, mm]), FortranArray::new(&vr0, &[ld, mm]));
@RUN@
                    let cs = format!("{name} trevc n={n} var={variant} {}{}", sc as char, hc as char);
                    assert_eq!(m_r, m_f, "m {cs}");
                    cnt += usize::from(m_f > 0);
                    assert_eq!(sel_r.iter().map(|&b| i32::from(b)).collect::<Vec<_>>(), sel_f, "select {cs}");
                    assert_bit_exact(vl_r.get_data(), &vl_f, "trevc vl", &cs);
                    assert_bit_exact(vr_r.get_data(), &vr_f, "trevc vr", &cs);
@TCMP@
                }
            }
        }
    }
    assert!(cnt > 20, "{name}: vacuous");
}
'''
blocks_real = '''for j in (1..n.saturating_sub(1)).step_by(4 - variant as usize) { if j + 1 < n { t0[(j + 1) + j * ld] = -0.6; t0[j + (j + 1) * ld] = 0.9; t0[(j + 1) + (j + 1) * ld] = t0[j + j * ld]; } }'''
real_run = '''                    let mut t_r = FortranArray::new(&t0, &[ld, n]);
                    let mut w_r = FortranArray::new(&vec![zt; 3 * n.max(1) + 4], &[3 * n.max(1) + 4]);
                    let m_r = q::@P@trevc(side, howmny, &mut sel_r, ni, &t_r, ldi, &mut vl_r, ldi, &mut vr_r, ldi, mmi, &mut w_r).unwrap();
                    let mut sel_f: Vec<i32> = sel0.iter().map(|&b| i32::from(b)).collect();
                    let (mut vl_f, mut vr_f, mut t_f, mut w_f) = (vl0.clone(), vr0.clone(), t0.clone(), vec![zt; 3 * n.max(1) + 4]);
                    let (mut m_f, mut info_f) = (0i32, 0i32);
                    unsafe { ffi_gen::@P@trevc_(&sch, &hch, sel_f.as_mut_ptr(), &ni, t_f.as_ptr(), &ldi, vl_f.as_mut_ptr(), &ldi, vr_f.as_mut_ptr(), &ldi, &mmi, &mut m_f, w_f.as_mut_ptr(), &mut info_f, 1, 1) };
                    let _ = &mut t_r;'''
cplx_run = '''                    let mut t_r = FortranArray::new(&t0, &[ld, n]);
                    let mut w_r = FortranArray::new(&vec![zt; 2 * n.max(1) + 4], &[2 * n.max(1) + 4]);
                    let mut rw_r = FortranArray::new(&vec![0.0 as R; n.max(1) + 2], &[n.max(1) + 2]);
                    let m_r = q::@P@trevc(side, howmny, &sel_r, ni, &mut t_r, ldi, &mut vl_r, ldi, &mut vr_r, ldi, mmi, &mut w_r, &mut rw_r).unwrap();
                    let sel_f: Vec<i32> = sel0.iter().map(|&b| i32::from(b)).collect();
                    let (mut vl_f, mut vr_f, mut t_f, mut w_f) = (vl0.clone(), vr0.clone(), t0.clone(), vec![zt; 2 * n.max(1) + 4]);
                    let mut rw_f = vec![0.0 as R; n.max(1) + 2];
                    let (mut m_f, mut info_f) = (0i32, 0i32);
                    unsafe { ffi_gen::@P@trevc_(&sch, &hch, sel_f.as_ptr(), &ni, t_f.as_mut_ptr(), &ldi, vl_f.as_mut_ptr(), &ldi, vr_f.as_mut_ptr(), &ldi, &mmi, &mut m_f, w_f.as_mut_ptr(), rw_f.as_mut_ptr(), &mut info_f, 1, 1) };'''
cplx_cmp = '''                    assert_bit_exact(t_r.get_data(), &t_f, "trevc t", &cs);'''
def inst(p, t, r, blocks, run, tcmp):
    s = head.replace('@BLOCKS@', blocks).replace('@RUN@', run).replace('@TCMP@', tcmp)
    return s.replace('@P@', p).replace('@T@', t).replace('@R@', r)
out = inst('s','f32','f32',blocks_real,real_run,'')+inst('d','f64','f64',blocks_real,real_run,'')+inst('c','Complex<f32>','f32','',cplx_run,cplx_cmp)+inst('z','Complex<f64>','f64','',cplx_run,cplx_cmp)
out += '''
#[test]
fn parity_trevc() {
    check_trevc_s("s", 28100);
    check_trevc_d("d", 28200);
    check_trevc_c("c", 28300);
    check_trevc_z("z", 28400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
