head = r'''
fn check_gedmd_@P@(name: &str, seed: u64) {
    use lapack_rs::gedmd as g;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let zr = <R as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    let opts: [(char, char, char, char); 8] = [
        ('S', 'V', 'R', 'R'), ('C', 'V', 'N', 'E'), ('Y', 'F', 'N', 'N'), ('N', 'N', 'N', 'N'),
        ('S', 'V', 'N', 'E'), ('N', 'V', 'R', 'N'), ('C', 'F', 'N', 'R'), ('N', 'V', 'N', 'R'),
    ];
    for whtsvd in 1..=4i32 {
        for (m, n) in [(8usize, 4usize), (12, 6), (20, 10), (6, 6)] {
            for (oi, &(jobs, jobz, jobr, jobf)) in opts.iter().enumerate() {
                for (ri, nrnk) in [-1i32, -2, 3].into_iter().enumerate() {
                    let tol: R = if ri == 1 { 1e-3 } else { 0.0 };
                    let mut rng = Rng::new(seed + (m * 101 + n * 13) as u64 + oi as u64 * 7 + ri as u64 * 3 + whtsvd as u64 * 1000);
                    let (mi, ni) = (m as i32, n as i32);
                    let x0: Vec<T> = (0..m * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                    let y0: Vec<T> = (0..m * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                    let cs = format!("{name} {m}x{n} svd={whtsvd} {jobs}{jobz}{jobr}{jobf} nrnk={nrnk} tol={tol}");
                    let cc = |c: char| (c as u8) as std::os::raw::c_char;
                    let (c1, c2, c3, c4) = (cc(jobs), cc(jobz), cc(jobr), cc(jobf));
                    // workspace query on the reference
                    let (mut qk, mut qinfo) = (0i32, 0i32);
@QUERY@
                    let wq = g::@P@gedmd_work_size(jobs, jobz, jobr, jobf, whtsvd, mi, ni, mi, mi, nrnk, tol, mi, mi, ni, ni).unwrap();
@QCHECK@
                    let liw = (qiw[0] as usize).max(1);
                    let (lw, lrw) = (@LW@, @LRW@);
                    let (liwi, lwi, lrwi) = (liw as i32, lw as i32, lrw as i32);
                    let mk = |len: usize| vec![zt; len.max(1)];
                    let (mut x_r, mut y_r) = (FortranArray::new(&x0, &[m, n]), FortranArray::new(&y0, &[m, n]));
                    let (mut z_r, mut b_r, mut w_r, mut s_r) = (FortranArray::new(&mk(m * n), &[m, n]), FortranArray::new(&mk(m * n), &[m, n]), FortranArray::new(&mk(n * n), &[n, n]), FortranArray::new(&mk(n * n), &[n, n]));
@RDECL@
                    let mut iw_r = FortranArray::new(&vec![0i32; liw], &[liw]);
@RCALL@
                    let (mut x_f, mut y_f) = (x0.clone(), y0.clone());
                    let (mut z_f, mut b_f, mut w_f, mut s_f) = (mk(m * n), mk(m * n), mk(n * n), mk(n * n));
                    let mut res_f = vec![zr; n.max(1)];
@FDECL@
                    let mut iw_f = vec![0i32; liw];
                    let (mut k_f, mut info_f) = (0i32, 0i32);
@FCALL@
                    assert_eq!((k_r, info_r), (k_f, info_f), "k/info {cs}");
                    cnt += usize::from(info_f == 0);
                    assert_bit_exact(x_r.get_data(), &x_f, "gedmd x", &cs);
                    assert_bit_exact(y_r.get_data(), &y_f, "gedmd y", &cs);
                    assert_bit_exact(z_r.get_data(), &z_f, "gedmd z", &cs);
                    assert_bit_exact(b_r.get_data(), &b_f, "gedmd b", &cs);
                    assert_bit_exact(w_r.get_data(), &w_f, "gedmd w", &cs);
                    assert_bit_exact(s_r.get_data(), &s_f, "gedmd s", &cs);
                    assert_bit_exact(res_r.get_data(), &res_f, "gedmd res", &cs);
@ECHECK@
                }
            }
        }
    }
    assert!(cnt > 200, "{name}: vacuous ({cnt})");
}
'''
real = dict(
QUERY='''                    let (mut qiw, mut qw) = (vec![0i32; 2], vec![zt; 2]);
                    let (mut qx, mut qy, mut qz, mut qb, mut qwm, mut qs) = (x0.clone(), y0.clone(), vec![zt; m * n], vec![zt; m * n], vec![zt; n * n], vec![zt; n * n]);
                    let (mut qre, mut qim, mut qres) = (vec![zr; n], vec![zr; n], vec![zr; n]);
                    unsafe { ffi_gen::@P@gedmd_(&c1, &c2, &c3, &c4, &whtsvd, &mi, &ni, qx.as_mut_ptr(), &mi, qy.as_mut_ptr(), &mi, &nrnk, &tol, &mut qk, qre.as_mut_ptr(), qim.as_mut_ptr(), qz.as_mut_ptr(), &mi, qres.as_mut_ptr(), qb.as_mut_ptr(), &mi, qwm.as_mut_ptr(), &ni, qs.as_mut_ptr(), &ni, qw.as_mut_ptr(), &-1, qiw.as_mut_ptr(), &-1, &mut qinfo, 1, 1, 1, 1) };''',
QCHECK='''                    assert_eq!((wq.0, wq.1, wq.2), (qiw[0], qw[0], qw[1]), "workspace {cs}");''',
LW='(qw[1] as usize).max(qw[0] as usize).max(1)', LRW='0',
RDECL='''                    let (mut re_r, mut im_r, mut res_r) = (FortranArray::new(&vec![zr; n.max(1)], &[n.max(1)]), FortranArray::new(&vec![zr; n.max(1)], &[n.max(1)]), FortranArray::new(&vec![zr; n.max(1)], &[n.max(1)]));
                    let mut wk_r = FortranArray::new(&vec![zt; lw], &[lw]);''',
RCALL='''                    let (k_r, info_r) = g::@P@gedmd(jobs, jobz, jobr, jobf, whtsvd, mi, ni, &mut x_r, mi, &mut y_r, mi, nrnk, tol, &mut re_r, &mut im_r, &mut z_r, mi, &mut res_r, &mut b_r, mi, &mut w_r, ni, &mut s_r, ni, &mut wk_r, &mut iw_r).unwrap();''',
FDECL='''                    let (mut re_f, mut im_f) = (vec![zr; n.max(1)], vec![zr; n.max(1)]);
                    let mut wk_f = vec![zt; lw];''',
FCALL='''                    unsafe { ffi_gen::@P@gedmd_(&c1, &c2, &c3, &c4, &whtsvd, &mi, &ni, x_f.as_mut_ptr(), &mi, y_f.as_mut_ptr(), &mi, &nrnk, &tol, &mut k_f, re_f.as_mut_ptr(), im_f.as_mut_ptr(), z_f.as_mut_ptr(), &mi, res_f.as_mut_ptr(), b_f.as_mut_ptr(), &mi, w_f.as_mut_ptr(), &ni, s_f.as_mut_ptr(), &ni, wk_f.as_mut_ptr(), &lwi, iw_f.as_mut_ptr(), &liwi, &mut info_f) };''',
ECHECK='''                    assert_bit_exact(re_r.get_data(), &re_f, "gedmd reig", &cs);
                    assert_bit_exact(im_r.get_data(), &im_f, "gedmd imeig", &cs);
                    assert_bit_exact(&wk_r.get_data()[..n.min(lw)], &wk_f[..n.min(lw)], "gedmd work", &cs);''')
cplx = dict(
QUERY='''                    let (mut qiw, mut qw, mut qrw) = (vec![0i32; 2], vec![zt; 2], vec![zr; 2]);
                    let (mut qx, mut qy, mut qz, mut qb, mut qwm, mut qs) = (x0.clone(), y0.clone(), vec![zt; m * n], vec![zt; m * n], vec![zt; n * n], vec![zt; n * n]);
                    let (mut qe, mut qres) = (vec![zt; n], vec![zr; n]);
                    unsafe { ffi_gen::@P@gedmd_(&c1, &c2, &c3, &c4, &whtsvd, &mi, &ni, qx.as_mut_ptr(), &mi, qy.as_mut_ptr(), &mi, &nrnk, &tol, &mut qk, qe.as_mut_ptr(), qz.as_mut_ptr(), &mi, qres.as_mut_ptr(), qb.as_mut_ptr(), &mi, qwm.as_mut_ptr(), &ni, qs.as_mut_ptr(), &ni, qw.as_mut_ptr(), &-1, qrw.as_mut_ptr(), &-1, qiw.as_mut_ptr(), &-1, &mut qinfo, 1, 1, 1, 1) };''',
QCHECK='''                    let opt_exact = whtsvd != 4;
                    assert_eq!((wq.0, wq.1, wq.2), (qiw[0], qrw[0], qw[0]), "workspace {cs}");
                    if opt_exact { assert_eq!(wq.3, qw[1], "optimal workspace {cs}"); }''',
LW='(qw[1].real_part().max(qw[0].real_part()) as usize).max(1)', LRW='(qrw[0] as usize).max(1)',
RDECL='''                    let (mut e_r, mut res_r) = (FortranArray::new(&vec![zt; n.max(1)], &[n.max(1)]), FortranArray::new(&vec![zr; n.max(1)], &[n.max(1)]));
                    let mut wk_r = FortranArray::new(&vec![zt; lw], &[lw]);
                    let mut rw_r = FortranArray::new(&vec![zr; lrw], &[lrw]);''',
RCALL='''                    let (k_r, info_r) = g::@P@gedmd(jobs, jobz, jobr, jobf, whtsvd, mi, ni, &mut x_r, mi, &mut y_r, mi, nrnk, tol, &mut e_r, &mut z_r, mi, &mut res_r, &mut b_r, mi, &mut w_r, ni, &mut s_r, ni, &mut wk_r, &mut rw_r, &mut iw_r).unwrap();''',
FDECL='''                    let mut e_f = vec![zt; n.max(1)];
                    let mut wk_f = vec![zt; lw];
                    let mut rw_f = vec![zr; lrw];''',
FCALL='''                    unsafe { ffi_gen::@P@gedmd_(&c1, &c2, &c3, &c4, &whtsvd, &mi, &ni, x_f.as_mut_ptr(), &mi, y_f.as_mut_ptr(), &mi, &nrnk, &tol, &mut k_f, e_f.as_mut_ptr(), z_f.as_mut_ptr(), &mi, res_f.as_mut_ptr(), b_f.as_mut_ptr(), &mi, w_f.as_mut_ptr(), &ni, s_f.as_mut_ptr(), &ni, wk_f.as_mut_ptr(), &lwi, rw_f.as_mut_ptr(), &lrwi, iw_f.as_mut_ptr(), &liwi, &mut info_f) };''',
ECHECK='''                    assert_bit_exact(e_r.get_data(), &e_f, "gedmd eigs", &cs);
                    assert_bit_exact(&rw_r.get_data()[..n.min(lrw)], &rw_f[..n.min(lrw)], "gedmd rwork", &cs);''')
def inst(P, T, R, d):
    s = head
    for k, v in d.items():
        s = s.replace('@' + k + '@', v)
    return s.replace('@P@', P).replace('@T@', T).replace('@R@', R)
out = inst('s','f32','f32',real)+inst('d','f64','f64',real)+inst('c','Complex<f32>','f32',cplx)+inst('z','Complex<f64>','f64',cplx)
out += '''
#[test]
fn parity_gedmd() {
    check_gedmd_s("s", 41100);
    check_gedmd_d("d", 41200);
    check_gedmd_c("c", 41300);
    check_gedmd_z("z", 41400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
