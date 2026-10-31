head = r'''
fn check_gedmdq_@P@(name: &str, seed: u64) {
    use lapack_rs::gedmdq as g;
    type T = @T@;
    type R = @R@;
    let zt = <T as Elem>::from_f64(0.0);
    let zr = <R as Elem>::from_f64(0.0);
    let mut cnt = 0usize;
    let opts: [&str; 8] = ["SVRQRR", "CFNNNE", "YQNQRN", "NNNNNN", "SVNNNE", "NVRQNN", "CFNQNR", "NQNNRR"];
    for whtsvd in 1..=4i32 {
        for (m, n) in [(8usize, 5usize), (10, 7), (6, 6), (12, 9), (5, 6)] {
            for (oi, o) in opts.iter().enumerate() {
                let ob = o.as_bytes();
                let (jobs, jobz, jobr, jobq, jobt, jobf) = (ob[0] as char, ob[1] as char, ob[2] as char, ob[3] as char, ob[4] as char, ob[5] as char);
                for (ri, nrnk) in [-1i32, -2, 3].into_iter().enumerate() {
                    let tol: R = if ri == 1 { 1e-3 } else { 0.0 };
                    let mut rng = Rng::new(seed + (m * 101 + n * 13) as u64 + oi as u64 * 7 + ri as u64 * 3 + whtsvd as u64 * 1000);
                    let (mi, ni) = (m as i32, n as i32);
                    let mn = m.min(n);
                    let (ldx, ldb) = (mn, mn);
                    let nm1 = n - 1;
                    let f0: Vec<T> = (0..m * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                    let cs = format!("{name} {m}x{n} svd={whtsvd} {o} nrnk={nrnk} tol={tol}");
                    let cc = |c: char| (c as u8) as std::os::raw::c_char;
                    let (c1, c2, c3, c4, c5, c6) = (cc(jobs), cc(jobz), cc(jobr), cc(jobq), cc(jobt), cc(jobf));
                    let (ldxi, ldbi, ldvi) = (ldx as i32, ldb as i32, nm1 as i32);
                    let mk = |len: usize| vec![zt; len.max(1)];
                    let (mut qk, mut qinfo) = (0i32, 0i32);
@QUERY@
                    let wq = g::@P@gedmdq_work_size(jobs, jobz, jobr, jobq, jobt, jobf, whtsvd, mi, ni, mi, ldxi, ldxi, nrnk, tol, mi, ldbi, ldvi, ldvi).unwrap();
@QCHECK@
                    let liw = (qiw[0] as usize).max(1);
                    let (lw, lrw) = (@LW@, @LRW@);
                    let (liwi, lwi, lrwi) = (liw as i32, lw as i32, lrw as i32);
                    let (mut f_r, mut x_r, mut y_r) = (FortranArray::new(&f0, &[m, n]), FortranArray::new(&mk(mn * n), &[mn, n]), FortranArray::new(&mk(mn * n), &[mn, n]));
                    let (mut z_r, mut b_r, mut v_r, mut s_r) = (FortranArray::new(&mk(m * n), &[m, n]), FortranArray::new(&mk(mn * n), &[mn, n]), FortranArray::new(&mk(nm1 * nm1), &[nm1, nm1]), FortranArray::new(&mk(nm1 * nm1), &[nm1, nm1]));
@RDECL@
                    let mut iw_r = FortranArray::new(&vec![0i32; liw], &[liw]);
@RCALL@
                    let mut f_f = f0.clone();
                    let (mut x_f, mut y_f, mut z_f, mut b_f, mut v_f, mut s_f) = (mk(mn * n), mk(mn * n), mk(m * n), mk(mn * n), mk(nm1 * nm1), mk(nm1 * nm1));
                    let mut res_f = vec![zr; n.max(1)];
@FDECL@
                    let mut iw_f = vec![0i32; liw];
                    let (mut k_f, mut info_f) = (0i32, 0i32);
@FCALL@
                    assert_eq!((k_r, info_r), (k_f, info_f), "k/info {cs}");
                    cnt += usize::from(info_f == 0);
                    assert_bit_exact(f_r.get_data(), &f_f, "gedmdq f", &cs);
                    assert_bit_exact(x_r.get_data(), &x_f, "gedmdq x", &cs);
                    assert_bit_exact(y_r.get_data(), &y_f, "gedmdq y", &cs);
                    assert_bit_exact(z_r.get_data(), &z_f, "gedmdq z", &cs);
                    assert_bit_exact(b_r.get_data(), &b_f, "gedmdq b", &cs);
                    assert_bit_exact(v_r.get_data(), &v_f, "gedmdq v", &cs);
                    assert_bit_exact(s_r.get_data(), &s_f, "gedmdq s", &cs);
                    assert_bit_exact(res_r.get_data(), &res_f, "gedmdq res", &cs);
@ECHECK@
                }
            }
        }
    }
    assert!(cnt > 250, "{name}: vacuous ({cnt})");
}
'''
real = dict(
QUERY='''                    let (mut qiw, mut qw) = (vec![0i32; 2], vec![zt; 2]);
                    let (mut qf, mut qx, mut qy, mut qz, mut qb, mut qv, mut qs) = (f0.clone(), mk(mn * n), mk(mn * n), mk(m * n), mk(mn * n), mk(nm1 * nm1), mk(nm1 * nm1));
                    let (mut qre, mut qim, mut qres) = (vec![zr; n], vec![zr; n], vec![zr; n]);
                    unsafe { ffi_gen::@P@gedmdq_(&c1, &c2, &c3, &c4, &c5, &c6, &whtsvd, &mi, &ni, qf.as_mut_ptr(), &mi, qx.as_mut_ptr(), &ldxi, qy.as_mut_ptr(), &ldxi, &nrnk, &tol, &mut qk, qre.as_mut_ptr(), qim.as_mut_ptr(), qz.as_mut_ptr(), &mi, qres.as_mut_ptr(), qb.as_mut_ptr(), &ldbi, qv.as_mut_ptr(), &ldvi, qs.as_mut_ptr(), &ldvi, qw.as_mut_ptr(), &-1, qiw.as_mut_ptr(), &-1, &mut qinfo, 1, 1, 1, 1, 1, 1) };''',
QCHECK='''                    assert_eq!((wq.0, wq.1, wq.2), (qiw[0], qw[0], qw[1]), "workspace {cs}");
                    assert_eq!(qinfo, 0, "query info {cs}");''',
LW='(qw[1] as usize).max(qw[0] as usize).max(1)', LRW='0',
RDECL='''                    let (mut re_r, mut im_r, mut res_r) = (FortranArray::new(&vec![zr; n.max(1)], &[n.max(1)]), FortranArray::new(&vec![zr; n.max(1)], &[n.max(1)]), FortranArray::new(&vec![zr; n.max(1)], &[n.max(1)]));
                    let mut wk_r = FortranArray::new(&vec![zt; lw], &[lw]);''',
RCALL='''                    let (k_r, info_r) = g::@P@gedmdq(jobs, jobz, jobr, jobq, jobt, jobf, whtsvd, mi, ni, &mut f_r, mi, &mut x_r, ldxi, &mut y_r, ldxi, nrnk, tol, &mut re_r, &mut im_r, &mut z_r, mi, &mut res_r, &mut b_r, ldbi, &mut v_r, ldvi, &mut s_r, ldvi, &mut wk_r, &mut iw_r).unwrap();''',
FDECL='''                    let (mut re_f, mut im_f) = (vec![zr; n.max(1)], vec![zr; n.max(1)]);
                    let mut wk_f = vec![zt; lw];''',
FCALL='''                    unsafe { ffi_gen::@P@gedmdq_(&c1, &c2, &c3, &c4, &c5, &c6, &whtsvd, &mi, &ni, f_f.as_mut_ptr(), &mi, x_f.as_mut_ptr(), &ldxi, y_f.as_mut_ptr(), &ldxi, &nrnk, &tol, &mut k_f, re_f.as_mut_ptr(), im_f.as_mut_ptr(), z_f.as_mut_ptr(), &mi, res_f.as_mut_ptr(), b_f.as_mut_ptr(), &ldbi, v_f.as_mut_ptr(), &ldvi, s_f.as_mut_ptr(), &ldvi, wk_f.as_mut_ptr(), &lwi, iw_f.as_mut_ptr(), &liwi, &mut info_f, 1, 1, 1, 1, 1, 1) };''',
ECHECK='''                    assert_bit_exact(re_r.get_data(), &re_f, "gedmdq reig", &cs);
                    assert_bit_exact(im_r.get_data(), &im_f, "gedmdq imeig", &cs);''')
cplx = dict(
QUERY='''                    let (mut qiw, mut qw, mut qrw) = (vec![0i32; 2], vec![zt; 2], vec![zr; 2]);
                    let (mut qf, mut qx, mut qy, mut qz, mut qb, mut qv, mut qs) = (f0.clone(), mk(mn * n), mk(mn * n), mk(m * n), mk(mn * n), mk(nm1 * nm1), mk(nm1 * nm1));
                    let (mut qe, mut qres) = (vec![zt; n], vec![zr; n]);
                    unsafe { ffi_gen::@P@gedmdq_(&c1, &c2, &c3, &c4, &c5, &c6, &whtsvd, &mi, &ni, qf.as_mut_ptr(), &mi, qx.as_mut_ptr(), &ldxi, qy.as_mut_ptr(), &ldxi, &nrnk, &tol, &mut qk, qe.as_mut_ptr(), qz.as_mut_ptr(), &mi, qres.as_mut_ptr(), qb.as_mut_ptr(), &ldbi, qv.as_mut_ptr(), &ldvi, qs.as_mut_ptr(), &ldvi, qw.as_mut_ptr(), &-1, qrw.as_mut_ptr(), &-1, qiw.as_mut_ptr(), &-1, &mut qinfo, 1, 1, 1, 1, 1, 1) };''',
QCHECK='''                    let opt_exact = whtsvd != 4;
                    assert_eq!((wq.0, wq.1, wq.2), (qiw[0], qrw[0], qw[0]), "workspace {cs}");
                    if opt_exact { assert_eq!(wq.3, qw[1], "optimal workspace {cs}"); }
                    assert_eq!(qinfo, 0, "query info {cs}");''',
LW='(qw[1].real_part().max(qw[0].real_part()) as usize).max(1)', LRW='(qrw[0] as usize).max(1)',
RDECL='''                    let (mut e_r, mut res_r) = (FortranArray::new(&vec![zt; n.max(1)], &[n.max(1)]), FortranArray::new(&vec![zr; n.max(1)], &[n.max(1)]));
                    let mut wk_r = FortranArray::new(&vec![zt; lw], &[lw]);
                    let mut rw_r = FortranArray::new(&vec![zr; lrw], &[lrw]);''',
RCALL='''                    let (k_r, info_r) = g::@P@gedmdq(jobs, jobz, jobr, jobq, jobt, jobf, whtsvd, mi, ni, &mut f_r, mi, &mut x_r, ldxi, &mut y_r, ldxi, nrnk, tol, &mut e_r, &mut z_r, mi, &mut res_r, &mut b_r, ldbi, &mut v_r, ldvi, &mut s_r, ldvi, &mut wk_r, &mut rw_r, &mut iw_r).unwrap();''',
FDECL='''                    let mut e_f = vec![zt; n.max(1)];
                    let mut wk_f = vec![zt; lw];
                    let mut rw_f = vec![zr; lrw];''',
FCALL='''                    unsafe { ffi_gen::@P@gedmdq_(&c1, &c2, &c3, &c4, &c5, &c6, &whtsvd, &mi, &ni, f_f.as_mut_ptr(), &mi, x_f.as_mut_ptr(), &ldxi, y_f.as_mut_ptr(), &ldxi, &nrnk, &tol, &mut k_f, e_f.as_mut_ptr(), z_f.as_mut_ptr(), &mi, res_f.as_mut_ptr(), b_f.as_mut_ptr(), &ldbi, v_f.as_mut_ptr(), &ldvi, s_f.as_mut_ptr(), &ldvi, wk_f.as_mut_ptr(), &lwi, rw_f.as_mut_ptr(), &lrwi, iw_f.as_mut_ptr(), &liwi, &mut info_f, 1, 1, 1, 1, 1, 1) };''',
ECHECK='''                    assert_bit_exact(e_r.get_data(), &e_f, "gedmdq eigs", &cs);''')
def inst(P, T, R, d):
    s = head
    for k, v in d.items():
        s = s.replace('@' + k + '@', v)
    return s.replace('@P@', P).replace('@T@', T).replace('@R@', R)
out = inst('s','f32','f32',real)+inst('d','f64','f64',real)+inst('c','Complex<f32>','f32',cplx)+inst('z','Complex<f64>','f64',cplx)
out += '''
#[test]
fn parity_gedmdq() {
    check_gedmdq_s("s", 42100);
    check_gedmdq_d("d", 42200);
    check_gedmdq_c("c", 42300);
    check_gedmdq_z("z", 42400);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out)
