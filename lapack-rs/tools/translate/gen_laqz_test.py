real = r'''
macro_rules! check_laqz_real {
    ($name:expr, $t:ty, $l1:path, $l2:path, $l3:path, $l3ws:path, $l4:path, $l4ws:path,
     $f1:path, $f2:path, $f3:path, $f4:path, $gghrd:path, $seed:expr) => {{
        use lapack_rs::options::Compz;
        let name: &str = $name;
        let zero = <$t as Elem>::from_f64(0.0);
        let two = <$t as Elem>::from_f64(2.0);
        let lg = |b: bool| i32::from(b);
        let mk = |rng: &mut Rng, n: usize, ld: usize, hess: bool| -> (Vec<$t>, Vec<$t>) {
            let a: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(rng)).collect();
            let mut b: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(rng)).collect();
            for j in 0..n {
                for i in j + 1..n {
                    b[i + j * ld] = zero;
                }
                b[j + j * ld] = b[j + j * ld] + two;
            }
            if !hess {
                return (a, b);
            }
            let mut a_h = fa(&a, &[ld, n]);
            let mut b_h = fa(&b, &[ld, n]);
            let mut q1 = FortranArray::new(&[zero], &[1, 1]);
            let mut z1 = FortranArray::new(&[zero], &[1, 1]);
            $gghrd(
                Compz::NoVectors, Compz::NoVectors, n as i32, 1, n as i32, &mut a_h, ld as i32,
                &mut b_h, ld as i32, &mut q1, 1, &mut z1, 1,
            )
            .unwrap();
            (a_h.get_data().to_vec(), b_h.get_data().to_vec())
        };
        let mut ran = 0usize;
        // laqz1: shift polynomial column
        for t in 0..12u64 {
            let mut rng = Rng::new($seed + t);
            let ld = 5usize;
            let (a0, b0) = mk(&mut rng, 4, ld, false);
            let s: Vec<$t> = (0..5).map(|_| <$t as Elem>::sample(&mut rng)).collect();
            let (sr1, sr2, si, be1, be2) = (s[0], s[1], s[2], s[3] + two, s[4] + two);
            let mut v_r = FortranArray::new(&[zero; 3], &[3]);
            $l1(&fa(&a0, &[ld, 4]), ld as i32, &fa(&b0, &[ld, 4]), ld as i32, sr1, sr2, si, be1, be2, &mut v_r).unwrap();
            let mut v_f = vec![zero; 3];
            let ldi = ld as i32;
            unsafe { $f1(a0.as_ptr(), &ldi, b0.as_ptr(), &ldi, &sr1, &sr2, &si, &be1, &be2, v_f.as_mut_ptr()) };
            assert_bit_exact(v_r.get_data(), &v_f, &format!("{name}laqz1 v"), &format!("t={t}"));
            ran += 1;
        }
        // laqz2: chase a 3x3 bulge
        for (n, k) in [(8usize, 1i32), (8, 3), (8, 6), (12, 5), (12, 10)] {
            for (ilq, ilz) in [(true, true), (false, false), (true, false)] {
                let mut rng = Rng::new($seed + 100 + (n * 13) as u64 + k as u64);
                let ld = n + 1;
                let (a0, b0) = mk(&mut rng, n, ld, false);
                let q0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                let z0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                let (ni, ldi) = (n as i32, ld as i32);
                for (istartm, istopm, ihi) in [(1, ni, ni), (1, ni, (k + 2).min(ni)), (2, ni - 1, ni - 1)] {
                    if k + 2 > ihi { continue; }
                    let c = format!("n={n} k={k} ilq={ilq} ilz={ilz} {istartm},{istopm},{ihi}");
                    let (mut a_r, mut b_r, mut q_r, mut z_r) = (fa(&a0, &[ld, n]), fa(&b0, &[ld, n]), fa(&q0, &[ld, n]), fa(&z0, &[ld, n]));
                    $l2(ilq, ilz, k, istartm, istopm, ihi, &mut a_r, ldi, &mut b_r, ldi, ni, 1, &mut q_r, ldi, ni, 1, &mut z_r, ldi).unwrap();
                    let (mut a_f, mut b_f, mut q_f, mut z_f) = (a0.clone(), b0.clone(), q0.clone(), z0.clone());
                    unsafe { $f2(&lg(ilq), &lg(ilz), &k, &istartm, &istopm, &ihi, a_f.as_mut_ptr(), &ldi, b_f.as_mut_ptr(), &ldi, &ni, &1, q_f.as_mut_ptr(), &ldi, &ni, &1, z_f.as_mut_ptr(), &ldi) };
                    assert_bit_exact(a_r.get_data(), &a_f, &format!("{name}laqz2 a"), &c);
                    assert_bit_exact(b_r.get_data(), &b_f, &format!("{name}laqz2 b"), &c);
                    assert_bit_exact(q_r.get_data(), &q_f, &format!("{name}laqz2 q"), &c);
                    assert_bit_exact(z_r.get_data(), &z_f, &format!("{name}laqz2 z"), &c);
                    ran += 1;
                }
            }
        }
        // laqz3: aggressive early deflation
        for (n, nw, ilschur) in [(10usize, 4i32, true), (16, 6, false), (24, 8, true), (24, 30, true), (40, 12, false)] {
            for (ilq, ilz) in [(true, true), (false, false)] {
                for ilo in [1i32, 2] {
                    let mut rng = Rng::new($seed + 200 + (n * 7) as u64 + nw as u64);
                    let ld = n + 1;
                    let (a0, b0) = mk(&mut rng, n, ld, true);
                    let q0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                    let z0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                    let (ni, ldi, ihi) = (n as i32, ld as i32, n as i32);
                    let jw = nw.min(ihi - ilo + 1).max(1) as usize;
                    let ldqc = jw as i32 + 1;
                    let rec = 0i32;
                    let lw = $l3ws(ni, ilo, ihi, nw, rec) as usize;
                    // reference workspace query
                    let mut wq = [zero];
                    let (mut ns_f, mut nd_f, mut info_f) = (0i32, 0i32, 0i32);
                    let mut dm = vec![zero; ld * n];
                    unsafe { $f3(&lg(true), &lg(ilq), &lg(ilz), &ni, &ilo, &ihi, &nw, dm.as_mut_ptr(), &ldi, dm.as_mut_ptr(), &ldi, dm.as_mut_ptr(), &ldi, dm.as_mut_ptr(), &ldi, &mut ns_f, &mut nd_f, dm.as_mut_ptr(), dm.as_mut_ptr(), dm.as_mut_ptr(), dm.as_mut_ptr(), &ldqc, dm.as_mut_ptr(), &ldqc, wq.as_mut_ptr(), &-1, &rec, &mut info_f) };
                    assert_eq!(wq[0] as usize, lw, "{name} laqz3 workspace n={n} nw={nw}");
                    let c = format!("n={n} nw={nw} ilo={ilo} ilschur={ilschur} ilq={ilq}");
                    let mut aws = vec![zero; n];
                    let w0 = vec![<$t as Elem>::from_f64(0.5); lw];
                    let (mut a_r, mut b_r, mut q_r, mut z_r) = (fa(&a0, &[ld, n]), fa(&b0, &[ld, n]), fa(&q0, &[ld, n]), fa(&z0, &[ld, n]));
                    let (mut ar, mut ai, mut be) = (FortranArray::new(&aws, &[n]), FortranArray::new(&aws, &[n]), FortranArray::new(&aws, &[n]));
                    let qcz = vec![zero; ldqc as usize * jw];
                    let (mut qc_r, mut zc_r) = (fa(&qcz, &[ldqc as usize, jw]), fa(&qcz, &[ldqc as usize, jw]));
                    let mut w_r = FortranArray::new(&w0, &[lw]);
                    let (ns_r, nd_r, info_r) = $l3(ilschur, ilq, ilz, ni, ilo, ihi, nw, &mut a_r, ldi, &mut b_r, ldi, &mut q_r, ldi, &mut z_r, ldi, &mut ar, &mut ai, &mut be, &mut qc_r, ldqc, &mut zc_r, ldqc, &mut w_r, rec).unwrap();
                    let (mut a_f, mut b_f, mut q_f, mut z_f) = (a0.clone(), b0.clone(), q0.clone(), z0.clone());
                    let (mut ar_f, mut ai_f, mut be_f) = (aws.clone(), aws.clone(), aws.clone());
                    let (mut qc_f, mut zc_f) = (qcz.clone(), qcz.clone());
                    let mut w_f = w0.clone();
                    let lwi = lw as i32;
                    unsafe { $f3(&lg(ilschur), &lg(ilq), &lg(ilz), &ni, &ilo, &ihi, &nw, a_f.as_mut_ptr(), &ldi, b_f.as_mut_ptr(), &ldi, q_f.as_mut_ptr(), &ldi, z_f.as_mut_ptr(), &ldi, &mut ns_f, &mut nd_f, ar_f.as_mut_ptr(), ai_f.as_mut_ptr(), be_f.as_mut_ptr(), qc_f.as_mut_ptr(), &ldqc, zc_f.as_mut_ptr(), &ldqc, w_f.as_mut_ptr(), &lwi, &rec, &mut info_f) };
                    aws.clear();
                    assert_eq!((ns_r, nd_r, info_r), (ns_f, nd_f, info_f), "{name} laqz3 ns/nd/info {c}");
                    assert_bit_exact(a_r.get_data(), &a_f, &format!("{name}laqz3 a"), &c);
                    assert_bit_exact(b_r.get_data(), &b_f, &format!("{name}laqz3 b"), &c);
                    assert_bit_exact(q_r.get_data(), &q_f, &format!("{name}laqz3 q"), &c);
                    assert_bit_exact(z_r.get_data(), &z_f, &format!("{name}laqz3 z"), &c);
                    assert_bit_exact(ar.get_data(), &ar_f, &format!("{name}laqz3 alphar"), &c);
                    assert_bit_exact(ai.get_data(), &ai_f, &format!("{name}laqz3 alphai"), &c);
                    assert_bit_exact(be.get_data(), &be_f, &format!("{name}laqz3 beta"), &c);
                    assert_bit_exact(qc_r.get_data(), &qc_f, &format!("{name}laqz3 qc"), &c);
                    assert_bit_exact(zc_r.get_data(), &zc_f, &format!("{name}laqz3 zc"), &c);
                    ran += 1;
                }
            }
        }
        // laqz4: multishift sweep
        for (n, nshifts, nb, ilschur) in [(12usize, 2i32, 6i32, true), (16, 4, 8, false), (24, 4, 9, true), (30, 6, 12, true), (40, 8, 14, false)] {
            for (ilq, ilz) in [(true, true), (false, false)] {
                for ilo in [1i32, 3] {
                    let mut rng = Rng::new($seed + 300 + (n * 5) as u64 + nshifts as u64);
                    let ld = n + 1;
                    let (a0, b0) = mk(&mut rng, n, ld, true);
                    let q0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                    let z0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                    let (ni, ldi, ihi) = (n as i32, ld as i32, n as i32 - 1);
                    let ns = nshifts as usize;
                    let mut sr0 = vec![zero; ns];
                    let mut si0 = vec![zero; ns];
                    let ss0 = vec![<$t as Elem>::from_f64(1.0); ns];
                    for p in 0..ns / 2 {
                        sr0[2 * p] = <$t as Elem>::sample(&mut rng);
                        sr0[2 * p + 1] = sr0[2 * p];
                        if p % 2 == 0 {
                            let w = <$t as Elem>::sample(&mut rng);
                            si0[2 * p] = w * w + <$t as Elem>::from_f64(0.25);
                            si0[2 * p + 1] = zero - si0[2 * p];
                        } else {
                            sr0[2 * p + 1] = <$t as Elem>::sample(&mut rng);
                        }
                    }
                    let ldqc = nb + 1;
                    let lw = $l4ws(ni, nb) as usize;
                    let c = format!("n={n} nshifts={nshifts} nb={nb} ilo={ilo} ilschur={ilschur} ilq={ilq}");
                    let w0 = vec![<$t as Elem>::from_f64(0.5); lw];
                    let qcz = vec![zero; ldqc as usize * nb as usize];
                    let (mut a_r, mut b_r, mut q_r, mut z_r) = (fa(&a0, &[ld, n]), fa(&b0, &[ld, n]), fa(&q0, &[ld, n]), fa(&z0, &[ld, n]));
                    let (mut sr_r, mut si_r, mut ss_r) = (FortranArray::new(&sr0, &[ns]), FortranArray::new(&si0, &[ns]), FortranArray::new(&ss0, &[ns]));
                    let (mut qc_r, mut zc_r) = (fa(&qcz, &[ldqc as usize, nb as usize]), fa(&qcz, &[ldqc as usize, nb as usize]));
                    let mut w_r = FortranArray::new(&w0, &[lw]);
                    $l4(ilschur, ilq, ilz, ni, ilo, ihi, nshifts, nb, &mut sr_r, &mut si_r, &mut ss_r, &mut a_r, ldi, &mut b_r, ldi, &mut q_r, ldi, &mut z_r, ldi, &mut qc_r, ldqc, &mut zc_r, ldqc, &mut w_r).unwrap();
                    let (mut a_f, mut b_f, mut q_f, mut z_f) = (a0.clone(), b0.clone(), q0.clone(), z0.clone());
                    let (mut sr_f, mut si_f, mut ss_f) = (sr0.clone(), si0.clone(), ss0.clone());
                    let (mut qc_f, mut zc_f) = (qcz.clone(), qcz.clone());
                    let mut w_f = w0.clone();
                    let (lwi, mut info_f) = (lw as i32, 0i32);
                    unsafe { $f4(&lg(ilschur), &lg(ilq), &lg(ilz), &ni, &ilo, &ihi, &nshifts, &nb, sr_f.as_mut_ptr(), si_f.as_mut_ptr(), ss_f.as_mut_ptr(), a_f.as_mut_ptr(), &ldi, b_f.as_mut_ptr(), &ldi, q_f.as_mut_ptr(), &ldi, z_f.as_mut_ptr(), &ldi, qc_f.as_mut_ptr(), &ldqc, zc_f.as_mut_ptr(), &ldqc, w_f.as_mut_ptr(), &lwi, &mut info_f) };
                    assert_eq!(info_f, 0, "{name} laqz4 {c}");
                    assert_bit_exact(a_r.get_data(), &a_f, &format!("{name}laqz4 a"), &c);
                    assert_bit_exact(b_r.get_data(), &b_f, &format!("{name}laqz4 b"), &c);
                    assert_bit_exact(q_r.get_data(), &q_f, &format!("{name}laqz4 q"), &c);
                    assert_bit_exact(z_r.get_data(), &z_f, &format!("{name}laqz4 z"), &c);
                    assert_bit_exact(sr_r.get_data(), &sr_f, &format!("{name}laqz4 sr"), &c);
                    assert_bit_exact(si_r.get_data(), &si_f, &format!("{name}laqz4 si"), &c);
                    assert_bit_exact(ss_r.get_data(), &ss_f, &format!("{name}laqz4 ss"), &c);
                    assert_bit_exact(qc_r.get_data(), &qc_f, &format!("{name}laqz4 qc"), &c);
                    assert_bit_exact(zc_r.get_data(), &zc_f, &format!("{name}laqz4 zc"), &c);
                    ran += 1;
                }
            }
        }
        assert!(ran > 60);
    }};
}

#[test]
fn parity_laqz_parts_real() {
    use lapack_rs::laqz as g;
    check_laqz_real!("s", f32, g::slaqz1, g::slaqz2, g::slaqz3, g::slaqz3_work_size, g::slaqz4, g::slaqz4_work_size,
        ffi_gen::slaqz1_, ffi_gen::slaqz2_, ffi_gen::slaqz3_, ffi_gen::slaqz4_, lapack_rs::gghrd::sgghrd, 61000);
    check_laqz_real!("d", f64, g::dlaqz1, g::dlaqz2, g::dlaqz3, g::dlaqz3_work_size, g::dlaqz4, g::dlaqz4_work_size,
        ffi_gen::dlaqz1_, ffi_gen::dlaqz2_, ffi_gen::dlaqz3_, ffi_gen::dlaqz4_, lapack_rs::gghrd::dgghrd, 61100);
}
'''
cplx = r'''
macro_rules! check_laqz_cplx {
    ($name:expr, $t:ty, $r:ty, $l1:path, $l2:path, $l2ws:path, $l3:path, $l3ws:path,
     $f1:path, $f2:path, $f3:path, $gghrd:path, $seed:expr) => {{
        use lapack_rs::options::Compz;
        let name: &str = $name;
        let zero = <$t as Elem>::from_f64(0.0);
        let two = <$t as Elem>::from_f64(2.0);
        let lg = |b: bool| i32::from(b);
        let mk = |rng: &mut Rng, n: usize, ld: usize, hess: bool| -> (Vec<$t>, Vec<$t>) {
            let a: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(rng)).collect();
            let mut b: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(rng)).collect();
            for j in 0..n {
                for i in j + 1..n {
                    b[i + j * ld] = zero;
                }
                b[j + j * ld] = b[j + j * ld] + two;
            }
            if !hess {
                return (a, b);
            }
            let mut a_h = fa(&a, &[ld, n]);
            let mut b_h = fa(&b, &[ld, n]);
            let mut q1 = FortranArray::new(&[zero], &[1, 1]);
            let mut z1 = FortranArray::new(&[zero], &[1, 1]);
            $gghrd(
                Compz::NoVectors, Compz::NoVectors, n as i32, 1, n as i32, &mut a_h, ld as i32,
                &mut b_h, ld as i32, &mut q1, 1, &mut z1, 1,
            )
            .unwrap();
            (a_h.get_data().to_vec(), b_h.get_data().to_vec())
        };
        let mut ran = 0usize;
        // laqz1: chase a 1x1 bulge
        for (n, k) in [(6usize, 1i32), (6, 3), (6, 5), (10, 4), (10, 9)] {
            for (ilq, ilz) in [(true, true), (false, false), (false, true)] {
                let mut rng = Rng::new($seed + (n * 13) as u64 + k as u64);
                let ld = n + 1;
                let (a0, b0) = mk(&mut rng, n, ld, false);
                let q0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                let z0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                let (ni, ldi) = (n as i32, ld as i32);
                for (istartm, istopm, ihi) in [(1, ni, ni), (1, ni, (k + 1).min(ni)), (2, ni - 1, ni - 1)] {
                    if k + 1 > ihi { continue; }
                    let c = format!("n={n} k={k} ilq={ilq} ilz={ilz} {istartm},{istopm},{ihi}");
                    let (mut a_r, mut b_r, mut q_r, mut z_r) = (fa(&a0, &[ld, n]), fa(&b0, &[ld, n]), fa(&q0, &[ld, n]), fa(&z0, &[ld, n]));
                    $l1(ilq, ilz, k, istartm, istopm, ihi, &mut a_r, ldi, &mut b_r, ldi, ni, 1, &mut q_r, ldi, ni, 1, &mut z_r, ldi).unwrap();
                    let (mut a_f, mut b_f, mut q_f, mut z_f) = (a0.clone(), b0.clone(), q0.clone(), z0.clone());
                    unsafe { $f1(&lg(ilq), &lg(ilz), &k, &istartm, &istopm, &ihi, a_f.as_mut_ptr(), &ldi, b_f.as_mut_ptr(), &ldi, &ni, &1, q_f.as_mut_ptr(), &ldi, &ni, &1, z_f.as_mut_ptr(), &ldi) };
                    assert_bit_exact(a_r.get_data(), &a_f, &format!("{name}laqz1 a"), &c);
                    assert_bit_exact(b_r.get_data(), &b_f, &format!("{name}laqz1 b"), &c);
                    assert_bit_exact(q_r.get_data(), &q_f, &format!("{name}laqz1 q"), &c);
                    assert_bit_exact(z_r.get_data(), &z_f, &format!("{name}laqz1 z"), &c);
                    ran += 1;
                }
            }
        }
        // laqz2: aggressive early deflation
        for (n, nw, ilschur) in [(10usize, 4i32, true), (16, 6, false), (24, 8, true), (24, 30, true), (40, 12, false)] {
            for (ilq, ilz) in [(true, true), (false, false)] {
                for ilo in [1i32, 2] {
                    let mut rng = Rng::new($seed + 200 + (n * 7) as u64 + nw as u64);
                    let ld = n + 1;
                    let (a0, b0) = mk(&mut rng, n, ld, true);
                    let q0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                    let z0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                    let (ni, ldi, ihi) = (n as i32, ld as i32, n as i32);
                    let jw = nw.min(ihi - ilo + 1).max(1) as usize;
                    let ldqc = jw as i32 + 1;
                    let rec = 0i32;
                    let lw = $l2ws(ni, ilo, ihi, nw, rec) as usize;
                    let mut wq = [zero];
                    let (mut ns_f, mut nd_f, mut info_f) = (0i32, 0i32, 0i32);
                    let mut dm = vec![zero; ld * n];
                    let mut rdm = vec![<$r as Elem>::from_f64(0.0); n.max(1)];
                    unsafe { $f2(&lg(true), &lg(ilq), &lg(ilz), &ni, &ilo, &ihi, &nw, dm.as_mut_ptr(), &ldi, dm.as_mut_ptr(), &ldi, dm.as_mut_ptr(), &ldi, dm.as_mut_ptr(), &ldi, &mut ns_f, &mut nd_f, dm.as_mut_ptr(), dm.as_mut_ptr(), dm.as_mut_ptr(), &ldqc, dm.as_mut_ptr(), &ldqc, wq.as_mut_ptr(), &-1, rdm.as_mut_ptr(), &rec, &mut info_f) };
                    assert_eq!(wq[0].real_part() as usize, lw, "{name} laqz2 workspace n={n} nw={nw}");
                    let c = format!("n={n} nw={nw} ilo={ilo} ilschur={ilschur} ilq={ilq}");
                    let aws = vec![zero; n];
                    let w0 = vec![<$t as Elem>::from_f64(0.5); lw];
                    let (mut a_r, mut b_r, mut q_r, mut z_r) = (fa(&a0, &[ld, n]), fa(&b0, &[ld, n]), fa(&q0, &[ld, n]), fa(&z0, &[ld, n]));
                    let (mut al, mut be) = (FortranArray::new(&aws, &[n]), FortranArray::new(&aws, &[n]));
                    let qcz = vec![zero; ldqc as usize * jw];
                    let (mut qc_r, mut zc_r) = (fa(&qcz, &[ldqc as usize, jw]), fa(&qcz, &[ldqc as usize, jw]));
                    let mut w_r = FortranArray::new(&w0, &[lw]);
                    let (ns_r, nd_r) = $l2(ilschur, ilq, ilz, ni, ilo, ihi, nw, &mut a_r, ldi, &mut b_r, ldi, &mut q_r, ldi, &mut z_r, ldi, &mut al, &mut be, &mut qc_r, ldqc, &mut zc_r, ldqc, &mut w_r, rec).unwrap();
                    let (mut a_f, mut b_f, mut q_f, mut z_f) = (a0.clone(), b0.clone(), q0.clone(), z0.clone());
                    let (mut al_f, mut be_f) = (aws.clone(), aws.clone());
                    let (mut qc_f, mut zc_f) = (qcz.clone(), qcz.clone());
                    let mut w_f = w0.clone();
                    let mut rw_f = vec![<$r as Elem>::from_f64(0.0); n.max(1)];
                    let lwi = lw as i32;
                    unsafe { $f2(&lg(ilschur), &lg(ilq), &lg(ilz), &ni, &ilo, &ihi, &nw, a_f.as_mut_ptr(), &ldi, b_f.as_mut_ptr(), &ldi, q_f.as_mut_ptr(), &ldi, z_f.as_mut_ptr(), &ldi, &mut ns_f, &mut nd_f, al_f.as_mut_ptr(), be_f.as_mut_ptr(), qc_f.as_mut_ptr(), &ldqc, zc_f.as_mut_ptr(), &ldqc, w_f.as_mut_ptr(), &lwi, rw_f.as_mut_ptr(), &rec, &mut info_f) };
                    assert_eq!((ns_r, nd_r), (ns_f, nd_f), "{name} laqz2 ns/nd {c}");
                    assert_bit_exact(a_r.get_data(), &a_f, &format!("{name}laqz2 a"), &c);
                    assert_bit_exact(b_r.get_data(), &b_f, &format!("{name}laqz2 b"), &c);
                    assert_bit_exact(q_r.get_data(), &q_f, &format!("{name}laqz2 q"), &c);
                    assert_bit_exact(z_r.get_data(), &z_f, &format!("{name}laqz2 z"), &c);
                    assert_bit_exact(al.get_data(), &al_f, &format!("{name}laqz2 alpha"), &c);
                    assert_bit_exact(be.get_data(), &be_f, &format!("{name}laqz2 beta"), &c);
                    assert_bit_exact(qc_r.get_data(), &qc_f, &format!("{name}laqz2 qc"), &c);
                    assert_bit_exact(zc_r.get_data(), &zc_f, &format!("{name}laqz2 zc"), &c);
                    ran += 1;
                }
            }
        }
        // laqz3: multishift sweep
        for (n, nshifts, nb, ilschur) in [(12usize, 2i32, 6i32, true), (16, 4, 8, false), (24, 4, 9, true), (30, 6, 12, true), (40, 8, 14, false)] {
            for (ilq, ilz) in [(true, true), (false, false)] {
                for ilo in [1i32, 3] {
                    let mut rng = Rng::new($seed + 300 + (n * 5) as u64 + nshifts as u64);
                    let ld = n + 1;
                    let (a0, b0) = mk(&mut rng, n, ld, true);
                    let q0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                    let z0: Vec<$t> = (0..ld * n).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                    let (ni, ldi, ihi) = (n as i32, ld as i32, n as i32 - 1);
                    let ns = nshifts as usize;
                    let al0: Vec<$t> = (0..ns).map(|_| <$t as Elem>::sample(&mut rng)).collect();
                    let be0: Vec<$t> = (0..ns).map(|_| <$t as Elem>::sample(&mut rng) + two).collect();
                    let ldqc = nb + 1;
                    let lw = ($l3ws)(ni, nb) as usize;
                    let c = format!("n={n} nshifts={nshifts} nb={nb} ilo={ilo} ilschur={ilschur} ilq={ilq}");
                    let w0 = vec![<$t as Elem>::from_f64(0.5); lw];
                    let qcz = vec![zero; ldqc as usize * nb as usize];
                    let (mut a_r, mut b_r, mut q_r, mut z_r) = (fa(&a0, &[ld, n]), fa(&b0, &[ld, n]), fa(&q0, &[ld, n]), fa(&z0, &[ld, n]));
                    let (mut al_r, mut be_r) = (FortranArray::new(&al0, &[ns]), FortranArray::new(&be0, &[ns]));
                    let (mut qc_r, mut zc_r) = (fa(&qcz, &[ldqc as usize, nb as usize]), fa(&qcz, &[ldqc as usize, nb as usize]));
                    let mut w_r = FortranArray::new(&w0, &[lw]);
                    $l3(ilschur, ilq, ilz, ni, ilo, ihi, nshifts, nb, &mut al_r, &mut be_r, &mut a_r, ldi, &mut b_r, ldi, &mut q_r, ldi, &mut z_r, ldi, &mut qc_r, ldqc, &mut zc_r, ldqc, &mut w_r).unwrap();
                    let (mut a_f, mut b_f, mut q_f, mut z_f) = (a0.clone(), b0.clone(), q0.clone(), z0.clone());
                    let (mut al_f, mut be_f) = (al0.clone(), be0.clone());
                    let (mut qc_f, mut zc_f) = (qcz.clone(), qcz.clone());
                    let mut w_f = w0.clone();
                    let (lwi, mut info_f) = (lw as i32, 0i32);
                    unsafe { $f3(&lg(ilschur), &lg(ilq), &lg(ilz), &ni, &ilo, &ihi, &nshifts, &nb, al_f.as_mut_ptr(), be_f.as_mut_ptr(), a_f.as_mut_ptr(), &ldi, b_f.as_mut_ptr(), &ldi, q_f.as_mut_ptr(), &ldi, z_f.as_mut_ptr(), &ldi, qc_f.as_mut_ptr(), &ldqc, zc_f.as_mut_ptr(), &ldqc, w_f.as_mut_ptr(), &lwi, &mut info_f) };
                    assert_eq!(info_f, 0, "{name} laqz3 {c}");
                    assert_bit_exact(a_r.get_data(), &a_f, &format!("{name}laqz3 a"), &c);
                    assert_bit_exact(b_r.get_data(), &b_f, &format!("{name}laqz3 b"), &c);
                    assert_bit_exact(q_r.get_data(), &q_f, &format!("{name}laqz3 q"), &c);
                    assert_bit_exact(z_r.get_data(), &z_f, &format!("{name}laqz3 z"), &c);
                    assert_bit_exact(al_r.get_data(), &al_f, &format!("{name}laqz3 alpha"), &c);
                    assert_bit_exact(be_r.get_data(), &be_f, &format!("{name}laqz3 beta"), &c);
                    assert_bit_exact(qc_r.get_data(), &qc_f, &format!("{name}laqz3 qc"), &c);
                    assert_bit_exact(zc_r.get_data(), &zc_f, &format!("{name}laqz3 zc"), &c);
                    ran += 1;
                }
            }
        }
        assert!(ran > 50);
    }};
}

#[test]
fn parity_laqz_parts_cplx() {
    use lapack_rs::laqz_complex as g;
    check_laqz_cplx!("c", Complex<f32>, f32, g::claqz1, g::claqz2, g::claqz2_work_size, g::claqz3, g::claqz3_work_size,
        ffi_gen::claqz1_, ffi_gen::claqz2_, ffi_gen::claqz3_, lapack_rs::gghrd::cgghrd, 61200);
    check_laqz_cplx!("z", Complex<f64>, f64, g::zlaqz1, g::zlaqz2, g::zlaqz2_work_size, g::zlaqz3, g::zlaqz3_work_size,
        ffi_gen::zlaqz1_, ffi_gen::zlaqz2_, ffi_gen::zlaqz3_, lapack_rs::gghrd::zgghrd, 61300);
}
'''
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs','a').write(real+cplx)
