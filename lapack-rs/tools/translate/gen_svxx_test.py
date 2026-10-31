TY = {'s': ('f32', 'f32'), 'd': ('f64', 'f64'), 'c': ('Complex<f32>', 'f32'), 'z': ('Complex<f64>', 'f64')}

HEAD = '''
fn check_@F@svxx_@P@(name: &str, seed: u64) {
    use lapack_rs::svxx as q;
    use lapack_rs::options::{Equed, Fact, Trans, Uplo};
    #[allow(unused_imports)]
    use num::complex::ComplexFloat;
    type T = @T@;
    type R = @R@;
    let (zt, zr) = (<T as Elem>::from_f64(0.0), <R as Elem>::from_f64(0.0));
    let mut ran = 0usize;
    for &(n, nrhs) in &[(1usize, 1usize), (3, 2), (8, 3)] {
        for scaled in [false, true] {
            for fi in 0..3usize {
                let (fact, fc) = [(Fact::NotFactored, b'N'), (Fact::Equilibrate, b'E'), (Fact::Factored, b'F')][fi];
                let fc = fc as i8;
@LOOPS@
                    for pv in 0..4usize {
                        let mut rng = Rng::new(seed + (n * 131 + nrhs * 17) as u64 + (scaled as u64) * 7 + (fi as u64) * 50 + (pv as u64) * 1000 + @VSEED@);
                        let lda = n + 1;
                        let ldb = n + pv % 2;
                        let dom = n as f64 + 1.0;
                        let (ni, nrhsi, ldai, ldbi) = (n as i32, nrhs as i32, lda as i32, ldb as i32);
@BUILD@
                        let b0: Vec<T> = (0..ldb * nrhs).map(|_| <T as Elem>::sample(&mut rng)).collect();
                        let neb = 3usize;
                        let nebi = neb as i32;
                        let (npi, params0): (i32, Vec<R>) = match pv {
                            0 => (0, vec![zr; 3]),
                            1 => (3, vec![<R as Elem>::from_f64(-1.0); 3]),
                            2 => (3, vec![<R as Elem>::from_f64(1.0), <R as Elem>::from_f64(12.0), zr]),
                            _ => (3, vec![zr, <R as Elem>::from_f64(10.0), <R as Elem>::from_f64(1.0)]),
                        };
@WORKDECL@
                        let (mut a_f, mut af_f, mut b_f, mut x_f, mut berr_f) = (@AINIT@.clone(), @AFINIT@.clone(), b0.clone(), vec![zt; ldb * nrhs], vec![zr; nrhs]);
                        let (mut ebn_f, mut ebc_f) = (vec![zr; nrhs * neb], vec![zr; nrhs * neb]);
                        let mut params_f = params0.clone();
                        let (mut rcond_f, mut rpv_f, mut info_f) = (zr, zr, 0i32);
@FCALL@
                        let (mut a_r, mut af_r, mut b_r) = (FortranArray::new(&@AINIT@, &[@ADIM@]), FortranArray::new(&@AFINIT@, &[@AFDIM@]), FortranArray::new(&b0, &[ldb, nrhs]));
                        let mut x_r = FortranArray::new(&vec![zt; ldb * nrhs], &[ldb, nrhs]);
                        let mut berr_r = FortranArray::new(&vec![zr; nrhs], &[nrhs]);
                        let mut ebn_r = FortranArray::new(&vec![zr; nrhs * neb], &[nrhs, neb]);
                        let mut ebc_r = FortranArray::new(&vec![zr; nrhs * neb], &[nrhs, neb]);
                        let mut params_r = FortranArray::new(&params0, &[3]);
@RCALL@
                        let cs = format!("{name} n={n} nrhs={nrhs} scaled={scaled} fact={fi} pv={pv} @CASE@");
                        assert_eq!(info_r, info_f, "info {cs}");
                        assert_eq!(@EQCMP@, "equed {cs}");
                        assert_bit_exact(&[rcond_r], &[rcond_f], "rcond", &cs);
                        assert_bit_exact(&[rpv_r], &[rpv_f], "rpvgrw", &cs);
                        assert_bit_exact(a_r.get_data(), &a_f, "a", &cs);
                        assert_bit_exact(af_r.get_data(), &af_f, "af", &cs);
                        assert_bit_exact(b_r.get_data(), &b_f, "b", &cs);
                        assert_bit_exact(x_r.get_data(), &x_f, "x", &cs);
@SCCMP@
                        assert_eq!(ipiv_r.get_data(), &ipiv_f[..], "ipiv {cs}");
                        assert_bit_exact(berr_r.get_data(), &berr_f, "berr", &cs);
                        assert_bit_exact(ebn_r.get_data(), &ebn_f, "err_bnds_norm", &cs);
                        assert_bit_exact(ebc_r.get_data(), &ebc_f, "err_bnds_comp", &cs);
                        assert_bit_exact(params_r.get_data(), &params_f, "params", &cs);
                        ran += 1;
                    }
@CLOSE@
            }
        }
    }
    assert!(ran > 20, "{name}: vacuous");
}
'''

def work_decl(p):
    if p in 'sd':
        return '                        let (mut work_f, mut iw_f) = (vec![zt; 4 * n], vec![0i32; n]);\n                        let (mut work_r, mut iw_r) = (FortranArray::new(&vec![zt; 4 * n], &[4 * n]), FortranArray::new(&vec![0i32; n], &[n]));'
    return '                        let (mut work_f, mut rw_f) = (vec![zt; 2 * n], vec![zr; 3 * n]);\n                        let (mut work_r, mut rw_r) = (FortranArray::new(&vec![zt; 2 * n], &[2 * n]), FortranArray::new(&vec![zr; 3 * n], &[3 * n]));'

# scaled matrices: rows/cols spread over several decades so equilibration triggers
SCALE = '''                        if scaled {
                            let dr: Vec<f64> = (0..n).map(|i| 10f64.powi((i as i32 % 5) - 2)).collect();
                            let dc: Vec<f64> = (0..n).map(|i| 10f64.powi(2 - (i as i32 % 3))).collect();
                            for j in 0..n { for i in 0..n { let v = a0[@IDX@]; a0[@IDX@] = v.scale_real(<R as Elem>::from_f64(dr[i] * dc[j])); } }
                        }'''

LOOP_T = '''                for ti in 0..@NT@usize {
                    let (trans, tc) = [(Trans::NoTranspose, b'N'), (Trans::Transpose, b'T'), (Trans::ConjugateTranspose, b'C')][ti];
                    let tc = tc as i8;'''
LOOP_U = '''                for ui in 0..2usize {
                    let (uplo, uc) = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')][ui];
                    let uc = uc as i8;'''

def factor_ge(p):
    return '''                        let mut ipiv_f = vec![0i32; n];
                        let (mut r_f, mut c_f) = (vec![<R as Elem>::from_f64(1.0); n], vec![<R as Elem>::from_f64(1.0); n]);
                        let mut ec: i8 = b'N' as i8;
                        if fi == 2 {
                            let mut inf0 = 0i32;
                            unsafe { ffi_gen::@P@getrf_(&ni, &ni, af0.as_mut_ptr(), &ldai, ipiv_f.as_mut_ptr(), &mut inf0) };
                            if inf0 != 0 { continue; }
                        }
                        let (mut equed_r, mut ipiv_r) = (Equed::None, FortranArray::new(&ipiv_f, &[n]));
                        let (mut r_r, mut c_r) = (FortranArray::new(&r_f, &[n]), FortranArray::new(&c_f, &[n]));'''

FAM = {}
FAM['ge'] = dict(
  loops=LOOP_T, vseed='(ti * 100) as u64', close='                }', case='{trans:?}',
  build='''                        let mut a0: Vec<T> = (0..lda * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                        for i in 0..n { let d = a0[i + i * lda]; a0[i + i * lda] = d + <T as Elem>::from_f64(dom); }
''' + SCALE.replace('@IDX@', 'i + j * lda') + '''
                        let mut af0 = if fi == 2 { a0.clone() } else { vec![zt; lda * n] };
''' + factor_ge('@P@'),
  ainit='a0', afinit='af0', adim='lda, n', afdim='lda, n',
  fcall='''                        unsafe { ffi_gen::@P@gesvxx_(&fc, &tc, &ni, &nrhsi, a_f.as_mut_ptr(), &ldai, af_f.as_mut_ptr(), &ldai, ipiv_f.as_mut_ptr(), &mut ec, r_f.as_mut_ptr(), c_f.as_mut_ptr(), b_f.as_mut_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, &mut rcond_f, &mut rpv_f, berr_f.as_mut_ptr(), &nebi, ebn_f.as_mut_ptr(), ebc_f.as_mut_ptr(), &npi, params_f.as_mut_ptr(), work_f.as_mut_ptr(), @TF@, &mut info_f, 1, 1, 1) };''',
  rcall='''                        let (rcond_r, rpv_r, info_r) = q::@P@gesvxx(fact, trans, ni, nrhsi, &mut a_r, ldai, &mut af_r, ldai, &mut ipiv_r, &mut equed_r, &mut r_r, &mut c_r, &mut b_r, ldbi, &mut x_r, ldbi, &mut berr_r, nebi, &mut ebn_r, &mut ebc_r, npi, &mut params_r, &mut work_r, @TR@).unwrap();''',
  eqcmp='(equed_r as i32, [Equed::None, Equed::Row, Equed::Column, Equed::Both].iter().position(|e| (*e as i32) == (equed_r as i32)).map(|k| b"NRCB"[k] as i8).unwrap() as i32).1, ec as i32',
  sccmp='''                        assert_bit_exact(r_r.get_data(), &r_f, "r", &cs);
                        assert_bit_exact(c_r.get_data(), &c_f, "c", &cs);''',
)
# simpler equed comparison: map enum -> char
FAM['ge']['eqcmp'] = '[b\'N\', b\'R\', b\'C\', b\'B\'][match equed_r { Equed::None => 0, Equed::Row => 1, Equed::Column => 2, Equed::Both => 3 }] as i8, ec'
FAM['gb'] = dict(
  loops=LOOP_T, vseed='(ti * 100) as u64', close='                }', case='{trans:?} kl={kl} ku={ku}',
  build='''                        let (kl, ku) = [(1usize, 1usize), (2, 1), (0, 2)][pv % 3].min((n.max(1) - 1, n.max(1) - 1));
                        let (ldab, ldafb) = (kl + ku + 1, 2 * kl + ku + 1);
                        let (kli, kui, ldabi, ldafbi) = (kl as i32, ku as i32, ldab as i32, ldafb as i32);
                        let mut a0: Vec<T> = vec![zt; ldab * n];
                        for j in 0..n { for i in j.saturating_sub(ku)..=(j + kl).min(n - 1) {
                            let v = <T as Elem>::sample(&mut rng);
                            a0[ku + i - j + j * ldab] = if i == j { v + <T as Elem>::from_f64(dom) } else { v };
                        } }
                        if scaled {
                            let dr: Vec<f64> = (0..n).map(|i| 10f64.powi((i as i32 % 5) - 2)).collect();
                            let dc: Vec<f64> = (0..n).map(|i| 10f64.powi(2 - (i as i32 % 3))).collect();
                            for j in 0..n { for i in j.saturating_sub(ku)..=(j + kl).min(n - 1) { let k = ku + i - j + j * ldab; let v = a0[k]; a0[k] = v.scale_real(<R as Elem>::from_f64(dr[i] * dc[j])); } }
                        }
                        let mut af0 = vec![zt; ldafb * n];
                        if fi == 2 { for j in 0..n { for i in 0..ldab { af0[kl + i + j * ldafb] = a0[i + j * ldab]; } } }
''' + factor_ge('').replace('getrf_(&ni, &ni, af0.as_mut_ptr(), &ldai,', 'gbtrf_(&ni, &ni, &kli, &kui, af0.as_mut_ptr(), &ldafbi,'),
  ainit='a0', afinit='af0', adim='ldab, n', afdim='ldafb, n',
  fcall='''                        unsafe { ffi_gen::@P@gbsvxx_(&fc, &tc, &ni, &kli, &kui, &nrhsi, a_f.as_mut_ptr(), &ldabi, af_f.as_mut_ptr(), &ldafbi, ipiv_f.as_mut_ptr(), &mut ec, r_f.as_mut_ptr(), c_f.as_mut_ptr(), b_f.as_mut_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, &mut rcond_f, &mut rpv_f, berr_f.as_mut_ptr(), &nebi, ebn_f.as_mut_ptr(), ebc_f.as_mut_ptr(), &npi, params_f.as_mut_ptr(), work_f.as_mut_ptr(), @TF@, &mut info_f, 1, 1, 1) };''',
  rcall='''                        let (rcond_r, rpv_r, info_r) = q::@P@gbsvxx(fact, trans, ni, kli, kui, nrhsi, &mut a_r, ldabi, &mut af_r, ldafbi, &mut ipiv_r, &mut equed_r, &mut r_r, &mut c_r, &mut b_r, ldbi, &mut x_r, ldbi, &mut berr_r, nebi, &mut ebn_r, &mut ebc_r, npi, &mut params_r, &mut work_r, @TR@).unwrap();''',
  eqcmp=FAM['ge']['eqcmp'], sccmp=FAM['ge']['sccmp'],
)

def sym_family(f, factor, solve_ok=True):
    herm = f == 'he'
    expr = {'po': '{ let mut s_ = zt; for k in 0..n { s_ = s_ + m0[k + i * n].conj() * m0[k + j * n]; } s_ }',
            'sy': '(m0[i + j * n] + m0[j + i * n]).scale_real(<R as Elem>::from_f64(0.5))',
            'he': '{ let v_ = (m0[i + j * n] + m0[j + i * n].conj()).scale_real(<R as Elem>::from_f64(0.5)); if i == j { Complex::new(v_.re, zr) } else { v_ } }'}[f]
    pivot = f != 'po'
    build = '''                        let m0: Vec<T> = (0..n * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                        let mut a0: Vec<T> = vec![zt; lda * n];
                        for j in 0..n { for i in 0..n { a0[i + j * lda] = @EXPR@; } }
                        for i in 0..n { let d = a0[i + i * lda]; a0[i + i * lda] = d + <T as Elem>::from_f64(dom); }
                        if scaled {
                            let ds: Vec<f64> = (0..n).map(|i| 10f64.powi((i as i32 % 5) - 2)).collect();
                            for j in 0..n { for i in 0..n { let v = a0[i + j * lda]; a0[i + j * lda] = v.scale_real(<R as Elem>::from_f64(ds[i] * ds[j])); } }
                        }
                        let mut af0 = if fi == 2 { a0.clone() } else { vec![zt; lda * n] };
                        let mut ipiv_f = vec![0i32; n];
                        let mut s_f = vec![<R as Elem>::from_f64(1.0); n];
                        let mut ec: i8 = b'N' as i8;
                        if fi == 2 {
                            let mut inf0 = 0i32;
                            @FACTOR@
                            if inf0 != 0 { continue; }
                        }
                        let (mut equed_r, mut ipiv_r) = (false, FortranArray::new(&ipiv_f, &[n]));
                        let mut s_r = FortranArray::new(&s_f, &[n]);
'''.replace('@EXPR@', expr)
    if f == 'po':
        fac = 'unsafe { ffi_gen::@P@potrf_(&uc, &ni, af0.as_mut_ptr(), &ldai, &mut inf0, 1) };'
    else:
        fac = ('let lw = (64 * n).max(1); let (mut wk, lwi) = (vec![zt; lw], lw as i32);\n'
               '                            unsafe { ffi_gen::@P@' + f + 'trf_(&uc, &ni, af0.as_mut_ptr(), &ldai, ipiv_f.as_mut_ptr(), wk.as_mut_ptr(), &lwi, &mut inf0, 1) };')
    build = build.replace('@FACTOR@', fac)
    nm = f + 'svxx'
    if f == 'po':
        fcall = '''                        unsafe { ffi_gen::@P@posvxx_(&fc, &uc, &ni, &nrhsi, a_f.as_mut_ptr(), &ldai, af_f.as_mut_ptr(), &ldai, &mut ec, s_f.as_mut_ptr(), b_f.as_mut_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, &mut rcond_f, &mut rpv_f, berr_f.as_mut_ptr(), &nebi, ebn_f.as_mut_ptr(), ebc_f.as_mut_ptr(), &npi, params_f.as_mut_ptr(), work_f.as_mut_ptr(), @TF@, &mut info_f, 1, 1, 1) };'''
        rcall = '''                        let (rcond_r, rpv_r, info_r) = q::@P@posvxx(fact, uplo, ni, nrhsi, &mut a_r, ldai, &mut af_r, ldai, &mut equed_r, &mut s_r, &mut b_r, ldbi, &mut x_r, ldbi, &mut berr_r, nebi, &mut ebn_r, &mut ebc_r, npi, &mut params_r, &mut work_r, @TR@).unwrap();'''
    else:
        fcall = '''                        unsafe { ffi_gen::@P@@NM@_(&fc, &uc, &ni, &nrhsi, a_f.as_mut_ptr(), &ldai, af_f.as_mut_ptr(), &ldai, ipiv_f.as_mut_ptr(), &mut ec, s_f.as_mut_ptr(), b_f.as_mut_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, &mut rcond_f, &mut rpv_f, berr_f.as_mut_ptr(), &nebi, ebn_f.as_mut_ptr(), ebc_f.as_mut_ptr(), &npi, params_f.as_mut_ptr(), work_f.as_mut_ptr(), @TF@, &mut info_f, 1, 1, 1) };'''.replace('@NM@', nm)
        rcall = '''                        let (rcond_r, rpv_r, info_r) = q::@P@@NM@(fact, uplo, ni, nrhsi, &mut a_r, ldai, &mut af_r, ldai, &mut ipiv_r, &mut equed_r, &mut s_r, &mut b_r, ldbi, &mut x_r, ldbi, &mut berr_r, nebi, &mut ebn_r, &mut ebc_r, npi, &mut params_r, &mut work_r, @TR@).unwrap();'''.replace('@NM@', nm)
    return dict(loops=LOOP_U, vseed='(ui * 100) as u64', close='                }', case='{uplo:?}', build=build,
                ainit='a0', afinit='af0', adim='lda, n', afdim='lda, n', fcall=fcall, rcall=rcall,
                eqcmp='equed_r, ec == b\'Y\' as i8',
                sccmp='                        assert_bit_exact(s_r.get_data(), &s_f, "s", &cs);')
FAM['po'] = sym_family('po', None)
FAM['sy'] = sym_family('sy', None)
FAM['he'] = sym_family('he', None)

def inst(f, p):
    d = FAM[f]
    t, r = TY[p]
    s = HEAD
    for k, v in (('@LOOPS@', d['loops']), ('@CLOSE@', d['close']), ('@VSEED@', d['vseed']), ('@BUILD@', d['build']),
                 ('@WORKDECL@', work_decl(p)), ('@FCALL@', d['fcall']), ('@RCALL@', d['rcall']), ('@CASE@', d['case']),
                 ('@AINIT@', d['ainit']), ('@AFINIT@', d['afinit']), ('@ADIM@', d['adim']), ('@AFDIM@', d['afdim']),
                 ('@EQCMP@', d['eqcmp']), ('@SCCMP@', d['sccmp'])):
        s = s.replace(k, v)
    s = s.replace('@NT@', '3' if p in 'cz' else '2')
    s = s.replace('@TF@', 'iw_f.as_mut_ptr()' if p in 'sd' else 'rw_f.as_mut_ptr()').replace('@TR@', '&mut iw_r' if p in 'sd' else '&mut rw_r')
    return s.replace('@F@', f).replace('@P@', p).replace('@T@', t).replace('@R@', r)

out = ''
tests = '\n#[test]\nfn parity_svxx() {\n'
seed = 63000
for f in ('ge', 'gb', 'po', 'sy', 'he'):
    for p in ('sdcz' if f != 'he' else 'cz'):
        out += inst(f, p)
        seed += 100
        tests += f'    check_{f}svxx_{p}("{p}{f}svxx", {seed});\n'
tests += '}\n'
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out + tests)
print(len(out.split('\n')), 'lines')
