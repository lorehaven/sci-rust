# Parity tests for the *rfsx drivers (and through them the la_*rfsx_extended routines).
TY = {'s': ('f32', 'f32'), 'd': ('f64', 'f64'), 'c': ('Complex<f32>', 'f32'), 'z': ('Complex<f64>', 'f64')}

HEAD = '''
fn check_@F@rfsx_@P@(name: &str, seed: u64) {
    use lapack_rs::rfsx as q;
    @USES@
    type T = @T@;
    type R = @R@;
    let (zt, zr) = (<T as Elem>::from_f64(0.0), <R as Elem>::from_f64(0.0));
    let mut ran = 0usize;
    for &(n, nrhs) in &[(1usize, 1usize), (3, 2), (8, 3)] {
        for ill in [false, true] {
@LOOPS@
                    for pv in 0..4usize {
                        let mut rng = Rng::new(seed + (n * 131 + nrhs * 17) as u64 + (ill as u64) * 7 + (pv as u64) * 1000 + @VSEED@);
                        let lda = n + 1;
                        let ldb = n + pv % 2;
                        let dom = if ill { 0.0 } else { n as f64 + 1.0 };
@BUILD@
                        let b0: Vec<T> = (0..ldb * nrhs).map(|_| <T as Elem>::sample(&mut rng)).collect();
                        let mut x0 = b0.clone();
@SOLVE@
                        let neb = if pv % 3 == 0 { 4usize } else { 3 };
                        let (npi, params0): (i32, Vec<R>) = match pv {
                            0 => (0, vec![zr; 3]),
                            1 => (3, vec![<R as Elem>::from_f64(-1.0); 3]),
                            2 => (3, vec![<R as Elem>::from_f64(1.0), <R as Elem>::from_f64(12.0), zr]),
                            _ => (3, vec![zr, <R as Elem>::from_f64(10.0), <R as Elem>::from_f64(1.0)]),
                        };
                        let (ni, nrhsi, ldai, ldbi, nebi) = (n as i32, nrhs as i32, lda as i32, ldb as i32, neb as i32);
@WORKDECL@
                        let (mut x_f, mut berr_f) = (x0.clone(), vec![zr; nrhs]);
                        let (mut ebn_f, mut ebc_f) = (vec![zr; nrhs * neb], vec![zr; nrhs * neb]);
                        let mut params_f = params0.clone();
                        let (mut rcond_f, mut info_f) = (zr, 0i32);
@FCALL@
                        let mut x_r = FortranArray::new(&x0, &[ldb, nrhs]);
                        let mut berr_r = FortranArray::new(&vec![zr; nrhs], &[nrhs]);
                        let mut ebn_r = FortranArray::new(&vec![zr; nrhs * neb], &[nrhs, neb]);
                        let mut ebc_r = FortranArray::new(&vec![zr; nrhs * neb], &[nrhs, neb]);
                        let mut params_r = FortranArray::new(&params0, &[3]);
@RCALL@
                        let cs = format!("{name} n={n} nrhs={nrhs} ill={ill} pv={pv} neb={neb} @CASE@");
                        assert_eq!(info_r, info_f, "info {cs}");
                        assert_bit_exact(&[rcond_r], &[rcond_f], "rcond", &cs);
                        assert_bit_exact(x_r.get_data(), &x_f, "x", &cs);
                        assert_bit_exact(berr_r.get_data(), &berr_f, "berr", &cs);
                        assert_bit_exact(ebn_r.get_data(), &ebn_f, "err_bnds_norm", &cs);
                        assert_bit_exact(ebc_r.get_data(), &ebc_f, "err_bnds_comp", &cs);
                        assert_bit_exact(params_r.get_data(), &params_f, "params", &cs);
                        ran += 1;
                    }
@CLOSE@
        }
    }
    assert!(ran > 20, "{name}: vacuous");
}
'''

def work_decl(p):
    if p in 'sd':
        return '                        let (mut work_f, mut iw_f) = (vec![zt; 4 * n], vec![0i32; n]);\n                        let (mut work_r, mut iw_r) = (FortranArray::new(&vec![zt; 4 * n], &[4 * n]), FortranArray::new(&vec![0i32; n], &[n]));'
    return '                        let (mut work_f, mut rw_f) = (vec![zt; 2 * n], vec![zr; 3 * n]);\n                        let (mut work_r, mut rw_r) = (FortranArray::new(&vec![zt; 2 * n], &[2 * n]), FortranArray::new(&vec![zr; 3 * n], &[3 * n]));'

def tail_f(p):
    return 'iw_f.as_mut_ptr()' if p in 'sd' else 'rw_f.as_mut_ptr()'
def tail_r(p):
    return '&mut iw_r' if p in 'sd' else '&mut rw_r'

# --- matrix builders (Rust source) ---
DIAG = '''                        for i in 0..n { let d = a0[i + i * lda]; a0[i + i * lda] = d + <T as Elem>::from_f64(dom); }'''

FAM = {}
FAM['ge'] = dict(
  uses='use lapack_rs::options::{Trans, Equed};',
  loops='''            for ti in 0..@NT@usize {
                let (trans, tc) = [(Trans::NoTranspose, b'N'), (Trans::Transpose, b'T'), (Trans::ConjugateTranspose, b'C')][ti];
                let tc = tc as i8;
                for ei in 0..4usize {
                    let (equed, ec) = [(Equed::None, b'N'), (Equed::Row, b'R'), (Equed::Column, b'C'), (Equed::Both, b'B')][ei];
                    let ec = ec as i8;''',
  vseed='(ti * 100 + ei * 10) as u64',
  close='                }\n            }',
  build='''                        let mut a0: Vec<T> = (0..lda * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
''' + DIAG + '''
                        let mut af = a0.clone();
                        let mut ipiv = vec![0i32; n];
                        let mut info0 = 0i32;
                        unsafe { ffi_gen::@P@getrf_(&ni0, &ni0, af.as_mut_ptr(), &ldai0, ipiv.as_mut_ptr(), &mut info0) };
                        if info0 != 0 { continue; }
                        let r: Vec<R> = (0..n).map(|_| <R as Elem>::from_f64(0.5 + rng.unit().abs())).collect();
                        let c: Vec<R> = (0..n).map(|_| <R as Elem>::from_f64(0.5 + rng.unit().abs())).collect();''',
  solve='''                        unsafe { ffi_gen::@P@getrs_(&tc, &ni0, &nrhs0, af.as_ptr(), &ldai0, ipiv.as_ptr(), x0.as_mut_ptr(), &ldbi0, &mut info0, 1) };''',
  fcall='''                        unsafe { ffi_gen::@P@gerfsx_(&tc, &ec, &ni, &nrhsi, a0.as_ptr(), &ldai, af.as_ptr(), &ldai, ipiv.as_ptr(), r.as_ptr(), c.as_ptr(), b0.as_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, &mut rcond_f, berr_f.as_mut_ptr(), &nebi, ebn_f.as_mut_ptr(), ebc_f.as_mut_ptr(), &npi, params_f.as_mut_ptr(), work_f.as_mut_ptr(), @TF@, &mut info_f, 1, 1) };''',
  rcall='''                        let (rcond_r, info_r) = q::@P@gerfsx(trans, equed, ni, nrhsi, &FortranArray::new(&a0, &[lda, n]), ldai, &FortranArray::new(&af, &[lda, n]), ldai, &FortranArray::new(&ipiv, &[n]), &FortranArray::new(&r, &[n]), &FortranArray::new(&c, &[n]), &FortranArray::new(&b0, &[ldb, nrhs]), ldbi, &mut x_r, ldbi, &mut berr_r, nebi, &mut ebn_r, &mut ebc_r, npi, &mut params_r, &mut work_r, @TR@).unwrap();''',
  case='{trans:?} {equed:?}',
)
FAM['gb'] = dict(
  uses='use lapack_rs::options::{Trans, Equed};',
  loops=FAM['ge']['loops'].replace('@NT@', '@NT@'),
  vseed='(ti * 100 + ei * 10) as u64',
  close='                }\n            }',
  build='''                        let (kl, ku) = [(1usize, 1usize), (2, 1), (0, 2)][pv % 3].min((n.max(1) - 1, n.max(1) - 1));
                        let (ldab, ldafb) = (kl + ku + 1, 2 * kl + ku + 1);
                        let mut ab0: Vec<T> = vec![zt; ldab * n];
                        for j in 0..n { for i in j.saturating_sub(ku)..=(j + kl).min(n - 1) {
                            ab0[ku + i - j + j * ldab] = <T as Elem>::sample(&mut rng);
                            if i == j { let d = ab0[ku + i - j + j * ldab]; ab0[ku + i - j + j * ldab] = d + <T as Elem>::from_f64(dom); }
                        } }
                        let mut afb = vec![zt; ldafb * n];
                        for j in 0..n { for i in 0..ldab { afb[kl + i + j * ldafb] = ab0[i + j * ldab]; } }
                        let mut ipiv = vec![0i32; n];
                        let (kli, kui, ldabi, ldafbi) = (kl as i32, ku as i32, ldab as i32, ldafb as i32);
                        let mut info0 = 0i32;
                        unsafe { ffi_gen::@P@gbtrf_(&ni0, &ni0, &kli, &kui, afb.as_mut_ptr(), &ldafbi, ipiv.as_mut_ptr(), &mut info0) };
                        if info0 != 0 { continue; }
                        let r: Vec<R> = (0..n).map(|_| <R as Elem>::from_f64(0.5 + rng.unit().abs())).collect();
                        let c: Vec<R> = (0..n).map(|_| <R as Elem>::from_f64(0.5 + rng.unit().abs())).collect();''',
  solve='''                        unsafe { ffi_gen::@P@gbtrs_(&tc, &ni0, &kli, &kui, &nrhs0, afb.as_ptr(), &ldafbi, ipiv.as_ptr(), x0.as_mut_ptr(), &ldbi0, &mut info0, 1) };''',
  fcall='''                        unsafe { ffi_gen::@P@gbrfsx_(&tc, &ec, &ni, &kli, &kui, &nrhsi, ab0.as_ptr(), &ldabi, afb.as_ptr(), &ldafbi, ipiv.as_ptr(), r.as_ptr(), c.as_ptr(), b0.as_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, &mut rcond_f, berr_f.as_mut_ptr(), &nebi, ebn_f.as_mut_ptr(), ebc_f.as_mut_ptr(), &npi, params_f.as_mut_ptr(), work_f.as_mut_ptr(), @TF@, &mut info_f, 1, 1) };''',
  rcall='''                        let (rcond_r, info_r) = q::@P@gbrfsx(trans, equed, ni, kli, kui, nrhsi, &FortranArray::new(&ab0, &[ldab, n]), ldabi, &FortranArray::new(&afb, &[ldafb, n]), ldafbi, &FortranArray::new(&ipiv, &[n]), &FortranArray::new(&r, &[n]), &FortranArray::new(&c, &[n]), &FortranArray::new(&b0, &[ldb, nrhs]), ldbi, &mut x_r, ldbi, &mut berr_r, nebi, &mut ebn_r, &mut ebc_r, npi, &mut params_r, &mut work_r, @TR@).unwrap();''',
  case='{trans:?} {equed:?} kl={kl} ku={ku}',
)
SYLOOPS = '''            for ui in 0..2usize {
                let (uplo, uc) = [(Uplo::Upper, b'U'), (Uplo::Lower, b'L')][ui];
                let uc = uc as i8;
                for ei in 0..2usize {
                    let (equed, ec) = [(false, b'N'), (true, b'Y')][ei];
                    let ec = ec as i8;'''
SYBUILD = '''                        let mut m0: Vec<T> = (0..n * n).map(|_| <T as Elem>::sample(&mut rng)).collect();
                        let mut a0: Vec<T> = vec![zt; lda * n];
                        for j in 0..n { for i in 0..n {
                            a0[i + j * lda] = @SYMEXPR@;
                        } }
''' + DIAG + '''
                        let s: Vec<R> = (0..n).map(|_| <R as Elem>::from_f64(0.5 + rng.unit().abs())).collect();
                        let mut af = a0.clone();'''
FAM['po'] = dict(
  uses='use lapack_rs::options::Uplo;\n    #[allow(unused_imports)]\n    use num::complex::ComplexFloat;',
  loops=SYLOOPS, vseed='(ui * 100 + ei * 10) as u64', close='                }\n            }',
  build=SYBUILD.replace('@SYMEXPR@', '{ let mut s_ = zt; for k in 0..n { s_ = s_ + m0[k + i * n].conj() * m0[k + j * n]; } s_ }') + '''
                        let mut info0 = 0i32;
                        unsafe { ffi_gen::@P@potrf_(&uc, &ni0, af.as_mut_ptr(), &ldai0, &mut info0, 1) };
                        if info0 != 0 { continue; }''',
  solve='''                        unsafe { ffi_gen::@P@potrs_(&uc, &ni0, &nrhs0, af.as_ptr(), &ldai0, x0.as_mut_ptr(), &ldbi0, &mut info0, 1) };''',
  fcall='''                        unsafe { ffi_gen::@P@porfsx_(&uc, &ec, &ni, &nrhsi, a0.as_ptr(), &ldai, af.as_ptr(), &ldai, s.as_ptr(), b0.as_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, &mut rcond_f, berr_f.as_mut_ptr(), &nebi, ebn_f.as_mut_ptr(), ebc_f.as_mut_ptr(), &npi, params_f.as_mut_ptr(), work_f.as_mut_ptr(), @TF@, &mut info_f, 1, 1) };''',
  rcall='''                        let (rcond_r, info_r) = q::@P@porfsx(uplo, equed, ni, nrhsi, &FortranArray::new(&a0, &[lda, n]), ldai, &FortranArray::new(&af, &[lda, n]), ldai, &FortranArray::new(&s, &[n]), &FortranArray::new(&b0, &[ldb, nrhs]), ldbi, &mut x_r, ldbi, &mut berr_r, nebi, &mut ebn_r, &mut ebc_r, npi, &mut params_r, &mut work_r, @TR@).unwrap();''',
  case='{uplo:?} {equed}',
)
def sy_like(fn, herm):
    expr = ('{ let v_ = (m0[i + j * n] + m0[j + i * n].conj()).scale_real(<R as Elem>::from_f64(0.5)); if i == j { Complex::new(v_.re, zr) } else { v_ } }'
            if herm else '(m0[i + j * n] + m0[j + i * n]).scale_real(<R as Elem>::from_f64(0.5))')
    return dict(
      uses='use lapack_rs::options::Uplo;\n    #[allow(unused_imports)]\n    use num::complex::ComplexFloat;',
      loops=SYLOOPS, vseed='(ui * 100 + ei * 10) as u64', close='                }\n            }',
      build=SYBUILD.replace('@SYMEXPR@', expr) + '''
                        let mut ipiv = vec![0i32; n];
                        let lw = (64 * n).max(1);
                        let (mut wk, lwi) = (vec![zt; lw], lw as i32);
                        let mut info0 = 0i32;
                        unsafe { ffi_gen::@P@@TRF@_(&uc, &ni0, af.as_mut_ptr(), &ldai0, ipiv.as_mut_ptr(), wk.as_mut_ptr(), &lwi, &mut info0, 1) };
                        if info0 != 0 { continue; }'''.replace('@TRF@', fn + 'trf'),
      solve='''                        unsafe { ffi_gen::@P@@TRS@_(&uc, &ni0, &nrhs0, af.as_ptr(), &ldai0, ipiv.as_ptr(), x0.as_mut_ptr(), &ldbi0, &mut info0, 1) };'''.replace('@TRS@', fn + 'trs'),
      fcall='''                        unsafe { ffi_gen::@P@@RF@_(&uc, &ec, &ni, &nrhsi, a0.as_ptr(), &ldai, af.as_ptr(), &ldai, ipiv.as_ptr(), s.as_ptr(), b0.as_ptr(), &ldbi, x_f.as_mut_ptr(), &ldbi, &mut rcond_f, berr_f.as_mut_ptr(), &nebi, ebn_f.as_mut_ptr(), ebc_f.as_mut_ptr(), &npi, params_f.as_mut_ptr(), work_f.as_mut_ptr(), @TF@, &mut info_f, 1, 1) };'''.replace('@RF@', fn + 'rfsx'),
      rcall='''                        let (rcond_r, info_r) = q::@P@@RF@(uplo, equed, ni, nrhsi, &FortranArray::new(&a0, &[lda, n]), ldai, &FortranArray::new(&af, &[lda, n]), ldai, &FortranArray::new(&ipiv, &[n]), &FortranArray::new(&s, &[n]), &FortranArray::new(&b0, &[ldb, nrhs]), ldbi, &mut x_r, ldbi, &mut berr_r, nebi, &mut ebn_r, &mut ebc_r, npi, &mut params_r, &mut work_r, @TR@).unwrap();'''.replace('@RF@', fn + 'rfsx'),
      case='{uplo:?} {equed}',
    )
FAM['sy'] = sy_like('sy', False)
FAM['he'] = sy_like('he', True)

PRE = '''                        let (ni0, nrhs0, ldai0, ldbi0) = (n as i32, nrhs as i32, lda as i32, ldb as i32);'''

def inst(f, p):
    d = FAM[f]
    t, r = TY[p]
    cx = p in 'cz'
    s = HEAD
    for k, v in (('@USES@', d['uses']), ('@LOOPS@', d['loops']), ('@CLOSE@', d['close']), ('@VSEED@', d['vseed']),
                 ('@BUILD@', PRE + '\n' + d['build']), ('@SOLVE@', d['solve']), ('@WORKDECL@', work_decl(p)),
                 ('@FCALL@', d['fcall']), ('@RCALL@', d['rcall']), ('@CASE@', d['case'])):
        s = s.replace(k, v)
    s = s.replace('@NT@', '3' if cx else '2').replace('@TF@', tail_f(p)).replace('@TR@', tail_r(p))
    return s.replace('@F@', f).replace('@P@', p).replace('@T@', t).replace('@R@', r)

out = ''
for f in ('ge', 'gb', 'po', 'sy', 'he'):
    for p in ('sdcz' if f != 'he' else 'cz'):
        out += inst(f, p)
tests = '\n#[test]\nfn parity_rfsx() {\n'
seed = 61000
for f in ('ge', 'gb', 'po', 'sy', 'he'):
    for p in ('sdcz' if f != 'he' else 'cz'):
        seed += 100
        tests += f'    check_{f}rfsx_{p}("{p}{f}rfsx", {seed});\n'
tests += '}\n'
open('/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/tests/fortran_parity.rs', 'a').write(out + tests)
print(len(out.split('\n')), 'lines')
