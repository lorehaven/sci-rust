S='/tmp/lapack-rs-translate/'
cfg={'s':'f32','d':'f64','c':'Complex<f32>','z':'Complex<f64>'}
decl=''
for p,T in cfg.items():
    for r in ['gbtf2','gbtrf']:
        decl+=f'        pub fn {p}{r}_(m: *const i32, n: *const i32, kl: *const i32, ku: *const i32, ab: *mut {T}, ldab: *const i32, ipiv: *mut i32, info: *mut i32);\n'
    decl+=f'        pub fn {p}gbtrs_(trans: *const c_char, n: *const i32, kl: *const i32, ku: *const i32, nrhs: *const i32, ab: *const {T}, ldab: *const i32, ipiv: *const i32, b: *mut {T}, ldb: *const i32, info: *mut i32, _l1: usize);\n'
    decl+=f'        pub fn {p}gbsv_(n: *const i32, kl: *const i32, ku: *const i32, nrhs: *const i32, ab: *mut {T}, ldab: *const i32, ipiv: *mut i32, b: *mut {T}, ldb: *const i32, info: *mut i32);\n'
open(S+'gb_decl.txt','w').write(decl)
tmpl=open(S+'gb_tmpl.rs').read()
out=''
for p,T in cfg.items():
    out+=tmpl.replace('@P@',p).replace('@T@',T)
open(S+'gb_test.rs','w').write(out)
