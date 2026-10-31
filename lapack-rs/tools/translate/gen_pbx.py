import re
S='/tmp/lapack-rs-translate/'
cfg={'s':('f32','f32',False),'d':('f64','f64',False),'c':('Complex<f32>','f32',True),'z':('Complex<f64>','f64',True)}
decl=''
for p,(T,R,cx) in cfg.items():
    wk = f'work: *mut {T}, rwork: *mut {R}' if cx else f'work: *mut {R}, iwork: *mut i32'
    laq = 'laqhb' if cx else 'laqsb'
    decl+=f'''        pub fn {p}pbcon_(uplo: *const c_char, n: *const i32, kd: *const i32, ab: *const {T}, ldab: *const i32, anorm: *const {R}, rcond: *mut {R}, {wk}, info: *mut i32, _l1: usize);
        pub fn {p}pbequ_(uplo: *const c_char, n: *const i32, kd: *const i32, ab: *const {T}, ldab: *const i32, s: *mut {R}, scond: *mut {R}, amax: *mut {R}, info: *mut i32, _l1: usize);
        pub fn {p}{laq}_(uplo: *const c_char, n: *const i32, kd: *const i32, ab: *mut {T}, ldab: *const i32, s: *const {R}, scond: *const {R}, amax: *const {R}, equed: *mut c_char, _l1: usize, _l2: usize);
        pub fn {p}pbrfs_(uplo: *const c_char, n: *const i32, kd: *const i32, nrhs: *const i32, ab: *const {T}, ldab: *const i32, afb: *const {T}, ldafb: *const i32, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, ferr: *mut {R}, berr: *mut {R}, {wk}, info: *mut i32, _l1: usize);
        pub fn {p}pbsvx_(fact: *const c_char, uplo: *const c_char, n: *const i32, kd: *const i32, nrhs: *const i32, ab: *mut {T}, ldab: *const i32, afb: *mut {T}, ldafb: *const i32, equed: *mut c_char, s: *mut {R}, b: *mut {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, rcond: *mut {R}, ferr: *mut {R}, berr: *mut {R}, {wk}, info: *mut i32, _l1: usize, _l2: usize, _l3: usize);
'''
open(S+'pbx_decl.txt','w').write(decl)
tmpl=open(S+'pbx_tmpl.rs').read()
out=''
for p,(T,R,cx) in cfg.items():
    wlen='2 * n' if cx else '3 * n'
    wt='T' if cx else 'R'
    et='R' if cx else 'i32'
    einit='0.5' if cx else '-3'
    laq='laqhb' if cx else 'laqsb'
    t=tmpl.replace('@WLEN@',wlen).replace('@WT@',wt).replace('@ET@',et).replace('@EINIT@',einit).replace('@LAQ@',laq)
    lan='lanhb' if cx else 'lansb'
    t=t.replace('@LAN@',lan)
    out+=t.replace('@P@',p).replace('@T@',T).replace('@R@',R)
open(S+'pbx_test.rs','w').write(out)
