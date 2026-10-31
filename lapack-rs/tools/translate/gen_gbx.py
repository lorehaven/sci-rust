import re
S='/tmp/lapack-rs-translate/'
cfg={'s':('f32','f32',False),'d':('f64','f64',False),'c':('Complex<f32>','f32',True),'z':('Complex<f64>','f64',True)}
decl=''
for p,(T,R,cx) in cfg.items():
    wk = f'work: *mut {T}, rwork: *mut {R}' if cx else f'work: *mut {R}, iwork: *mut i32'
    con = f'work: *mut {T}, rwork: *mut {R}' if cx else f'work: *mut {R}, iwork: *mut i32'
    decl+=f'''        pub fn {p}gbcon_(norm: *const c_char, n: *const i32, kl: *const i32, ku: *const i32, ab: *const {T}, ldab: *const i32, ipiv: *const i32, anorm: *const {R}, rcond: *mut {R}, {con}, info: *mut i32, _l1: usize);
        pub fn {p}gbrfs_(trans: *const c_char, n: *const i32, kl: *const i32, ku: *const i32, nrhs: *const i32, ab: *const {T}, ldab: *const i32, afb: *const {T}, ldafb: *const i32, ipiv: *const i32, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, ferr: *mut {R}, berr: *mut {R}, {wk}, info: *mut i32, _l1: usize);
        pub fn {p}gbsvx_(fact: *const c_char, trans: *const c_char, n: *const i32, kl: *const i32, ku: *const i32, nrhs: *const i32, ab: *mut {T}, ldab: *const i32, afb: *mut {T}, ldafb: *const i32, ipiv: *mut i32, equed: *mut c_char, r: *mut {R}, c: *mut {R}, b: *mut {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, rcond: *mut {R}, ferr: *mut {R}, berr: *mut {R}, {wk}, info: *mut i32, _l1: usize, _l2: usize, _l3: usize);
        pub fn {p}gbequ_(m: *const i32, n: *const i32, kl: *const i32, ku: *const i32, ab: *const {T}, ldab: *const i32, r: *mut {R}, c: *mut {R}, rowcnd: *mut {R}, colcnd: *mut {R}, amax: *mut {R}, info: *mut i32);
        pub fn {p}gbequb_(m: *const i32, n: *const i32, kl: *const i32, ku: *const i32, ab: *const {T}, ldab: *const i32, r: *mut {R}, c: *mut {R}, rowcnd: *mut {R}, colcnd: *mut {R}, amax: *mut {R}, info: *mut i32);
        pub fn {p}laqgb_(m: *const i32, n: *const i32, kl: *const i32, ku: *const i32, ab: *mut {T}, ldab: *const i32, r: *const {R}, c: *const {R}, rowcnd: *const {R}, colcnd: *const {R}, amax: *const {R}, equed: *mut c_char, _l1: usize);
        pub fn {p}lantb_(norm: *const c_char, uplo: *const c_char, diag: *const c_char, n: *const i32, k: *const i32, ab: *const {T}, ldab: *const i32, work: *mut {R}, _l1: usize, _l2: usize, _l3: usize) -> {R};
'''
open(S+'gbx_decl.txt','w').write(decl)
tmpl=open(S+'gbx_tmpl.rs').read()
out=''
for p,(T,R,cx) in cfg.items():
    t=tmpl
    def pick(t, tag, keep):
        pat=re.compile(r'//<%s>\n(.*?)//</%s>\n'%(tag,tag), re.S)
        return pat.sub(lambda m: m.group(1) if keep else '', t)
    t=pick(t,'CX',cx); t=pick(t,'RE',not cx)
    wlen='2 * n' if cx else '3 * n'
    wt = 'T' if cx else 'R'
    et = 'R' if cx else 'i32'
    einit = '0.5' if cx else '-3'
    conarg = '&mut FortranArray::new(&e0, &[e0.len()])'
    t=t.replace('@WLEN@',wlen).replace('@WT@',wt).replace('@ET@',et).replace('@EINIT@',einit).replace('@CONARG@','&mut e_r')
    out+=t.replace('@P@',p).replace('@T@',T).replace('@R@',R)
open(S+'gbx_test.rs','w').write(out)
