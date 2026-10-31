import re
S='/tmp/lapack-rs-translate/'
cfg={'s':('f32','f32','i32',False),'d':('f64','f64','i32',False),'c':('Complex<f32>','f32','f32',True),'z':('Complex<f64>','f64','f64',True)}
decl=''
for p,(T,R,E,cx) in cfg.items():
    ex_con = '' if cx else ', iwork: *mut i32'
    ex_wk = f', rwork: *mut {R}' if cx else ', iwork: *mut i32'
    decl+=f'''        pub fn {p}gtcon_(norm: *const c_char, n: *const i32, dl: *const {T}, d: *const {T}, du: *const {T}, du2: *const {T}, ipiv: *const i32, anorm: *const {R}, rcond: *mut {R}, work: *mut {T}{ex_con}, info: *mut i32, _l1: usize);
        pub fn {p}gtrfs_(trans: *const c_char, n: *const i32, nrhs: *const i32, dl: *const {T}, d: *const {T}, du: *const {T}, dlf: *const {T}, df: *const {T}, duf: *const {T}, du2: *const {T}, ipiv: *const i32, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, ferr: *mut {R}, berr: *mut {R}, work: *mut {T}{ex_wk}, info: *mut i32, _l1: usize);
        pub fn {p}gtsvx_(fact: *const c_char, trans: *const c_char, n: *const i32, nrhs: *const i32, dl: *const {T}, d: *const {T}, du: *const {T}, dlf: *mut {T}, df: *mut {T}, duf: *mut {T}, du2: *mut {T}, ipiv: *mut i32, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, rcond: *mut {R}, ferr: *mut {R}, berr: *mut {R}, work: *mut {T}{ex_wk}, info: *mut i32, _l1: usize, _l2: usize);
'''
open(S+'gtx_decl.txt','w').write(decl)

tmpl=open(S+'gtx_tmpl.rs').read()
out=''
for p,(T,R,E,cx) in cfg.items():
    t=tmpl
    wlen = '2 * n' if cx else '3 * n'
    ex_len='n'
    
    con_ex_f = '' if cx else ', ex_f.as_mut_ptr()'
    rep={'@P@':p,'@T@':T,'@R@':R,'@E@':E,'@WLEN@':wlen,'@CON_EX_R@':('' if cx else ', &mut ex_a'),'@CON_EX_F@':('' if cx else ', ex_f.as_mut_ptr()'),'@EINIT@':('0.5' if cx else '-3')}
    for k,v in rep.items(): t=t.replace(k,v)
    out+=t
open(S+'gtx_test.rs','w').write(out)
