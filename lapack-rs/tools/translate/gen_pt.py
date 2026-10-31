S='/tmp/lapack-rs-translate/'
cfg={'s':('f32','f32',False),'d':('f64','f64',False),'c':('Complex<f32>','f32',True),'z':('Complex<f64>','f64',True)}
decl=''
for p,(T,R,cx) in cfg.items():
    up_p = 'uplo: *const c_char, ' if cx else ''
    up_l = ', _l1: usize' if cx else ''
    decl+=f'''        pub fn {p}pttrf_(n: *const i32, d: *mut {R}, e: *mut {T}, info: *mut i32);
        pub fn {p}pttrs_({up_p}n: *const i32, nrhs: *const i32, d: *const {R}, e: *const {T}, b: *mut {T}, ldb: *const i32, info: *mut i32{up_l});
        pub fn {p}ptsv_(n: *const i32, nrhs: *const i32, d: *mut {R}, e: *mut {T}, b: *mut {T}, ldb: *const i32, info: *mut i32);
        pub fn {p}ptcon_(n: *const i32, d: *const {R}, e: *const {T}, anorm: *const {R}, rcond: *mut {R}, work: *mut {R}, info: *mut i32);
'''
    if cx:
        decl+=f'''        pub fn {p}ptrfs_(uplo: *const c_char, n: *const i32, nrhs: *const i32, d: *const {R}, e: *const {T}, df: *const {R}, ef: *const {T}, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, ferr: *mut {R}, berr: *mut {R}, work: *mut {T}, rwork: *mut {R}, info: *mut i32, _l1: usize);
        pub fn {p}ptsvx_(fact: *const c_char, n: *const i32, nrhs: *const i32, d: *const {R}, e: *const {T}, df: *mut {R}, ef: *mut {T}, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, rcond: *mut {R}, ferr: *mut {R}, berr: *mut {R}, work: *mut {T}, rwork: *mut {R}, info: *mut i32, _l1: usize);
'''
    else:
        decl+=f'''        pub fn {p}ptrfs_(n: *const i32, nrhs: *const i32, d: *const {R}, e: *const {T}, df: *const {R}, ef: *const {T}, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, ferr: *mut {R}, berr: *mut {R}, work: *mut {R}, info: *mut i32);
        pub fn {p}ptsvx_(fact: *const c_char, n: *const i32, nrhs: *const i32, d: *const {R}, e: *const {T}, df: *mut {R}, ef: *mut {T}, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, rcond: *mut {R}, ferr: *mut {R}, berr: *mut {R}, work: *mut {R}, info: *mut i32, _l1: usize);
'''
open(S+'pt_decl.txt','w').write(decl)

tmpl=open(S+'pt_tmpl.rs').read()
out=''
for p,(T,R,cx) in cfg.items():
    t=tmpl
    # blocks guarded by markers
    import re
    def pick(t, tag, keep):
        pat=re.compile(r'//<%s>\n(.*?)//</%s>\n'%(tag,tag), re.S)
        return pat.sub(lambda m: m.group(1) if keep else '', t)
    t=pick(t,'CX',cx); t=pick(t,'RE',not cx)
    nm={'s':('lanst','slanst'),'d':('lanst','dlanst'),'c':('lanht','clanht'),'z':('lanht','zlanht')}[p]
    t=t.replace('@NORMMOD@',nm[0]).replace('@NORMFN@',nm[1])
    t=t.replace('@P@',p).replace('@T@',T).replace('@R@',R)
    out+=t
open(S+'pt_test.rs','w').write(out)
