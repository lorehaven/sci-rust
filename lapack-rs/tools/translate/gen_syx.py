import re
S='/tmp/lapack-rs-translate/'
cfg={'s':('f32','f32',False),'d':('f64','f64',False),'c':('Complex<f32>','f32',True),'z':('Complex<f64>','f64',True)}
decl=''
for p,(T,R,cx) in cfg.items():
    decl+=f'        pub fn {p}syconv_(uplo: *const c_char, way: *const c_char, n: *const i32, a: *mut {T}, lda: *const i32, ipiv: *const i32, e: *mut {T}, info: *mut i32, _l1: usize, _l2: usize);\n'
    for nm in (['sy']+(['he'] if cx else [])):
        decl+=f'        pub fn {p}{nm}trs2_(uplo: *const c_char, n: *const i32, nrhs: *const i32, a: *mut {T}, lda: *const i32, ipiv: *const i32, b: *mut {T}, ldb: *const i32, work: *mut {T}, info: *mut i32, _l1: usize);\n'
        con = f'work: *mut {T}' if cx else f'work: *mut {R}, iwork: *mut i32'
        wk = f'work: *mut {T}, rwork: *mut {R}' if cx else f'work: *mut {R}, iwork: *mut i32'
        sw = f'work: *mut {T}, lwork: *const i32, rwork: *mut {R}' if cx else f'work: *mut {R}, lwork: *const i32, iwork: *mut i32'
        decl+=f'        pub fn {p}{nm if nm=="he" else "sy"}con_(uplo: *const c_char, n: *const i32, a: *const {T}, lda: *const i32, ipiv: *const i32, anorm: *const {R}, rcond: *mut {R}, {con}, info: *mut i32, _l1: usize);\n'
        rf = 'rfs'
        decl+=f'        pub fn {p}{"he" if nm=="he" else "sy"}rfs_(uplo: *const c_char, n: *const i32, nrhs: *const i32, a: *const {T}, lda: *const i32, af: *const {T}, ldaf: *const i32, ipiv: *const i32, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, ferr: *mut {R}, berr: *mut {R}, {wk}, info: *mut i32, _l1: usize);\n'
        decl+=f'        pub fn {p}{nm}sv_(uplo: *const c_char, n: *const i32, nrhs: *const i32, a: *mut {T}, lda: *const i32, ipiv: *mut i32, b: *mut {T}, ldb: *const i32, work: *mut {T}, lwork: *const i32, info: *mut i32, _l1: usize);\n'
        decl+=f'        pub fn {p}{nm}svx_(fact: *const c_char, uplo: *const c_char, n: *const i32, nrhs: *const i32, a: *const {T}, lda: *const i32, af: *mut {T}, ldaf: *const i32, ipiv: *mut i32, b: *const {T}, ldb: *const i32, x: *mut {T}, ldx: *const i32, rcond: *mut {R}, ferr: *mut {R}, berr: *mut {R}, {sw}, info: *mut i32, _l1: usize, _l2: usize);\n'
decl=decl.replace('hecon_','hecon_').replace('herfs_','herfs_')
open(S+'syx_decl.txt','w').write(decl)
