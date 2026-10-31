import sys
sys.path.insert(0,'.')
import gen_fn, asm_generic
F90 = '/tmp/lapack-rs-translate/f90/'
gen_fn.SRC = F90
asm_generic.SRC = F90
from asm_generic import *
from autocall import tr_rn, asg_info

JOBS = ('JOBS', 'JOBZ', 'JOBR', 'JOBQ', 'JOBT', 'JOBF')
EA = {'TRANS': 'Trans', 'UPLO': 'Uplo', 'DIAG': 'Diag', 'SIDE': 'Side', **{k: 'char' for k in JOBS}}
LO = {k: ('char',) for k in JOBS}
doc = '''//! # Purpose
//! Computes the Dynamic Mode Decomposition (DMD) of a data matrix `F` whose columns are the snapshot sequence: the matrix is first compressed by a QR factorization, `gedmd` is applied to the resulting `min(m, n)`-by-`n - 1` snapshot pair, and the Ritz vectors are lifted back to the full space.
//!
//! # Arguments
//! `jobs`, `jobz`, `jobr`, `jobq`, `jobt`, `jobf` are the reference option characters (kept as `char`); `whtsvd` selects the SVD routine used by `gedmd`; `work`/`zwork`, `rwork` and `iwork` are workspaces whose lengths are the reference's `lwork` and friends (use the `*_work_size` functions for the minimal and optimal sizes).
//!
//! # Errors
//! The dimension arguments and the workspace lengths.
//!
//! # Returns
//! `Ok((k, info))`: the numerical rank used and the status code.
//!
//! The `*_work_size` functions return the reference's workspace-query results, laid out as for `gedmd`. For `whtsvd = 4` in the complex routines the optimal `lzwork` is based on the minimal `gejsv` workspace.
'''
def ch(a):
    return "'" + a[1].strip("'").strip()[0].upper() + "'" if a[0] == 'str' else tr_rn(a[1])

def adapters(p):
    cx = p in 'cz'
    def setel(tr, a, k, val):
        nm = tr_rn(a[1]); tr.mut_arrays.add(nm)
        return f'{nm}[{k}_i32] = {val};'
    def gedmdqry(tr, a):
        chars = ', '.join(ch(a[i]) for i in range(4))
        if not cx:
            ix = dict(ldx=8, ldy=10, ldz=17, ldb=20, ldw=22, lds=24)
        else:
            ix = dict(ldx=8, ldy=10, ldz=16, ldb=19, ldw=21, lds=23)
        args = (f"{chars}, {tr.idx(a[4])}, {tr.idx(a[5])}, {tr.idx(a[6])}, {tr.idx(a[ix['ldx']])}, {tr.idx(a[ix['ldy']])}, {tr.idx(a[11])}, {tr_rn(a[12][1])}, "
                f"{tr.idx(a[ix['ldz']])}, {tr.idx(a[ix['ldb']])}, {tr.idx(a[ix['ldw']])}, {tr.idx(a[ix['lds']])}")
        call = f'{p}gedmd_work_size({args})?'
        if not cx:
            body = f'let (i_, w1_, w2_) = {call}; ' + setel(tr, a[27], 1, 'i_') + setel(tr, a[25], 1, 'w1_') + setel(tr, a[25], 2, 'w2_')
            info = a[29]
        else:
            body = (f'let (i_, rw_, z1_, z2_) = {call}; ' + setel(tr, a[28], 1, 'i_') + setel(tr, a[26], 1, 'rw_') + setel(tr, a[26], 2, 'rw_')
                    + setel(tr, a[24], 1, 'z1_') + setel(tr, a[24], 2, 'z2_'))
            info = a[30]
        return '{ ' + body + ' ' + asg_info(tr, info, '0') + ' }'
    return {p.upper() + 'GEDMDQRY': gedmdqry}

dr = dict(drop=('LWORK','LIWORK'), returns=('K','INFO'), enum_args=EA, lsame_over=LO, prologue=['lwork = work.len() as i32;', 'liwork = iwork.len() as i32;'])
dc = dict(drop=('LZWORK','LWORK','LIWORK'), returns=('K','INFO'), enum_args=EA, lsame_over=LO, prologue=['lzwork = zwork.len() as i32;', 'lwork = work.len() as i32;', 'liwork = iwork.len() as i32;'])
qr = dict(qsize=2, qrets='(iwork[1_i32], work[1_i32], work[2_i32])', qret_ty='(i32, {T}, {T})', prologue=['liwork = -1;'])
qc = dict(qwork='zwork', qlw='lzwork', qsize=2, qrets='(iwork[1_i32], work[1_i32], zwork[1_i32], zwork[2_i32])', qret_ty='(i32, {R}, {T}, {T})', prologue=['lwork = -1;', 'liwork = -1;'])
build('gedmdq', 'Dynamic mode decomposition of a snapshot sequence with QR compression: `gedmdq`.', doc,
 [dict(src='gedmdq', precs='sd', kwargs=dr, adapters=adapters, query=True, qkw=qr),
  dict(src='gedmdq', precs='cz', kwargs=dc, adapters=adapters, query=True, qkw=qc)], 'sdcz')
