import sys
sys.path.insert(0,'.')
import gen_fn, asm_generic
F90 = '/tmp/lapack-rs-translate/f90/'
gen_fn.SRC = F90
asm_generic.SRC = F90
from asm_generic import *

from f2rs import rn
from autocall import ENUMS, asg_info, tr_rn

def chr_of(a):
    return a[1].strip("'").strip()[0].upper()

def gedmd_adapters(p):
    cx = p in 'cz'
    def setel(tr, a, k, val):
        nm = tr_rn(a[1]); tr.mut_arrays.add(nm)
        return f'{nm}[{k}_i32] = {val};'
    def gesvdqq(tr, a):
        chars = ', '.join("'" + chr_of(x) + "'" for x in a[:5])
        call = f'{p}gesvdq_work_size({chars}, {tr.idx(a[5])}, {tr.idx(a[6])}, {tr.idx(a[8])}, {tr.idx(a[11])}, {tr.idx(a[13])})?'
        iw, w, rw, info = a[15], a[17], a[19], a[21]
        body = f'let (i_, w1_, w2_, r1_) = {call}; ' + setel(tr, iw, 1, 'i_') + setel(tr, w, 1, 'w1_') + setel(tr, w, 2, 'w2_') + setel(tr, rw, 1, 'r1_')
        return '{ ' + body + ' ' + asg_info(tr, info, '0') + ' }'
    def jsv_enums(a):
        ja = ENUMS['JsvAccuracy'][chr_of(a[0])]; ju = ENUMS['JsvLeft'][chr_of(a[1])]; jv = ENUMS['JsvRight'][chr_of(a[2])]
        return ja, ju, jv
    def gejsvq(tr, a):
        ja, ju, jv = jsv_enums(a)
        tp = 'true' if chr_of(a[4]) == 'T' else 'false'
        call = f'{p}gejsv_work_size({ja}, {ju}, {jv}, {tp}, {tr.idx(a[6])}, {tr.idx(a[7])})'
        zw, rd, iw, info = a[15], a[17], a[19], a[20]
        body = (f'let (mw_, mr_, mi_) = {call}; ' + setel(tr, iw, 1, 'mi_ as i32') + setel(tr, zw, 1, 'T::from_real(fr(mw_ as i32))')
                + setel(tr, zw, 2, 'T::from_real(fr(mw_ as i32))') + setel(tr, rd, 1, 'fr(mr_ as i32)'))
        return '{ ' + body + ' ' + asg_info(tr, info, '0') + ' }'
    def gejsv(tr, a):
        ja, ju, jv = jsv_enums(a)
        jr = {'N': 'JsvRange::Keep', 'R': 'JsvRange::Kill'}[chr_of(a[3])]
        tp = 'true' if chr_of(a[4]) == 'T' else 'false'
        pt = 'true' if chr_of(a[5]) == 'P' else 'false'
        m_, n_ = tr.idx(a[6]), tr.idx(a[7])
        x, ldx, u, ldu, v, ldv = tr_rn(a[8][1]), tr.idx(a[9]), tr_rn(a[11][1]), tr.idx(a[12]), tr_rn(a[13][1]), tr.idx(a[14])
        for nm in (x, u, v):
            tr.mut_arrays.add(nm)
        sv = tr_rn(a[10][1])
        pre = [f'let sva_n = ({n_}) as i32; let mut sva_ = vwin({sv}, 0, sva_n); let sva_o = sva_.clone();']
        post = [f'vput_({sv}, 0, sva_n, &sva_, &sva_o);']
        tr.mut_arrays.add(sv)
        def rest(arr, nm_):
            nm = tr_rn(arr[1]); tr.mut_arrays.add(nm)
            off = '0' if arr[0] == 'var' else f'({tr.idx(arr[2][0])} - 1)'
            pre.append(f'let {nm_}_off = {off}; let {nm_}_n = {nm}.len() as i32 - {nm_}_off; let mut {nm_} = vwin({nm}, {nm_}_off, {nm_}_n); let {nm_}_o = {nm_}.clone();')
            post.append(f'vput_({nm}, {nm_}_off, {nm_}_n, &{nm_}, &{nm_}_o);')
        if cx:
            cw = tr_rn(a[15][1]); tr.mut_arrays.add(cw)
            rest(a[17], 'rw_'); iw = tr_rn(a[19][1]); info = a[20]
            wk = f'{cw}, &mut rw_'
            pre.insert(0, '')
        else:
            rest(a[15], 'wk_'); iw = tr_rn(a[17][1]); info = a[18]
            wk = '&mut wk_'
        tr.mut_arrays.add(iw)
        call = f'{p}gejsv({ja}, {ju}, {jv}, {jr}, {tp}, {pt}, {m_}, {n_}, {x}, {ldx}, &mut sva_, {u}, {ldu}, {v}, {ldv}, {wk}, {iw})?'
        return '{ ' + ' '.join(pre) + f' let r_ = {call}; ' + asg_info(tr, info, 'r_') + ' ' + ' '.join(post) + ' }'
    P = p.upper()
    return {P + 'GESVDQQ': gesvdqq, P + 'GEJSVQ': gejsvq, P + 'GEJSV': gejsv}
EA = {'TRANS': 'Trans', 'UPLO': 'Uplo', 'DIAG': 'Diag', 'SIDE': 'Side', 'JOBS': 'char', 'JOBZ': 'char', 'JOBR': 'char', 'JOBF': 'char'}
LO = {k: ('char',) for k in ('JOBS', 'JOBZ', 'JOBR', 'JOBF')}
doc = '''//! # Purpose
//! Computes the Dynamic Mode Decomposition (DMD) of a pair of snapshot matrices `X` and `Y` (`Y = A*X` in the least-squares sense): the SVD of `X` is truncated by a rank-selection rule, the Rayleigh quotient `S` is formed, and its eigenvalues and (optionally) the Ritz vectors, residuals and the reconstruction `B` are returned.
//!
//! # Arguments
//! `jobs`, `jobz`, `jobr`, `jobf` are the reference option characters (kept as `char`); `whtsvd` selects the SVD routine (1: `gesvd`, 2: `gesdd`, 3: `gesvdq`, 4: `gejsv`); `work`/`zwork`, `rwork` and `iwork` are workspaces whose lengths are the reference's `lwork` and friends (use the `*_work_size` functions for the minimal and optimal sizes).
//!
//! # Errors
//! The dimension arguments and the workspace lengths.
//!
//! # Returns
//! `Ok((k, info))`: the numerical rank used and the status code.
//!
//! The `*_work_size` functions return the reference's workspace-query results: `(iwork(1), work(1), work(2))` for the real routines (minimal `liwork`, minimal and optimal `lwork`) and `(iwork(1), rwork(1), zwork(1), zwork(2))` for the complex ones. For `whtsvd = 4` in the complex routines the optimal `lzwork` is the minimal `gejsv` workspace (the crate's `gejsv` has no optimal-size query).
'''
dr = dict(drop=('LWORK','LIWORK'), returns=('K','INFO'), enum_args=EA, lsame_over=LO, prologue=['lwork = work.len() as i32;', 'liwork = iwork.len() as i32;'])
dc = dict(drop=('LZWORK','LRWORK','LIWORK'), returns=('K','INFO'), enum_args=EA, lsame_over=LO, prologue=['lzwork = zwork.len() as i32;', 'lrwork = rwork.len() as i32;', 'liwork = iwork.len() as i32;'])
build('gedmd', 'Dynamic mode decomposition of snapshot pairs: `gedmd`.', doc,
 [dict(src='gedmd', precs='sd', kwargs=dr, adapters=gedmd_adapters, query=True, qkw=dict(qsize=2, qrets='(iwork[1_i32], work[1_i32], work[2_i32])', qret_ty='(i32, {T}, {T})', prologue=['liwork = -1;'])), dict(src='gedmd', precs='cz', kwargs=dc, adapters=gedmd_adapters, query=True, qkw=dict(qwork='zwork', qlw='lzwork', qsize=2, qrets='(iwork[1_i32], rwork[1_i32], zwork[1_i32], zwork[2_i32])', qret_ty='(i32, {R}, {T}, {T})', prologue=['liwork = -1;', 'lrwork = -1;']))], 'sdcz')
