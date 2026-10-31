#!/usr/bin/env python3
"""Generate RFP driver bodies from the reference Fortran."""
import sys, re
sys.path.insert(0, '.')
from f2rs import *

SRC = '/mnt/extdrive/projects/lorehaven/sci-rust/external/lapack/SRC/'

SIDE = {'L': 'Side::Left', 'R': 'Side::Right'}
UPLO = {'U': 'Uplo::Upper', 'L': 'Uplo::Lower'}
TRANS = {'N': 'Trans::NoTranspose', 'T': 'Trans::Transpose', 'C': 'Trans::ConjugateTranspose'}
DIAG = {'N': 'Diag::NonUnit', 'U': 'Diag::Unit'}

def body_text(fname, start_marker):
    t = open(SRC + fname).read()
    i = t.index(start_marker)
    i = t.rfind('\n', 0, i) + 1
    j = t.rindex('      RETURN')
    return t[i:j]

def enum(a, table, varname_ok=True):
    if a[0] == 'str':
        return table[a[1].strip("'").upper()]
    if a[0] == 'var':
        return rn(a[1])
    raise ValueError(a)

def mk(kind, arrays):
    """arrays: name -> (mode, ldvar) mode in flat0, flat1, m0, m1"""
    cx = kind == 'complex'
    def win_of(tr, a):
        if a[0] == 'var':
            name = a[1]
            return rn(name).lower(), '0'
        assert a[0] == 'ref', a
        name, args = a[1], a[2]
        mode, ld = arrays[name]
        ix = [tr.idx(x) for x in args]
        def lit(x):
            return x.strip('()') if x.strip('()').lstrip('-').isdigit() else None
        if mode == 'flat0':
            off = ix[0]
        elif mode == 'flat1':
            off = '0' if lit(ix[0]) == '1' else f"({ix[0]} - 1)"
        elif mode == 'm0':
            if len(ix) == 1:
                off = ix[0]
            elif lit(ix[1]) == '0':
                off = ix[0]
            elif lit(ix[0]) == '0':
                off = f"({ix[1]} * {ld})"
            else:
                off = f"({ix[0]} + {ix[1]} * {ld})"
        elif mode == 'm1':
            if len(ix) == 1:
                off = f"({ix[0]} - 1)"
            elif lit(ix[1]) == '1' and lit(ix[0]) == '1':
                off = '0'
            elif lit(ix[1]) == '1':
                off = f"({ix[0]} - 1)"
            elif lit(ix[0]) == '1':
                off = f"(({ix[1]} - 1) * {ld})"
            else:
                off = f"({ix[0]} - 1 + ({ix[1]} - 1) * {ld})"
        off = off.replace('(0 + ', '(')
        return rn(name).lower(), off
    def blas_alpha(tr, a, real_only=False):
        return tr.ex(a, 'r' if (real_only or not cx) else 'c')
    A = {}
    def potrf(tr, a):
        u = enum(a[0], UPLO); n = tr.idx(a[1]); arr, off = win_of(tr, a[2]); ld = tr.idx(a[3])
        info, _ = tr.lvalue(a[4][1]) if False else (rn(a[4][1]), None)
        return f"{info} = potrf_w(kit, {arr}, {u}, {n}, {off}, {ld});"
    def trtri(tr, a):
        u = enum(a[0], UPLO); d = enum(a[1], DIAG); n = tr.idx(a[2]); arr, off = win_of(tr, a[3]); ld = tr.idx(a[4])
        return f"{rn(a[5][1])} = trtri_w(kit, {arr}, {u}, {d}, {n}, {off}, {ld});"
    def lauum(tr, a):
        u = enum(a[0], UPLO); n = tr.idx(a[1]); arr, off = win_of(tr, a[2]); ld = tr.idx(a[3])
        return f"lauum_w(kit, {arr}, {u}, {n}, {off}, {ld}); {rn(a[4][1])} = 0;"
    def syrk(tr, a):
        u = enum(a[0], UPLO); tc = a[1][1].strip("'").upper()
        n, k = tr.idx(a[2]), tr.idx(a[3])
        alpha = tr.ex(a[4], 'r'); arrA, offA = win_of(tr, a[5]); lda = tr.idx(a[6])
        beta = tr.ex(a[7], 'r'); arrC, offC = win_of(tr, a[8]); ldc = tr.idx(a[9])
        nota = 'true' if tc == 'N' else 'false'
        ar, ac = (n, k) if tc == 'N' else (k, n)
        fn = 'herk' if cx else 'syrk'
        al = alpha if cx else alpha
        return (f"{{ let aw_ = win({arrA}, {offA}, {lda}, {ar}, {ac}); let mut cw_ = win({arrC}, {offC}, {ldc}, {n}, {n}); "
                f"{fn}({nota}, {'true' if enum(a[0], UPLO) == 'Uplo::Upper' else 'false'}, {n}, {k}, {alpha}, &aw_, ldw({ar}), {beta}, &mut cw_, ldw({n}))?; "
                f"wput({arrC}, {offC}, {ldc}, {n}, {n}, &cw_); }}")
    def trsm(fn):
        def f(tr, a):
            side = enum(a[0], SIDE); u = enum(a[1], UPLO); t = enum(a[2], TRANS); d = enum(a[3], DIAG)
            m, n = tr.idx(a[4]), tr.idx(a[5]); alpha = blas_alpha(tr, a[6])
            arrA, offA = win_of(tr, a[7]); lda = tr.idx(a[8]); arrB, offB = win_of(tr, a[9]); ldb = tr.idx(a[10])
            left = a[0][0] == 'str' and a[0][1].strip("'").upper() == 'L'
            na = m if left else n
            return (f"{{ let aw_ = win({arrA}, {offA}, {lda}, {na}, {na}); let mut bw_ = win({arrB}, {offB}, {ldb}, {m}, {n}); "
                    f"{fn}({side}, {u}, {t}, {d}, {m}, {n}, {alpha}, &aw_, ldw({na}), &mut bw_, ldw({m}))?; "
                    f"wput({arrB}, {offB}, {ldb}, {m}, {n}, &bw_); }}")
        return f
    def gemm(tr, a):
        ta = enum(a[0], TRANS); tb = enum(a[1], TRANS)
        tac = a[0][1].strip("'").upper(); tbc = a[1][1].strip("'").upper()
        m, n, k = tr.idx(a[2]), tr.idx(a[3]), tr.idx(a[4])
        alpha = blas_alpha(tr, a[5]); arrA, offA = win_of(tr, a[6]); lda = tr.idx(a[7])
        arrB, offB = win_of(tr, a[8]); ldb = tr.idx(a[9]); beta = blas_alpha(tr, a[10])
        arrC, offC = win_of(tr, a[11]); ldc = tr.idx(a[12])
        ar, ac = (m, k) if tac == 'N' else (k, m)
        br, bc = (k, n) if tbc == 'N' else (n, k)
        return (f"{{ let aw_ = win({arrA}, {offA}, {lda}, {ar}, {ac}); let bw_ = win({arrB}, {offB}, {ldb}, {br}, {bc}); "
                f"let mut cw_ = win({arrC}, {offC}, {ldc}, {m}, {n}); "
                f"gemm({ta}, {tb}, {m}, {n}, {k}, {alpha}, &aw_, ldw({ar}), &bw_, ldw({br}), {beta}, &mut cw_, ldw({m}))?; "
                f"wput({arrC}, {offC}, {ldc}, {m}, {n}, &cw_); }}")
    def tftri(tr, a):
        # CALL DTFTRI( TRANSR, UPLO, DIAG, N, A, INFO )
        u = enum(a[1], UPLO); d = enum(a[2], DIAG); n = tr.idx(a[3])
        arr, off = win_of(tr, a[4])
        sfx = '_cplx::<T, R>' if cx else '_real'
        lo = ('true' if a[1][1].strip("'").upper() == 'L' else 'false') if a[1][0] == 'str' else f"{rn(a[1][1])} == Uplo::Lower"
        return f"{rn(a[5][1])} = tftri{sfx}(kit, normaltransr, {lo}, {d}, {n}, {arr})?;"
    def tfsm(tr, a):
        # CALL DTFSM( TRANSR, SIDE, UPLO, TRANS, DIAG, M, N, ALPHA, A, B, LDB )
        side = enum(a[1], SIDE); u = enum(a[2], UPLO); t = enum(a[3], TRANS); d = enum(a[4], DIAG)
        m, n = tr.idx(a[5]), tr.idx(a[6]); alpha = blas_alpha(tr, a[7])
        arrA, _ = win_of(tr, a[8]); arrB, offB = win_of(tr, a[9]); ldb = tr.idx(a[10])
        sfx = '_cplx::<T, R>' if cx else '_real'
        def b(x, table_true, enumtxt):
            if x[0] == 'str':
                return 'true' if x[1].strip("'").upper() == table_true else 'false'
            return f"{enum(x, {})} == {enumtxt}" if False else f"{rn(x[1])} == {enumtxt}"
        sl = b(a[1], 'L', 'Side::Left'); lo = b(a[2], 'L', 'Uplo::Lower'); nt = b(a[3], 'N', 'Trans::NoTranspose')
        return f"tfsm{sfx}(kit, normaltransr, {sl}, {lo}, {nt}, {d}, {m}, {n}, {alpha}, {arrA}, {arrB}, {ldb})?;"
    pre = 'DZ'
    for nm in ('DPOTRF', 'ZPOTRF'): A[nm] = potrf
    for nm in ('DTRTRI', 'ZTRTRI'): A[nm] = trtri
    for nm in ('DLAUUM', 'ZLAUUM'): A[nm] = lauum
    for nm in ('DSYRK', 'ZHERK'): A[nm] = syrk
    for nm in ('DTRSM', 'ZTRSM'): A[nm] = trsm('trsm')
    for nm in ('DTRMM', 'ZTRMM'): A[nm] = trsm('trmm')
    for nm in ('DGEMM', 'ZGEMM'): A[nm] = gemm
    for nm in ('DTFTRI', 'ZTFTRI'): A[nm] = tftri
    for nm in ('DTFSM', 'ZTFSM'): A[nm] = tfsm
    return A

def gen(fname, start_marker, kind, ints, logicals, arrays, extra_params=None, reals=(), cplx=()):
    cx = kind == 'complex'
    params = {'ONE': ('one_r' if cx else 'one', 'r'), 'ZERO': ('zero_r' if cx else 'zero', 'r')}
    if cx:
        params['CONE'] = ('cone', 'c'); params['CZERO'] = ('czero', 'c')
    if extra_params:
        params.update(extra_params)
    tr = Translator(ints, list(reals), list(cplx), logicals, {}, params, mk(kind, arrays), kind)
    txt = body_text(fname, start_marker)
    out = tr.translate(txt)
    out = out.replace('return;', 'return Ok(info);')
    return out

if __name__ == '__main__':
    print(gen('dpftrf.f', 'IF( MOD( N, 2 ).EQ.0 ) THEN', 'real', ['N', 'K', 'N1', 'N2', 'INFO'], ['LOWER', 'NISODD', 'NORMALTRANSR'], {'A': ('flat0', None)}))
