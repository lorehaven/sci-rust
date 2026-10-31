#!/usr/bin/env python3
import sys, re
sys.path.insert(0, '.')
from f2rs import *

SRC = '/mnt/extdrive/projects/lorehaven/sci-rust/external/lapack/SRC/'

def body_of(fname):
    t = open(SRC + fname).read()
    i = t.index('      INCA = LDAB*KA1')
    j = t.rindex('GO TO 490') + len('GO TO 490')
    return t[i:j]

def sec(tr, a):
    assert a[0] == 'ref' and a[1] in tr.arrays, a
    arr = rn(a[1])
    ix = [tr.idx(x) for x in a[2]]
    off = f"o2(&{arr}, {ix[0]}, {ix[1]})" if len(ix) == 2 else f"o1({ix[0]})"
    return arr, off

def mk_adapters():
    A = {}
    def lartv(tr, a):
        n, inx, iny, inc = tr.idx(a[0]), tr.idx(a[2]), tr.idx(a[4]), tr.idx(a[7])
        xa, xo = sec(tr, a[1]); ya, yo = sec(tr, a[3]); ca, co = sec(tr, a[5]); sa, so = sec(tr, a[6])
        assert xa == ya
        return (f"{{ let (ox, oy, oc, os) = ({xo}, {yo}, {co}, {so}); "
                f"lartv_w(kit, {n}, &mut {xa}, ox, {inx}, oy, {iny}, &{ca}, oc, &{sa}, os, {inc}); }}")
    def largv(tr, a):
        n, inx, iny, inc = tr.idx(a[0]), tr.idx(a[2]), tr.idx(a[4]), tr.idx(a[6])
        xa, xo = sec(tr, a[1]); ya, yo = sec(tr, a[3]); ca, co = sec(tr, a[5])
        if ya == ca:
            return (f"{{ let (ox, oy, oc) = ({xo}, {yo}, {co}); "
                    f"largv_w(kit, {n}, &mut {xa}, ox, {inx}, &mut {ya}, oy, {iny}, oc, {inc}); }}")
        return (f"{{ let (ox, oy, oc) = ({xo}, {yo}, {co}); "
                f"largv_w2(kit, {n}, &mut {xa}, ox, {inx}, &mut {ya}, oy, {iny}, &mut {ca}, oc, {inc}); }}")
    def lar2v(tr, a):
        n, inx, inc = tr.idx(a[0]), tr.idx(a[4]), tr.idx(a[7])
        xa, xo = sec(tr, a[1]); ya, yo = sec(tr, a[2]); za, zo = sec(tr, a[3]); ca, co = sec(tr, a[5]); sa, so = sec(tr, a[6])
        assert xa == ya == za
        return (f"{{ let (ox, oy, oz, oc, os) = ({xo}, {yo}, {zo}, {co}, {so}); "
                f"lar2v_w(kit, {n}, &mut {xa}, ox, oy, oz, {inx}, &{ca}, oc, &{sa}, os, {inc}); }}")
    def rot(tr, a):
        n, inx, iny = tr.idx(a[0]), tr.idx(a[2]), tr.idx(a[4])
        xa, xo = sec(tr, a[1]); ya, yo = sec(tr, a[3])
        assert xa == ya
        c, s = tr._ex(a[5]), tr._ex(a[6])
        return (f"{{ let (ox, oy) = ({xo}, {yo}); let (c_, s_) = ({c}, {s}); "
                f"rot_w(kit, {n}, &mut {xa}, ox, {inx}, oy, {iny}, c_, s_); }}")
    def scal(tr, a):
        n, inc = tr.idx(a[0]), tr.idx(a[3])
        xa, xo = sec(tr, a[2])
        al = tr._ex(a[1])
        return f"{{ let ox = {xo}; let al_ = {al}; scal_w({n}, al_, &mut {xa}, ox, {inc}); }}"
    def ger(conj):
        def f(tr, a):
            m, n, incx, incy, lda = tr.idx(a[0]), tr.idx(a[1]), tr.idx(a[4]), tr.idx(a[6]), tr.idx(a[8])
            xa, xo = sec(tr, a[3]); ya, yo = sec(tr, a[5]); aa, ao = sec(tr, a[7])
            assert xa == aa
            alpha = tr.ex(a[2], 'c' if tr.kind == 'complex' else 'r')
            return (f"{{ let (ox, oy, oa) = ({xo}, {yo}, {ao}); let al_ = {alpha}; "
                    f"ger_w({'true' if conj else 'false'}, {m}, {n}, al_, &mut {xa}, ox, {incx}, &{ya}, oy, {incy}, oa, {lda}); }}")
        return f
    def lartg(tr, a):
        f, g = tr._ex(a[0]), tr._ex(a[1])
        ct, cl = tr.lvalue_text(a[2]); st, sl = tr.lvalue_text(a[3]); rt, rl = tr.lvalue_text(a[4])
        return (f"{{ let (mut c_, mut s_, mut r_) = (zero, {'T::zero()' if tr.kind == 'complex' else 'zero'}, "
                f"{'T::zero()' if tr.kind == 'complex' else 'zero'}); let (f_, g_) = ({f}, {g}); "
                f"(kit.lartg)(f_, g_, &mut c_, &mut s_, &mut r_); {cl} = c_; {sl} = s_; {rl} = r_; }}")
    def lacgv(tr, a):
        n, inc = tr.idx(a[0]), tr.idx(a[2])
        xa, xo = sec(tr, a[1])
        return f"{{ let ox = {xo}; lacgv_w({n}, &mut {xa}, ox, {inc}); }}"
    def laset(tr, a):
        n, ldx = tr.idx(a[1]), None
        return (f"for jj_ in 1..={n} {{ for ii_ in 1..={n} {{ x[(ii_, jj_)] = if ii_ == jj_ {{ {'cone' if tr.kind == 'complex' else 'one'} }} else {{ {'czero' if tr.kind == 'complex' else 'zero'} }}; }} }}")
    for nm, fn in (('DLARTV', lartv), ('ZLARTV', lartv), ('DLARGV', largv), ('ZLARGV', largv), ('DLAR2V', lar2v), ('ZLAR2V', lar2v),
                   ('DROT', rot), ('ZROT', rot), ('DSCAL', scal), ('ZDSCAL', scal), ('DGER', ger(False)), ('ZGERU', ger(False)),
                   ('ZGERC', ger(True)), ('DLARTG', lartg), ('ZLARTG', lartg), ('ZLACGV', lacgv), ('DLASET', laset), ('ZLASET', laset)):
        A[nm] = fn
    return A

def lvalue_text(self, e):
    if e[0] == 'var':
        return self._ex(e), rn(e[1])
    s = self._ex(e)
    return s, s
Translator.lvalue_text = lvalue_text

def run(kind):
    if kind == 'real':
        src = body_of('dsbgst.f')
        tr = Translator(
            ints='I I0 I1 I2 INCA J J1 J1T J2 J2T K KA1 KB1 KBT L M NR NRT NX N KA KB LDAB LDBB LDX'.split(),
            reals='BII RA RA1 T'.split(), cplx=[], logicals='UPDATE UPPER WANTX'.split(),
            arrays={'AB': ('r', 2), 'BB': ('r', 2), 'X': ('r', 2), 'WORK': ('r', 1)},
            params={'ZERO': ('zero', 'r'), 'ONE': ('one', 'r')}, adapters=mk_adapters(), kind='real')
    else:
        src = body_of('zhbgst.f')
        tr = Translator(
            ints='I I0 I1 I2 INCA J J1 J1T J2 J2T K KA1 KB1 KBT L M NR NRT NX N KA KB LDAB LDBB LDX'.split(),
            reals='BII'.split(), cplx='RA RA1 T'.split(), logicals='UPDATE UPPER WANTX'.split(),
            arrays={'AB': ('c', 2), 'BB': ('c', 2), 'X': ('c', 2), 'WORK': ('c', 1), 'RWORK': ('r', 1)},
            params={'CZERO': ('czero', 'c'), 'CONE': ('cone', 'c'), 'ONE': ('one', 'r')}, adapters=mk_adapters(), kind='complex')
    return tr.translate(src)

if __name__ == '__main__':
    print(run(sys.argv[1]))
