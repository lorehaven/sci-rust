import re, sys, subprocess, json, os
sys.path.insert(0, '.')
from gen_fn import *
from autocall import make_adapters
from sigs import load as load_sigs

ALLOW = open('/tmp/lapack-rs-translate/ALLOW.txt').read().rstrip('\n')

def uses_for(code, self_mod=None):
    sigs = load_sigs()
    names = set(re.findall(r'\b([sdczi][a-z0-9_]+)\(', code))
    byMod = {}
    for n in sorted(names):
        if n in sigs and n != 'ilaenv':
            mod = sigs[n][0].replace('/', '::')
            if mod == self_mod:
                continue
            byMod.setdefault(mod, []).append(n)
    lines = []
    for mod, ns in sorted(byMod.items()):
        lines.append(f"use crate::{mod}::{{{', '.join(ns)}}};")
    return '\n'.join(lines)

HELPERS = '''
/// Fortran `MAX(a, b)`.
#[allow(dead_code)]
fn fmax<X: PartialOrd>(a: X, b: X) -> X {
    if b > a { b } else { a }
}

/// Fortran `MIN(a, b)`.
#[allow(dead_code)]
fn fmin<X: PartialOrd>(a: X, b: X) -> X {
    if b < a { b } else { a }
}

#[allow(dead_code)]
const fn imax(a: i32, b: i32) -> i32 {
    if b > a { b } else { a }
}

#[allow(dead_code)]
const fn imin(a: i32, b: i32) -> i32 {
    if b < a { b } else { a }
}

#[allow(dead_code)]
fn fsign<R: RealScalar>(a: R, b: R) -> R {
    a.abs().copysign(b)
}

/// Fortran `EXPONENT(x)`: `e` with `x = f * 2^e`, `0.5 <= |f| < 1` (0 for zero).
#[allow(dead_code)]
fn fexponent<R: RealScalar>(x: R) -> i32 {
    if x == R::zero() || !x.is_finite() {
        return 0;
    }
    let (m, e, _) = num::Float::integer_decode(x);
    i32::from(e) + (64 - m.leading_zeros() as i32)
}

/// Complex `SIN`, as glibc's `csin` evaluates it for finite arguments.
#[allow(dead_code)]
fn csin_<R: RealScalar>(z: Complex<R>) -> Complex<R> {
    Complex::new(z.im.cosh() * z.re.sin(), z.im.sinh() * z.re.cos())
}

/// Fortran `INT(x)` of a real.
#[allow(dead_code)]
fn toi<R: RealScalar>(x: R) -> i32 {
    num::ToPrimitive::to_i32(&x).unwrap_or(0)
}

#[allow(dead_code)]
fn neg<T: Scalar<Real = R> + Number, R: RealScalar>(x: T) -> T {
    x.scale_real(-R::one())
}
'''

def build(modname, title_line, doc_body, items, precs, extra_uses='', extra_helpers=''):
    """items: list of dicts(src='gelsy', kwargs={...}) ; source file name = prec + src + '.f'"""
    bodies = []
    for it in items:
        for p in it.get('precs', precs):
            rt = Routine(f'{p}{it["src"]}.f')
            for junk in it.get('junk', []):
                rt.vars.pop(junk, None)
            kw = dict(it.get('kwargs', {}))
            if 'drop' in kw:
                for d in kw['drop']:
                    pass
            ad = make_adapters(None, p)
            from adapters_std import make as _mk
            ad['XERBLA'] = _mk(p)['XERBLA']
            ad[p.upper() + 'LAEIN'] = _mk(p)[p.upper() + 'LAEIN']
            ad.update(it.get('adapters', lambda pr: {})(p))
            for v in ('LSAME', 'DLAMCH', 'SLAMCH', 'ILAENV'):
                rt.vars.pop(v, None)
            selfn = rt.name
            try:
                _srctext = open('/tmp/lapack-rs-translate/split/' + f'{p}{it["src"]}.f').read()
            except FileNotFoundError:
                _srctext = open(SRC + f'{p}{it["src"]}.f').read()
            if re.search(r'CALL\s+' + selfn + r'\s*\(', _srctext, re.I):
                ad1 = make_adapters(None, p)
                ad1.update(ad)
                ad1[selfn] = lambda tr, args: 'unreachable!();'
                first = translate(rt, p, ad1, **kw)
                m1 = re.search(r'^pub fn (\w+)\((.*)\) -> (.*) \{$', first, re.M)
                from sigs import EXTRA as _E
                _E[m1.group(1)] = (modname, f'pub fn {m1.group(1)}( ' + re.sub(r'(?<![&\w])mut (?=\w+:)', '', m1.group(2)).replace('Fa<', 'FortranArray<') + f' ) -> {m1.group(3)}', list(kw.get('returns', ())))
                rt = Routine(f'{p}{it["src"]}.f')
                for junk in it.get('junk', []):
                    rt.vars.pop(junk, None)
                for v in ('LSAME', 'DLAMCH', 'SLAMCH', 'ILAENV'):
                    rt.vars.pop(v, None)
            if it.get('query'):
                rtq = Routine(f'{p}{it["src"]}.f')
                for v in ('LSAME', 'DLAMCH', 'SLAMCH', 'ILAENV'):
                    rtq.vars.pop(v, None)
                kwq = dict(kw)
                kwq['query'] = True
                kwq.update(it.get('qkw', {}))
                qcode = translate(rtq, p, ad, **kwq)
                bodies.append(qcode)
                mq = re.search(r'^pub fn (\w+)\((.*)\) -> (.*) \{$', qcode, re.M)
                from sigs import EXTRA as _E2
                _E2[mq.group(1)] = (modname, f'pub fn {mq.group(1)}( ' + mq.group(2) + f' ) -> {mq.group(3)}', [])
            code_ = translate(rt, p, ad, **kw)
            bodies.append(code_)
            mm = re.search(r'^pub fn (\w+)\((.*)\) -> (.*) \{$', code_, re.M)
            from sigs import EXTRA
            params_ = re.sub(r'(?<![&\w])mut (?=\w+:)', '', mm.group(2)).replace('Fa<', 'FortranArray<')
            _rp = '/tmp/lapack-rs-translate/gen/rets.json'
            _d = json.load(open(_rp)) if os.path.exists(_rp) else {}
            _d[mm.group(1)] = list(kw.get('returns', ()))
            json.dump(_d, open(_rp, 'w'))
            EXTRA[mm.group(1)] = (modname, f'pub fn {mm.group(1)}( {params_} ) -> {mm.group(3)}', list(kw.get('returns', ())))
    code = '\n'.join(bodies)
    hdr = f'//! {title_line}\n//!\n//! # [Original] Online Documentation\n//! - [LAPACK Documentation](http://www.netlib.org/lapack/explore-html/)\n//!\n{doc_body}\n'
    uses = ("\nuse fortran_array::prelude::*;\nuse num::complex::Complex;\nuse num::{One, Zero};\n\n"
            "use crate::error::{LapackError, Result};\nuse crate::helpers::win::{mput_, mwin, orm_query, vput_, vwin};\n"
            "use crate::blas::lsame::lsame;\nuse crate::ilaenv::ilaenv;\nuse crate::lamch::MachineParam;\n"
            "use crate::options::*;\n"
            + uses_for(code, modname) + '\n' + extra_uses + '\ntype Fa<T> = FortranArray<T>;\n')
    allow = ALLOW.replace('#![allow(', '#![allow(\n    redundant_semicolons,\n    non_snake_case,\n    clippy::all,\n    clippy::pedantic,\n    clippy::nursery,\n    unused_imports,\n    dead_code,\n    clippy::wildcard_imports,\n    unreachable_code,', 1)
    open(f'/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/src/{modname}.rs', 'w').write(hdr + allow + '\n' + uses + HELPERS + extra_helpers + '\n' + code)
    print(modname, 'written', len(code.split('\n')), 'lines')
