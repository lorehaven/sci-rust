#!/usr/bin/env python3
import sys
sys.path.insert(0, '.')
from gen_rfp import *

ALLOW = open('/tmp/lapack-rs-translate/ALLOW.txt').read().rstrip('\n')

def ind(txt, n=4):
    return '\n'.join((' ' * n + l if l.strip() else l) for l in txt.split('\n'))

def decl(names, init):
    return ', '.join(names), ', '.join([init] * len(names))

def routine(fn, kind, body, params, locals_, prefix=''):
    """Return a Rust fn text. locals_: list of (name, init)."""
    cx = kind == 'complex'
    gen_ = "<T: Scalar<Real = R> + Number, R: RealScalar + Number>" if cx else "<T: Scalar + Number>"
    cons = ("    let (zero_r, one_r) = (R::zero(), R::one());\n    let (czero, cone) = (T::zero(), T::one());\n" if cx
            else "    let (zero, one) = (T::zero(), T::one());\n")
    names = ', '.join('mut ' + n for n, _ in locals_)
    inits = ', '.join(i for _, i in locals_)
    if kind == 'real':
        body = body.replace('-(one)', 'neg(one)')
    return (f"#[allow(unused_variables, unused_assignments, unused_mut, unused_parens, clippy::fn_params_excessive_bools, clippy::assign_op_pattern)]\nfn {fn}{gen_}({params}) -> Result<i32> {{\n{cons}"
            f"    let ({names}) = ({inits});\n{prefix}{ind(body)}\n    Ok(info)\n}}\n")

out = []
for kind, pre, suf in (('real', 'd', 'real'), ('complex', 'z', 'cplx')):
    ZD = pre
    # pftrf
    b = gen(f'{pre}pftrf.f', 'IF( MOD( N, 2 ).EQ.0 ) THEN', kind, ['N', 'K', 'N1', 'N2', 'INFO'], ['LOWER', 'NISODD', 'NORMALTRANSR'], {'A': ('flat0', None)})
    out.append(routine(f'pftrf_{suf}', kind, b, 'kit: &Kit<T>, normaltransr: bool, lower: bool, n: i32, a: &mut [T]',
                       [('k', '0i32'), ('n1', '0i32'), ('n2', '0i32'), ('nisodd', 'false'), ('info', '0i32')], prefix="    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };\n"))
    # tftri
    b = gen(f'{pre}tftri.f', 'IF( MOD( N, 2 ).EQ.0 ) THEN', kind, ['N', 'K', 'N1', 'N2', 'INFO'], ['LOWER', 'NISODD', 'NORMALTRANSR'], {'A': ('flat0', None)})
    out.append(routine(f'tftri_{suf}', kind, b, 'kit: &Kit<T>, normaltransr: bool, lower: bool, diag: Diag, n: i32, a: &mut [T]',
                       [('k', '0i32'), ('n1', '0i32'), ('n2', '0i32'), ('nisodd', 'false'), ('info', '0i32')], prefix="    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };\n"))
    # pftri
    b = gen(f'{pre}pftri.f', f'CALL {ZD.upper()}TFTRI( TRANSR', kind, ['N', 'K', 'N1', 'N2', 'INFO'], ['LOWER', 'NISODD', 'NORMALTRANSR'], {'A': ('flat0', None)})
    out.append(routine(f'pftri_{suf}', kind, b, 'kit: &Kit<T>, normaltransr: bool, lower: bool, n: i32, a: &mut [T]',
                       [('k', '0i32'), ('n1', '0i32'), ('n2', '0i32'), ('nisodd', 'false'), ('info', '0i32')], prefix="    let uplo = if lower { Uplo::Lower } else { Uplo::Upper };\n"))
    # pftrs
    b = gen(f'{pre}pftrs.f', 'IF( LOWER ) THEN', kind, ['N', 'NRHS', 'LDB', 'INFO'], ['LOWER', 'NORMALTRANSR'], {'A': ('flat0', None), 'B': ('m1', 'ldb')})
    out.append(routine(f'pftrs_{suf}', kind, b, 'kit: &Kit<T>, normaltransr: bool, uplo: Uplo, n: i32, nrhs: i32, a: &[T], b: &mut [T], ldb: i32',
                       [('info', '0i32')], prefix="    let lower = uplo == Uplo::Lower;\n").replace("let (mut info) =", "let mut info ="))
    # tfsm
    cxk = kind == 'complex'
    b = gen(f'{pre}tfsm.f', 'IF( LSIDE ) THEN', kind, ['M', 'N', 'M1', 'M2', 'N1', 'N2', 'K', 'I', 'J', 'LDB', 'INFO'],
            ['LSIDE', 'LOWER', 'MISODD', 'NISODD', 'NORMALTRANSR', 'NOTRANS'], {'A': ('flat0', None), 'B': ('m0', 'ldb')},
            cplx=['ALPHA'] if cxk else (), reals=() if cxk else ['ALPHA'])
    out.append(routine(f'tfsm_{suf}', kind, b, 'kit: &Kit<T>, normaltransr: bool, lside: bool, lower: bool, notrans: bool, diag: Diag, m: i32, n: i32, alpha: T, a: &[T], b: &mut [T], ldb: i32',
                       [('m1', '0i32'), ('m2', '0i32'), ('n1', '0i32'), ('n2', '0i32'), ('k', '0i32'), ('i', '0i32'), ('j', '0i32'), ('misodd', 'false'), ('nisodd', 'false'), ('info', '0i32')]))
    # sfrk / hfrk
    srcn = 'dsfrk.f' if kind == 'real' else 'zhfrk.f'
    cxk = kind == 'complex'
    b = gen(srcn, 'IF( MOD( N, 2 ).EQ.0 ) THEN', kind, ['N', 'K', 'LDA', 'NROWA', 'J', 'NK', 'N1', 'N2', 'INFO'],
            ['LOWER', 'NORMALTRANSR', 'NISODD', 'NOTRANS'], {'A': ('m1', 'lda'), 'C': ('flat1', None)},
            reals=['ALPHA', 'BETA'], cplx=['CALPHA', 'CBETA'] if cxk else ())
    ab = 'R' if cxk else 'T'
    out.append(routine(f'sfrk_{suf}', kind, b, f'normaltransr: bool, lower: bool, notrans: bool, n: i32, k: i32, alpha: {ab}, a: &[T], lda: i32, beta: {ab}, c: &mut [T]',
                       [('nk', '0i32'), ('n1', '0i32'), ('n2', '0i32'), ('nisodd', 'false'), ('info', '0i32')],
                       prefix=("    let (calpha, cbeta) = (T::from_real(alpha), T::from_real(beta));\n" if cxk else '')))
open('/tmp/lapack-rs-translate/gen/rfp_bodies.rs', 'w').write('\n'.join(out))
print(len('\n'.join(out).split('\n')), 'lines')
