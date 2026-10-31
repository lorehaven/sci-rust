#!/usr/bin/env python3
"""Generic CALL/function adapters derived from the crate's Rust signatures and the callee's Fortran docs."""
import re, json, sys
sys.path.insert(0, '.')
from f2rs import *
from sigs import load as load_sigs

LAPACK = '/mnt/extdrive/projects/lorehaven/sci-rust/external/lapack/'
OPTS = '/mnt/extdrive/projects/lorehaven/sci-rust/lapack-rs/src/options.rs'

def parse_options():
    t = open(OPTS).read()
    maps = {}
    # explicit impl blocks:  impl Name { ... fn to_char(self) -> char { match self { Self::V => 'c', ... } } }
    for m in re.finditer(r'impl\s+(\w+)\s*\{(.*?)\n\}\n', t, re.S):
        name, body = m.group(1), m.group(2)
        if 'fn to_char' in body:
            arms = re.findall(r"Self::(\w+)\s*=>\s*'(.)'", body)
            if arms:
                maps.setdefault(name, {}).update({c.upper(): f"{name}::{v}" for v, c in arms})
    for m in re.finditer(r'option_enum!\(\s*(\w+),\s*"[^"]*",(.*?)\n\);', t, re.S):
        name, body = m.group(1), m.group(2)
        arms = re.findall(r"Self::(\w+)\s*=>\s*'(.)'", body)
        maps.setdefault(name, {}).update({c.upper(): f"{name}::{v}" for v, c in arms})
    # variants documented with their character:  /// ... (`'X'`).
    for m in re.finditer(r'pub enum (\w+) \{(.*?)\n\}', t, re.S):
        name, body = m.group(1), m.group(2)
        doc = ''
        for ln in body.split('\n'):
            ln = ln.strip()
            if ln.startswith('///'):
                doc += ' ' + ln
            elif re.match(r'^[A-Z]\w*[,(]', ln) or re.match(r'^[A-Z]\w*$', ln):
                v = re.match(r'^([A-Z]\w*)', ln).group(1)
                for ch in re.findall(r"`'(.)'`", doc)[:1]:
                    maps.setdefault(name, {}).setdefault(ch.upper(), f'{name}::{v}')
                doc = ''
    return maps

ENUMS = parse_options()
# aliases / hand fixes
ENUMS.setdefault('Norm', {}).update({'1': 'Norm::One', 'O': 'Norm::One', 'I': 'Norm::Inf', 'F': 'Norm::Frobenius', 'E': 'Norm::Frobenius', 'M': 'Norm::Max'})
ENUMS['Trans'] = {'N': 'Trans::NoTranspose', 'T': 'Trans::Transpose', 'C': 'Trans::ConjugateTranspose'}
ENUMS['Uplo'] = {'U': 'Uplo::Upper', 'L': 'Uplo::Lower'}
ENUMS['Side'] = {'L': 'Side::Left', 'R': 'Side::Right'}
ENUMS['Diag'] = {'N': 'Diag::NonUnit', 'U': 'Diag::Unit'}
ENUMS['Vect'] = {'Q': 'Vect::Q', 'P': 'Vect::P'}
ENUMS['Signs'] = {'O': 'Signs::Other', 'D': 'Signs::Default'}
ENUMS['GsvdVec'] = {'U': 'GsvdVec::Compute', 'V': 'GsvdVec::Compute', 'Q': 'GsvdVec::Compute', 'I': 'GsvdVec::Identity', 'N': 'GsvdVec::None'}
ENUMS['MatrixType'] = {'G': 'MatrixType::General', 'L': 'MatrixType::LowerTriangular', 'U': 'MatrixType::UpperTriangular', 'H': 'MatrixType::UpperHessenberg', 'B': 'MatrixType::SymmetricBandLower', 'Q': 'MatrixType::SymmetricBandUpper', 'Z': 'MatrixType::Band'}

def split_top(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch in '<(':
            depth += 1
        elif ch in '>)':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur.strip()); cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out

def parse_rust_sig(d):
    d = re.sub(r'<(?:Complex<)?(f32|f64)>? as Scalar>::Real', r'\1', d)
    m = re.match(r'pub (?:const )?fn (\w+)\s*\(', d)
    start = m.end()
    depth, k = 1, start
    while depth:
        if d[k] == '(':
            depth += 1
        elif d[k] == ')':
            depth -= 1
        k += 1
    inner = d[start:k - 1]
    rest = d[k:].strip()
    ret = rest[2:].strip() if rest.startswith('->') else ''
    params = []
    for p in split_top(inner):
        if ':' not in p:
            continue
        n, t = p.split(':', 1)
        params.append((n.strip(), t.strip()))
    return m.group(1), params, ret

def fortran_src(name):
    try:
        return open('/tmp/lapack-rs-translate/split/' + name.lower() + '.f').read(), 'SPLIT/'
    except FileNotFoundError:
        pass
    for d in ('SRC/', 'BLAS/SRC/', 'INSTALL/'):
        try:
            return open(LAPACK + d + name.lower() + '.f').read(), d
        except FileNotFoundError:
            pass
    for sub, tag in (('f90/', 'F90/'), ('split/', 'SPLIT/')):
        try:
            return open('/tmp/lapack-rs-translate/' + sub + name.lower() + '.f').read(), tag
        except FileNotFoundError:
            pass
    raise FileNotFoundError(name)

def parse_callee(name):
    try:
        text, _ = fortran_src(name)
    except FileNotFoundError:
        sg = load_sigs().get(name.lower())
        if sg is None:
            raise
        _, params, _ = parse_rust_sig(sg[1])
        return [p[0].upper() for p in params], {}
    m = re.search(r'^\s{6}(?:[A-Z*0-9 ]+\s+)?(?:SUBROUTINE|FUNCTION)\s+\w+\s*\(((?:.|\n     [$+])*?)\)', text, re.M | re.I)
    args = [a.strip().upper() for a in re.sub(r'\n     [$+]', '', m.group(1)).replace('\n', ' ').split(',') if a.strip()]
    docs = {}
    lines = text.split('\n')
    for li, ln in enumerate(lines):
        dm = re.match(r'^\*>\s+([A-Z][A-Z0-9_]*) is ', ln)
        if not dm or 'array' not in ln.lower() and 'array' not in (lines[li + 1].lower() if li + 1 < len(lines) else ''):
            continue
        chunk = ln + ' ' + (lines[li + 1] if li + 1 < len(lines) else '')
        k = chunk.lower().find('dimension')
        if k < 0:
            continue
        p = chunk.find('(', k)
        if p < 0:
            continue
        depth, e = 0, p
        for e in range(p, len(chunk)):
            if chunk[e] == '(':
                depth += 1
            elif chunk[e] == ')':
                depth -= 1
                if depth == 0:
                    break
        docs.setdefault(dm.group(1), chunk[p + 1:e].strip())
    # explicit declarations as a fallback:  A( LDA, * ), D( * )
    decl_lines = []
    for ln in lines:
        if re.match(r'^      (INTEGER|DOUBLE PRECISION|REAL|COMPLEX\*16|COMPLEX|LOGICAL|CHARACTER)\b', ln) or re.match(r'^     [$+]', ln):
            decl_lines.append(ln)
        elif re.match(r'^      [A-Z]', ln) and not re.match(r'^      (IMPLICIT|PARAMETER|EXTERNAL|INTRINSIC|SAVE|DATA|RECURSIVE|SUBROUTINE|FUNCTION|END)\b', ln):
            if decl_lines:
                break
    dtext = re.sub(r'\n?     [$+]', ' ', '\n'.join(decl_lines))
    for a in args:
        if a in docs:
            continue
        mm = re.search(r'\b' + re.escape(a) + r'\s*\(([^()]*)\)', dtext)
        if mm:
            docs[a] = mm.group(1).strip()
    return args, docs

# manual dimension overrides: (callee, array) -> list of dim expressions in callee arg names
DIMS = {
    **{(r, v): [e] for r in ('ROT', 'DROT', 'SROT') for v, e in (('X', '1+(N-1)*ABS(INCX)'), ('Y', '1+(N-1)*ABS(INCY)'))},
    ('GEMM', 'A'): ['LDA', 'MAX(K,M)'], ('GEMM', 'B'): ['LDB', 'MAX(K,N)'],
    ('TRSM', 'A'): ['LDA', 'MAX(M,N)'], ('TRMM', 'A'): ['LDA', 'MAX(M,N)'],
    ('SYRK', 'A'): ['LDA', 'MAX(N,K)'], ('HERK', 'A'): ['LDA', 'MAX(N,K)'],
    ('GEMV', 'A'): ['LDA', 'N'],
    **{(r, 'WORK'): ['MAX(M,N)'] for r in ('LARF', 'LARF1F', 'LARF1L', 'LARFX')},
    **{('GEDMD', a_): [f'LD{a_}', 'N'] for a_ in ('X', 'Y', 'Z', 'B', 'W', 'S')}, **{('GEDMD', a_): ['N'] for a_ in ('REIG', 'IMEIG', 'RES', 'EIGS')},
    ('GEDMD', 'WORK'): ['LWORK'], ('GEDMD', 'ZWORK'): ['LZWORK'], ('GEDMD', 'RWORK'): ['LRWORK'],
    ('GESVDQ', 'A'): ['LDA', 'N'], ('GESVDQ', 'S'): ['N'], ('GESVDQ', 'U'): ['LDU', 'N'], ('GESVDQ', 'V'): ['LDV', 'N'],
    **{(f_ + 'RFSX', 'PARAMS'): ['*'] for f_ in ('GE', 'GB', 'PO', 'SY', 'HE')},
    ('LAED4_BR', 'DELTA'): ['N'],
    ('GEMV', 'Y'): ['1+(MAX(M,N)-1)*ABS(INCY)'], ('GEMV', 'X'): ['1+(MAX(M,N)-1)*ABS(INCX)'],
}

# Fortran arguments the Rust routine does not take (unused for the options the caller passes)
DROP_CALLEE_ARGS = {'BDSDC': ('Q', 'IQ')}

class AutoCall:
    def __init__(self, tr, prec):
        self.tr, self.prec = tr, prec
        self.sigs = load_sigs()
        self.k = 0

    def dims_ast(self, text, mapping):
        try:
            e = parse_expr(text)
        except Exception as ex:
            raise ValueError(f'cannot parse dimension {text!r}') from ex
        def sub(x):
            if isinstance(x, tuple):
                if x[0] == 'var' and x[1] in mapping:
                    return ('paren', mapping[x[1]])
                if x[0] == 'var' and x[1] not in ('N',) and x[1] not in mapping:
                    raise KeyError('unresolved dimension name ' + x[1])
                if x[0] == 'ref' and x[1] in ('MAX', 'MIN', 'ABS'):
                    return ('ref', x[1], [sub(a) for a in x[2]])
                return tuple(sub(a) if isinstance(a, (tuple, list)) else a for a in x)
            if isinstance(x, list):
                return [sub(a) for a in x]
            return x
        return sub(e)

    def query(self, name, args):
        """Workspace query (LWORK = -1): returns a Rust block, or None if this is not a query."""
        tr = self.tr
        fargs, _ = parse_callee(name)
        lw_ = 'LWORK' if 'LWORK' in fargs else ('LRWORK' if 'LRWORK' in fargs else None)
        if lw_ is None:
            return None
        la = args[fargs.index(lw_)]
        if not (la[0] == 'un' and la[1] == '-' and la[2] == ('int', '1')):
            return None
        lname = name.lower()
        wk_ = 'WORK' if 'WORK' in fargs else 'RWORK'
        wa = args[fargs.index(wk_)]
        arr = tr_rn(wa[1])
        if wa[0] == 'var':
            off = '0'
        else:
            ix = [tr.idx(x) for x in wa[2]]
            off = f'({ix[0]} - 1)'
        amap = dict(zip(fargs, args))
        base = name[1:].upper()
        if base in ('ORMQR', 'UNMQR', 'ORMLQ', 'UNMLQ', 'ORMQL', 'UNMQL'):
            val = (f'orm_query("{name.upper()}", {self.enum_arg(amap["SIDE"], "Side")}, {self.enum_arg(amap["TRANS"], "Trans")}, '
                   f'{tr.idx(amap["M"])}, {tr.idx(amap["N"])}, {tr.idx(amap["K"])})')
        else:
            wname = lname + '_work_size'
            if wname not in self.sigs:
                raise KeyError(f'no work-size function for {lname}')
            d = self.sigs[wname][1]
            _, params, wret = parse_rust_sig(d)
            cargs = []
            for pn, pt in params:
                aa = amap[pn.upper()]
                if pt == 'i32':
                    cargs.append(tr.idx(aa))
                else:
                    cargs.append(self.enum_arg(aa, pt))
            val = f'{wname}({", ".join(cargs)})' + ('?' if wret.startswith('Result') else '')
        p = 'd' if self.prec in 'dz' else 's'
        info = ''
        if 'INFO' in fargs:
            info = f' {tr_rn(amap["INFO"][1])} = 0;'
        conv_ = f'{p}roundup_lwork(q_)' if wk_ == 'RWORK' else f'T::from_real({p}roundup_lwork(q_))'
        return f'{{ let q_ = {val}; {arr}.get_data_mut()[{off}] = {conv_};{info} }}'

    def build(self, name, args, as_func=False):
        """Return (pre_stmts, call_expr, post_stmts, info_assign) strings."""
        tr = self.tr
        lname = name.lower()
        if lname not in self.sigs:
            raise KeyError(f'no Rust signature for {lname}')
        ent = self.sigs[lname]
        mod, d = ent[0], ent[1]
        rets = ent[2] if len(ent) > 2 else []
        rname, rparams, rret = parse_rust_sig(d)
        fargs, docs = parse_callee(name)
        assert len(fargs) == len(args), (name, fargs, args)
        ret_args = [(f, a) for f, a in zip(fargs, args) if f in rets and f != 'INFO']
        info_ret = 'INFO' in rets
        # align
        info_f = None
        keep = []
        rp = list(rparams)
        names_r = [p[0] for p in rparams]
        drop_extra = DROP_CALLEE_ARGS.get(name[1:].upper(), ())
        for fa, aa in zip(fargs, args):
            if fa in drop_extra:
                continue
            if fa == 'INFO' and (fa in rets or not any(p[0] == 'info' for p in rparams)):
                info_f = aa
                continue
            if fa in rets:
                continue
            if fa in ('LWORK', 'LIWORK', 'LRWORK', 'LCWORK', 'LZWORK') and fa.lower() not in names_r:
                keep.append((fa, aa, None))
                continue
            keep.append((fa, aa, 'param'))
        params_f = [(fa, aa) for fa, aa, k in keep if k == 'param']
        extras = []
        self.ret_target = None
        scalar_ret = re.match(r'^(Result<)?(f32|f64|Complex<f32>|Complex<f64>)>?$', rret.strip()) is not None
        if scalar_ret and len(params_f) == len(rparams) + 1:
            rn_set = {p[0].upper() for p in rparams}
            cand = [(f, a_) for f, a_ in params_f if f not in rn_set]
            if len(cand) > 1 and any(f == 'RCOND' for f, _ in cand):
                cand = [(f, a_) for f, a_ in cand if f == 'RCOND']
            if len(cand) == 1:
                self.ret_target = cand[0][1]
                params_f = [x for x in params_f if x[0] != cand[0][0]]
        if len(params_f) > len(rparams) and rret.startswith('('):
            extras = params_f[len(rparams):]
            params_f = params_f[:len(rparams)]
        if len(params_f) != len(rparams):
            raise ValueError(f'{name}: {len(params_f)} fortran params vs {len(rparams)} rust params: {[p[0] for p in rparams]} / {[p[0] for p in params_f]}')
        amap = {fa: aa for fa, aa in zip(fargs, args)}
        # actual lwork-like expression for work windows
        wlen = {}
        for fa, aa, k in keep:
            if k is None:
                wlen[fa] = aa
        pre, post, callargs = [], [], []
        used_direct = {}
        ldfix = {}
        for (fa, aa), (rn_, rt) in zip(params_f, rparams):
            if rt.startswith('&') and 'FortranArray' in rt:
                mut = rt.startswith('&mut')
                et = re.search(r'FortranArray<(.*)>', rt).group(1)
                if aa[0] == 'var':
                    dtxt_ = docs.get(fa)
                    nd_ = len(split_top(dtxt_)) if dtxt_ else None
                    crank = getattr(tr, 'arrays', {}).get(aa[1], (None, None))[1]
                    prev = used_direct.get(aa[1])
                    free = prev is None or (not mut and not prev)
                    if crank is not None and nd_ is not None and crank == min(nd_, 2) and fa not in ('WORK', 'RWORK', 'IWORK') and free:
                        callargs.append(tr_rn(aa[1]))
                        used_direct[aa[1]] = bool(mut) or bool(prev)
                        if mut:
                            tr.mut_arrays.add(tr_rn(aa[1]))
                        continue
                # array window
                if aa[0] == 'var':
                    arr, off = tr_rn(aa[1]), '0'
                    idx_ast = None
                else:
                    assert aa[0] == 'ref', (name, fa, aa)
                    arr = tr_rn(aa[1])
                    idx_ast = aa[2]
                    off = None
                # dimension expressions
                self.k += 1
                w = f'w{self.k}_'
                dtext = docs.get(fa)
                dimexprs = None
                if (name[1:].upper(), fa) in DIMS:
                    dimexprs = DIMS[(name[1:].upper(), fa)]
                elif dtext is not None:
                    dimexprs = [x.strip() for x in re.split(r',(?![^(]*\))', dtext)]
                if dimexprs is not None and [x.strip().upper() for x in dimexprs] == ['N']:
                    inc_ = {'X': 'INCX', 'CX': 'INCX', 'DX': 'INCX', 'SX': 'INCX', 'ZX': 'INCX',
                            'Y': 'INCY', 'CY': 'INCY', 'DY': 'INCY', 'SY': 'INCY', 'ZY': 'INCY'}.get(fa)
                    if inc_ and inc_ in amap:
                        dimexprs = [f'1+(N-1)*ABS({inc_})']
                ld_actual = None
                lname_ = 'LD' + fa
                if lname_ in amap:
                    ld_actual = amap[lname_]
                elif dimexprs and len(dimexprs) >= 2 and re.fullmatch(r'[A-Z]\w*', dimexprs[0].strip()) and dimexprs[0].strip() in amap:
                    ld_actual = amap[dimexprs[0].strip()]
                elif dimexprs and len(dimexprs) >= 2 and re.fullmatch(r'\d+', dimexprs[0].strip()):
                    ld_actual = parse_expr(dimexprs[0].strip())    # e.g. NEAR( 2, * )
                # element offset (0-based flat) in the source array
                if idx_ast is not None:
                    ix = [tr.idx(x) for x in idx_ast]
                    if len(ix) == 1:
                        off = f'({ix[0]} - 1)'
                    else:
                        srcld = f'{arr}.get_shape()[0] as i32'
                        off = f'({ix[0]} - 1 + ({ix[1]} - 1) * ({srcld}))'
                self.k += 1
                w = f'w{self.k}_'
                if not mut:
                    # read-only operand: everything from the offset on
                    if ld_actual is not None and dimexprs is not None and len(dimexprs) >= 2:
                        ldx = tr.idx(ld_actual)
                        pre.append(f'let {w}ld = ({ldx}).max(1);')
                        pre.append(f'let {w} = mwin({arr}, {off}, {w}ld, (({arr}.len() as i32 - {off}).max(1) + {w}ld - 1) / {w}ld);')
                    else:
                        pre.append(f'let {w} = vwin({arr}, {off}, {arr}.len() as i32 - {off});')
                    callargs.append(f'&{w}')
                    continue
                if fa in ('WORK', 'RWORK', 'IWORK') and ('L' + fa) not in wlen and (name[1:].upper(), fa) not in DIMS:
                    dimexprs = ['*']
                if dimexprs is None and fa in ('WORK', 'RWORK', 'IWORK', 'LWORK'):
                    dimexprs = ['*']
                if dimexprs is None:
                    raise ValueError(f'{name}: no dims for output {fa}')
                dims = []
                for dx in dimexprs:
                    dx = dx.strip()
                    if dx == '*':
                        dims.append(None)
                        continue
                    try:
                        ast = self.dims_ast(dx, amap)
                        dims.append(tr.idx(ast))
                    except KeyError:
                        dims.append(None)
                if fa in ('WORK', 'RWORK', 'IWORK') and ('L' + fa) in wlen:
                    dims = [tr.idx(wlen['L' + fa])]
                if len(dims) >= 2 and ld_actual is None:
                    dims = [None]
                if dims == [None]:
                    dims = [f'({arr}.len() as i32 - {off})']
                if len(dims) == 1:
                    n = dims[0]
                    pre.append(f'let {w}n = ({n}).max(1);')
                    pre.append(f'let mut {w} = vwin({arr}, {off}, {w}n);')
                    pre.append(f'let {w}o = {w}.clone();')
                    callargs.append(f'&mut {w}')
                    tr.mut_arrays.add(arr)
                    post.append(f'vput_({arr}, {off}, {w}n, &{w}, &{w}o);')
                else:
                    c = dims[1]
                    if ld_actual is None:
                        raise ValueError(f'{name}: no ld for {fa}')
                    ldx = tr.idx(ld_actual)
                    c = f'(({arr}.len() as i32 - {off}).max(1) + ({ldx}).max(1) - 1) / ({ldx}).max(1)'
                    pre.append(f'let ({w}ld, {w}c) = (({ldx}).max(1), ({c}).max(1));')
                    pre.append(f'let mut {w} = mwin({arr}, {off}, {w}ld, {w}c);')
                    pre.append(f'let {w}o = {w}.clone();')
                    callargs.append(f'&mut {w}')
                    tr.mut_arrays.add(arr)
                    post.append(f'mput_({arr}, {off}, {w}ld, {w}c, &{w}, &{w}o);')
            elif rt in ('i32',):
                callargs.append(('INT', fa, aa))
            elif rt.startswith('&mut [') and aa[0] == 'var':
                callargs.append(f'&mut {tr_rn(aa[1])}')
            elif rt.startswith('&mut ') and rt[5:] in ('f32', 'f64', 'i32') or (rt.startswith('&mut Complex')):
                if aa[0] == 'var':
                    callargs.append(f'&mut {tr_rn(aa[1])}')
                else:
                    assert aa[0] == 'ref', (name, fa, aa)
                    self.k += 1
                    tv = f't{self.k}_'
                    lv, _ = tr.lvalue_text(aa) if hasattr(tr, 'lvalue_text') else (tr._ex(aa), None)
                    tr.mut_arrays.add(tr_rn(aa[1]))
                    pre.append(f'let mut {tv} = {tr._ex(aa)};')
                    post.append(f'{tr._ex(aa)} = {tv};')
                    callargs.append(f'&mut {tv}')
            elif rt in ('f32', 'f64') or rt.startswith('Complex'):
                callargs.append(tr.ex(aa, 'c' if rt.startswith('Complex') else 'r'))
            elif rt in ('bool',):
                if aa[0] == 'str':
                    callargs.append('true' if aa[1].strip("'").strip()[:1].upper() == 'Y' else 'false')
                else:
                    callargs.append(tr._ex(aa))
            else:
                # enum-typed
                base = rt
                if base.startswith('Option<'):
                    inner = base[7:-1]
                    callargs.append(self.enum_arg(aa, inner, opt=True))
                else:
                    callargs.append(self.enum_arg(aa, base))
        final = []
        for ca, (fa, aa) in zip(callargs, params_f):
            if isinstance(ca, tuple):
                _, fa_, aa_ = ca
                if fa_ in ldfix:
                    final.append(f'ldw({ldfix[fa_]})')
                else:
                    final.append(tr.idx(aa_))
            else:
                final.append(ca)
        self.extras = extras
        self.ret_args = ret_args
        self.info_ret = info_ret
        return pre, f'{rname}({", ".join(final)})', post, info_f, rret

    def enum_arg(self, a, ty, opt=False):
        tr = self.tr
        if ty == 'bool':
            if a[0] == 'str':
                return 'true' if a[1].strip("'").strip()[:1].upper() in ('Y', 'P') else 'false'
            return tr_rn(a[1])
        if ty == 'char':
            if a[0] == 'str':
                return "'" + a[1].strip("'").strip()[:1].upper() + "'"
            return tr_rn(a[1])
        if a[0] == 'str':
            ch = a[1].strip("'").strip()[:1].upper()
            table = ENUMS.get(ty)
            if table is None or ch not in table:
                if opt:
                    return 'None'
                raise KeyError(f'enum {ty} char {ch}')
            return f'Some({table[ch]})' if opt else table[ch]
        # variable holding the enum
        return tr_rn(a[1])

def tr_rn(name):
    return rn(name).lower()

def asg_info(tr, aa, val):
    """Assignment to an INFO-like actual argument (a scalar, or the first element of an array)."""
    nm = aa[1]
    if aa[0] == 'ref':
        tr.mut_arrays.add(tr_rn(nm))
        return f'{tr._ex(aa)} = {val};'
    if aa[0] == 'var' and nm in getattr(tr, 'arrays', {}):
        tr.mut_arrays.add(tr_rn(nm))
        return f'{tr_rn(nm)}[1_i32] = {val};'
    return f'{tr_rn(nm)} = {val};'

def make_adapters(tr_holder, prec):
    """dict-like: any CALL name resolves to an auto adapter (unless overridden)."""
    class D(dict):
        def __contains__(self, k):
            return True
        def __missing__(self, k):
            def f(tr, args, k=k):
                ac = AutoCall(tr, prec)
                qq = ac.query(k, args)
                if qq is not None:
                    return qq
                pre, call, post, info_f, rret = ac.build(k, args)
                body = '; '.join(pre) + '; ' if pre else ''
                if ac.ret_target is not None:
                    q_ = '?' if rret.startswith('Result') else ''
                    ex_ = tr._ex(ac.ret_target)
                    inf_ = ' ' + asg_info(tr, info_f, '0') if info_f else ''
                    if ac.ret_target[0] == 'ref':
                        tr.mut_arrays.add(tr_rn(ac.ret_target[1]))
                    return '{ ' + body + f'let r_ = {call}{q_}; {ex_} = r_;{inf_} ' + ' '.join(post) + ' }'
                if ac.ret_args or ac.info_ret:
                    outs = [aa for _, aa in ac.ret_args] + ([info_f] if (ac.info_ret and info_f) else [])
                    def lv_(aa):
                        # an output may be an array element, e.g. D( J ) or NEAR( 1, J )
                        if aa[0] == 'ref':
                            tr.mut_arrays.add(tr_rn(aa[1]))
                            return tr._ex(aa)
                        return tr_rn(aa[1])
                    asg = ' '.join(f'{lv_(aa)} = t_.{i};' for i, aa in enumerate(outs))
                    if len(outs) == 1:
                        asg = f'{lv_(outs[0])} = t_;'
                    return '{ ' + body + f'let t_ = {call}?; {asg} ' + ' '.join(post) + ' }'
                if ac.extras:
                    asg = ' '.join(f'{tr_rn(aa[1])} = t_.{i};' for i, (_, aa) in enumerate(ac.extras))
                    return '{ ' + body + f'let t_ = {call}; {asg} ' + ' '.join(post) + ' }'
                if rret.strip() == 'i32' and info_f:
                    # a plain `-> i32` is the reference's INFO
                    stmt = f'let r_ = {call}; ' + asg_info(tr, info_f, 'r_') + ' '
                elif rret.startswith('Result<i32>'):
                    stmt = f'let r_ = {call}?; ' + (asg_info(tr, info_f, 'r_') + ' ' if info_f else '')
                elif rret.startswith('Result'):
                    stmt = f'{call}?; ' + (asg_info(tr, info_f, '0') + ' ' if info_f else '')
                else:
                    stmt = f'{call}; ' + (asg_info(tr, info_f, '0') + ' ' if info_f else '')
                return '{ ' + body + stmt + ' '.join(post) + ' }'
            return f
    return D()


FUNC_TYPES = {'i': 'i', 'd': 'r', 'r': 'r', 'c': 'c', 'l': 'l'}

def func_type(name):
    n = name.upper()
    if n == 'ILAENV':
        return 'i'
    if n.endswith('LAMC3'):
        return 'r'
    try:
        text, _ = fortran_src(n)
    except FileNotFoundError:
        sg = load_sigs().get(name.lower())
        if sg is None:
            return None
        _, _, ret = parse_rust_sig(sg[1])
        if ret in ('f32', 'f64'):
            return 'r'
        if ret == 'i32':
            return 'i'
        if ret.startswith('Complex'):
            return 'c'
        if ret == 'bool':
            return 'l'
        return None
    m = re.search(r'^\s{6}(INTEGER|DOUBLE PRECISION|REAL|COMPLEX\*16|COMPLEX|LOGICAL)\s+FUNCTION', text, re.M)
    if not m:
        return None
    return {'INTEGER': 'i', 'DOUBLE PRECISION': 'r', 'REAL': 'r', 'COMPLEX*16': 'c', 'COMPLEX': 'c', 'LOGICAL': 'l'}[m.group(1)]

def funcs_hook(prec):
    def f(tr, name, args):
        if name == 'ILAENV':
            ispec = tr.idx(args[0])
            nm = args[1][1].strip("'")
            opts = args[2][1].strip("'") if args[2][0] == 'str' else None
            rest = ', '.join(tr.idx(a) for a in args[3:])
            if opts is None and args[2][1] == 'JOBUJV':
                optx = '&format!("{}{}", jobu.to_char(), jobvt.to_char())'
            else:
                optx = f'"{opts}"' if opts is not None else f'&{tr_rn(args[2][1])}.to_char().to_string()'
            return f'ilaenv({ispec}, "{nm}", {optx}, {rest})'
        if func_type(name) is None:
            return None
        ac = AutoCall(tr, prec)
        pre, call, post, info_f, rret = ac.build(name, args)
        expr = call + ('?' if rret.startswith('Result') else '')
        return '{ ' + ' '.join(p + ';' if not p.endswith(';') else p for p in pre) + f' let r_ = {expr}; ' + ' '.join(post) + ' r_ }'
    return f
