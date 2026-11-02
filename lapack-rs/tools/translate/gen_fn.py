#!/usr/bin/env python3
"""Translate a whole Fortran 77 LAPACK routine (declarations + body) into a concrete-typed Rust fn."""
import re, sys
sys.path.insert(0, '.')
from f2rs import *

SRC = '/mnt/extdrive/projects/lorehaven/sci-rust/external/lapack/SRC/'

DECL = re.compile(r'^(IMPLICIT|INTEGER|REAL|DOUBLE\s+PRECISION|COMPLEX\*16|COMPLEX|LOGICAL|CHARACTER|PARAMETER|EXTERNAL|INTRINSIC|DIMENSION|SAVE)\b', re.I)
TYPEKW = [('DOUBLE PRECISION', 'r'), ('COMPLEX*16', 'c'), ('COMPLEX', 'c'), ('INTEGER', 'i'), ('REAL', 'r'), ('LOGICAL', 'l'), ('CHARACTER', 's')]

def split_top(s):
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur.strip()); cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur.strip())
    return out

class Routine:
    def __init__(self, fname):
        try:
            text = open('/tmp/lapack-rs-translate/split/' + fname).read()   # routines split out of multi-routine files
        except FileNotFoundError:
            text = open(SRC + fname).read()
        # TRANSFER(RWORK(1:2*N), (/(ZERO,ZERO)/), N) hands the callee a *copy* of the
        # real workspace reinterpreted as complex; model it as a fresh complex array
        _tr = re.compile(r'TRANSFER\s*\(\s*RWORK\(1:2\*N\)\s*,\s*\(/\s*\(ZERO,\s*ZERO\)\s*/\)\s*,\s*N\s*\)', re.I)
        _ytlc = bool(_tr.search(text))
        text = _tr.sub('YTLC', text)
        # CMPLX(a, b, KIND=DP): the kind selector carries no information here
        text = re.sub(r',\s*KIND\s*=\s*DP\b', '', text, flags=re.I)
        text = re.sub(r'^(\s*)END\s+(?:SUBROUTINE|FUNCTION)\b.*$', r'\1END', text, flags=re.I | re.M)
        text = re.sub(r'\bJOBU\s*//\s*JOBVT\b', 'JOBUJV', text, flags=re.I)   # ILAENV option string
        # "str" -> 'str' outside comment lines
        text = '\n'.join(l if re.match(r'^[*cC!]', l) else re.sub(r'"([^"\']*)"', r"'\1'", l) for l in text.split('\n'))
        # computed GO TO (l1, l2, ...) expr -> a chain of logical-IF GO TOs (falls through out of range)
        def _cgoto(m):
            labels = [x.strip() for x in m.group(2).split(',')]
            expr = m.group(3).strip()
            return '\n'.join(f'{m.group(1)}IF( ({expr}).EQ.{i + 1} ) GO TO {lb}' for i, lb in enumerate(labels))
        text = re.sub(r'^(      +)GO\s*TO\s*\(([^)]*)\)\s*(.+)$', _cgoto, text, flags=re.I | re.M)
        self.prefix = fname[0]
        self.single = set()
        ll = [(lab, re.sub(r',\s*KIND\s*=\s*DP\b', '', st, flags=re.I)) for lab, st in logical_lines(text)]
        hdr = ll[0][1]
        m = re.match(r'^(?:RECURSIVE\s+)?(?:(DOUBLE\s+PRECISION|REAL|INTEGER|COMPLEX\*16|COMPLEX)\s+)?(SUBROUTINE|FUNCTION)\s+(\w+)\s*\((.*)\)\s*$', hdr, re.I)
        assert m, hdr
        self.rettype = None
        if m.group(1):
            self.rettype = dict(TYPEKW)[re.sub(r'\s+', ' ', m.group(1).upper())]
        self.is_func = m.group(2).upper() == 'FUNCTION'
        self.name = m.group(3).upper()
        self.args = [a.strip().upper() for a in m.group(4).split(',') if a.strip()]
        self.vars = {}   # name -> (type, rank)
        self.vardims = {}
        self.params = {}
        self.stmtfuncs = set()
        i = 1
        data_stmts = []
        while i < len(ll):
            lab, st = ll[i]
            u = st.upper().strip()
            if DECL.match(u):
                self.decl(u)
                i += 1
                continue
            if u.startswith('DATA '):
                # DATA NAME /v1, v2, .../ -> NAME(k) = vk as leading executable statements
                dm = re.match(r'^DATA\s+(\w+)\s*/(.*)/\s*$', u)
                assert dm, u
                vals = [x.strip() for x in split_top(dm.group(2))]
                for k, v in enumerate(vals, 1):
                    cm = re.match(r'^\(\s*([^,]+),\s*([^)]+)\)$', v)
                    v = f'CMPLX({cm.group(1)},{cm.group(2)})' if cm else v
                    data_stmts.append((None, f'{dm.group(1)}( {k} ) = {v}'))
                i += 1
                continue
            # statement function:  NAME( DUMMY ) = expr
            mm = re.match(r'^([A-Z][A-Z0-9]*)\s*\(\s*([A-Z][A-Z0-9]*)\s*\)\s*=', u)
            if mm and mm.group(1) in self.vars and self.vars[mm.group(1)][1] == 0 and mm.group(1) not in self.args:
                self.stmtfuncs.add(mm.group(1))
                i += 1
                continue
            break
        if _ytlc:
            self.decl('COMPLEX*16 YTLC( N )' if self.prefix == 'z' else 'COMPLEX YTLC( N )')
        # a complex literal argument `(re, im)` in a CALL -> CMPLX(re, im)
        cl = re.compile(r'(?<![\w)])\(\s*([+-]?\d[\d.]*[EeDd][+-]?\d+)\s*,\s*([+-]?\d[\d.]*[EeDd][+-]?\d+)\s*\)')
        self.body_ll = data_stmts + [(lab, re.sub(r'^(\s*DO\s+\d+)\s*,', r'\1', cl.sub(r'CMPLX(\1,\2)', st) if re.match(r'^\s*CALL\b', st, re.I) else st, flags=re.I)) for lab, st in ll[i:]]
        from autocall import func_type
        for vn in list(self.vars):
            if vn not in self.args and vn != self.name and vn not in self.params and self.vars[vn][1] == 0:
                try:
                    if func_type(vn) is not None or vn in ('LSAME', 'ILAENV'):
                        del self.vars[vn]
                except Exception:
                    pass
        if self.is_func and self.name not in self.vars and self.rettype:
            self.vars[self.name] = (self.rettype, 0)

    def decl(self, u):
        if re.match(r'^(IMPLICIT|EXTERNAL|INTRINSIC|SAVE)', u):
            return
        if u.startswith('PARAMETER'):
            inner = u[u.index('(') + 1:u.rindex(')')]
            for item in split_top(inner):
                n, v = item.split('=', 1)
                self.params[n.strip()] = v.strip()
            return
        if '::' in u:
            # Fortran 90 declaration `TYPE, ATTRS :: names`
            attrs, _, names = u.partition('::')
            if re.search(r'\bEXTERNAL\b', attrs):
                return
            u = re.sub(r'\s+', ' ', attrs.split(',')[0].strip()) + ' ' + names.strip()
        u2 = re.sub(r'\s+', ' ', u)
        for kw, t in TYPEKW:
            if u2.startswith(kw):
                rest = u2[len(kw):].strip()
                break
        else:
            return
        single_kw = (kw == 'REAL' and self.prefix in 'dz') or (kw == 'COMPLEX' and self.prefix == 'z')
        rest = re.sub(r'^\*\s*\d+', '', rest).strip()
        if t == 's':
            rest = re.sub(r'^\(\s*(LEN\s*=\s*)?\w+\s*\)', '', rest).strip()
        for item in split_top(rest):
            mm = re.match(r'^([A-Z][A-Z0-9_]*)\s*(\((.*)\))?$', item.strip())
            if not mm:
                continue
            n = mm.group(1)
            rank = len(split_top(mm.group(3))) if mm.group(3) else 0
            self.vars[n] = (t, rank)
            if single_kw:
                self.single.add(n)
            if mm.group(3):
                self.vardims[n] = split_top(mm.group(3))

def rust_ty(t, R, T):
    return {'i': 'i32', 'r': R, 'c': T, 'l': 'bool'}[t]

def translate(rt, prec, adapters, out_arrays=(), out_scalars=(), enum_args=None, extra_locals=(), result_default='zero',
              params_extra=None, arg_types=None, drop=(), prologue=(), returns=(), query=False, qwork='work', qlw='lwork', lsame_over=None, qsize=1, qrets=None, qret_ty=None):
    """prec in 's','d','c','z'. Returns Rust source of the function."""
    R = 'f32' if prec in 'sc' else 'f64'
    T = f'Complex<{R}>' if prec in 'cz' else R
    enum_args = enum_args or {'TRANS': 'Trans', 'UPLO': 'Uplo', 'DIAG': 'Diag', 'SIDE': 'Side', 'TRANSR': 'Trans', 'NORM': 'Norm', 'VECT': 'BidiagVect', 'SIGNS': 'Signs', 'JOBU1': 'bool', 'JOBU2': 'bool', 'JOBV1T': 'bool', 'JOBV2T': 'bool', 'NORMIN': 'bool', 'TRANA': 'Trans', 'TRANB': 'Trans'}
    ints = [n for n, (t, r) in rt.vars.items() if t == 'i' and r == 0]
    reals = [n for n, (t, r) in rt.vars.items() if t == 'r' and r == 0]
    cplx = [n for n, (t, r) in rt.vars.items() if t == 'c' and r == 0]
    logs = [n for n, (t, r) in rt.vars.items() if t == 'l' and r == 0]
    arrays = {n: (t, r) for n, (t, r) in rt.vars.items() if r > 0}
    params = {'ONE': ('one', 'r'), 'ZERO': ('zero', 'r'), 'CONE': ('cone', 'c'), 'CZERO': ('czero', 'c')}
    for n, v in rt.params.items():
        vt = rt.vars.get(n, ('r', 0))[0]
        if n in params and vt != 'c':
            continue
        vs = v.strip()
        if vt == 'l':
            params[n] = ('true' if vs.upper() == '.TRUE.' else 'false', 'l')
        elif vt == 'i':
            params[n] = (vs, 'i')
        elif vt == 'r':
            _vs = vs.upper().replace('D', 'E')
            f = float(eval(_vs, {'__builtins__': {}})) if re.fullmatch(r'[0-9.E+\-*/() ]+', _vs) else float(_vs)
            params[n] = ('zero' if f == 0.0 else 'one' if f == 1.0 else f'lit({f!r})', 'r')
        elif vt == 'c':
            mm = re.match(r'^\(\s*([^,]+),\s*([^)]+)\)$', vs)
            re_, im_ = (float(x.upper().replace('D', 'E')) for x in mm.groups())
            params[n] = ('cone' if (re_, im_) == (1.0, 0.0) else 'czero' if (re_, im_) == (0.0, 0.0) else f'T::new(lit({re_!r}), lit({im_!r}))', 'c')
    if params_extra:
        params.update(params_extra)
    tr = Translator(ints, reals, cplx, logs, arrays, params, adapters, 'complex' if prec in 'cz' else 'real')
    from autocall import funcs_hook, func_type
    tr.lsame_over = lsame_over or {}
    tr.enum_args = enum_args
    tr.chars = {n for n, (t, r) in rt.vars.items() if t == 's' and n not in rt.args}
    tr.funcs = funcs_hook(prec)
    tr.func_types = func_type
    body = tr.translate_ll(rt.body_ll)
    out_arrays = set(out_arrays) | {a for a in rt.args if rn(a).lower() in tr.mut_arrays}
    # signature
    sig = []
    pro = []
    epi = []
    qdummies = []
    for a in rt.args:
        t, r = rt.vars[a]
        nm = rn(a)
        if a in drop:
            continue
        if a in returns:
            continue
        if query and r > 0:
            elt = rust_ty(t, R, T)
            zi = {'i': '0', 'r': 'zero', 'c': 'czero', 'l': 'false'}[t]
            qdummies.append(f"let mut {nm}_s: Fa<{elt}> = FortranArray::new(&vec![{zi}; {qsize if r == 1 else 1}], &{('[' + str(qsize) + ']') if r == 1 else '[1, 1]'});")
            qdummies.append(f"let {nm} = &mut {nm}_s;")
            continue
        if r > 0 and t == 'l':
            sig.append(f"{nm}: &{'mut ' if a in out_arrays else ''}[bool]")
            continue
        if r > 0:
            mut = a in out_arrays
            elt = rust_ty(t, R, T)
            if a in rt.single:
                elt = 'f32' if t == 'r' else 'Complex<f32>'
            sig.append(f"{'mut ' if mut else ''}{nm}: &{'mut ' if mut else ''}Fa<{elt}>")
        elif t == 's' and a in out_scalars:
            sig.append(f"{nm}_out: &mut {enum_args[a]}")
            pro.append(f"let mut {nm} = *{nm}_out;")
            epi.append(f"*{nm}_out = {nm};")
        elif t == 's':
            sig.append(f"{nm}: {enum_args[a]}")
        elif a in out_scalars:
            sig.append(f"{nm}_out: &mut {rust_ty(t, R, T)}")
            pro.append(f"let mut {nm} = *{nm}_out;")
            epi.append(f"*{nm}_out = {nm};")
        else:
            sig.append(f"mut {nm}: {rust_ty(t, R, T)}")
    arg_names = set(rt.args) - set(drop) - set(returns)
    if query:
        arg_names = {a for a in arg_names if rt.vars[a][1] == 0}
    locs = []
    for n, (t, r) in rt.vars.items():
        if n in arg_names or r > 0:
            continue
        if n in rt.params:
            continue
        if n == rt.name and rt.is_func:
            continue
        if t == 's':
            ty_, iv_ = (('Trans', 'Trans::NoTranspose') if n.startswith('TRANS') else
                        ('Norm', 'Norm::One') if n == 'NORM' else
                        ('char', "' '") if n == 'REP' else
                        ('Compz', 'Compz::NoVectors') if n == 'COMPC' else
                        ('EigJob', 'EigJob::NoVectors') if n == 'JOBZ' else
                        ('EigRange', 'EigRange::All') if n == 'RNGTGK' else ('Signs', 'Signs::Default'))
            locs.append(f"let mut {rn(n)}: {ty_} = {iv_};")
            continue
        init = {'i': '0', 'r': 'zero', 'c': 'czero', 'l': 'false'}[t]
        locs.append(f"let mut {rn(n)}: {rust_ty(t, R, T)} = {init};")
    for n, (t, r) in rt.vars.items():
        if r > 0 and n not in arg_names and n not in rt.args:
            elt = rust_ty(t, R, T)
            if n in rt.single:
                elt = 'f32' if t == 'r' else 'Complex<f32>'
            dm = rt.vardims.get(n, ['3'])
            if n == 'ISAVE':
                locs.append(f"let mut {rn(n)}: [{elt}; 3] = [Default::default(); 3];")
            else:
                dd = []
                for x in dm:
                    xs = x.strip()
                    if xs in rt.params:
                        xs = rt.params[xs]
                    dd.append(tr.idx(parse_expr(xs)))
                tot = ' * '.join(f'({x})' for x in dd)
                zi = {'i': '0', 'r': 'zero', 'c': 'czero', 'l': 'false'}[t]
                shape = ', '.join(f'({x}) as usize' for x in dd)
                locs.append(f"let mut {rn(n)}_s: Fa<{elt}> = FortranArray::new(&vec![{zi}; ({tot}) as usize], &[{shape}]);")
                locs.append(f"let {rn(n)} = &mut {rn(n)}_s;")
    retname = rn(rt.name) if rt.is_func else None
    if query and qret_ty:
        ret = " -> Result<" + qret_ty.replace('{R}', R).replace('{T}', T) + ">"
    elif query:
        ret = " -> Result<i32>"
    elif returns:
        tys = ', '.join(rust_ty(rt.vars[v][0], R, T) for v in returns)
        ret = f" -> Result<{tys if len(returns) == 1 else '(' + tys + ')'}>"
    else:
        ret = f" -> Result<{rust_ty(rt.rettype, R, T)}>" if rt.is_func else " -> Result<()>"
    if rt.is_func:
        locs.append(f"let mut {retname}: {rust_ty(rt.rettype, R, T)} = {'czero' if rt.rettype == 'c' else 'zero'};")
    epilog = '\n'.join('    ' + e for e in epi)
    if query and qrets:
        retexpr = f"Ok({qrets})"
    elif query:
        retexpr = f"Ok(toi({qwork}[1_i32].real_part()))"
    elif returns:
        rv = ', '.join(rn(v) for v in returns)
        retexpr = f"Ok({rv if len(returns) == 1 else '(' + rv + ')'})"
    else:
        retexpr = f"Ok({retname})" if rt.is_func else "Ok(())"
    body = body.replace('return;', ('{ ' + ' '.join(epi) + f" return {retexpr}; }}"))
    pre = f"""    type R = {R};
    type T = {T};
    let (zero, one) = (R::zero(), R::one());
    let (czero, cone) = (T::zero(), T::one());
    let fr = |v: i32| -> R {{ <R as num::NumCast>::from(v).unwrap_or(zero) }};
    let lit = |v: f64| -> R {{ <R as num::NumCast>::from(v).unwrap_or(zero) }};
"""
    name = rn(rt.name).lower() + ('_work_size' if query else '')
    kind_s = {'s': 'Real Single', 'd': 'Real Double', 'c': 'Complex Single', 'z': 'Complex Double'}[prec]
    out = f"/// {kind_s} Precision implementation of `{rt.name.lower()}`\n///\n/// # Errors\n///\n/// Returns an error when an argument is invalid.\n"
    out += f"#[allow(unused_variables, unused_assignments, unused_mut, unused_parens, unused_imports, clippy::too_many_arguments, clippy::cognitive_complexity, clippy::needless_late_init, unreachable_code)]\n"
    out += f"pub fn {name}({', '.join(sig)}){ret} {{\n{pre}"
    if query:
        prologue = [f'{qlw} = -1;'] + [p for p in prologue if not p.startswith(qlw)]
    out += '\n'.join('    ' + l for l in qdummies + pro + locs + list(prologue)) + '\n'
    out += body + '\n'
    out += epilog + '\n' if epilog else ''
    out += f"    {retexpr}\n}}\n"
    return out
