#!/usr/bin/env python3
"""Minimal fixed-form Fortran 77 -> Rust statement translator for LAPACK-style bodies.

Usage as a module:
    tr = Translator(src_text, adapters, kind='real'|'complex')
    rust = tr.translate_body()         # string of Rust statements
"""
import re, sys

# ------------------------------------------------------------------ source ---
def logical_lines(text):
    """Return list of (label, stmt) from fixed-form source (comments removed)."""
    out = []
    for raw in text.split('\n'):
        if not raw.strip():
            continue
        if raw[0] in 'Cc*!' :
            continue
        raw = raw.rstrip()
        lab = raw[:5].strip()
        cont = len(raw) > 5 and raw[5] not in ' 0'
        body = raw[6:] if len(raw) > 6 else ''
        if cont:
            out[-1] = (out[-1][0], out[-1][1] + ' ' + body.strip())
        else:
            out.append((lab, body.strip()))
    return out

# ------------------------------------------------------------------- lexer ---
TOKEN = re.compile(r"""\s*(?:
   (?P<str>'[^']*')
  |(?P<real>(?:\d+\.(?!(?:AND|OR|NOT|EQV|NEQV|LT|LE|GT|GE|EQ|NE)\.)\d*|\.\d+)(?:[DdEe][+-]?\d+)?|\d+[DdEe][+-]?\d+)
  |(?P<int>\d+)
  |(?P<dot>\.(?:AND|OR|NOT|EQV|NEQV|LT|LE|GT|GE|EQ|NE|TRUE|FALSE)\.)
  |(?P<id>[A-Za-z][A-Za-z0-9_]*)
  |(?P<op>\*\*|>=|<=|==|/=|[<>]|[-+*/(),=:])
 )""", re.X | re.I)

def lex(s):
    pos, toks = 0, []
    s = s.strip()
    while pos < len(s):
        m = TOKEN.match(s, pos)
        if not m or m.end() == pos:
            raise SyntaxError(f"cannot lex at {s[pos:]!r} in {s!r}")
        pos = m.end()
        for k in ('str', 'real', 'int', 'dot', 'id', 'op'):
            if m.group(k) is not None:
                toks.append((k, m.group(k)))
                break
    return toks

# ------------------------------------------------------------------ parser ---
class P:
    def __init__(self, toks):
        self.t = toks
        self.i = 0

    def peek(self, k=0):
        return self.t[self.i + k] if self.i + k < len(self.t) else (None, None)

    def eat(self, val=None):
        tok = self.peek()
        if val is not None and tok[1].upper() != val:
            raise SyntaxError(f"expected {val}, got {tok}")
        self.i += 1
        return tok

    def expr(self):
        return self.or_()

    def or_(self):
        l = self.and_()
        while self.peek()[1] and self.peek()[1].upper() in ('.OR.',):
            self.eat(); l = ('bin', '||', l, self.and_())
        return l

    def and_(self):
        l = self.not_()
        while self.peek()[1] and self.peek()[1].upper() == '.AND.':
            self.eat(); l = ('bin', '&&', l, self.not_())
        return l

    def not_(self):
        if self.peek()[1] and self.peek()[1].upper() == '.NOT.':
            self.eat(); return ('un', '!', self.not_())
        return self.rel()

    RELOPS = {'.LT.': '<', '.LE.': '<=', '.GT.': '>', '.GE.': '>=', '.EQ.': '==', '.NE.': '!=', '<': '<', '<=': '<=', '>': '>', '>=': '>=', '==': '==', '/=': '!='}

    def rel(self):
        l = self.add()
        v = self.peek()[1]
        if v and v.upper() in self.RELOPS:
            self.eat()
            return ('bin', self.RELOPS[v.upper()], l, self.add())
        return l

    def add(self):
        sign = None
        if self.peek()[1] in ('+', '-') and self.peek()[0] == 'op':
            sign = self.eat()[1]
        l = self.term()
        if sign == '-':
            l = ('un', '-', l)
        while self.peek()[0] == 'op' and self.peek()[1] in ('+', '-'):
            op = self.eat()[1]
            l = ('bin', op, l, self.term())
        return l

    def term(self):
        l = self.power()
        while self.peek()[0] == 'op' and self.peek()[1] in ('*', '/'):
            op = self.eat()[1]
            l = ('bin', op, l, self.power())
        return l

    def power(self):
        b = self.prim()
        if self.peek()[1] == '**':
            self.eat()
            e = self.power_exp()
            return ('pow', b, e)
        return b

    def power_exp(self):
        if self.peek()[1] in ('+', '-') and self.peek()[0] == 'op':
            s = self.eat()[1]
            e = self.power()
            return ('un', '-', e) if s == '-' else e
        return self.power()

    def prim(self):
        k, v = self.eat()
        if k == 'int':
            return ('int', v)
        if k == 'real':
            return ('real', v)
        if k == 'str':
            return ('str', v)
        if k == 'dot' and v.upper() in ('.TRUE.', '.FALSE.'):
            return ('bool', v.upper() == '.TRUE.')
        if k == 'op' and v == '(':
            e = self.expr()
            self.eat(')')
            return ('paren', e)
        if k == 'id':
            name = v.upper()
            if self.peek()[1] == '(':
                self.eat('(')
                args = []
                if self.peek()[1] != ')':
                    while True:
                        args.append(self.expr())
                        if self.peek()[1] == ',':
                            self.eat(',')
                        else:
                            break
                self.eat(')')
                return ('ref', name, args)
            return ('var', name)
        raise SyntaxError(f"bad primary {k} {v}")

def parse_expr(s):
    p = P(lex(s))
    e = p.expr()
    if p.i != len(p.t):
        raise SyntaxError(f"trailing tokens in {s!r}: {p.t[p.i:]}")
    return e

# ------------------------------------------------------------- statements ---
class Stmt:
    def __init__(self, kind, label='', **kw):
        self.kind, self.label = kind, label
        self.__dict__.update(kw)

def split_args(s):
    """split on top-level commas"""
    out, depth, cur = [], 0, ''
    for ch in s:
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        if ch == ',' and depth == 0:
            out.append(cur); cur = ''
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return [a.strip() for a in out]

def classify(label, s):
    u = s.strip()
    up = u.upper()
    m = re.match(r'IF\s*\(', up)
    if m:
        # find matching paren
        depth, i = 0, up.index('(')
        for j in range(i, len(up)):
            if up[j] == '(':
                depth += 1
            elif up[j] == ')':
                depth -= 1
                if depth == 0:
                    break
        cond, rest = u[i + 1:j], u[j + 1:].strip()
        if rest.upper() == 'THEN':
            return Stmt('if', label, cond=cond)
        return Stmt('logif', label, cond=cond, stmt=classify('', rest))
    m = re.match(r'ELSE\s*IF\s*\((.*)\)\s*THEN$', up) and re.match(r'ELSE\s*IF\s*\((.*)\)\s*THEN$', u, re.I)
    if m:
        return Stmt('elseif', label, cond=m.group(1))
    if up == 'ELSE':
        return Stmt('else', label)
    if re.match(r'END\s*IF$', up):
        return Stmt('endif', label)
    if re.match(r'END\s*DO$', up):
        return Stmt('enddo', label)
    m = re.match(r'DO\s+WHILE\s*\((.*)\)\s*$', u, re.I)
    if m:
        return Stmt('do', label, term=None, var=None, args=[], cond=m.group(1))
    m = re.match(r'DO\s+(\d+)\s+([A-Z][A-Z0-9]*)\s*=\s*(.*)$', up)
    if m:
        a = split_args(u[u.index('=') + 1:])
        return Stmt('do', label, term=m.group(1), var=m.group(2), args=a)
    m = re.match(r'DO\s+([A-Z][A-Z0-9]*)\s*=\s*(.*)$', up)
    if m and not up.startswith('DOUBLE'):
        a = split_args(u[u.index('=') + 1:])
        return Stmt('do', label, term=None, var=m.group(1), args=a)
    m = re.match(r'GO\s*TO\s+(\d+)$', up)
    if m:
        return Stmt('goto', label, target=m.group(1))
    if up == 'CONTINUE':
        return Stmt('continue', label)
    if up == 'EXIT':
        return Stmt('exit', label)
    if up == 'CYCLE':
        return Stmt('cycle', label)
    if up == 'RETURN':
        return Stmt('return', label)
    if re.match(r'END$', up):
        return Stmt('end', label)
    m = re.match(r'CALL\s+([A-Z0-9_]+)\s*(?:\((.*)\))?$', up) and re.match(r'CALL\s+([A-Za-z0-9_]+)\s*(?:\((.*)\))?$', u, re.I)
    if m:
        args = split_args(m.group(2)) if m.group(2) else []
        return Stmt('call', label, name=m.group(1).upper(), args=args)
    # assignment
    depth = 0
    for i, ch in enumerate(u):
        if ch == '(':
            depth += 1
        elif ch == ')':
            depth -= 1
        elif ch == '=' and depth == 0:
            return Stmt('assign', label, lhs=u[:i].strip(), rhs=u[i + 1:].strip())
    raise SyntaxError(f"unclassified statement: {s!r}")

def build_blocks(stmts):
    """nest DO / IF into a tree; returns list of nodes (Stmt with .body etc.)."""
    pos = 0

    def parse(until_do_label=None, until=()):
        nonlocal pos
        block = []
        while pos < len(stmts):
            s = stmts[pos]
            if s.kind in until:
                return block
            pos += 1
            if s.kind == 'if':
                s.then = parse(until=('elseif', 'else', 'endif'))
                s.elifs = []
                s.els = None
                while True:
                    t = stmts[pos]
                    pos += 1
                    if t.kind == 'elseif':
                        blk = parse(until=('elseif', 'else', 'endif'))
                        s.elifs.append((t.cond, blk))
                    elif t.kind == 'else':
                        s.els = parse(until=('endif',))
                    else:
                        break
                block.append(s)
            elif s.kind == 'do':
                if s.term:
                    s.body = parse_do_label(s.term)
                else:
                    s.body = parse(until=('enddo',))
                    pos += 1
                block.append(s)
            else:
                block.append(s)
        return block

    def parse_do_label(term):
        nonlocal pos
        body = []
        while pos < len(stmts):
            s = stmts[pos]
            if s.label == term:
                # the terminal statement belongs to the loop body (unless CONTINUE)
                pos += 1
                if s.kind != 'continue':
                    # re-parse as an ordinary statement (a goto may still target its label)
                    body.append(s)
                else:
                    body.append(s)
                return body
            # nested constructs
            sub = parse_one()
            body.extend(sub)
        raise SyntaxError('unterminated DO ' + term)

    def parse_one():
        nonlocal pos
        s = stmts[pos]
        pos += 1
        if s.kind == 'if':
            s.then = parse(until=('elseif', 'else', 'endif'))
            s.elifs, s.els = [], None
            while True:
                t = stmts[pos]; pos += 1
                if t.kind == 'elseif':
                    s.elifs.append((t.cond, parse(until=('elseif', 'else', 'endif'))))
                elif t.kind == 'else':
                    s.els = parse(until=('endif',))
                else:
                    break
            return [s]
        if s.kind == 'do':
            if s.term:
                s.body = parse_do_label(s.term)
            else:
                s.body = parse(until=('enddo',)); pos += 1
            return [s]
        return [s]

    return parse()

# ---------------------------------------------------------------- emission ---
INTRINSIC_INT = {'MIN', 'MAX', 'ABS', 'MOD', 'INT', 'NINT', 'ILAENV', 'IDAMAX'}

def rn(name):
    n = name.lower()
    return n + '_' if n in ('t', 'r', 'fn', 'in', 'type', 'ref', 'loop', 'match', 'move', 'box') else n

class Translator:
    def __init__(self, ints, reals, cplx, logicals, arrays, params, adapters, kind):
        self.ints, self.reals, self.cplx, self.logicals = set(ints), set(reals), set(cplx), set(logicals)
        self.arrays = dict(arrays)  # name -> (elemtype 'i'|'r'|'c', rank)
        self.params = params        # name -> rust expr string (consts)
        self.adapters = adapters
        self.kind = kind
        self.goto_targets = set()
        self.mut_arrays = set()

    # ---- typing
    def vtype(self, name):
        if name in self.params:
            return self.params[name][1]
        if name in self.ints:
            return 'i'
        if name in self.reals:
            return 'r'
        if name in self.cplx:
            return 'c'
        if name in self.logicals:
            return 'l'
        raise KeyError(f"untyped variable {name}")

    def ty(self, e):
        k = e[0]
        if k == 'int':
            return 'i'
        if k == 'real':
            return 'r'
        if k == 'bool':
            return 'l'
        if k == 'str':
            return 's'
        if k == 'paren':
            return self.ty(e[1])
        if k == 'var':
            return self.vtype(e[1])
        if k == 'un':
            return 'l' if e[1] == '!' else self.ty(e[2])
        if k == 'pow':
            return self.ty(e[1])
        if k == 'bin':
            if e[1] in ('<', '<=', '>', '>=', '==', '!=', '&&', '||'):
                return 'l'
            a, b = self.ty(e[2]), self.ty(e[3])
            return 'c' if 'c' in (a, b) else ('r' if 'r' in (a, b) else 'i')
        if k == 'ref':
            name = e[1]
            if name in self.arrays:
                return self.arrays[name][0]
            return self.fn_type(name, e[2])
        raise ValueError(e)

    def fn_type(self, name, args):
        if name in ('MIN', 'MAX'):
            ts = [self.ty(a) for a in args]
            return 'r' if 'r' in ts else ('c' if 'c' in ts else 'i')
        if name in ('ABS', 'CABS', 'ZABS'):
            t = self.ty(args[0])
            return 'r' if t == 'c' else t
        if name in ('SQRT',):
            return self.ty(args[0])
        if name in ('DBLE', 'REAL', 'DIMAG', 'AIMAG', 'FLOAT', 'DFLOAT'):
            return 'r'
        if name in ('DCONJG', 'CONJG', 'DCMPLX', 'CMPLX'):
            return 'c'
        if name in ('MOD', 'INT', 'NINT', 'EXPONENT'):
            return 'i'
        if name == 'SIGN':
            return self.ty(args[0])
        if name == 'LSAME':
            return 'l'
        if name == 'SIN' and self.ty(args[0]) == 'c':
            return 'c'
        if name == 'CABS1' or name.endswith('LAMCH') or name in ('LOG', 'ALOG', 'EXP', 'DLOG', 'DEXP', 'SIN', 'DSIN', 'COS', 'DCOS', 'TAN', 'ATAN', 'DATAN', 'TANH', 'SINH', 'COSH', 'ASIN', 'ACOS', 'ATAN2', 'DATAN2', 'FLOAT', 'DFLOAT'):
            return 'r'
        ft = getattr(self, 'func_types', None)
        if ft is not None:
            t = ft(name)
            if t:
                return t
        raise KeyError('unknown function ' + name)

    # ---- expression emission
    def ex(self, e, want=None):
        s = self._ex(e)
        t = self.ty(e)
        if want and want != t:
            s = self.conv(s, t, want)
        return s

    def conv(self, s, frm, to):
        if frm == to:
            return s
        if frm == 'i' and to == 'r':
            return f"fr({s})"
        if frm == 'i' and to == 'c':
            return f"T::from_real(fr({s}))"
        if frm == 'r' and to == 'c':
            return f"T::from_real({s})"
        raise ValueError(f"cannot convert {frm}->{to}: {s}")

    def idx(self, e):
        return self.ex(e, 'i')

    def _ex(self, e):
        k = e[0]
        if k == 'int':
            return e[1]
        if k == 'real':
            v = float(e[1].upper().replace('D', 'E'))
            if v == 0.0:
                return 'zero'
            if v == 1.0:
                return 'one'
            return f"lit({repr(v)})"
        if k == 'bool':
            return 'true' if e[1] else 'false'
        if k == 'paren':
            return '(' + self._ex(e[1]) + ')'
        if k == 'var':
            n = e[1]
            if n in self.params:
                return self.params[n][0]
            return rn(n)
        if k == 'un':
            if e[1] == '!':
                return '!(' + self._ex(e[2]) + ')'
            t = self.ty(e[2])
            inner = self._ex(e[2])
            if t == 'c':
                return f"neg({inner})"
            return f"-({inner})"
        if k == 'pow':
            b = self._ex(e[1])
            ex = e[2]
            if ex[0] == 'int' and ex[1] == '2':
                return f"({b} * {b})" if self.ty(e[1]) != 'c' else f"({b} * {b})"
            if ex[0] == 'int':
                return f"{b}.powi({ex[1]})" if self.ty(e[1]) != 'i' else f"{b}.pow({ex[1]})"
            bt = self.ty(e[1])
            if self.ty(ex) == 'r':
                return f"({b}).powf({self._ex(ex)})"
            et = self.idx(ex)
            if bt == 'i':
                return f"i32::pow({b}, ({et}) as u32)"
            return f"({b}).powi({et})"
        if k == 'bin':
            return self.binop(e)
        if k == 'ref':
            return self.ref(e)
        raise ValueError(e)

    def rn_(self, x):
        return rn(x[1]) if x[0] == 'var' else self._ex(x)

    def binop(self, e):
        op, l, r = e[1], e[2], e[3]
        if op in ('&&', '||'):
            return f"({self._ex(l)} {op} {self._ex(r)})"
        # character comparison:  REP .EQ. 'T'
        if op in ('==', '!=') and any(x[0] == 'str' for x in (l, r)):
            def chx(x):
                return "'" + x[1].strip("'").strip()[:1] + "'" if x[0] == 'str' else self.rn_(x)
            return f"({chx(l)} {op} {chx(r)})"
        tl, tr = self.ty(l), self.ty(r)
        if op in ('<', '<=', '>', '>=', '==', '!='):
            t = 'c' if 'c' in (tl, tr) else ('r' if 'r' in (tl, tr) else 'i')
            return f"({self.ex(l, t)} {op} {self.ex(r, t)})"
        t = 'c' if 'c' in (tl, tr) else ('r' if 'r' in (tl, tr) else 'i')
        a, b = self.ex(l, t), self.ex(r, t)
        if op == '/' and t == 'c':
            return f"{a}.fortran_div({b})"
        return f"({a} {op} {b})"

    def ref(self, e):
        name, args = e[1], e[2]
        if name in self.arrays:
            ix = [self.idx(a) for a in args]
            ix = [x + '_i32' if x.isdigit() else x for x in ix]
            if self.arrays[name][0] == 'l':
                return f"{rn(name)}[(({ix[0]}) - 1) as usize]"
            if len(ix) == 1:
                return f"{rn(name)}[{ix[0]}]"
            return f"{rn(name)}[({', '.join(ix)})]"
        # intrinsic functions
        if name in ('MIN', 'MAX'):
            t = self.fn_type(name, args)
            xs = [self.ex(a, t) for a in args]
            fn = ('imin' if name == 'MIN' else 'imax') if t == 'i' else ('fmin' if name == 'MIN' else 'fmax')
            s = xs[0]
            for x in xs[1:]:
                s = f"{fn}({s}, {x})"
            return s
        if name in ('ABS', 'CABS', 'ZABS'):
            t = self.ty(args[0])
            a = self._ex(args[0])
            return f"{a}.modulus()" if t == 'c' else (f"i32::abs({a})" if t == 'i' else f"({a}).abs()")
        if name.endswith('LAMCH'):
            ch = args[0][1].strip("'").strip().upper()[0]
            mp = {'E': 'Eps', 'S': 'SafeMin', 'B': 'Base', 'P': 'Precision', 'N': 'Digits', 'R': 'Rounding',
                  'M': 'MinExp', 'U': 'UnderflowThreshold', 'L': 'MaxExp', 'O': 'OverflowThreshold'}[ch]
            return f"{name[0].lower()}lamch(MachineParam::{mp})"
        if name in ('CMPLX', 'DCMPLX'):
            re_ = self.ex(args[0], 'r')
            im_ = self.ex(args[1], 'r') if len(args) > 1 else 'zero'
            return f"T::new({re_}, {im_})"
        if name == 'EXPONENT':
            return f"fexponent({self.ex(args[0], 'r')})"
        if name == 'LSAME':
            v = args[0][1]
            ch = args[1][1].strip("'").upper()
            ov = getattr(self, 'lsame_over', {}).get(v)
            if ov is not None:
                if ov[0] == 'char':
                    return f"lsame({rn(v)}, '{ch}')"
                if ov[0] == 'bool':
                    return rn(v) if ch == ov[1] else f"!{rn(v)}"
                return f"({rn(v)} == {ov[1][ch]})"
            if (v.startswith('JOB') or v.startswith('NORMIN')) and ch in ('Y', 'N'):
                return rn(v) if ch == 'Y' else f"!{rn(v)}"
            v = 'TRANS' if v.startswith('TRAN') else ('SIGNS' if v.startswith('SIGNS') else v)
            en = {'TRANS': {'N': 'Trans::NoTranspose', 'T': 'Trans::Transpose', 'C': 'Trans::ConjugateTranspose'},
                  'UPLO': {'U': 'Uplo::Upper', 'L': 'Uplo::Lower'},
                  'DIAG': {'N': 'Diag::NonUnit', 'U': 'Diag::Unit'},
                  'VECT': {'N': 'BidiagVect::None', 'Q': 'BidiagVect::Q', 'P': 'BidiagVect::P', 'B': 'BidiagVect::Both'},
                  'SIGNS': {'O': 'Signs::Other', 'D': 'Signs::Default'},
                  'SIDE': {'L': 'Side::Left', 'R': 'Side::Right'}}[v]
            return f"({rn(args[0][1])} == {en[ch]})"
        if name == 'SIN' and self.ty(args[0]) == 'c':
            return f"csin_({self._ex(args[0])})"
        if name in ('LOG', 'ALOG', 'DLOG', 'EXP', 'DEXP', 'SIN', 'DSIN', 'COS', 'DCOS', 'TAN', 'ATAN', 'DATAN', 'TANH', 'SINH', 'COSH', 'ASIN', 'ACOS'):
            m_ = {'LOG': 'ln', 'ALOG': 'ln', 'DLOG': 'ln', 'EXP': 'exp', 'DEXP': 'exp', 'SIN': 'sin', 'DSIN': 'sin', 'COS': 'cos', 'DCOS': 'cos',
                  'TAN': 'tan', 'ATAN': 'atan', 'DATAN': 'atan', 'TANH': 'tanh', 'SINH': 'sinh', 'COSH': 'cosh', 'ASIN': 'asin', 'ACOS': 'acos'}[name]
            return f"({self.ex(args[0], 'r')}).{m_}()"
        if name in ('ATAN2', 'DATAN2'):
            return f"({self.ex(args[0], 'r')}).atan2({self.ex(args[1], 'r')})"
        if name in ('FLOAT', 'DFLOAT', 'DBLE_'):
            return f"fr({self._ex(args[0])})"
        if name in ('NINT',):
            return f"toi(({self.ex(args[0], 'r')}).round())"
        if name == 'CABS1':
            return f"({self._ex(args[0])}).abs1()"
        if name == 'SQRT':
            return f"({self._ex(args[0])}).sqrt()"
        if name in ('DBLE', 'REAL'):
            t = self.ty(args[0])
            a = self._ex(args[0])
            return {'c': f"({a}).real_part()", 'r': a, 'i': f"fr({a})"}[t]
        if name in ('DIMAG', 'AIMAG'):
            return f"({self._ex(args[0])}).imag_part()"
        if name in ('DCONJG', 'CONJG'):
            return f"({self._ex(args[0])}).conjugate()"
        if name == 'MOD':
            return f"({self.idx(args[0])} % {self.idx(args[1])})"
        if name == 'INT':
            if self.ty(args[0]) == 'c':
                return f"toi(({self._ex(args[0])}).real_part())"
            if self.ty(args[0]) == 'i':
                return self._ex(args[0])
            return f"toi({self._ex(args[0])})"
        if name == 'SIGN':
            return f"fsign({self._ex(args[0])}, {self._ex(args[1])})"
        if getattr(self, 'funcs', None):
            r = self.funcs(self, name, args)
            if r:
                return r
        raise NotImplementedError('function ' + name)

    # ---- statements
    def lvalue(self, text):
        e = parse_expr(text)
        if e[0] == 'var' and e[1] in getattr(self, 'chars', ()):
            return rn(e[1]), 's'
        if e[0] == 'ref' and e[1] in self.arrays:
            self.mut_arrays.add(rn(e[1]).lower())
        if e[0] == 'var':
            return rn(e[1]), self.vtype(e[1])
        return self.ref(e), self.ty(e)

    def stmt_simple(self, s, ctx):
        k = s.kind
        if k == 'assign' and s.lhs.strip().upper() in ('REP', 'COMPC', 'RNGTGK', 'JOBZ'):
            nm_ = s.lhs.strip().upper()
            ch = parse_expr(s.rhs)[1].strip("'").strip()[:1].upper()
            if nm_ == 'COMPC':
                return f"{rn(nm_)} = {dict(I='Compz::Identity', N='Compz::NoVectors', V='Compz::Update')[ch]};"
            if nm_ == 'JOBZ':
                return f"{rn(nm_)} = {dict(V='EigJob::Vectors', N='EigJob::NoVectors')[ch]};"
            if nm_ == 'RNGTGK':
                return f"{rn(nm_)} = {dict(A='EigRange::All', V='EigRange::Value', I='EigRange::Index')[ch]};"
            return f"{rn(nm_)} = '{ch}';"
        if k == 'assign' and s.lhs.strip().upper() == 'EQUED':
            ch = parse_expr(s.rhs)[1].strip("'").strip()[:1].upper()
            if getattr(self, 'enum_args', {}).get('EQUED') == 'bool':
                return f"equed = {'true' if ch == 'Y' else 'false'};"
            return f"equed = {dict(N='Equed::None', R='Equed::Row', C='Equed::Column', B='Equed::Both')[ch]};"
        if k == 'assign':
            lv, lt = self.lvalue(s.lhs)
            if lt == 's':
                rhs = parse_expr(s.rhs)
                if rhs[0] == 'ref' and str(rhs[1]).upper() == 'CHLA_TRANSTYPE':
                    return f"{lv} = blas_trans_({self.idx(rhs[2][0])});"
                ch = rhs[1].strip("'").strip()[:1].upper()
                nm = s.lhs.strip().upper()
                tab = (('TRANS', {'N': 'Trans::NoTranspose', 'T': 'Trans::Transpose', 'C': 'Trans::ConjugateTranspose'}),
                       ('SIGNS', {'O': 'Signs::Other', 'D': 'Signs::Default'}),
                       ('NORM', {'I': 'Norm::Inf', '1': 'Norm::One', 'O': 'Norm::One'}))
                for pre_, t_ in tab:
                    if nm.startswith(pre_):
                        return f"{lv} = {t_[ch]};"
            rhs = parse_expr(s.rhs)
            rt = self.ty(rhs)
            if lt == 'l':
                return f"{lv} = {self._ex(rhs)};"
            if lt == 'c' and rt in ('r', 'i'):
                return f"{lv} = {self.conv(self.ex(rhs, rt), rt, 'c')};"
            if lt == 'r' and rt == 'i':
                return f"{lv} = fr({self._ex(rhs)});"
            if lt == 'i' and rt == 'r':
                return f"{lv} = toi({self._ex(rhs)});"
            return f"{lv} = {self._ex(rhs)};"
        if k == 'call':
            if s.name not in self.adapters:
                raise NotImplementedError('CALL ' + s.name)
            args = [parse_expr(a) for a in s.args]
            return self.adapters[s.name](self, args)
        if k == 'goto':
            return ctx.goto(s.target)
        if k == 'return':
            return 'return;'
        if k == 'exit':
            return 'break;'
        if k == 'cycle':
            cs = getattr(self, 'cycle_stack', [])
            return f"break '{cs[-1]};" if cs and cs[-1] else 'continue;'
        if k in ('continue', 'end'):
            return ''
        raise ValueError(k)

    def emit_block(self, block, ctx, indent):
        """emit a block with goto elimination for labels positioned directly in it."""
        pad = '    ' * indent
        lines = []
        n = len(block)
        # labels in this block that are goto targets
        labs = {}
        for i, s in enumerate(block):
            if s.label and s.label in self.goto_targets:
                labs[s.label] = i
        regions = []   # (start, end_inclusive_or_exclusive, kind, label)
        for L, p in labs.items():
            fwd = [i for i, s in enumerate(block) if i < p and self.has_goto(s, L)]
            bwd = [i for i, s in enumerate(block) if i >= p and self.has_goto(s, L)]
            if bwd:
                regions.append([p, max(bwd), 'loop', L])
            if fwd:
                regions.append([min(fwd), p - 1, 'blk', L])
        # nest: extend forward blocks to cover overlapping loops
        changed = True
        while changed:
            changed = False
            for a in regions:
                for b in regions:
                    if a is b:
                        continue
                    # partial overlap
                    if a[0] < b[0] <= a[1] < b[1]:
                        if a[2] == 'blk' and b[2] == 'blk':
                            # forward jumps over each other: b must contain a (labels stay in order)
                            b[0] = a[0]
                        else:
                            a[1] = b[1]
                        changed = True
                    elif b[0] < a[0] <= b[1] < a[1]:
                        if a[2] == 'blk' and b[2] == 'blk':
                            a[0] = b[0]
                        else:
                            b[1] = a[1]
                        changed = True
        # sort by start asc, end desc
        regions.sort(key=lambda r: (r[0], -r[1]))
        sub = ctx.child({r[3]: r[2] for r in regions})
        out = []
        self._emit_range(block, 0, n - 1, regions, sub, indent, out)
        return '\n'.join(out)

    def _emit_range(self, block, lo, hi, regions, ctx, indent, out):
        pad = '    ' * indent
        i = lo
        while i <= hi:
            # region starting at i that fits within [lo,hi]
            opened = [r for r in regions if r[0] == i and r[1] <= hi]
            if opened:
                r = opened[0]
                regions.remove(r)
                tag = f"'l{r[3]}"
                if r[2] == 'loop':
                    out.append(f"{pad}{tag}: loop {{")
                    self._emit_range(block, i, r[1], regions, ctx, indent + 1, out)
                    out.append(f"{pad}    break {tag};")
                    out.append(f"{pad}}}")
                else:
                    out.append(f"{pad}{tag}: {{")
                    self._emit_range(block, i, r[1], regions, ctx, indent + 1, out)
                    out.append(f"{pad}}}")
                i = r[1] + 1
                continue
            out.append(self.emit_stmt(block[i], ctx, indent))
            i += 1

    def has_goto(self, s, L):
        if s.kind == 'goto':
            return s.target == L
        if s.kind == 'logif':
            return self.has_goto(s.stmt, L)
        if s.kind == 'if':
            for b in [s.then] + [b for _, b in s.elifs] + ([s.els] if s.els else []):
                if any(self.has_goto(x, L) for x in b):
                    return True
        if s.kind == 'do':
            return any(self.has_goto(x, L) for x in s.body)
        return False

    def emit_stmt(self, s, ctx, indent):
        pad = '    ' * indent
        k = s.kind
        if k == 'if':
            out = [f"{pad}if {self.cond(s.cond)} {{"]
            out.append(self.emit_block(s.then, ctx, indent + 1))
            for c, b in s.elifs:
                out.append(f"{pad}}} else if {self.cond(c)} {{")
                out.append(self.emit_block(b, ctx, indent + 1))
            if s.els is not None:
                out.append(f"{pad}}} else {{")
                out.append(self.emit_block(s.els, ctx, indent + 1))
            out.append(f"{pad}}}")
            return '\n'.join(x for x in out if x != '')
        if k == 'logif':
            inner = s.stmt
            return f"{pad}if {self.cond(s.cond)} {{ {self.stmt_simple(inner, ctx)} }}"
        if k == 'do' and s.var is None:
            if not hasattr(self, 'cycle_stack'):
                self.cycle_stack = []
            self.cycle_stack.append(None)
            lines = [f"{pad}while {self.cond(s.cond)} {{"]
            lines.append(self.emit_block(s.body, ctx, indent + 1))
            lines.append(f"{pad}}}")
            self.cycle_stack.pop()
            return '\n'.join(x for x in lines if x != '')
        if k == 'do':
            v = rn(s.var)
            a = [parse_expr(x) for x in s.args]
            lo, hi = self.idx(a[0]), self.idx(a[1])
            st = self.idx(a[2]) if len(a) > 2 else '1'
            if not hasattr(self, 'cycle_stack'):
                self.cycle_stack = []
            cyc = self._has_cycle(s.body)
            self._cyc_n = getattr(self, '_cyc_n', 0) + 1
            cy = f"cy{self._cyc_n}" if cyc else None
            self.cycle_stack.append(cy)
            lines = [f"{pad}{{",
                     f"{pad}    let (lo_, hi_, st_): (i32, i32, i32) = ({lo}, {hi}, {st});",
                     f"{pad}    {v} = lo_;",
                     f"{pad}    while (st_ > 0 && {v} <= hi_) || (st_ < 0 && {v} >= hi_) {{"]
            if cyc:
                lines.append(f"{pad}        '{cy}: {{")
            lines.append(self.emit_block(s.body, ctx, indent + 2))
            if cyc:
                lines.append(f"{pad}        }}")
            self.cycle_stack.pop()
            lines.append(f"{pad}        {v} += st_;")
            lines.append(f"{pad}    }}")
            lines.append(f"{pad}}}")
            return '\n'.join(x for x in lines if x != '')
        if k == 'continue' or (k == 'assign' and False):
            return ''
        try:
            return pad + self.stmt_simple(s, ctx)
        except Exception as ex:
            raise RuntimeError(f"while translating {s.kind}: {getattr(s, 'lhs', '')} = {getattr(s, 'rhs', '')} {getattr(s, 'name', '')} {getattr(s, 'args', '')}: {ex}") from ex

    def _has_cycle(self, block):
        for x in block:
            if x.kind == 'cycle':
                return True
            if x.kind == 'logif' and x.stmt.kind == 'cycle':
                return True
            if x.kind == 'if':
                for b in [x.then] + [b for _, b in x.elifs] + ([x.els] if x.els else []):
                    if self._has_cycle(b):
                        return True
        return False

    def cond(self, text):
        e = parse_expr(text)
        return self._ex(e)

    def collect_gotos(self, block):
        for s in block:
            if s.kind == 'goto':
                self.goto_targets.add(s.target)
            elif s.kind == 'logif' and s.stmt.kind == 'goto':
                self.goto_targets.add(s.stmt.target)
            elif s.kind == 'if':
                for b in [s.then] + [b for _, b in s.elifs] + ([s.els] if s.els else []):
                    self.collect_gotos(b)
            elif s.kind == 'do':
                self.collect_gotos(s.body)

    def translate_ll(self, ll):
        stmts = [classify(l, s) for l, s in ll]
        tree = build_blocks(stmts)
        self.collect_gotos(tree)
        ctx = Ctx({})
        return self.emit_block(tree, ctx, 1)

    def translate(self, src_text):
        ll = logical_lines(src_text)
        stmts = [classify(l, s) for l, s in ll]
        tree = build_blocks(stmts)
        self.collect_gotos(tree)
        ctx = Ctx({})
        return self.emit_block(tree, ctx, 1)

class Ctx:
    def __init__(self, kinds):
        self.kinds = kinds

    def child(self, kinds):
        d = dict(self.kinds)
        d.update(kinds)
        return Ctx(d)

    def goto(self, L):
        k = self.kinds.get(L)
        if k == 'loop':
            return f"continue 'l{L};"
        if k == 'blk':
            return f"break 'l{L};"
        raise KeyError(f'goto {L} has no region in scope ({self.kinds})')
