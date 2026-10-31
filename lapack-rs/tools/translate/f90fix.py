"""Convert a free-form F90 LAPACK routine (gedmd family) to the fixed-form subset the pipeline reads."""
import re, sys

def strip_comment(l):
    inq = False
    for i, ch in enumerate(l):
        if ch == "'":
            inq = not inq
        elif ch == '!' and not inq:
            return l[:i]
    return l

def convert(src_path, out_path, prec):
    dbl = prec in 'dz'
    raw = open(src_path).read().split('\n')
    stmts, cur = [], ''
    for l in raw:
        l = strip_comment(l).rstrip()
        if not l.strip():
            continue
        s = l.strip()
        if s.startswith('&'):
            s = s[1:].strip()
        if cur:
            cur += ' ' + s
        else:
            cur = s
        if cur.endswith('&'):
            cur = cur[:-1].rstrip()
            continue
        stmts.append(cur)
        cur = ''
    out = []
    sel = []   # stack of select-expr, with 'first' flags
    rk = 'DOUBLE PRECISION' if dbl else 'REAL'
    ck = 'COMPLEX*16' if dbl else 'COMPLEX'
    def lit(m):
        t = m.group(1)
        if re.search(r'[eE]', t):
            return t.upper().replace('E', 'D' if dbl else 'E')
        return t + ('D0' if dbl else 'E0')
    for s in stmts:
        u = s.upper()
        # character variables: T_OR_N -> TRANST (Trans), JSVOPT -> constant 'J', JOBZL -> logical WNTZL
        if re.match(r'^CHARACTER\s*(?:::)?\s*JSVOPT\s*$', u):
            continue
        if re.match(r'^CHARACTER\s*(?:::)?\s*JOBZL\s*,\s*T_OR_N\s*$', u):
            out.append('      CHARACTER TRANST'); out.append('      LOGICAL WNTZL'); continue
        if re.match(r'^JSVOPT\s*=', u):
            continue
        if re.match(r'^CHARACTER\s*\(\s*LEN\s*=\s*1\s*\)\s*(?:::)?\s*JOBVL\s*$', u):
            out.append('      LOGICAL WNTVL'); continue
        m_ = re.match(r"^JOBVL\s*=\s*'([VN])'\s*$", u)
        if m_:
            out.append('      WNTVL = ' + ('.TRUE.' if m_.group(1) == 'V' else '.FALSE.')); continue
        m_ = re.match(r"^CALL\s+(\w*GEDMD)\s*\(\s*JOBS\s*,\s*JOBVL\s*,(.*)\)\s*$", s, flags=re.I)
        if m_:
            nm, rest = m_.group(1), m_.group(2)
            if re.search(r'(?<![\w.])-1\b', rest):
                nm += 'QRY'
            out += ['      IF ( WNTVL ) THEN', f"      CALL {nm}( JOBS, 'V',{rest})", '      ELSE', f"      CALL {nm}( JOBS, 'N',{rest})", '      END IF']
            continue
        m_ = re.match(r"^JOBZL\s*=\s*'([VN])'\s*$", u)
        if m_:
            out.append('      WNTZL = ' + ('.TRUE.' if m_.group(1) == 'V' else '.FALSE.')); continue
        s = re.sub(r"\bT_OR_N\b", 'TRANST', s, flags=re.I)
        s = re.sub(r"\bJSVOPT\b", "'J'", s, flags=re.I)
        s = re.sub(r"LSAME\s*\(\s*JOBZL\s*,\s*'V'\s*\)", 'WNTZL', s, flags=re.I)
        m_ = re.match(r"^CALL\s+(\w+)\s*\(\s*'N'\s*,\s*JOBZL\s*,(.*)\)\s*$", s, flags=re.I)
        if m_:
            nm, rest = m_.group(1), m_.group(2)
            out += ['      IF ( WNTZL ) THEN', f"      CALL {nm}( 'N', 'V',{rest})", '      ELSE', f"      CALL {nm}( 'N', 'N',{rest})", '      END IF']
            continue
        m_ = re.match(r'^CALL\s+(\w*(?:GESVDQ|GEJSV))\s*\(', s, flags=re.I)
        if m_ and re.search(r'(?<![\w.])-1\b', s):
            s = re.sub(r'^CALL\s+(\w+)', lambda mm: 'CALL ' + mm.group(1) + 'Q', s, flags=re.I)
        u = s.upper()
        if u.startswith('USE') or u.startswith('IMPLICIT NONE') or re.match(r'^INTEGER, PARAMETER :: WP', u):
            continue
        s = re.sub(r'(\d+\.\d*(?:[eEdD][+-]?\d+)?|\.\d+(?:[eEdD][+-]?\d+)?|\d+)_WP', lit, s)
        s = re.sub(r',\s*KIND\s*=\s*WP\s*\)', ')', s)
        s = re.sub(r'REAL\s*\(\s*KIND\s*=\s*WP\s*\)', rk, s)
        s = re.sub(r'COMPLEX\s*\(\s*KIND\s*=\s*WP\s*\)', ck, s)
        u = s.upper()
        if u.startswith('END SUBROUTINE') or u.startswith('END FUNCTION'):
            out.append('      END'); continue
        m = re.match(r'^SELECT CASE\s*\((.*)\)$', s, re.I)
        if m:
            sel.append([m.group(1), True]); continue
        if re.match(r'^END SELECT', s, re.I):
            sel.pop(); out.append('      END IF'); continue
        m = re.match(r'^CASE\s*\((.*)\)$', s, re.I)
        if m and sel:
            e, first = sel[-1]
            vals = m.group(1)
            cond = f'{e} == {vals}'
            out.append(f"      {'IF' if first else 'ELSE IF'} ( {cond} ) THEN")
            sel[-1][1] = False; continue
        if re.match(r'^CASE DEFAULT', s, re.I):
            out.append('      ELSE'); continue
        m = re.match(r'^(CHARACTER|INTEGER|LOGICAL|DOUBLE PRECISION|REAL|COMPLEX\*16|COMPLEX)\s*(\*\s*\d+)?\s*((?:,[^:]*?)?)\s*::\s*(.*)$', s, re.I)
        if m:
            ty, attrs, ents = m.group(1), m.group(3) or '', m.group(4)
            if 'PARAMETER' in attrs.upper():
                for it in re.split(r',\s*(?![^()]*\))', ents):
                    n, v = it.split('=', 1)
                    out.append(f'      {ty} {n.strip()}')
                    out.append(f'      PARAMETER ({n.strip()} = {v.strip()})')
            else:
                out.append(f'      {ty} {ents}')
            continue
        out.append('      ' + s)
    def up(line):
        parts = re.split(r"('[^']*')", line)
        return ''.join(x if x.startswith("'") else x.upper() for x in parts)
    open(out_path, 'w').write('\n'.join(up(l) for l in out) + '\n')

if __name__ == '__main__':
    convert(sys.argv[1], sys.argv[2], sys.argv[3])
