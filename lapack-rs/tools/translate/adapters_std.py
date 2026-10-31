from f2rs import *

def chr_of(a):
    assert a[0] == 'str', a
    return a[1].strip("'").strip()[0].upper()

TR = {'N': 'Trans::NoTranspose', 'T': 'Trans::Transpose', 'C': 'Trans::ConjugateTranspose'}
UP = {'U': 'Uplo::Upper', 'L': 'Uplo::Lower'}
DG = {'N': 'Diag::NonUnit', 'U': 'Diag::Unit'}
SD = {'L': 'Side::Left', 'R': 'Side::Right'}

def en(a, table):
    if a[0] == 'str':
        return table[chr_of(a)]
    return rn(a[1])

def win_arg(tr, a):
    """array argument -> (name, 1-based start expr)"""
    if a[0] == 'var':
        return rn(a[1]).lower(), '1'
    assert a[0] == 'ref', a
    ix = [tr.idx(x) for x in a[2]]
    return rn(a[1]).lower(), ix[0]

def make(prec):
    A = {}
    cx = prec in 'cz'
    def lacn2(tr, a):
        n = tr.idx(a[0])
        vn, vs = win_arg(tr, a[1]); xn, xs = win_arg(tr, a[2])
        if cx:
            est, kase, isv = a[3], a[4], a[5]
            iw = ''
        else:
            iw = rn(a[3][1]) + ', '
            est, kase, isv = a[4], a[5], a[6]
        e = rn(est[1]); k = rn(kase[1]); i = rn(isv[1])
        fn = f"{prec}lacn2"
        return (f"{{ let n_ = {n}; let mut v_ = fwin({vn}, {vs}, n_); let mut x_ = fwin({xn}, {xs}, n_); "
                f"{fn}(n_, &mut v_, &mut x_, {iw}&mut {e}, &mut {k}, &mut {i}); "
                f"fput({vn}, {vs}, n_, &v_); fput({xn}, {xs}, n_, &x_); }}")
    def getrs(tr, a):
        t = en(a[0], TR); n = tr.idx(a[1]); nrhs = tr.idx(a[2]); lda = tr.idx(a[4]); ldb = tr.idx(a[7])
        an, _ = win_arg(tr, a[3]); pn, _ = win_arg(tr, a[5]); bn, bs = win_arg(tr, a[6])
        assert bs == '1'
        return f"{{ {prec}getrs({t}, {n}, {nrhs}, {an}, {lda}, {pn}, {bn}, {ldb})?; {rn(a[8][1])} = 0; }}"
    def gbtrs(tr, a):
        t = en(a[0], TR); n = tr.idx(a[1]); kl = tr.idx(a[2]); ku = tr.idx(a[3]); nrhs = tr.idx(a[4]); ldab = tr.idx(a[6]); ldb = tr.idx(a[9])
        an, _ = win_arg(tr, a[5]); pn, _ = win_arg(tr, a[7]); bn, bs = win_arg(tr, a[8])
        return f"{{ {prec}gbtrs({t}, {n}, {kl}, {ku}, {nrhs}, {an}, {ldab}, {pn}, {bn}, {ldb})?; {rn(a[10][1])} = 0; }}"
    def potrs(tr, a):
        u = en(a[0], UP); n = tr.idx(a[1]); nrhs = tr.idx(a[2]); lda = tr.idx(a[4]); ldb = tr.idx(a[6])
        an, _ = win_arg(tr, a[3]); bn, bs = win_arg(tr, a[5])
        return f"{{ {prec}potrs({u}, {n}, {nrhs}, {an}, {lda}, {bn}, {ldb})?; {rn(a[7][1])} = 0; }}"
    def sytrs(name):
        def f(tr, a):
            u = en(a[0], UP); n = tr.idx(a[1]); nrhs = tr.idx(a[2]); lda = tr.idx(a[4]); ldb = tr.idx(a[7])
            an, _ = win_arg(tr, a[3]); pn, _ = win_arg(tr, a[5]); bn, bs = win_arg(tr, a[6])
            return f"{{ {prec}{name}({u}, {n}, {nrhs}, {an}, {lda}, {pn}, {bn}, {ldb})?; {rn(a[8][1])} = 0; }}"
        return f
    def xerbla(tr, a):
        inf = tr._ex(a[1])
        return f"return Err(LapackError::invalid_argument({inf}, \"invalid argument\"));"
    def flat_win(tr, x):
        """(array name, 0-based flat offset expr) of an actual argument"""
        if x[0] == 'var':
            return rn(x[1]).lower(), '0'
        ix = [tr.idx(i_) for i_ in x[2]]
        nm = rn(x[1]).lower()
        if len(ix) == 1:
            return nm, f'({ix[0]} - 1)'
        return nm, f'({ix[0]} - 1 + ({ix[1]} - 1) * ({nm}.get_shape()[0] as i32))'
    def laein(tr, a):
        pre, post = [], []
        def vec(x, mut, tag):
            nm, off = flat_win(tr, x)
            pre.append(f'let {tag}_off = {off}; let mut {tag} = vwin({nm}, {tag}_off, {nm}.len() as i32 - {tag}_off);')
            if mut:
                pre.append(f'let {tag}_o = {tag}.clone();')
                post.append(f'vput_({nm}, {tag}_off, {nm}.len() as i32 - {tag}_off, &{tag}, &{tag}_o);')
                tr.mut_arrays.add(nm)
            return tag
        rv = tr._ex(a[0]); ni = tr._ex(a[1])
        n = tr.idx(a[2])
        if not cx:
            # RIGHTV, NOINIT, N, H, LDH, WR, WI, V (real part), V (imag part), B, LDB, WORK, EPS3, SMLNUM, BIGNUM, INFO
            h = vec(a[3], False, 'h_'); vr = vec(a[7], True, 'vr_'); vi = vec(a[8], True, 'vi_'); b = vec(a[9], True, 'b_'); wk = vec(a[11], True, 'wk_')
            call = (f"{prec}laein({rv}, {ni}, ({n}) as usize, {h}.get_data(), ({tr.idx(a[4])}) as usize, {tr.ex(a[5], 'r')}, {tr.ex(a[6], 'r')}, "
                    f"{vr}.get_data_mut(), {vi}.get_data_mut(), {b}.get_data_mut(), ({tr.idx(a[10])}) as usize, {wk}.get_data_mut(), "
                    f"{tr.ex(a[12], 'r')}, {tr.ex(a[13], 'r')}, {tr.ex(a[14], 'r')})")
            info = rn(a[15][1])
        else:
            # RIGHTV, NOINIT, N, H, LDH, W, V, B, LDB, RWORK, EPS3, SMLNUM, INFO
            h = vec(a[3], False, 'h_'); v = vec(a[6], True, 'v_'); b = vec(a[7], True, 'b_'); rw = vec(a[9], True, 'rw_')
            call = (f"{prec}laein({rv}, {ni}, ({n}) as usize, {h}.get_data(), ({tr.idx(a[4])}) as usize, {tr.ex(a[5], 'c')}, "
                    f"{v}.get_data_mut(), {b}.get_data_mut(), ({tr.idx(a[8])}) as usize, {rw}.get_data_mut(), {tr.ex(a[10], 'r')}, {tr.ex(a[11], 'r')})")
            info = rn(a[12][1])
        return '{ ' + ' '.join(pre) + f' {info} = {call}; ' + ' '.join(post) + ' }'
    P = prec.upper()
    A[P + 'LAEIN'] = laein
    A[P + 'LACN2'] = lacn2
    A[P + 'GETRS'] = getrs
    A[P + 'GBTRS'] = gbtrs
    A[P + 'POTRS'] = potrs
    A[P + 'SYTRS'] = sytrs('sytrs')
    A[P + 'HETRS'] = sytrs('hetrs')
    A['XERBLA'] = xerbla
    return A
