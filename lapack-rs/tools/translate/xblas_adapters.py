from autocall import tr_rn

def xblas_adapters(p):
    """CALL BLAS_xGEMV_X / GEMV2 / GBMV / GBMV2 / SYMV / SYMV2 / HEMV / HEMV2 -> crate::xblas."""
    P = p.upper()
    R = 'f32' if p in 'sc' else 'f64'
    T = f'Complex<{R}>' if p in 'cz' else R

    def sl(tr, a, mut=False):
        nm = tr_rn(a[1])
        if a[0] == 'var':
            off = '0'
        else:
            ix = [tr.idx(x) for x in a[2]]
            off = f'({ix[0]} - 1)' if len(ix) == 1 else f'({ix[0]} - 1 + ({ix[1]} - 1) * ({nm}.get_shape()[0] as i32))'
        if mut:
            tr.mut_arrays.add(nm)
            return f'&mut {nm}.get_data_mut()[({off}) as usize..]'
        return f'&{nm}.get_data()[({off}) as usize..]'

    def sc(tr, a):
        return f'({tr._ex(a)}) as {T}' if False else tr._ex(a)

    def make(fam, two):
        def f(tr, a):
            i = 0
            out = []
            if fam in ('gemv', 'gbmv'):
                out.append(f'blas_trans_({tr.idx(a[0])})'); i = 1
                m_, n_ = tr.idx(a[1]), tr.idx(a[2]); i = 3
                out += [m_, n_]
                if fam == 'gbmv':
                    out += [tr.idx(a[3]), tr.idx(a[4])]; i = 5
            else:
                out.append(f'blas_uplo_({tr.idx(a[0])})'); i = 1
                out.append(tr.idx(a[1])); i = 2
            out.append(sc(tr, a[i])); i += 1                 # alpha
            out.append(sl(tr, a[i])); i += 1                 # A
            out.append(tr.idx(a[i])); i += 1                 # LDA
            out.append(sl(tr, a[i])); i += 1                 # X / head
            if two:
                out.append(sl(tr, a[i])); i += 1             # tail
            out.append(tr.idx(a[i])); i += 1                 # INCX
            out.append(sc(tr, a[i])); i += 1                 # beta
            out.append(sl(tr, a[i], True)); i += 1           # Y
            out.append(tr.idx(a[i]))                         # INCY (PREC dropped)
            name = fam + ('2' if two else '') + '_x'
            return '{ ' + f'crate::xblas::{name}::<{T}>(' + ', '.join(out) + ')?; }'
        return f
    def amv(fam):
        def f(tr, a):
            nm = lambda x: tr_rn(x[1])
            def off_(x):
                if x[0] == 'var':
                    return '0'
                ix = [tr.idx(y) for y in x[2]]
                return f'({ix[0]} - 1)' if len(ix) == 1 else f'({ix[0]} - 1 + ({ix[1]} - 1) * ({nm(x)}.get_shape()[0] as i32))'
            if fam == 'ge':
                head, i = [f'blas_trans_({tr.idx(a[0])})', tr.idx(a[1]), tr.idx(a[2])], 3
            elif fam == 'gb':
                head, i = [f'blas_trans_({tr.idx(a[0])})'] + [tr.idx(a[k]) for k in (1, 2, 3, 4)], 5
            else:
                head, i = [f'blas_uplo_({tr.idx(a[0])})', tr.idx(a[1])], 2
            alpha = tr._ex(a[i]); A, lda, X, incx, beta, Y, incy = a[i+1], a[i+2], a[i+3], a[i+4], a[i+5], a[i+6], a[i+7]
            tr.mut_arrays.add(nm(Y))
            pre = (f'let ldw_ = ({tr.idx(lda)}).max(1); let oa_ = {off_(A)}; let wa_ = mwin({nm(A)}, oa_, ldw_, (({nm(A)}.len() as i32 - oa_).max(1) + ldw_ - 1) / ldw_); '
                   f'let ox_ = {off_(X)}; let wx_ = vwin({nm(X)}, ox_, {nm(X)}.len() as i32 - ox_); '
                   f'let oy_ = {off_(Y)}; let ny_ = {nm(Y)}.len() as i32 - oy_; let mut wy_ = vwin({nm(Y)}, oy_, ny_); let wyo_ = wy_.clone(); ')
            call = f'{P[0].lower()}la_{fam}amv(' + ', '.join(head + [alpha, '&wa_', 'ldw_', '&wx_', tr.idx(incx), tr._ex(beta), '&mut wy_', tr.idx(incy)]) + ')?; '
            return '{ ' + pre + call + f'vput_({nm(Y)}, oy_, ny_, &wy_, &wyo_); ' + '}'
        return f
    d = {}
    for fam in ('ge', 'gb', 'sy') + (('he',) if p in 'cz' else ()):
        d[f'{P}LA_{fam.upper()}AMV'] = amv(fam)
    for fam in ('gemv', 'gbmv', 'symv') + (('hemv',) if p in 'cz' else ()):
        for two in (False, True):
            d[f'BLAS_{P}{fam.upper()}{"2" if two else ""}_X'] = make(fam, two)
    return d


def laq_adapters(p):
    """`CALL xLAQxx(..., EQUED)`: the Rust routines return the applied scaling instead."""
    from autocall import AutoCall
    P = p.upper()
    def make(nm):
        def f(tr, args):
            ac = AutoCall(tr, p)
            pre, call, post, info_f, rret = ac.build(nm, args)
            body = '; '.join(pre) + '; ' if pre else ''
            return '{ ' + body + f'equed = {call}; ' + ' '.join(post) + ' }'
        return f
    d = {}
    for f in ('LAQGE', 'LAQGB', 'LAQSY') + (('LAQHE',) if p in 'cz' else ()):
        d[P + f] = make(P + f)
    return d
