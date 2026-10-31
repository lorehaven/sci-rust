SPEC = {
 'larot': ('sdcz', 'Applies a (Givens) rotation to two adjacent rows or columns, with the corner elements held in separate variables.', dict(out_scalars=('XLEFT', 'XRIGHT'))),
 'lahilb': ('sd', 'Generates a scaled Hilbert matrix and its right-hand side with a known exact solution.', dict(drop=(), returns=('INFO',))),
 'lakf2': ('sdcz', 'Forms a matrix of Kronecker products for the generalized Sylvester test problems.', dict()),
 'latm1': ('sdcz', 'Computes the entries of `D(1..n)` as specified by `mode`, `cond` and `irsign`, for the test-matrix generators.', dict()),
}
SPEC.update({
 'latm2': ('sdcz', 'Returns the `(i, j)` entry of a random matrix of the test-matrix generators (`latmr`).', dict(drop=())),
 'latm3': ('sdcz', 'Returns the `(i, j)` entry of a random matrix and its position in the packed storage (`latmr`).', dict(drop=())),
 'latm5': ('sdcz', 'Generates matrices for the generalized eigenvalue test problems (`(A, B)`, `(D, E)`, `(L, R)`).', dict(drop=())),
 'latm7': ('sd', 'Computes the entries of `D(1..rank)` as specified by `mode`, `cond` and `irsign` (`latmt`).', dict()),
 'laror': ('sdcz', 'Pre- and/or post-multiplies an `m` by `n` matrix by a random orthogonal (unitary) matrix.', dict()),
 'large': ('sdcz', 'Pre- and post-multiplies an `n` by `n` general matrix by a random orthogonal (unitary) matrix: `A := U * A * U^H`.', dict()),
 'lagge': ('sdcz', 'Generates a general `m` by `n` matrix with given singular values and bandwidth.', dict()),
 'lagsy': ('sdcz', 'Generates a symmetric matrix with given eigenvalues.', dict()),
 'laghe': ('cz', 'Generates a Hermitian matrix with given eigenvalues.', dict()),
 'latm6': ('sdcz', 'Generates the test matrices for the generalized Sylvester equation, with known eigenvalue condition numbers.', dict()),
 'latme': ('sdcz', 'Generates a nonsymmetric (non-Hermitian) matrix with given eigenvalues.', dict()),
 'latmr': ('sdcz', 'Generates a random matrix with specified structure, sparsity, scaling and storage.', dict()),
 'latms': ('sdcz', 'Generates a random matrix with given singular values or eigenvalues, in the requested storage.', dict()),
 'latmt': ('sdcz', 'Generates a random matrix with given singular values, rank and storage.', dict()),
})

def chars(*names, **kw):
    """Single-character option arguments are passed as `char`."""
    kw['enum_args'] = {n: 'char' for n in names}
    kw['lsame_over'] = {n: ('char',) for n in names}
    return kw

SPEC['laror'] = (SPEC['laror'][0], SPEC['laror'][1], chars('SIDE', 'INIT'))
SPEC['latmr'] = (SPEC['latmr'][0], SPEC['latmr'][1], chars('DIST', 'GRADE', 'PACK', 'PIVTNG', 'RSIGN', 'SYM'))
SPEC['latms'] = (SPEC['latms'][0], SPEC['latms'][1], chars('DIST', 'PACK', 'SYM'))
SPEC['latmt'] = (SPEC['latmt'][0], SPEC['latmt'][1], chars('DIST', 'PACK', 'SYM'))

for _r in ('large', 'lagge', 'lagsy', 'laghe', 'latme'):
    _p, _t, _k = SPEC[_r]
    _k = dict(_k); _k['out_arrays'] = ('WORK', 'ISEED')
    SPEC[_r] = (_p, _t, _k)

SPEC['latme'] = (SPEC['latme'][0], SPEC['latme'][1], chars('DIST', 'RSIGN', 'SIM', 'UPPER', out_arrays=('WORK', 'ISEED')))
SPEC['latm3'] = (SPEC['latm3'][0], SPEC['latm3'][1], dict(drop=(), out_scalars=('ISUB', 'JSUB'), out_arrays=('ISEED',)))
SPEC['latm2'] = (SPEC['latm2'][0], SPEC['latm2'][1], dict(drop=(), out_arrays=('ISEED',)))

# these report generator failures as positive INFO values
for _r in ('latme', 'latmr', 'latms', 'latmt'):
    _p, _t, _k = SPEC[_r]
    _k = dict(_k); _k['drop'] = (); _k['returns'] = ('INFO',)
    SPEC[_r] = (_p, _t, _k)
