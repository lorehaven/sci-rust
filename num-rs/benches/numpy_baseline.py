#!/usr/bin/env python3
"""Times in NumPy the operations that benches/arrays.rs times in num-rs, on the same inputs (microseconds, median)."""
import timeit

import numpy as np


def matrix(n):
    i, j = np.indices((n, n))
    base = ((i * 31 + j * 17) % 23) / 23.0 - 0.5
    return np.where(i == j, base + n, base)


def vector(n):
    return ((np.arange(n) * 7) % 13).astype(float) - 6.0


def sym(n):
    m = matrix(n)
    return m + m.T


def median_us(fn, repeat=15):
    fn()
    runs = timeit.repeat(fn, number=1, repeat=repeat)
    return sorted(runs)[len(runs) // 2] * 1e6


CASES = []
for n in (64, 256, 512):
    a, b = matrix(n), matrix(n)
    CASES.append((f"matmul {n}", lambda a=a, b=b: a @ b))
for n in (128, 512):
    a, b = matrix(n), vector(n)
    CASES.append((f"solve {n}", lambda a=a, b=b: np.linalg.solve(a, b)))
a256, a128, s256, v = matrix(256), matrix(128), sym(256), vector(1_000_000)
CASES += [
    ("inv 256", lambda: np.linalg.inv(a256)),
    ("det 256", lambda: np.linalg.det(a256)),
    ("svd 128", lambda: np.linalg.svd(a128, full_matrices=False)),
    ("eig 128", lambda: np.linalg.eig(a128)),
    ("qr 256", lambda: np.linalg.qr(a256)),
    ("eigh 256", lambda: np.linalg.eigh(s256)),
    ("sum 1e6", lambda: v.sum()),
    ("mean 1e6", lambda: v.mean()),
    ("cumsum 1e6", lambda: v.cumsum()),
    ("sort 1e6", lambda: np.sort(v)),
    ("add 1e6", lambda: v + v),
    ("sin 1e6", lambda: np.sin(v)),
    ("transpose copy 256", lambda: a256.T.copy()),
    ("sum axis0 256", lambda: a256.sum(axis=0)),
    ("einsum ij,jk->ik 128", lambda: np.einsum("ij,jk->ik", a128, a128)),
    ("dot vectors 1e6", lambda: np.dot(v, v)),
]

for name, fn in CASES:
    print(f"{name}\t{median_us(fn):.1f}")
