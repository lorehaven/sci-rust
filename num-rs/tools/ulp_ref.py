#!/usr/bin/env python3
"""Writes mpmath reference values for the ulp sweeps of the vecmath kernels.

usage: ulp_ref.py FUNC LO HI COUNT OUT [log]

Each line of OUT holds three 16-digit hex words: the bits of x, of hi = round(f(x)), and of lo = round(f(x) - hi), so that a
test can measure the error of a result exactly, (got - hi - lo) / ulp(hi), without its own rounding of the reference.
The points are LO and HI, then COUNT-2 spread over [LO, HI] evenly (or geometrically with `log`) from a fixed generator.
The Rust side is the ignored test `sweep_against_mpmath` in vecmath.rs, which reads OUT from `NUM_RS_ULP_REF`.
"""
import random
import struct
import sys

import mpmath

mpmath.mp.prec = 200


def bits(v):
    return struct.pack(">d", v).hex()


def main():
    func, lo, hi, count, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    geometric = len(sys.argv) > 6 and sys.argv[6] == "log"
    f = getattr(mpmath, func)
    rng = random.Random(12345)
    xs = [lo, hi]
    for _ in range(count - 2):
        u = rng.random()
        xs.append(lo * (hi / lo) ** u if geometric else lo + u * (hi - lo))
    with open(out, "w") as fh:
        for x in xs:
            v = f(mpmath.mpf(x))
            h = float(v)
            l = float(v - mpmath.mpf(h))
            fh.write(f"{bits(x)} {bits(h)} {bits(l)}\n")


main()
