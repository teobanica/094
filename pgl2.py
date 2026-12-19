"""Quantum automorphisms of (M_2, Tr) against PGL_2, over F_p.

The noncrossing maps of the measured algebra (M_2, Tr) are the functionals
f_pi(X_1,...,X_k) = prod over the blocks of Tr of the ordered product of the X_j.
We check that they are invariant under conjugation and independent, and that the
algebra E_k they span in End(M_2^{otimes k}) has commutant of dimension
dim A(2,2k) = binomial(2k+3,3), the Schur algebra S(2,2k), as Schur-Weyl duality says.
"""

from itertools import product
from math import comb
import numpy as np
from linalg import rank
from fattening import nc_words

UNITS = [(a, b) for a in range(2) for b in range(2)]          # E_ab, index 2a+b


def mat(a, b):
    M = np.zeros((2, 2), dtype=np.int64)
    M[a, b] = 1
    return M


def functional(word, p):
    """f_pi as a vector indexed by k-tuples of matrix units."""
    k = len(word)
    blocks = {}
    for t, b in enumerate(word):
        blocks.setdefault(b, []).append(t)
    vec = np.zeros(4 ** k, dtype=np.int64)
    for idx in product(range(4), repeat=k):
        val = 1
        for B in blocks.values():
            P = np.eye(2, dtype=np.int64)
            for t in B:
                P = P @ mat(*UNITS[idx[t]])
            val *= int(np.trace(P))
            if not val:
                break
        r = 0
        for x in idx:
            r = 4 * r + x
        vec[r] = val % p
    return vec


def conj_matrix(g, p):
    """Matrix of X -> g X g^{-1} on M_2 in the basis E_ab, with g in GL_2(F_p)."""
    a, b, c, d = int(g[0, 0]), int(g[0, 1]), int(g[1, 0]), int(g[1, 1])
    det = (a * d - b * c) % p
    di = pow(det, p - 2, p)
    gi = np.array([[d, -b], [-c, a]], dtype=np.int64) * di % p
    C = np.zeros((4, 4), dtype=np.int64)
    for j, (x, y) in enumerate(UNITS):
        Y = g @ mat(x, y) @ gi % p
        for i, (u, v) in enumerate(UNITS):
            C[i, j] = Y[u, v]
    return C


def kron_power(C, k):
    R = np.eye(1, dtype=np.int64)
    for _ in range(k):
        R = np.kron(R, C)
    return R


def random_g(p, rng):
    while True:
        g = rng.integers(0, p, (2, 2))
        if (g[0, 0] * g[1, 1] - g[0, 1] * g[1, 0]) % p:
            return g


def operators(k, p):
    """The maps of NC(2k) as endomorphisms of M_2^{otimes k}, bent with the trace form.
    The dual basis of E_ab for Tr(XY) is E_ba."""
    dual = [UNITS.index((b, a)) for (a, b) in UNITS]
    ops = []
    for w in nc_words(2 * k):
        f = functional(w, p).reshape([4] * (2 * k))
        T = np.zeros((4 ** k, 4 ** k), dtype=np.int64)
        for x in product(range(4), repeat=k):
            for y in product(range(4), repeat=k):
                val = f[x + y[::-1]]
                if val:
                    out = 0
                    for t in y:
                        out = 4 * out + dual[t]
                    inp = 0
                    for t in x:
                        inp = 4 * inp + t
                    T[out, inp] = val
        ops.append(T % p)
    return ops


def commutant_dimension(ops, p):
    n = ops[0].shape[0]
    rows = []
    for T in ops:
        # X T - T X = 0, unknown X flattened row-major
        rows.append((np.kron(np.eye(n, dtype=np.int64), T.T) - np.kron(T, np.eye(n, dtype=np.int64))) % p)
    return n * n - rank(np.vstack(rows), p)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    for p in (2, 3, 5, 7):
        for k in range(1, 6):
            vecs = [functional(w, p) for w in nc_words(k)]
            for _ in range(3):
                G = kron_power(conj_matrix(random_g(p, rng), p), k)
                for v in vecs:
                    assert np.array_equal(v @ G % p, v)
            r = rank(np.array(vecs), p)
            assert r == len(vecs)
        dims = []
        for k in (1, 2):
            ops = operators(k, p)
            assert rank(np.array([T.flatten() for T in ops]), p) == len(ops)
            dims.append(commutant_dimension(ops, p))
            assert dims[-1] == comb(2 * k + 3, 3)
        print(f"p={p}: noncrossing functionals invariant and independent for k <= 5, "
              f"commutants of dimensions {dims} = dim A(2,2k) for k = 1, 2")
