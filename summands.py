"""Indecomposable summands of u^{otimes n} for S_N^+ over F_p, by direct linear algebra.

For each listed case the T_pi with pi in NC(2n) are a basis of the endomorphism
algebra. Random elements are used only to search for a splitting. We check that
the resulting projections belong to this algebra and that every corner remains
local over an algebraic closure, before comparing with the tilting prediction.
"""

import sys
from itertools import product
import numpy as np
import sympy as sp
from linalg import rref, kernel, inverse, solve, charpoly, poly_eval
from tilting import multiplicities, dimension, U, support
from math import comb


def nc_partitions(k):
    """Noncrossing partitions of k points, as restricted growth words."""
    out = []
    def rec(w):
        if len(w) == k:
            out.append(tuple(w))
            return
        for a in range(max(w, default=-1) + 2):
            w2 = w + [a]
            if not crossing(w2):
                rec(w2)
    rec([])
    return out


def crossing(w):
    n = len(w)
    last = n - 1
    for i in range(n):
        for j in range(i + 1, n):
            if w[i] == w[j]:
                continue
            for h in range(j + 1, n):
                if w[h] == w[i]:
                    for t in range(h + 1, n):
                        if w[t] == w[j]:
                            return True
    return False


def partition_map(w, N, n):
    """T_pi on (F^N)^{otimes n}: entry 1 at output i, input j when (j_n..j_1, i_1..i_n) is constant on blocks."""
    D = N ** n
    indices = np.array(list(product(range(N), repeat=n)), dtype=np.int64).T
    # Reading input coordinates in reverse puts all 2n endpoints in cyclic order.
    endpoints = [a[None, :] for a in indices[::-1]] + [a[:, None] for a in indices]
    T = np.ones((D, D), dtype=np.int64)
    for k, block in enumerate(w):
        j = w.index(block)
        if j != k:
            T *= endpoints[k] == endpoints[j]
    return T


def factor_mod(coeffs, p):
    x = sp.Symbol("x")
    poly = sp.Poly([int(c) for c in coeffs], x, modulus=p)
    return [(f.all_coeffs(), e) for f, e in poly.factor_list()[1]]


def split_local(W, L, basis, p):
    """Certify a local corner with residue field F_p. Here L W = I.

    A vector space basis is I and lifts X_i of a basis modulo scalars. Find
    scalars c_i for which the matrices X_i - c_i I have all sufficiently long
    products zero. Their span is then a nilpotent ideal of codimension one:
    products belong to the nilpotent algebra they generate, which cannot
    contain I. This argument also works after extending the field.
    """
    d = W.shape[1]
    I = np.eye(d, dtype=np.int64)
    C = np.array([(L @ B @ W) % p for B in basis])
    # Project along the identity matrix by removing the upper left entry.
    C = (C - C[:, :1, :1] * I) % p
    rows, _ = rref(C.reshape(len(C), d*d), p)
    r = len(rows) + 1
    if r == 1:
        return True
    generators = []
    for row in rows:
        X = row.reshape(d, d)
        # Nilpotent elements in an r-dimensional algebra have r-th power zero.
        for c in range(p):
            Y = (X - c*I) % p
            power = Y
            for _ in range(r-1):
                power = (power @ Y) % p
            if not np.any(power):
                generators.append(Y)
                break
        else:
            return False
    if r == 2:                        # scalar plus one square-zero generator
        return True
    # Compute the joint images of all products of each length, on F_p^d.
    image = I
    for _ in range(r):
        vectors = np.hstack([(Y @ image) % p for Y in generators])
        rows, _ = rref(vectors.T, p)
        if not len(rows):
            return True
        image = rows.T
    return False


def certify_projections(done, basis, p):
    """Verify a direct sum and membership of all its projections in the algebra."""
    Q = np.hstack(done)
    assert Q.shape == basis[0].shape
    Qi = inverse(Q, p)
    assert np.array_equal((Q @ Qi) % p, np.eye(len(Q), dtype=np.int64))
    projections = []
    offset = 0
    for W in done:
        L = Qi[offset:offset+W.shape[1]]
        projections.append(((W @ L) % p).ravel())
        offset += W.shape[1]
    # The basis entries are zero or one. Repeated equations can be removed.
    A = np.column_stack([B.ravel() for B in basis])
    P = np.column_stack(projections)
    _, keep, back = np.unique(np.packbits(A, axis=1), axis=0,
                              return_index=True, return_inverse=True)
    assert np.array_equal(P[keep][back.ravel()], P)
    coeff = solve(A[keep], P[keep], p)
    assert np.array_equal((A[keep] @ coeff) % p, P[keep])


def decompose(basis, p, rng, tries=80):
    """Split the identity of (F_p^D) into indecomposable summands for the algebra spanned by basis."""
    D = basis[0].shape[0]
    pieces = [np.eye(D, dtype=np.int64)]          # column bases of the summands
    done = []
    while pieces:
        W = pieces.pop()
        others = pieces + done
        # projection onto W along the other summands
        Q = np.hstack([W] + others) if others else W
        Qi = inverse(Q, p)
        L = Qi[:W.shape[1]]
        split = False
        for attempt in range(tries):
            if attempt == 5 and split_local(W, L, basis, p):
                break
            a = sum(int(c) * B for c, B in zip(rng.integers(0, p, len(basis)), basis)) % p
            bW = (L @ a @ W) % p           # compression of a to the corner
            facs = factor_mod(charpoly(bW, p), p)
            if len(facs) > 1:
                for f, mult in facs:
                    # A power at least the multiplicity isolates the primary space.
                    P = poly_eval(f, bW, p)
                    for _ in range((mult-1).bit_length()):
                        P = (P @ P) % p
                    pieces.append((W @ kernel(P, p)) % p)
                split = True
                break
        if not split:
            if not split_local(W, L, basis, p):
                raise RuntimeError("Corner not certified local. Increase splitting attempts.")
            done.append(W)
    certify_projections(done, basis, p)
    return sorted((W.shape[1] for W in done), reverse=True)


def quantum_characteristic(N, p):
    """Least l >= 2 with U_{l-1}(d) = 0 in F, where d^2 = N and N != 0 modulo p.
    U_{2k}(d) is a polynomial in N, and U_{2k+1}(d) is d times a polynomial in N."""
    even = [1, N - 1]          # U_0, U_2
    odd = [1, N - 2]           # U_1 / d, U_3 / d
    m = 1
    while True:
        k = m // 2
        while len(even) <= k + 1:
            even.append((N - 2) * even[-1] - even[-2])
            odd.append((N - 2) * odd[-1] - odd[-2])
        if (odd[k] if m % 2 else even[k]) % p == 0:
            return m + 1
        m += 1


def predicted(N, p, n):
    if N % p == 0:
        # X^n = X tensor (2 + W)^(n-1). Labels now refer to ordinary SL_2.
        mult = {}
        for r in range(n):
            factor = comb(n-1, r) * 2**(n-1-r)
            for j, k in multiplicities(r, p, p).items():
                mult[j] = mult.get(j, 0) + factor*k
        dims = []
        for j, k in mult.items():
            size = N * sum(U(w-1, N-2) for w in support(j+1, p, p))
            dims += [size] * k
        return 2, mult, sorted(dims, reverse=True)
    l = quantum_characteristic(N, p)
    mult = multiplicities(2 * n, l, p)
    dims = []
    for j, c in mult.items():
        dims += [dimension(j, N, l, p)] * c
    return l, mult, sorted(dims, reverse=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    rng = np.random.default_rng(2026)
    cases = [(5, 11, 2), (5, 11, 3), (4, 3, 2), (4, 3, 3),
             (4, 5, 3), (4, 7, 3), (6, 19, 3), (5, 2, 3),
             (5, 11, 1), (4, 5, 2), (4, 7, 2),
             (4, 2, 2), (4, 2, 3), (5, 5, 3), (6, 3, 3), (6, 2, 3)]
    if len(sys.argv) > 1:
        cases = [tuple(int(t) for t in sys.argv[1:4])]
    for N, p, n in cases:
        if N < 4 or p < 2 or not sp.isprime(p) or n < 1:
            raise ValueError("Expected N >= 4, prime p, and n >= 1.")
        basis = [partition_map(w, N, n) for w in nc_partitions(2 * n)]
        found = decompose(basis, p, rng)
        l, mult, dims = predicted(N, p, n)
        assert found == dims, (found, dims)
        print(f"N={N}, p={p}, n={n}: l={l}, tilting labels {mult}, certified summand dimensions {found}")
