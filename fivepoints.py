"""The 5-point test spaces Y_k(5) modulo the noncrossing vectors, by slices.

A tensor in Y_k(5) is S_5-invariant, so it is given by coefficients c_pi on the
partitions pi of k points into at most 5 blocks (the kernels of the words). Its
slice at a set S of positions, where the letter 5 is placed, is a tensor on the
letters 1,2,3,4, fixed by the tests there, hence a noncrossing combination by
the case N=4 of [positive]. Subtracting the noncrossing combination given by the
slice at S = empty, we are left with coefficients c on the partitions into exactly
5 blocks, subject to: for each S, the function tau -> c(tau + S) on the 4-block
partitions tau of the m = k-|S| other positions lies in V_m, the 4-block
coordinates of the noncrossing combinations on 4 letters which vanish on the
words with at most 3 letters. We impose these conditions for |S| >= 2 only (|S| >= 1 at k = 5), by
sparse elimination, and check that they already force c = 0, so that Y_k(5) is
spanned by the noncrossing vectors.

Usage: python3 -B fivepoints.py            (k <= 9 for p = 3, 7, 11, 13)
       python3 -B fivepoints.py --full     (k <= 10 for all odd p < 100 and p = 1000003,
                                            about 30 minutes)
"""

import sys
import time
from itertools import combinations
import numpy as np
from sympy import primerange
from linalg import kernel, rank
from fields import Field
from sparse import span_rank


def set_partitions(m, maxblocks, exact=None):
    out = []
    def rec(w, b):
        if len(w) == m:
            if exact is None or b == exact:
                out.append(tuple(w))
            return
        for a in range(min(b + 1, maxblocks)):
            rec(w + [a], max(b, a + 1))
    rec([], 0)
    return out


def noncrossing(w):
    n = len(w)
    for i in range(n):
        for j in range(i + 1, n):
            if w[i] == w[j]:
                continue
            for a in range(j + 1, n):
                if w[a] == w[i]:
                    for b in range(a + 1, n):
                        if w[b] == w[j]:
                            return False
    return True


def refinement_matrix(rows, cols):
    """Z[tau, sigma] = 1 if sigma refines tau."""
    T = np.array(rows, dtype=np.int64)
    Z = np.zeros((len(rows), len(cols)), dtype=np.int64)
    for c, s in enumerate(cols):
        ok = np.ones(len(rows), dtype=bool)
        prev = {}
        for i, x in enumerate(s):
            if x in prev:
                ok &= T[:, prev[x]] == T[:, i]
            prev[x] = i
        Z[:, c] = ok
    return Z


def slice_space(m, p):
    """The 4-block partitions of m points, dim V_m, and the rows of an annihilator of V_m."""
    nc = [s for s in set_partitions(m, m) if noncrossing(s)]
    small = set_partitions(m, 3)
    four = set_partitions(m, 4, exact=4)
    A = kernel(refinement_matrix(small, nc), p)        # combinations vanishing on <= 3 letters
    V = (refinement_matrix(four, nc) @ A) % p          # their 4-block coordinates
    d = rank(V, p) if V.shape[1] else 0
    return four, d, kernel(V.T, p).T


def canonical(labels):
    names = {}
    return tuple(names.setdefault(x, len(names)) for x in labels)


def extra_dimension(k, p, spaces):
    """Dimension of Y_k(5) modulo the noncrossing vectors, using the slices with |S| >= 2 (|S| >= 1 for k = 5)."""
    K = Field(p)
    unknowns = set_partitions(k, 5, exact=5)
    index = {u: i for i, u in enumerate(unknowns)}
    def rows():
        lowest = 2 if k >= 6 else 1                    # |S| >= 2 suffices from k = 6 on
        for s in range(k - 4, lowest - 1, -1):          # small slices first
            four, d, Ann = spaces[k - s]
            for S in combinations(range(k), s):
                comp = [t for t in range(k) if t not in S]
                cols = []
                for tau in four:
                    lab = [None] * k
                    for t, x in zip(comp, tau):
                        lab[t] = x
                    for t in S:
                        lab[t] = 4
                    cols.append(index[canonical(lab)])
                for r in Ann:
                    yield {cols[j]: int(v) for j, v in enumerate(r) if v}
    r, _ = span_rank(K, rows())
    return len(unknowns) - r, len(unknowns)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    full = "--full" in sys.argv
    primes = list(primerange(3, 100)) + [1000003] if full else [3, 7, 11, 13]
    top = 10 if full else 9
    for p in primes:
        t0 = time.time()
        spaces = {m: slice_space(m, p) for m in range(4, top - 1)}
        dims = [spaces[m][1] for m in sorted(spaces)]
        assert dims == [0, 1, 10, 64, 336][:len(dims)], dims
        extra = [extra_dimension(k, p, spaces) for k in range(5, top + 1)]
        assert all(e == 0 for e, _ in extra), extra
        print(f"p={p}: dim V_m = {dims} for m=4..{top-2}; Y_k(5) is spanned by the noncrossing vectors "
              f"for k <= {top} (unknowns {[u for _, u in extra]}) [{time.time()-t0:.0f}s]", flush=True)
