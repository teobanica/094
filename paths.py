"""Paths on the graph of pairs: the tensors d_{E_1} x ... x d_{E_n}, with consecutive pairs disjoint.

Here d_E = e_i - e_j for E = {i,j}. We check that they span K_n, of dimension h_n(N),
for N >= 5, and that those with E_1 disjoint from a given pair D span T_D(n),
the tensors of K_n supported off D in the first position.
"""
from itertools import combinations, product
import numpy as np
from linalg import rank
from extend import h


def path_tensors(N, n, first_avoid=()):
    pairs = list(combinations(range(N), 2))
    def rec(prefix):
        if len(prefix) == n:
            yield prefix
            return
        for E in pairs:
            if prefix and set(E) & set(prefix[-1]):
                continue
            if not prefix and set(E) & set(first_avoid):
                continue
            yield from rec(prefix + [E])
    for path in rec([]):
        T = np.zeros((N,) * n, dtype=np.int64)
        for signs in product((0, 1), repeat=n):
            idx = tuple(E[s] for E, s in zip(path, signs))
            T[idx] += (-1) ** sum(signs)
        yield T.ravel()


def kernel_dimension(N, n, p, first_avoid=()):
    """dim of K_n, or of T_D(n), by imposing the contractions directly."""
    rows = []
    words = list(product(range(N), repeat=n))
    pos = {w: i for i, w in enumerate(words)}
    for t in range(n):
        groups = {}
        for w in words:
            groups.setdefault(w[:t] + w[t+1:], []).append(pos[w])
        for cols in groups.values():
            r = np.zeros(len(words), dtype=np.int64); r[cols] = 1; rows.append(r)
    for t in range(n - 1):
        for w in words:
            if w[t] == w[t + 1]:
                r = np.zeros(len(words), dtype=np.int64); r[pos[w]] = 1; rows.append(r)
    for w in words:
        if w[0] in first_avoid:
            r = np.zeros(len(words), dtype=np.int64); r[pos[w]] = 1; rows.append(r)
    return len(words) - rank(np.array(rows), p)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    for N, top in [(5, 4), (6, 3), (7, 3)]:
        for p in (2, 3, 5, 7):
            for n in range(1, top + 1):
                span = rank(np.array(list(path_tensors(N, n))) % p, p)
                assert span == kernel_dimension(N, n, p) == h(n, N), (N, p, n)
                spanD = rank(np.array(list(path_tensors(N, n, (0, 1)))) % p, p)
                assert spanD == kernel_dimension(N, n, p, (0, 1)), (N, p, n, spanD)
            print(f"N={N} p={p}: paths span K_n and T_D(n) for n <= {top}, dim K_n = {[h(n, N) for n in range(1, top + 1)]}")
