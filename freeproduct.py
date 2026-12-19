"""Common fixed tensors of the free product tests F(S_D) * F(S_B) on F^N.

D is a pair of points and B its complement. The test coacts on F^N through the
block diagonal magic matrix diag(u_D, u_B), with u_D the magic matrix of S_D
and u_B that of S_B, placed in the 2 free factors. We compute the fixed tensors
in X_k = (F^N)^{tensor k} directly from the definition, using normal forms in the free
product: with A0 = F p_s in F(S_D) and B0 = span{p_g : g != e} in F(S_B),
both non-unital subalgebras complementing the unit, the alternating words in
the basis letters form a basis of the free product. The fixed tensors are then
intersected over all pairs D, and compared with the noncrossing span.
"""

import sys
from itertools import permutations, product, combinations
import numpy as np
from linalg import kernel, rank


def set_partitions(k):
    if k == 0:
        yield []
        return
    for part in set_partitions(k - 1):
        for b in range(len(part)):
            yield part[:b] + [part[b] + [k - 1]] + part[b + 1:]
        yield part + [[k - 1]]


def noncrossing(part):
    for a, b in combinations(part, 2):
        for x, y in combinations(sorted(a), 2):
            for z in b:
                for w in b:
                    if x < z < y < w or z < x < w < y:
                        return False
    return True


def nc_vectors(N, k):
    vecs = []
    for part in set_partitions(k):
        if not noncrossing(part):
            continue
        v = np.zeros((N,) * k, dtype=np.int64)
        for vals in product(range(N), repeat=len(part)):
            idx = [0] * k
            for blk, val in zip(part, vals):
                for t in blk:
                    idx[t] = val
            v[tuple(idx)] = 1
        vecs.append(v.ravel())
    return np.array(vecs)


class Test:
    """The block coaction of F(S_D) * F(S_B), with D = {0, 1}."""

    def __init__(self, N, p):
        self.N, self.p = N, p
        self.D, self.B = (0, 1), tuple(range(2, N))
        self.GB = [dict(zip(self.B, g)) for g in permutations(self.B)]
        self.GD = [dict(zip(self.D, g)) for g in permutations(self.D)]
        # identity first in both lists
        assert all(g[i] == i for g in (self.GB[0], self.GD[0]) for i in g)

    def run(self, kind, pairs):
        """Centered decomposition of a product of entries u_ij in one factor.

        Returns (scalar, {letter: coeff}), letters ('A', 1) or ('B', g), g >= 1.
        """
        G = self.GD if kind == 'A' else self.GB
        S = [all(g[j] == i for i, j in pairs) for g in G]
        c = 1 if S[0] else 0
        return c, {(kind, g): (1 if S[g] else 0) - c for g in range(1, len(G)) if (1 if S[g] else 0) - c}

    def entry(self, I, J):
        """Normal form of u_{i1 j1} ... u_{ik jk} as {word: coeff}."""
        runs, cur, kind = [], [], None
        for i, j in zip(I, J):
            k = 'A' if i in self.D else 'B'
            if k != kind and cur:
                runs.append((kind, cur)); cur = []
            kind = k
            cur.append((i, j))
        if cur:
            runs.append((kind, cur))
        words = {(): 1}
        for kind, pairs in runs:
            c, cent = self.run(kind, pairs)
            new = {}
            for w, a in words.items():
                if c:
                    new[w] = (new.get(w, 0) + a * c) % self.p
                if w and w[-1][0] == kind:
                    # letter times centered element: p_h p_g = delta_{gh} p_h
                    b = cent.get(w[-1], 0)
                    if b:
                        new[w] = (new.get(w, 0) + a * b) % self.p
                else:
                    for letter, b in cent.items():
                        nw = w + (letter,)
                        new[nw] = (new.get(nw, 0) + a * b) % self.p
            words = {w: a for w, a in new.items() if a}
        return words

    def fixed(self, k):
        """Basis of the fixed tensors in X_k, as rows of length N^k."""
        N, p = self.N, self.p
        out = []
        for pattern in product('AB', repeat=k):
            ranges = [self.D if t == 'A' else self.B for t in pattern]
            idx = list(product(*ranges))
            pos = {I: n for n, I in enumerate(idx)}
            rows = {}
            for I in idx:
                key = (I, ())
                rows.setdefault(key, np.zeros(len(idx), dtype=np.int64))[pos[I]] -= 1
                for J in idx:
                    for w, a in self.entry(I, J).items():
                        rows.setdefault((I, w), np.zeros(len(idx), dtype=np.int64))[pos[J]] += a
            M = np.array(list(rows.values())) % p
            for v in kernel(M, p).T:
                full = np.zeros((N,) * k, dtype=np.int64)
                for n, I in enumerate(idx):
                    full[I] = v[n]
                out.append(full.ravel() % p)
        return np.array(out).reshape(-1, N ** k)


def relabel(vecs, N, k, sigma):
    """Apply the point permutation sigma to tensors of degree k."""
    out = np.zeros_like(vecs)
    for I in product(range(N), repeat=k):
        a = np.ravel_multi_index(I, (N,) * k)
        b = np.ravel_multi_index(tuple(sigma[i] for i in I), (N,) * k)
        out[:, b] = vecs[:, a]
    return out


def intersect(V, W, p):
    """Rows spanning the intersection of the row spaces of V and W."""
    K = kernel(np.vstack([V, (-W) % p]).T % p, p).T
    if len(K) == 0:
        return np.zeros((0, V.shape[1]), dtype=np.int64)
    return (K[:, :len(V)] @ V) % p


def common_fixed(N, k, p):
    T = Test(N, p)
    F0 = T.fixed(k)
    single = rank(F0, p)
    V = F0
    for D in combinations(range(N), 2):
        if D == (0, 1):
            continue
        rest = [i for i in range(N) if i not in D]
        sigma = dict(zip([0, 1] + list(range(2, N)), list(D) + rest))
        V = intersect(V, relabel(F0, N, k, sigma), p)
    common = rank(V, p)
    NC = nc_vectors(N, k) % p
    nc = rank(NC, p)
    inside = rank(np.vstack([V, NC]) % p, p) == common
    return single, common, nc, inside


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    cases = [(5, 7, 5), (6, 7, 4), (5, 1000003, 5)]
    for N, p, top in cases:
        for k in range(1, top + 1):
            single, common, nc, inside = common_fixed(N, k, p)
            assert inside and common == nc == [1, 1, 2, 5, 14, 42][k], (N, p, k)
            print(f"N={N} p={p} k={k}: one test {single}, all tests {common}, noncrossing {nc}", flush=True)
