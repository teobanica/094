"""Direct computation of the test spaces Y_k(N) of [positive], for small k.

Y_k(N): tensors in (F^N)^{otimes k} fixed by S_N and by the coaction of
F[Z_2*Z_2] on the pairs {1,2}, {3,4}, the other points being fixed. In the
basis f_1=e_1+e_2, f_2=e_1-e_2, f_3=e_3+e_4, f_4=e_3-e_4 the coaction is a
grading, with f_2 in degree g and f_4 in degree h, and fixed means supported on
the words of trivial degree in the free product. By S_N-invariance one pair of
pairs suffices.
"""
import sys
from itertools import product
import numpy as np
from linalg import rank


def set_partitions(k, maxblocks):
    out = []
    def rec(w, m):
        if len(w) == k:
            out.append(tuple(w)); return
        for a in range(min(m + 1, maxblocks)):
            rec(w + [a], max(m, a + 1))
    rec([], 0)
    return out


def noncrossing(w):
    n = len(w)
    for i in range(n):
        for j in range(i + 1, n):
            for a in range(j + 1, n):
                for b in range(a + 1, n):
                    if w[i] == w[a] and w[j] == w[b] and w[i] != w[j]:
                        return False
    return True


def trivial_degree(word):
    stack = []
    for x in word:
        if x == 1 or x == 3:          # f_2 -> g, f_4 -> h (0-based letters)
            if stack and stack[-1] == x:
                stack.pop()
            else:
                stack.append(x)
    return not stack


def test_space_dimension(N, k, p):
    parts = set_partitions(k, N)
    # exact kernel indicators: words whose kernel is pi
    words = list(product(range(N), repeat=k))
    inv2 = pow(2, p - 2, p)
    # change of basis on one leg: e -> f coefficients, A[e][f]
    A = np.zeros((N, N), dtype=np.int64)
    A[0, 0] = A[0, 1] = A[1, 0] = inv2; A[1, 1] = (-inv2) % p
    A[2, 2] = A[2, 3] = A[3, 2] = inv2; A[3, 3] = (-inv2) % p
    for i in range(4, N):
        A[i, i] = 1
    bad = [w for w in product(range(N), repeat=k) if not trivial_degree(w)]
    cols = []
    for pi in parts:
        T = np.zeros((N,) * k, dtype=np.int64)
        for w in words:
            lab = {}
            ker = tuple(lab.setdefault(x, len(lab)) for x in w)
            if ker == pi:
                T[w] = 1
        # transform each leg
        for ax in range(k):
            T = np.tensordot(A.T, T, axes=([1], [ax])) % p
            T = np.moveaxis(T, 0, ax)
        cols.append(np.array([T[w] for w in bad], dtype=np.int64) % p)
    Mtx = np.array(cols).T
    return len(parts) - rank(Mtx, p), sum(1 for pi in set_partitions(k, k) if noncrossing(pi))


if __name__ == "__main__":
    for N, top in [(4, 6), (5, 6)]:
        for p in (3, 7, 11, 13):
            dims = [test_space_dimension(N, k, p) for k in range(1, top + 1)]
            print(f"N={N} p={p}: (dim Y_k, Catalan) = {dims}", flush=True)
