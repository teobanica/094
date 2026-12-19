"""Simple comodules computed on both sides of the monoidal equivalence.

On the quantum side, V = F^2 with cap J = [[0,1],[-q,0]] and cup J^{-1}. For m = 2j
let K_j be the common kernel of the adjacent caps in V^{otimes m}, and Q_j the
quotient by the cups inserted at adjacent positions. Both are graded by the
number r of letters y. The image of K_j in Q_j is a sum of weight lines, and
its character is the sum of z^{m-2r} over the weights present. Writing this
character in the basis of the characters U_{2i} of the quotients Q_i, and
sending U_{2i} to h_i(N), gives the dimension after transport.

On the permutation side we compute the rank of the dot product restricted to
the common kernel of the contractions in (F^N)^{otimes j}. The two numbers must
agree, for every (N, p, q) with (q+1/q)^2 = N in F_p.
"""

from itertools import product
import numpy as np
from linalg import kernel as nullspace, rank


def h(n, M):
    a, b = 1, M - 1
    for _ in range(n):
        a, b = b, (M - 2) * b - a
    return a


def quantum_weights(q, p, m):
    """Weights r for which the image of K_j in Q_j is nonzero."""
    if m == 0:
        return [0]
    qi = pow(q, p - 2, p)
    J = {(0, 1): 1, (1, 0): (-q) % p}
    cup = {(0, 1): (-qi) % p, (1, 0): 1}
    present = []
    for r in range(m + 1):
        words = [w for w in product((0, 1), repeat=m) if sum(w) == r]
        pos = {w: i for i, w in enumerate(words)}
        # Caps at the m-1 adjacent positions, restricted to weight r.
        lower = [w for w in product((0, 1), repeat=m - 2) if sum(w) == r - 1]
        lpos = {w: i for i, w in enumerate(lower)}
        rows = []
        for t in range(m - 1):
            A = np.zeros((len(lower), len(words)), dtype=np.int64)
            for w in words:
                c = J.get((w[t], w[t + 1]))
                if c:
                    A[lpos[w[:t] + w[t + 2:]], pos[w]] = c
            rows.append(A)
        Kr = nullspace(np.vstack(rows), p) if rows and len(lower) else np.eye(len(words), dtype=np.int64)
        assert Kr.shape[1] == 1, (m, r, Kr.shape)
        # Cups inserted at adjacent positions, in weight r.
        span = []
        for t in range(m - 1):
            for w in lower:
                v = np.zeros(len(words), dtype=np.int64)
                for (a, b), c in cup.items():
                    v[pos[w[:t] + (a, b) + w[t:]]] = c
                span.append(v)
        S = np.array(span, dtype=np.int64).reshape(-1, len(words))
        if rank(np.vstack([S, Kr.T]), p) > rank(S, p):
            present.append(r)
    return present


def transported_dimension(present, m, N):
    mult = {}
    for r in present:
        mult[m - 2 * r] = mult.get(m - 2 * r, 0) + 1
    # character = sum_i c_i U_{2i}, with U_{2i} = z^{2i} + ... + z^{-2i}
    return sum((mult.get(2 * i, 0) - mult.get(2 * i + 2, 0)) * h(i, N) for i in range(m // 2 + 1))


def permutation_rank(N, p, j):
    words = [w for w in product(range(N), repeat=j) if all(a != b for a, b in zip(w, w[1:]))]
    pos = {w: i for i, w in enumerate(words)}
    rows = []
    for t in range(j):
        targets = {}
        for w in words:
            targets.setdefault(w[:t] + w[t + 1:], []).append(pos[w])
        for cols in targets.values():
            v = np.zeros(len(words), dtype=np.int64)
            v[cols] = 1
            rows.append(v)
    B = nullspace(np.array(rows), p) if rows else np.eye(len(words), dtype=np.int64)
    assert B.shape[1] == h(j, N)
    return rank((B.T @ B) % p, p)


def parameters(N, p):
    for q in range(1, p):
        s = (q + pow(q, p - 2, p)) % p
        if (s * s - N) % p == 0:
            return q
    return None


def quantum_characteristic(q, p):
    s = pow(q, 2 * (p - 2), p)          # q^{-2}
    if s == 1:
        return p
    k, t = 1, s
    while t != 1:
        t, k = t * s % p, k + 1
    return k


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    count = 0
    for N, top in [(4, 4), (5, 4), (6, 3), (7, 3), (8, 3)]:
        for p in (3, 5, 7, 11, 13, 19, 23, 29, 31, 41, 59, 71):
            if N % p == 0:
                continue
            q = parameters(N, p)
            if q is None:
                continue
            dims = []
            for j in range(top + 1):
                present = quantum_weights(q, p, 2 * j)
                d = transported_dimension(present, 2 * j, N)
                assert d == permutation_rank(N, p, j), (N, p, q, j, d)
                dims.append(d)
                count += 1
            print(f"N={N} p={p} q={q} l={quantum_characteristic(q, p)}: simple dimensions {dims}")
    print(f"{count} agreements between the 2 sides")
