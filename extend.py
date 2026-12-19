"""Extension of linear families commuting with noncrossing diagrams, level by level.

A functor Y on the category NC(N) is given by its values on the 4 elementary
maps m, eta, delta, phi of a measured algebra Y_1. A family f_n : Z_n -> Y_n
commuting with all diagrams is the same as a linear functional on the algebra
A(Y,Z) of the paper. We solve the linear equations at each new level n, given
a random solution at the levels below, and check that:

  - the equations are always solvable, so that the family extends,
  - the affine space of solutions has dimension h_n(dim Y_1) h_n(dim Z_1).

Both facts are the content of the extension theorem. Here h_0=1, h_1=M-1 and
h_{n+1}=(M-2)h_n-h_{n-1}. The equations are imposed only for the elementary
insertions and contractions between the levels n-1 and n, which generate all
diagrams through level n. Everything is exact linear algebra over F_p or F_4.
"""

import random
from itertools import product
from fields import Field
from sparse import solve_affine


def h(n, M):
    a, b = 1, M - 1
    for _ in range(n):
        a, b = b, (M - 2) * b - a
    return a


class Functor:
    """Elementary maps of a measured algebra with basis 0..M-1, as sparse dictionaries."""

    def __init__(self, K, M, unit, mult, phi, delta):
        self.K, self.M = K, M
        self.unit = unit      # {i: c}, the vector eta(1)
        self.mult = mult      # {(i,j): {k: c}}
        self.phi = phi        # {i: c}
        self.delta = delta    # {i: {(j,k): c}}

    def insertions(self, n):
        """Elementary maps from level n-1 to level n, as functions word -> {word: c}."""
        maps = []
        for t in range(n):
            maps.append(lambda w, t=t: {w[:t] + (i,) + w[t:]: c for i, c in self.unit.items()})
        for t in range(n - 1):
            maps.append(lambda w, t=t: {w[:t] + jk + w[t+1:]: c
                                        for jk, c in self.delta.get(w[t], {}).items()})
        return maps

    def contractions(self, n):
        """Elementary maps from level n to level n-1."""
        maps = []
        for t in range(n):
            maps.append(lambda w, t=t: ({w[:t] + w[t+1:]: self.phi[w[t]]}
                                        if self.phi.get(w[t]) else {}))
        for t in range(n - 1):
            maps.append(lambda w, t=t: {w[:t] + (k,) + w[t+2:]: c
                                        for k, c in self.mult.get((w[t], w[t+1]), {}).items()})
        return maps


def points(K, N):
    """The algebra F^N with the counting measure."""
    one = K.of_int(1)
    return Functor(K, N, {i: one for i in range(N)}, {(i, i): {i: one} for i in range(N)},
                   {i: one for i in range(N)}, {i: {(i, i): one} for i in range(N)})


def matrices(K, q, d):
    """M_2 = V tensor V with basis (i,j) -> 2i+j, cap J and cup J^{-1}, J = [[0,1],[-q,0]].

    The unit is the cup, the product contracts the middle legs with J,
    the functional is d times the cap, and delta inserts d^{-1} times the cup.
    """
    J = {(0, 1): K.of_int(1), (1, 0): K.neg(q)}
    Jinv = {(0, 1): K.neg(K.inv(q)), (1, 0): K.of_int(1)}
    idx = lambda i, j: 2 * i + j
    unit = {idx(i, j): c for (i, j), c in Jinv.items()}
    mult = {}
    for a, b, c, e in product(range(2), repeat=4):
        if (b, c) in J:
            mult[(idx(a, b), idx(c, e))] = {idx(a, e): J[b, c]}
    phi = {idx(i, j): K.mul(d, c) for (i, j), c in J.items()}
    dinv = K.inv(d)
    delta = {}
    for a, e in product(range(2), repeat=2):
        delta[idx(a, e)] = {(idx(a, b), idx(c, e)): K.mul(dinv, x) for (b, c), x in Jinv.items()}
    return Functor(K, 4, unit, mult, phi, delta)


def back_substitute(K, pivots, unknowns, rng):
    """A random solution: random values on free variables, then the pivots from the top."""
    value = {}
    for v in sorted(unknowns):
        if v not in pivots:
            value[v] = rng.randrange(K.size)
    for v in sorted(pivots):
        row = pivots[v]
        s = row.get(None, 0)
        for u, a in row.items():
            if u is not None and u != v:
                s = K.sub(s, K.mul(a, value[u]))
        value[v] = s
    return value


def extend(Y, Z, f0, top, rng):
    """Extend f_0 = f0 through level top, with f_n : Z_n -> Y_n. Returns the free dimensions."""
    K = Y.K
    f = {((), ()): f0}
    free = []
    for n in range(1, top + 1):
        Ywords = list(product(range(Y.M), repeat=n))
        Zwords = list(product(range(Z.M), repeat=n))
        Yold = list(product(range(Y.M), repeat=n - 1))
        Zold = list(product(range(Z.M), repeat=n - 1))
        var = {}
        for I in Ywords:
            for J in Zwords:
                var[I, J] = len(var)
        rows = []
        # Y(a) f_{n-1} = f_n Z(a) for insertions a : n-1 -> n.
        for Ya, Za in zip(Y.insertions(n), Z.insertions(n)):
            for J0 in Zold:
                lhs = {}
                for I0 in Yold:
                    x = f.get((I0, J0), 0)
                    if x:
                        for I, c in Ya(I0).items():
                            lhs[I] = K.add(lhs.get(I, 0), K.mul(c, x))
                for I in Ywords:
                    row = {None: lhs.get(I, 0)}
                    for J, c in Za(J0).items():
                        row[var[I, J]] = K.add(row.get(var[I, J], 0), c)
                    rows.append(row)
        # Y(c) f_n = f_{n-1} Z(c) for contractions c : n -> n-1.
        for Yc, Zc in zip(Y.contractions(n), Z.contractions(n)):
            images = {}
            for I in Ywords:
                for I0, c in Yc(I).items():
                    images.setdefault(I0, []).append((I, c))
            for J in Zwords:
                rhs = {}
                for J0, c in Zc(J).items():
                    for I0 in Yold:
                        x = f.get((I0, J0), 0)
                        if x:
                            rhs[I0] = K.add(rhs.get(I0, 0), K.mul(x, c))
                for I0 in Yold:
                    row = {None: rhs.get(I0, 0)}
                    for I, c in images.get(I0, []):
                        row[var[I, J]] = K.add(row.get(var[I, J], 0), c)
                    rows.append(row)
        ok, pivots = solve_affine(K, rows)
        assert ok, f"level {n}: the family does not extend"
        dim = len(var) - len(pivots)
        assert dim == h(n, Y.M) * h(n, Z.M), (n, dim)
        free.append(dim)
        value = back_substitute(K, pivots, range(len(var)), rng)
        f = {key: value[i] for key, i in var.items() if value[i]}
    return free


def quantum_parameter(K, N):
    """Some q with (q + 1/q)^2 = N in K, if any."""
    for q in range(1, K.size):
        s = K.add(q, K.inv(q))
        if K.mul(s, s) == K.of_int(N):
            return q
    return None


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    rng = random.Random(2026)
    # Families on F^N, starting from f_0 = 1 and from f_0 = 0, including p | N.
    for N, size, top in [(4, 2, 3), (4, 3, 3), (4, 5, 3), (5, 5, 2), (5, 2, 2),
                         (6, 2, 2), (6, 3, 2), (7, 7, 2), (5, 11, 3)]:
        K = Field(size)
        X = points(K, N)
        for f0 in (1, 0):
            free = extend(X, X, f0, top, rng)
            print(f"F_{size}, N={N}, f_0={f0}: extends through level {top}, free dimensions {free}")
    # Linking families from M_2 with the quantum trace to F^N, starting from f_0 = 1.
    for N, size, top in [(5, 11, 3), (5, 4, 3), (7, 3, 2), (6, 23, 2), (4, 3, 3), (4, 5, 3)]:
        K = Field(size)
        q = quantum_parameter(K, N)
        assert q is not None, (N, size)
        d = K.neg(K.add(q, K.inv(q)))
        free = extend(points(K, N), matrices(K, q, d), 1, top, rng)
        print(f"F_{size}, N={N}, q={q}, d={d}: linking family extends through level {top}, free dimensions {free}")
    # Linking families between F^N and F^N' with N = N' in the field, including p | N.
    for N, N2, size, top in [(4, 6, 2, 3), (6, 9, 3, 2), (5, 10, 5, 2), (4, 7, 3, 2), (5, 7, 2, 2), (7, 14, 7, 2)]:
        K = Field(size)
        assert (N - N2) % K.char == 0
        free = extend(points(K, N), points(K, N2), 1, top, rng)
        print(f"F_{size}, N={N}, N'={N2}: linking family extends through level {top}, free dimensions {free}")
