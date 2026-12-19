"""Finite quantum spaces: measured multimatrix algebras (B, phi_E) over finite fields.

B = sum of M_{n_lam}(F), with phi_E(x) = sum Tr(E_lam^{-1} x_lam) and Tr(E_lam) = 1, so that
m delta = id and phi_E(1) = sum Tr(E_lam^{-1}). We check:

  - functoriality: the maps Y(pi), given block by block by the products followed by
    the coproducts, compose as the noncrossing partitions, with a factor phi_E(1)
    for each erased component;
  - the word quotients have dimensions h_n(dim B);
  - the linking functionals between F^N and B extend, when N = phi_E(1) in F.
"""

import random
from itertools import product
import numpy as np
from fields import Field
from sparse import span_rank
from extend import Functor, points, extend, h


def basis(blocks):
    return [(lam, k, l) for lam, n in enumerate(blocks) for k in range(n) for l in range(n)]


def inverse(K, A):
    n = len(A)
    R = [list(row) + [K.of_int(int(i == j)) for j in range(n)] for i, row in enumerate(A)]
    for c in range(n):
        piv = next(r for r in range(c, n) if R[r][c])
        R[c], R[piv] = R[piv], R[c]
        t = K.inv(R[c][c])
        R[c] = [K.mul(x, t) for x in R[c]]
        for r in range(n):
            if r != c and R[r][c]:
                f = R[r][c]
                R[r] = [K.sub(x, K.mul(f, y)) for x, y in zip(R[r], R[c])]
    return [row[n:] for row in R]


def multimatrix(K, blocks, Es):
    """The functor of (B, phi_E), as in extend.Functor."""
    units = basis(blocks)
    idx = {u: i for i, u in enumerate(units)}
    one = K.of_int(1)
    unit = {idx[(lam, a, a)]: one for lam, n in enumerate(blocks) for a in range(n)}
    mult, phi, delta = {}, {}, {}
    for (lam, k, l) in units:
        for (mu, k2, l2) in units:
            if mu == lam and l == k2:
                mult[(idx[(lam, k, l)], idx[(lam, k2, l2)])] = {idx[(lam, k, l2)]: one}
    for lam, n in enumerate(blocks):
        Einv = inverse(K, Es[lam])
        for k, l in product(range(n), repeat=2):
            if Einv[l][k]:
                phi[idx[(lam, k, l)]] = Einv[l][k]        # Tr(E^{-1} e_kl) = (E^{-1})_{lk}
            d = {}
            for j, m in product(range(n), repeat=2):
                c = Es[lam][m][j]
                if c:
                    d[(idx[(lam, k, j)], idx[(lam, m, l)])] = c
            delta[idx[(lam, k, l)]] = d
    return Functor(K, len(units), unit, mult, phi, delta)


def loop_value(K, Y):
    return sum_field(K, [K.mul(c, Y.phi.get(i, 0)) for i, c in Y.unit.items()])


def sum_field(K, xs):
    s = 0
    for x in xs:
        s = K.add(s, x)
    return s


# ---------- partitions and their maps ----------

def nc_partitions(n):
    """Noncrossing partitions of n cyclically ordered points, as label tuples."""
    out = []
    def rec(w):
        if len(w) == n:
            out.append(tuple(w)); return
        for a in range(max(w, default=-1) + 2):
            w2 = w + [a]
            if noncrossing(w2):
                rec(w2)
    rec([])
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


def two_rows(label, k, l):
    """Cyclic order: inputs 0..k-1 left to right, then outputs l-1..0. Returns (inputs, outputs) labels."""
    ins = list(label[:k])
    outs = list(reversed(label[k:]))
    return ins, outs


def spider(K, Y, r, s, cache):
    """delta^{(s)} m^{(r)} as a dict: (out word, in word) -> coefficient."""
    key = (r, s)
    if key in cache:
        return cache[key]
    M = Y.M
    # products: in word -> {element: coeff}
    def product_of(word):
        vec = dict(Y.unit) if not word else {word[0]: K.of_int(1)}
        for x in word[1:]:
            new = {}
            for a, c in vec.items():
                for z, e in Y.mult.get((a, x), {}).items():
                    new[z] = K.add(new.get(z, 0), K.mul(c, e))
            vec = {a: c for a, c in new.items() if c}
        return vec
    def coproduct_of(a, s):
        if s == 0:
            return {(): Y.phi[a]} if Y.phi.get(a) else {}
        vec = {(a,): K.of_int(1)}
        for _ in range(s - 1):
            new = {}
            for w, c in vec.items():
                for pair, e in Y.delta[w[-1]].items():
                    w2 = w[:-1] + pair
                    new[w2] = K.add(new.get(w2, 0), K.mul(c, e))
            vec = {w: c for w, c in new.items() if c}
        return vec
    table = {}
    for word in product(range(M), repeat=r):
        for a, c in product_of(word).items():
            for out, e in coproduct_of(a, s).items():
                v = K.mul(c, e)
                if v:
                    table[(out, word)] = K.add(table.get((out, word), 0), v)
    cache[key] = table
    return table


def partition_map(K, Y, label, k, l, cache):
    """Matrix of Y(pi), as a dict (out word, in word) -> coefficient."""
    ins, outs = two_rows(label, k, l)
    blocks = sorted(set(label))
    result = {((), ()): K.of_int(1)}
    pos_in, pos_out = [], []
    for b in blocks:
        bi = [t for t in range(k) if ins[t] == b]
        bo = [t for t in range(l) if outs[t] == b]
        S = spider(K, Y, len(bi), len(bo), cache)
        new = {}
        for (o, i), c in result.items():
            for (o2, i2), e in S.items():
                new[(o + o2, i + i2)] = K.add(new.get((o + o2, i + i2), 0), K.mul(c, e))
        result = {key: c for key, c in new.items() if c}
        pos_in += bi
        pos_out += bo
    # reorder legs to their positions
    out = {}
    for (o, i), c in result.items():
        oo = [None] * l; ii = [None] * k
        for p, x in zip(pos_out, o): oo[p] = x
        for p, x in zip(pos_in, i): ii[p] = x
        out[(tuple(oo), tuple(ii))] = c
    return out


def compose_labels(sig, k, l, pi, m):
    """pi o sigma for sigma: k -> l and pi: l -> m. Returns the label of the composite and the number of erased components."""
    s_in, s_out = two_rows(sig, k, l)
    p_in, p_out = two_rows(pi, l, m)
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    def union(a, b):
        parent[find(a)] = find(b)
    for t in range(k): union(('top', t), ('s', s_in[t]))
    for t in range(l): union(('mid', t), ('s', s_out[t])); union(('mid', t), ('p', p_in[t]))
    for t in range(m): union(('bot', t), ('p', p_out[t]))
    roots_outer = {find(('top', t)) for t in range(k)} | {find(('bot', t)) for t in range(m)}
    roots_mid = {find(('mid', t)) for t in range(l)}
    erased = len(roots_mid - roots_outer)
    order = [('top', t) for t in range(k)] + [('bot', t) for t in reversed(range(m))]
    names, label = {}, []
    for x in order:
        r = find(x)
        names.setdefault(r, len(names))
        label.append(names[r])
    return tuple(label), erased


def matmul(K, A, B):
    """(out, in) dictionaries: A after B."""
    byin = {}
    for (o, i), c in A.items():
        byin.setdefault(i, []).append((o, c))
    out = {}
    for (mid, i), c in B.items():
        for o, e in byin.get(mid, []):
            out[(o, i)] = K.add(out.get((o, i), 0), K.mul(e, c))
    return {key: c for key, c in out.items() if c}


def check_functor(K, Y, sizes, rng, trials):
    N = loop_value(K, Y)
    cache = {}
    tables = {}
    for k, l, m in sizes:
        for _ in range(trials):
            if (k, l) not in tables: tables[(k, l)] = nc_partitions(k + l)
            if (l, m) not in tables: tables[(l, m)] = nc_partitions(l + m)
            sig = rng.choice(tables[(k, l)])
            pi = rng.choice(tables[(l, m)])
            tau, c = compose_labels(sig, k, l, pi, m)
            lhs = matmul(K, partition_map(K, Y, pi, l, m, cache), partition_map(K, Y, sig, k, l, cache))
            scale = K.of_int(1)
            for _ in range(c): scale = K.mul(scale, N)
            rhs = {key: K.mul(scale, v) for key, v in partition_map(K, Y, tau, k, m, cache).items()}
            rhs = {key: v for key, v in rhs.items() if v}
            assert lhs == rhs, (sig, pi, tau, c)
    return N


def quotient_dims(Y, top):
    K, M = Y.K, Y.M
    dims = [1]
    for n in range(1, top + 1):
        def rows():
            for w in product(range(M), repeat=n - 1):
                for t in range(n):
                    yield {index(w[:t] + (i,) + w[t:], M): c for i, c in Y.unit.items()}
                for t in range(n - 1):
                    yield {index(w[:t] + pair + w[t+1:], M): c for pair, c in Y.delta[w[t]].items()}
        r, _ = span_rank(K, rows())
        dims.append(M ** n - r)
    return dims


def index(word, base):
    i = 0
    for a in word:
        i = i * base + a
    return i


def random_trace_one(K, n, rng, kind):
    """A matrix of trace 1 with nonzero determinant: random, diagonal or a Jordan block."""
    for _ in range(1000):
        if kind == 'jordan':
            if K.of_int(n) == 0:
                return None
            c = K.inv(K.of_int(n))
            E = [[c if i == j else (K.of_int(1) if j == i + 1 else 0) for j in range(n)] for i in range(n)]
        else:
            E = [[rng.randrange(K.size) if (kind == 'random' or i == j) else 0 for j in range(n)] for i in range(n)]
            s = sum_field(K, [E[i][i] for i in range(n - 1)])
            E[n-1][n-1] = K.sub(K.of_int(1), s)
        try:
            inverse(K, E)
            return E
        except StopIteration:
            continue
    return None


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    rng = random.Random(2026)
    # 1. Functoriality on random compositions.
    for size, blocks, kind in [(5, (1, 2), 'random'), (3, (1, 2), 'jordan'), (7, (2, 2), 'random'),
                               (3, (3,), 'random'), (2, (2,), 'random'), (4, (1, 1, 2), 'random'),
                               (5, (2,), 'jordan')]:
        K = Field(size)
        Es = [random_trace_one(K, n, rng, kind) for n in blocks]
        Y = multimatrix(K, blocks, Es)
        N = check_functor(K, Y, [(1, 1, 1), (1, 2, 1), (2, 1, 2), (2, 2, 1), (1, 2, 2), (2, 2, 2), (0, 2, 1), (1, 3, 0)], rng, 6)
        print(f"F_{size} blocks {blocks} ({kind} E): composition rule checked, phi_E(1)={N}")
    # 2. Word quotients.
    count = 0
    for size in (2, 3, 4, 5, 7):
        K = Field(size)
        for blocks in [(2,), (1, 2), (1, 1, 2), (2, 2), (3,), (1, 3), (1, 1, 1, 1, 1)]:
            for kind in ('random', 'diag', 'jordan'):
                Es = [random_trace_one(K, n, rng, kind) for n in blocks]
                if any(E is None for E in Es):
                    continue
                Y = multimatrix(K, blocks, Es)
                top = 4 if Y.M <= 6 else 3
                dims = quotient_dims(Y, top)
                assert dims == [h(n, Y.M) for n in range(top + 1)], (size, blocks, kind, dims)
                count += 1
    print(f"word quotients of dimensions h_n(dim B) in all the {count} cases")
    # 3. Linking functionals with F^N, for N = phi_E(1) in F.
    for size, blocks, top in [(5, (1, 2), 2), (3, (3,), 2), (2, (2, 2), 2), (7, (1, 2), 2)]:
        K = Field(size)
        while True:
            Es = [random_trace_one(K, n, rng, 'random') for n in blocks]
            Y = multimatrix(K, blocks, Es)
            N = loop_value(K, Y)
            N2 = next(x for x in range(4, 40) if K.of_int(x) == N)
            if N2 <= 9:
                break
        free = extend(points(K, N2), Y, K.of_int(1), top, rng)
        print(f"F_{size} blocks {blocks}: phi_E(1)={N}, linking with F^{N2} extends, free dimensions {free}")
