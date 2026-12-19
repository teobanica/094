"""The rescaled fattening from noncrossing partitions to even Temperley-Lieb diagrams.

An arrow from k to l is a partition of the inputs ('i',1..k) and outputs ('o',1..l),
noncrossing for the row i_k..i_1 o_1..o_l. Fattening doubles every point x into x' and x''
and joins x'' to y' whenever y follows x cyclically in its block. We check, for all
compositions with k+l+m small, that the fattened composite is d^loops times the fattened
partition composite, with loops = l - |pi| - |sigma| + |tau| + 2c, so that the rescaling by
b^(2|pi|-k-l) with b^2 = d turns N^c into the loop factors, with N = d^2.
"""

from itertools import product


def nc_words(n):
    out = []
    def rec(w):
        if len(w) == n:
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
    for i in range(n):
        for j in range(i + 1, n):
            if w[i] == w[j]:
                continue
            for h in range(j + 1, n):
                if w[h] == w[i] and any(w[t] == w[j] for t in range(h + 1, n)):
                    return True
    return False


def row(k, l):
    return [('i', t) for t in range(k, 0, -1)] + [('o', t) for t in range(1, l + 1)]


def arrow(word, k, l):
    """Blocks of an arrow from a restricted growth word on the row a*b."""
    blocks = {}
    for x, b in zip(row(k, l), word):
        blocks.setdefault(b, []).append(x)
    return [tuple(B) for B in blocks.values()]


def compose(pi, sigma, k, l, m):
    """pi o sigma, with sigma: k -> l and pi: l -> m. Returns the blocks of the composite and
    the number c of components lying entirely in the middle."""
    parent = {}
    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x
    def union(x, y):
        parent[find(x)] = find(y)
    ren_s = lambda x: ('i', x[1]) if x[0] == 'i' else ('m', x[1])
    ren_p = lambda x: ('m', x[1]) if x[0] == 'i' else ('o', x[1])
    pts = set()
    for B in sigma:
        B = [ren_s(x) for x in B]
        pts.update(B)
        for x in B[1:]:
            union(B[0], x)
    for B in pi:
        B = [ren_p(x) for x in B]
        pts.update(B)
        for x in B[1:]:
            union(B[0], x)
    comps = {}
    for x in pts:
        comps.setdefault(find(x), []).append(x)
    c, tau = 0, []
    for C in comps.values():
        outer = [x for x in C if x[0] != 'm']
        if outer:
            tau.append(tuple(outer))
        else:
            c += 1
    return normalize(tau), c


def normalize(blocks):
    return sorted(tuple(sorted(B)) for B in blocks)


def fatten(blocks, k, l):
    """Fattened pairing, as an arrow from 2k to 2l. Doubled row: x', x'' for x in the row of k,l."""
    order = {x: t for t, x in enumerate(row(k, l))}
    pairs = []
    for B in blocks:
        B = sorted(B, key=lambda x: order[x])
        for t, x in enumerate(B):
            y = B[(t + 1) % len(B)]
            pairs.append(((x, 2), (y, 1)))
    # strand numbering: inputs left to right are i_1'', i_1', i_2'', i_2', ...
    # outputs left to right are o_1', o_1'', o_2', o_2'', ...
    def strand(z):
        (kind, t), prime = z
        if kind == 'i':
            return ('i', 2 * t - 1 if prime == 2 else 2 * t)
        return ('o', 2 * t - 1 if prime == 1 else 2 * t)
    return normalize([(strand(a), strand(b)) for a, b in pairs])


if __name__ == "__main__":
    count = 0
    for k, l, m in product(range(0, 4), repeat=3):
        if k + l == 0 or l + m == 0 or k + l + m > 7:
            continue
        sigmas = [arrow(w, k, l) for w in nc_words(k + l)]
        pis = [arrow(w, l, m) for w in nc_words(l + m)]
        for sigma in sigmas:
            fs = fatten(sigma, k, l)
            for pi in pis:
                tau, c = compose(pi, sigma, k, l, m)
                fp = fatten(pi, l, m)
                ftau, loops = compose(fp, fs, 2 * k, 2 * l, 2 * m)
                assert ftau == fatten(tau, k, m), (k, l, m)
                assert loops == l - len(pi) - len(sigma) + len(tau) + 2 * c, (k, l, m)
                count += 1
    print(f"fattening is compatible with composition: {count} compositions, k+l+m <= 7")
    total = 0
    for n in range(1, 7):
        words = nc_words(n)
        fats = {tuple(fatten(arrow(w, 0, n), 0, n)) for w in words}
        assert len(fats) == len(words)
        total += len(words)
    print(f"fattening is injective on NC(n) for n <= 6: {total} partitions")
