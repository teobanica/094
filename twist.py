"""The Klein twist on 4 points, over F_p with p odd.

The 4 points are Z_2^2 = {0,a,b,c} = {(0,0),(1,0),(0,1),(1,1)}, with characters
chi_s(x) = (-1)^{s.x}. The translation action gives a magic matrix with entries in the
group algebra F[Gamma] of the dual group, grading F^4 by the characters. Twisting the
product by the bicharacter sigma(s,t) = (-1)^{s_1 t_2} gives M_2(F), and the counting
measure becomes twice the trace.
"""

import numpy as np

V = [(0, 0), (1, 0), (0, 1), (1, 1)]


def chi(s, x):
    return (-1) ** (s[0] * x[0] + s[1] * x[1])


def add(s, t):
    return ((s[0] + t[0]) % 2, (s[1] + t[1]) % 2)


def sigma(s, t):
    return (-1) ** (s[0] * t[1])


def check(p):
    inv4 = pow(4, p - 2, p)
    # magic matrix with entries in F[Gamma]: dict group element -> coefficient
    u = {(x, y): {s: chi(s, x) * chi(s, y) * inv4 % p for s in V} for x in V for y in V}
    def mul(f, g):
        h = {}
        for s, a in f.items():
            for t, b in g.items():
                h[add(s, t)] = (h.get(add(s, t), 0) + a * b) % p
        return {s: c for s, c in h.items() if c}
    one = {(0, 0): 1}
    for x in V:
        rowsum, colsum = {}, {}
        for y in V:
            assert mul(u[x, y], u[x, y]) == {s: c for s, c in u[x, y].items() if c}
            for z in V:
                if z != y:
                    assert mul(u[x, y], u[x, z]) == {} and mul(u[y, x], u[z, x]) == {}
            for s, c in u[x, y].items():
                rowsum[s] = (rowsum.get(s, 0) + c) % p
            for s, c in u[y, x].items():
                colsum[s] = (colsum.get(s, 0) + c) % p
        assert {s: c for s, c in rowsum.items() if c} == one == {s: c for s, c in colsum.items() if c}
    # the grading: alpha(chi_t) = chi_t (x) g_t
    for t in V:
        for x in V:
            coeff = {}
            for y in V:
                for s, c in u[x, y].items():
                    coeff[s] = (coeff.get(s, 0) + chi(t, y) * c) % p
            assert {s: c for s, c in coeff.items() if c} == {t: chi(t, x) % p}
    # twisted product and M_2
    G = np.array([[1, 0], [0, -1]])
    H = np.array([[0, 1], [1, 0]])
    image = {(0, 0): np.eye(2, dtype=int), (1, 0): G, (0, 1): H, (1, 1): H @ G}
    for s in V:
        for t in V:
            assert np.array_equal(sigma(s, t) * image[add(s, t)] % p, image[s] @ image[t] % p)
    for s in V:
        assert (sum(chi(s, x) for x in V) - 2 * np.trace(image[s])) % p == 0
    return True


if __name__ == "__main__":
    for p in (3, 5, 7, 11, 13):
        assert check(p)
    print("p = 3, 5, 7, 11, 13: magic matrix over F[Gamma], grading by characters, "
          "twisted product = M_2, counting measure = 2 Tr")
