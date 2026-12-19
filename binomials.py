"""Vanishing of Gaussian binomials in positive characteristic, in the mixed base.

Let s be an element of F^x, with F = F_p or F_4, and let l be the order of s,
with l = p when s = 1. The mixed base is p_0 = 1, p_i = l p^{i-1}. We check that
the Gaussian binomial [m choose r]_s is nonzero in F precisely when every mixed
digit of r is at most the corresponding digit of m, for all 0 <= r <= m < 240.
This is the combinatorial step in the computation of the simple comodules.

We also check the consequence for the quotients Q_j: all the weights are present
in degree m = 2j, so that Q_j is simple, precisely when m+1 <= l, or m+1 = a p_s
with s >= 1 and 1 <= a <= p. Here l = 2 covers the case p | N.
"""

from fields import Field


def order(K, s):
    t, k = s, 1
    while t != 1:
        t, k = K.mul(t, s), k + 1
    return k


def digits(v, l, p):
    out = [v % l]
    v //= l
    while v:
        out.append(v % p)
        v //= p
    return out


def below(r, m, l, p):
    a, b = digits(r, l, p), digits(m, l, p)
    a += [0] * (len(b) - len(a))
    return len(a) == len(b) and all(x <= y for x, y in zip(a, b))


def weyl_simple(m, l, p):
    """The criterion m+1 <= l, or m+1 = a p_s with s >= 1 and 1 <= a <= p."""
    if m + 1 <= l:
        return True
    ps = l
    while ps <= m + 1:
        if (m + 1) % ps == 0 and (m + 1) // ps <= p:
            return True
        ps *= p
    return False


def check_weyl(l, p, top=2000):
    for m in range(top):
        full = all(below(r, m, l, p) for r in range(m + 1))
        assert full == weyl_simple(m, l, p), (l, p, m)


def check(K, s, top=240):
    l = order(K, s) if s != 1 else K.char
    row = [1]                                   # [m choose r]_s for the current m
    for m in range(1, top):
        new = [1] * (m + 1)
        power = 1
        for r in range(1, m):
            power = K.mul(power, s)             # s^r
            new[r] = K.add(row[r - 1], K.mul(power, row[r]))
        row = new
        for r in range(m + 1):
            assert (row[r] != 0) == below(r, m, l, K.char), (K.size, s, m, r)
    return l


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    for size in (2, 3, 4, 5, 7, 11, 13, 17):
        K = Field(size)
        orders = sorted({check(K, s) for s in range(1, size)})
        for l in orders:
            check_weyl(l, K.char)
        print(f"F_{size}: digit rule holds for all s, quantum characteristics l = {orders}, simplicity criterion checked")
