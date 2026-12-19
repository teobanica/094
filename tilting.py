"""Mixed tilting modules for quantum SL_2, restricted to even weights.

The quantum characteristic l of d is the least l >= 2 with U_{l-1}(d) = 0 in F,
and the mixed base is p_0 = 1, p_1 = l, p_i = l p^{i-1}. The Weyl factors of
T(v-1) are Delta(w-1) for w in the support of v.
"""

from itertools import product


def U(m, x):
    """Chebyshev polynomial U_m at x, with U_{-1} = 0."""
    a, b = 0, 1
    if m < 0:
        return 0
    for _ in range(m):
        a, b = b, x * b - a
    return b


def C(m, x):
    """C_0 = 2, C_1 = x, C_{m+1} = x C_m - C_{m-1}, so that C_m(z+1/z) = z^m+z^{-m}."""
    a, b = 2, x
    if m == 0:
        return 2
    for _ in range(m - 1):
        a, b = b, x * b - a
    return b


def mixed_digits(v, l, p):
    digits = [v % l]
    v //= l
    while v:
        digits.append(v % p)
        v //= p
    return digits


def base(i, l, p):
    return 1 if i == 0 else l * p ** (i - 1)


def support(v, l, p):
    a = mixed_digits(v, l, p)
    s = len(a) - 1
    top = a[s] * base(s, l, p)
    lower = [a[i] * base(i, l, p) for i in range(s) if a[i]]
    return sorted({top + sum(e * t for e, t in zip(signs, lower))
                   for signs in product((1, -1), repeat=len(lower))}, reverse=True)


def multiplicities(m, l, p):
    """Multiplicities of the tilting modules T(j) in V^{otimes m}, by peeling off Weyl factors."""
    weyl = {m - 2 * k: 0 for k in range(m // 2 + 1)}
    # Weyl multiplicities of V^{otimes m}: ballot numbers
    from math import comb
    for j in weyl:
        k = (m - j) // 2
        weyl[j] = comb(m, k) - (comb(m, k - 1) if k else 0)
    mult = {}
    for j in sorted(weyl, reverse=True):
        c = weyl[j]
        mult[j] = c
        if c:
            for w in support(j + 1, l, p):
                weyl[w - 1] -= c
    return {j: c for j, c in mult.items() if c}


def quantum_characteristic(Uvals):
    """Least l >= 2 with U_{l-1} = 0, from a function giving U_{j} modulo p."""
    l = 2
    while Uvals(l - 1) != 0:
        l += 1
    return l


def dimension(j, N, l, p):
    """Dimension on the N point side of the summand T_N(j), j even: sum of U_{w-1}(d), as a polynomial in N."""
    # U_{w-1}(d) for w odd is a polynomial in d^2 = N; evaluate with integers via even part
    return sum(U_even(w - 1, N) for w in support(j + 1, l, p))


def U_even(m, N):
    """U_m(d) for m even, as an integer polynomial in N = d^2."""
    assert m % 2 == 0
    # U_{2k}(d) satisfies U_{2k} = (N-2) U_{2k-2} - U_{2k-4}, U_0 = 1, U_2 = N-1
    if m == 0:
        return 1
    a, b = 1, N - 1
    for _ in range(m // 2 - 1):
        a, b = b, (N - 2) * b - a
    return b


if __name__ == "__main__":
    # the product formula: sum over the support = U_{a_s p_s - 1} * prod C_{a_i p_i},
    # identity of integer polynomials of degree < 130, checked at 130 integer points
    count = 0
    for l, p in ((3, 2), (4, 3), (5, 11), (3, 5), (5, 3), (6, 7)):
        for v in range(1, 120):
            a = mixed_digits(v, l, p)
            s = len(a) - 1
            for x in range(-65, 65):
                lhs = sum(U(w - 1, x) for w in support(v, l, p))
                rhs = U(a[s] * base(s, l, p) - 1, x)
                for i in range(s):
                    if a[i]:
                        rhs *= C(a[i] * base(i, l, p), x)
                assert lhs == rhs, (l, p, v, x)
            count += 1
    print(f"product formula for the tilting characters: {count} cases")
