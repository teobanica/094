"""Word quotients for the quantum permutation group, and the deleted permutation module.

For X = F^N let I_n be the span of the elementary insertions in X^{otimes n}:
a sum over all letters at one position (the unit), or a repeated letter at
2 adjacent positions (the coproduct). We check directly that

  dim Q_n = dim X^{otimes n}/I_n = h_n(N),   h_0=1, h_1=N-1, h_{j+1}=(N-2)h_j-h_{j-1},

over prime fields of every characteristic, including p | N. When p | N we also
take W = Z/F xi, with Z the vectors of sum zero and xi the constant vector, and
the algebra R = T(W)/(omega), with omega the inverse tensor of the induced form.
We check that dim R_j = U_j(N-2), with U_0=1, U_1=x, U_{j+1}=xU_j-U_{j-1}, and that
the map R_j -> Q_j induced by y_i -> e_i - e_N is injective.
"""

from itertools import product
from fields import Field
from sparse import span_rank


def h(n, M):
    a, b = 1, M - 1
    for _ in range(n):
        a, b = b, (M - 2) * b - a
    return a


def U(j, x):
    a, b = 0, 1
    for _ in range(j):
        a, b = b, x * b - a
    return b


def index(word, base):
    i = 0
    for a in word:
        i = i * base + a
    return i


def insertions(K, N, n):
    """Spanning vectors of I_n, as dictionaries on the indices of words of length n."""
    one = K.of_int(1)
    if n == 0:
        return
    for w in product(range(N), repeat=n - 1):
        for t in range(n):
            yield {index(w[:t] + (x,) + w[t:], N): one for x in range(N)}
        for t in range(n - 1):
            yield {index(w[:t] + (w[t],) + w[t:], N): one}


def quotient_dimension(K, N, n):
    r, pivots = span_rank(K, insertions(K, N, n))
    return N ** n - r, pivots


def deleted_relations(K, N, j):
    """Spanning vectors of the ideal of omega in W^{otimes j}, in the basis y_1..y_{N-2}.

    Since y_{N-1} = -(y_1+...+y_{N-2}), omega = sum_{i<N} y_i y_i has coefficients 1+delta_{ab}.
    """
    M = N - 2
    omega = {(a, b): K.of_int(1 + (a == b)) for a in range(M) for b in range(M)}
    for left in range(j - 1):
        for u in product(range(M), repeat=left):
            for v in product(range(M), repeat=j - 2 - left):
                yield {index(u + ab + v, M): c for ab, c in omega.items() if c}


def image_in_words(K, N, word):
    """The tensor (e_{a_1}-e_N) ... (e_{a_j}-e_N) in X^{otimes j}, letters 0..N-1 with e_N = N-1."""
    vec = {(): K.of_int(1)}
    for a in word:
        new = {}
        for w, c in vec.items():
            new[w + (a,)] = K.add(new.get(w + (a,), 0), c)
            new[w + (N - 1,)] = K.add(new.get(w + (N - 1,), 0), K.neg(c))
        vec = new
    return {index(w, N): c for w, c in vec.items() if c}


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    for N, top, primes in [(4, 6, (2, 3, 5, 7)), (5, 5, (2, 3, 5, 11)), (6, 4, (2, 3, 5, 19)),
                           (7, 4, (2, 3, 7, 29)), (8, 3, (2, 3, 41)), (9, 3, (2, 3, 11))]:
        for p in primes:
            K = Field(p)
            dims = []
            for n in range(top + 1):
                dim, pivots = quotient_dimension(K, N, n)
                assert dim == h(n, N), (N, p, n, dim)
                dims.append(dim)
                if N % p == 0 and n >= 1:
                    M = N - 2
                    r, _ = span_rank(K, deleted_relations(K, N, n))
                    assert M ** n - r == U(n, M), (N, p, n, M ** n - r)
                    # Image of W^{otimes n} in Q_n: rank on top of the pivots of I_n.
                    image, _ = span_rank(K, (image_in_words(K, N, w)
                                             for w in product(range(M), repeat=n)), pivots)
                    assert image == U(n, M), (N, p, n, image)
            extra = f", deleted algebra dimensions {[U(n, N - 2) for n in range(top + 1)]} embedded" if N % p == 0 else ""
            print(f"N={N} p={p}: dim Q_n = {dims} for n <= {top}{extra}")
