"""Check simple dimensions by restricting the ordinary tensor pairing to K_j.

A basis tensor is indexed by a word of length j. Multiplication at two
adjacent positions kills a tensor unless the two letters agree. On words
with that equality the multiplication map is injective, so each repeated
adjacent letter forces the corresponding coefficient to be zero. On the
remaining words, the counit equations are the sums over each deleted site.
"""

from itertools import product
from math import prod
import numpy as np
from sympy import sqrt
from linalg import kernel, rank
from summands import quantum_characteristic
from tilting import C, U, U_even, base, mixed_digits


def constrained_basis(N, j, p):
    """Columns span K_j, in the orthonormal basis of words without repeats."""
    words = [w for w in product(range(N), repeat=j)
             if all(x != y for x, y in zip(w, w[1:]))]
    rows = {}
    for c, w in enumerate(words):
        for i in range(j):
            key = i, w[:i] + w[i+1:]
            if key not in rows:
                rows[key] = np.zeros(len(words), dtype=np.int64)
            rows[key][c] = 1
    if not rows:
        return np.eye(len(words), dtype=np.int64)
    return kernel(np.stack(list(rows.values())), p)


def simple_dimension(N, j, p):
    """Evaluate the character polynomial exactly in characteristic zero."""
    ell = 2 if N % p == 0 else quantum_characteristic(N, p)
    digits = mixed_digits(2*j, ell, p)
    x = sqrt(N)                    # exact algebraic number
    value = prod(U(a, C(base(i, ell, p), x)) for i, a in enumerate(digits))
    assert value == int(value)
    if N % p == 0:
        # The first mixed digit of 2j is zero. Subsequent digits are
        # the ordinary base p digits of j, computed independently here.
        m, power, reduced = j, 1, 1
        while m:
            m, digit = divmod(m, p)
            reduced *= U(digit, C(power, N-2))
            power *= p
        assert value == reduced
    return int(value)


def check(N, p, bound):
    h, dimensions = [], []
    for j in range(bound+1):
        K = constrained_basis(N, j, p)
        assert K.shape[1] == U_even(2*j, N), (N, j, p, K.shape)
        observed = rank((K.T @ K) % p, p)
        predicted = simple_dimension(N, j, p)
        assert observed == predicted, (N, j, p, observed, predicted)
        h.append(K.shape[1])
        dimensions.append(observed)
    print(f"N={N} p={p} j=0..{bound}   dim K={h}   ranks={dimensions}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    for N, bound, primes in [(4, 4, (2, 3, 5, 7)),
                             (5, 4, (2, 3, 5, 11)),
                             (6, 4, (2, 3, 5, 19)),
                             (7, 3, (2, 7, 29))]:
        for p in primes:
            check(N, p, bound)
