"""Linear algebra over F_p with numpy: rank, kernel, inverse, characteristic polynomial."""

import numpy as np


def rref(M, p):
    """Row reduced echelon form of M modulo p, and the pivot columns."""
    M = np.array(M, dtype=np.int64) % p
    rows, cols = M.shape
    piv, r = [], 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(M[r:, c])[0]
        if len(nz) == 0:
            continue
        i = r + nz[0]
        M[[r, i]] = M[[i, r]]
        M[r] = M[r] * pow(int(M[r, c]), p - 2, p) % p
        others = np.nonzero(M[:, c])[0]
        others = others[others != r]
        if len(others):
            M[others] = (M[others] - np.outer(M[others, c], M[r])) % p
        piv.append(c)
        r += 1
    return M[:r], piv


def rank(M, p):
    return len(rref(M, p)[1])


def kernel(M, p):
    """Basis of the kernel of M, as the columns of a matrix."""
    M = np.array(M, dtype=np.int64) % p
    R, piv = rref(M, p)
    n = M.shape[1]
    free = [c for c in range(n) if c not in piv]
    K = np.zeros((n, len(free)), dtype=np.int64)
    for t, f in enumerate(free):
        K[f, t] = 1
        for r, c in enumerate(piv):
            K[c, t] = (-R[r, f]) % p
    return K


def inverse(M, p):
    n = M.shape[0]
    R, piv = rref(np.hstack([M % p, np.eye(n, dtype=np.int64)]), p)
    assert piv[:n] == list(range(n))
    return R[:, n:]


def solve(A, B, p):
    """Solve A X = B for X, where A has independent columns."""
    m = A.shape[1]
    R, piv = rref(np.hstack([A % p, B % p]), p)
    assert piv[:m] == list(range(m)) and all(c < m for c in piv)
    return R[:m, m:]


def charpoly(M, p):
    """Characteristic polynomial modulo p, coefficients from the top degree, via Hessenberg form."""
    H = np.array(M, dtype=np.int64) % p
    n = H.shape[0]
    for k in range(n - 2):
        nz = np.nonzero(H[k + 1:, k])[0]
        if len(nz) == 0:
            continue
        i = k + 1 + nz[0]
        H[[k + 1, i]] = H[[i, k + 1]]
        H[:, [k + 1, i]] = H[:, [i, k + 1]]
        inv = pow(int(H[k + 1, k]), p - 2, p)
        for j in range(k + 2, n):
            if H[j, k]:
                f = H[j, k] * inv % p
                H[j] = (H[j] - f * H[k + 1]) % p
                H[:, k + 1] = (H[:, k + 1] + f * H[:, j]) % p
    # recurrence for the characteristic polynomials of the leading blocks
    polys = [np.array([1], dtype=np.int64)]
    for k in range(n):
        x_minus = np.zeros(len(polys[-1]) + 1, dtype=np.int64)
        x_minus[:-1] = polys[-1]
        x_minus[1:] = (x_minus[1:] - H[k, k] * polys[-1]) % p
        prod = 1
        for i in range(k - 1, -1, -1):
            prod = prod * H[i + 1, i] % p
            if prod == 0:
                break
            c = prod * H[i, k] % p
            pad = np.zeros(len(x_minus), dtype=np.int64)
            pad[len(x_minus) - len(polys[i]):] = polys[i]
            x_minus = (x_minus - c * pad) % p
        polys.append(x_minus % p)
    return polys[-1]


def poly_eval(coeffs, M, p):
    """Evaluate a polynomial, coefficients from the top degree, at a square matrix."""
    n = M.shape[0]
    R = np.zeros((n, n), dtype=np.int64)
    for c in coeffs:
        R = (R @ M + int(c) * np.eye(n, dtype=np.int64)) % p
    return R
