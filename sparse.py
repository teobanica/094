"""Sparse row reduction over a finite field, for spans of vectors given as dictionaries."""


def reduce_into(K, pivots, row):
    """Reduce row against the pivots. Adds it as a new pivot if nonzero; returns True in that case."""
    row = {v: c for v, c in row.items() if c}
    while row:
        v = max(row)
        if v not in pivots:
            c = K.inv(row[v])
            pivots[v] = {u: K.mul(a, c) for u, a in row.items()}
            return True
        c = K.neg(row[v])
        for u, a in pivots[v].items():
            b = K.add(row.get(u, 0), K.mul(c, a))
            if b:
                row[u] = b
            else:
                row.pop(u, None)
    return False


def span_rank(K, rows, pivots=None):
    """Rank of the span of the given rows, optionally on top of existing pivots (modified)."""
    pivots = {} if pivots is None else pivots
    return sum(reduce_into(K, pivots, r) for r in rows), pivots


def solve_affine(K, rows):
    """Sparse elimination of the system rows (dict var -> coeff, with key None for the constant).

    Returns (consistent, pivots); a row means sum coeff*var = constant.
    """
    pivots = {}
    for row in rows:
        row = {v: c for v, c in row.items() if c}
        while True:
            keys = [v for v in row if v is not None]
            if not keys:
                if row.get(None):
                    return False, pivots
                break
            v = max(keys)
            if v not in pivots:
                c = K.inv(row[v])
                pivots[v] = {u: K.mul(a, c) for u, a in row.items()}
                break
            c = K.neg(row[v])
            for u, a in pivots[v].items():
                b = K.add(row.get(u, 0), K.mul(c, a))
                if b:
                    row[u] = b
                else:
                    row.pop(u, None)
    return True, pivots
