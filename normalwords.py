"""Counting the words used for the word quotients of finite quantum spaces.

For B = sum of M_{n_lam}, the matrix units are trips (lam, i, j) from the center
of a star to the leaf lam and back. With the bases of the proof, the leading
words are the trip (lam_0, 1, a), with a != 1, and the junctions of a trip to lam
ending with w_1 and a trip to lam starting with v_{c_lam}, with c_{lam_0} != 1.
We count the words avoiding them, and compare with h_n(dim B). When the leading
words overlap (a = 1 or c_{lam_0} = 1) the count is too large.
"""
from extend import h


def count(blocks, a, c, top):
    trips = [(lam, i, j) for lam, n in enumerate(blocks) for i in range(n) for j in range(n)
             if (lam, i, j) != (0, 0, a)]
    counts = {t: 1 for t in trips}
    out = [1, len(trips)]
    for s in range(2, top + 1):
        new = {}
        for t in trips:
            new[t] = sum(x for u, x in counts.items()
                         if not (u[0] == t[0] and u[2] == 0 and t[1] == c[t[0]]))
        counts = new
        out.append(sum(counts.values()))
    return out


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so that all checks are enabled.")
    for blocks in [(2,), (3,), (1, 2), (2, 1, 1), (2, 2), (3, 1), (2, 3), (4,), (1, 1, 1, 2)]:
        M = sum(n * n for n in blocks)
        n0 = blocks[0]
        for a in range(1, n0):
            for c0 in range(1, n0):
                c = [c0] + [0] * (len(blocks) - 1)
                assert count(blocks, a, c, 7) == [h(n, M) for n in range(8)], (blocks, a, c0)
        overlap = count(blocks, 0, [0] * len(blocks), 4)
        print(f"blocks {blocks}, dim B = {M}: counts h_n(M) = {[h(n, M) for n in range(5)]}, with an overlap {overlap}")
    print(f"all blocks of size 1, F^4: overlapping count {count((1, 1, 1, 1), 0, [0, 0, 0, 0], 4)}, against {[h(n, 4) for n in range(5)]}")
