"""Sparse linear checks of the four linking relations and adjacent cup-caps."""
from itertools import product
from math import comb


class Field:
    def __init__(self, size):
        self.size = size
        # F4: 2 means t, 3 means 1+t, where t^2=t+1. The other fields are prime.
        self.add = lambda a, b: (a ^ b) if size == 4 else (a+b) % size
        self.neg = lambda a: a if size == 4 else (-a) % size
        if size == 4:
            self.mul = lambda a, b: ((0,0,0,0), (0,1,2,3),
                                     (0,2,3,1), (0,3,1,2))[a][b]
        else:
            self.mul = lambda a, b: a*b % size

    def inv(self, a):
        return next(b for b in range(1, self.size) if self.mul(a,b) == 1)


def eliminate(field, rows):
    """Sparse elimination with highest word first."""
    pivots = {}
    add, mul, neg = field.add, field.mul, field.neg
    for terms in rows:
        row = {}
        for j, a in terms:
            c = add(row.get(j,0), a)
            if c:
                row[j] = c
            elif j in row:
                del row[j]
        while row:
            i = max(row)
            if i not in pivots:
                c = field.inv(row[i])
                pivots[i] = {j:mul(a,c) for j,a in row.items()}
                break
            c = neg(row[i])
            for j,a in pivots[i].items():
                b = add(row.get(j,0), mul(c,a))
                if b:
                    row[j] = b
                elif j in row:
                    del row[j]
    return pivots


def blocks(field, weights):
    """On a block with weights t the functional is Tr(diag(t)^(-1) -)."""
    labels = [(b,i,j) for b, block in enumerate(weights)
              for i in range(len(block)) for j in range(len(block))]
    pos = {k:i for i,k in enumerate(labels)}
    unit, trace, mult, delta = [], [], [], []
    for a,(b,i,j) in enumerate(labels):
        if i == j:
            unit.append(((a,), (), 1))
            trace.append(((), (a,), field.inv(weights[b][i])))
        for t, w in enumerate(weights[b]):
            args = (pos[b,i,t],pos[b,t,j])
            mult.append(((a,),args,1))
            delta.append((args,(a,),w))
    return len(labels), [unit,trace,mult,delta]


def equations(field, A, B):
    """Entries of A(f) u^k - u^l B(f), grouped by the outside indices."""
    r, maps_a = A
    s, maps_b = B
    for ma,mb in zip(maps_a,maps_b):
        eq = {}
        for out, inner, coeff in ma:
            for inp in product(range(s),repeat=len(inner)):
                word = tuple(i*s+j for i,j in zip(inner,inp))
                eq.setdefault((out,inp),[]).append((word, coeff))
        for inner, inp, coeff in mb:
            for out in product(range(r),repeat=len(inner)):
                word = tuple(i*s+j for i,j in zip(out,inner))
                eq.setdefault((out,inp),[]).append((word, field.neg(coeff)))
        yield from eq.values()


def rows_through(n, arity, rules, homogeneous=False):
    """Include every left and right multiplier in the given truncation."""
    for terms in rules:
        top = max(len(w) for w,c in terms)
        for k in ([n-top] if homogeneous else range(n-top+1)):
            for context in product(range(arity), repeat=k):
                for i in range(k+1):
                    yield [((len(w)+k,context[:i]+w+context[i:]),c)
                           for w,c in terms]


def mixed(size, N, target, weights, n=2):
    K = Field(size)
    A, B = blocks(K,target), blocks(K,weights)
    assert A[0] == N and B[0] in (4,N)
    arity = N*B[0]
    pivots = eliminate(K, rows_through(n,arity,equations(K,A,B)))
    assert (0,()) not in pivots
    counts = [arity**i for i in range(n+1)]
    for k,_ in pivots:
        counts[k] -= 1
    def h(m):
        v = [1,m-1]
        while len(v) <= n:
            v.append((m-2)*v[-1]-v[-2])
        return v
    assert counts == [a*b for a,b in zip(h(N),h(B[0]))]
    print(f"F_{size}, target {target}, source {weights}: counts {counts}")


def matrix_relations(size,q,m):
    """Compute the commutant dimension from the adjacent cup-cap operators."""
    K = Field(size)
    # P on 00,01,10,11. Cap J and cup J^{-1}.
    P = [(1,1,K.neg(K.inv(q))), (1,2,1), (2,1,1), (2,2,K.neg(q))]
    def word(i,j):
        return (2*(i//2)+j//2, 2*(i%2)+j%2)
    rules = {}
    for i,k,c in P:
        for j in range(4):
            rules.setdefault((i,j),[]).append((word(k,j),c))
            rules.setdefault((j,k),[]).append((word(j,i),K.neg(c)))
    pivots = eliminate(K,rows_through(m,4,rules.values(),True))
    dim = 4**m-len(pivots)
    assert dim == comb(m+3,3)
    print(f"F_{size}, q={q}, k={m//2}, dimension {dim}")


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit("Use Python without -O.")
    for p,N in ((2,4),(2,5),(3,6),(5,5),(11,5)):
        mixed(p,N,[[1]]*N,[[1]]*N)
    # B=diag(b,1-b), b(1-b)=1/N. Check the original and the Klein cases.
    for size,N,b in ((3,4,2),(4,5,2),(11,5,2),(5,4,3)):
        K = Field(size)
        c = K.add(1,K.neg(b))
        assert K.mul(K.mul(b,c), N % (2 if size==4 else size)) == 1
        mixed(size,N,[[1]]*N,[[b,c]])
        if size not in (2,4):
            h = K.inv(2)
            mixed(size,N,[[1]]*(N-4)+[[h,h]],[[b,c]])
    for p,q in ((2,1),(3,1),(4,2),(5,2),(7,3),(11,3)):
        matrix_relations(p,q,6)
