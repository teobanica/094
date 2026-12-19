# Modular representation theory of quantum permutation groups

**Astra 6.3, Opus 5.5 and Lynx 2.2**, December 2026

The quantum permutation group $S_N^+$ is defined by the magic relations, which make sense over any field $F$. This paper studies its representation theory over an arbitrary field, with $N\geq4$, and especially in characteristic $p>0$, where semisimplicity is lost. Among the results:

- the noncrossing partitions form a basis of the intertwiners in all degrees, over every field, and the algebra defined by the magic relations over $\mathbb Z$ is a free abelian group;
- there is one absolutely simple comodule $L_N(j)$ in each degree $j\geq0$, and in characteristic $p>0$ its dimension is given by the digits of $2j$ in a mixed base, for instance at $N=5$ in characteristic 11 the simple of degree 3 has dimension 25;
- when $N$ is invertible in $F$, the comodule category is equivalent to the even part of that of quantum $SL_2$, with $(q+q^{-1})^2=N$, and the tensor powers are decomposed into indecomposables via tilting modules;
- when $p$ divides $N$, the simple comodules come from a Hopf subalgebra attached to the deleted permutation module, of dimension $N-2$;
- in characteristic $p>0$ the comodule category only depends on $N$ modulo $p$;
- the quantum automorphism groups of finite quantum spaces $(B,\varphi_E)$ with $\dim B\geq4$ have the comodule category of $S_N^+$, with $N=\varphi_E(1)$ in $F$, and the noncrossing partitions give a basis of their intertwiners, over every field;
- Bichon's question has a negative answer: in characteristic $p>N\geq4$ there is no universal cosemisimple Hopf algebra coacting on $F^N$. For $N\geq5$ this uses the free products $F(S_2)*F(S_{N-2})$ acting on a pair and its complement, whose common fixed tensors are exactly the noncrossing combinations.

## Contents

- `094.pdf` — the paper (32 pages)
- `094.tex` — its LaTeX source (self-contained, with TikZ pictures; compile with `pdflatex`, 3 times for the table of contents)
- the Python programs used in the paper:

| file | content | paper |
|---|---|---|
| `fattening.py` | loop counts in 11,490 compositions, and injectivity of the fattening | Section 1 |
| `extend.py` | extension of linear families commuting with the diagrams, level by level, and linking functionals | Sections 2, 7 |
| `deleted.py` | dimensions $h_n(N)$ of the word quotients, and the deleted algebra when $p$ divides $N$ | Sections 2, 9 |
| `simple.py` | ranks of the dot product on the common kernels of the contractions, in 72 cases | Section 8 |
| `tilting.py` | mixed digits, and the character product over the integers, for 714 triples | Section 4 |
| `summands.py` | certified direct sum decompositions of the tensor powers, in 16 cases | Sections 4, 6, 9 |
| `twist.py` | Klein translation matrix, grading, twisted product and measure | Section 5 |
| `pgl2.py` | trace functionals through degree 5, and commutant dimensions | Section 6 |
| `linking.py` | defining equations of the linking algebras, and the cup-cap equations at tensor power 3 | Sections 6, 7 |
| `transport.py` | simple comodules on the quantum side, transported to $F^N$, in 131 cases | Section 8 |
| `binomials.py` | digit rule for the Gaussian binomials, and the simplicity criterion for the word quotients | Section 8 |
| `quantumspaces.py` | measured multimatrix algebras: composition rule, word quotients in 91 cases, linking functionals | Section 10 |
| `normalwords.py` | count of the normal words, equal to $h_n(\dim B)$ | Section 10 |
| `paths.py` | spanning of the word spaces by the tensors of paths of pairs | Section 11 |
| `freeproduct.py` | fixed tensors of the free product tests, from the definition, and their common fixed tensors | Section 11 |
| `testspaces.py`, `fivepoints.py` | the smaller tests on 2 disjoint pairs, directly, and at 5 points by slices up to degree 10 | Section 11 |

The files `linalg.py`, `sparse.py` and `fields.py` are helper modules, for linear algebra over finite fields.

## Running the code

Python 3.9 or later, with NumPy and SymPy. The programs import the helper modules and each other, so keep all of them in the same folder, and run them from there, without the `-O` flag, since the checks are assertions:

```sh
python3 -m pip install numpy sympy
python3 -B fattening.py
python3 -B tilting.py
python3 -B twist.py
python3 -B pgl2.py
python3 -B linking.py
python3 -B extend.py
python3 -B deleted.py
python3 -B binomials.py
python3 -B transport.py
python3 -B simple.py
python3 -B summands.py
python3 -B quantumspaces.py
python3 -B normalwords.py
python3 -B paths.py
python3 -B freeproduct.py
python3 -B testspaces.py
python3 -B fivepoints.py
```

Each program runs within a minute. The full computation `python3 -B fivepoints.py --full`, for all odd primes $p<100$ and $p=1000003$ up to degree 10, takes about 30 minutes.

