# Modular representation theory of quantum permutation groups

These programs accompany the paper. Use Python 3.9 or later with NumPy and
SymPy. Run them in this directory, with assertions enabled (no `-O`).

~~~sh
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
~~~

Each program stops with an assertion error if a check fails. All of them
finish within a minute on a laptop. The full computation for Section 11,
`python3 -B fivepoints.py --full`, covers all odd primes p < 100 and
p = 1000003 up to degree 10, and takes about 30 minutes.

## What the programs check

| Program | Check | Sections |
| --- | --- | --- |
| `fattening.py` | Loop counts in 11,490 compositions, and injectivity of the fattening on 196 partitions. | 1 |
| `tilting.py` | Mixed digits, and the character product over the integers, for 714 triples. | 4 |
| `twist.py` | Klein translation matrix, grading, twisted product and measure, for 5 odd primes. | 5 |
| `pgl2.py` | Trace functionals through degree 5, and commutant dimensions 10 and 35 at tensor powers 1 and 2. | 6 |
| `linking.py` | Defining equations of the linking algebras through degree 2, and the adjacent cup-cap equations at tensor power 3. | 6, 7 |
| `extend.py` | Extension of linear families commuting with the diagrams, level by level, with solution spaces of dimension h_n(M)h_n(L). | 2, 7 |
| `deleted.py` | Dimensions h_n(N) of the word quotients, and for p dividing N the deleted algebra R and its embedding. | 2, 9 |
| `binomials.py` | Digit rule for Gaussian binomials over F_p (p up to 17) and F_4, and the simplicity criterion for the quotients. | 8 |
| `transport.py` | Simple comodules on the quantum side, transported to F^N, against the ranks on F^N, in 131 cases. | 7-8 |
| `simple.py` | Ranks of the dot product on the common kernels of the contractions, in 72 cases. | 3, 8-9 |
| `summands.py` | Certified direct sum decompositions in 16 cases, including 5 where the characteristic divides N. | 4, 6, 9 |
| `quantumspaces.py` | Measured multimatrix algebras: composition rule for the maps of noncrossing partitions, word quotients of dimensions h_n(dim B) in 91 cases, linking functionals with F^N. | 10 |
| `normalwords.py` | Count of the words avoiding the leading words, equal to h_n(dim B), and too large when the leading words overlap. | 10 |
| `paths.py` | Spanning of K_n and T_D(n) by the tensors of paths of pairs, for N = 5, 6, 7 over F_2, F_3, F_5, F_7. | 11 |
| `freeproduct.py` | Fixed tensors of the free product tests F(S_D) * F(S_B), from the definition, by normal forms; common fixed tensors equal to the noncrossing span. | 11 |
| `testspaces.py` | The test spaces Y_k(N) of [positive], directly, for N = 4, 5 and k <= 6. | 11 |
| `fivepoints.py` | The test spaces Y_k(5) by slices, up to k = 9 by default, up to k = 10 with --full. | 11 |

The helper modules are `linalg.py` (dense linear algebra over prime fields),
`sparse.py` (sparse elimination, also with a constant column) and `fields.py`
(the fields F_p and F_4).

## Extension and linking

The program `extend.py` treats a family of linear maps f_n between the tensor
powers of 2 measured algebras as unknowns, level by level. At each level it
imposes the equations for the elementary insertions and contractions, given a
random solution at the levels below. It checks that the system is solvable,
and that the solutions form an affine space of dimension h_n(M)h_n(L), as in
the extension theorem. Starting from f_0 = 1 this constructs linking
functionals. The cases are F^N with itself, F^N with the quantum trace algebra
(M_2, phi_B) when N is invertible, and F^N with F^N' when N = N' in the field,
including p dividing N and characteristic 2.

## Simple and indecomposable objects

For the simple comodules, `simple.py` computes the common kernels using only
words with distinct consecutive letters, then compares the restricted Gram
ranks with the mixed digit formula. The program `transport.py` computes the
same numbers on the quantum side, as images of the kernels of the adjacent
caps in the quantum plane quotients, weight by weight, and transports the
characters back to dimensions on F^N.

For the indecomposable summands, random elements with a fixed seed are used
to find splittings. Each projection is checked to lie in the span of the
partition matrices. In each final corner, the script tests for a codimension
one nilpotent ideal, certifying locality after scalar extension. For a single
example run `python3 -B summands.py 4 2 3`.

## Finite quantum spaces

The program `quantumspaces.py` builds a measured multimatrix algebra
B = M_{n_1}(F) + ... + M_{n_r}(F), with the functional sum Tr(E^{-1} x) and
Tr(E) = 1 on each block, from random, diagonal or Jordan matrices E. It
evaluates noncrossing partitions block by block, by products followed by
coproducts, and checks the composition rule, with a factor phi_E(1) for each
erased component. It then computes the word quotients by sparse elimination,
and constructs linking functionals between F^N and B with the program
`extend.py`, for N equal to phi_E(1) in the field.

## Free product tests

The program `freeproduct.py` computes the tensors fixed by the coaction of the
free product F(S_D) * F(S_B), where D = {1,2} and B is its complement, from
the definition. In F(S_D) the unit is complemented by the point mass at the
transposition, and in F(S_B) by the point masses at g != 1. Both complements
are subalgebras, so the alternating words in these basis elements form a basis
of the free product, and multiplying a word by an element of one factor only
touches its last letter. The fixed tensors are then transported to the other
pairs and intersected, and compared with the noncrossing span.

## Five points

The program `testspaces.py` imposes the smaller tests of [positive] directly,
in the basis where the coactions of F[Z_2 * Z_2] become
gradings. These tests are quotients of the free product tests. The program
`fivepoints.py` computes them at N = 5 by slices: a set S of positions carries
the letter 5, and the other positions are read on the letters 1, 2, 3, 4. The
unknowns are the coefficients on the partitions into exactly 5 blocks, and the
conditions come from the noncrossing combinations on 4 letters which vanish on
3 letters. The computation uses the case N = 4 of [positive], where the test
spaces are spanned by the noncrossing vectors in all degrees, in odd
characteristic. Here [positive] is the paper "Easy quantum groups in positive
characteristic" (zenodo:25413534).
