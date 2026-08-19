# Challenge 9 braid-search analysis

This directory separates two mathematically different search methods.

## `fixed_eight_tail_ansatz`

This is the heuristic family

$$
g=(\Delta^2)^m q,
$$

with the original fixed set of eight tails. It is compared with exact freely reduced-word enumeration, but the eight-tail family itself is not complete.

## `exact_projective_quotient_bfs`

This performs breadth-first enumeration of the radius-$L$ ball in

$$
B_3/\langle\Delta^2\rangle\cong PSL(2,\mathbb Z).
$$

It stores one shortest braid representative per quotient state. For the challenge's global-phase-invariant distance, this is an exact symmetry-reduced exhaustive search. Constructing the complete quotient ball is still exponential; it is not a heuristic shortcut. The freely reduced-word search in the notebook is an independent exactness audit.

The original `scratch/1.ipynb` and `scratch/2.ipynb` files remain in `scratch/` and were not modified.
