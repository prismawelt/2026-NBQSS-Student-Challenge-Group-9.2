# Challenge #9 Technical Report

## 1. Problem statement

The task is to make Fibonacci-anyon universality concrete. Given only elementary exchanges of adjacent anyons, construct explicit unitary matrices, compile ordinary one-qubit target gates into braid words, and measure how approximation accuracy changes with allowed word length. The challenge's optional directions are Solovay–Kitaev refinement and a small two-qubit algorithm.

## 2. Encoding and elementary braids

The Fibonacci theory has charges \(1\) and \(\tau\), with

\[
\tau\times\tau=1+\tau.
\]

For three \(\tau\) anyons with total charge \(\tau\), the first pair can fuse to \(1\) or \(\tau\). These channels define \(|0_L\rangle\) and \(|1_L\rangle\). With

\[
\phi=\frac{1+\sqrt 5}{2}.
\]

Also,

\[
F=\begin{pmatrix}\phi^{-1}&\phi^{-1/2}\\
\phi^{-1/2}&-\phi^{-1}\end{pmatrix}.
\]

and

\[
R=\operatorname{diag}(e^{-4\pi i/5},e^{3\pi i/5}),
\]

the two generators are

\[
\sigma_1=R.
\]

\[
\sigma_2=FRF.
\]

The measured residuals were

| Check | Frobenius residual |
|---|---:|
| \(F^\dagger F=I\) | \(1.57\times10^{-16}\) |
| \(F^2=I\) | \(1.57\times10^{-16}\) |
| \(\sigma_1^\dagger\sigma_1=I\) | 0 |
| \(\sigma_2^\dagger\sigma_2=I\) | \(4.79\times10^{-16}\) |
| Yang–Baxter relation | \(2.54\times10^{-16}\) |

All are consistent with zero at double-precision roundoff.

## 3. Search definition

A chronological word \(w=(g_1,\ldots,g_L)\) represents

\[
W(w)=G(g_L)\cdots G(g_1).
\]

The alphabet is \(\{\sigma_1^{\pm1},\sigma_2^{\pm1}\}\). Immediate inverse pairs are not generated. Consequently, the exact number of freely reduced words is

\[
N_0=1.
\]

For \(L\geq1\),

\[
N_L=4\cdot 3^{L-1}.
\]

Through \(L=13\), this gives

\[
1+\sum_{L=1}^{13}4\cdot3^{L-1}=3{,}188{,}645
\]

words. Every one was evaluated for both targets in the same traversal. The search was exhaustive over this reduced-word set; no heuristic pruning or random sampling was used.

The optimization metric was

\[
d_{\rm proxy}(U,W)=1-\frac{|\operatorname{Tr}(U^\dagger W)|}{2},
\]

which is invariant under global phase. Final words were also checked with

\[
d_{\rm op}(U,W)=\min_\theta\|U-e^{i\theta}W\|_{\rm op}.
\]

The proxy behaves quadratically near the target whereas the operator distance behaves linearly, so the two numerical scales should not be conflated.

## 4. Required results

### Hadamard

The shortest best word through \(L=13\) is

```text
sigma1 sigma2^-1 sigma1 sigma2^-1 sigma1 sigma2^-1 sigma2^-1
sigma2^-1 sigma1 sigma2^-1 sigma1 sigma2^-1 sigma1
```

with

\[
d_{\rm proxy}=4.25014684\times10^{-4}.
\]

\[
d_{\rm op}=2.91552631\times10^{-2}.
\]

The cumulative envelope first improves sharply at length 3, plateaus through 10, and then improves at 11, 12, and 13.

### T gate

The shortest best word through \(L=13\) is already obtained at length 9:

```text
sigma2 sigma1^-1 sigma2 sigma1^-1 sigma1^-1 sigma1^-1
sigma2 sigma1^-1 sigma2
```

with

\[
d_{\rm proxy}=2.80620483\times10^{-3}.
\]

\[
d_{\rm op}=7.49160174\times10^{-2}.
\]

T is unusually well approximated at length 3 by \(\sigma_1^3\), because both are diagonal up to basis/global-phase conventions. The length-9 word makes a smaller improvement, followed by another plateau through length 13.

### Interpretation

Increasing \(L\) enlarges the set of reachable group elements exponentially, but an improvement is not guaranteed at every individual length. The finite braid group representation also has exact relations beyond immediate cancellation, which creates duplicate matrices and contributes to repeated exact/cumulative values. The lower envelope is expected to trend downward for a dense representation, while finite-length data naturally shows target-dependent plateaus and jumps.

The fitted lines over this short range have slopes \(-0.1649\) decades/braid for H and \(-0.08865\) for T, with \(R^2=0.650\) and \(0.424\). Because of the plateaus and only 13 lengths, these values summarize this experiment only; they are not asymptotic complexity estimates.

## 5. Solovay–Kitaev extension

The supplied advanced implementation removes global determinant phases to work in \(SU(2)\), stores all reduced words through base length 8 as a 13,121-element database, finds nearest projective gates with a quaternion embedding, and applies a balanced group-commutator recursion. At depth four, proxy errors reach \(2.24\times10^{-7}\) for H, \(4.93\times10^{-8}\) for T, and \(1.17\times10^{-6}\) for X.

The word lengths grow to roughly four thousand symbols. This illustrates the constructive convergence promised by Solovay–Kitaev, not practical length optimality. It also explains why the brute-force and SK graphs answer different questions: the former shows exact best values in a short search radius, while the latter shows recursive refinement along one constructed sequence.

## 6. Six anyons and CNOT

The advanced path uses the basis

\[
(|NC\rangle,|00\rangle,|01\rangle,|10\rangle,|11\rangle)
\]

and five adjacent-braid generators \(B_1,\ldots,B_5\). All five are unitary, satisfy adjacent Yang–Baxter relations, and commute when their strand indices differ by at least two.

The central entangler is the published 40-symbol sequence

```text
1433031222342422203023223230240443302034
```

in the paper's zero-based generator notation. The implementation converts digits \(0,\ldots,4\) to \(B_1,\ldots,B_5\), computes its computational block, extracts the nearest unitary by polar decomposition, fits four local \(SU(2)\) corrections, and compiles those corrections into physical local braids. The final word has length 3,421.

Its conditional computational action has proxy distance \(7.85\times10^{-5}\) from CNOT. The full braid is unitary in 5D, but its worst-case computational-to-noncomputational leakage probability is \(2.251\%\). The conditional error and leakage answer different questions and must be reported together.

## 7. Deutsch–Jozsa extension

For one input bit, the four oracle functions are represented by identity, target-X, CNOT, and CNOT followed by target-X. H, X, and CNOT are all replaced by explicit physical braid words. Starting from \(|01\rangle\), each circuit is evolved in the full 5D space.

The two constant functions are classified correctly with probability \(0.9999435\). The balanced functions have unconditional correct probability \(0.9950521\), leakage \(0.0048204\), and conditional-on-no-leakage correct probability \(0.9998719\). The equal probabilities within each class are expected from the ancilla-X relation between the two corresponding oracles.

## 8. Verification

The final independent audit checked:

- all required CSV rows and exhaustive counts;
- all 15,646 saved SK symbols and their metrics;
- all 3,421 compiled CNOT symbols and reconstruction from its components;
- all 19,318 Deutsch–Jozsa circuit symbols and saved probabilities;
- full 5×5 CNOT unitarity.

The largest saved-versus-recomputed scalar discrepancy was \(1.11\times10^{-16}\). The accumulated CNOT unitarity residual was \(5.02\times10^{-13}\), consistent with multiplying thousands of double-precision unitary matrices.

## 9. Limitations and claims

1. The length-13 statement is exhaustive only over freely reduced words through that cutoff. It makes no global claim about longer words.
2. Immediate inverses are removed, but full braid-group canonicalization is not performed. Duplicate group elements may therefore be evaluated; this does not invalidate the minimum.
3. The SK implementation is numerical and demonstration-oriented. It does not compress the resulting word or prove that each finite recursion step is optimal.
4. The CNOT-class entangler is imported from prior work and explicitly credited. The local fitting, braid compilation, and circuit evaluation are reproduced here.
5. Leakage means the full operation is not simply a 4×4 logical CNOT. Reporting only the conditional polar-unitary distance would overstate physical performance.
6. This is a classical numerical simulation of the anyon representation, not an experimental implementation.

## 10. References

1. NBQSS 2026, *Compiling Quantum Gates from Elementary Braids*, Student Challenge #9 handout.
2. C. M. Dawson and M. A. Nielsen, *The Solovay–Kitaev algorithm*, Quantum Information & Computation 6, 81–95 (2006), arXiv:quant-ph/0505030.
3. N. E. Bonesteel, L. Hormozi, G. Zikos, and S. H. Simon, *Braid Topologies for Quantum Computation*, Phys. Rev. Lett. 95, 140503 (2005), arXiv:quant-ph/0505065.
4. L. Hormozi, G. Zikos, N. E. Bonesteel, and S. H. Simon, *Topological Quantum Compiling*, Phys. Rev. B 75, 165310 (2007), arXiv:quant-ph/0610111.
5. P. C. Burke, C. Aravanis, J. Aspman, J. Mareček, and J. Vala, *Topological quantum compilation of two-qubit gates*, Phys. Rev. A 110, 052616 (2024). The deposited accepted manuscript is CC BY 4.0 and contains the six-anyon matrices and the cited length-40 CNOT-class sequence.
