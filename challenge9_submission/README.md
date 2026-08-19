# NBQSS 2026 Student Challenge #9 — Complete Submission

This directory is a reproducible solution to **Compiling Quantum Gates from Elementary Braids**.
It covers the PDF's required work and also executes the optional/advanced path described in the supplied `chat` material.

## What was implemented

### Required by the challenge PDF

1. Three-Fibonacci-anyon logical qubit in the basis
   \(|0_L\rangle, |1_L\rangle\), distinguished by the fusion channel of the first pair.
2. The Fibonacci \(F\)-matrix and exchange phases \(R_1,R_\tau\).
3. Elementary braid gates
   \(\sigma_1=R\) and \(\sigma_2=F R F\), with inverses.
4. Numerical checks of unitarity, \(F^2=I\), and
   \(\sigma_1\sigma_2\sigma_1=\sigma_2\sigma_1\sigma_2\).
5. A global-phase-invariant gate distance
   \(d(U,W)=1-|\operatorname{Tr}(U^\dagger W)|/2\).
6. Exhaustive search of **every freely reduced word through length 13** for both Hadamard and T.
7. Exact-length and cumulative-best tables and the requested
   \(\log_{10} d\) versus length plot.

### Optional/advanced extensions

1. Recursive Solovay–Kitaev compilation for H, T, and X.
2. A five-dimensional six-anyon representation with one non-computational state.
3. A braid-only approximate CNOT made from a published 40-braid CNOT-class entangler and four compiled local corrections.
4. Full five-dimensional braid evolution for all four two-qubit Deutsch–Jozsa oracles, including leakage.

`challenge9_advanced_complete.py` is a self-contained copy of the supplied and independently audited advanced implementation. The required exhaustive compiler in this directory fills a material gap in that script: the supplied advanced pipeline did not produce the PDF-required exhaustive length-scaling result.

## Reproduce everything

From the workspace root:

```bash
python3 -m pip install -r challenge9_submission/requirements.txt
python3 challenge9_submission/run_all.py
```

The default required search enumerates 3,188,645 words and took about 36–42 seconds in repeated runs on the tested environment. Run only the PDF-required part with:

```bash
python3 challenge9_submission/run_all.py --skip-advanced
```

Run the tests and independent output audit directly with:

```bash
python3 -m unittest challenge9_submission.test_challenge9_required -v
python3 challenge9_submission/validate_submission.py
```

Open the executed walkthrough with:

```bash
jupyter notebook challenge9_complete_walkthrough.executed.ipynb
```

## Main numerical results

### Required exhaustive compiler

The search alphabet is
\(\{\sigma_1,\sigma_1^{-1},\sigma_2,\sigma_2^{-1}\}\).
A word is stored chronologically: the first symbol acts first.

| Target | Best allowed length | Shortest best word found through \(L=13\) | Proxy distance | Operator distance |
|---|---:|---|---:|---:|
| H | 13 | `1 -2 1 -2 1 -2 -2 -2 1 -2 1 -2 1` | \(4.25015\times10^{-4}\) | \(2.91553\times10^{-2}\) |
| T | 13 | `2 -1 2 -1 -1 -1 2 -1 2` (length 9) | \(2.80620\times10^{-3}\) | \(7.49160\times10^{-2}\) |

Here `1`, `-1`, `2`, and `-2` mean \(\sigma_1\), \(\sigma_1^{-1}\), \(\sigma_2\), and \(\sigma_2^{-1}\).

Important observations:

- The cumulative error is monotone but has long plateaus. A plateau means no newly available exact-length word beats the earlier optimum; it is not a search failure.
- H first reaches \(7.09101\times10^{-3}\) at length 3, stays there through length 10, and then improves at lengths 11, 12, and 13.
- T reaches \(3.08267\times10^{-3}\) already at length 3 because T and \(\sigma_1\) are both diagonal. It improves slightly at length 9 and then plateaus.
- The curves differ because short words sample the generated subgroup nonuniformly, and each target occupies a different location relative to those words.
- A straight-line fit over all \(L=1,\ldots,13\) is only descriptive: the fitted slopes are about \(-0.165\) (H) and \(-0.0887\) (T) decades per braid, but the modest \(R^2\) values (0.650 and 0.424) reflect the finite-length plateaus and jumps. These short-range fits should not be presented as asymptotic scaling exponents.

The central required result is [accuracy_scaling.png](required_output/accuracy_scaling.png), and all exact/cumulative minima are in [brute_force_results.csv](required_output/brute_force_results.csv).

### Solovay–Kitaev

The base database has 13,121 reduced words (maximum base length 8). At recursion depth 4:

| Target | Word length | Proxy distance | Operator distance |
|---|---:|---:|---:|
| H | 4,173 | \(2.24058\times10^{-7}\) | \(6.69415\times10^{-4}\) |
| T | 3,967 | \(4.92841\times10^{-8}\) | \(3.13956\times10^{-4}\) |
| X | 4,284 | \(1.17389\times10^{-6}\) | \(1.53224\times10^{-3}\) |

These are constructive improvements, but they are much longer than the exhaustive short-word answers. The implementation demonstrates the recursive algorithm; it is not a length-optimal compiler.

### Six-anyon CNOT

| Quantity | Result |
|---|---:|
| Compiled physical braid length | 3,421 |
| Published entangler's distance to the CNOT local class | \(4.29409\times10^{-11}\) |
| Conditional CNOT proxy distance | \(7.84881\times10^{-5}\) |
| Conditional phase-aligned Frobenius distance | \(2.50580\times10^{-2}\) |
| Worst-case leakage probability | \(2.25133\times10^{-2}\) |

“Conditional” refers to the polar-unitary action in the computational block. It must be reported alongside leakage: a small conditional distance alone does not mean the full physical operation is a nearly perfect CNOT for every input.

### Braid-level Deutsch–Jozsa

| Oracle | Expected | Braid length | \(p(0)\) | \(p(1)\) | Leakage |
|---|---|---:|---:|---:|---:|
| \(f(x)=0\) | constant | 2,703 | 0.9999435 | 0.0000565 | 0 |
| \(f(x)=1\) | constant | 3,535 | 0.9999435 | 0.0000565 | 0 |
| \(f(x)=x\) | balanced | 6,124 | 0.0001275 | 0.9950521 | 0.0048204 |
| \(f(x)=1\oplus x\) | balanced | 6,956 | 0.0001275 | 0.9950521 | 0.0048204 |

Thus the unconditional correct classification probability is about 99.994% for constant functions and 99.505% for balanced functions. Conditioned on no leakage, the balanced classification probability is about 99.987%.

## Output map

```text
challenge9_submission/
├── README.md
├── REPORT.md
├── REPORT.pdf
├── challenge9_complete_walkthrough.ipynb
├── challenge9_complete_walkthrough.executed.ipynb
├── challenge9_complete_walkthrough.html
├── challenge9_required.py
├── challenge9_advanced_complete.py
├── run_all.py
├── validate_submission.py
├── test_challenge9_required.py
├── requirements.txt
├── validation_report.json
├── required_output/
│   ├── brute_force_results.csv
│   ├── required_summary.json
│   └── accuracy_scaling.png
└── challenge9_advanced_output/
    ├── sk_convergence.csv
    ├── sk_convergence.png
    ├── deutsch_jozsa_results.csv
    ├── deutsch_jozsa_probabilities.png
    ├── braid_words.json
    └── summary.json
```

## Scientific scope and attribution

- The four-page challenge handout is the authority for the required portion.
- The recursive compiler follows the Dawson–Nielsen Solovay–Kitaev construction.
- The six-anyon matrices and 40-braid CNOT-class candidate used by the supplied advanced implementation come from the two-qubit compilation literature; the candidate is **not** claimed as an original search result here.
- The advanced CNOT uses the 40-braid candidate plus newly fitted/compiled local corrections. It is a numerical simulation, not evidence of a laboratory realization.

References and exact caveats are collected in `REPORT.md`.
