from pathlib import Path

import nbformat as nbf


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "fixed_eight_tail_ansatz_vs_exact_reduced_words.ipynb"


def markdown(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


cells = [
    markdown(
        r"""
# Fixed eight-tail central-power ansatz vs exact reduced-word search

This notebook tests the ansatz proposed in the teammate's notes,

$$
g=(x^2)^m q.
$$

Here $x=\sigma_1\sigma_2\sigma_1$, $y=\sigma_1\sigma_2$, and $q\in Q$.

in the Fibonacci-anyon representation and compares it with an exact reduced-word search for H, T, and X.

It addresses three questions.

1. Is the proposed reduction-length table for $m=-1$ correct?
2. Do powers of the central element $x^2=\Delta^2$ improve the projective gate approximation?
3. How closely does this eight-tail family reproduce the exact optimum through length 13?

The existing `scratch/1.ipynb` and `scratch/2.ipynb` files are left unchanged. This notebook saves its comparison tables and figure beside the notebook.
"""
    ),
    markdown(
        r"""
## Word convention

To match the teammate's notes and the existing scratch notebooks, this notebook uses **algebraic order**.

$$
(g_1,g_2,\ldots,g_L)\longmapsto G(g_1)G(g_2)\cdots G(g_L).
$$

Thus, the tuple `(1, 2)` represents the matrix $\sigma_1\sigma_2$.

The `challenge9_submission` code instead uses a chronological convention: the first symbol acts first, so matrices accumulate in reverse written order. Reverse a tuple when translating the same written product between the two conventions. Within this notebook, both the heuristic and exact searches consistently use algebraic order.
"""
    ),
    code(
        r"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 240)
np.set_printoptions(precision=8, suppress=True)

cwd = Path.cwd()
directory_name = "fixed_eight_tail_ansatz"
project_relative_directory = Path("challenge9_braid_search_analysis") / directory_name

if cwd.name == directory_name:
    output_dir = cwd
elif (cwd / directory_name).is_dir():
    output_dir = cwd / directory_name
elif (cwd / project_relative_directory).is_dir():
    output_dir = cwd / project_relative_directory
else:
    output_dir = cwd

print("output directory:", output_dir.resolve())
"""
    ),
    markdown(
        r"""
## 1. Fibonacci single-qubit braid representation

$$
\tau\times\tau=\mathbf 1+\tau,
$$

$$
F=\begin{pmatrix}
\phi^{-1}&\phi^{-1/2}\\
\phi^{-1/2}&-\phi^{-1}
\end{pmatrix}.
$$

$$
R=\operatorname{diag}(e^{-4\pi i/5},e^{3\pi i/5}).
$$

For the three-anyon encoding, use $\sigma_1=R$ and $\sigma_2=FRF$. The distance is the same global-phase-invariant proxy used by the challenge:

$$
d(U,W)=1-\frac{|\operatorname{Tr}(U^\dagger W)|}{2}.
$$
"""
    ),
    code(
        r"""
DTYPE = np.complex128
I2 = np.eye(2, dtype=DTYPE)

phi = (1.0 + np.sqrt(5.0)) / 2.0
F = np.array(
    [[1.0 / phi, 1.0 / np.sqrt(phi)],
     [1.0 / np.sqrt(phi), -1.0 / phi]],
    dtype=DTYPE,
)
R1 = np.exp(-4j * np.pi / 5.0)
Rtau = np.exp(3j * np.pi / 5.0)
sigma1 = np.diag([R1, Rtau]).astype(DTYPE)
sigma2 = F @ sigma1 @ F

SYMBOLS = np.array([1, -1, 2, -2], dtype=np.int8)
GENERATORS = {
    1: sigma1,
    -1: sigma1.conj().T,
    2: sigma2,
    -2: sigma2.conj().T,
}
INVERSE = {1: -1, -1: 1, 2: -2, -2: 2}
NAMES = {1: "sigma1", -1: "sigma1^-1", 2: "sigma2", -2: "sigma2^-1"}

H = np.array([[1, 1], [1, -1]], dtype=DTYPE) / np.sqrt(2.0)
T = np.diag([1.0, np.exp(1j * np.pi / 4.0)]).astype(DTYPE)
X = np.array([[0, 1], [1, 0]], dtype=DTYPE)
TARGETS = {"H": H, "T": T, "X": X}


def evaluate_word(word):
    # Algebraic convention: (g1,...,gL) -> G(g1)...G(gL).
    matrix = I2.copy()
    for symbol in word:
        matrix = matrix @ GENERATORS[int(symbol)]
    return matrix


def inverse_word(word):
    return tuple(INVERSE[int(symbol)] for symbol in reversed(tuple(word)))


def format_word(word):
    word = tuple(int(symbol) for symbol in word)
    return "identity" if not word else " ".join(NAMES[symbol] for symbol in word)


def proxy_distance(target, candidate):
    overlap = abs(np.vdot(target, candidate)) / 2.0
    return float(max(0.0, 1.0 - min(1.0, overlap)))


def operator_distance_up_to_phase(target, candidate):
    relative = target.conj().T @ candidate
    eigenvalues = np.linalg.eigvals(relative)
    relative_phase = np.angle(eigenvalues[0] / eigenvalues[1])
    return float(2.0 * abs(np.sin(relative_phase / 4.0)))


sanity = pd.Series({
    "F unitary residual": np.linalg.norm(F.conj().T @ F - I2),
    "F^2-I residual": np.linalg.norm(F @ F - I2),
    "sigma1 unitary residual": np.linalg.norm(sigma1.conj().T @ sigma1 - I2),
    "sigma2 unitary residual": np.linalg.norm(sigma2.conj().T @ sigma2 - I2),
    "Yang-Baxter residual": np.linalg.norm(
        sigma1 @ sigma2 @ sigma1 - sigma2 @ sigma1 @ sigma2
    ),
}, name="residual")

assert sanity.max() < 1e-12
sanity.to_frame()
"""
    ),
    markdown(
        r"""
## 2. $x$, $y$, the central element, and the eight tails

Store each written product from the teammate's notation directly as a tuple.

$$
x=\sigma_1\sigma_2\sigma_1.
$$

$$
y=\sigma_1\sigma_2.
$$

$$
c=x^2=\Delta^2=y^3.
$$
"""
    ),
    code(
        r"""
X_WORD = (1, 2, 1)
Y_WORD = (1, 2)
C_WORD = X_WORD + X_WORD

Q_WORDS = {
    "1": (),
    "y": Y_WORD,
    "x": X_WORD,
    "y^2": Y_WORD + Y_WORD,
    "xy": X_WORD + Y_WORD,
    "yx": Y_WORD + X_WORD,
    "xy^2": X_WORD + Y_WORD + Y_WORD,
    "y^2x": Y_WORD + Y_WORD + X_WORD,
}

x_matrix = evaluate_word(X_WORD)
y_matrix = evaluate_word(Y_WORD)
c_matrix = evaluate_word(C_WORD)
central_phase = np.trace(c_matrix) / 2.0

center_checks = pd.Series({
    "||x^2-y^3||": np.linalg.norm(c_matrix - evaluate_word(Y_WORD * 3)),
    "||c-phase*I||": np.linalg.norm(c_matrix - central_phase * I2),
    "||[c,sigma1]||": np.linalg.norm(c_matrix @ sigma1 - sigma1 @ c_matrix),
    "||[c,sigma2]||": np.linalg.norm(c_matrix @ sigma2 - sigma2 @ c_matrix),
    "|phase|": abs(central_phase),
    "phase angle / pi": np.angle(central_phase) / np.pi,
}, name="value")

assert np.linalg.norm(c_matrix - np.exp(2j * np.pi / 5.0) * I2) < 1e-12
display(center_checks.to_frame())
print("central phase =", central_phase, "= exp(2 pi i / 5) up to roundoff")
"""
    ),
    markdown(
        r"""
The most important observation is

$$
\rho(\Delta^2)=e^{2\pi i/5}I.
$$

Therefore, for the challenge's projective distance,

$$
d(U,c^m q)=d(U,q)
$$

holds exactly. Varying $m$ therefore produces no new projective gates. The ansatz creates many raw expressions but at most eight projectively distinct candidates.

Independently, at the level of the abstract braid group,

$$
B_3/\langle\Delta^2\rangle\cong PSL(2,\mathbb Z)
$$

is an infinite group. A finite set of eight tails therefore cannot be a complete normal form for all of $B_3$. The comparison below evaluates this family as a heuristic; it does not assume that the family is an exact parametrization.
"""
    ),
    markdown(
        r"""
## 3. Verifying the $m=-1$ reduction table

In the supplied table `[6, 3, 4, 2, 1, 1, 1, 1]`, the entries for `y` and `x` appear to be interchanged. The corrected table is

$$
[6,4,3,2,1,1,1,1].
$$

For example,

$$
c^{-1}y=y^{-2}
$$

has abelianization exponent sum $-4$, so no word of length 3 can represent it. The calculation below checks both the matrix identities and the exponent-sum lower bound.
"""
    ),
    code(
        r"""
M_MINUS_ONE_REPRESENTATIVES = {
    "1": inverse_word(C_WORD),      # x^-2
    "y": inverse_word(Y_WORD * 2), # y^-2
    "x": inverse_word(X_WORD),     # x^-1
    "y^2": inverse_word(Y_WORD),   # y^-1
    "xy": (-1,),                   # sigma1^-1
    "yx": (-2,),                   # sigma2^-1
    "xy^2": (2,),                  # sigma2
    "y^2x": (1,),                  # sigma1
}


def abelianization_exponent(word):
    # Both sigma1 and sigma2 map to +1 in B3_ab = Z.
    return sum(1 if int(symbol) > 0 else -1 for symbol in word)


minus_one_rows = []
c_inverse = c_matrix.conj().T
for q_name, q_word in Q_WORDS.items():
    representative = M_MINUS_ONE_REPRESENTATIVES[q_name]
    lhs = c_inverse @ evaluate_word(q_word)
    rhs = evaluate_word(representative)
    exponent = -6 + len(q_word)
    lower_bound = abs(exponent)
    minus_one_rows.append({
        "q": q_name,
        "L(q)": len(q_word),
        "c^-1 q representative": format_word(representative),
        "corrected length": len(representative),
        "|abelianization exponent|": lower_bound,
        "matrix residual": np.linalg.norm(lhs - rhs),
    })

minus_one_table = pd.DataFrame(minus_one_rows)
assert minus_one_table["corrected length"].tolist() == [6, 4, 3, 2, 1, 1, 1, 1]
assert np.all(
    minus_one_table["corrected length"].to_numpy()
    == minus_one_table["|abelianization exponent|"].to_numpy()
)
assert minus_one_table["matrix residual"].max() < 1e-12

display(minus_one_table)
minus_one_table.to_csv(output_dir / "fixed_eight_tail_m_minus_one_lengths.csv", index=False)
"""
    ),
    markdown(
        r"""
Because each length equals its exponent-sum lower bound, these representatives do not merely look short: they attain the true geodesic length.

## 4. Teammate-family search

Following the original proposal, construct the $m\ge 0$ branch and the $m=-1$ branch. For $m=-1$, use the reduced strings verified above. Values $m\le-2$ need not be searched for this projective objective because they only add global phases to the same eight matrices.
"""
    ),
    code(
        r"""
def fixed_eight_tail_family_candidates(max_length=13):
    candidates = []

    # m >= 0: these positive words are already length-minimal by exponent sum.
    max_m = max_length // 6
    for m in range(max_m + 1):
        for q_name, q_word in Q_WORDS.items():
            word = C_WORD * m + q_word
            if len(word) > max_length:
                continue
            matrix = np.linalg.matrix_power(c_matrix, m) @ evaluate_word(q_word)
            assert np.linalg.norm(matrix - evaluate_word(word)) < 1e-12
            candidates.append({
                "m": m,
                "q": q_name,
                "family expression": f"(x^2)^{m} * {q_name}",
                "word": word,
                "word string": format_word(word),
                "physical length": len(word),
                "matrix": matrix,
            })

    # m = -1: use the proven shortest representatives.
    for q_name, q_word in Q_WORDS.items():
        word = M_MINUS_ONE_REPRESENTATIVES[q_name]
        if len(word) > max_length:
            continue
        matrix = c_inverse @ evaluate_word(q_word)
        assert np.linalg.norm(matrix - evaluate_word(word)) < 1e-12
        candidates.append({
            "m": -1,
            "q": q_name,
            "family expression": f"(x^2)^-1 * {q_name}",
            "word": word,
            "word string": format_word(word),
            "physical length": len(word),
            "matrix": matrix,
        })
    return candidates


def best_family_candidate(target, candidates, tolerance=1e-14):
    best = None
    for candidate in candidates:
        error = proxy_distance(target, candidate["matrix"])
        operator_error = operator_distance_up_to_phase(target, candidate["matrix"])
        enriched = {**candidate, "proxy distance": error, "operator distance": operator_error}
        if best is None:
            best = enriched
            continue
        genuinely_better = error < best["proxy distance"] - tolerance
        tied_but_shorter = (
            abs(error - best["proxy distance"]) <= tolerance
            and candidate["physical length"] < best["physical length"]
        )
        if genuinely_better or tied_but_shorter:
            best = enriched
    return best


family_candidates = fixed_eight_tail_family_candidates(max_length=13)

# Count projective equivalence classes numerically.
projective_representatives = []
for candidate in family_candidates:
    if not any(
        proxy_distance(reference, candidate["matrix"]) < 1e-12
        for reference in projective_representatives
    ):
        projective_representatives.append(candidate["matrix"])

print("raw candidates through L=13:", len(family_candidates))
print("projectively distinct matrices:", len(projective_representatives))
assert len(family_candidates) == 25
assert len(projective_representatives) == 8

# Directly verify that varying m changes no projective distance.
invariance_rows = []
for target_name, target in TARGETS.items():
    for q_name, q_word in Q_WORDS.items():
        distances = [
            proxy_distance(target, np.linalg.matrix_power(c_matrix, m) @ evaluate_word(q_word))
            for m in range(-3, 4)
        ]
        invariance_rows.append({
            "target": target_name,
            "q": q_name,
            "max distance spread over m=-3,...,3": max(distances) - min(distances),
        })

invariance_table = pd.DataFrame(invariance_rows)
assert invariance_table.iloc[:, -1].max() < 2e-15
invariance_table.groupby("target").agg({invariance_table.columns[-1]: "max"})
"""
    ),
    markdown(
        r"""
## 5. Fast exact reduced-word search

Enumerate every word over the alphabet $\{\sigma_1^{\pm1},\sigma_2^{\pm1}\}$ through length 13, excluding only adjacent inverse pairs.

For $L\ge1$, the number of exact-length candidates is

$$
4\cdot3^{L-1},
$$

and the cumulative count is

$$
1+2(3^L-1)
$$

Rather than iterating through Python lists and repeatedly calling `np.append`, as in the original scratch code, this implementation expands equal-length batches of $2\times2$ matrices with NumPy. It therefore checks all 3,188,645 candidates while remaining fast.
"""
    ),
    code(
        r"""
GENERATOR_MATRICES = np.stack([GENERATORS[int(symbol)] for symbol in SYMBOLS])
INVERSE_INDEX = np.array([
    int(np.flatnonzero(SYMBOLS == INVERSE[int(symbol)])[0])
    for symbol in SYMBOLS
], dtype=np.int8)


def decode_word(code, length):
    indices = []
    value = int(code)
    for _ in range(length):
        indices.append(value & 3)
        value >>= 2
    return tuple(int(SYMBOLS[index]) for index in reversed(indices))


def exact_reduced_search(targets, maximum_length=13, tolerance=1e-14):
    started = time.perf_counter()
    rows = []
    running_best = {}

    for target_name, target in targets.items():
        identity_error = proxy_distance(target, I2)
        running_best[target_name] = {
            "error": identity_error,
            "word": (),
            "matrix": I2.copy(),
        }
        rows.append({
            "target": target_name,
            "maximum length": 0,
            "words at exact length": 1,
            "exact proxy distance": identity_error,
            "exact word": "identity",
            "cumulative proxy distance": identity_error,
            "cumulative word": "identity",
            "cumulative word length": 0,
        })

    matrices = GENERATOR_MATRICES.copy()
    last_indices = np.arange(4, dtype=np.int8)
    codes = np.arange(4, dtype=np.uint64)

    for length in range(1, maximum_length + 1):
        if length > 1:
            next_matrices = []
            next_last_indices = []
            next_codes = []

            for next_index, generator in enumerate(GENERATOR_MATRICES):
                keep = last_indices != INVERSE_INDEX[next_index]
                previous = matrices[keep]
                # Algebraic convention: W_new = W_old @ G.
                next_matrices.append(
                    np.einsum("nij,jk->nik", previous, generator, optimize=True)
                )
                next_last_indices.append(
                    np.full(previous.shape[0], next_index, dtype=np.int8)
                )
                next_codes.append(
                    (codes[keep] << np.uint64(2)) | np.uint64(next_index)
                )

            matrices = np.concatenate(next_matrices, axis=0)
            last_indices = np.concatenate(next_last_indices)
            codes = np.concatenate(next_codes)

        expected_count = 4 * 3 ** (length - 1)
        assert matrices.shape[0] == expected_count

        for target_name, target in targets.items():
            overlaps = np.abs(
                np.einsum("ij,nij->n", target.conj(), matrices, optimize=True)
            ) / 2.0
            index = int(np.argmax(overlaps))
            exact_error = float(max(0.0, 1.0 - min(1.0, overlaps[index])))
            exact_word = decode_word(codes[index], length)
            exact_matrix = matrices[index].copy()

            best = running_best[target_name]
            if exact_error < best["error"] - tolerance:
                best = {
                    "error": exact_error,
                    "word": exact_word,
                    "matrix": exact_matrix,
                }
                running_best[target_name] = best

            rows.append({
                "target": target_name,
                "maximum length": length,
                "words at exact length": expected_count,
                "exact proxy distance": exact_error,
                "exact word": format_word(exact_word),
                "cumulative proxy distance": best["error"],
                "cumulative word": format_word(best["word"]),
                "cumulative word length": len(best["word"]),
            })

    elapsed = time.perf_counter() - started
    expected_total = 1 + 2 * (3 ** maximum_length - 1)
    return pd.DataFrame(rows), running_best, elapsed, expected_total


exact_table, exact_best, exact_elapsed, exact_candidate_count = exact_reduced_search(
    TARGETS, maximum_length=13
)

print(f"exact candidates through L=13: {exact_candidate_count:,}")
print(f"elapsed: {exact_elapsed:.3f} s")
assert exact_candidate_count == 3_188_645

exact_final = exact_table[exact_table["maximum length"] == 13][[
    "target",
    "cumulative word length",
    "cumulative word",
    "cumulative proxy distance",
]]
display(exact_final)
"""
    ),
    markdown(
        r"""
## 6. H/T/X comparison

All braid strings are displayed without truncation. `heuristic family expression` is the central-element expression, whereas `heuristic word` is an explicit representative over $\sigma_1^{\pm1},\sigma_2^{\pm1}$.
"""
    ),
    code(
        r"""
comparison_rows = []
for target_name, target in TARGETS.items():
    heuristic = best_family_candidate(target, family_candidates)
    exact = exact_best[target_name]
    comparison_rows.append({
        "target": target_name,
        "heuristic family expression": heuristic["family expression"],
        "heuristic length": heuristic["physical length"],
        "heuristic word": heuristic["word string"],
        "heuristic proxy distance": heuristic["proxy distance"],
        "heuristic operator distance": heuristic["operator distance"],
        "exact length": len(exact["word"]),
        "exact word": format_word(exact["word"]),
        "exact proxy distance": exact["error"],
        "exact operator distance": operator_distance_up_to_phase(target, exact["matrix"]),
        "heuristic/exact proxy ratio": heuristic["proxy distance"] / exact["error"],
    })

comparison = pd.DataFrame(comparison_rows)
display(
    comparison.style.format({
        "heuristic proxy distance": "{:.9e}",
        "heuristic operator distance": "{:.9e}",
        "exact proxy distance": "{:.9e}",
        "exact operator distance": "{:.9e}",
        "heuristic/exact proxy ratio": "{:.2f}x",
    }).set_properties(
        subset=["heuristic word", "exact word"],
        **{"white-space": "normal", "min-width": "260px"},
    )
)

comparison.to_csv(output_dir / "fixed_eight_tail_ansatz_vs_exact_reduced_words.csv", index=False)
exact_table.to_csv(output_dir / "exact_reduced_word_h_t_x_by_length.csv", index=False)
"""
    ),
    code(
        r"""
curve_rows = []
for target_name, target in TARGETS.items():
    for maximum_length in range(14):
        allowed = [
            candidate
            for candidate in family_candidates
            if candidate["physical length"] <= maximum_length
        ]
        heuristic = best_family_candidate(target, allowed)
        exact_row = exact_table[
            (exact_table["target"] == target_name)
            & (exact_table["maximum length"] == maximum_length)
        ].iloc[0]
        curve_rows.append({
            "target": target_name,
            "maximum length": maximum_length,
            "heuristic proxy distance": heuristic["proxy distance"],
            "exact proxy distance": exact_row["cumulative proxy distance"],
        })

curves = pd.DataFrame(curve_rows)
curves.to_csv(output_dir / "fixed_eight_tail_ansatz_comparison_curves.csv", index=False)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=True)
for axis, (target_name, _) in zip(axes, TARGETS.items()):
    selected = curves[curves["target"] == target_name]
    axis.plot(
        selected["maximum length"],
        selected["exact proxy distance"],
        marker="o",
        linewidth=2,
        label="exact reduced-word search",
    )
    axis.plot(
        selected["maximum length"],
        selected["heuristic proxy distance"],
        marker="s",
        linestyle="--",
        linewidth=2,
        label="center + 8-tail family",
    )
    axis.set_yscale("log")
    axis.set_title(target_name)
    axis.set_xlabel("maximum physical word length L")
    axis.grid(alpha=0.25)

axes[0].set_ylabel("cumulative best proxy distance")
axes[0].legend(fontsize=9)
fig.suptitle("Fixed eight-tail central-power ansatz vs exact reduced-word search")
fig.tight_layout()

figure_path = output_dir / "fixed_eight_tail_ansatz_vs_exact_reduced_words.png"
fig.savefig(figure_path, dpi=220, bbox_inches="tight")
plt.show()
print("saved:", figure_path.resolve())
"""
    ),
    markdown(
        r"""
## 7. Conclusions

1. **The central-element observation is correct.** $x^2=\Delta^2$ is central.
2. **Two entries in the supplied $m=-1$ length table are interchanged.** The corrected table is `[6, 4, 3, 2, 1, 1, 1, 1]`.
3. **In this Fibonacci representation, $\Delta^2$ is a global phase.** Searching over $m$ cannot improve a phase-invariant approximation distance.
4. **The eight-tail family has 25 raw candidates through length 13 but only eight projectively distinct gates.** It greatly reduces the search space by discarding almost all braids.
5. **For H, the length-3 element $x=\Delta$ happens to be a good initial candidate.** The exact search first improves on it at length 11 and is substantially better at length 13.
6. **The heuristic's limitations appear earlier for T and X.** Its curve remains flat as $m$ grows because of the central phase, not because of an implementation error.
7. **$B_3/\langle\Delta^2\rangle$ is itself infinite.** The eight-tail set is not a group-theoretically complete normal form.
8. The idea is useful as a **fast benchmark and structural explanation**, but it cannot replace the challenge's exact baseline.

The safest presentation is to use the exact reduced-word search for the submitted results and use this notebook's comparison figure in the discussion or poster.
"""
    ),
    code(
        r"""
summary = {
    "word_convention": "algebraic: tuple (g1,...,gL) represents G(g1)...G(gL)",
    "corrected_m_minus_one_lengths": [6, 4, 3, 2, 1, 1, 1, 1],
    "central_phase_real": float(central_phase.real),
    "central_phase_imag": float(central_phase.imag),
    "central_scalar_residual": float(np.linalg.norm(c_matrix - central_phase * I2)),
    "raw_family_candidates_through_length_13": len(family_candidates),
    "projectively_distinct_family_matrices": len(projective_representatives),
    "exact_candidates_through_length_13": exact_candidate_count,
    "exact_search_elapsed_seconds": exact_elapsed,
    "comparison": comparison.to_dict(orient="records"),
}

summary_path = output_dir / "fixed_eight_tail_ansatz_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("saved:", summary_path.resolve())
print("all checks passed")
"""
    ),
]


notebook = nbf.v4.new_notebook(
    cells=cells,
    metadata={
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3",
        },
    },
)

nbf.write(notebook, OUTPUT)
print(f"wrote {OUTPUT}")
