from pathlib import Path

import nbformat as nbf


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "exact_projective_quotient_bfs.ipynb"


def markdown(source: str):
    return nbf.v4.new_markdown_cell(source.strip())


def code(source: str):
    return nbf.v4.new_code_cell(source.strip())


cells = [
    markdown(
        r"""
# Exact projective quotient Cayley-graph BFS for Fibonacci braids

The teammate's original proposal used the fixed family

$$
g=(\Delta^2)^m q.
$$

Here $q\in Q$ and $|Q|=8$.

Factoring out the central element replaces repeated projectively equivalent braid words by one quotient state. For a length budget $L$, let $Q_L$ contain one shortest braid representative of every quotient state in the radius-$L$ ball:

$$
Q_0\subset Q_1\subset\cdots\subset Q_L.
$$

This notebook constructs that ball with breadth-first search, evaluates one representative per quotient state, and verifies the result against an exhaustive freely reduced-word search for H, T, and X. Constructing the full $Q_L$ is itself a symmetry-reduced exhaustive search; it is not a non-enumerative shortcut. Its benefit is exact removal of central-equivalent duplicates and reuse across target gates.

The existing `scratch/1.ipynb` and `scratch/2.ipynb` notebooks are left unchanged. All outputs are saved beside this notebook, and all tables include complete braid strings without truncation.
"""
    ),
    markdown(
        r"""
## Word convention

This notebook follows algebraic order, matching the teammate's notes:

$$
(g_1,g_2,\ldots,g_L)\longmapsto G(g_1)G(g_2)\cdots G(g_L).
$$

Thus `(1, 2)` denotes $\sigma_1\sigma_2$. The submission code uses chronological order; reverse a tuple when translating the same written product between the two conventions.
"""
    ),
    code(
        r"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

pd.set_option("display.max_colwidth", None)
pd.set_option("display.width", 260)
np.set_printoptions(precision=8, suppress=True)

cwd = Path.cwd()
directory_name = "exact_projective_quotient_bfs"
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
## 1. Fibonacci representation and projective distance

For the three-anyon encoding, $\sigma_1=R$ and $\sigma_2=FRF$.

with

$$
F=\begin{pmatrix}
\phi^{-1}&\phi^{-1/2}\\
\phi^{-1/2}&-\phi^{-1}
\end{pmatrix}.
$$

$$
R=\operatorname{diag}(e^{-4\pi i/5},e^{3\pi i/5}).
$$

The challenge metric ignores global phase:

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
    matrix = I2.copy()
    for symbol in word:
        matrix = matrix @ GENERATORS[int(symbol)]
    return matrix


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
## 2. Why the center should be quotiented out

Let

$$
x=\sigma_1\sigma_2\sigma_1=\Delta.
$$

$$
y=\sigma_1\sigma_2.
$$

$$
c=x^2=\Delta^2=y^3.
$$

In the Fibonacci representation, $c$ is a scalar matrix. In the abstract group,

$$
B_3/\langle\Delta^2\rangle\cong PSL(2,\mathbb Z).
$$

Therefore, words in the same quotient class differ by a central power and have the same projective action.
"""
    ),
    code(
        r"""
X_WORD = (1, 2, 1)
Y_WORD = (1, 2)
C_WORD = X_WORD + X_WORD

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
print("rho(Delta^2) =", central_phase, "* I")
"""
    ),
    markdown(
        r"""
## 3. Quotient ball $Q_L$, exactness, and search cost

For a quotient element $h\in PSL(2,\mathbb Z)$, let $q(h)$ be one shortest braid word representing it. Define

$$
Q_L=\{q(h):\ell(q(h))\le L\}.
$$

This is exact for a projective length budget:

1. For every braid $w$ with $\ell(w)\le L$, the BFS representative of its quotient class satisfies $\ell(q([w]))\le\ell(w)\le L$.
2. Because the kernel of $B_3\to PSL(2,\mathbb Z)$ is $\langle\Delta^2\rangle$, there is an integer $m$ such that $w=(\Delta^2)^m q([w])$.
3. Since $\rho(\Delta^2)$ is scalar, $d(U,\rho(w))=d(U,\rho(q([w])))$.
4. Conversely, every $q\in Q_L$ is itself a braid word of length at most $L$.

Hence

$$
\min_{\ell(w)\le L}d(U,\rho(w))
=
\min_{q\in Q_L}d(U,\rho(q)).
$$

If all quotient states are retained, the quotient BFS is an exact projective search, not a heuristic. It is still exponential enumeration: finding the complete $Q_L$ means visiting the full quotient ball. Pruning or capping the frontier would reduce the work but would turn the method into a heuristic.
"""
    ),
    markdown(
        r"""
## 4. Quotient representation and BFS

Use the standard map into $PSL(2,\mathbb Z)$:

$$
\sigma_1\mapsto
\begin{pmatrix}1&1\\0&1\end{pmatrix}.
$$

$$
\sigma_2\mapsto
\begin{pmatrix}1&0\\-1&1\end{pmatrix}.
$$

Matrices $M$ and $-M$ represent the same PSL element. The BFS canonicalizes that sign and stores only the first, hence shortest, word reaching each state.
"""
    ),
    code(
        r"""
PSL_GENERATORS = {
    1: np.array([[1, 1], [0, 1]], dtype=np.int64),
    -1: np.array([[1, -1], [0, 1]], dtype=np.int64),
    2: np.array([[1, 0], [-1, 1]], dtype=np.int64),
    -2: np.array([[1, 0], [1, 1]], dtype=np.int64),
}


def psl_key(matrix):
    values = tuple(int(value) for value in np.asarray(matrix).ravel())
    for value in values:
        if value != 0:
            return tuple(-entry for entry in values) if value < 0 else values
    raise ValueError("a PSL matrix cannot be zero")


def freely_reduced_exact_count(length):
    return 1 if length == 0 else 4 * 3 ** (length - 1)


def freely_reduced_cumulative_count(length):
    return 1 + 2 * (3 ** length - 1)


def exact_quotient_bfs(targets, maximum_length=13, tolerance=1e-14):
    started = time.perf_counter()
    identity_psl = np.eye(2, dtype=np.int64)
    identity_state = {
        "psl": identity_psl,
        "word": (),
        "matrix": I2.copy(),
        "length": 0,
    }

    seen = {psl_key(identity_psl): identity_state}
    frontier = [identity_state]
    best = {
        name: {
            "error": proxy_distance(target, I2),
            "word": (),
            "matrix": I2.copy(),
        }
        for name, target in targets.items()
    }

    result_rows = []
    count_rows = []
    max_factorization_discrepancy = 0.0

    for target_name, target in targets.items():
        result_rows.append({
            "target": target_name,
            "maximum length": 0,
            "Q sphere size": 1,
            "Q cumulative size": 1,
            "Q cumulative proxy distance": best[target_name]["error"],
            "Q cumulative word length": 0,
            "Q cumulative word": "identity",
        })

    count_rows.append({
        "length": 0,
        "Q sphere size": 1,
        "Q cumulative size": 1,
        "free-word exact count": 1,
        "free-word cumulative count": 1,
        "exact-layer reduction factor": 1.0,
        "cumulative reduction factor": 1.0,
    })

    for length in range(1, maximum_length + 1):
        next_by_key = {}

        for state in frontier:
            for symbol in SYMBOLS:
                symbol = int(symbol)
                quotient_matrix = state["psl"] @ PSL_GENERATORS[symbol]
                key = psl_key(quotient_matrix)
                fib_matrix = state["matrix"] @ GENERATORS[symbol]

                existing = seen.get(key)
                if existing is None:
                    existing = next_by_key.get(key)

                if existing is not None:
                    # Equal quotient states may differ only by a central phase.
                    discrepancy = proxy_distance(existing["matrix"], fib_matrix)
                    max_factorization_discrepancy = max(
                        max_factorization_discrepancy, discrepancy
                    )
                    continue

                word = state["word"] + (symbol,)
                next_by_key[key] = {
                    "psl": quotient_matrix,
                    "word": word,
                    "matrix": fib_matrix,
                    "length": length,
                }

        frontier = list(next_by_key.values())
        seen.update(next_by_key)

        for target_name, target in targets.items():
            current_best = best[target_name]
            for state in frontier:
                error = proxy_distance(target, state["matrix"])
                if error < current_best["error"] - tolerance:
                    current_best = {
                        "error": error,
                        "word": state["word"],
                        "matrix": state["matrix"].copy(),
                    }
            best[target_name] = current_best
            result_rows.append({
                "target": target_name,
                "maximum length": length,
                "Q sphere size": len(frontier),
                "Q cumulative size": len(seen),
                "Q cumulative proxy distance": current_best["error"],
                "Q cumulative word length": len(current_best["word"]),
                "Q cumulative word": format_word(current_best["word"]),
            })

        free_exact = freely_reduced_exact_count(length)
        free_cumulative = freely_reduced_cumulative_count(length)
        count_rows.append({
            "length": length,
            "Q sphere size": len(frontier),
            "Q cumulative size": len(seen),
            "free-word exact count": free_exact,
            "free-word cumulative count": free_cumulative,
            "exact-layer reduction factor": free_exact / len(frontier),
            "cumulative reduction factor": free_cumulative / len(seen),
        })

    elapsed = time.perf_counter() - started
    if max_factorization_discrepancy >= 2e-12:
        raise AssertionError(
            "the Fibonacci representation was inconsistent on a quotient state: "
            f"{max_factorization_discrepancy}"
        )

    return {
        "results": pd.DataFrame(result_rows),
        "counts": pd.DataFrame(count_rows),
        "best": best,
        "states": seen,
        "elapsed": elapsed,
        "max_factorization_discrepancy": max_factorization_discrepancy,
    }


quotient_search = exact_quotient_bfs(TARGETS, maximum_length=13)
quotient_results = quotient_search["results"]
quotient_counts = quotient_search["counts"]

print(f"Q_13 cumulative states: {len(quotient_search['states']):,}")
print(f"exact quotient BFS elapsed: {quotient_search['elapsed']:.3f} s")
print(
    "largest projective discrepancy between duplicate quotient paths:",
    f"{quotient_search['max_factorization_discrepancy']:.3e}",
)
display(quotient_counts)
"""
    ),
    markdown(
        r"""
## 5. How the original eight tails sit inside the quotient ball $Q_L$

The BFS automatically discovers central cancellations and shortest representatives. No handwritten special case for $m=-1$ is needed.
"""
    ),
    code(
        r"""
ORIGINAL_Q = {
    "1": (),
    "y": Y_WORD,
    "x": X_WORD,
    "y^2": Y_WORD + Y_WORD,
    "xy": X_WORD + Y_WORD,
    "yx": Y_WORD + X_WORD,
    "xy^2": X_WORD + Y_WORD + Y_WORD,
    "y^2x": Y_WORD + Y_WORD + X_WORD,
}


def quotient_matrix_for_word(word):
    matrix = np.eye(2, dtype=np.int64)
    for symbol in word:
        matrix = matrix @ PSL_GENERATORS[int(symbol)]
    return matrix


original_q_rows = []
for name, word in ORIGINAL_Q.items():
    key = psl_key(quotient_matrix_for_word(word))
    shortest = quotient_search["states"][key]
    original_q_rows.append({
        "tail": name,
        "written tail length": len(word),
        "shortest projective length": shortest["length"],
        "shortest projective representative": format_word(shortest["word"]),
    })

original_tail_table = pd.DataFrame(original_q_rows)
display(original_tail_table)
original_tail_table.to_csv(output_dir / "original_eight_tail_quotient_lengths.csv", index=False)

assert original_tail_table["shortest projective length"].max() == 3
assert psl_key(quotient_matrix_for_word((1, 1))) in quotient_search["states"]
print("sigma1 sigma1 is present in Q_2, so the H result at L=2 is retained.")
"""
    ),
    markdown(
        r"""
## 6. Independent exhaustive freely reduced-word search

The exact quotient BFS is the primary symmetry-reduced algorithm. The free-word search below is retained only as an independent audit. It enumerates all

$$
1+2(3^{13}-1)=3{,}188{,}645
$$

freely reduced words. Equal-length matrix batches make this audit fast, but its peak candidate array is much larger than the quotient BFS state set.
"""
    ),
    code(
        r"""
GENERATOR_MATRICES = np.stack([GENERATORS[int(symbol)] for symbol in SYMBOLS])
INVERSE_INDEX = np.array([
    int(np.flatnonzero(SYMBOLS == INVERSE[int(symbol)])[0])
    for symbol in SYMBOLS
], dtype=np.int8)


def decode_word(encoded, length):
    indices = []
    value = int(encoded)
    for _ in range(length):
        indices.append(value & 3)
        value >>= 2
    return tuple(int(SYMBOLS[index]) for index in reversed(indices))


def exhaustive_free_word_search(targets, maximum_length=13, tolerance=1e-14):
    started = time.perf_counter()
    rows = []
    best = {}

    for target_name, target in targets.items():
        error = proxy_distance(target, I2)
        best[target_name] = {"error": error, "word": (), "matrix": I2.copy()}
        rows.append({
            "target": target_name,
            "maximum length": 0,
            "free cumulative proxy distance": error,
            "free cumulative word length": 0,
            "free cumulative word": "identity",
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

        assert matrices.shape[0] == freely_reduced_exact_count(length)

        for target_name, target in targets.items():
            overlaps = np.abs(
                np.einsum("ij,nij->n", target.conj(), matrices, optimize=True)
            ) / 2.0
            index = int(np.argmax(overlaps))
            error = float(max(0.0, 1.0 - min(1.0, overlaps[index])))
            word = decode_word(codes[index], length)

            if error < best[target_name]["error"] - tolerance:
                best[target_name] = {
                    "error": error,
                    "word": word,
                    "matrix": matrices[index].copy(),
                }

            current = best[target_name]
            rows.append({
                "target": target_name,
                "maximum length": length,
                "free cumulative proxy distance": current["error"],
                "free cumulative word length": len(current["word"]),
                "free cumulative word": format_word(current["word"]),
            })

    return {
        "results": pd.DataFrame(rows),
        "best": best,
        "elapsed": time.perf_counter() - started,
        "candidate_count": freely_reduced_cumulative_count(maximum_length),
    }


free_search = exhaustive_free_word_search(TARGETS, maximum_length=13)
free_results = free_search["results"]
print(f"free-word candidates: {free_search['candidate_count']:,}")
print(f"free-word audit elapsed: {free_search['elapsed']:.3f} s")
"""
    ),
    markdown(
        r"""
## 7. Length-by-length exactness audit

The two searches may return different strings when several gates tie, but their cumulative optimal distances must agree at every length.
"""
    ),
    code(
        r"""
audit = quotient_results.merge(
    free_results,
    on=["target", "maximum length"],
    validate="one_to_one",
)
audit["absolute distance discrepancy"] = np.abs(
    audit["Q cumulative proxy distance"]
    - audit["free cumulative proxy distance"]
)

maximum_discrepancy = float(audit["absolute distance discrepancy"].max())
assert maximum_discrepancy < 2e-14

audit_summary = audit.groupby("target", as_index=False).agg(
    maximum_distance_discrepancy=("absolute distance discrepancy", "max"),
    Q_13_distance=("Q cumulative proxy distance", "last"),
    free_13_distance=("free cumulative proxy distance", "last"),
)
display(audit_summary)
print("all 42 target/length comparisons agree")

quotient_results.to_csv(output_dir / "exact_quotient_h_t_x_by_length.csv", index=False)
quotient_counts.to_csv(output_dir / "exact_quotient_state_counts.csv", index=False)
audit.to_csv(output_dir / "exact_quotient_vs_free_word_audit.csv", index=False)
"""
    ),
    markdown(
        r"""
## 8. Final H/T/X strings and errors

The exact quotient-BFS result is the primary result. The free-word columns are included to make the independent audit transparent.
"""
    ),
    code(
        r"""
comparison_rows = []
for target_name, target in TARGETS.items():
    q_best = quotient_search["best"][target_name]
    free_best = free_search["best"][target_name]
    comparison_rows.append({
        "target": target_name,
        "exact quotient-BFS length": len(q_best["word"]),
        "exact quotient-BFS word": format_word(q_best["word"]),
        "exact quotient-BFS proxy distance": q_best["error"],
        "exact quotient-BFS operator distance": operator_distance_up_to_phase(
            target, q_best["matrix"]
        ),
        "free-search length": len(free_best["word"]),
        "free-search word": format_word(free_best["word"]),
        "free-search proxy distance": free_best["error"],
        "absolute proxy discrepancy": abs(q_best["error"] - free_best["error"]),
    })

comparison = pd.DataFrame(comparison_rows)
display(
    comparison.style.format({
        "exact quotient-BFS proxy distance": "{:.9e}",
        "exact quotient-BFS operator distance": "{:.9e}",
        "free-search proxy distance": "{:.9e}",
        "absolute proxy discrepancy": "{:.3e}",
    }).set_properties(
        subset=["exact quotient-BFS word", "free-search word"],
        **{"white-space": "normal", "min-width": "280px"},
    )
)
comparison.to_csv(output_dir / "exact_quotient_vs_free_word_summary.csv", index=False)
"""
    ),
    markdown(
        r"""
## 9. Fixed eight tails versus the complete quotient ball $Q_L$

The original eight-tail family is retained only as a baseline. For each original tail, use its shortest quotient representative. The exact quotient BFS adds every missing quotient state at the next graph-distance layer.
"""
    ),
    code(
        r"""
fixed_tail_states = []
seen_fixed_keys = set()
for word in ORIGINAL_Q.values():
    key = psl_key(quotient_matrix_for_word(word))
    if key not in seen_fixed_keys:
        fixed_tail_states.append(quotient_search["states"][key])
        seen_fixed_keys.add(key)

fixed_rows = []
for target_name, target in TARGETS.items():
    for maximum_length in range(14):
        eligible = [
            state for state in fixed_tail_states
            if state["length"] <= maximum_length
        ]
        best_error = min(proxy_distance(target, state["matrix"]) for state in eligible)
        fixed_rows.append({
            "target": target_name,
            "maximum length": maximum_length,
            "fixed-eight proxy distance": best_error,
        })

fixed_results = pd.DataFrame(fixed_rows)
plot_data = audit.merge(
    fixed_results,
    on=["target", "maximum length"],
    validate="one_to_one",
)

fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5), sharey=True)
for axis, target_name in zip(axes, TARGETS):
    selected = plot_data[plot_data["target"] == target_name]
    axis.plot(
        selected["maximum length"],
        selected["fixed-eight proxy distance"],
        color="tab:orange",
        marker="s",
        linestyle="--",
        linewidth=2,
        label="fixed eight tails",
    )
    axis.plot(
        selected["maximum length"],
        selected["free cumulative proxy distance"],
        color="tab:blue",
        marker="o",
        linewidth=3,
        alpha=0.55,
        label="all freely reduced words",
    )
    axis.plot(
        selected["maximum length"],
        selected["Q cumulative proxy distance"],
        color="tab:green",
        marker="x",
        linestyle=":",
        linewidth=2.2,
        markersize=8,
        label="complete quotient ball Q_L",
    )
    axis.set_yscale("log")
    axis.set_title(target_name)
    axis.set_xlabel("maximum physical word length L")
    axis.grid(alpha=0.25)

axes[0].set_ylabel("cumulative best proxy distance")
axes[0].legend(fontsize=8.5)
fig.suptitle("Fixed eight tails, exact quotient BFS, and free-word search")
fig.tight_layout()
accuracy_figure = output_dir / "fixed_eight_tail_vs_exact_quotient_accuracy.png"
fig.savefig(accuracy_figure, dpi=220, bbox_inches="tight")
plt.show()

fig, axis = plt.subplots(figsize=(8.2, 5.0))
axis.plot(
    quotient_counts["length"],
    quotient_counts["free-word cumulative count"],
    marker="o",
    linewidth=2.5,
    label="freely reduced words",
)
axis.plot(
    quotient_counts["length"],
    quotient_counts["Q cumulative size"],
    marker="s",
    linewidth=2.5,
    label="distinct quotient states in Q_L",
)
axis.set_yscale("log")
axis.set_xlabel("maximum length L")
axis.set_ylabel("cumulative candidates")
axis.set_title("Candidate growth after quotient deduplication")
axis.grid(alpha=0.25)
axis.legend()
fig.tight_layout()
count_figure = output_dir / "quotient_state_vs_free_word_growth.png"
fig.savefig(count_figure, dpi=220, bbox_inches="tight")
plt.show()

print("saved:", accuracy_figure.resolve())
print("saved:", count_figure.resolve())
"""
    ),
    markdown(
        r"""
## 10. Conclusions

1. The fixed eight-tail family was only a small seed, not the final search space.
2. Growing $Q_L$ by quotient BFS automatically includes $\sigma_1^2$ at length 2 and the optimal H representative at length 13.
3. The center is used to remove projectively irrelevant duplicates; powers of the center are not expected to improve the projective gate themselves.
4. Through length 13, the freely reduced search evaluates 3,188,645 words, whereas $Q_{13}$ contains 49,146 cumulative quotient states.
5. The exact quotient BFS reproduces the H/T/X free-search optimum at every length from 0 through 13.
6. The method remains exponential, but the quotient removes central and braid-relation duplicates before expensive target comparisons.
7. Retaining the full frontier makes the method exact. Beam pruning or a fixed cap would turn it back into a heuristic.
8. Constructing the complete $Q_L$ is still exponential enumeration, even though it is much smaller than the freely reduced-word tree.

For the challenge's global-phase-invariant metric, exact projective quotient BFS is the preferred implementation. If global phase later becomes physically significant, the central exponent must also be tracked.
"""
    ),
    code(
        r"""
last_counts = quotient_counts.iloc[-1]
summary = {
    "word_convention": "algebraic: tuple (g1,...,gL) represents G(g1)...G(gL)",
    "maximum_length": 13,
    "central_phase_real": float(central_phase.real),
    "central_phase_imag": float(central_phase.imag),
    "central_scalar_residual": float(np.linalg.norm(c_matrix - central_phase * I2)),
    "Q_13_sphere_size": int(last_counts["Q sphere size"]),
    "Q_13_cumulative_size": int(last_counts["Q cumulative size"]),
    "free_length_13_exact_count": int(last_counts["free-word exact count"]),
    "free_through_13_cumulative_count": int(last_counts["free-word cumulative count"]),
    "length_13_layer_reduction_factor": float(
        last_counts["exact-layer reduction factor"]
    ),
    "through_13_cumulative_reduction_factor": float(
        last_counts["cumulative reduction factor"]
    ),
    "exact_quotient_bfs_elapsed_seconds": quotient_search["elapsed"],
    "free_word_audit_elapsed_seconds": free_search["elapsed"],
    "maximum_length_by_length_distance_discrepancy": maximum_discrepancy,
    "comparison": comparison.to_dict(orient="records"),
}

summary_path = output_dir / "exact_projective_quotient_bfs_summary.json"
summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print("saved:", summary_path.resolve())
print("all exact quotient-BFS checks passed")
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
        "language_info": {"name": "python", "version": "3"},
    },
)

nbf.write(notebook, OUTPUT)
print(f"wrote {OUTPUT}")
