"""NBQSS 2026 Student Challenge #9 — required exhaustive compiler.

This module implements exactly the required part of
"Compiling Quantum Gates from Elementary Braids":

* Fibonacci F and R data and the elementary B3 braid representation;
* numerical sanity checks (unitarity, F^2 = I, and Yang--Baxter relation);
* chronological braid-word evaluation;
* exhaustive enumeration of every reduced word through a chosen length;
* exact-length and cumulative-best approximations to H and T;
* CSV, JSON, and log-distance plot output.

Word convention
---------------
A tuple ``(g1, ..., gL)`` is chronological: ``g1`` acts first.  Therefore its
matrix is ``G(gL) ... G(g1)``.  Symbols +1/-1 and +2/-2 denote sigma_1 and
sigma_2 and their inverses.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DTYPE = np.complex128
I2 = np.eye(2, dtype=DTYPE)
TIE_TOLERANCE = 1e-14

GOLDEN_RATIO = (1.0 + math.sqrt(5.0)) / 2.0
F = np.array(
    [
        [1.0 / GOLDEN_RATIO, 1.0 / math.sqrt(GOLDEN_RATIO)],
        [1.0 / math.sqrt(GOLDEN_RATIO), -1.0 / GOLDEN_RATIO],
    ],
    dtype=DTYPE,
)

R_VACUUM = np.exp(-4j * np.pi / 5.0)
R_TAU = np.exp(3j * np.pi / 5.0)
R = np.diag([R_VACUUM, R_TAU]).astype(DTYPE)

SIGMA1 = R
SIGMA2 = F @ R @ F

# Stable iteration order is also the deterministic tie-break order.
SYMBOLS = (1, -1, 2, -2)
GENERATORS = {
    1: SIGMA1,
    -1: SIGMA1.conj().T,
    2: SIGMA2,
    -2: SIGMA2.conj().T,
}
INVERSE = {1: -1, -1: 1, 2: -2, -2: 2}
SYMBOL_NAMES = {1: "sigma1", -1: "sigma1^-1", 2: "sigma2", -2: "sigma2^-1"}

H = np.array([[1, 1], [1, -1]], dtype=DTYPE) / math.sqrt(2.0)
T = np.diag([1.0, np.exp(1j * np.pi / 4.0)]).astype(DTYPE)
TARGETS = {"H": H, "T": T}


def phase_overlap(u: np.ndarray, v: np.ndarray) -> float:
    """Return |Tr(u^dagger v)| / dimension."""
    if u.shape != v.shape or u.ndim != 2 or u.shape[0] != u.shape[1]:
        raise ValueError("u and v must be equal-size square matrices")
    return float(abs(np.vdot(u, v)) / u.shape[0])


def proxy_distance(u: np.ndarray, v: np.ndarray) -> float:
    """Return 1 - |Tr(u^dagger v)| / dimension, clipped for roundoff."""
    overlap = float(np.clip(phase_overlap(u, v), 0.0, 1.0))
    return 1.0 - overlap


def operator_distance_up_to_phase(u: np.ndarray, v: np.ndarray) -> float:
    """Return min_phase ||u - exp(i phase) v||_op for 2x2 unitaries."""
    if u.shape != (2, 2) or v.shape != (2, 2):
        raise ValueError("operator distance here is implemented for 2x2 matrices")
    relative = u.conj().T @ v
    eigenvalues = np.linalg.eigvals(relative)
    relative_eigenphase = float(np.angle(eigenvalues[0] / eigenvalues[1]))
    return 2.0 * abs(math.sin(relative_eigenphase / 4.0))


def evaluate_word(word: Sequence[int]) -> np.ndarray:
    """Evaluate a chronological word over {+/-1,+/-2}."""
    matrix = I2.copy()
    for raw_symbol in word:
        symbol = int(raw_symbol)
        if symbol not in GENERATORS:
            raise ValueError(f"invalid braid symbol: {raw_symbol}")
        matrix = GENERATORS[symbol] @ matrix
    return matrix


def inverse_word(word: Sequence[int]) -> tuple[int, ...]:
    """Return the chronological word representing the inverse operation."""
    return tuple(INVERSE[int(symbol)] for symbol in reversed(word))


def format_word(word: Sequence[int]) -> str:
    """Format a word as an ASCII string suitable for CSV and terminals."""
    return "identity" if not word else " ".join(SYMBOL_NAMES[int(x)] for x in word)


def exact_reduced_word_count(length: int) -> int:
    """Number of freely reduced words of exact length over four symbols."""
    if length < 0:
        raise ValueError("length must be nonnegative")
    return 1 if length == 0 else 4 * 3 ** (length - 1)


def cumulative_reduced_word_count(maximum_length: int) -> int:
    """Number of freely reduced words from length zero through maximum_length."""
    if maximum_length < 0:
        raise ValueError("maximum_length must be nonnegative")
    return 1 + 2 * (3**maximum_length - 1)


def sanity_checks(tolerance: float = 1e-12) -> dict[str, float]:
    """Run and return all required matrix consistency residuals."""
    residuals = {
        "F_unitarity": float(np.linalg.norm(F.conj().T @ F - I2)),
        "F_squared_identity": float(np.linalg.norm(F @ F - I2)),
        "sigma1_unitarity": float(np.linalg.norm(SIGMA1.conj().T @ SIGMA1 - I2)),
        "sigma2_unitarity": float(np.linalg.norm(SIGMA2.conj().T @ SIGMA2 - I2)),
        "braid_relation": float(
            np.linalg.norm(
                SIGMA1 @ SIGMA2 @ SIGMA1 - SIGMA2 @ SIGMA1 @ SIGMA2
            )
        ),
        "word_inverse_sigma1": float(np.linalg.norm(evaluate_word((1, -1)) - I2)),
        "word_inverse_sigma2": float(np.linalg.norm(evaluate_word((2, -2)) - I2)),
        "word_braid_relation": float(
            np.linalg.norm(evaluate_word((1, 2, 1)) - evaluate_word((2, 1, 2)))
        ),
    }
    failures = {name: value for name, value in residuals.items() if value >= tolerance}
    if failures:
        raise AssertionError(f"matrix sanity checks failed: {failures}")

    global_phase = np.exp(0.371j)
    if proxy_distance(H, global_phase * H) >= tolerance:
        raise AssertionError("distance is not invariant under global phase")
    return residuals


@dataclass(frozen=True)
class Candidate:
    """Best candidate at one exact or cumulative length."""

    proxy_error: float
    word: tuple[int, ...]
    matrix: np.ndarray


@dataclass(frozen=True)
class SearchResult:
    """Complete exhaustive-search result."""

    table: pd.DataFrame
    exact_best: dict[str, tuple[Candidate, ...]]
    cumulative_best: dict[str, tuple[Candidate, ...]]
    evaluated_counts: tuple[int, ...]
    elapsed_seconds: float


def exhaustive_reduced_search(
    targets: Mapping[str, np.ndarray],
    maximum_length: int,
    progress: Callable[[int, int], None] | None = None,
) -> SearchResult:
    """Enumerate every reduced word once and optimize all targets together.

    Immediate inverse pairs are omitted.  No heuristic pruning, random
    sampling, or beam search is used, so every reported exact-length minimum
    is exhaustive for the freely reduced search space.
    """
    if maximum_length < 1:
        raise ValueError("maximum_length must be at least one")
    if not targets:
        raise ValueError("at least one target is required")

    normalized_targets: dict[str, np.ndarray] = {}
    for name, target in targets.items():
        matrix = np.asarray(target, dtype=DTYPE)
        if matrix.shape != (2, 2):
            raise ValueError(f"target {name!r} is not a 2x2 matrix")
        normalized_targets[str(name)] = matrix

    identity_candidates = {
        name: Candidate(proxy_distance(target, I2), tuple(), I2.copy())
        for name, target in normalized_targets.items()
    }
    best_exact_lists: dict[str, list[Candidate | None]] = {
        name: [identity_candidates[name]] + [None] * maximum_length
        for name in normalized_targets
    }
    evaluated_counts = [1] + [0] * maximum_length
    chronological_word: list[int] = []
    started = time.perf_counter()

    def visit(matrix: np.ndarray, last_symbol: int | None, depth: int) -> None:
        if depth > 0:
            evaluated_counts[depth] += 1
            word_tuple = tuple(chronological_word)
            for target_name, target in normalized_targets.items():
                error = proxy_distance(target, matrix)
                current = best_exact_lists[target_name][depth]
                if current is None or error < current.proxy_error - TIE_TOLERANCE:
                    best_exact_lists[target_name][depth] = Candidate(
                        error, word_tuple, matrix.copy()
                    )

        if depth == maximum_length:
            return

        for symbol in SYMBOLS:
            if last_symbol is not None and symbol == INVERSE[last_symbol]:
                continue
            chronological_word.append(symbol)
            visit(GENERATORS[symbol] @ matrix, symbol, depth + 1)
            chronological_word.pop()

        if progress is not None and depth == 0:
            progress(sum(evaluated_counts), cumulative_reduced_word_count(maximum_length))

    visit(I2.copy(), None, 0)
    elapsed = time.perf_counter() - started

    expected_counts = [exact_reduced_word_count(length) for length in range(maximum_length + 1)]
    if evaluated_counts != expected_counts:
        raise AssertionError(
            f"enumeration count mismatch: got {evaluated_counts}, expected {expected_counts}"
        )

    exact_best: dict[str, tuple[Candidate, ...]] = {}
    cumulative_best: dict[str, tuple[Candidate, ...]] = {}
    rows: list[dict[str, float | int | str]] = []

    for target_name in normalized_targets:
        exact_candidates = best_exact_lists[target_name]
        if any(candidate is None for candidate in exact_candidates):
            raise AssertionError(f"missing exact candidate for target {target_name}")
        exact_tuple = tuple(candidate for candidate in exact_candidates if candidate is not None)
        exact_best[target_name] = exact_tuple

        running: list[Candidate] = []
        best_so_far = exact_tuple[0]
        for length, exact_candidate in enumerate(exact_tuple):
            # Equivalent words can differ at ~1e-15 from roundoff.  Keep the
            # shorter existing word unless the improvement is numerically real.
            if exact_candidate.proxy_error < best_so_far.proxy_error - TIE_TOLERANCE:
                best_so_far = exact_candidate
            running.append(best_so_far)
            rows.append(
                {
                    "target": target_name,
                    "maximum_length": length,
                    "words_at_exact_length": evaluated_counts[length],
                    "words_through_length": sum(evaluated_counts[: length + 1]),
                    "exact_proxy_distance": exact_candidate.proxy_error,
                    "cumulative_proxy_distance": best_so_far.proxy_error,
                    "exact_operator_distance": operator_distance_up_to_phase(
                        normalized_targets[target_name], exact_candidate.matrix
                    ),
                    "cumulative_operator_distance": operator_distance_up_to_phase(
                        normalized_targets[target_name], best_so_far.matrix
                    ),
                    "exact_word": format_word(exact_candidate.word),
                    "cumulative_word": format_word(best_so_far.word),
                    "cumulative_word_length": len(best_so_far.word),
                }
            )
        cumulative_best[target_name] = tuple(running)

    table = pd.DataFrame(rows)
    return SearchResult(
        table=table,
        exact_best=exact_best,
        cumulative_best=cumulative_best,
        evaluated_counts=tuple(evaluated_counts),
        elapsed_seconds=elapsed,
    )


def _complex_matrix_payload(matrix: np.ndarray) -> list[list[list[float]]]:
    return [
        [[float(value.real), float(value.imag)] for value in row]
        for row in np.asarray(matrix)
    ]


def _scaling_fit(table: pd.DataFrame, target_name: str) -> dict[str, float]:
    selected = table[(table["target"] == target_name) & (table["maximum_length"] > 0)]
    x = selected["maximum_length"].to_numpy(dtype=float)
    y = np.log10(selected["cumulative_proxy_distance"].to_numpy(dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    predicted = slope * x + intercept
    total = float(np.sum((y - np.mean(y)) ** 2))
    residual = float(np.sum((y - predicted) ** 2))
    r_squared = 1.0 if total == 0.0 else 1.0 - residual / total
    return {
        "log10_error_slope_per_braid": float(slope),
        "log10_error_intercept": float(intercept),
        "r_squared": float(r_squared),
    }


def save_required_outputs(
    result: SearchResult,
    targets: Mapping[str, np.ndarray],
    output_directory: Path,
    residuals: Mapping[str, float],
) -> None:
    """Save all required tables, matrices, summary data, and the central plot."""
    output_directory.mkdir(parents=True, exist_ok=True)
    result.table.to_csv(output_directory / "brute_force_results.csv", index=False)

    plot_rows = result.table[result.table["maximum_length"] > 0]
    plt.figure(figsize=(8, 5.5))
    for target_name in targets:
        rows = plot_rows[plot_rows["target"] == target_name]
        plt.plot(
            rows["maximum_length"],
            np.log10(rows["cumulative_proxy_distance"]),
            marker="o",
            linewidth=2,
            label=target_name,
        )
    plt.xlabel("Maximum reduced braid-word length L")
    plt.ylabel("log10 cumulative best distance")
    plt.title("Fibonacci-braid exhaustive compilation")
    plt.grid(alpha=0.25)
    plt.legend(title="Target")
    plt.tight_layout()
    plt.savefig(output_directory / "accuracy_scaling.png", dpi=220)
    plt.close()

    final_payload: dict[str, object] = {
        "word_convention": "chronological; first symbol acts first",
        "distance": "1 - abs(Tr(U^dagger W))/2",
        "maximum_length": int(result.table["maximum_length"].max()),
        "total_words_evaluated": int(sum(result.evaluated_counts)),
        "elapsed_seconds": result.elapsed_seconds,
        "sanity_residuals": {name: float(value) for name, value in residuals.items()},
        "scaling_fits": {
            target_name: _scaling_fit(result.table, target_name)
            for target_name in targets
        },
        "targets": {},
    }
    target_payload = final_payload["targets"]
    assert isinstance(target_payload, dict)
    for target_name, target in targets.items():
        best = result.cumulative_best[target_name][-1]
        target_payload[target_name] = {
            "best_word": list(best.word),
            "best_word_formatted": format_word(best.word),
            "best_word_length": len(best.word),
            "proxy_distance": best.proxy_error,
            "operator_distance": operator_distance_up_to_phase(target, best.matrix),
            "target_matrix_real_imag": _complex_matrix_payload(target),
            "compiled_matrix_real_imag": _complex_matrix_payload(best.matrix),
        }

    with (output_directory / "required_summary.json").open("w", encoding="utf-8") as file:
        json.dump(final_payload, file, indent=2, ensure_ascii=False)


def run(maximum_length: int, output_directory: Path) -> SearchResult:
    residuals = sanity_checks()
    print("Required matrix sanity checks passed.")
    for name, value in residuals.items():
        print(f"  {name}: {value:.3e}")

    total = cumulative_reduced_word_count(maximum_length)
    print(f"Exhaustively evaluating {total:,} reduced words through L={maximum_length}...")
    result = exhaustive_reduced_search(TARGETS, maximum_length)
    save_required_outputs(result, TARGETS, output_directory, residuals)

    print(f"Search completed in {result.elapsed_seconds:.2f} s.")
    for target_name, target in TARGETS.items():
        best = result.cumulative_best[target_name][-1]
        print(f"{target_name}: length {len(best.word)}, word = {format_word(best.word)}")
        print(f"  proxy distance    = {best.proxy_error:.9e}")
        print(
            "  operator distance = "
            f"{operator_distance_up_to_phase(target, best.matrix):.9e}"
        )
    print(f"Saved required outputs in {output_directory.resolve()}")
    return result


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-length",
        type=int,
        default=13,
        help="largest reduced-word length to enumerate exhaustively (default: 13)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("required_output"),
        help="directory for CSV/JSON/PNG outputs (default: required_output)",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    run(arguments.max_length, arguments.output_dir)


if __name__ == "__main__":
    main()
