"""Independent numerical audit of every generated Challenge #9 output word."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SUBMISSION_DIRECTORY = Path(__file__).resolve().parent
WORKSPACE_ROOT = SUBMISSION_DIRECTORY.parent
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from challenge9_submission import challenge9_required as required


ADVANCED_SOURCE = SUBMISSION_DIRECTORY / "challenge9_advanced_complete.py"
REQUIRED_OUTPUT = SUBMISSION_DIRECTORY / "required_output"
ADVANCED_OUTPUT = SUBMISSION_DIRECTORY / "challenge9_advanced_output"


def load_advanced_module():
    spec = importlib.util.spec_from_file_location("challenge9_advanced_audit", ADVANCED_SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load {ADVANCED_SOURCE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def parse_required_word(value: str) -> tuple[int, ...]:
    if value == "identity":
        return tuple()
    mapping = {"sigma1": 1, "sigma1^-1": -1, "sigma2": 2, "sigma2^-1": -2}
    return tuple(mapping[token] for token in value.split())


def parse_integer_word(value: str) -> tuple[int, ...]:
    return tuple(int(token) for token in value.split()) if value else tuple()


def validate_required() -> dict[str, float | int]:
    required.sanity_checks()
    table = pd.read_csv(REQUIRED_OUTPUT / "brute_force_results.csv")
    targets = required.TARGETS
    maximum_length = int(table["maximum_length"].max())
    expected_rows = len(targets) * (maximum_length + 1)
    if len(table) != expected_rows:
        raise AssertionError(f"required CSV has {len(table)} rows, expected {expected_rows}")

    maximum_metric_discrepancy = 0.0
    for row in table.itertuples(index=False):
        target = targets[row.target]
        exact_word = parse_required_word(row.exact_word)
        cumulative_word = parse_required_word(row.cumulative_word)
        if len(exact_word) != row.maximum_length:
            raise AssertionError("an exact word has the wrong length")
        if len(cumulative_word) != row.cumulative_word_length:
            raise AssertionError("a cumulative word has the wrong length")
        if row.words_at_exact_length != required.exact_reduced_word_count(row.maximum_length):
            raise AssertionError("an exhaustive word count is incorrect")

        exact_matrix = required.evaluate_word(exact_word)
        cumulative_matrix = required.evaluate_word(cumulative_word)
        recalculated = (
            required.proxy_distance(target, exact_matrix),
            required.proxy_distance(target, cumulative_matrix),
            required.operator_distance_up_to_phase(target, exact_matrix),
            required.operator_distance_up_to_phase(target, cumulative_matrix),
        )
        recorded = (
            row.exact_proxy_distance,
            row.cumulative_proxy_distance,
            row.exact_operator_distance,
            row.cumulative_operator_distance,
        )
        maximum_metric_discrepancy = max(
            maximum_metric_discrepancy,
            *(abs(float(a) - float(b)) for a, b in zip(recalculated, recorded)),
        )

    for target_name in targets:
        rows = table[table["target"] == target_name].sort_values("maximum_length")
        errors = rows["cumulative_proxy_distance"].to_numpy()
        if np.any(np.diff(errors) > 1e-13):
            raise AssertionError(f"cumulative envelope is not monotone for {target_name}")

    summary = json.loads((REQUIRED_OUTPUT / "required_summary.json").read_text())
    if summary["total_words_evaluated"] != required.cumulative_reduced_word_count(maximum_length):
        raise AssertionError("required summary has an incorrect total count")
    if maximum_metric_discrepancy > 1e-11:
        raise AssertionError(f"required output metric discrepancy: {maximum_metric_discrepancy}")

    return {
        "rows_checked": len(table),
        "reduced_words_exhaustively_searched": summary["total_words_evaluated"],
        "maximum_metric_discrepancy": maximum_metric_discrepancy,
    }


def validate_advanced() -> dict[str, float | int]:
    advanced = load_advanced_module()
    advanced.check_one_qubit_representation()
    advanced.check_balanced_commutator()
    advanced.check_six_anyon_representation()

    target_matrices = {"H": advanced.H, "T": advanced.T, "X": advanced.X}
    sk_table = pd.read_csv(ADVANCED_OUTPUT / "sk_convergence.csv")
    name_mapping = {"sigma1": 1, "sigma1^-1": -1, "sigma2": 2, "sigma2^-1": -2}
    maximum_sk_discrepancy = 0.0
    sk_symbols_checked = 0
    for row in sk_table.itertuples(index=False):
        word = tuple(name_mapping[token] for token in row.word.split())
        sk_symbols_checked += len(word)
        if len(word) != row.word_length:
            raise AssertionError("an SK word has the wrong length")
        matrix = advanced.evaluate_one_qubit_word(word)
        recalculated = (
            advanced.proxy_distance(target_matrices[row.target], matrix),
            advanced.operator_distance_2x2(target_matrices[row.target], matrix),
        )
        recorded = (row.proxy_distance, row.operator_distance)
        maximum_sk_discrepancy = max(
            maximum_sk_discrepancy,
            *(abs(float(a) - float(b)) for a, b in zip(recalculated, recorded)),
        )

    words = json.loads((ADVANCED_OUTPUT / "braid_words.json").read_text())
    published = parse_integer_word(words["published_entangler"])
    compiled_cnot = parse_integer_word(words["compiled_cnot"])
    corrections = {
        name: parse_integer_word(value)
        for name, value in words["local_correction_words"].items()
    }
    reassembled_cnot = (
        advanced.lift_to_first_qubit(corrections["right_first"])
        + advanced.lift_to_second_qubit(corrections["right_second"])
        + published
        + advanced.lift_to_first_qubit(corrections["left_first"])
        + advanced.lift_to_second_qubit(corrections["left_second"])
    )
    if reassembled_cnot != compiled_cnot:
        raise AssertionError("compiled CNOT word does not match its saved components")

    cnot_matrix = advanced.evaluate_six_anyon_word(compiled_cnot)
    full_unitarity_residual = float(
        np.linalg.norm(cnot_matrix.conj().T @ cnot_matrix - np.eye(5))
    )
    conditional = advanced.polar(advanced.computational_block(cnot_matrix))[0]
    entangler_matrix = advanced.evaluate_six_anyon_word(published)
    summary = json.loads((ADVANCED_OUTPUT / "summary.json").read_text())
    recalculated_summary = {
        "compiled_cnot_length": len(compiled_cnot),
        "published_entangler_distance_to_cnot_local_class": (
            advanced.distance_to_cnot_local_class(
                advanced.computational_block(entangler_matrix)
            )
        ),
        "compiled_cnot_conditional_proxy_distance": advanced.proxy_distance(
            advanced.CNOT, conditional
        ),
        "compiled_cnot_conditional_frobenius_distance": (
            advanced.phase_aligned_frobenius_distance(conditional, advanced.CNOT)
        ),
        "compiled_cnot_worst_case_leakage_probability": (
            advanced.worst_case_leakage_probability(cnot_matrix)
        ),
    }
    summary_discrepancies = {
        name: abs(float(summary[name]) - float(value))
        for name, value in recalculated_summary.items()
    }

    dj_table = pd.read_csv(ADVANCED_OUTPUT / "deutsch_jozsa_results.csv").set_index("oracle")
    initial_state = np.zeros(5, dtype=complex)
    initial_state[2] = 1.0
    maximum_dj_discrepancy = 0.0
    dj_symbols_checked = 0
    for oracle_name, encoded_word in words["deutsch_jozsa_circuit_words"].items():
        word = parse_integer_word(encoded_word)
        dj_symbols_checked += len(word)
        row = dj_table.loc[oracle_name]
        if len(word) != int(row.total_braid_length):
            raise AssertionError("a Deutsch--Jozsa word has the wrong length")
        final_state = advanced.evaluate_six_anyon_word(word) @ initial_state
        recalculated = (
            abs(final_state[1]) ** 2 + abs(final_state[2]) ** 2,
            abs(final_state[3]) ** 2 + abs(final_state[4]) ** 2,
            abs(final_state[0]) ** 2,
        )
        recorded = (row.p_input_0, row.p_input_1, row.p_leakage)
        maximum_dj_discrepancy = max(
            maximum_dj_discrepancy,
            *(abs(float(a) - float(b)) for a, b in zip(recalculated, recorded)),
        )
        correct_probability = recalculated[0] if row.expected_class == "constant" else recalculated[1]
        if correct_probability < 0.99:
            raise AssertionError(f"Deutsch--Jozsa classification is below 99% for {oracle_name}")

    maximum_summary_discrepancy = max(summary_discrepancies.values())
    if maximum_sk_discrepancy > 1e-10:
        raise AssertionError(f"SK output discrepancy: {maximum_sk_discrepancy}")
    if maximum_summary_discrepancy > 1e-10:
        raise AssertionError(f"advanced summary discrepancy: {summary_discrepancies}")
    if maximum_dj_discrepancy > 1e-10:
        raise AssertionError(f"Deutsch--Jozsa output discrepancy: {maximum_dj_discrepancy}")
    if full_unitarity_residual > 1e-10:
        raise AssertionError(f"compiled CNOT is not unitary in 5D: {full_unitarity_residual}")

    return {
        "sk_rows_checked": len(sk_table),
        "sk_symbols_checked": sk_symbols_checked,
        "compiled_cnot_symbols_checked": len(compiled_cnot),
        "deutsch_jozsa_symbols_checked": dj_symbols_checked,
        "full_cnot_unitarity_residual": full_unitarity_residual,
        "maximum_sk_metric_discrepancy": maximum_sk_discrepancy,
        "maximum_summary_discrepancy": maximum_summary_discrepancy,
        "maximum_deutsch_jozsa_probability_discrepancy": maximum_dj_discrepancy,
    }


def main() -> None:
    report = {
        "required": validate_required(),
        "advanced": validate_advanced(),
        "status": "all checks passed",
    }
    report_path = SUBMISSION_DIRECTORY / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved validation report in {report_path}")


if __name__ == "__main__":
    main()
