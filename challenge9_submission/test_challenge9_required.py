"""Regression tests for the required exhaustive braid compiler."""

from __future__ import annotations

import unittest

import numpy as np

from challenge9_submission import challenge9_required as challenge


class RequiredCompilerTests(unittest.TestCase):
    def test_matrix_sanity_checks(self) -> None:
        residuals = challenge.sanity_checks()
        self.assertLess(max(residuals.values()), 1e-12)

    def test_word_inverse_and_chronological_convention(self) -> None:
        word = (1, 2, -1, 2, 2)
        inverse = challenge.inverse_word(word)
        self.assertTrue(
            np.allclose(
                challenge.evaluate_word(word + inverse),
                challenge.I2,
                atol=1e-12,
            )
        )
        expected = (
            challenge.GENERATORS[2]
            @ challenge.GENERATORS[2]
            @ challenge.GENERATORS[-1]
            @ challenge.GENERATORS[2]
            @ challenge.GENERATORS[1]
        )
        self.assertTrue(np.allclose(challenge.evaluate_word(word), expected))

    def test_distance_ignores_global_phase(self) -> None:
        shifted = np.exp(0.913j) * challenge.H
        self.assertLess(challenge.proxy_distance(challenge.H, shifted), 1e-12)
        self.assertLess(
            challenge.operator_distance_up_to_phase(challenge.H, shifted), 1e-12
        )

    def test_known_length_three_results(self) -> None:
        result = challenge.exhaustive_reduced_search(challenge.TARGETS, 3)
        self.assertEqual(result.evaluated_counts, (1, 4, 12, 36))
        self.assertAlmostEqual(
            result.cumulative_best["H"][-1].proxy_error,
            0.007091005299756814,
            places=14,
        )
        self.assertAlmostEqual(
            result.cumulative_best["T"][-1].proxy_error,
            0.003082666266872147,
            places=14,
        )

    def test_exhaustive_counts_and_monotonic_envelope(self) -> None:
        maximum_length = 5
        result = challenge.exhaustive_reduced_search(challenge.TARGETS, maximum_length)
        expected = tuple(
            challenge.exact_reduced_word_count(length)
            for length in range(maximum_length + 1)
        )
        self.assertEqual(result.evaluated_counts, expected)
        self.assertEqual(sum(expected), challenge.cumulative_reduced_word_count(maximum_length))
        for target_name in challenge.TARGETS:
            errors = [item.proxy_error for item in result.cumulative_best[target_name]]
            self.assertTrue(all(a >= b for a, b in zip(errors, errors[1:])))


if __name__ == "__main__":
    unittest.main()

