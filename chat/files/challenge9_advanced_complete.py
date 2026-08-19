"""Challenge #9 advanced implementation.

This script contains two complete pipelines:

1. A recursive Solovay--Kitaev compiler for one encoded Fibonacci-anyon qubit.
2. A six-anyon braid implementation of an approximate CNOT, followed by a
   braid-level two-qubit Deutsch--Jozsa simulation.

Braid-word convention
---------------------
A tuple (g1, g2, ..., gL) is stored in chronological order: g1 acts first.
The represented matrix is therefore G(gL) ... G(g2) G(g1).

Run
---
    python challenge9_advanced_complete.py

Outputs are written to ./challenge9_advanced_output/.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import polar
from scipy.optimize import least_squares


# -----------------------------------------------------------------------------
# 0. Shared numerical objects
# -----------------------------------------------------------------------------

DTYPE = np.complex128
I2 = np.eye(2, dtype=DTYPE)
X = np.array([[0, 1], [1, 0]], dtype=DTYPE)
Y = np.array([[0, -1j], [1j, 0]], dtype=DTYPE)
Z = np.array([[1, 0], [0, -1]], dtype=DTYPE)

H = np.array([[1, 1], [1, -1]], dtype=DTYPE) / np.sqrt(2.0)
T = np.diag([1.0, np.exp(1j * np.pi / 4.0)]).astype(DTYPE)
CNOT = np.array(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 0, 1],
        [0, 0, 1, 0],
    ],
    dtype=DTYPE,
)


def nearest_unitary(a: np.ndarray) -> np.ndarray:
    """Return the unitary factor in the polar decomposition of a square matrix."""
    u, _, vh = np.linalg.svd(np.asarray(a, dtype=DTYPE))
    return u @ vh


def to_su2(u: np.ndarray) -> np.ndarray:
    """Project a 2x2 matrix to SU(2), choosing one representative of U ~ -U."""
    u = nearest_unitary(np.asarray(u, dtype=DTYPE))
    u = u / np.sqrt(np.linalg.det(u))
    if np.real(np.trace(u)) < 0.0:
        u = -u
    return u


def phase_overlap(u: np.ndarray, v: np.ndarray) -> float:
    """Global-phase-invariant normalized trace overlap."""
    if u.shape != v.shape or u.ndim != 2 or u.shape[0] != u.shape[1]:
        raise ValueError("u and v must be square matrices of the same size")
    n = u.shape[0]
    return float(abs(np.trace(u.conj().T @ v)) / n)


def proxy_distance(u: np.ndarray, v: np.ndarray) -> float:
    """1 - |Tr(u^dagger v)|/d, clipped against floating-point noise."""
    return float(max(0.0, 1.0 - min(1.0, phase_overlap(u, v))))


def operator_distance_2x2(u: np.ndarray, v: np.ndarray) -> float:
    """Operator-norm distance between two 2x2 unitaries, minimized over phase."""
    relative = nearest_unitary(u).conj().T @ nearest_unitary(v)
    eigenvalues = np.linalg.eigvals(relative)
    relative_eigenphase = np.angle(eigenvalues[0] / eigenvalues[1])
    return float(2.0 * abs(np.sin(relative_eigenphase / 4.0)))


# -----------------------------------------------------------------------------
# 1. Fibonacci one-qubit braid representation
# -----------------------------------------------------------------------------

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

SIGMA1_PHYSICAL = R
SIGMA2_PHYSICAL = F @ R @ F

# Solovay--Kitaev is formulated in SU(2). Removing determinant phases changes
# only the unphysical global phase of each encoded gate.
SIGMA1 = to_su2(SIGMA1_PHYSICAL)
SIGMA2 = to_su2(SIGMA2_PHYSICAL)

ONE_QUBIT_GENERATORS = {
    1: SIGMA1,
    -1: SIGMA1.conj().T,
    2: SIGMA2,
    -2: SIGMA2.conj().T,
}
ONE_QUBIT_INVERSE = {1: -1, -1: 1, 2: -2, -2: 2}


def check_one_qubit_representation(tolerance: float = 1e-12) -> None:
    """Raise AssertionError when any Fibonacci one-qubit identity fails."""
    assert np.linalg.norm(F.conj().T @ F - I2) < tolerance
    assert np.linalg.norm(F @ F - I2) < tolerance
    assert np.linalg.norm(SIGMA1_PHYSICAL.conj().T @ SIGMA1_PHYSICAL - I2) < tolerance
    assert np.linalg.norm(SIGMA2_PHYSICAL.conj().T @ SIGMA2_PHYSICAL - I2) < tolerance
    assert (
        np.linalg.norm(
            SIGMA1_PHYSICAL @ SIGMA2_PHYSICAL @ SIGMA1_PHYSICAL
            - SIGMA2_PHYSICAL @ SIGMA1_PHYSICAL @ SIGMA2_PHYSICAL
        )
        < tolerance
    )


def evaluate_one_qubit_word(word: Sequence[int]) -> np.ndarray:
    """Evaluate a chronological word over {+/-1,+/-2}."""
    matrix = I2.copy()
    for symbol in word:
        try:
            generator = ONE_QUBIT_GENERATORS[int(symbol)]
        except KeyError as exc:
            raise ValueError(f"invalid one-qubit braid symbol: {symbol}") from exc
        matrix = generator @ matrix
    return matrix


def inverse_one_qubit_word(word: Sequence[int]) -> tuple[int, ...]:
    """Return the chronological word for the inverse operation."""
    return tuple(ONE_QUBIT_INVERSE[int(symbol)] for symbol in reversed(word))


def format_word(word: Sequence[int], prefix: str = "sigma") -> str:
    if len(word) == 0:
        return "identity"
    pieces: list[str] = []
    for symbol in word:
        index = abs(int(symbol))
        pieces.append(f"{prefix}{index}" if symbol > 0 else f"{prefix}{index}^-1")
    return " ".join(pieces)


# -----------------------------------------------------------------------------
# 2. Exact balanced-commutator construction in SU(2)
# -----------------------------------------------------------------------------


def su2_quaternion(u: np.ndarray) -> np.ndarray:
    """Return (a,x,y,z) for U = a I - i(x X + y Y + z Z)."""
    u = to_su2(u)
    return np.array(
        [
            np.real(np.trace(u)) / 2.0,
            np.real(1j * np.trace(X @ u)) / 2.0,
            np.real(1j * np.trace(Y @ u)) / 2.0,
            np.real(1j * np.trace(Z @ u)) / 2.0,
        ],
        dtype=float,
    )


def su2_rotation(axis: Sequence[float], angle: float) -> np.ndarray:
    """exp[-i angle (axis dot Pauli)/2]."""
    axis_array = np.asarray(axis, dtype=float)
    norm = np.linalg.norm(axis_array)
    if norm < 1e-15:
        return I2.copy()
    axis_array = axis_array / norm
    pauli_axis = axis_array[0] * X + axis_array[1] * Y + axis_array[2] * Z
    return np.cos(angle / 2.0) * I2 - 1j * np.sin(angle / 2.0) * pauli_axis


def su2_axis_angle(u: np.ndarray) -> tuple[np.ndarray, float]:
    """Return an axis and a projective rotation angle in [0, pi]."""
    quaternion = su2_quaternion(u)
    scalar = float(np.clip(quaternion[0], -1.0, 1.0))
    vector = quaternion[1:]
    vector_norm = np.linalg.norm(vector)

    if vector_norm < 1e-13:
        return np.array([1.0, 0.0, 0.0]), 0.0

    angle = float(2.0 * np.arctan2(vector_norm, scalar))
    if angle > np.pi:
        angle = 2.0 * np.pi - angle
        vector = -vector
    return vector / vector_norm, angle


def su2_rotation_align(source: Sequence[float], target: Sequence[float]) -> np.ndarray:
    """Return S in SU(2) whose SO(3) action rotates source to target."""
    source_array = np.asarray(source, dtype=float)
    target_array = np.asarray(target, dtype=float)
    source_array = source_array / np.linalg.norm(source_array)
    target_array = target_array / np.linalg.norm(target_array)

    cosine = float(np.clip(np.dot(source_array, target_array), -1.0, 1.0))
    if cosine > 1.0 - 1e-13:
        return I2.copy()

    if cosine < -1.0 + 1e-13:
        trial = (
            np.array([1.0, 0.0, 0.0])
            if abs(source_array[0]) < 0.8
            else np.array([0.0, 1.0, 0.0])
        )
        axis = np.cross(source_array, trial)
        axis = axis / np.linalg.norm(axis)
        return su2_rotation(axis, np.pi)

    axis = np.cross(source_array, target_array)
    axis = axis / np.linalg.norm(axis)
    return su2_rotation(axis, float(np.arccos(cosine)))


def balanced_commutator(delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Construct V,W with delta = V W V^dagger W^dagger up to global phase.

    The seed commutator uses equal rotations about x and y.  Its axis is then
    conjugated to the axis of delta.  For a residual close to identity, both V
    and W are rotations of order sqrt(distance(delta,I)), which is the feature
    used by the Solovay--Kitaev recursion.
    """
    delta = to_su2(delta)
    target_axis, theta = su2_axis_angle(delta)
    if theta < 1e-12:
        return I2.copy(), I2.copy()

    target_sine = float(np.sin(theta / 2.0))

    # Solve t = 2 s^2 sqrt(1-s^4) for s = sin(phi/2).
    # This algebraically equivalent form avoids subtracting nearly equal values.
    z = target_sine**2 / (
        2.0 * (1.0 + np.sqrt(max(0.0, 1.0 - target_sine**2)))
    )
    sine_half_phi = float(np.clip(z**0.25, 0.0, 1.0))
    phi_angle = float(2.0 * np.arcsin(sine_half_phi))

    v_seed = su2_rotation([1.0, 0.0, 0.0], phi_angle)
    w_seed = su2_rotation([0.0, 1.0, 0.0], phi_angle)
    seed_commutator = (
        v_seed @ w_seed @ v_seed.conj().T @ w_seed.conj().T
    )
    seed_axis, _ = su2_axis_angle(seed_commutator)

    aligner = su2_rotation_align(seed_axis, target_axis)
    v = aligner @ v_seed @ aligner.conj().T
    w = aligner @ w_seed @ aligner.conj().T
    return to_su2(v), to_su2(w)


def check_balanced_commutator(tolerance: float = 1e-11) -> None:
    rng = np.random.default_rng(1234)
    for _ in range(10):
        axis = rng.normal(size=3)
        angle = rng.uniform(0.0, np.pi)
        target = su2_rotation(axis, float(angle))
        v, w = balanced_commutator(target)
        reconstructed = v @ w @ v.conj().T @ w.conj().T
        assert operator_distance_2x2(target, reconstructed) < tolerance


# -----------------------------------------------------------------------------
# 3. Recursive Solovay--Kitaev compiler
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class SKResult:
    word: tuple[int, ...]
    matrix: np.ndarray


class SolovayKitaevCompiler:
    """Basic database + Dawson--Nielsen recursive Solovay--Kitaev compiler."""

    def __init__(self, maximum_base_length: int = 8):
        if maximum_base_length < 0:
            raise ValueError("maximum_base_length must be nonnegative")
        self.maximum_base_length = maximum_base_length
        self.words: list[tuple[int, ...]] = []
        matrices: list[np.ndarray] = []
        quaternions: list[np.ndarray] = []

        def enumerate_reduced_words(
            prefix: list[int], matrix: np.ndarray, last: int | None, depth: int
        ) -> None:
            self.words.append(tuple(prefix))
            matrices.append(matrix.copy())
            quaternions.append(su2_quaternion(matrix))

            if depth == self.maximum_base_length:
                return

            for symbol, generator in ONE_QUBIT_GENERATORS.items():
                if last is not None and symbol == ONE_QUBIT_INVERSE[last]:
                    continue
                prefix.append(symbol)
                enumerate_reduced_words(
                    prefix, generator @ matrix, symbol, depth + 1
                )
                prefix.pop()

        enumerate_reduced_words([], I2.copy(), None, 0)
        self.matrices = np.asarray(matrices, dtype=DTYPE)
        self.quaternions = np.asarray(quaternions, dtype=float)

    def basic_approximation(self, target: np.ndarray) -> SKResult:
        target = to_su2(target)
        target_quaternion = su2_quaternion(target)

        # U and -U represent the same projective one-qubit gate.
        inner_products = self.quaternions @ target_quaternion
        index = int(np.argmax(np.abs(inner_products)))
        sign = 1.0 if inner_products[index] >= 0.0 else -1.0
        return SKResult(self.words[index], sign * self.matrices[index])

    def compile(self, target: np.ndarray, recursion_depth: int) -> SKResult:
        if recursion_depth < 0:
            raise ValueError("recursion_depth must be nonnegative")

        target = to_su2(target)
        if recursion_depth == 0:
            return self.basic_approximation(target)

        previous = self.compile(target, recursion_depth - 1)
        residual = to_su2(target @ previous.matrix.conj().T)
        v, w = balanced_commutator(residual)

        v_approx = self.compile(v, recursion_depth - 1)
        w_approx = self.compile(w, recursion_depth - 1)

        compiled_matrix = (
            v_approx.matrix
            @ w_approx.matrix
            @ v_approx.matrix.conj().T
            @ w_approx.matrix.conj().T
            @ previous.matrix
        )

        # To apply V W V^dagger W^dagger U_previous, the chronological word is
        # U_previous, W^dagger, V^dagger, W, V.
        compiled_word = (
            previous.word
            + inverse_one_qubit_word(w_approx.word)
            + inverse_one_qubit_word(v_approx.word)
            + w_approx.word
            + v_approx.word
        )
        return SKResult(compiled_word, to_su2(compiled_matrix))


def run_sk_experiment(
    compiler: SolovayKitaevCompiler,
    maximum_depth: int,
    output_directory: Path,
) -> tuple[pd.DataFrame, dict[str, SKResult]]:
    targets = {"H": H, "T": T, "X": X}
    rows: list[dict[str, float | int | str]] = []
    final_results: dict[str, SKResult] = {}

    for target_name, target in targets.items():
        for depth in range(maximum_depth + 1):
            result = compiler.compile(target, depth)
            actual_matrix = evaluate_one_qubit_word(result.word)
            rows.append(
                {
                    "target": target_name,
                    "recursion_depth": depth,
                    "word_length": len(result.word),
                    "proxy_distance": proxy_distance(target, actual_matrix),
                    "operator_distance": operator_distance_2x2(target, actual_matrix),
                    "word": format_word(result.word),
                }
            )
            if depth == maximum_depth:
                final_results[target_name] = result

    dataframe = pd.DataFrame(rows)
    dataframe.to_csv(output_directory / "sk_convergence.csv", index=False)

    plt.figure(figsize=(7, 5))
    for target_name in targets:
        target_rows = dataframe[dataframe["target"] == target_name]
        plt.plot(
            target_rows["word_length"],
            np.log10(target_rows["proxy_distance"]),
            marker="o",
            label=target_name,
        )
    plt.xlabel("Compiled braid-word length")
    plt.ylabel("log10 phase-invariant proxy distance")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_directory / "sk_convergence.png", dpi=200)
    plt.close()

    return dataframe, final_results


# -----------------------------------------------------------------------------
# 4. Six-anyon, two-qubit representation
# -----------------------------------------------------------------------------


def direct_sum(*blocks: np.ndarray) -> np.ndarray:
    dimensions = [block.shape[0] for block in blocks]
    output = np.zeros((sum(dimensions), sum(dimensions)), dtype=DTYPE)
    start = 0
    for block in blocks:
        stop = start + block.shape[0]
        output[start:stop, start:stop] = block
        start = stop
    return output


SECOND_BRAID = F @ R @ F
P14 = np.eye(5, dtype=DTYPE)
P14[[0, 3]] = P14[[3, 0]]

# Basis: |NC>, |00>, |01>, |10>, |11>.
# The source paper labels the computational entries by the fusion charges
# |11>, |1 tau>, |tau 1>, |tau tau>; here 1 -> logical 0 and tau -> logical 1.
B1 = direct_sum(np.array([[R_TAU]], dtype=DTYPE), np.kron(R, I2))
B2 = direct_sum(np.array([[R_TAU]], dtype=DTYPE), np.kron(SECOND_BRAID, I2))
B3 = P14 @ direct_sum(np.array([[R_TAU]], dtype=DTYPE), R, SECOND_BRAID) @ P14
B4 = direct_sum(np.array([[R_TAU]], dtype=DTYPE), np.kron(I2, SECOND_BRAID))
B5 = direct_sum(np.array([[R_TAU]], dtype=DTYPE), np.kron(I2, R))

SIX_ANYON_POSITIVE = {1: B1, 2: B2, 3: B3, 4: B4, 5: B5}
SIX_ANYON_GENERATORS: dict[int, np.ndarray] = {}
for braid_index, braid_matrix in SIX_ANYON_POSITIVE.items():
    SIX_ANYON_GENERATORS[braid_index] = braid_matrix
    SIX_ANYON_GENERATORS[-braid_index] = braid_matrix.conj().T


def check_six_anyon_representation(tolerance: float = 1e-11) -> None:
    identity5 = np.eye(5, dtype=DTYPE)
    for braid_index in range(1, 6):
        braid = SIX_ANYON_POSITIVE[braid_index]
        assert np.linalg.norm(braid.conj().T @ braid - identity5) < tolerance

    for braid_index in range(1, 5):
        left = (
            SIX_ANYON_POSITIVE[braid_index]
            @ SIX_ANYON_POSITIVE[braid_index + 1]
            @ SIX_ANYON_POSITIVE[braid_index]
        )
        right = (
            SIX_ANYON_POSITIVE[braid_index + 1]
            @ SIX_ANYON_POSITIVE[braid_index]
            @ SIX_ANYON_POSITIVE[braid_index + 1]
        )
        assert np.linalg.norm(left - right) < tolerance

    for i in range(1, 6):
        for j in range(1, 6):
            if abs(i - j) >= 2:
                assert (
                    np.linalg.norm(
                        SIX_ANYON_POSITIVE[i] @ SIX_ANYON_POSITIVE[j]
                        - SIX_ANYON_POSITIVE[j] @ SIX_ANYON_POSITIVE[i]
                    )
                    < tolerance
                )


def evaluate_six_anyon_word(word: Sequence[int]) -> np.ndarray:
    matrix = np.eye(5, dtype=DTYPE)
    for symbol in word:
        try:
            generator = SIX_ANYON_GENERATORS[int(symbol)]
        except KeyError as exc:
            raise ValueError(f"invalid six-anyon braid symbol: {symbol}") from exc
        matrix = generator @ matrix
    return matrix


def lift_to_first_qubit(word: Sequence[int]) -> tuple[int, ...]:
    """Map local sigma1,sigma2 to physical B1,B2."""
    return tuple(int(symbol) for symbol in word)


def lift_to_second_qubit(word: Sequence[int]) -> tuple[int, ...]:
    """Map local sigma1,sigma2 to physical B5,B4 respectively."""
    mapping = {1: 5, -1: -5, 2: 4, -2: -4}
    return tuple(mapping[int(symbol)] for symbol in word)


def computational_block(full_matrix: np.ndarray) -> np.ndarray:
    return np.asarray(full_matrix[1:, 1:], dtype=DTYPE)


def worst_case_leakage_probability(full_matrix: np.ndarray) -> float:
    """Largest leakage probability over normalized computational inputs."""
    leakage_block = full_matrix[0:1, 1:]
    return float(np.linalg.norm(leakage_block, ord=2) ** 2)


def phase_aligned_frobenius_distance(u: np.ndarray, v: np.ndarray) -> float:
    overlap = np.trace(v.conj().T @ u)
    phase = 1.0 if abs(overlap) < 1e-15 else overlap / abs(overlap)
    return float(np.linalg.norm(u - phase * v))


def makhlin_invariants(u: np.ndarray) -> tuple[float, float, complex]:
    """Return the three local invariants of a nonsingular 4x4 matrix.

    For a slightly nonunitary computational block, the invariants can acquire
    tiny complex numerical parts.  The polar unitary may be supplied when an
    exactly unitary representative is desired.
    """
    if u.shape != (4, 4):
        raise ValueError("Makhlin invariants require a 4x4 matrix")

    bell_change = np.array(
        [
            [1, 0, 0, 1j],
            [0, 1j, 1, 0],
            [0, 1j, -1, 0],
            [1, 0, 0, -1j],
        ],
        dtype=DTYPE,
    ) / np.sqrt(2.0)
    u_bell = bell_change.conj().T @ u @ bell_change
    makhlin_matrix = u_bell.T @ u_bell
    trace_m = np.trace(makhlin_matrix)
    determinant = np.linalg.det(u)
    if abs(determinant) < 1e-14:
        raise ValueError("matrix is singular, so the invariants are undefined")

    complex_g12 = trace_m**2 / (16.0 * determinant)
    g1 = float(np.real(complex_g12))
    g2 = float(np.imag(complex_g12))
    g3 = (trace_m**2 - np.trace(makhlin_matrix @ makhlin_matrix)) / (
        4.0 * determinant
    )
    return g1, g2, complex(g3)


def distance_to_cnot_local_class(u: np.ndarray) -> float:
    g1, g2, g3 = makhlin_invariants(u)
    return float(abs(g1) ** 2 + abs(g2) ** 2 + abs(g3 - 1.0) ** 2)


# -----------------------------------------------------------------------------
# 5. Turn a CNOT-local-class entangler into an approximate CNOT
# -----------------------------------------------------------------------------

# Digits 0,...,4 in the cited search table mean B1,...,B5.
PUBLISHED_CNOT_CLASS_DIGITS = "1433031222342422203023223230240443302034"
PUBLISHED_ENTANGLER_WORD = tuple(
    int(digit) + 1 for digit in PUBLISHED_CNOT_CLASS_DIGITS
)


def su2_from_rotation_vector(rotation_vector: Sequence[float]) -> np.ndarray:
    vector = np.asarray(rotation_vector, dtype=float)
    angle = np.linalg.norm(vector)
    if angle < 1e-15:
        return I2.copy()
    return su2_rotation(vector / angle, float(angle))


def unpack_local_parameters(parameters: np.ndarray) -> tuple[np.ndarray, ...]:
    return tuple(
        su2_from_rotation_vector(parameters[start : start + 3])
        for start in range(0, 12, 3)
    )


def fit_local_cnot_corrections(
    entangling_unitary: np.ndarray,
    number_of_restarts: int = 4,
    random_seed: int = 7,
) -> tuple[float, np.ndarray, tuple[np.ndarray, ...]]:
    """Find L1,L2,R1,R2 with (L1xL2) U (R1xR2) close to CNOT."""
    entangling_unitary = polar(entangling_unitary)[0]
    rng = np.random.default_rng(random_seed)

    def residual(parameters: np.ndarray) -> np.ndarray:
        left1, left2, right1, right2 = unpack_local_parameters(parameters)
        global_phase = parameters[12]
        corrected = (
            np.kron(left1, left2)
            @ entangling_unitary
            @ np.kron(right1, right2)
        )
        difference = corrected - np.exp(1j * global_phase) * CNOT
        return np.concatenate([difference.real.ravel(), difference.imag.ravel()])

    starting_points = [np.zeros(13, dtype=float)]
    for _ in range(number_of_restarts - 1):
        starting_points.append(rng.normal(scale=1.5, size=13))

    best_cost = math.inf
    best_parameters: np.ndarray | None = None

    for starting_point in starting_points:
        solution = least_squares(
            residual,
            starting_point,
            max_nfev=10_000,
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
        )
        cost = float(np.dot(solution.fun, solution.fun))
        if cost < best_cost:
            best_cost = cost
            best_parameters = solution.x

    if best_parameters is None:
        raise RuntimeError("local-correction optimization produced no result")

    local_gates = unpack_local_parameters(best_parameters)
    return best_cost, best_parameters, local_gates


@dataclass(frozen=True)
class CompiledCNOT:
    word: tuple[int, ...]
    matrix: np.ndarray
    entangler_local_class_distance: float
    local_fit_cost: float
    conditional_proxy_distance: float
    conditional_frobenius_distance: float
    worst_case_leakage_probability: float
    correction_words: dict[str, tuple[int, ...]]


def compile_braid_cnot(
    compiler: SolovayKitaevCompiler,
    correction_recursion_depth: int = 2,
) -> CompiledCNOT:
    entangler_matrix = evaluate_six_anyon_word(PUBLISHED_ENTANGLER_WORD)
    entangler_computational = computational_block(entangler_matrix)
    entangler_polar_unitary = polar(entangler_computational)[0]

    fit_cost, _, local_gates = fit_local_cnot_corrections(entangler_polar_unitary)
    left1, left2, right1, right2 = local_gates

    correction_targets = {
        "left_first": left1,
        "left_second": left2,
        "right_first": right1,
        "right_second": right2,
    }
    compiled_corrections = {
        name: compiler.compile(gate, correction_recursion_depth)
        for name, gate in correction_targets.items()
    }

    right_first_word = lift_to_first_qubit(
        compiled_corrections["right_first"].word
    )
    right_second_word = lift_to_second_qubit(
        compiled_corrections["right_second"].word
    )
    left_first_word = lift_to_first_qubit(
        compiled_corrections["left_first"].word
    )
    left_second_word = lift_to_second_qubit(
        compiled_corrections["left_second"].word
    )

    # Right local corrections act first, then the entangler, then left corrections.
    full_word = (
        right_first_word
        + right_second_word
        + PUBLISHED_ENTANGLER_WORD
        + left_first_word
        + left_second_word
    )
    full_matrix = evaluate_six_anyon_word(full_word)
    conditional_unitary = polar(computational_block(full_matrix))[0]

    return CompiledCNOT(
        word=full_word,
        matrix=full_matrix,
        entangler_local_class_distance=distance_to_cnot_local_class(
            entangler_computational
        ),
        local_fit_cost=fit_cost,
        conditional_proxy_distance=proxy_distance(CNOT, conditional_unitary),
        conditional_frobenius_distance=phase_aligned_frobenius_distance(
            conditional_unitary, CNOT
        ),
        worst_case_leakage_probability=worst_case_leakage_probability(full_matrix),
        correction_words={
            name: result.word for name, result in compiled_corrections.items()
        },
    )


# -----------------------------------------------------------------------------
# 6. Fully braided two-qubit Deutsch--Jozsa simulation
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class DeutschJozsaResult:
    oracle: str
    total_braid_length: int
    probability_input_zero: float
    probability_input_one: float
    leakage_probability: float


def simulate_deutsch_jozsa(
    compiler: SolovayKitaevCompiler,
    compiled_cnot: CompiledCNOT,
    single_qubit_recursion_depth: int = 2,
) -> tuple[pd.DataFrame, dict[str, tuple[int, ...]]]:
    compiled_h = compiler.compile(H, single_qubit_recursion_depth)
    compiled_x = compiler.compile(X, single_qubit_recursion_depth)

    h_first = lift_to_first_qubit(compiled_h.word)
    h_second = lift_to_second_qubit(compiled_h.word)
    x_second = lift_to_second_qubit(compiled_x.word)

    oracle_words: dict[str, tuple[int, ...]] = {
        "constant_0": tuple(),
        "constant_1": x_second,
        "balanced_x": compiled_cnot.word,
        # CNOT followed by X on the target realizes f(x)=1 xor x.
        "balanced_not_x": compiled_cnot.word + x_second,
    }

    # Basis ordering: |NC>, |00>, |01>, |10>, |11>.
    initial_state = np.zeros(5, dtype=DTYPE)
    initial_state[2] = 1.0  # |01>

    rows: list[dict[str, float | int | str]] = []
    circuit_words: dict[str, tuple[int, ...]] = {}

    for oracle_name, oracle_word in oracle_words.items():
        # H on both qubits, oracle, H on input qubit.
        circuit_word = h_first + h_second + oracle_word + h_first
        final_state = evaluate_six_anyon_word(circuit_word) @ initial_state

        p_leakage = float(abs(final_state[0]) ** 2)
        p_input_zero = float(abs(final_state[1]) ** 2 + abs(final_state[2]) ** 2)
        p_input_one = float(abs(final_state[3]) ** 2 + abs(final_state[4]) ** 2)

        rows.append(
            {
                "oracle": oracle_name,
                "expected_class": (
                    "constant" if oracle_name.startswith("constant") else "balanced"
                ),
                "total_braid_length": len(circuit_word),
                "p_input_0": p_input_zero,
                "p_input_1": p_input_one,
                "p_leakage": p_leakage,
                "probability_sum": p_input_zero + p_input_one + p_leakage,
            }
        )
        circuit_words[oracle_name] = circuit_word

    return pd.DataFrame(rows), circuit_words


def save_deutsch_jozsa_plot(dataframe: pd.DataFrame, output_directory: Path) -> None:
    x_positions = np.arange(len(dataframe))
    width = 0.25

    plt.figure(figsize=(9, 5))
    plt.bar(x_positions - width, dataframe["p_input_0"], width, label="input outcome 0")
    plt.bar(x_positions, dataframe["p_input_1"], width, label="input outcome 1")
    plt.bar(x_positions + width, dataframe["p_leakage"], width, label="leakage")
    plt.xticks(x_positions, dataframe["oracle"], rotation=20)
    plt.ylabel("Probability")
    plt.ylim(0.0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_directory / "deutsch_jozsa_probabilities.png", dpi=200)
    plt.close()


# -----------------------------------------------------------------------------
# 7. Main run and saved outputs
# -----------------------------------------------------------------------------


def compact_word(word: Sequence[int]) -> str:
    return " ".join(str(int(symbol)) for symbol in word)


def main() -> None:
    output_directory = Path("challenge9_advanced_output")
    output_directory.mkdir(parents=True, exist_ok=True)

    check_one_qubit_representation()
    check_balanced_commutator()
    check_six_anyon_representation()

    compiler = SolovayKitaevCompiler(maximum_base_length=8)
    print(f"Base database size: {len(compiler.words):,}")

    sk_dataframe, _ = run_sk_experiment(
        compiler=compiler,
        maximum_depth=4,
        output_directory=output_directory,
    )
    print("\nSolovay--Kitaev convergence")
    print(
        sk_dataframe[
            [
                "target",
                "recursion_depth",
                "word_length",
                "proxy_distance",
                "operator_distance",
            ]
        ].to_string(index=False)
    )

    compiled_cnot = compile_braid_cnot(
        compiler=compiler,
        correction_recursion_depth=3,
    )
    print("\nCompiled braid CNOT")
    print(f"Word length: {len(compiled_cnot.word):,}")
    print(
        "Published entangler distance to [CNOT]: "
        f"{compiled_cnot.entangler_local_class_distance:.6e}"
    )
    print(
        "Conditional proxy distance: "
        f"{compiled_cnot.conditional_proxy_distance:.6e}"
    )
    print(
        "Conditional phase-aligned Frobenius distance: "
        f"{compiled_cnot.conditional_frobenius_distance:.6e}"
    )
    print(
        "Worst-case leakage probability: "
        f"{compiled_cnot.worst_case_leakage_probability:.6e}"
    )

    dj_dataframe, dj_words = simulate_deutsch_jozsa(
        compiler=compiler,
        compiled_cnot=compiled_cnot,
        single_qubit_recursion_depth=3,
    )
    dj_dataframe.to_csv(output_directory / "deutsch_jozsa_results.csv", index=False)
    save_deutsch_jozsa_plot(dj_dataframe, output_directory)

    print("\nDeutsch--Jozsa results")
    print(dj_dataframe.to_string(index=False))

    word_payload = {
        "published_entangler": compact_word(PUBLISHED_ENTANGLER_WORD),
        "compiled_cnot": compact_word(compiled_cnot.word),
        "local_correction_words": {
            name: compact_word(word)
            for name, word in compiled_cnot.correction_words.items()
        },
        "deutsch_jozsa_circuit_words": {
            name: compact_word(word) for name, word in dj_words.items()
        },
    }
    with (output_directory / "braid_words.json").open("w", encoding="utf-8") as file:
        json.dump(word_payload, file, indent=2)

    numerical_payload = {
        "base_database_size": len(compiler.words),
        "compiled_cnot_length": len(compiled_cnot.word),
        "published_entangler_distance_to_cnot_local_class": (
            compiled_cnot.entangler_local_class_distance
        ),
        "compiled_cnot_conditional_proxy_distance": (
            compiled_cnot.conditional_proxy_distance
        ),
        "compiled_cnot_conditional_frobenius_distance": (
            compiled_cnot.conditional_frobenius_distance
        ),
        "compiled_cnot_worst_case_leakage_probability": (
            compiled_cnot.worst_case_leakage_probability
        ),
    }
    with (output_directory / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(numerical_payload, file, indent=2)

    print(f"\nSaved files in: {output_directory.resolve()}")


if __name__ == "__main__":
    main()
