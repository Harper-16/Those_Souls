"""Small dense-network operations using NumPy's optimized matrix routines."""

import math
import random

import numpy as np

Matrix = np.ndarray


def random_matrix(rows: int, columns: int, rng: random.Random) -> Matrix:
    scale = math.sqrt(2.0 / (rows + columns))
    return np.asarray(
        [
            [rng.uniform(-scale, scale) for _ in range(columns)]
            for _ in range(rows)
        ],
        dtype=np.float64,
    )


def dense(
    inputs: np.ndarray, weights: Matrix, biases: np.ndarray
) -> np.ndarray:
    if weights.shape[0] != biases.shape[0]:
        raise ValueError("weight rows and biases must have the same length")
    if weights.shape[1] != inputs.shape[0]:
        raise ValueError("weight columns must match the input length")
    return np.tanh(weights @ inputs + biases)
