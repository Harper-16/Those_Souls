"""A small recurrent memory whose state belongs to one creature."""

import random

import numpy as np

from brain.neural_network import Matrix, random_matrix


class RecurrentMemory:
    def __init__(
        self,
        size: int,
        rng: random.Random,
        input_weights: Matrix | None = None,
        memory_weights: Matrix | None = None,
        biases: list[float] | None = None,
    ) -> None:
        self.size = size
        self.input_weights: Matrix = (
            random_matrix(size, size, rng) if input_weights is None else input_weights
        )
        self.memory_weights: Matrix = (
            random_matrix(size, size, rng) if memory_weights is None else memory_weights
        )
        self.biases = (
            np.zeros(size, dtype=np.float64)
            if biases is None
            else np.asarray(biases, dtype=np.float64)
        )
        self.state = np.zeros(size, dtype=np.float64)

    def update(self, inputs: list[float]) -> np.ndarray:
        if len(inputs) != self.size:
            raise ValueError(f"memory expects {self.size} input values")
        input_values = np.asarray(inputs, dtype=np.float64)
        self.state = np.tanh(
            self.input_weights @ input_values
            + self.memory_weights @ self.state
            + self.biases
        )
        return self.state.copy()

    def reset(self) -> None:
        self.state = np.zeros(self.size, dtype=np.float64)
