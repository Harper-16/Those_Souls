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
        self._next = np.empty(size, dtype=np.float64)
        self._tmp = np.empty(size, dtype=np.float64)
        self._combined_weights = np.concatenate(
            (self.input_weights, self.memory_weights), axis=1
        )
        self._combined_input = np.empty(size * 2, dtype=np.float64)

    def step(self, inputs) -> np.ndarray:
        """Advance memory in place using combined weights and buffers."""
        size = self.size
        if len(inputs) != size:
            raise ValueError(f"memory expects {size} input values")
        if type(inputs) is not np.ndarray:
            inputs = np.asarray(inputs, dtype=np.float64)
        combined_input = self._combined_input
        combined_input[:size] = inputs
        combined_input[size:] = self.state
        next_state = self._next
        np.dot(self._combined_weights, combined_input, out=next_state)
        next_state += self.biases
        np.tanh(next_state, out=next_state)
        self.state, self._next = next_state, self.state
        return self.state

    def update(self, inputs: list[float]) -> np.ndarray:
        return self.step(inputs).copy()

    def reset(self) -> None:
        self.state.fill(0.0)
