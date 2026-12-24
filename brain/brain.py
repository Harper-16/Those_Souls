"""The per-creature coordinator for sensing, memory, and decisions."""

from __future__ import annotations

from copy import deepcopy
import random
from typing import TYPE_CHECKING

import numpy as np

from brain.decision import Actions, interpret, interpret_clipped
from brain.memory import RecurrentMemory
from brain.neural_network import Matrix, dense, random_matrix
from brain.perception import SENSOR_COUNT, perceive_into
from utils.math_utils import clamp

if TYPE_CHECKING:
    from evolution.genome import Genome

ENCODED_SIZE = 16
MEMORY_SIZE = 16
DECISION_HIDDEN_SIZE = 16
ACTION_COUNT = 8
POLICY_EXPLORATION = 0.18
POLICY_LEARNING_RATE = 0.0008
REWARD_BASELINE_RATE = 0.02
POLICY_UPDATE_RATE = POLICY_LEARNING_RATE / (POLICY_EXPLORATION**2)


class Brain:
    def __init__(self, seed: int | None = None, genome: Genome | None = None) -> None:
        rng = random.Random(seed)
        self._policy_rng = rng
        self._noise_rng = np.random.default_rng(seed)
        if genome is None:
            self.encoder_weights: Matrix = random_matrix(
                ENCODED_SIZE, SENSOR_COUNT, rng
            )
            self.encoder_biases = np.zeros(ENCODED_SIZE, dtype=np.float64)
            self.memory = RecurrentMemory(MEMORY_SIZE, rng)
        else:
            self.encoder_weights = np.asarray(
                deepcopy(genome.encoder_weights), dtype=np.float64
            )
            self.encoder_biases = np.asarray(
                genome.encoder_biases, dtype=np.float64
            ).copy()
            self.memory = RecurrentMemory(
                MEMORY_SIZE,
                rng,
                np.asarray(deepcopy(genome.memory_input_weights), dtype=np.float64),
                np.asarray(
                    deepcopy(genome.memory_recurrent_weights), dtype=np.float64
                ),
                np.asarray(genome.memory_biases, dtype=np.float64),
            )
        combined_size = ENCODED_SIZE + MEMORY_SIZE
        if genome is None:
            self.decision_weights: Matrix = random_matrix(
                DECISION_HIDDEN_SIZE, combined_size, rng
            )
            self.decision_biases = np.zeros(DECISION_HIDDEN_SIZE, dtype=np.float64)
            self.output_weights: Matrix = random_matrix(
                ACTION_COUNT, DECISION_HIDDEN_SIZE, rng
            )
            self.output_biases = np.zeros(ACTION_COUNT, dtype=np.float64)
        else:
            self.decision_weights = np.asarray(
                deepcopy(genome.decision_weights), dtype=np.float64
            )
            self.decision_biases = np.asarray(
                genome.decision_biases, dtype=np.float64
            ).copy()
            self.output_weights = np.asarray(
                deepcopy(genome.output_weights), dtype=np.float64
            )
            self.output_biases = np.asarray(
                genome.output_biases, dtype=np.float64
            ).copy()
        self._sensor_vec = np.zeros(SENSOR_COUNT, dtype=np.float64)
        self.last_actions = interpret([0.0] * ACTION_COUNT)
        self._last_policy_mean = np.zeros(ACTION_COUNT, dtype=np.float64)
        self._last_policy_noise = np.zeros(ACTION_COUNT, dtype=np.float64)
        self._last_policy_hidden = np.zeros(DECISION_HIDDEN_SIZE, dtype=np.float64)
        self._noise_block: list[float] = []
        self._noise_index = 0
        self._combined = np.empty(ENCODED_SIZE + MEMORY_SIZE, dtype=np.float64)
        self._encoded = self._combined[:ENCODED_SIZE]
        self._grad = np.empty(ACTION_COUNT, dtype=np.float64)
        self._outer = np.empty(
            (ACTION_COUNT, DECISION_HIDDEN_SIZE), dtype=np.float64
        )
        self.reward_baseline = 0.0
        self.last_reward = 0.0
        self.total_reward = 0.0
        self.has_thought = False

    @property
    def last_sensors(self) -> list[float]:
        return self._sensor_vec.tolist()

    @last_sensors.setter
    def last_sensors(self, values) -> None:
        self._sensor_vec[:] = values

    def think(self, creature, nearby_food: list, nearby_creatures: list) -> Actions:
        sensor_vec = self._sensor_vec
        perceive_into(creature, nearby_food, nearby_creatures, sensor_vec)
        encoded = self._encoded
        np.dot(self.encoder_weights, sensor_vec, out=encoded)
        encoded += self.encoder_biases
        np.tanh(encoded, out=encoded)
        memory = self.memory
        combined = self._combined
        combined[ENCODED_SIZE:] = memory.state
        next_state = memory._next
        np.dot(memory._combined_weights, combined, out=next_state)
        next_state += memory.biases
        np.tanh(next_state, out=next_state)
        memory.state, memory._next = next_state, memory.state
        combined[ENCODED_SIZE:] = memory.state
        hidden = self._last_policy_hidden
        np.dot(self.decision_weights, combined, out=hidden)
        hidden += self.decision_biases
        np.tanh(hidden, out=hidden)
        mean = self._last_policy_mean
        np.dot(self.output_weights, hidden, out=mean)
        mean += self.output_biases
        noise_index = self._noise_index
        noise_block = self._noise_block
        if noise_index + ACTION_COUNT > len(noise_block):
            noise_block = self._noise_rng.standard_normal(
                ACTION_COUNT * 32
            ).tolist()
            self._noise_block = noise_block
            noise_index = 0
        raw_noise = noise_block[noise_index : noise_index + ACTION_COUNT]
        self._noise_index = noise_index + ACTION_COUNT
        mean_list = mean.tolist()
        last_noise = self._last_policy_noise
        outputs = [0.0] * ACTION_COUNT
        for noise_i in range(ACTION_COUNT):
            value = raw_noise[noise_i] * POLICY_EXPLORATION + mean_list[noise_i]
            if value > 1.0:
                value = 1.0
            elif value < -1.0:
                value = -1.0
            outputs[noise_i] = value
            last_noise[noise_i] = value - mean_list[noise_i]
        forward, turn, accelerate, brake, eat, interact, reproduce, spare = (
            outputs
        )
        self.last_actions = tuple.__new__(
            Actions,
            (
                (forward + 1.0) / 2.0,
                turn,
                (accelerate + 1.0) / 2.0,
                (brake + 1.0) / 2.0,
                (eat + 1.0) / 2.0,
                (interact + 1.0) / 2.0,
                (reproduce + 1.0) / 2.0,
                spare,
            ),
        )
        self.has_thought = True
        return self.last_actions

    def learn(self, reward: float) -> None:
        """Apply one reward-modulated policy-gradient update to the action layer."""
        if reward < -1.0:
            reward = -1.0
        elif reward > 1.0:
            reward = 1.0
        advantage = reward - self.reward_baseline
        if advantage < -1.0:
            advantage = -1.0
        elif advantage > 1.0:
            advantage = 1.0
        self.reward_baseline += REWARD_BASELINE_RATE * (
            reward - self.reward_baseline
        )
        self.last_reward = reward
        self.total_reward += reward
        if advantage == 0.0:
            return

        update_scale = POLICY_UPDATE_RATE * advantage
        means = self._last_policy_mean
        gradients = self._grad
        np.multiply(means, means, out=gradients)
        np.subtract(1.0, gradients, out=gradients)
        gradients *= self._last_policy_noise
        gradients *= update_scale
        outer = self._outer
        np.multiply(
            gradients[:, np.newaxis],
            self._last_policy_hidden,
            out=outer,
        )
        self.output_weights += outer
        self.output_biases += gradients
