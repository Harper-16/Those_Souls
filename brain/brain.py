"""The per-creature coordinator for sensing, memory, and decisions."""

from __future__ import annotations

from copy import deepcopy
import random
from typing import TYPE_CHECKING

import numpy as np

from brain.decision import Actions, interpret
from brain.memory import RecurrentMemory
from brain.neural_network import Matrix, dense, random_matrix
from brain.perception import SENSOR_COUNT, perceive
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


class Brain:
    def __init__(self, seed: int | None = None, genome: Genome | None = None) -> None:
        rng = random.Random(seed)
        self._policy_rng = rng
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
        self.last_sensors = [0.0] * SENSOR_COUNT
        self.last_actions = interpret([0.0] * ACTION_COUNT)
        self._last_policy_mean = np.zeros(ACTION_COUNT, dtype=np.float64)
        self._last_policy_noise = np.zeros(ACTION_COUNT, dtype=np.float64)
        self._last_policy_hidden = np.zeros(DECISION_HIDDEN_SIZE, dtype=np.float64)
        self.reward_baseline = 0.0
        self.last_reward = 0.0
        self.total_reward = 0.0
        self.has_thought = False

    def think(self, creature, nearby_food: list, nearby_creatures: list) -> Actions:
        self.last_sensors = perceive(creature, nearby_food, nearby_creatures)
        encoded = dense(
            np.asarray(self.last_sensors, dtype=np.float64),
            self.encoder_weights,
            self.encoder_biases,
        )
        memory = self.memory.update(encoded)
        hidden = dense(
            np.concatenate((encoded, memory)),
            self.decision_weights,
            self.decision_biases,
        )
        self._last_policy_hidden = hidden
        self._last_policy_mean = dense(hidden, self.output_weights, self.output_biases)
        outputs = []
        for mean in self._last_policy_mean:
            sample = clamp(
                mean + self._policy_rng.gauss(0.0, POLICY_EXPLORATION), -1.0, 1.0
            )
            outputs.append(sample)
        sampled_outputs = np.asarray(outputs, dtype=np.float64)
        self._last_policy_noise = sampled_outputs - self._last_policy_mean
        self.last_actions = interpret(outputs)
        self.has_thought = True
        return self.last_actions

    def learn(self, reward: float) -> None:
        """Apply one reward-modulated policy-gradient update to the action layer."""
        reward = clamp(reward, -1.0, 1.0)
        advantage = clamp(reward - self.reward_baseline, -1.0, 1.0)
        self.reward_baseline += REWARD_BASELINE_RATE * (
            reward - self.reward_baseline
        )
        self.last_reward = reward
        self.total_reward += reward

        update_scale = POLICY_LEARNING_RATE * advantage / (POLICY_EXPLORATION**2)
        means = self._last_policy_mean
        gradients = (
            update_scale
            * self._last_policy_noise
            * (1.0 - means * means)
        )
        self.output_weights += gradients[:, np.newaxis] * self._last_policy_hidden
        self.output_biases += gradients
