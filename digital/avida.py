"""Avida layer: instruction-executing digital organisms and logic tasks.

Each organism owns a small virtual CPU with registers ``r0``, ``r1`` and
``out``.  It executes its circular genome, reads environmental inputs, writes
an output, and earns energy when that output computes a recognised Boolean
task on several different input pairs.  Energy pays for instructions, upkeep
and reproduction.  Task performers receive more scheduler merit, reproduce
more often, and pass mutated genomes to their offspring.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Callable

from config import (
    AVIDA_CYCLES_PER_SECOND,
    AVIDA_INSTRUCTION_COST,
    AVIDA_MAX_ENERGY,
    AVIDA_MAX_POPULATION,
    AVIDA_MUTATION_RATE,
    AVIDA_REPRODUCTION_THRESHOLD,
    AVIDA_STARTING_ENERGY,
    AVIDA_TASK_PROOF_INPUTS,
    AVIDA_UPKEEP_PER_SECOND,
)

# ---------------------------------------------------------------- instruction set
AVIDA_NOP = 0
AVIDA_READ_A = 1
AVIDA_READ_B = 2
AVIDA_NOT = 3
AVIDA_NAND = 4
AVIDA_AND = 5
AVIDA_OR = 6
AVIDA_XOR = 7
AVIDA_SWAP = 8
AVIDA_WRITE = 9
AVIDA_SHIFT_L = 10
AVIDA_SHIFT_R = 11
AVIDA_REPRO = 12
AVIDA_OP_COUNT = 13
AVIDA_MAX_GENOME_LENGTH = 64
AVIDA_MAX_AGE_CYCLES = 1800
AVIDA_INSTRUCTION_NAMES = (
    "nop", "read_a", "read_b", "not", "nand", "and", "or", "xor",
    "swap", "write", "shl", "shr", "repro",
)

INPUT_PAIRS: tuple[tuple[int, int], ...] = (
    (0x0F, 0x33),
    (0x55, 0x0A),
    (0x3C, 0x69),
    (0xAA, 0x0F),
    (0x81, 0x7E),
    (0x24, 0x99),
    (0xF0, 0x1B),
    (0x66, 0xC3),
)


@dataclass(frozen=True)
class LogicTask:
    name: str
    complexity: int
    reward: float
    evaluate: Callable[[int, int], int]


LOGIC_TASKS: tuple[LogicTask, ...] = (
    LogicTask("NOT", 1, 14.0, lambda a, b: (~a) & 0xFF),
    LogicTask("NAND", 2, 18.0, lambda a, b: (~(a & b)) & 0xFF),
    LogicTask("AND", 2, 18.0, lambda a, b: a & b),
    LogicTask("OR", 2, 18.0, lambda a, b: a | b),
    LogicTask("XOR", 2, 20.0, lambda a, b: a ^ b),
    LogicTask("NOR", 3, 24.0, lambda a, b: (~(a | b)) & 0xFF),
    LogicTask("XNOR", 3, 24.0, lambda a, b: (~(a ^ b)) & 0xFF),
    LogicTask("ANDN", 3, 26.0, lambda a, b: (a & (~b)) & 0xFF),
)
TASK_INDEX = {task.name: index for index, task in enumerate(LOGIC_TASKS)}
TASK_COUNT = len(LOGIC_TASKS)
TASK_BITS = tuple(1 << index for index in range(TASK_COUNT))
TASK_OUTPUTS = tuple(
    tuple(task.evaluate(a, b) for a, b in INPUT_PAIRS)
    for task in LOGIC_TASKS
)
INPUT_PAIR_COUNT = len(INPUT_PAIRS)

_DESIGNED_GENOMES: dict[str, list[int]] = {
    "NOT": [AVIDA_READ_A, AVIDA_NOT, AVIDA_WRITE, AVIDA_REPRO],
    "NAND": [AVIDA_READ_A, AVIDA_READ_B, AVIDA_NAND, AVIDA_WRITE, AVIDA_REPRO],
    "AND": [AVIDA_READ_A, AVIDA_READ_B, AVIDA_AND, AVIDA_WRITE, AVIDA_REPRO],
    "OR": [AVIDA_READ_A, AVIDA_READ_B, AVIDA_OR, AVIDA_WRITE, AVIDA_REPRO],
    "XOR": [AVIDA_READ_A, AVIDA_READ_B, AVIDA_XOR, AVIDA_WRITE, AVIDA_REPRO],
    "NOR": [AVIDA_READ_A, AVIDA_READ_B, AVIDA_OR, AVIDA_NOT, AVIDA_WRITE, AVIDA_REPRO],
    "XNOR": [AVIDA_READ_A, AVIDA_READ_B, AVIDA_XOR, AVIDA_NOT, AVIDA_WRITE, AVIDA_REPRO],
    "ANDN": [
        AVIDA_READ_A, AVIDA_READ_B, AVIDA_SWAP, AVIDA_NOT,
        AVIDA_SWAP, AVIDA_AND, AVIDA_WRITE, AVIDA_REPRO,
    ],
}
SEED_TASKS = ("NOT", "NAND", "AND", "OR", "XOR")


def designed_genome(task_name: str) -> list[int]:
    """Return a hand-built genome that computes the named Boolean task."""
    return list(_DESIGNED_GENOMES[task_name.upper()])


@dataclass
class AvidaOrganism:
    organism_id: int
    genome: list[int]
    energy: float = AVIDA_STARTING_ENERGY
    generation: int = 0
    parent_id: int = 0
    ip: int = 0
    r0: int = 0
    r1: int = 0
    out: int = 0
    task_mask: int = 0
    matches: list[int] = field(default_factory=lambda: [0] * len(LOGIC_TASKS))
    input_phase: int = 0
    writes: int = 0
    age_cycles: int = 0
    cpu_credit: float = 0.0
    offspring: int = 0

    @property
    def completed_tasks(self) -> int:
        return self.task_mask.bit_count()


class AvidaPopulation:
    def __init__(
        self,
        seed: int | None = None,
        initial_population: int | None = None,
        max_population: int = AVIDA_MAX_POPULATION,
        cycles_per_second: float = AVIDA_CYCLES_PER_SECOND,
        mutation_rate: float = AVIDA_MUTATION_RATE,
    ) -> None:
        if max_population < 1:
            raise ValueError("max_population must be at least 1")
        self.seed = seed
        self._rng = random.Random(seed)
        self.max_population = int(max_population)
        self.cycles_per_second = float(cycles_per_second)
        self.mutation_rate = float(mutation_rate)
        self.organisms: dict[int, AvidaOrganism] = {}
        self._next_id = 1
        self._cpu_pool = 0.0
        self.births = 0
        self.deaths = 0
        self.max_generation = 0
        self.peak_population = 0
        self.last_cycles = 0
        self.reseed_count = 0
        self.task_counts: dict[str, int] = {task.name: 0 for task in LOGIC_TASKS}
        self.tasks_seen: set[str] = set()
        self.highest_complexity = 0
        self.reseed_on_extinction = initial_population is None
        if initial_population is None:
            self._seed_default()
        else:
            self._seed_count(int(initial_population))
        self._refresh_starting_phase()

    # -------------------------------------------------------------------- setup
    def _refresh_starting_phase(self) -> None:
        for organism in self.organisms.values():
            organism.input_phase = self._rng.randrange(len(INPUT_PAIRS))

    def _seed_count(self, count: int) -> None:
        tasks = SEED_TASKS
        for index in range(max(0, count)):
            genome = designed_genome(tasks[index % len(tasks)])
            organism = self.add_organism(genome, energy=AVIDA_STARTING_ENERGY)
            if organism is not None:
                organism.input_phase = self._rng.randrange(len(INPUT_PAIRS))

    def _seed_default(self) -> None:
        for task_name in SEED_TASKS:
            for _ in range(4):
                self.add_organism(designed_genome(task_name))
        for _ in range(6):
            length = self._rng.randint(8, 14)
            genome = [self._rng.randrange(AVIDA_OP_COUNT - 1) for _ in range(length)]
            genome.append(AVIDA_REPRO)
            self.add_organism(genome)

    def _random_opcode(self) -> int:
        # NOPs are common so genomes can carry neutral padding that selection
        # can later trim, while functional instructions remain available.
        if self._rng.random() < 0.16:
            return AVIDA_NOP
        return self._rng.randrange(1, AVIDA_OP_COUNT)

    def add_organism(
        self,
        genome: list[int],
        energy: float = AVIDA_STARTING_ENERGY,
        generation: int = 0,
        parent_id: int = 0,
    ) -> AvidaOrganism | None:
        if not genome or len(self.organisms) >= self.max_population:
            return None
        organism = AvidaOrganism(
            organism_id=self._next_id,
            genome=list(genome[:AVIDA_MAX_GENOME_LENGTH]),
            energy=min(AVIDA_MAX_ENERGY, float(energy)),
            generation=int(generation),
            parent_id=parent_id,
            input_phase=self._rng.randrange(len(INPUT_PAIRS)),
        )
        self._next_id += 1
        self.organisms[organism.organism_id] = organism
        self.births += 1
        self.max_generation = max(self.max_generation, generation)
        self.peak_population = max(self.peak_population, len(self.organisms))
        return organism

    # ----------------------------------------------------------------- properties
    @property
    def population(self) -> int:
        return len(self.organisms)

    @property
    def average_energy(self) -> float:
        if not self.organisms:
            return 0.0
        return sum(o.energy for o in self.organisms.values()) / len(self.organisms)

    @property
    def average_genome_length(self) -> float:
        if not self.organisms:
            return 0.0
        return sum(len(o.genome) for o in self.organisms.values()) / len(self.organisms)

    @property
    def active_tasks(self) -> set[str]:
        active: set[str] = set()
        for organism in self.organisms.values():
            mask = organism.task_mask
            for index, task in enumerate(LOGIC_TASKS):
                if mask & (1 << index):
                    active.add(task.name)
        return active

    @property
    def active_complexity(self) -> int:
        active = self.active_tasks
        return sum(task.complexity for task in LOGIC_TASKS if task.name in active)

    @staticmethod
    def merit(organism: AvidaOrganism) -> float:
        return max(0.25, 1.0 + 0.5 * organism.completed_tasks)

    # -------------------------------------------------------------------- copying
    def mutate_genome(self, genome: list[int]) -> list[int]:
        child = list(genome)
        rate = self.mutation_rate
        for index in range(len(child)):
            if self._rng.random() < rate:
                child[index] = self._random_opcode()
        scaled = rate * max(1, len(child))
        if len(child) > 4 and self._rng.random() < scaled * 0.18:
            del child[self._rng.randrange(len(child))]
        if len(child) < AVIDA_MAX_GENOME_LENGTH and self._rng.random() < scaled * 0.22:
            child.insert(self._rng.randrange(len(child) + 1), self._random_opcode())
        if len(child) < AVIDA_MAX_GENOME_LENGTH - 1 and self._rng.random() < scaled * 0.10:
            index = self._rng.randrange(len(child))
            child.insert(index, child[index])
        if not child:
            child = [AVIDA_NOP, AVIDA_REPRO]
        return child[:AVIDA_MAX_GENOME_LENGTH]

    # ------------------------------------------------------------------- dynamics
    def step(self, dt: float) -> None:
        if dt <= 0:
            return
        self.last_cycles = 0
        if not self.organisms:
            if self.reseed_on_extinction:
                self.reseed_count += 1
                for task_name in ("NOT", "NAND", "AND"):
                    self.add_organism(designed_genome(task_name))
            return

        # Upkeep is paid continuously by every living organism.
        upkeep = AVIDA_UPKEEP_PER_SECOND * dt
        for organism in list(self.organisms.values()):
            organism.energy -= upkeep
            if organism.energy <= 0:
                self._kill(organism)
        if not self.organisms:
            return

        budget = self.cycles_per_second * dt + self._cpu_pool
        whole = int(budget)
        self._cpu_pool = budget - whole
        if whole <= 0:
            return

        living = list(self.organisms.values())
        weights = [1.0 + 0.5 * organism.task_mask.bit_count() for organism in living]
        total_weight = sum(weights)
        newborns: list[AvidaOrganism] = []
        cycles_used = 0
        organisms = self.organisms
        input_pairs = INPUT_PAIRS
        input_pair_count = INPUT_PAIR_COUNT
        evaluate_write = self._evaluate_write
        reproduce = self._reproduce
        kill = self._kill
        for organism, weight in zip(living, weights):
            organism_id = organism.organism_id
            if organism_id not in organisms:
                continue
            organism.cpu_credit += whole * (weight / total_weight)
            allowance = int(organism.cpu_credit)
            if allowance > 64:
                allowance = 64
            if allowance <= 0:
                continue
            organism.cpu_credit -= allowance
            genome = organism.genome
            if not genome:
                organism.energy = 0.0
                cycles_used += 1
                kill(organism)
                continue
            genome_len = len(genome)
            ip = organism.ip
            if ip >= genome_len:
                ip = ip % genome_len
            executed = 0
            while executed < allowance:
                op = genome[ip]
                ip += 1
                if ip == genome_len:
                    ip = 0
                organism.ip = ip
                organism.age_cycles += 1
                organism.energy -= AVIDA_INSTRUCTION_COST
                executed += 1
                cycles_used += 1
                if op == AVIDA_NOP:
                    pass
                elif op == AVIDA_READ_A:
                    pair_index = (organism.input_phase + organism.writes) % input_pair_count
                    organism.r0 = input_pairs[pair_index][0]
                elif op == AVIDA_READ_B:
                    pair_index = (organism.input_phase + organism.writes) % input_pair_count
                    organism.r1 = input_pairs[pair_index][1]
                elif op == AVIDA_NOT:
                    organism.r0 = (~organism.r0) & 0xFF
                elif op == AVIDA_NAND:
                    organism.r0 = (~(organism.r0 & organism.r1)) & 0xFF
                elif op == AVIDA_AND:
                    organism.r0 = organism.r0 & organism.r1
                elif op == AVIDA_OR:
                    organism.r0 = organism.r0 | organism.r1
                elif op == AVIDA_XOR:
                    organism.r0 = organism.r0 ^ organism.r1
                elif op == AVIDA_SWAP:
                    organism.r0, organism.r1 = organism.r1, organism.r0
                elif op == AVIDA_SHIFT_L:
                    organism.r0 = (organism.r0 << 1) & 0xFF
                elif op == AVIDA_SHIFT_R:
                    organism.r0 = organism.r0 >> 1
                elif op == AVIDA_WRITE:
                    evaluate_write(organism)
                elif op == AVIDA_REPRO:
                    reproduce(organism, newborns)
                if (
                    organism.energy <= 0
                    or organism.age_cycles > AVIDA_MAX_AGE_CYCLES
                ):
                    kill(organism)
                    break
            if executed < allowance and organism_id in organisms:
                organism.cpu_credit += allowance - executed
        for child in newborns:
            if len(self.organisms) >= self.max_population:
                # The habitat is full: the weakest non-parent organism is
                # displaced by the newborn, keeping selection active at capacity.
                candidates = [
                    other
                    for other in self.organisms.values()
                    if other.organism_id != child.parent_id
                ]
                if not candidates:
                    candidates = list(self.organisms.values())
                if not candidates:
                    self.births -= 1
                    continue
                victim = min(
                    candidates, key=lambda other: (other.energy, -other.age_cycles)
                )
                self._kill(victim)
            self.organisms[child.organism_id] = child
        self.last_cycles = cycles_used

    def _kill(self, organism: AvidaOrganism) -> None:
        if organism.organism_id in self.organisms:
            del self.organisms[organism.organism_id]
            self.deaths += 1

    def _execute_instruction(
        self, organism: AvidaOrganism, newborns: list[AvidaOrganism]
    ) -> None:
        genome = organism.genome
        if not genome:
            organism.energy = 0.0
            return
        op = genome[organism.ip % len(genome)]
        organism.ip = (organism.ip + 1) % len(genome)
        organism.age_cycles += 1
        organism.energy -= AVIDA_INSTRUCTION_COST

        if op == AVIDA_NOP:
            return
        if op == AVIDA_READ_A:
            pair_index = (organism.input_phase + organism.writes) % len(INPUT_PAIRS)
            organism.r0 = INPUT_PAIRS[pair_index][0]
            return
        if op == AVIDA_READ_B:
            pair_index = (organism.input_phase + organism.writes) % len(INPUT_PAIRS)
            organism.r1 = INPUT_PAIRS[pair_index][1]
            return
        if op == AVIDA_NOT:
            organism.r0 = (~organism.r0) & 0xFF
        elif op == AVIDA_NAND:
            organism.r0 = (~(organism.r0 & organism.r1)) & 0xFF
        elif op == AVIDA_AND:
            organism.r0 = organism.r0 & organism.r1
        elif op == AVIDA_OR:
            organism.r0 = organism.r0 | organism.r1
        elif op == AVIDA_XOR:
            organism.r0 = organism.r0 ^ organism.r1
        elif op == AVIDA_SWAP:
            organism.r0, organism.r1 = organism.r1, organism.r0
        elif op == AVIDA_SHIFT_L:
            organism.r0 = (organism.r0 << 1) & 0xFF
        elif op == AVIDA_SHIFT_R:
            organism.r0 = organism.r0 >> 1
        elif op == AVIDA_WRITE:
            self._evaluate_write(organism)
            return
        elif op == AVIDA_REPRO:
            self._reproduce(organism, newborns)
            return

    def _evaluate_write(self, organism: AvidaOrganism) -> None:
        out = organism.r0 & 0xFF
        organism.out = out
        pair_index = (organism.input_phase + organism.writes) % INPUT_PAIR_COUNT
        input_bit = 1 << pair_index
        task_mask = organism.task_mask
        matches = organism.matches
        task_outputs = TASK_OUTPUTS
        task_counts = self.task_counts
        tasks_seen = self.tasks_seen
        for index in range(TASK_COUNT):
            task_bit = TASK_BITS[index]
            if task_mask & task_bit:
                continue
            if out == task_outputs[index][pair_index]:
                matched = matches[index] | input_bit
                matches[index] = matched
                if matched.bit_count() >= AVIDA_TASK_PROOF_INPUTS:
                    task_mask |= task_bit
                    task = LOGIC_TASKS[index]
                    energy = organism.energy + task.reward
                    organism.energy = (
                        AVIDA_MAX_ENERGY if energy > AVIDA_MAX_ENERGY else energy
                    )
                    task_counts[task.name] += 1
                    tasks_seen.add(task.name)
                    if task.complexity > self.highest_complexity:
                        self.highest_complexity = task.complexity
            else:
                matches[index] = 0
        organism.task_mask = task_mask
        organism.writes += 1

    def _reproduce(
        self, organism: AvidaOrganism, newborns: list[AvidaOrganism]
    ) -> None:
        if organism.energy < AVIDA_REPRODUCTION_THRESHOLD:
            return
        child_genome = self.mutate_genome(organism.genome)
        half = organism.energy * 0.5
        organism.energy = half
        child = AvidaOrganism(
            organism_id=self._next_id,
            genome=child_genome,
            energy=half,
            generation=organism.generation + 1,
            parent_id=organism.organism_id,
            input_phase=self._rng.randrange(len(INPUT_PAIRS)),
        )
        self._next_id += 1
        self.births += 1
        self.max_generation = max(self.max_generation, child.generation)
        organism.offspring += 1
        # Both parent and child must earn task rewards afresh before dividing.
        organism.task_mask = 0
        organism.matches = [0] * len(LOGIC_TASKS)
        newborns.append(child)
        self.peak_population = max(
            self.peak_population, min(self.max_population, len(self.organisms) + len(newborns))
        )

    # ------------------------------------------------------------------- reporting
    def stats(self) -> dict[str, float | int]:
        return {
            "population": self.population,
            "average_energy": self.average_energy,
            "average_genome_length": self.average_genome_length,
            "max_generation": self.max_generation,
            "births": self.births,
            "deaths": self.deaths,
            "tasks_seen": len(self.tasks_seen),
            "total_tasks": len(LOGIC_TASKS),
            "active_tasks": len(self.active_tasks),
            "active_complexity": self.active_complexity,
            "highest_complexity": self.highest_complexity,
            "last_cycles": self.last_cycles,
            "reseed_count": self.reseed_count,
            "peak_population": self.peak_population,
        }
