"""Tierra layer: self-copying digital organisms competing for CPU and memory.

This is an inspired, compact Tierra-like virtual machine rather than a port of
Tom Ray's original assembler.  Genomes are strings of five instructions:

``ALLOC``  begin building a child copy in a fresh buffer
``COPY``   copy the next own instruction into the child buffer
``LOOP``   jump back to the first ``COPY`` while genes remain to be copied
``DIVIDE`` split off the finished child if the whole genome was copied
``NOP``    do nothing (junk that selection can delete)

The canonical ancestor is ``ALLOC, COPY, LOOP, DIVIDE`` plus a tail of junk
``NOP`` genes.  Its replication time is proportional to genome length, so when
CPU time is finite, leaner replicators are favoured.  Copying is imperfect:
substitutions, insertions, deletions and duplications create mutants, most of
which are sterile and eventually time out, while a few become faster or find
new forms.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import random

from config import (
    TIERRA_COPY_MUTATION_RATE,
    TIERRA_CYCLES_PER_SECOND,
    TIERRA_INITIAL_JUNK,
    TIERRA_INITIAL_POPULATION,
    TIERRA_MAX_POPULATION,
    TIERRA_MEMORY_CAPACITY,
)

TIERRA_ALLOC = 0
TIERRA_COPY = 1
TIERRA_LOOP = 2
TIERRA_DIVIDE = 3
TIERRA_NOP = 4
TIERRA_OP_COUNT = 5
TIERRA_CORE_OPS = (TIERRA_ALLOC, TIERRA_COPY, TIERRA_LOOP, TIERRA_DIVIDE)
TIERRA_MAX_GENOME_LENGTH = 64


@dataclass
class TierraOrganism:
    organism_id: int
    genome: list[int]
    generation: int = 0
    parent_id: int = 0
    pc: int = 0
    read_pointer: int = 0
    child_buffer: list[int] = field(default_factory=list)
    allocated: bool = False
    cycle_age: int = 0
    cycles_since_birth: int = 0
    cpu_credit: float = 0.0
    offspring: int = 0

    @property
    def copy_index(self) -> int | None:
        try:
            return self.genome.index(TIERRA_COPY)
        except ValueError:
            return None

    @property
    def can_replicate(self) -> bool:
        return (
            len(self.genome) >= len(TIERRA_CORE_OPS)
            and all(op in self.genome for op in TIERRA_CORE_OPS)
        )


def ancestor_genome(junk: int = TIERRA_INITIAL_JUNK) -> list[int]:
    """Return the minimal self-replicator padded with deletable junk genes."""
    return [TIERRA_ALLOC, TIERRA_COPY, TIERRA_LOOP, TIERRA_DIVIDE] + [
        TIERRA_NOP
    ] * max(0, junk)


class TierraPool:
    def __init__(
        self,
        seed: int | None = None,
        initial_population: int = TIERRA_INITIAL_POPULATION,
        max_population: int = TIERRA_MAX_POPULATION,
        memory_capacity: int = TIERRA_MEMORY_CAPACITY,
        cycles_per_second: float = TIERRA_CYCLES_PER_SECOND,
        mutation_rate: float = TIERRA_COPY_MUTATION_RATE,
        initial_junk: int = TIERRA_INITIAL_JUNK,
    ) -> None:
        if max_population < 1:
            raise ValueError("max_population must be at least 1")
        if memory_capacity < 1:
            raise ValueError("memory_capacity must be at least 1")
        self.seed = seed
        self._rng = random.Random(seed)
        self.max_population = int(max_population)
        self.memory_capacity = int(memory_capacity)
        self.cycles_per_second = float(cycles_per_second)
        self.mutation_rate = float(mutation_rate)
        self.organisms: dict[int, TierraOrganism] = {}
        self._next_id = 1
        self._cpu_pool = 0.0
        self._scheduler_cursor = 0
        self.last_cycles = 0
        self.births = 0
        self.deaths = 0
        self.max_generation = 0
        self.peak_population = 0
        self._ancestor = ancestor_genome(initial_junk)
        self._seed_initial(initial_population)

    def _seed_initial(self, count: int) -> None:
        for _ in range(max(0, int(count))):
            if not self._has_room_for(self._ancestor):
                break
            self._add_organism(self._ancestor, generation=0, parent_id=0)

    # --------------------------------------------------------------- properties
    @property
    def population(self) -> int:
        return len(self.organisms)

    @property
    def memory_used(self) -> int:
        return sum(len(organism.genome) for organism in self.organisms.values())

    @property
    def average_genome_length(self) -> float:
        if not self.organisms:
            return 0.0
        return sum(len(organism.genome) for organism in self.organisms.values()) / len(
            self.organisms
        )

    @property
    def replicator_fraction(self) -> float:
        if not self.organisms:
            return 0.0
        active = sum(organism.can_replicate for organism in self.organisms.values())
        return active / len(self.organisms)

    @property
    def average_age_cycles(self) -> float:
        if not self.organisms:
            return 0.0
        return sum(organism.cycle_age for organism in self.organisms.values()) / len(
            self.organisms
        )

    def _has_room_for(self, genome: list[int]) -> bool:
        if len(self.organisms) >= self.max_population:
            return False
        return self.memory_used + len(genome) <= self.memory_capacity

    # -------------------------------------------------------------------- birth
    def _add_organism(
        self, genome: list[int], generation: int, parent_id: int
    ) -> TierraOrganism | None:
        if not genome:
            genome = [TIERRA_NOP]
        if not self._has_room_for(genome):
            return None
        organism = TierraOrganism(
            organism_id=self._next_id,
            genome=list(genome),
            generation=generation,
            parent_id=parent_id,
        )
        self._next_id += 1
        self.organisms[organism.organism_id] = organism
        self.births += 1
        self.peak_population = max(self.peak_population, len(self.organisms))
        self.max_generation = max(self.max_generation, generation)
        return organism

    def mutate_genome(self, genome: list[int]) -> list[int]:
        """Apply copy errors during division and return a new genome."""
        child = list(genome)
        rate = self.mutation_rate
        for index in range(len(child)):
            if self._rng.random() < rate:
                child[index] = self._rng.randrange(TIERRA_OP_COUNT)
        # Structural mutations are proportional to genome length, as each
        # copied gene is another chance for an insertion/deletion/duplication.
        scaled = rate * max(1, len(child))
        if len(child) > 1 and self._rng.random() < scaled * 0.55:
            del child[self._rng.randrange(len(child))]
        if len(child) < TIERRA_MAX_GENOME_LENGTH and self._rng.random() < scaled * 0.30:
            child.insert(
                self._rng.randrange(len(child) + 1),
                self._rng.randrange(TIERRA_OP_COUNT),
            )
        if len(child) < TIERRA_MAX_GENOME_LENGTH and self._rng.random() < scaled * 0.22:
            index = self._rng.randrange(len(child))
            child.insert(index, child[index])
        if not child:
            child = [TIERRA_NOP]
        return child

    # ----------------------------------------------------------------- dynamics
    def step(self, dt: float) -> None:
        """Run one CPU-time slice of the Tierra population."""
        if dt <= 0:
            return
        self.last_cycles = 0
        if not self.organisms:
            return
        budget = self.cycles_per_second * dt + self._cpu_pool
        whole = int(budget)
        self._cpu_pool = budget - whole
        if whole <= 0:
            return
        order = list(self.organisms.values())
        n = len(order)
        if n == 0:
            return
        share, extra = divmod(whole, n)
        start = self._scheduler_cursor % n
        bonus_ids = {
            order[(start + offset) % n].organism_id for offset in range(extra)
        }
        self._scheduler_cursor = (start + extra) % max(1, n)
        cycles_used = 0
        organisms = self.organisms
        kill = self._kill
        execute = self._execute_instruction
        for organism in order:
            organism_id = organism.organism_id
            if organism_id not in organisms:
                continue
            organism.cpu_credit += share + (1 if organism_id in bonus_ids else 0)
            allowance = int(organism.cpu_credit)
            if allowance <= 0:
                continue
            organism.cpu_credit -= allowance
            # Keep one slow organism from executing an unbounded burst if dt is
            # unusually large; unused credit remains for the next tick.
            if allowance > 96:
                allowance = 96
            executed = 0
            genome = organism.genome
            if not genome:
                cycles_used += 1
                kill(organism)
                continue
            genome_len = len(genome)
            age_limit = 16 * genome_len + 48
            copy_index = None
            try:
                copy_index = genome.index(TIERRA_COPY)
            except ValueError:
                pass
            pc = organism.pc
            while executed < allowance:
                op = genome[pc]
                pc += 1
                if pc == genome_len:
                    pc = 0
                organism.pc = pc
                organism.cycle_age += 1
                cycles_since_birth = organism.cycles_since_birth + 1
                organism.cycles_since_birth = cycles_since_birth
                executed += 1
                cycles_used += 1
                if op == TIERRA_COPY:
                    if organism.allocated:
                        read_pointer = organism.read_pointer
                        if read_pointer < genome_len:
                            organism.child_buffer.append(genome[read_pointer])
                            organism.read_pointer = read_pointer + 1
                elif op == TIERRA_LOOP:
                    if organism.allocated and organism.read_pointer < genome_len:
                        if copy_index is not None:
                            pc = copy_index
                            organism.pc = pc
                elif op == TIERRA_ALLOC:
                    organism.child_buffer = []
                    organism.read_pointer = 0
                    organism.allocated = True
                elif op == TIERRA_DIVIDE:
                    if (
                        organism.allocated
                        and organism.read_pointer >= genome_len
                        and organism.child_buffer
                    ):
                        child_genome = self.mutate_genome(organism.child_buffer)
                        child = self._add_organism(
                            child_genome,
                            generation=organism.generation + 1,
                            parent_id=organism_id,
                        )
                        # Whether or not memory was available, the copy cycle concludes.
                        organism.child_buffer = []
                        organism.read_pointer = 0
                        organism.allocated = False
                        if child is not None:
                            organism.offspring += 1
                            organism.cycles_since_birth = 0
                            cycles_since_birth = 0
                if cycles_since_birth > age_limit:
                    kill(organism)
                    break
            # Return cycles that were not executed (only happens on death or cap).
            if executed < allowance and organism_id in organisms:
                organism.cpu_credit += allowance - executed
        self.last_cycles = cycles_used

    @staticmethod
    def _age_limit(organism: TierraOrganism) -> int:
        # Generous enough for functional replicators, short enough that sterile
        # mutants relinquish CPU time and memory.
        return 16 * len(organism.genome) + 48

    def _kill(self, organism: TierraOrganism) -> None:
        if organism.organism_id in self.organisms:
            del self.organisms[organism.organism_id]
            self.deaths += 1

    def _execute_instruction(self, organism: TierraOrganism) -> None:
        genome = organism.genome
        if not genome:
            self._kill(organism)
            return
        op = genome[organism.pc % len(genome)]
        organism.pc = (organism.pc + 1) % len(genome)
        organism.cycle_age += 1
        organism.cycles_since_birth += 1

        if op == TIERRA_ALLOC:
            organism.child_buffer = []
            organism.read_pointer = 0
            organism.allocated = True
        elif op == TIERRA_COPY:
            if organism.allocated and organism.read_pointer < len(genome):
                organism.child_buffer.append(genome[organism.read_pointer])
                organism.read_pointer += 1
        elif op == TIERRA_LOOP:
            if organism.allocated and organism.read_pointer < len(genome):
                copy_index = organism.copy_index
                if copy_index is not None:
                    organism.pc = copy_index
        elif op == TIERRA_DIVIDE:
            if (
                organism.allocated
                and organism.read_pointer >= len(genome)
                and organism.child_buffer
            ):
                child_genome = self.mutate_genome(organism.child_buffer)
                child = self._add_organism(
                    child_genome,
                    generation=organism.generation + 1,
                    parent_id=organism.organism_id,
                )
                # Whether or not memory was available, the copy cycle concludes.
                organism.child_buffer = []
                organism.read_pointer = 0
                organism.allocated = False
                if child is not None:
                    organism.offspring += 1
                    organism.cycles_since_birth = 0
        # NOP and unrecognised opcodes simply fall through.

    # ------------------------------------------------------------------- stats
    def length_histogram(self, bins: int = 12) -> list[int]:
        counts = [0] * bins
        if not self.organisms:
            return counts
        upper = max(8, int(max(len(o.genome) for o in self.organisms.values())) + 1)
        for organism in self.organisms.values():
            index = min(bins - 1, (len(organism.genome) * bins) // upper)
            counts[index] += 1
        return counts

    def stats(self) -> dict[str, float | int]:
        return {
            "population": self.population,
            "average_genome_length": self.average_genome_length,
            "max_generation": self.max_generation,
            "births": self.births,
            "deaths": self.deaths,
            "memory_used": self.memory_used,
            "memory_capacity": self.memory_capacity,
            "replicator_fraction": self.replicator_fraction,
            "last_cycles": self.last_cycles,
            "peak_population": self.peak_population,
        }
