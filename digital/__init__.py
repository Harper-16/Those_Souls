"""Digital-evolution layers: Tierra-style CPU ecology and Avida-style CPUs."""

from digital.avida import (
    AVIDA_OP_COUNT,
    AvidaOrganism,
    AvidaPopulation,
    LOGIC_TASKS,
    designed_genome,
)
from digital.tierra import (
    TIERRA_OP_COUNT,
    TierraOrganism,
    TierraPool,
    ancestor_genome,
)

__all__ = [
    "AVIDA_OP_COUNT",
    "AvidaOrganism",
    "AvidaPopulation",
    "LOGIC_TASKS",
    "TIERRA_OP_COUNT",
    "TierraOrganism",
    "TierraPool",
    "ancestor_genome",
    "designed_genome",
]
