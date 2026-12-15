# Those Souls

**Those Souls** is a unified artificial-life aquarium: six living systems share
one world, one chemistry, and one screen. A pixel-art cell ecosystem with
evolving neural organisms lives alongside a continuous Lenia microbial mist, a
Tierra-style CPU ecology, an Avida-style community of task-solving digital
organisms, Particle Life swarms, and a flock of pollinating Boids. You can
watch them interact, switch any layer off, or design new creatures in the
in-app **Creature Forge** and release them into the wild.

![Those Souls](https://img.shields.io/badge/life-unified-4adec0) ![Python](https://img.shields.io/badge/python-3.12-blue) ![Tests](https://img.shields.io/badge/tests-89%20passing-brightgreen)

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 main.py
```

Requirements: Python 3.12+ (3.10+ should work), Pygame 2.6+, NumPy.

The window is 1500×800: a 1200×800 living world canvas and a 300 px
observatory sidebar. The logical world is a 240×160 cell grid (5 px cells)
with the Lenia field layered at half resolution and upsampled for display.

## Controls

| Input | Action |
| --- | --- |
| **1 – 6** | Toggle layers: Lenia, Tierra, Avida, Particle Life, Boids, Ecosystem |
| **C** | Open/close the Creature Forge |
| **Space** | Pause / resume |
| **+ / -** | Increase / decrease simulation speed (up to 8×) |
| **S** | Advance exactly one fixed tick and pause |
| **R** | Reset the world (fresh random seed by default; fixed seed stays fixed) |
| **V** | Show/hide the selected organism's vision radius |
| **Left click** | Select an organism on the canvas |
| **Sidebar** | Click layer cards to toggle them; click Pause / Reset / Creature Forge |
| **Esc** | Close the Forge, or quit when it is closed |
| **Forge** | **Tab** next text field, **Enter** finish editing, **Esc** close, drag sliders, click chips and buttons |

## The six layers

Everything is simulated together by default. Each layer gets its own seed
derived deterministically from the world seed, so a fixed seed replays the
whole six-layer world identically.

### 1. Lenia — microbial mist

A toroidal continuous cellular automaton rendered as an additive teal glow.
A smooth ring kernel and Gaussian growth window produce moving colonies. The
seed routine retries deterministically until it finds a self-sustaining
inoculum, so the mist stays alive for any world seed. In the shared world the
mist:

- consumes soil nutrients,
- takes up carbon dioxide and releases oxygen during daylight,
- can be grazed by herbivores and omnivores for energy,
- is cleared around newly spawned or released organisms.

### 2. Tierra — self-copying digital organisms

A compact inspired Tierra VM. Genomes are sequences of `ALLOC`, `COPY`, `LOOP`,
`DIVIDE`, and `NOP`. Organisms earn CPU slices and memory; imperfect copying
introduces substitutions, insertions, deletions, and duplications. Leaner or
faster replicators spread, while sterile mutants time out. Population is
bounded by both a population cap and a shared memory capacity. Digital births
and task activity release a nutrient flux into the shared soil.

### 3. Avida — task-solving digital CPUs

Each digital organism executes a circular genome over a small instruction set
(`read_a`, `read_b`, `not`, `nand`, `and`, `or`, `xor`, `swap`, `write`,
shifts, `repro`, `nop`). Writing an output that matches one of eight Boolean
logic tasks (NOT, NAND, AND, OR, XOR, NOR, XNOR, ANDN) on enough inputs earns
energy and scheduler merit. Energy pays instruction costs, upkeep, and
reproduction; offspring inherit mutated genomes. Completed tasks and births
add to the digital nutrient flux.

### 4. Particle Life — asymmetric swarms

240 particles in 6 species move on a torus under an asymmetric interaction
matrix with a repulsive core and an affinity-shaped outer shell. Clusters,
orbits, and travelling bands emerge from pairwise forces. Particle motion
slowly weathers mineral dust into bioavailable soil nutrients.

### 5. Boids — flocking pollinators

84 boids follow separation, alignment, and cohesion rules while fleeing nearby
carnivorous organisms. As they fly they carry seeds between plant patches:
boids can pollinate empty nutrient-rich soil into new plant cells and leave a
small guano (waste) contribution.

### 6. Ecosystem — the original cell world

The cell grid hosts the main evolving creatures:

- **Organisms** are connected groups of animal cells with a body plan guided by
  shape genes (branching, spiral, radial, ring), a heritable genome, and a
  recurrent neural brain. Brains learn online from energy changes and growth
  and steer feeding, exploration, social behaviour, and reproduction.
- **Feeding**: herbivores and omnivores eat plant cells and can filter-feed on
  Lenia mist; carnivores and omnivores hunt with short-range attacks where
  aggression, armor, and cooldowns matter. Each species' abilities can forbid
  hunting, grazing, photosynthesis, hibernation, or reproduction.
- **Plant life**: plants grow and spread using soil nutrients under a 90-second
  day/night cycle, respect a carrying-capacity limit, and exchange carbon
  dioxide for oxygen while photosynthesizing.
- **Chemistry**: diffusing nutrient, oxygen, carbon-dioxide, and waste fields.
  Respiration consumes oxygen and emits carbon dioxide and waste; waste recycles
  into nutrients; a finite mineral reserve slowly weathers into soil.
- **Hibernation, growth, and budding**: hungry organisms with dormancy can rest
  at low cost until food is nearby or energy recovers. Large, well-fed
  organisms bud offspring with mutated genomes and fresh brain memory.
- **Lineages**: every organism carries its species name, author, description,
  generation, and inherited constraints. The world tracks living/extinct
  species, population peaks, maximum generations, releases, and extinction
  events.

## How the layers are coupled

| Source | Effect on the shared world |
| --- | --- |
| Lenia | Consumes soil nutrients; converts CO₂ to O₂ in daylight; grazed by herbivores/omnivores |
| Particle Life | Weathers nutrients into the soil where particles gather |
| Boids | Pollinates new plants and adds small amounts of waste/guano |
| Tierra | Replication activity adds a nutrient flux to soil |
| Avida | Task completions and births add a nutrient flux to soil |
| Ecosystem | Organisms graze mist, pollinate via boids, clear mist around newcomers, and consume plants/mist/prey; plants and animals drive the chemistry |

Switching any layer off freezes that layer's own state immediately while the
others keep running. For example, turning off Boids stops pollination; turning
off the Ecosystem leaves the digital, particle, boid, and Lenia layers running
on their own.

## Creature Forge and community library

Press **C** (or click **Creature Forge** in the sidebar) to open the Forge.
Here you author a creature's **design-time DNA**:

- **Identity**: name, species, author, description.
- **Appearance**: live procedural preview, shape (branch / spiral / radial /
  ring), surface pattern (solid / banded / spotted / gradient), hue,
  saturation, arms, twist, body size.
- **Physiology**: max speed, vision radius, metabolism, photosynthesis, armor,
  aggression, social tendency, exploration, dormancy.
- **Inheritance**: mutation rate, starting energy, brain seed, 12 lockable
  trait chips (frozen in all descendants), and per-trait min/max bounds.
- **Hard abilities**: Hunt, Graze, Photosynthesize, Hibernate, Reproduce. An
  ability turned off is enforced in the genome and descendants: e.g. no
  photosynthesis pins the trait to `0.0`, no reproduction prevents budding,
  no hunting/graze removes those food sources and excludes incompatible diets.

The Forge buttons are **Close**, **< Prev**, **Next >**, **Reload lib**,
**Random**, **Copy DNA**, **Save**, **Release x1**, and **Release x3**.
**Copy DNA** builds a compressed `SOUL1:` share code that round-trips the whole
template. **Save** writes a JSON file into `community_creatures/`.

**Author control ends at release.** You decide the starting genome, hard
limits, and abilities; after release the simulation alone runs the creature's
brain, metabolism, ecology, and evolution. Offspring inherit mutated traits
only inside the author's bounds and locks. If a released species dies out, its
extinction is recorded and it never reappears on its own — the only way back is
a manual re-release of the same species from the Forge or library, which keeps
the extinction history.

### JSON format and share codes

Library files live in `community_creatures/` and use the format
`those-souls-creature-v1`:

```json
{
  "format": "those-souls-creature-v1",
  "name": "Ember Grazer",
  "species": "Soulia spiralis",
  "author": "those-souls",
  "description": "A social spiral grazer that follows herd-mates and crops plants and Lenia mist.",
  "diet": "herbivore",
  "shape": "spiral",
  "arms": 3,
  "twist": 0.35,
  "pigment_hue": 0.055,
  "pigment_saturation": 0.92,
  "pigment_pattern": "banded",
  "body_size": 5.2,
  "max_speed": 78.0,
  "vision_radius": 40.0,
  "metabolism": 0.52,
  "photosynthesis": 0.12,
  "armor": 0.18,
  "aggression": 0.08,
  "gregariousness": 0.72,
  "exploration": 0.35,
  "dormancy": 0.55,
  "mutation_rate": 0.025,
  "starting_energy": 245.0,
  "brain_seed": 1101,
  "abilities": {
    "hunt": false,
    "graze": true,
    "photosynthesize": true,
    "hibernate": true,
    "reproduce": true
  },
  "locked_traits": ["diet"],
  "trait_limits": {
    "max_speed": [45.0, 105.0],
    "armor": [0.0, 0.45]
  }
}
```

Unknown keys are ignored, invalid numeric values are clamped to hard limits,
and invalid abilities/locks are cleaned up. Six starter creatures ship with
the project:

| Creature | Species | Diet | Design idea |
| --- | --- | --- | --- |
| **Ember Grazer** | *Soulia spiralis* | herbivore | Social spiral grazer; locked diet; grazes plants and mist |
| **Thorn Stalker** | *Soulia ferox* | carnivore | Armoured pack hunter; cannot photosynthesize or hibernate |
| **Mossback** | *Gaiana fragilis* | herbivore | Slow armoured ring grazer relying on sunlight and dormancy |
| **Glass Drifter** | *Lenia lucidus* | omnivore | Fragile fast mutant that explores widely |
| **Sunmote** | *Lenia solaris* | herbivore | Pure solar autotroph; cannot hunt, graze, or hibernate |
| **Static Wisp** | *Tierria noctis* | carnivore | Fast, erratic, high-mutation hunter with a locked diet |

Programmatic access is available from `creature_creator`:
`CreatureTemplate.to_dict() / from_dict() / to_json() / from_json()`,
`to_share_code() / from_share_code()`, `build_genome()`,
`save_creature()`, `load_library()`, `ensure_example_library()`, and
`World.spawn_creature(template, copies=..., near=...)`.

## Project layout

- `main.py` — Pygame window, event loop, keyboard/mouse routing.
- `simulation.py` — fixed-step simulation, pause/speed/reset, layer toggles.
- `world.py` — six-layer integration, couplings, cell ecosystem, lineages,
  extinctions, and history.
- `lenia.py` — toroidal continuous cellular automaton field.
- `particle_life.py` — asymmetric particle swarm layer.
- `boids.py` — flocking and threat avoidance.
- `digital/tierra.py` — CPU/memory digital replicators.
- `digital/avida.py` — instruction CPUs and Boolean logic tasks.
- `chemistry.py` — diffusing nutrient/oxygen/carbon-dioxide/waste fields.
- `creature.py` — organism state (cells, energy, brain, constraints).
- `evolution/genome.py` — heritable traits, abilities, locks, bounds, mutation.
- `brain/` — perception, recurrent memory, decision mapping, NumPy network.
- `creature_creator/schema.py` — Creature Forge template schema and share codes.
- `creature_creator/library.py` — JSON library helpers and built-in examples.
- `community_creatures/` — editable/community creature JSON files.
- `rendering/renderer.py` — world canvas, overlays, sidebar/Forge routing.
- `rendering/hud.py` — observatory sidebar (layer cards, inspector, lineages,
  chemistry, sparklines).
- `rendering/forge.py` — interactive Creature Forge overlay.
- `rendering/pigments.py` — shared HSV/pattern procedural preview helpers.
- `config.py` — layout, tuning constants, and subsystem parameters.
- `tests/` — unit, integration, and headless UI smoke tests.

## Tests

```bash
python3 -m unittest discover -s tests
```

The suite has 89 tests covering chemistry, core ecosystem rules, all five new
layers, the creator schema/share codes/library, integration/couplings,
determinism, spawning/extinction, and headless Pygame rendering plus Forge
interaction (the UI test selects `SDL_VIDEODRIVER=dummy` automatically when
needed).

## Determinism, performance, and limits

- Fixed seeds reproduce all six layers exactly because every subsystem seed is
  derived from the world seed.
- A default world initializes in roughly 0.15–0.2 s. Early simulation ticks take
  about 20–25 ms on the development machine; cost grows with plant and organism
  populations (a 120-second stability run with 59 organisms and ~3000 plants
  averaged about 40 ms/tick in Python).
- This remains an experimental artificial-life model. Chemistry values are
  relative concentrations, not calibrated physical units. DNA is numeric/neural
  parameters rather than nucleotide sequences. Tierra and Avida are compact
  inspired virtual machines, not ports of the original systems.
- There is no player steering at runtime: authors define design-time DNA and
  limits, and the simulation decides everything afterwards.
