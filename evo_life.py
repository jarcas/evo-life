#!/usr/bin/env python3
"""
Evo-Life: simple 2D artificial life simulation with evolving agents.

Requirements:
    pip install pygame

Controls:
    ESC / Q   -> Quit
    SPACE     -> Pause / resume
    R         -> Reset simulation

All configuration parameters are grouped near the top of the file.
"""

import math
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict

import pygame

# =======================
# CONFIGURATION CONSTANTS
# =======================

INITIAL_SCREEN_WIDTH = 1200
INITIAL_SCREEN_HEIGHT = 800

MIN_SCREEN_WIDTH = 640
MIN_SCREEN_HEIGHT = 480

PANEL_DEFAULT_WIDTH = 300
PANEL_MIN_WIDTH = 220
MIN_WORLD_WIDTH = 420

FPS = 60

INITIAL_CREATURES = 80
MAX_CREATURES = 1000

INITIAL_PLANTS = 200
MAX_PLANTS = 400
PLANT_RESPAWN_PROB_PER_FRAME = 0.3  # chance each frame to spawn one plant if under MAX_PLANTS

# Energy parameters
BASE_ENERGY_AT_BIRTH = 40.0
ENERGY_FROM_PLANT = 15.0
ENERGY_FROM_PREY = 30.0
MOVE_COST_FACTOR = 0.02
SIZE_COST_FACTOR = 0.05
METABOLISM_COST_FACTOR = 0.5

REPRODUCTION_MIN_ENERGY = 60.0
REPRODUCTION_ENERGY_COST = 25.0
REPRODUCTION_DISTANCE = 40.0
REPRODUCTION_PROB_PER_SECOND = 0.6

# Genetics & mutation
MUTATION_STD = 0.08
MUTATION_PROB = 0.2
SPECIES_DIVERGENCE_THRESHOLD = 1.8  # genetic distance to trigger new species

# Age
BASE_MAX_AGE = 80.0  # seconds baseline
MAX_AGE_VARIATION = 40.0

# Creature limits
MIN_SPEED = 10.0
MAX_SPEED = 130.0

MIN_SIZE = 3.0
MAX_SIZE = 14.0

MIN_SENSE = 30.0
MAX_SENSE = 200.0

MIN_METABOLISM = 0.3
MAX_METABOLISM = 2.5

# Predation visuals
PREDATION_EFFECT_DURATION = 0.45
PREY_FLASH_DURATION = 0.12
RIPPLE_DURATION = 0.28
SIPHON_ORB_COUNT = 10
SIPHON_ORB_TRAVEL = 0.30

# Death visuals (age / starvation)
DEATH_STARVATION_DURATION = 0.55
DEATH_AGE_DURATION = 0.75
DEATH_PARTICLE_COUNT = 12
DEATH_PARTICLE_SPEED = 60.0

# Predator bite "snap"
BITE_PULSE_DURATION = 0.18
BITE_PULSE_SCALE = 0.22


def compute_layout(screen_width: int, screen_height: int) -> Tuple[int, int, int]:
    """
    Compute world/panel sizes from the current window size.

    Returns: (world_width, world_height, panel_width)
    """
    screen_width = max(1, int(screen_width))
    screen_height = max(1, int(screen_height))

    max_panel_width = max(1, screen_width - MIN_WORLD_WIDTH)
    panel_width = min(PANEL_DEFAULT_WIDTH, max_panel_width)
    panel_width = max(PANEL_MIN_WIDTH, panel_width)
    panel_width = min(panel_width, screen_width - 1)

    world_width = max(1, screen_width - panel_width)
    world_height = screen_height
    return world_width, world_height, panel_width

# ===============
# GENOME / AGENTS
# ===============

@dataclass
class Genome:
    """Genome encodes the core traits of a creature."""
    speed: float
    size: float
    sense: float
    metabolism: float
    diet: float       # 0 = pure herbivore, 1 = pure carnivore
    max_age: float

    @staticmethod
    def random_genome() -> "Genome":
        """Create a random but reasonable genome."""
        return Genome(
            speed=random.uniform(40, 80),
            size=random.uniform(5, 9),
            sense=random.uniform(70, 120),
            metabolism=random.uniform(0.7, 1.4),
            diet=random.random(),  # uniform in [0, 1]
            max_age=random.uniform(BASE_MAX_AGE - MAX_AGE_VARIATION,
                                   BASE_MAX_AGE + MAX_AGE_VARIATION),
        )

    @staticmethod
    def clamp_value(x: float, mn: float, mx: float) -> float:
        return max(mn, min(mx, x))

    def child_from(self, other: "Genome") -> "Genome":
        """
        Sexual reproduction: combine this genome with another,
        then apply random mutations.
        """
        def mix(a, b):
            # Simple blend with some noise
            base = (a + b) / 2.0
            if random.random() < MUTATION_PROB:
                base += random.gauss(0.0, MUTATION_STD * (b - a if b != a else 1.0))
            return base

        speed = mix(self.speed, other.speed)
        size = mix(self.size, other.size)
        sense = mix(self.sense, other.sense)
        metabolism = mix(self.metabolism, other.metabolism)
        diet = mix(self.diet, other.diet)
        max_age = mix(self.max_age, other.max_age)

        # Clamp values to allowed ranges
        speed = self.clamp_value(speed, MIN_SPEED, MAX_SPEED)
        size = self.clamp_value(size, MIN_SIZE, MAX_SIZE)
        sense = self.clamp_value(sense, MIN_SENSE, MAX_SENSE)
        metabolism = self.clamp_value(metabolism, MIN_METABOLISM, MAX_METABOLISM)
        diet = self.clamp_value(diet, 0.0, 1.0)
        max_age = max(10.0, max_age)

        return Genome(speed, size, sense, metabolism, diet, max_age)

    def distance(self, other: "Genome") -> float:
        """Euclidean distance in trait space (for simple speciation)."""
        return math.sqrt(
            (self.speed - other.speed) ** 2 +
            (self.size - other.size) ** 2 +
            (self.sense - other.sense) ** 2 +
            (self.metabolism - other.metabolism) ** 2 +
            (self.diet - other.diet) ** 2 +
            (self.max_age - other.max_age) ** 2 * 0.001  # age scaled down
        )


@dataclass
class Creature:
    """Autonomous agent with a genome and internal state."""
    x: float
    y: float
    vx: float
    vy: float
    energy: float
    age: float
    genome: Genome
    species_id: int
    id: int
    alive: bool = True
    bite_pulse: float = 0.0
    predation_flash: float = 0.0

    def position(self) -> Tuple[float, float]:
        return self.x, self.y

    def diet_type(self) -> str:
        """Return a simple diet label."""
        if self.genome.diet < 0.33:
            return "herbivore"
        elif self.genome.diet > 0.66:
            return "carnivore"
        else:
            return "omnivore"

    def radius(self) -> float:
        return self.genome.size

    def sense_radius(self) -> float:
        return self.genome.sense

    def max_age(self) -> float:
        return self.genome.max_age

    def metabolic_cost_per_second(self) -> float:
        # Base cost plus movement- and size-related costs
        move_mag = math.sqrt(self.vx ** 2 + self.vy ** 2)
        return (METABOLISM_COST_FACTOR * self.genome.metabolism +
                MOVE_COST_FACTOR * move_mag +
                SIZE_COST_FACTOR * self.genome.size)

    def update(
        self,
        dt: float,
        env: "Environment",
        others: List["Creature"],
        record_predation: Optional[Callable[["Creature", "Creature"], None]] = None,
        record_death: Optional[Callable[["Creature", str], None]] = None,
    ):
        """Update creature state for one time step."""
        if not self.alive:
            return

        self.age += dt
        self.bite_pulse = max(0.0, self.bite_pulse - dt)
        self.predation_flash = max(0.0, self.predation_flash - dt)
        if self.age >= self.max_age():
            if record_death is not None:
                record_death(self, "age")
            self.die(reason="age")
            return

        # Decide target: food or prey depending on diet
        diet = self.diet_type()
        target_x, target_y = None, None

        if diet in ("herbivore", "omnivore"):
            # Search nearest plant within sense radius
            closest_plant = None
            closest_dist2 = self.sense_radius() ** 2
            for i, (fx, fy) in enumerate(env.plants):
                dx = fx - self.x
                dy = fy - self.y
                d2 = dx * dx + dy * dy
                if d2 < closest_dist2:
                    closest_dist2 = d2
                    closest_plant = (fx, fy)
            if closest_plant is not None:
                target_x, target_y = closest_plant

        if diet in ("carnivore", "omnivore") and target_x is None:
            # Search nearest prey (smaller and not self)
            closest_pre = None
            closest_dist2 = self.sense_radius() ** 2
            for c in others:
                if not c.alive or c.id == self.id:
                    continue
                # Simple rule: can only hunt significantly smaller creatures
                if c.genome.size >= self.genome.size * 0.9:
                    continue
                dx = c.x - self.x
                dy = c.y - self.y
                d2 = dx * dx + dy * dy
                if d2 < closest_dist2:
                    closest_dist2 = d2
                    closest_pre = c
            if closest_pre is not None:
                target_x, target_y = closest_pre.x, closest_pre.y

        # If no target found, wander randomly
        if target_x is None:
            # Add some random jitter to direction
            angle = random.uniform(0, 2 * math.pi)
            self.vx += math.cos(angle) * 30.0 * dt
            self.vy += math.sin(angle) * 30.0 * dt
        else:
            # Move towards target
            dx = target_x - self.x
            dy = target_y - self.y
            dist = math.hypot(dx, dy)
            if dist > 1e-5:
                desired_vx = dx / dist * self.genome.speed
                desired_vy = dy / dist * self.genome.speed
                blend = 0.5
                self.vx = (1 - blend) * self.vx + blend * desired_vx
                self.vy = (1 - blend) * self.vy + blend * desired_vy

        # Clamp speed to genome.speed
        speed = math.hypot(self.vx, self.vy)
        max_speed = self.genome.speed
        if speed > max_speed:
            scale = max_speed / (speed + 1e-6)
            self.vx *= scale
            self.vy *= scale

        # Integrate position
        self.x += self.vx * dt
        self.y += self.vy * dt

        # Bounce on world borders
        if self.x < self.radius():
            self.x = self.radius()
            self.vx = abs(self.vx)
        elif self.x > env.width - self.radius():
            self.x = env.width - self.radius()
            self.vx = -abs(self.vx)
        if self.y < self.radius():
            self.y = self.radius()
            self.vy = abs(self.vy)
        elif self.y > env.height - self.radius():
            self.y = env.height - self.radius()
            self.vy = -abs(self.vy)

        # Energy costs
        self.energy -= self.metabolic_cost_per_second() * dt

        if self.energy <= 0:
            if record_death is not None:
                record_death(self, "starvation")
            self.die(reason="starvation")
            return

        # Try to eat plants
        if diet in ("herbivore", "omnivore"):
            self.try_eat_plants(env)

        # Try to eat prey
        if diet in ("carnivore", "omnivore"):
            self.try_eat_prey(others, record_predation=record_predation)

        # Check starvation again after possible gain
        if self.energy <= 0:
            if record_death is not None:
                record_death(self, "starvation")
            self.die(reason="starvation")
            return

    def die(self, reason: str = ""):
        self.alive = False
        self.vx = 0.0
        self.vy = 0.0
        # You could log the reason if needed.

    def try_eat_plants(self, env: "Environment"):
        """Consume plants within radius."""
        r2 = self.radius() ** 2
        new_plants = []
        for (px, py) in env.plants:
            dx = px - self.x
            dy = py - self.y
            if dx * dx + dy * dy <= r2:
                # Eat it
                self.energy += ENERGY_FROM_PLANT
            else:
                new_plants.append((px, py))
        env.plants = new_plants

    def try_eat_prey(
        self,
        others: List["Creature"],
        record_predation: Optional[Callable[["Creature", "Creature"], None]] = None,
    ):
        """Consume smaller creatures within radius."""
        r2 = self.radius() ** 2
        for c in others:
            if not c.alive or c.id == self.id:
                continue
            if c.genome.size >= self.genome.size * 0.9:
                continue
            dx = c.x - self.x
            dy = c.y - self.y
            if dx * dx + dy * dy <= r2:
                if record_predation is not None:
                    record_predation(self, c)
                c.die(reason="predation")
                self.energy += ENERGY_FROM_PREY

    def can_reproduce(self) -> bool:
        return self.alive and self.energy >= REPRODUCTION_MIN_ENERGY


# ================
# ENVIRONMENT
# ================

@dataclass
class Environment:
    width: int
    height: int
    plants: List[Tuple[float, float]] = field(default_factory=list)

    def spawn_random_plants(self, n: int):
        """Spawn n plants at random locations."""
        for _ in range(n):
            x = random.uniform(0, self.width)
            y = random.uniform(0, self.height)
            self.plants.append((x, y))

    def step(self):
        """Environment dynamics each frame: plant respawn."""
        if len(self.plants) < MAX_PLANTS:
            if random.random() < PLANT_RESPAWN_PROB_PER_FRAME:
                self.spawn_random_plants(1)


# ================
# SIMULATION LOGIC
# ================

@dataclass
class PredationEffect:
    predator_id: int
    prey_species_id: int
    prey_pos: Tuple[float, float]
    predator_pos_fallback: Tuple[float, float]
    elapsed: float = 0.0
    duration: float = PREDATION_EFFECT_DURATION
    orb_specs: List[Tuple[float, float, float]] = field(default_factory=list)  # (delay, jitter, size)

    def advance(self, dt: float) -> None:
        self.elapsed += dt

    def alive(self) -> bool:
        return self.elapsed < self.duration


@dataclass
class DeathEffect:
    pos: Tuple[float, float]
    species_id: int
    shape: str  # herbivore / omnivore / carnivore
    radius: float
    dir: Tuple[float, float]
    reason: str  # age / starvation
    elapsed: float = 0.0
    duration: float = 0.0
    particle_specs: List[Tuple[float, float, float]] = field(default_factory=list)  # (angle, speed, size)

    def advance(self, dt: float) -> None:
        self.elapsed += dt

    def alive(self) -> bool:
        return self.elapsed < self.duration


class Simulation:
    def __init__(self, world_width: int, world_height: int):
        self.next_creature_id = 1
        self.next_species_id = 1
        self.creatures: List[Creature] = []
        self.species_colors: Dict[int, Tuple[int, int, int]] = {}
        self.effects: List[PredationEffect] = []
        self.death_effects: List[DeathEffect] = []
        self.world_width = max(1, int(world_width))
        self.world_height = max(1, int(world_height))
        self.env = Environment(self.world_width, self.world_height)

    def set_world_size(self, world_width: int, world_height: int):
        self.world_width = max(1, int(world_width))
        self.world_height = max(1, int(world_height))
        self.env.width = self.world_width
        self.env.height = self.world_height

        self.env.plants = [
            (
                max(0.0, min(self.world_width, px)),
                max(0.0, min(self.world_height, py)),
            )
            for (px, py) in self.env.plants
        ]

        for c in self.creatures:
            if not c.alive:
                continue
            r = c.radius()
            c.x = max(r, min(self.world_width - r, c.x))
            c.y = max(r, min(self.world_height - r, c.y))

    def reset(self):
        self.next_creature_id = 1
        self.next_species_id = 1
        self.creatures.clear()
        self.species_colors.clear()
        self.effects.clear()
        self.death_effects.clear()
        self.env = Environment(self.world_width, self.world_height)

        # Initial plants
        self.env.spawn_random_plants(INITIAL_PLANTS)

        # Initial creatures
        for _ in range(INITIAL_CREATURES):
            genome = Genome.random_genome()
            self.spawn_creature(genome, species_id=self.next_species_id)
        # We consider initial population as one species
        self.next_species_id += 1

    def record_predation(self, predator: Creature, prey: Creature) -> None:
        predator.bite_pulse = BITE_PULSE_DURATION
        predator.predation_flash = PREY_FLASH_DURATION
        orb_specs = [
            (
                random.uniform(0.0, 0.12),
                random.uniform(-1.0, 1.0),
                random.uniform(0.7, 1.3),
            )
            for _ in range(SIPHON_ORB_COUNT)
        ]
        self.effects.append(
            PredationEffect(
                predator_id=predator.id,
                prey_species_id=prey.species_id,
                prey_pos=(prey.x, prey.y),
                predator_pos_fallback=(predator.x, predator.y),
                orb_specs=orb_specs,
            )
        )

    def record_death(self, creature: Creature, reason: str) -> None:
        if reason not in ("age", "starvation"):
            return

        speed = math.hypot(creature.vx, creature.vy)
        if speed > 1e-3:
            dirx = creature.vx / speed
            diry = creature.vy / speed
        else:
            dirx, diry = 1.0, 0.0

        duration = DEATH_AGE_DURATION if reason == "age" else DEATH_STARVATION_DURATION
        particle_specs = [
            (
                random.uniform(0.0, 2.0 * math.pi),
                random.uniform(DEATH_PARTICLE_SPEED * 0.6, DEATH_PARTICLE_SPEED * 1.2),
                random.uniform(0.8, 1.5),
            )
            for _ in range(DEATH_PARTICLE_COUNT)
        ]

        self.death_effects.append(
            DeathEffect(
                pos=(creature.x, creature.y),
                species_id=creature.species_id,
                shape=creature.diet_type(),
                radius=creature.radius(),
                dir=(dirx, diry),
                reason=reason,
                duration=duration,
                particle_specs=particle_specs,
            )
        )

    def spawn_creature(self, genome: Genome, species_id: int, pos: Optional[Tuple[float, float]] = None):
        if len(self.creatures) >= MAX_CREATURES:
            return
        if pos is None:
            x = random.uniform(0, self.world_width)
            y = random.uniform(0, self.world_height)
        else:
            x, y = pos
        angle = random.uniform(0, 2 * math.pi)
        speed = genome.speed * 0.5
        vx = math.cos(angle) * speed
        vy = math.sin(angle) * speed
        c = Creature(
            x=x,
            y=y,
            vx=vx,
            vy=vy,
            energy=BASE_ENERGY_AT_BIRTH,
            age=0.0,
            genome=genome,
            species_id=species_id,
            id=self.next_creature_id,
        )
        self.next_creature_id += 1
        self.creatures.append(c)

    def get_species_color(self, species_id: int) -> Tuple[int, int, int]:
        """Deterministic color per species."""
        if species_id in self.species_colors:
            return self.species_colors[species_id]
        # Simple HSV-like mapping
        h = (species_id * 47) % 360
        s = 0.8
        v = 0.9
        color = hsv_to_rgb(h, s, v)
        self.species_colors[species_id] = color
        return color

    def step(self, dt: float):
        """Main simulation step."""
        # Update environment
        self.env.step()

        # Update all creatures
        alive_creatures = [c for c in self.creatures if c.alive]
        for c in alive_creatures:
            c.update(
                dt,
                self.env,
                alive_creatures,
                record_predation=self.record_predation,
                record_death=self.record_death,
            )

        # Reproduction
        children: List[Tuple[Genome, int, Tuple[float, float], Genome]] = []

        alive_creatures = [c for c in self.creatures if c.alive]
        for i, c in enumerate(alive_creatures):
            if not c.can_reproduce():
                continue
            # Apply probability per second scaled by dt
            if random.random() > REPRODUCTION_PROB_PER_SECOND * dt:
                continue

            # Find mate (same species, close enough, also able to reproduce)
            mate = None
            for j in range(len(alive_creatures)):
                if i == j:
                    continue
                m = alive_creatures[j]
                if not m.can_reproduce():
                    continue
                if m.species_id != c.species_id:
                    continue
                dx = m.x - c.x
                dy = m.y - c.y
                if dx * dx + dy * dy <= REPRODUCTION_DISTANCE ** 2:
                    mate = m
                    break
            if mate is None:
                continue

            # Create child genome
            child_genome = c.genome.child_from(mate.genome)
            # Speciation: if the child genome is far enough from parent genome, new species
            dist = child_genome.distance(c.genome)
            if dist > SPECIES_DIVERGENCE_THRESHOLD:
                child_species = self.next_species_id
                self.next_species_id += 1
            else:
                child_species = c.species_id

            child_pos = ((c.x + mate.x) / 2.0, (c.y + mate.y) / 2.0)
            children.append((child_genome, child_species, child_pos, c.genome))

            # Energy cost for parents
            c.energy -= REPRODUCTION_ENERGY_COST
            mate.energy -= REPRODUCTION_ENERGY_COST
            if c.energy <= 0:
                c.die(reason="post-reproduction")
            if mate.energy <= 0:
                mate.die(reason="post-reproduction")

        # Spawn children
        for genome, species_id, pos, _ in children:
            self.spawn_creature(genome, species_id, pos=pos)

        # Remove dead creatures from the main list periodically
        self.creatures = [c for c in self.creatures if c.alive]

        # Update / expire transient effects
        for e in self.effects:
            e.advance(dt)
        self.effects = [e for e in self.effects if e.alive()]

        for e in self.death_effects:
            e.advance(dt)
        self.death_effects = [e for e in self.death_effects if e.alive()]

    def collect_stats(self) -> dict:
        """Collect simple metrics for display."""
        n = len(self.creatures)
        species_ids = {c.species_id for c in self.creatures}
        num_species = len(species_ids)
        avg_speed = sum(c.genome.speed for c in self.creatures) / n if n > 0 else 0.0
        avg_size = sum(c.genome.size for c in self.creatures) / n if n > 0 else 0.0
        avg_sense = sum(c.genome.sense for c in self.creatures) / n if n > 0 else 0.0
        avg_diet = sum(c.genome.diet for c in self.creatures) / n if n > 0 else 0.0

        # Simple histogram by species
        species_counts: Dict[int, int] = {}
        for c in self.creatures:
            species_counts[c.species_id] = species_counts.get(c.species_id, 0) + 1

        return {
            "num_creatures": n,
            "num_species": num_species,
            "num_plants": len(self.env.plants),
            "avg_speed": avg_speed,
            "avg_size": avg_size,
            "avg_sense": avg_sense,
            "avg_diet": avg_diet,
            "species_counts": species_counts,
        }


# ================
# COLOR UTILITIES
# ================

def hsv_to_rgb(h: float, s: float, v: float) -> Tuple[int, int, int]:
    """Convert HSV (in degrees, [0,1],[0,1]) to RGB (0-255)."""
    h = h % 360.0
    c = v * s
    x = c * (1 - abs((h / 60.0) % 2 - 1))
    m = v - c
    if h < 60:
        r, g, b = c, x, 0
    elif h < 120:
        r, g, b = x, c, 0
    elif h < 180:
        r, g, b = 0, c, x
    elif h < 240:
        r, g, b = 0, x, c
    elif h < 300:
        r, g, b = x, 0, c
    else:
        r, g, b = c, 0, x
    return (int((r + m) * 255),
            int((g + m) * 255),
            int((b + m) * 255))


# ================
# RENDERING
# ================

def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _smoothstep(t: float) -> float:
    t = _clamp01(t)
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def draw_predation_effects(
    effects_layer: pygame.Surface,
    sim: Simulation,
    creature_by_id: Dict[int, Creature],
):
    for e in sim.effects:
        start_x, start_y = e.prey_pos
        predator = creature_by_id.get(e.predator_id)
        if predator is not None and predator.alive:
            end_x, end_y = predator.x, predator.y
        else:
            end_x, end_y = e.predator_pos_fallback

        dx = end_x - start_x
        dy = end_y - start_y
        dist = math.hypot(dx, dy)
        if dist > 1e-6:
            uy = dy / dist
            ux = dx / dist
        else:
            ux, uy = 1.0, 0.0
        px, py = -uy, ux

        prey_color = sim.get_species_color(e.prey_species_id)

        # Predator flash (to make it obvious who did it)
        if predator is not None and predator.alive and predator.predation_flash > 0.0:
            t = _clamp01(predator.predation_flash / PREY_FLASH_DURATION)
            alpha = int(220 * t)
            px_x, px_y = int(predator.x), int(predator.y)
            r = max(1, int(predator.radius() * 1.2))
            diet = predator.diet_type()

            if diet == "omnivore":
                rect = pygame.Rect(px_x - r, px_y - r, r * 2, r * 2)
                pygame.draw.rect(effects_layer, (255, 255, 255, alpha), rect, 3)
            else:
                speed = math.hypot(predator.vx, predator.vy)
                if speed > 1e-3:
                    dirx = predator.vx / speed
                    diry = predator.vy / speed
                else:
                    dirx, diry = 1.0, 0.0
                p1 = (px_x + int(dirx * r), px_y + int(diry * r))
                perp_x, perp_y = -diry, dirx
                p2 = (px_x + int(-dirx * r + perp_x * r * 0.7), px_y + int(-diry * r + perp_y * r * 0.7))
                p3 = (px_x + int(-dirx * r - perp_x * r * 0.7), px_y + int(-diry * r - perp_y * r * 0.7))
                pygame.draw.polygon(effects_layer, (255, 255, 255, alpha), [p1, p2, p3], 3)

        # Prey flash (quick, high-contrast)
        if e.elapsed < PREY_FLASH_DURATION:
            phase = int(e.elapsed * 45) % 2
            flash = (255, 255, 255, 220) if phase == 0 else (255, 80, 80, 220)
            flash_r = int(7 + 10 * _clamp01(e.elapsed / PREY_FLASH_DURATION))
            pygame.draw.circle(effects_layer, flash, (int(start_x), int(start_y)), flash_r, 2)

        # Ripple (subtle)
        if e.elapsed < RIPPLE_DURATION:
            t = _smoothstep(e.elapsed / RIPPLE_DURATION)
            alpha = int(140 * (1.0 - t))
            ripple_r = int(_lerp(6.0, 26.0, t))
            pygame.draw.circle(effects_layer, (240, 240, 240, alpha), (int(start_x), int(start_y)), ripple_r, 1)

        # Energy siphon orbs
        for delay, jitter, size_scale in e.orb_specs:
            u = (e.elapsed - delay) / SIPHON_ORB_TRAVEL
            if u <= 0.0:
                continue
            u = _smoothstep(u)
            if u >= 1.0:
                continue

            wobble = jitter * (1.0 - u) * 7.0
            ox = start_x + dx * u + px * wobble
            oy = start_y + dy * u + py * wobble

            alpha = int(210 * (1.0 - u))
            r = max(2, int(3.0 * size_scale))
            pygame.draw.circle(
                effects_layer,
                (prey_color[0], prey_color[1], prey_color[2], alpha),
                (int(ox), int(oy)),
                r,
            )


def draw_death_effects(effects_layer: pygame.Surface, sim: Simulation):
    for e in sim.death_effects:
        x, y = e.pos
        t = _clamp01(e.elapsed / max(1e-6, e.duration))
        st = _smoothstep(t)

        base_color = sim.get_species_color(e.species_id)

        if e.reason == "starvation":
            # Grey-ish poof + particles
            alpha_ring = int(160 * (1.0 - st))
            ring_r = int(_lerp(max(4.0, e.radius * 0.6), e.radius * 2.4, st))
            pygame.draw.circle(effects_layer, (200, 200, 200, alpha_ring), (int(x), int(y)), ring_r, 1)

            for angle, speed, size_scale in e.particle_specs:
                px = x + math.cos(angle) * speed * (e.elapsed * (1.0 - 0.15 * st))
                py = y + math.sin(angle) * speed * (e.elapsed * (1.0 - 0.15 * st))
                alpha = int(190 * (1.0 - st))
                r = max(1, int(2.5 * size_scale))
                pygame.draw.circle(effects_layer, (190, 190, 190, alpha), (int(px), int(py)), r)

            # Faint shrinking silhouette
            shrink = 1.0 - 0.55 * st
            rr = max(1, int(e.radius * shrink))
            sil_alpha = int(90 * (1.0 - st))
            if e.shape == "herbivore":
                pygame.draw.circle(effects_layer, (120, 120, 120, sil_alpha), (int(x), int(y)), rr, 2)
            elif e.shape == "omnivore":
                pygame.draw.rect(
                    effects_layer,
                    (120, 120, 120, sil_alpha),
                    pygame.Rect(int(x - rr), int(y - rr), rr * 2, rr * 2),
                    2,
                )
            else:
                dirx, diry = e.dir
                p1 = (int(x + dirx * rr), int(y + diry * rr))
                perp_x, perp_y = -diry, dirx
                p2 = (int(x + (-dirx * rr + perp_x * rr * 0.7)), int(y + (-diry * rr + perp_y * rr * 0.7)))
                p3 = (int(x + (-dirx * rr - perp_x * rr * 0.7)), int(y + (-diry * rr - perp_y * rr * 0.7)))
                pygame.draw.polygon(effects_layer, (120, 120, 120, sil_alpha), [p1, p2, p3], 2)

        else:
            # Age: soft halo + gentle fade
            halo_alpha = int(170 * (1.0 - st))
            halo_r = int(_lerp(max(6.0, e.radius * 0.7), e.radius * 2.8, st))
            pygame.draw.circle(effects_layer, (210, 230, 255, halo_alpha), (int(x), int(y)), halo_r, 2)

            # Subtle particles (less violent than starvation)
            for angle, speed, size_scale in e.particle_specs[: max(6, DEATH_PARTICLE_COUNT // 2)]:
                px = x + math.cos(angle) * (0.55 * speed) * e.elapsed
                py = y + math.sin(angle) * (0.55 * speed) * e.elapsed
                alpha = int(120 * (1.0 - st))
                r = max(1, int(2.2 * size_scale))
                pygame.draw.circle(effects_layer, (220, 235, 255, alpha), (int(px), int(py)), r, 1)

            # Faint shrinking silhouette in species color
            shrink = 1.0 - 0.65 * st
            rr = max(1, int(e.radius * shrink))
            sil_alpha = int(110 * (1.0 - st))
            c = (base_color[0], base_color[1], base_color[2], sil_alpha)
            if e.shape == "herbivore":
                pygame.draw.circle(effects_layer, c, (int(x), int(y)), rr, 2)
            elif e.shape == "omnivore":
                pygame.draw.rect(effects_layer, c, pygame.Rect(int(x - rr), int(y - rr), rr * 2, rr * 2), 2)
            else:
                dirx, diry = e.dir
                p1 = (int(x + dirx * rr), int(y + diry * rr))
                perp_x, perp_y = -diry, dirx
                p2 = (int(x + (-dirx * rr + perp_x * rr * 0.7)), int(y + (-diry * rr + perp_y * rr * 0.7)))
                p3 = (int(x + (-dirx * rr - perp_x * rr * 0.7)), int(y + (-diry * rr - perp_y * rr * 0.7)))
                pygame.draw.polygon(effects_layer, c, [p1, p2, p3], 2)


def draw_world(screen: pygame.Surface, sim: Simulation, stats_font: pygame.font.Font):
    screen_width, screen_height = screen.get_size()
    world_width, world_height, panel_width = compute_layout(screen_width, screen_height)

    # World background
    screen.fill((0, 0, 0))
    effects_layer = pygame.Surface((world_width, world_height), pygame.SRCALPHA)

    # =======================
    # 1) DRAW PLANTS (SQUARES)
    # =======================
    for (px, py) in sim.env.plants:
        size = 4
        rect = pygame.Rect(int(px - size / 2), int(py - size / 2), size, size)
        pygame.draw.rect(screen, (0, 200, 0), rect)

    # =======================
    # 2) DRAW CREATURES (DIFFERENT SHAPES)
    # =======================
    creature_by_id = {c.id: c for c in sim.creatures if c.alive}
    for c in sim.creatures:
        if not c.alive:
            continue

        species_color = sim.get_species_color(c.species_id)
        x, y = int(c.x), int(c.y)
        base_r = int(c.radius())
        diet = c.diet_type()

        speed = math.hypot(c.vx, c.vy)
        if speed > 1e-3:
            dirx = c.vx / speed
            diry = c.vy / speed
        else:
            dirx, diry = 1.0, 0.0

        pulse = 0.0
        if c.bite_pulse > 0.0:
            pulse = BITE_PULSE_SCALE * (c.bite_pulse / BITE_PULSE_DURATION)
        r = max(1, int(base_r * (1.0 + pulse)))

        # Main shape by diet
        if diet == "herbivore":
            pygame.draw.circle(screen, species_color, (x, y), r)

        elif diet == "omnivore":
            rect = pygame.Rect(x - r, y - r, r * 2, r * 2)
            pygame.draw.rect(screen, species_color, rect)

        else:
            # Carnivore triangle
            p1 = (x + int(dirx * r), y + int(diry * r))
            perp_x, perp_y = -diry, dirx
            p2 = (x + int(-dirx * r + perp_x * r * 0.7),
                  y + int(-diry * r + perp_y * r * 0.7))
            p3 = (x + int(-dirx * r - perp_x * r * 0.7),
                  y + int(-diry * r - perp_y * r * 0.7))
            pygame.draw.polygon(screen, species_color, [p1, p2, p3])

        # Border by diet
        if diet == "herbivore":
            border_color = (0, 255, 0)
            pygame.draw.circle(screen, border_color, (x, y), r, 2)

        elif diet == "omnivore":
            border_color = (255, 255, 0)
            rect = pygame.Rect(x - r, y - r, r * 2, r * 2)
            pygame.draw.rect(screen, border_color, rect, 2)

        else:
            border_color = (255, 0, 0)
            pygame.draw.polygon(screen, border_color, [p1, p2, p3], 2)

        # Heading line
        if speed > 1e-3:
            hx = x + int(dirx * r)
            hy = y + int(diry * r)
            pygame.draw.line(screen, border_color, (x, y), (hx, hy), 1)

    draw_predation_effects(effects_layer, sim, creature_by_id)
    draw_death_effects(effects_layer, sim)
    screen.blit(effects_layer, (0, 0))

    # =======================
    # RIGHT PANEL
    # =======================
    panel_rect = pygame.Rect(world_width, 0, panel_width, screen_height)
    pygame.draw.rect(screen, (15, 15, 15), panel_rect)

    stats = sim.collect_stats()
    panel_right = world_width + panel_width

    def blit_wrapped(text: str, x0: int, y0: int, max_width: int, color=(200, 200, 200)) -> int:
        words = text.split()
        if not words:
            return y0

        line = ""
        y_cursor = y0
        line_height = stats_font.get_height()

        for word in words:
            trial = word if not line else f"{line} {word}"
            if stats_font.size(trial)[0] <= max_width:
                line = trial
                continue

            surf = stats_font.render(line, True, color)
            screen.blit(surf, (x0, y_cursor))
            y_cursor += line_height + 2
            line = word

        if line:
            surf = stats_font.render(line, True, color)
            screen.blit(surf, (x0, y_cursor))
            y_cursor += line_height + 2

        return y_cursor

    # =======================
    # (1) MAIN STATS
    # =======================
    x = world_width + 10
    y = 10

    lines = [
        f"Creatures: {stats['num_creatures']}",
        f"Species:   {stats['num_species']}",
        f"Plants:    {stats['num_plants']}",
        "",
        f"Avg speed: {stats['avg_speed']:.1f}",
        f"Avg size:  {stats['avg_size']:.1f}",
        f"Avg sense: {stats['avg_sense']:.1f}",
        f"Avg diet (0=H,1=C): {stats['avg_diet']:.2f}",
    ]

    for line in lines:
        surf = stats_font.render(line, True, (220, 220, 220))
        screen.blit(surf, (x, y))
        y += surf.get_height() + 2

    # =======================
    # (2) WORLD ELEMENTS (FIXED POSITION)
    # =======================
    y += 10
    screen.blit(stats_font.render("World elements:", True, (220, 220, 220)), (x, y))
    y += 18

    icon_box = 12
    icon_pad_y = 2
    text_x = x + icon_box + 8
    text_max_w = max(10, panel_right - 10 - text_x)

    # Plant
    y0 = y
    pygame.draw.rect(screen, (0, 200, 0), pygame.Rect(x, y + icon_pad_y, icon_box, icon_box))
    y_text_end = blit_wrapped("Plant: green square (food for herbivores/omnivores)", text_x, y, text_max_w)
    y = y0 + max(icon_box + icon_pad_y, y_text_end - y0) + 6

    # Herbivore
    y0 = y
    pygame.draw.circle(
        screen,
        (0, 255, 0),
        (x + icon_box // 2, y + icon_pad_y + icon_box // 2),
        icon_box // 2 - 1,
        2,
    )
    y_text_end = blit_wrapped("Herbivore: circle (eats plants)", text_x, y, text_max_w)
    y = y0 + max(icon_box + icon_pad_y, y_text_end - y0) + 6

    # Omnivore
    y0 = y
    pygame.draw.rect(screen, (255, 255, 0), pygame.Rect(x, y + icon_pad_y, icon_box, icon_box), 2)
    y_text_end = blit_wrapped("Omnivore: square (plants & creatures)", text_x, y, text_max_w)
    y = y0 + max(icon_box + icon_pad_y, y_text_end - y0) + 6

    # Carnivore
    y0 = y
    tri = [
        (x + icon_box // 2, y + icon_pad_y),
        (x + 1, y + icon_pad_y + icon_box - 1),
        (x + icon_box - 1, y + icon_pad_y + icon_box - 1),
    ]
    pygame.draw.polygon(screen, (255, 0, 0), tri, 2)
    y_text_end = blit_wrapped("Carnivore: triangle (eats creatures)", text_x, y, text_max_w)
    y = y0 + max(icon_box + icon_pad_y, y_text_end - y0) + 6

    # =======================
    # (3) CONTROLS (FIXED POSITION)
    # =======================
    y += 6
    screen.blit(stats_font.render("Controls:", True, (220, 220, 220)), (x, y))
    y += 18
    y = blit_wrapped("ESC/Q: quit; SPACE: pause/resume; R: reset; F11: fullscreen", x, y, panel_right - 10 - x)

    # =======================
    # (4) SPECIES SIZES (VARIABLE)
    # =======================
    y += 10
    screen.blit(stats_font.render("Species sizes:", True, (220, 220, 220)), (x, y))
    y += 18

    for species_id, count in sorted(stats["species_counts"].items()):
        color = sim.get_species_color(species_id)

        diets = [c.genome.diet for c in sim.creatures if c.alive and c.species_id == species_id]
        avg_diet = (sum(diets) / len(diets)) if diets else 0.0
        if avg_diet < 0.33:
            species_shape = "herbivore"
        elif avg_diet > 0.66:
            species_shape = "carnivore"
        else:
            species_shape = "omnivore"

        icon_size = 12
        icon_x = x
        icon_y = y + 1
        if species_shape == "herbivore":
            pygame.draw.circle(
                screen,
                color,
                (icon_x + icon_size // 2, icon_y + icon_size // 2),
                icon_size // 2 - 1,
                0,
            )
        elif species_shape == "omnivore":
            pygame.draw.rect(screen, color, pygame.Rect(icon_x, icon_y, icon_size, icon_size), 0)
        else:
            tri = [
                (icon_x + icon_size // 2, icon_y),
                (icon_x + 1, icon_y + icon_size - 1),
                (icon_x + icon_size - 1, icon_y + icon_size - 1),
            ]
            pygame.draw.polygon(screen, color, tri, 0)

        surf = stats_font.render(f"S{species_id}: {count}", True, color)
        screen.blit(surf, (x + icon_size + 8, y))
        y += surf.get_height() + 2


# ================
# MAIN LOOP
# ================

def main():
    pygame.init()
    pygame.display.set_caption("Evo-Life — Artificial Life Simulation")
    windowed_size = (INITIAL_SCREEN_WIDTH, INITIAL_SCREEN_HEIGHT)
    fullscreen = True
    screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
    clock = pygame.time.Clock()
    stats_font = pygame.font.SysFont("consolas", 14)

    screen_width, screen_height = screen.get_size()
    world_width, world_height, _panel_width = compute_layout(screen_width, screen_height)
    sim = Simulation(world_width, world_height)
    sim.reset()

    running = True
    paused = False
    last_world_size = (world_width, world_height)

    while running:
        dt = clock.tick(FPS) / 1000.0  # seconds

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.VIDEORESIZE and not fullscreen:
                new_w = max(MIN_SCREEN_WIDTH, event.w)
                new_h = max(MIN_SCREEN_HEIGHT, event.h)
                windowed_size = (new_w, new_h)
                screen = pygame.display.set_mode((new_w, new_h), pygame.RESIZABLE)
            elif event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                elif event.key == pygame.K_F11:
                    fullscreen = not fullscreen
                    if fullscreen:
                        screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
                    else:
                        screen = pygame.display.set_mode(windowed_size, pygame.RESIZABLE)
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    sim.reset()

        screen_width, screen_height = screen.get_size()
        world_width, world_height, _panel_width = compute_layout(screen_width, screen_height)
        if (world_width, world_height) != last_world_size:
            sim.set_world_size(world_width, world_height)
            last_world_size = (world_width, world_height)

        if not paused:
            sim.step(dt)

        draw_world(screen, sim, stats_font)
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
