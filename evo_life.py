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

    def update(self, dt: float, env: "Environment", others: List["Creature"]):
        """Update creature state for one time step."""
        if not self.alive:
            return

        self.age += dt
        if self.age >= self.max_age():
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
            self.die(reason="starvation")
            return

        # Try to eat plants
        if diet in ("herbivore", "omnivore"):
            self.try_eat_plants(env)

        # Try to eat prey
        if diet in ("carnivore", "omnivore"):
            self.try_eat_prey(others)

        # Check starvation again after possible gain
        if self.energy <= 0:
            self.die(reason="starvation")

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

    def try_eat_prey(self, others: List["Creature"]):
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

class Simulation:
    def __init__(self, world_width: int, world_height: int):
        self.next_creature_id = 1
        self.next_species_id = 1
        self.creatures: List[Creature] = []
        self.species_colors: Dict[int, Tuple[int, int, int]] = {}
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
        self.env = Environment(self.world_width, self.world_height)

        # Initial plants
        self.env.spawn_random_plants(INITIAL_PLANTS)

        # Initial creatures
        for _ in range(INITIAL_CREATURES):
            genome = Genome.random_genome()
            self.spawn_creature(genome, species_id=self.next_species_id)
        # We consider initial population as one species
        self.next_species_id += 1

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
            c.update(dt, self.env, alive_creatures)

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

def draw_world(screen: pygame.Surface, sim: Simulation, stats_font: pygame.font.Font):
    screen_width, screen_height = screen.get_size()
    world_width, world_height, panel_width = compute_layout(screen_width, screen_height)

    # World background
    screen.fill((0, 0, 0))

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
    for c in sim.creatures:
        if not c.alive:
            continue

        species_color = sim.get_species_color(c.species_id)
        x, y = int(c.x), int(c.y)
        r = int(c.radius())
        diet = c.diet_type()

        # Main shape by diet
        if diet == "herbivore":
            pygame.draw.circle(screen, species_color, (x, y), r)

        elif diet == "omnivore":
            rect = pygame.Rect(x - r, y - r, r * 2, r * 2)
            pygame.draw.rect(screen, species_color, rect)

        else:
            # Carnivore triangle
            speed = math.hypot(c.vx, c.vy)
            if speed > 1e-3:
                dirx = c.vx / speed
                diry = c.vy / speed
            else:
                dirx, diry = 1.0, 0.0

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
        speed = math.hypot(c.vx, c.vy)
        if speed > 1e-3:
            hx = x + int((c.vx / speed) * r)
            hy = y + int((c.vy / speed) * r)
            pygame.draw.line(screen, border_color, (x, y), (hx, hy), 1)

    # =======================
    # RIGHT PANEL
    # =======================
    panel_rect = pygame.Rect(world_width, 0, panel_width, screen_height)
    pygame.draw.rect(screen, (15, 15, 15), panel_rect)

    stats = sim.collect_stats()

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

    # Planta
    plant_rect = pygame.Rect(x, y, 10, 10)
    pygame.draw.rect(screen, (0, 200, 0), plant_rect)
    screen.blit(stats_font.render(
        "Plant: green square (food for herbivores/omnivores)",
        True, (200, 200, 200)),
        (x + 16, y))
    y += 26

    # Herbivore
    pygame.draw.circle(screen, (0, 255, 0), (x + 6, y + 8), 6, 2)
    screen.blit(stats_font.render(
        "Herbivore: circle (eats plants)",
        True, (200, 200, 200)),
        (x + 18, y))
    y += 22

    # Omnivore
    omni_rect = pygame.Rect(x, y, 12, 12)
    pygame.draw.rect(screen, (255, 255, 0), omni_rect, 2)
    screen.blit(stats_font.render(
        "Omnivore: square (plants & creatures)",
        True, (200, 200, 200)),
        (x + 18, y))
    y += 24

    # Carnivore
    tri = [(x + 4, y + 14), (x + 12, y + 2), (x + 20, y + 14)]
    pygame.draw.polygon(screen, (255, 0, 0), tri, 2)
    screen.blit(stats_font.render(
        "Carnivore: triangle (eats creatures)",
        True, (200, 200, 200)),
        (x + 26, y))
    y += 26

    # =======================
    # (3) SPECIES SIZES (VARIABLE)
    # =======================
    y += 10
    screen.blit(stats_font.render("Species sizes:", True, (220, 220, 220)), (x, y))
    y += 18

    for species_id, count in sorted(stats["species_counts"].items()):
        color = sim.get_species_color(species_id)
        surf = stats_font.render(f"S{species_id}: {count}", True, color)
        screen.blit(surf, (x, y))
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
