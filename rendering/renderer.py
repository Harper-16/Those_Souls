"""World renderer plus observatory sidebar and Creature Forge overlay."""

from __future__ import annotations

import math

import numpy as np
import pygame

from config import (
    CELL_PIXEL_SIZE,
    PLANT_CELL_ENERGY,
    WORLD_PIXEL_HEIGHT,
    WORLD_PIXEL_WIDTH,
)
from rendering.forge import CreatureForge
from rendering.hud import HUD
from rendering.pigments import hsv_rgb
from world import EMPTY, PLANT

BACKGROUND = (5, 8, 14)
CANVAS_RECT = pygame.Rect(0, 0, WORLD_PIXEL_WIDTH, WORLD_PIXEL_HEIGHT)

_PATTERN_CODES = {
    "solid": 0,
    "banded": 1,
    "spotted": 2,
    "gradient": 3,
}


class Renderer:
    def __init__(self, surface: pygame.Surface) -> None:
        self.surface = surface
        self.hud = HUD()
        self.forge = CreatureForge()
        self.show_vision = False
        self._lenia_mid: pygame.Surface | None = None
        self._lenia_scaled: pygame.Surface | None = None
        self._grid_mid: pygame.Surface | None = None
        self._grid_scaled: pygame.Surface | None = None
        self._particle_sprites: list[pygame.Surface] | None = None
        self._particle_sprite_count = -1
        self._toast_message = ""
        self._toast_surface: pygame.Surface | None = None

    # ------------------------------------------------------------------ frame
    def draw(self, simulation) -> None:
        self.surface.fill(BACKGROUND, CANVAS_RECT)
        world = simulation.world
        previous_clip = self.surface.get_clip()
        self.surface.set_clip(CANVAS_RECT)
        try:
            if world.systems.get("lenia", True):
                self._draw_lenia(world)
            self._draw_grid(world)
            if world.systems.get("particles", True):
                self._draw_particles(world)
            if world.systems.get("boids", True):
                self._draw_boids(world)
            self._draw_selection(simulation)
        finally:
            self.surface.set_clip(previous_clip)

        self.hud.draw(self.surface, simulation)
        if self.forge.active:
            self.forge.draw(self.surface, simulation)
        else:
            self._draw_toast()

    def _draw_lenia(self, world) -> None:
        field = np.clip(world.lenia.field, 0.0, 1.0).astype(np.float32)
        height, width = field.shape
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        rgb[..., 0] = (field * 16.0).astype(np.uint8)
        rgb[..., 1] = (field * 126.0).astype(np.uint8)
        rgb[..., 2] = (field * 104.0).astype(np.uint8)
        glow = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        mid_size = (width * 4, height * 4)
        if self._lenia_mid is None or self._lenia_mid.get_size() != mid_size:
            self._lenia_mid = pygame.Surface(mid_size)
        if (
            self._lenia_scaled is None
            or self._lenia_scaled.get_size()
            != (WORLD_PIXEL_WIDTH, WORLD_PIXEL_HEIGHT)
        ):
            self._lenia_scaled = pygame.Surface(
                (WORLD_PIXEL_WIDTH, WORLD_PIXEL_HEIGHT)
            )
        pygame.transform.smoothscale(glow, mid_size, self._lenia_mid)
        pygame.transform.scale(
            self._lenia_mid,
            (WORLD_PIXEL_WIDTH, WORLD_PIXEL_HEIGHT),
            self._lenia_scaled,
        )
        self.surface.blit(
            self._lenia_scaled, (0, 0), special_flags=pygame.BLEND_ADD
        )

    def _draw_grid(self, world) -> None:
        height, width = world.height, world.width
        pixels = np.zeros((height, width, 3), dtype=np.uint8)
        grid = world.grid

        trail = world.trail
        trail_mask = (grid == EMPTY) & (trail > 0.04)
        if np.any(trail_mask):
            shade = np.clip(trail[trail_mask] * 120.0, 0.0, 120.0)
            pixels[trail_mask, 0] = (shade * 0.5).astype(np.uint8)
            pixels[trail_mask, 1] = (shade * 0.82).astype(np.uint8)
            pixels[trail_mask, 2] = shade.astype(np.uint8)

        plant_mask = grid == PLANT
        if np.any(plant_mask):
            values = np.clip(
                world.plant_energy[plant_mask] / PLANT_CELL_ENERGY, 0.0, 1.0
            )
            pixels[plant_mask, 0] = (30.0 + 24.0 * values).astype(np.uint8)
            pixels[plant_mask, 1] = (98.0 + 88.0 * values).astype(np.uint8)
            pixels[plant_mask, 2] = (44.0 + 22.0 * values).astype(np.uint8)

        organisms = [
            organism
            for organism in world.organisms.values()
            if organism.cell_xs.size != 0
        ]
        if organisms:
            xs_parts: list[np.ndarray] = []
            ys_parts: list[np.ndarray] = []
            counts: list[int] = []
            used: list = []
            for organism in organisms:
                xs = organism.cell_xs
                ys = organism.cell_ys
                if (
                    xs.min() < 0
                    or xs.max() >= width
                    or ys.min() < 0
                    or ys.max() >= height
                ):
                    valid = (
                        (xs >= 0)
                        & (xs < width)
                        & (ys >= 0)
                        & (ys < height)
                    )
                    xs = xs[valid]
                    ys = ys[valid]
                    if xs.size == 0:
                        continue
                xs_parts.append(xs)
                ys_parts.append(ys)
                counts.append(xs.size)
                used.append(organism)

            if used:
                all_xs = np.concatenate(xs_parts)
                all_ys = np.concatenate(ys_parts)
                count = len(used)
                org_index = np.repeat(
                    np.arange(count, dtype=np.intp), counts
                )
                offsets = np.empty(count, dtype=np.intp)
                offsets[0] = 0
                np.cumsum(counts[:-1], out=offsets[1:])

                centers_x = np.fromiter(
                    (organism.x for organism in used),
                    dtype=np.float32,
                    count=count,
                )
                centers_y = np.fromiter(
                    (organism.y for organism in used),
                    dtype=np.float32,
                    count=count,
                )
                phases = np.fromiter(
                    (
                        (organism.visual_seed % 628) / 100.0
                        + organism.genome.pigment_hue * 6.283
                        for organism in used
                    ),
                    dtype=np.float32,
                    count=count,
                )
                dims = np.fromiter(
                    (0.34 if organism.dormant else 1.0 for organism in used),
                    dtype=np.float32,
                    count=count,
                )
                patterns = np.fromiter(
                    (
                        _PATTERN_CODES.get(
                            organism.genome.pigment_pattern, 0
                        )
                        for organism in used
                    ),
                    dtype=np.int8,
                    count=count,
                )
                base_rgb = np.empty((count, 3), dtype=np.float32)
                for index, organism in enumerate(used):
                    red, green, blue = hsv_rgb(
                        organism.genome.pigment_hue,
                        organism.genome.pigment_saturation,
                        1.0,
                    )
                    base_rgb[index, 0] = red * 255.0
                    base_rgb[index, 1] = green * 255.0
                    base_rgb[index, 2] = blue * 255.0

                xs_float = all_xs.astype(np.float32)
                ys_float = all_ys.astype(np.float32)
                dx = xs_float - centers_x[org_index]
                dy = ys_float - centers_y[org_index]
                distance = np.hypot(dx, dy)
                radius = np.maximum(
                    np.maximum.reduceat(distance, offsets), 1.0
                )[org_index]
                angle = np.arctan2(dy, dx)
                radial = np.clip(distance / radius, 0.0, 1.4)
                phase = phases[org_index]
                pattern = patterns[org_index]
                factor = np.ones(all_xs.size, dtype=np.float32)

                mask = pattern == 1
                if np.any(mask):
                    factor[mask] = np.where(
                        np.cos(4.0 * angle[mask] + phase[mask]) > 0.0,
                        1.18,
                        0.62,
                    )
                mask = pattern == 2
                if np.any(mask):
                    spots = np.cos(
                        5.0 * angle[mask] + phase[mask]
                    ) * np.cos(9.0 * radial[mask] + phase[mask] * 0.5)
                    factor[mask] = np.where(spots > 0.25, 1.26, 0.66)
                mask = pattern == 3
                if np.any(mask):
                    factor[mask] = 0.58 + 0.64 * radial[mask]

                cell_phase = (
                    world.cell_age[all_ys, all_xs] * 5.5
                    + (xs_float + ys_float) * 0.2
                )
                pulse = 0.78 + 0.22 * (0.5 + 0.5 * np.sin(cell_phase))
                brightness = pulse * factor * dims[org_index]
                rgb_values = base_rgb[org_index] * brightness[:, None]
                np.clip(rgb_values, 0.0, 255.0, out=rgb_values)
                pixels[all_ys, all_xs] = rgb_values.astype(np.uint8)

        logical = pygame.surfarray.make_surface(np.transpose(pixels, (1, 0, 2)))
        target_size = (WORLD_PIXEL_WIDTH, WORLD_PIXEL_HEIGHT)
        if (
            self._grid_scaled is None
            or self._grid_scaled.get_size() != target_size
        ):
            self._grid_scaled = pygame.Surface(target_size)
            self._grid_scaled.set_colorkey((0, 0, 0))
        if width * CELL_PIXEL_SIZE == WORLD_PIXEL_WIDTH and height * CELL_PIXEL_SIZE == WORLD_PIXEL_HEIGHT:
            mid_size = (width * 2, height * 2)
            if self._grid_mid is None or self._grid_mid.get_size() != mid_size:
                self._grid_mid = pygame.Surface(mid_size)
            pygame.transform.scale(logical, mid_size, self._grid_mid)
            pygame.transform.scale(self._grid_mid, target_size, self._grid_scaled)
        else:
            pygame.transform.scale(logical, target_size, self._grid_scaled)
        self.surface.blit(self._grid_scaled, (0, 0))

    def _ensure_particle_sprites(self, system) -> list[pygame.Surface]:
        count = len(system.species_colors)
        if self._particle_sprites is None or self._particle_sprite_count != count:
            sprites: list[pygame.Surface] = []
            for color in system.species_colors:
                tinted = (
                    int(color[0] * 0.88),
                    int(color[1] * 0.88),
                    int(color[2] * 0.88),
                )
                sprite = pygame.Surface((5, 5))
                sprite.fill((0, 0, 0))
                sprite.set_colorkey((0, 0, 0))
                pygame.draw.circle(sprite, tinted, (2, 2), 2)
                sprites.append(sprite)
            self._particle_sprites = sprites
            self._particle_sprite_count = count
        return self._particle_sprites

    def _draw_particles(self, world) -> None:
        system = world.particles
        if system.count <= 0:
            return
        sprites = self._ensure_particle_sprites(system)
        positions = system.positions[: system.count]
        coords = (positions * CELL_PIXEL_SIZE).astype(np.int32).tolist()
        species = system.species[: system.count].tolist()
        blits = []
        for (px, py), species_index in zip(coords, species):
            if (
                px < 0
                or py < 0
                or px >= WORLD_PIXEL_WIDTH
                or py >= WORLD_PIXEL_HEIGHT
            ):
                continue
            blits.append((sprites[species_index], (px - 2, py - 2)))
        if blits:
            self.surface.blits(blits, doreturn=False)

    def _draw_boids(self, world) -> None:
        flock = world.boids
        positions = flock.positions
        velocities = flock.velocities
        surface = self.surface
        for index in range(flock.count):
            px = float(positions[index, 0]) * CELL_PIXEL_SIZE
            py = float(positions[index, 1]) * CELL_PIXEL_SIZE
            vx = float(velocities[index, 0])
            vy = float(velocities[index, 1])
            speed = math.hypot(vx, vy)
            if speed > 1e-4:
                dx, dy = vx / speed, vy / speed
            else:
                dx, dy = 1.0, 0.0
            pxn = -dy
            pyn = dx
            tip = (round(px + dx * 7.0), round(py + dy * 7.0))
            back_x = px - dx * 4.0
            back_y = py - dy * 4.0
            left = (round(back_x + pxn * 3.0), round(back_y + pyn * 3.0))
            right = (round(back_x - pxn * 3.0), round(back_y - pyn * 3.0))
            pygame.draw.polygon(surface, (255, 210, 104), (tip, left, right))

    def _draw_selection(self, simulation) -> None:
        world = simulation.world
        selected = simulation.selected_organism
        if selected is None or selected not in world.organisms.values():
            return
        if self.show_vision:
            pygame.draw.circle(
                self.surface,
                (130, 200, 205),
                (
                    round((selected.x + 0.5) * CELL_PIXEL_SIZE),
                    round((selected.y + 0.5) * CELL_PIXEL_SIZE),
                ),
                max(2, round(selected.vision_radius * CELL_PIXEL_SIZE)),
                width=1,
            )
        for x, y in selected.cells:
            pygame.draw.rect(
                self.surface,
                (255, 255, 255),
                (
                    x * CELL_PIXEL_SIZE,
                    y * CELL_PIXEL_SIZE,
                    CELL_PIXEL_SIZE,
                    CELL_PIXEL_SIZE,
                ),
                width=1,
            )

    def _draw_toast(self) -> None:
        message = self.forge.last_release_message
        if not message:
            self._toast_message = ""
            return
        try:
            now = pygame.time.get_ticks()
        except Exception:
            return
        if now >= self.forge.toast_until:
            self.forge.last_release_message = ""
            self._toast_message = ""
            return
        if message != self._toast_message or self._toast_surface is None:
            font = self.hud.font_md
            rendered = font.render(message, True, (10, 24, 28))
            width = rendered.get_width() + 24
            height = 34
            toast = pygame.Surface((width, height), pygame.SRCALPHA)
            pygame.draw.rect(
                toast,
                (74, 222, 192),
                pygame.Rect(0, 0, width, height),
                border_radius=6,
            )
            toast.blit(
                rendered,
                (12, height // 2 - rendered.get_height() // 2),
            )
            self._toast_surface = toast
            self._toast_message = message
        self.surface.blit(self._toast_surface, (18, 16))

    # ----------------------------------------------------------------- input
    def open_forge(self, simulation) -> None:
        self.forge.open()

    def handle_sidebar_click(self, pos, simulation) -> bool:
        if self.hud.forge_button_rect.collidepoint(pos):
            self.open_forge(simulation)
            return True
        if self.hud.pause_button_rect.collidepoint(pos):
            simulation.paused = not simulation.paused
            return True
        if self.hud.reset_button_rect.collidepoint(pos):
            simulation.reset()
            return True
        for key, rect in self.hud.layer_rects.items():
            if rect.collidepoint(pos):
                simulation.toggle_system(key)
                return True
        return False
