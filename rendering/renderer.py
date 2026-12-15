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
from rendering.pigments import hsv_rgb, pattern_factor
from world import ANIMAL, EMPTY, PLANT

BACKGROUND = (5, 8, 14)
CANVAS_RECT = pygame.Rect(0, 0, WORLD_PIXEL_WIDTH, WORLD_PIXEL_HEIGHT)


class Renderer:
    def __init__(self, surface: pygame.Surface) -> None:
        self.surface = surface
        self.hud = HUD()
        self.forge = CreatureForge()
        self.show_vision = False

    # ------------------------------------------------------------------ frame
    def draw(self, simulation) -> None:
        self.surface.fill(BACKGROUND)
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
        glow = pygame.transform.smoothscale(glow, (WORLD_PIXEL_WIDTH, WORLD_PIXEL_HEIGHT))
        self.surface.blit(glow, (0, 0), special_flags=pygame.BLEND_ADD)

    def _draw_grid(self, world) -> None:
        pixels = np.zeros((world.height, world.width, 3), dtype=np.uint8)

        trail_mask = (world.grid == EMPTY) & (world.trail > 0.04)
        if np.any(trail_mask):
            shade = np.clip(world.trail * 120.0, 0, 120)
            selected = shade[trail_mask]
            pixels[trail_mask, 0] = (selected * 0.5).astype(np.uint8)
            pixels[trail_mask, 1] = (selected * 0.82).astype(np.uint8)
            pixels[trail_mask, 2] = selected.astype(np.uint8)

        plant_mask = world.grid == PLANT
        if np.any(plant_mask):
            fraction = np.clip(world.plant_energy / PLANT_CELL_ENERGY, 0.0, 1.0)
            values = fraction[plant_mask]
            pixels[plant_mask, 0] = (30.0 + 24.0 * values).astype(np.uint8)
            pixels[plant_mask, 1] = (98.0 + 88.0 * values).astype(np.uint8)
            pixels[plant_mask, 2] = (44.0 + 22.0 * values).astype(np.uint8)

        for organism in world.organisms.values():
            if not organism.cells:
                continue
            coords = np.asarray(list(organism.cells), dtype=np.int32)
            xs = coords[:, 0]
            ys = coords[:, 1]
            valid = (
                (xs >= 0)
                & (xs < world.width)
                & (ys >= 0)
                & (ys < world.height)
            )
            xs = xs[valid]
            ys = ys[valid]
            if xs.size == 0:
                continue
            genome = organism.genome
            dx = xs - organism.x
            dy = ys - organism.y
            distance = np.hypot(dx, dy)
            radius = max(float(distance.max()), 1.0)
            angle = np.arctan2(dy, dx)
            radial = distance / radius
            phase = (organism.visual_seed % 628) / 100.0
            factor = pattern_factor(
                genome.pigment_pattern, angle, radial, phase + genome.pigment_hue * 6.283
            )
            cell_phase = world.cell_age[ys, xs] * 5.5 + (xs + ys) * 0.2
            pulse = 0.78 + 0.22 * (0.5 + 0.5 * np.sin(cell_phase))
            dim = 0.34 if organism.dormant else 1.0
            brightness = pulse * factor * dim
            red, green, blue = hsv_rgb(
                genome.pigment_hue, genome.pigment_saturation, 1.0
            )
            pixels[ys, xs, 0] = np.clip(red * 255.0 * brightness, 0, 255).astype(np.uint8)
            pixels[ys, xs, 1] = np.clip(green * 255.0 * brightness, 0, 255).astype(np.uint8)
            pixels[ys, xs, 2] = np.clip(blue * 255.0 * brightness, 0, 255).astype(np.uint8)

        logical = pygame.surfarray.make_surface(np.transpose(pixels, (1, 0, 2)))
        scaled = pygame.transform.scale(logical, (WORLD_PIXEL_WIDTH, WORLD_PIXEL_HEIGHT))
        scaled.set_colorkey((0, 0, 0))
        self.surface.blit(scaled, (0, 0))

    def _draw_particles(self, world) -> None:
        system = world.particles
        palette = system.species_colors
        positions = system.positions
        species = system.species
        surface = self.surface
        for index in range(system.count):
            px = int(positions[index, 0] * CELL_PIXEL_SIZE)
            py = int(positions[index, 1] * CELL_PIXEL_SIZE)
            if px < 0 or py < 0 or px >= WORLD_PIXEL_WIDTH or py >= WORLD_PIXEL_HEIGHT:
                continue
            color = palette[int(species[index])]
            tinted = (int(color[0] * 0.88), int(color[1] * 0.88), int(color[2] * 0.88))
            pygame.draw.circle(surface, tinted, (px, py), 2)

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
            return
        try:
            now = pygame.time.get_ticks()
        except Exception:
            return
        if now >= self.forge.toast_until:
            self.forge.last_release_message = ""
            return
        font = self.hud.font_md
        rendered = font.render(message, True, (10, 24, 28))
        rect = pygame.Rect(18, 16, rendered.get_width() + 24, 34)
        pygame.draw.rect(self.surface, (74, 222, 192), rect, border_radius=6)
        self.surface.blit(
            rendered,
            (rect.x + 12, rect.centery - rendered.get_height() // 2),
        )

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
