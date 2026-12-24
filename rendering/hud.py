"""Observatory sidebar: layer toggles, inspector, lineages and history."""

from __future__ import annotations

import numpy as np
import pygame

from config import (
    AVIDA_MAX_POPULATION,
    MAX_POPULATION,
    PARTICLE_MAX_SPEED,
    SIDEBAR_WIDTH,
    SYSTEM_LABELS,
    SYSTEM_ORDER,
    TIERRA_MAX_POPULATION,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
)
from creature_creator.schema import ABILITY_KEYS

TEXT = (236, 242, 250)
MUTED = (154, 168, 190)
DIM = (98, 110, 130)
FAINT = (64, 76, 96)
PANEL = (11, 15, 25)
CARD = (19, 26, 40)
CARD_OFF = (14, 18, 27)
BORDER = (34, 46, 64)
TRACK = (28, 38, 54)
ACCENT = (74, 222, 192)
WARN = (255, 190, 92)

LAYER_COLORS = {
    "lenia": (64, 214, 188),
    "tierra": (255, 164, 84),
    "avida": (186, 128, 255),
    "particles": (255, 118, 170),
    "boids": (255, 208, 96),
    "ecosystem": (120, 224, 120),
}
ABILITY_SHORT = {
    "hunt": "hunt",
    "graze": "graze",
    "photosynthesize": "sun",
    "hibernate": "rest",
    "reproduce": "breed",
}
SIDEBAR_X = WINDOW_WIDTH - SIDEBAR_WIDTH
CARDS_TOP = 84
CARD_HEIGHT = 50
CARD_GAP = 6
INSPECTOR_Y = 420
INSPECTOR_HEIGHT = 172
LINEAGE_Y = 598
LINEAGE_HEIGHT = 92
HISTORY_Y = 696
FOOTER_Y = 754


class HUD:
    def __init__(self) -> None:
        if not pygame.font.get_init():
            pygame.font.init()
        self.font_title = pygame.font.SysFont("sans", 22, bold=True)
        self.font_md = pygame.font.SysFont("sans", 15, bold=True)
        self.font = pygame.font.SysFont("sans", 13)
        self.small = pygame.font.SysFont("sans", 12)
        self.tiny = pygame.font.SysFont("sans", 11)
        self.layer_rects: dict[str, pygame.Rect] = {}
        self.pause_button_rect = pygame.Rect(SIDEBAR_X + 10, FOOTER_Y, 86, 34)
        self.reset_button_rect = pygame.Rect(SIDEBAR_X + 102, FOOTER_Y, 82, 34)
        self.forge_button_rect = pygame.Rect(SIDEBAR_X + 190, FOOTER_Y, 100, 34)
        self._cache_surface: pygame.Surface | None = None
        self._cache_state: tuple | None = None
        self._cache_time = -10000

    # ----------------------------------------------------------------- drawing
    def draw(self, surface: pygame.Surface, simulation) -> None:
        world = simulation.world
        selected = simulation.selected_organism
        selected_id = (
            selected.organism_id
            if selected is not None and selected in world.organisms.values()
            else 0
        )
        state = (
            id(world),
            bool(simulation.paused),
            simulation.speed_multiplier,
            selected_id,
            tuple(
                bool(world.systems.get(key, True)) for key in SYSTEM_ORDER
            ),
        )
        try:
            now = pygame.time.get_ticks()
        except Exception:
            now = 0
        if self._cache_surface is None:
            self._cache_surface = pygame.Surface(
                (WINDOW_WIDTH, WINDOW_HEIGHT)
            )
            self._cache_state = None
            self._cache_time = -10000
        if state != self._cache_state or now - self._cache_time >= 100:
            self._render(self._cache_surface, simulation)
            self._cache_state = state
            self._cache_time = now
        surface.blit(
            self._cache_surface,
            (SIDEBAR_X, 0),
            (SIDEBAR_X, 0, SIDEBAR_WIDTH, WINDOW_HEIGHT),
        )

    def _render(self, surface: pygame.Surface, simulation) -> None:
        world = simulation.world
        x0 = SIDEBAR_X
        pygame.draw.rect(surface, PANEL, (x0, 0, SIDEBAR_WIDTH, WINDOW_HEIGHT))
        pygame.draw.line(surface, BORDER, (x0, 0), (x0, WINDOW_HEIGHT))
        self._draw_header(surface, simulation)
        self._draw_layers(surface, world, x0)
        self._draw_inspector(surface, simulation, x0)
        self._draw_lineages(surface, world, x0)
        self._draw_history(surface, world, x0)
        self._draw_footer(surface, simulation, x0)

    def _draw_header(self, surface, simulation, ) -> None:
        world = simulation.world
        x0 = SIDEBAR_X + 10
        self._text(surface, "THOSE SOULS", x0, 7, self.font_title, ACCENT)
        self._text(surface, "Unified Artificial Life", x0, 32, self.small, MUTED)
        state = "PAUSED" if simulation.paused else f"x{simulation.speed_multiplier}"
        state_color = WARN if simulation.paused else ACCENT
        status = f"t {world.elapsed:6.1f}s   Day {world.daylight:.2f}"
        self._text(surface, status, x0, 49, self.font, TEXT)
        self._text(surface, state, SIDEBAR_X + SIDEBAR_WIDTH - 10, 49, self.font, state_color, right=True)
        chemistry = world.chemistry
        chem = (
            f"O2 {float(np.mean(chemistry.oxygen)):.2f}   "
            f"CO2 {float(np.mean(chemistry.carbon_dioxide)):.2f}   "
            f"N {float(np.mean(chemistry.nutrients)):.2f}"
        )
        self._text(surface, chem, x0, 65, self.tiny, MUTED)
        pygame.draw.line(
            surface,
            BORDER,
            (SIDEBAR_X + 10, 80),
            (SIDEBAR_X + SIDEBAR_WIDTH - 10, 80),
        )

    def _layer_rows(self, world) -> list[tuple[str, str, float]]:
        lenia = world.lenia.stats()
        tierra = world.tierra.stats()
        avida = world.avida.stats()
        particles = world.particles.stats()
        boids = world.boids.stats()
        organisms = len(world.organisms)
        alive_species = sum(
            1 for record in world.species_records.values() if record.get("alive", False)
        )
        return [
            (
                "lenia",
                f"mist {lenia['mean_density']:.2f} · cover {lenia['coverage'] * 100:.0f}%",
                float(min(1.0, lenia["mean_density"] * 3.0)),
            ),
            (
                "tierra",
                f"pop {tierra['population']} · gen {tierra['max_generation']} · {tierra['last_cycles']} cyc",
                float(min(1.0, tierra["population"] / max(1, TIERRA_MAX_POPULATION))),
            ),
            (
                "avida",
                f"pop {avida['population']} · tasks {avida['tasks_seen']}/{avida['total_tasks']} · gen {avida['max_generation']}",
                float(min(1.0, avida["population"] / max(1, AVIDA_MAX_POPULATION))),
            ),
            (
                "particles",
                f"{particles['population']} particles · speed {particles['mean_speed']:.1f}",
                float(min(1.0, particles["mean_speed"] / PARTICLE_MAX_SPEED * 2.2)),
            ),
            (
                "boids",
                f"{boids['population']} birds · order {boids['order_parameter']:.2f} · flee {boids['threatened']}",
                float(boids["order_parameter"]),
            ),
            (
                "ecosystem",
                f"org {organisms} · plants {world.plant_count} · sp {alive_species}",
                float(min(1.0, organisms / max(1, MAX_POPULATION))),
            ),
        ]

    def _draw_layers(self, surface, world, x0: int) -> None:
        rows = self._layer_rows(world)
        self.layer_rects = {}
        for index, (key, subtitle, fraction) in enumerate(rows):
            y = CARDS_TOP + index * (CARD_HEIGHT + CARD_GAP)
            rect = pygame.Rect(x0 + 10, y, SIDEBAR_WIDTH - 20, CARD_HEIGHT)
            self.layer_rects[key] = rect
            enabled = bool(world.systems.get(key, True))
            color = LAYER_COLORS[key]
            pygame.draw.rect(surface, CARD if enabled else CARD_OFF, rect, border_radius=6)
            pygame.draw.rect(
                surface, BORDER if not enabled else (42, 58, 80), rect, width=1, border_radius=6
            )
            pygame.draw.rect(
                surface,
                color if enabled else FAINT,
                (rect.x, rect.y + 7, 4, CARD_HEIGHT - 14),
                border_radius=2,
            )
            key_color = MUTED if enabled else DIM
            self._text(surface, str(index + 1), rect.x + 11, rect.y + 6, self.tiny, key_color)
            label = SYSTEM_LABELS[key]
            self._text(
                surface,
                label,
                rect.x + 24,
                rect.y + 4,
                self.font_md,
                TEXT if enabled else DIM,
            )
            self._text(
                surface,
                "ON" if enabled else "OFF",
                rect.right - 9,
                rect.y + 6,
                self.tiny,
                color if enabled else FAINT,
                right=True,
            )
            self._text(
                surface,
                subtitle,
                rect.x + 24,
                rect.y + 23,
                self.tiny,
                MUTED if enabled else FAINT,
            )
            bar = pygame.Rect(rect.x + 24, rect.bottom - 7, rect.width - 34, 3)
            pygame.draw.rect(surface, TRACK, bar, border_radius=1)
            fill_w = max(0, min(bar.width, int(bar.width * fraction)))
            if fill_w > 0:
                pygame.draw.rect(
                    surface, color if enabled else FAINT, (bar.x, bar.y, fill_w, 3), border_radius=1
                )

    def _draw_inspector(self, surface, simulation, x0: int) -> None:
        world = simulation.world
        rect = pygame.Rect(x0 + 10, INSPECTOR_Y, SIDEBAR_WIDTH - 20, INSPECTOR_HEIGHT)
        pygame.draw.rect(surface, CARD, rect, border_radius=6)
        pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=6)
        self._text(surface, "INSPECTOR", rect.x + 10, rect.y + 5, self.tiny, ACCENT)
        selected = simulation.selected_organism
        if selected is None or selected not in world.organisms.values():
            lines = [
                ("No organism selected.", TEXT),
                ("Click any creature in the world to see", MUTED),
                ("its species, abilities and inherited limits.", MUTED),
            ]
            for index, (line, color) in enumerate(lines):
                self._text(surface, line, rect.x + 10, rect.y + 28 + index * 20, self.small, color)
            alive = sum(
                1 for record in world.species_records.values() if record.get("alive", False)
            )
            summary = (
                f"Species alive {alive} · extinctions {world.extinctions}",
            )[0]
            self._text(surface, summary, rect.x + 10, rect.y + 106, self.tiny, MUTED)
            hint = "V vision · +/- speed · S step"
            self._text(surface, hint, rect.x + 10, rect.y + 126, self.tiny, DIM)
            return

        genome = selected.genome
        name = genome.species_name or "Wild organism"
        lines = [
            (name, TEXT, self.font_md),
            (
                f"by {genome.author or 'unknown'} · gen {genome.generation} · age {selected.age:.0f}s",
                MUTED,
                self.small,
            ),
            (
                f"{genome.diet.capitalize()} · {selected.form_name} · {len(selected.cells)} cells",
                TEXT,
                self.small,
            ),
            (
                f"Energy {selected.energy:.0f}/{selected.max_energy:.0f} · Health {selected.health:.0f}",
                TEXT,
                self.small,
            ),
            (
                f"{'DORMANT' if selected.dormant else 'Active'} · Speed {genome.max_speed:.0f} · Vision {genome.vision_radius:.0f}",
                WARN if selected.dormant else MUTED,
                self.small,
            ),
        ]
        abilities = [
            ABILITY_SHORT[key]
            for key in ABILITY_KEYS
            if genome.abilities.get(key, True)
        ]
        lines.append(
            ("Abilities: " + (", ".join(abilities) if abilities else "none"), ACCENT, self.small)
        )
        lines.append(
            (
                f"Armor {genome.armor:.2f} · Aggr {genome.aggression:.2f} · Social {genome.gregariousness:+.2f}",
                MUTED,
                self.small,
            )
        )
        lock_text = f"{len(genome.locked_traits)} locked" if genome.locked_traits else "open genome"
        lines.append(
            (
                f"Mut {genome.mutation_rate:.3f} · {genome.pigment_pattern} · {lock_text}",
                MUTED,
                self.small,
            )
        )
        y = rect.y + 24
        for text, color, font in lines:
            self._text(
                surface,
                self._fit(text, font, rect.width - 20),
                rect.x + 10,
                y,
                font,
                color,
            )
            y += 18

    def _draw_lineages(self, surface, world, x0: int) -> None:
        rect = pygame.Rect(x0 + 10, LINEAGE_Y, SIDEBAR_WIDTH - 20, LINEAGE_HEIGHT)
        pygame.draw.rect(surface, CARD, rect, border_radius=6)
        pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=6)
        self._text(surface, "LINEAGES", rect.x + 10, rect.y + 5, self.tiny, ACCENT)
        living = [
            record
            for record in world.species_records.values()
            if record.get("alive", False) and record.get("current_population", 0) > 0
        ]
        living.sort(key=lambda item: (-item.get("current_population", 0), item.get("name", "")))
        dead = world.extinctions
        self._text(
            surface,
            f"{len(living)} living · {dead} extinct",
            rect.right - 10,
            rect.y + 5,
            self.tiny,
            MUTED,
            right=True,
        )
        y = rect.y + 23
        if not living:
            self._text(
                surface,
                "No surviving lineages yet. Release one in the Forge.",
                rect.x + 10,
                y,
                self.small,
                DIM,
            )
            return
        for record in living[:4]:
            name = record.get("name", "?")
            author = record.get("author", "")
            pop = record.get("current_population", 0)
            gen = record.get("max_generation", 0)
            name_text = self._fit(name, self.small, rect.width - 108)
            self._text(surface, name_text, rect.x + 10, y, self.small, TEXT)
            tag = f"n={pop} g{gen}"
            self._text(surface, tag, rect.right - 10, y, self.tiny, MUTED, right=True)
            if author and author not in ("nature", "community", ""):
                self._text(surface, "", rect.x + 10, y, self.tiny, DIM)
            y += 16

    def _draw_history(self, surface, world, x0: int) -> None:
        left = pygame.Rect(x0 + 10, HISTORY_Y + 14, 134, 36)
        right = pygame.Rect(x0 + 152, HISTORY_Y + 14, 138, 36)
        self._text(surface, "ECOSYSTEM HISTORY", left.x, HISTORY_Y, self.tiny, DIM)
        self._text(surface, "DIGITAL HISTORY", right.x, HISTORY_Y, self.tiny, DIM)
        for rect in (left, right):
            pygame.draw.rect(surface, CARD, rect, border_radius=4)
        self._spark(
            surface,
            left,
            world.history["plants"],
            (104, 214, 120),
            world.history["organisms"],
            (236, 242, 250),
        )
        self._spark(
            surface,
            right,
            world.history["tierra"],
            LAYER_COLORS["tierra"],
            world.history["avida"],
            LAYER_COLORS["avida"],
        )

    def _spark(self, surface, rect, first, color_a, second, color_b) -> None:
        for series, color in ((first, color_a), (second, color_b)):
            values = list(series)
            if len(values) < 2:
                continue
            maximum = max(1.0, float(max(values)))
            count = len(values)
            points = []
            for index, value in enumerate(values):
                px = rect.x + 2 + (rect.width - 4) * index / max(1, count - 1)
                py = rect.bottom - 3 - (rect.height - 6) * min(1.0, float(value) / maximum)
                points.append((round(px), round(py)))
            try:
                pygame.draw.lines(surface, color, False, points, 1)
            except (TypeError, ValueError):
                continue

    def _draw_footer(self, surface, simulation, x0: int) -> None:
        self.pause_button_rect = pygame.Rect(x0 + 10, FOOTER_Y, 86, 34)
        self.reset_button_rect = pygame.Rect(x0 + 102, FOOTER_Y, 82, 34)
        self.forge_button_rect = pygame.Rect(x0 + 190, FOOTER_Y, 100, 34)
        self._dual_button(
            surface,
            self.pause_button_rect,
            "Resume" if simulation.paused else "Pause",
            "Space",
            style="normal",
        )
        self._dual_button(surface, self.reset_button_rect, "Reset", "R", style="normal")
        self._dual_button(surface, self.forge_button_rect, "Creature Forge", "C", style="accent")

    def _dual_button(self, surface, rect, label, hint, style="normal") -> None:
        if style == "accent":
            pygame.draw.rect(surface, ACCENT, rect, border_radius=6)
            main_color, hint_color = (8, 22, 26), (20, 62, 58)
        else:
            pygame.draw.rect(surface, CARD, rect, border_radius=6)
            pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=6)
            main_color, hint_color = TEXT, DIM
        label_font = self.small
        main = self._fit(label, label_font, rect.width - 8)
        rendered = label_font.render(main, True, main_color)
        surface.blit(rendered, (rect.centerx - rendered.get_width() // 2, rect.y + 3))
        hint_rendered = self.tiny.render(hint, True, hint_color)
        surface.blit(
            hint_rendered,
            (rect.centerx - hint_rendered.get_width() // 2, rect.y + 19),
        )

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _text(surface, text, x, y, font, color=TEXT, right=False) -> None:
        rendered = font.render(str(text), True, color)
        if right:
            x -= rendered.get_width()
        surface.blit(rendered, (x, y))

    @staticmethod
    def _fit(text: str, font: pygame.font.Font, width: int) -> str:
        text = str(text)
        if font.size(text)[0] <= width:
            return text
        ellipsis = "…"
        trimmed = text
        while trimmed and font.size(trimmed + ellipsis)[0] > width:
            trimmed = trimmed[:-1]
        return (trimmed + ellipsis) if trimmed else ellipsis
