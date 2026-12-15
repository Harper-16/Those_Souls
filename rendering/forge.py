"""Creature Forge: an in-app designer for community creature DNA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pygame

from config import WINDOW_HEIGHT, WINDOW_WIDTH
from creature_creator.library import load_library, save_creature, slugify
from creature_creator.schema import (
    ABILITY_KEYS,
    ABILITY_LABELS,
    CreatureTemplate,
    DIET_OPTIONS,
    LOCKABLE_TRAITS,
    PATTERN_OPTIONS,
    SHAPE_OPTIONS,
)
from rendering.pigments import preview_rgba

TEXT = (236, 242, 250)
MUTED = (156, 170, 192)
DIM = (102, 114, 134)
FAINT = (66, 78, 98)
PANEL_BG = (14, 19, 31)
CARD = (20, 27, 42)
FIELD_BG = (8, 12, 20)
BORDER = (42, 58, 82)
TRACK = (30, 42, 62)
ACCENT = (74, 222, 192)
ACCENT_DARK = (9, 24, 28)
WARN = (255, 190, 92)
DANGER = (255, 120, 130)

LOCK_LABELS = {
    "diet": "Diet",
    "shape": "Shape",
    "pattern": "Pattern",
    "brain": "Brain",
    "vision_radius": "Vision",
    "max_speed": "Speed",
    "body_size": "Body",
    "metabolism": "Metabolism",
    "armor": "Armor",
    "aggression": "Aggression",
    "dormancy": "Dormancy",
    "mutation_rate": "Mutation",
}
LOCK_ORDER = (
    "diet",
    "shape",
    "pattern",
    "brain",
    "vision_radius",
    "max_speed",
    "body_size",
    "metabolism",
    "armor",
    "aggression",
    "dormancy",
    "mutation_rate",
)
ABILITY_DESCRIPTIONS = {
    "hunt": "Attack and eat other organisms",
    "graze": "Eat plants and Lenia microbial mist",
    "photosynthesize": "Gain energy from sunlight",
    "hibernate": "Enter dormancy when starving",
    "reproduce": "Bud heritable offspring",
}


@dataclass(frozen=True)
class SliderSpec:
    key: str
    label: str
    low: float
    high: float
    integer: bool = False
    decimals: int = 2
    signed: bool = False

    def format(self, value: float) -> str:
        if self.integer:
            return str(int(round(value)))
        if self.signed:
            return f"{value:+.{self.decimals}f}"
        return f"{value:.{self.decimals}f}"


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class CreatureForge:
    def __init__(self) -> None:
        if not pygame.font.get_init():
            pygame.font.init()
        self.panel = pygame.Rect(30, 16, 1440, 768)
        self.active = False
        self.template = CreatureTemplate(
            name="New Creature",
            species="Novus creatura",
            author="community",
            description="",
        )
        self.library: list[CreatureTemplate] = []
        self._library_index = 0
        self.focus: str | None = None
        self.active_slider: str | None = None
        self.message = ""
        self.message_kind = "info"
        self.last_share_code = ""
        self.last_release_message = ""
        self.toast_until = 0
        self._preview_cache_key: tuple | None = None
        self._preview_surface: pygame.Surface | None = None
        self._backdrop: pygame.Surface | None = None

        self.font_title = pygame.font.SysFont("sans", 24, bold=True)
        self.font_heading = pygame.font.SysFont("sans", 13, bold=True)
        self.font_md = pygame.font.SysFont("sans", 15, bold=True)
        self.font = pygame.font.SysFont("sans", 14)
        self.small = pygame.font.SysFont("sans", 12)
        self.tiny = pygame.font.SysFont("sans", 11)

        self.field_specs = {
            "name": ("NAME", 40, "e.g. Ember Grazer"),
            "species": ("SPECIES", 48, "e.g. Soulia spiralis"),
            "author": ("AUTHOR", 32, "your name"),
            "description": ("DESC", 400, "optional notes about this creature"),
        }
        self.field_order = ["name", "species", "author", "description"]
        self.fields: dict[str, pygame.Rect] = {
            "name": pygame.Rect(18, 64, 420, 30),
            "species": pygame.Rect(18, 100, 420, 28),
            "author": pygame.Rect(18, 133, 420, 28),
            "description": pygame.Rect(18, 644, 420, 28),
        }
        self.preview_rect = pygame.Rect(18, 168, 420, 250)
        self.cyclers: dict[str, pygame.Rect] = {
            "shape": pygame.Rect(18, 428, 207, 30),
            "pattern": pygame.Rect(231, 428, 207, 30),
        }
        self.sliders: dict[str, dict] = {}
        self._build_sliders()
        self.locks: dict[str, pygame.Rect] = {}
        self._build_locks()
        self.abilities: dict[str, pygame.Rect] = {}
        self._build_abilities()
        self.buttons: dict[str, pygame.Rect] = {}
        self.button_labels: dict[str, str] = {}
        self._build_buttons()
        self.summary_rect = pygame.Rect(458, 400, 470, 272)
        self.info_rect = pygame.Rect(948, 532, 474, 148)
        self._refresh_library()
        self._invalidate_preview()

    # ------------------------------------------------------------------ layout
    def _row(self, x: int, y: int, width: int, key, label, low, high, **kwargs):
        spec = SliderSpec(key=key, label=label, low=low, high=high, **kwargs)
        row = pygame.Rect(x, y, width, 28)
        track = pygame.Rect(x + 118, y + 11, width - 118 - 62, 6)
        hit = pygame.Rect(track.x - 6, row.y, track.width + 12, row.height)
        self.sliders[key] = {"spec": spec, "row": row, "track": track, "hit": hit}

    def _build_sliders(self) -> None:
        left_x, left_w = 18, 420
        left = [
            ("pigment_hue", "Hue", 0.0, 1.0, {}),
            ("pigment_saturation", "Saturation", 0.45, 1.0, {}),
            ("arms", "Arms", 2, 6, {"integer": True}),
            ("twist", "Twist", -1.0, 1.0, {"signed": True}),
            ("body_size", "Body size", 3.0, 11.0, {"decimals": 1}),
        ]
        for index, (key, label, low, high, kw) in enumerate(left):
            self._row(left_x, 464 + index * 34, left_w, key, label, low, high, **kw)

        mid_x, mid_w = 458, 470
        middle = [
            ("max_speed", "Max speed", 20.0, 125.0, {"decimals": 0}),
            ("vision_radius", "Vision", 10.0, 85.0, {"decimals": 0}),
            ("metabolism", "Metabolism", 0.2, 1.5, {}),
            ("photosynthesis", "Photosynthesis", 0.0, 1.0, {}),
            ("armor", "Armor", 0.0, 1.0, {}),
            ("aggression", "Aggression", 0.0, 1.0, {}),
            ("gregariousness", "Social", -1.0, 1.0, {"signed": True}),
            ("exploration", "Exploration", 0.0, 1.0, {}),
            ("dormancy", "Dormancy", 0.0, 1.0, {}),
        ]
        for index, (key, label, low, high, kw) in enumerate(middle):
            self._row(mid_x, 84 + index * 34, mid_w, key, label, low, high, **kw)

        right_x, right_w = 948, 474
        right = [
            ("mutation_rate", "Mutation rate", 0.0, 0.12, {"decimals": 3}),
            ("starting_energy", "Start energy", 60.0, 360.0, {"decimals": 0}),
            ("brain_seed", "Brain seed", 1, 999999, {"integer": True}),
        ]
        for index, (key, label, low, high, kw) in enumerate(right):
            self._row(right_x, 82 + index * 34, right_w, key, label, low, high, **kw)

    def _build_locks(self) -> None:
        width, height, gap = 114, 28, 6
        for index, trait in enumerate(LOCK_ORDER):
            col = index % 4
            row = index // 4
            rect = pygame.Rect(948 + col * (width + gap), 210 + row * (height + gap), width, height)
            self.locks[trait] = rect

    def _build_abilities(self) -> None:
        for index, key in enumerate(ABILITY_KEYS):
            self.abilities[key] = pygame.Rect(948, 334 + index * 38, 474, 34)

    def _build_buttons(self) -> None:
        left_buttons = [
            ("close", "Close", 72),
            ("prev", "< Prev", 82),
            ("next", "Next >", 82),
            ("load", "Reload lib", 104),
            ("random", "Random", 88),
            ("copy", "Copy DNA", 100),
            ("save", "Save", 80),
        ]
        x = 18
        for action, label, width in left_buttons:
            self.buttons[action] = pygame.Rect(x, 700, width, 34)
            self.button_labels[action] = label
            x += width + 8
        self.buttons["release3"] = pygame.Rect(1440 - 18 - 132, 700, 132, 34)
        self.buttons["release1"] = pygame.Rect(1440 - 18 - 132 - 8 - 132, 700, 132, 34)
        self.button_labels["release1"] = "Release x1"
        self.button_labels["release3"] = "Release x3"

    # --------------------------------------------------------------- lifecycle
    def open(self) -> None:
        self.active = True
        self.focus = None
        self.active_slider = None
        self._refresh_library()
        self._invalidate_preview()
        self._set_message(
            "Design a genome, then release it. After release only evolution decides its fate."
        )

    def close(self) -> None:
        self.active = False
        self.focus = None
        self.active_slider = None

    def _set_message(self, text: str, kind: str = "info") -> None:
        self.message = text
        self.message_kind = kind

    def _refresh_library(self) -> None:
        try:
            self.library = load_library()
        except Exception:
            self.library = []
        if self.library:
            self._library_index %= len(self.library)
        else:
            self._library_index = 0

    def _finalize(self) -> None:
        self.template.normalize()
        if not self.template.abilities["photosynthesize"]:
            self.template.photosynthesis = 0.0
        if not self.template.abilities["hibernate"]:
            self.template.dormancy = 0.0
        self._invalidate_preview()

    def _load_template(self, template: CreatureTemplate) -> None:
        self.template = template.copy()
        self.template.normalize()
        self.focus = None
        self.active_slider = None
        self._invalidate_preview()

    def _invalidate_preview(self) -> None:
        self._preview_cache_key = None

    # ------------------------------------------------------------------ input
    def handle_event(self, event, simulation) -> bool:
        if not self.active:
            return False
        if event.type == pygame.KEYDOWN:
            return self._handle_key(event)
        if event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                self._handle_click(event.pos, simulation)
            return True
        if event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self.active_slider = None
            return True
        if event.type == pygame.MOUSEMOTION:
            if self.active_slider is not None:
                if getattr(event, "buttons", (0, 0, 0))[0]:
                    self._apply_slider(self.active_slider, event.pos[0])
                else:
                    self.active_slider = None
            return True
        return False

    def _handle_key(self, event) -> bool:
        if event.key == pygame.K_ESCAPE:
            self.close()
            return True
        if event.key == pygame.K_TAB:
            if event.mod & pygame.KMOD_SHIFT:
                if self.focus is None:
                    self.focus = self.field_order[-1]
                else:
                    index = self.field_order.index(self.focus)
                    self.focus = self.field_order[(index - 1) % len(self.field_order)]
            else:
                if self.focus is None:
                    self.focus = self.field_order[0]
                else:
                    index = self.field_order.index(self.focus)
                    self.focus = self.field_order[(index + 1) % len(self.field_order)]
            return True
        if self.focus is None:
            return True
        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.focus = None
            return True
        if event.key == pygame.K_BACKSPACE:
            current = str(getattr(self.template, self.focus, ""))
            setattr(self.template, self.focus, current[:-1])
            return True
        char = getattr(event, "unicode", "")
        if char and char.isprintable() and char not in ("\t", "\r", "\n"):
            _label, limit, _placeholder = self.field_specs[self.focus]
            current = str(getattr(self.template, self.focus, ""))
            if len(current) < limit:
                setattr(self.template, self.focus, current + char)
        return True

    def _handle_click(self, pos, simulation) -> None:
        if not self.panel.collidepoint(pos):
            self.close()
            return
        local = (pos[0] - self.panel.x, pos[1] - self.panel.y)
        for key, data in self.sliders.items():
            if data["hit"].collidepoint(local):
                self.active_slider = key
                self._apply_slider(key, pos[0])
                return
        for field, rect in self.fields.items():
            if rect.collidepoint(local):
                self.focus = field
                return
        for key, rect in self.cyclers.items():
            if rect.collidepoint(local):
                self.focus = None
                if key == "shape":
                    index = SHAPE_OPTIONS.index(self.template.shape)
                    self.template.shape = SHAPE_OPTIONS[(index + 1) % len(SHAPE_OPTIONS)]
                else:
                    index = PATTERN_OPTIONS.index(self.template.pigment_pattern)
                    self.template.pigment_pattern = PATTERN_OPTIONS[
                        (index + 1) % len(PATTERN_OPTIONS)
                    ]
                return
        for trait, rect in self.locks.items():
            if rect.collidepoint(local):
                locks = list(self.template.locked_traits)
                if trait in locks:
                    locks.remove(trait)
                else:
                    locks.append(trait)
                self.template.locked_traits = sorted(set(locks))
                return
        for key, rect in self.abilities.items():
            if rect.collidepoint(local):
                self.toggle_ability(key)
                return
        for action, rect in self.buttons.items():
            if rect.collidepoint(local):
                self._on_button(action, simulation)
                return
        self.focus = None

    def _apply_slider(self, key: str, mouse_x: float) -> None:
        data = self.sliders[key]
        spec: SliderSpec = data["spec"]
        track = data["track"]
        left = self.panel.x + track.x
        fraction = _clamp((mouse_x - left) / max(1, track.width), 0.0, 1.0)
        value = spec.low + fraction * (spec.high - spec.low)
        if spec.integer:
            value = int(round(value))
        setattr(self.template, spec.key, value)
        if spec.key == "photosynthesis" and value > 0:
            self.template.abilities["photosynthesize"] = True
        if spec.key == "dormancy" and value > 0:
            self.template.abilities["hibernate"] = True

    def toggle_ability(self, key: str) -> None:
        new_state = not bool(self.template.abilities.get(key, True))
        self.template.abilities[key] = new_state
        if key == "photosynthesize" and not new_state:
            self.template.photosynthesis = 0.0
        if key == "hibernate" and not new_state:
            self.template.dormancy = 0.0

    # ---------------------------------------------------------------- actions
    def _on_button(self, action: str, simulation) -> None:
        if action == "close":
            self.close()
        elif action == "prev":
            self._cycle_library(-1)
        elif action == "next":
            self._cycle_library(1)
        elif action == "load":
            self._reload_library()
        elif action == "random":
            self._load_template(CreatureTemplate.random())
            self._set_message(
                f"Rolled a random genome: {self.template.name}", "good"
            )
        elif action == "copy":
            self._copy_dna()
        elif action == "save":
            self._save()
        elif action == "release1":
            self._release(simulation, 1)
        elif action == "release3":
            self._release(simulation, 3)

    def _cycle_library(self, delta: int) -> None:
        self._refresh_library()
        if not self.library:
            self._set_message("No creature files found in the library.", "warn")
            return
        self._library_index = (self._library_index + delta) % len(self.library)
        template = self.library[self._library_index]
        self._load_template(template)
        self._set_message(
            f"Loaded {self.template.name} by {self.template.author or 'unknown'} "
            f"({self._library_index + 1}/{len(self.library)})",
            "good",
        )

    def _reload_library(self) -> None:
        self._refresh_library()
        if not self.library:
            self._set_message("Library reloaded, but no creature files were found.", "warn")
            return
        self._library_index %= len(self.library)
        template = self.library[self._library_index]
        self._load_template(template)
        self._set_message(
            f"Library reloaded: {len(self.library)} creature(s) · loaded {self.template.name}",
            "good",
        )

    def _copy_dna(self) -> None:
        self._finalize()
        code = self.template.to_share_code()
        self.last_share_code = code
        copied = False
        try:
            if not pygame.scrap.get_init():
                pygame.scrap.init()
            pygame.scrap.put(pygame.SCRAP_TEXT, code.encode("utf-8"))
            copied = True
        except Exception:
            copied = False
        if copied:
            self._set_message(
                f"Copied DNA share code to clipboard ({len(code)} chars)", "good"
            )
        else:
            self._set_message(
                f"Share code ready ({len(code)} chars) — shown on the right for manual copy",
                "good",
            )

    def _save(self) -> None:
        self._finalize()
        try:
            path = save_creature(self.template)
        except OSError as error:
            self._set_message(f"Save failed: {error}", "warn")
            return
        self._refresh_library()
        self._set_message(f"Saved {path.name} to community_creatures/", "good")

    def _release(self, simulation, copies: int) -> None:
        self._finalize()
        spawned = simulation.world.spawn_creature(self.template, copies=copies)
        if not spawned:
            self._set_message(
                "The world is at its population cap — release failed.", "warn"
            )
            return
        simulation.selected_organism = spawned[0]
        self.last_release_message = f"Released {len(spawned)} × {self.template.name}"
        try:
            self.toast_until = pygame.time.get_ticks() + 5000
        except Exception:
            self.toast_until = 0
        self.close()

    # ----------------------------------------------------------------- drawing
    def _srect(self, rect: pygame.Rect) -> pygame.Rect:
        return rect.move(self.panel.x, self.panel.y)

    def _text(self, surface, text, lx, ly, font, color=TEXT, right=False) -> None:
        rendered = font.render(str(text), True, color)
        x = self.panel.x + lx
        if right:
            x -= rendered.get_width()
        surface.blit(rendered, (x, self.panel.y + ly))

    @staticmethod
    def _fit(text: str, font: pygame.font.Font, width: int) -> str:
        text = str(text)
        if font.size(text)[0] <= width:
            return text
        trimmed = text
        while trimmed and font.size(trimmed + "…")[0] > width:
            trimmed = trimmed[:-1]
        return (trimmed + "…") if trimmed else "…"

    @staticmethod
    def _fit_tail(text: str, font: pygame.font.Font, width: int) -> str:
        text = str(text)
        if font.size(text)[0] <= width:
            return text
        trimmed = text
        while trimmed and font.size("…" + trimmed)[0] > width:
            trimmed = trimmed[1:]
        return "…" + trimmed

    def draw(self, surface: pygame.Surface, simulation) -> None:
        if self._backdrop is None:
            self._backdrop = pygame.Surface((WINDOW_WIDTH, WINDOW_HEIGHT), pygame.SRCALPHA)
            self._backdrop.fill((3, 6, 12, 205))
        surface.blit(self._backdrop, (0, 0))
        panel = self.panel
        pygame.draw.rect(surface, (6, 9, 16), panel.move(5, 6), border_radius=14)
        pygame.draw.rect(surface, PANEL_BG, panel, border_radius=12)
        pygame.draw.rect(surface, BORDER, panel, width=1, border_radius=12)
        pygame.draw.line(
            surface,
            BORDER,
            (panel.x + 18, panel.y + 58),
            (panel.right - 18, panel.y + 58),
        )
        pygame.draw.line(
            surface,
            BORDER,
            (panel.x + 18, panel.y + 690),
            (panel.right - 18, panel.y + 690),
        )

        self._text(surface, "CREATURE FORGE", 18, 8, self.font_title, ACCENT)
        self._text(
            surface,
            "Author the genome and its hard limits before release — after release the simulation alone controls its fate.",
            18,
            38,
            self.small,
            MUTED,
        )
        self._text(
            surface,
            "Esc close · Tab next field · drag sliders",
            1422,
            17,
            self.tiny,
            DIM,
            right=True,
        )
        self._text(surface, "PHYSIOLOGY", 458, 62, self.font_heading, ACCENT)
        self._text(surface, "INHERITANCE & MUTATION", 948, 62, self.font_heading, ACCENT)
        self._draw_fields(surface)
        self._draw_preview(surface)
        self._draw_cyclers(surface)
        self._draw_sliders(surface)
        self._draw_summary(surface)
        self._text(
            surface, "LOCK TRAITS (frozen in descendants)", 948, 188, self.tiny, ACCENT
        )
        self._draw_locks(surface)
        self._text(surface, "ABILITIES (hard limits)", 948, 315, self.tiny, ACCENT)
        self._draw_abilities(surface)
        self._draw_info(surface)
        self._draw_buttons(surface)
        self._draw_message(surface)

    def _draw_fields(self, surface) -> None:
        for field, rect_local in self.fields.items():
            label, _limit, placeholder = self.field_specs[field]
            rect = self._srect(rect_local)
            focused = self.focus == field
            pygame.draw.rect(surface, FIELD_BG, rect, border_radius=4)
            pygame.draw.rect(
                surface, ACCENT if focused else BORDER, rect, width=1, border_radius=4
            )
            self._text(
                surface,
                label,
                rect_local.x + 8,
                rect_local.y + (rect_local.height - self.tiny.get_height()) // 2,
                self.tiny,
                ACCENT if focused else DIM,
            )
            value = str(getattr(self.template, field, "") or "")
            font = self.font_md if field == "name" else self.font
            available = rect_local.width - 84
            text_y = rect_local.y + (rect_local.height - font.get_height()) // 2
            if value:
                shown = self._fit_tail(value, font, available)
                rendered = font.render(shown, True, TEXT)
                surface.blit(rendered, (rect.x + 72, rect.y + (rect.height - rendered.get_height()) // 2))
                if focused:
                    self._draw_cursor(surface, rect.x + 72 + rendered.get_width() + 2, rect)
            else:
                color = MUTED if focused else FAINT
                rendered = self.small.render(placeholder, True, color)
                surface.blit(rendered, (rect.x + 72, rect.y + (rect.height - rendered.get_height()) // 2))
                if focused:
                    self._draw_cursor(surface, rect.x + 72, rect)

    def _draw_cursor(self, surface, x: int, rect: pygame.Rect) -> None:
        try:
            ticks = pygame.time.get_ticks()
        except Exception:
            ticks = 0
        if (ticks // 500) % 2 == 0:
            pygame.draw.line(
                surface,
                ACCENT,
                (x, rect.y + 6),
                (x, rect.bottom - 6),
                1,
            )

    def _preview_key(self) -> tuple:
        t = self.template
        return (
            t.shape,
            int(t.arms),
            round(float(t.twist), 3),
            round(float(t.pigment_hue), 3),
            round(float(t.pigment_saturation), 3),
            t.pigment_pattern,
            int(t.brain_seed),
            round(float(t.body_size), 2),
        )

    def _draw_preview(self, surface) -> None:
        rect = self._srect(self.preview_rect)
        pygame.draw.rect(surface, FIELD_BG, rect, border_radius=6)
        key = self._preview_key()
        if key != self._preview_cache_key or self._preview_surface is None:
            t = self.template
            array = preview_rgba(
                t.shape,
                t.arms,
                t.twist,
                t.pigment_hue,
                t.pigment_saturation,
                t.pigment_pattern,
                t.brain_seed,
                t.body_size,
            )
            raw = pygame.surfarray.make_surface(np.transpose(array, (1, 0, 2)))
            target = min(self.preview_rect.width - 24, self.preview_rect.height - 34)
            self._preview_surface = pygame.transform.smoothscale(raw, (target, target))
            self._preview_cache_key = key
        surf = self._preview_surface
        surface.blit(
            surf,
            (
                rect.centerx - surf.get_width() // 2,
                rect.centery - surf.get_height() // 2 + 1,
            ),
        )
        pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=6)
        self._text(surface, "GENOME PREVIEW", self.preview_rect.x + 9, self.preview_rect.y + 6, self.tiny, DIM)
        self._text(
            surface,
            f"{self.template.shape} · {self.template.pigment_pattern}",
            self.preview_rect.x + 9,
            self.preview_rect.bottom - 18,
            self.tiny,
            MUTED,
        )
        self._text(
            surface,
            f"seed {self.template.brain_seed}",
            self.preview_rect.right - 9,
            self.preview_rect.bottom - 18,
            self.tiny,
            DIM,
            right=True,
        )

    def _draw_cyclers(self, surface) -> None:
        for key, rect_local in self.cyclers.items():
            rect = self._srect(rect_local)
            pygame.draw.rect(surface, CARD, rect, border_radius=5)
            pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=5)
            if key == "shape":
                prefix, value = "Shape", self.template.shape
            else:
                prefix, value = "Pattern", self.template.pigment_pattern
            rendered_prefix = self.small.render(prefix + "  ", True, MUTED)
            rendered_value = self.font_md.render(value, True, ACCENT)
            total = rendered_prefix.get_width() + rendered_value.get_width() + 22
            start_x = rect.centerx - total // 2
            y = rect.centery - rendered_value.get_height() // 2
            surface.blit(rendered_prefix, (start_x, y + 1))
            surface.blit(rendered_value, (start_x + rendered_prefix.get_width(), y))
            self._text(
                surface,
                ">",
                rect_local.right - 8,
                rect_local.y + 8,
                self.small,
                DIM,
                right=True,
            )

    def _draw_sliders(self, surface) -> None:
        for key, data in self.sliders.items():
            spec: SliderSpec = data["spec"]
            row = data["row"]
            track_local = data["track"]
            value = float(getattr(self.template, spec.key))
            fraction = _clamp((value - spec.low) / (spec.high - spec.low), 0.0, 1.0)
            self._text(surface, spec.label, row.x, row.y + 5, self.small, MUTED)
            track = self._srect(track_local)
            pygame.draw.rect(surface, TRACK, track, border_radius=3)
            knob_x = round(track.x + fraction * track.width)
            if knob_x > track.x:
                pygame.draw.rect(
                    surface,
                    ACCENT,
                    (track.x, track.y, knob_x - track.x, track.height),
                    border_radius=3,
                )
            pygame.draw.circle(surface, ACCENT, (knob_x, track.centery), 5)
            pygame.draw.circle(surface, (8, 18, 24), (knob_x, track.centery), 2)
            self._text(
                surface,
                spec.format(value),
                row.right,
                row.y + 5,
                self.small,
                TEXT,
                right=True,
            )

    def _draw_summary(self, surface) -> None:
        rect = self._srect(self.summary_rect)
        pygame.draw.rect(surface, CARD, rect, border_radius=6)
        pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=6)
        origin = self.summary_rect
        self._text(surface, "EXPRESSED PHENOTYPE", origin.x + 12, origin.y + 8, self.tiny, ACCENT)
        t = self.template
        locks = [LOCK_LABELS[item] for item in t.locked_traits if item in LOCK_LABELS]
        rows = [
            ("Species", t.species),
            ("Diet", t.diet),
            ("Form", f"{t.shape} · {t.arms} arms · {t.pigment_pattern}"),
            ("Body", f"{t.body_size:.1f} · speed {t.max_speed:.0f} · vision {t.vision_radius:.0f}"),
            ("Start", f"{t.starting_energy:.0f} energy · mut {t.mutation_rate:.3f}"),
            ("Locked", ", ".join(locks) if locks else "nothing (open genome)"),
        ]
        y = origin.y + 28
        for label, value in rows:
            self._text(surface, label, origin.x + 12, y, self.small, DIM)
            self._text(
                surface,
                self._fit(value, self.small, origin.width - 90),
                origin.x + 78,
                y,
                self.small,
                TEXT,
            )
            y += 19
        self._text(surface, "AUTHOR LIMITS (HARD)", origin.x + 12, y + 6, self.tiny, ACCENT)
        y += 25
        for key in ABILITY_KEYS:
            enabled = bool(t.abilities.get(key, True))
            status = "allowed" if enabled else "FORBIDDEN"
            color = ACCENT if enabled else DANGER
            label_color = TEXT if enabled else DIM
            self._text(surface, ABILITY_LABELS[key], origin.x + 12, y, self.small, label_color)
            self._text(
                surface,
                status,
                origin.x + 190,
                y,
                self.small,
                color,
            )
            y += 17
        self._text(
            surface,
            "Heritable through the neural seed; no runtime steering.",
            origin.x + 12,
            origin.bottom - 22,
            self.tiny,
            FAINT,
        )

    def _draw_locks(self, surface) -> None:
        for trait, rect_local in self.locks.items():
            rect = self._srect(rect_local)
            locked = trait in self.template.locked_traits
            pygame.draw.rect(
                surface,
                (26, 58, 66) if locked else (17, 23, 36),
                rect,
                border_radius=4,
            )
            pygame.draw.rect(
                surface, ACCENT if locked else BORDER, rect, width=1, border_radius=4
            )
            label = f"[{'x' if locked else ' '}] {LOCK_LABELS[trait]}"
            rendered = self.small.render(label, True, TEXT if locked else MUTED)
            surface.blit(
                rendered,
                (
                    rect.centerx - rendered.get_width() // 2,
                    rect.centery - rendered.get_height() // 2,
                ),
            )

    def _draw_abilities(self, surface) -> None:
        for key, rect_local in self.abilities.items():
            rect = self._srect(rect_local)
            enabled = bool(self.template.abilities.get(key, True))
            pygame.draw.rect(
                surface,
                (22, 34, 46) if enabled else (16, 20, 30),
                rect,
                border_radius=5,
            )
            pygame.draw.rect(
                surface, ACCENT if enabled else BORDER, rect, width=1, border_radius=5
            )
            box = pygame.Rect(rect.x + 10, rect.y + 9, 14, 14)
            if enabled:
                pygame.draw.rect(surface, ACCENT, box, border_radius=3)
                pygame.draw.line(
                    surface, ACCENT_DARK, (box.x + 3, box.y + 7), (box.x + 6, box.y + 10), 2
                )
                pygame.draw.line(
                    surface, ACCENT_DARK, (box.x + 6, box.y + 10), (box.x + 11, box.y + 4), 2
                )
            else:
                pygame.draw.rect(surface, TRACK, box, border_radius=3)
                pygame.draw.rect(surface, FAINT, box, width=1, border_radius=3)
            self._text(
                surface,
                ABILITY_LABELS[key],
                rect_local.x + 32,
                rect_local.y + 3,
                self.small,
                TEXT if enabled else DIM,
            )
            self._text(
                surface,
                "ON" if enabled else "OFF",
                rect_local.right - 10,
                rect_local.y + 4,
                self.tiny,
                ACCENT if enabled else FAINT,
                right=True,
            )
            self._text(
                surface,
                self._fit(
                    ABILITY_DESCRIPTIONS[key], self.tiny, rect_local.width - 88
                ),
                rect_local.x + 32,
                rect_local.y + 18,
                self.tiny,
                MUTED if enabled else FAINT,
            )

    def _draw_info(self, surface) -> None:
        rect = self._srect(self.info_rect)
        pygame.draw.rect(surface, CARD, rect, border_radius=6)
        pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=6)
        origin = self.info_rect
        self._text(surface, "INHERITANCE RULES", origin.x + 12, origin.y + 8, self.tiny, ACCENT)
        lines = [
            "Locked traits never mutate in descendants. Disabled",
            "abilities become hard zeros evolution cannot undo.",
            "Traits evolve through the heritable neural seed;",
            "authors never steer creatures after release.",
        ]
        y = origin.y + 26
        for line in lines:
            self._text(surface, line, origin.x + 12, y, self.tiny, MUTED)
            y += 16
        y += 4
        effective = len(self.template.effective_locks())
        self._text(
            surface,
            f"Effective locks: {effective} · custom bounds: {len(self.template.trait_limits)}",
            origin.x + 12,
            y,
            self.tiny,
            DIM,
        )
        y += 16
        if self.last_share_code:
            code = self.last_share_code
            shown = code if len(code) <= 46 else code[:22] + "…" + code[-21:]
            self._text(surface, shown, origin.x + 12, y, self.tiny, ACCENT)
        else:
            self._text(
                surface,
                f"Share code prefix: {self.template.to_share_code()[:18]}…",
                origin.x + 12,
                y,
                self.tiny,
                DIM,
            )

    def _draw_buttons(self, surface) -> None:
        for action, rect_local in self.buttons.items():
            rect = self._srect(rect_local)
            label = self.button_labels[action]
            if action == "release3":
                pygame.draw.rect(surface, ACCENT, rect, border_radius=6)
                colors = (ACCENT_DARK, ACCENT_DARK)
            elif action == "release1":
                pygame.draw.rect(surface, (18, 38, 44), rect, border_radius=6)
                pygame.draw.rect(surface, ACCENT, rect, width=1, border_radius=6)
                colors = (ACCENT, ACCENT)
            else:
                pygame.draw.rect(surface, CARD, rect, border_radius=6)
                pygame.draw.rect(surface, BORDER, rect, width=1, border_radius=6)
                colors = (TEXT, TEXT)
            rendered = self.font.render(label, True, colors[0])
            surface.blit(
                rendered,
                (
                    rect.centerx - rendered.get_width() // 2,
                    rect.centery - rendered.get_height() // 2,
                ),
            )

    def _draw_message(self, surface) -> None:
        colors = {
            "info": (176, 190, 210),
            "good": ACCENT,
            "warn": WARN,
        }
        self._text(
            surface,
            self._fit(self.message, self.small, 1390),
            18,
            742,
            self.small,
            colors.get(self.message_kind, MUTED),
        )
