import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import numpy as np
import pygame

from config import WINDOW_HEIGHT, WINDOW_WIDTH
from creature_creator import load_creature_file
from creature_creator.library import save_creature as real_save_creature
from rendering.forge import CreatureForge
from rendering.renderer import Renderer
from simulation import Simulation


def key_event(key, unicode=""):
    return pygame.event.Event(
        pygame.KEYDOWN, key=key, mod=0, unicode=unicode
    )


def click_event(pos):
    return pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, button=1, pos=pos
    )


class UISmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.init()
        cls.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))

    @classmethod
    def tearDownClass(cls):
        pygame.quit()

    def make(self, seed=42):
        simulation = Simulation(seed=seed)
        renderer = Renderer(self.screen)
        return simulation, renderer

    def test_renderer_draws_world_and_sidebar(self):
        simulation, renderer = self.make()
        renderer.draw(simulation)
        pixels = pygame.surfarray.array3d(self.screen)
        self.assertEqual(pixels.shape, (WINDOW_WIDTH, WINDOW_HEIGHT, 3))
        world_region = pixels[:1200, :, :]
        sidebar_region = pixels[1200:, :, :]
        self.assertGreater(int(world_region.max()), 40)
        self.assertGreater(int(np.unique(world_region.reshape(-1, 3), axis=0).shape[0]), 30)
        self.assertGreater(int(np.unique(sidebar_region.reshape(-1, 3), axis=0).shape[0]), 20)
        self.assertEqual(set(renderer.hud.layer_rects), {
            "lenia", "tierra", "avida", "particles", "boids", "ecosystem"
        })
        renderer.show_vision = True
        simulation.select_at(600, 400)
        renderer.draw(simulation)
        renderer.show_vision = False
        renderer.draw(simulation)

    def test_sidebar_clicks_toggle_pause_reset_and_open_forge(self):
        simulation, renderer = self.make(seed=7)
        renderer.draw(simulation)
        lenia_rect = renderer.hud.layer_rects["lenia"]
        self.assertTrue(
            renderer.handle_sidebar_click(lenia_rect.center, simulation)
        )
        self.assertFalse(simulation.world.systems["lenia"])
        self.assertTrue(
            renderer.handle_sidebar_click(lenia_rect.center, simulation)
        )
        self.assertTrue(simulation.world.systems["lenia"])

        self.assertTrue(
            renderer.handle_sidebar_click(renderer.hud.pause_button_rect.center, simulation)
        )
        self.assertTrue(simulation.paused)
        self.assertTrue(
            renderer.handle_sidebar_click(renderer.hud.pause_button_rect.center, simulation)
        )
        self.assertFalse(simulation.paused)

        simulation.world.update(1 / 30)
        self.assertGreater(simulation.world.elapsed, 0.0)
        self.assertTrue(
            renderer.handle_sidebar_click(renderer.hud.reset_button_rect.center, simulation)
        )
        self.assertEqual(simulation.world.elapsed, 0.0)

        self.assertTrue(
            renderer.handle_sidebar_click(renderer.hud.forge_button_rect.center, simulation)
        )
        self.assertTrue(renderer.forge.active)
        self.assertFalse(renderer.handle_sidebar_click((10, 790), simulation))

    def test_forge_open_close_and_text_editing(self):
        simulation, renderer = self.make()
        forge = renderer.forge
        self.assertFalse(forge.handle_event(key_event(pygame.K_ESCAPE), simulation))
        renderer.open_forge(simulation)
        self.assertTrue(forge.active)
        renderer.draw(simulation)

        # Click the name field (local forge coordinates are panel-relative).
        name_rect = forge.fields["name"]
        forge.handle_event(
            click_event((forge.panel.x + name_rect.centerx, forge.panel.y + name_rect.centery)),
            simulation,
        )
        self.assertEqual(forge.focus, "name")
        for _ in range(len(forge.template.name) + 2):
            forge.handle_event(key_event(pygame.K_BACKSPACE), simulation)
        self.assertEqual(forge.template.name, "")
        for character in "UI Beast":
            forge.handle_event(
                key_event(ord(character.lower()), character), simulation
            )
        self.assertEqual(forge.template.name, "UI Beast")

        # Tab cycles fields; typing edits species; Enter ends editing.
        forge.handle_event(key_event(pygame.K_TAB), simulation)
        self.assertEqual(forge.focus, "species")
        before = forge.template.species
        forge.handle_event(key_event(pygame.K_TAB), simulation)
        self.assertEqual(forge.focus, "author")
        forge.handle_event(key_event(pygame.K_TAB), simulation)
        self.assertEqual(forge.focus, "description")
        forge.handle_event(key_event(pygame.K_TAB), simulation)
        self.assertEqual(forge.focus, "name")
        forge.handle_event(key_event(pygame.K_RETURN), simulation)
        self.assertIsNone(forge.focus)
        self.assertEqual(forge.template.species, before)

        forge.handle_event(key_event(pygame.K_ESCAPE), simulation)
        self.assertFalse(forge.active)
        renderer.draw(simulation)

    def test_forge_sliders_cyclers_locks_and_abilities(self):
        simulation, renderer = self.make()
        renderer.open_forge(simulation)
        forge = renderer.forge

        # Slider click at 75% of the track.
        slider = forge.sliders["max_speed"]
        track = slider["track"]
        mouse_x = forge.panel.x + track.x + track.width * 0.75
        mouse_y = forge.panel.y + track.y + 2
        forge.handle_event(click_event((mouse_x, mouse_y)), simulation)
        self.assertAlmostEqual(forge.template.max_speed, 98.75, places=2)
        self.assertEqual(forge.active_slider, "max_speed")
        forge.handle_event(
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(mouse_x, mouse_y)),
            simulation,
        )
        self.assertIsNone(forge.active_slider)

        # Drag the hue slider to 0.25.
        slider = forge.sliders["pigment_hue"]
        track = slider["track"]
        forge.handle_event(
            click_event(
                (
                    forge.panel.x + track.x + track.width * 0.25,
                    forge.panel.y + track.y + 2,
                )
            ),
            simulation,
        )
        self.assertAlmostEqual(forge.template.pigment_hue, 0.25, places=2)

        # Shape cycler advances to the next shape option.
        shape_rect = forge.cyclers["shape"]
        old_shape = forge.template.shape
        forge.handle_event(
            click_event(
                (forge.panel.x + shape_rect.centerx, forge.panel.y + shape_rect.centery)
            ),
            simulation,
        )
        self.assertNotEqual(forge.template.shape, old_shape)

        # Lock chip toggles on and off.
        lock_rect = forge.locks["diet"]
        position = (forge.panel.x + lock_rect.centerx, forge.panel.y + lock_rect.centery)
        forge.handle_event(click_event(position), simulation)
        self.assertIn("diet", forge.template.locked_traits)
        forge.handle_event(click_event(position), simulation)
        self.assertNotIn("diet", forge.template.locked_traits)

        # Ability toggle zeroes trait and hard-limits it; toggling back allows it.
        forge.template.photosynthesis = 0.8
        ability_rect = forge.abilities["photosynthesize"]
        ability_pos = (
            forge.panel.x + ability_rect.centerx,
            forge.panel.y + ability_rect.centery,
        )
        forge.handle_event(click_event(ability_pos), simulation)
        self.assertFalse(forge.template.abilities["photosynthesize"])
        self.assertEqual(forge.template.photosynthesis, 0.0)
        forge.handle_event(click_event(ability_pos), simulation)
        self.assertTrue(forge.template.abilities["photosynthesize"])
        self.assertEqual(forge.template.effective_trait_limits().get("photosynthesis"), None)
        # Moving the photosynthesis slider above zero re-enables the ability.
        forge.template.abilities["photosynthesize"] = False
        ps_slider = forge.sliders["photosynthesis"]
        ps_track = ps_slider["track"]
        forge.handle_event(
            click_event(
                (
                    forge.panel.x + ps_track.x + ps_track.width * 0.5,
                    forge.panel.y + ps_track.y + 2,
                )
            ),
            simulation,
        )
        self.assertTrue(forge.template.abilities["photosynthesize"])
        self.assertGreater(forge.template.photosynthesis, 0.0)
        renderer.draw(simulation)

    def test_forge_library_cycle_random_reload_and_copy(self):
        simulation, renderer = self.make()
        renderer.open_forge(simulation)
        forge = renderer.forge

        self.assertGreaterEqual(len(forge.library), 4)
        first_name = forge.template.name
        forge._on_button("next", simulation)
        self.assertNotEqual(forge.template.name, first_name)
        self.assertIn("Loaded", forge.message)
        next_name = forge.template.name
        forge._on_button("next", simulation)
        self.assertNotEqual(forge.template.name, next_name)
        forge._on_button("prev", simulation)
        self.assertEqual(forge.template.name, next_name)

        forge._on_button("load", simulation)
        self.assertIn("Library reloaded", forge.message)

        forge._on_button("random", simulation)
        self.assertIn("Rolled a random genome", forge.message)
        self.assertNotEqual(forge.template.name, next_name)

        forge._on_button("copy", simulation)
        code = forge.last_share_code
        self.assertTrue(code)
        self.assertTrue(code.startswith("SOUL1:"))
        decoded = type(forge.template).from_share_code(code)
        self.assertEqual(decoded.to_dict(), forge.template.to_dict())
        self.assertTrue(forge.message)

    def test_forge_buttons_save_and_release(self):
        simulation, renderer = self.make(seed=42)
        renderer.open_forge(simulation)
        forge = renderer.forge

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def save_to_temp(template):
                return real_save_creature(template, root)

            with patch("rendering.forge.save_creature", side_effect=save_to_temp):
                forge.template.name = "Saved By Test"
                forge.template.author = "unit tester"
                forge._on_button("save", simulation)
            saved_path = root / "saved-by-test.json"
            self.assertTrue(saved_path.exists())
            self.assertIn("Saved saved-by-test.json", forge.message)
            loaded = load_creature_file(saved_path)
            self.assertEqual(loaded.name, "Saved By Test")
            self.assertEqual(loaded.author, "unit tester")

        # Release one creature shifts focus into the living world.
        forge.template.name = "Release Probe"
        forge.template.species = "Testus probus"
        forge.template.diet = "herbivore"
        before = len(simulation.world.organisms)
        forge._on_button("release1", simulation)
        self.assertFalse(forge.active)
        self.assertEqual(len(simulation.world.organisms), before + 1)
        self.assertIsNotNone(simulation.selected_organism)
        self.assertIn("Release Probe", forge.last_release_message)
        self.assertIn("Release Probe", simulation.world.species_records)
        renderer.draw(simulation)
        self.assertNotEqual(tuple(self.screen.get_at((20, 20))[:3]), (5, 8, 14))

        # Release x3 spawns three creatures and closes the overlay.
        renderer.open_forge(simulation)
        forge = renderer.forge
        forge.template.name = "Trio Probe"
        forge.template.brain_seed = 777
        before = len(simulation.world.organisms)
        forge._on_button("release3", simulation)
        self.assertFalse(forge.active)
        self.assertEqual(len(simulation.world.organisms), before + 3)
        self.assertEqual(
            simulation.world.species_records["Trio Probe"]["releases"], 3
        )
        self.assertEqual(forge.toast_until >= 0, True)

    def test_forge_release_button_and_close_button_via_mouse(self):
        simulation, renderer = self.make(seed=5)
        renderer.open_forge(simulation)
        forge = renderer.forge
        forge.template.name = "Click Probe"

        def button_center(action):
            rect = forge.buttons[action]
            return (
                forge.panel.x + rect.centerx,
                forge.panel.y + rect.centery,
            )

        before = len(simulation.world.organisms)
        forge.handle_event(click_event(button_center("release3")), simulation)
        self.assertEqual(len(simulation.world.organisms), before + 3)
        self.assertFalse(forge.active)

        renderer.open_forge(simulation)
        forge = renderer.forge
        forge.handle_event(click_event(button_center("close")), simulation)
        self.assertFalse(forge.active)

        # Clicking outside the panel closes the Forge.
        renderer.open_forge(simulation)
        forge = renderer.forge
        forge.handle_event(click_event((5, 5)), simulation)
        self.assertFalse(forge.active)

    def test_forge_draws_every_control_state_without_error(self):
        pygame.font.init()
        forge = CreatureForge()
        simulation, renderer = self.make(seed=3)
        renderer.open_forge(simulation)
        forge = renderer.forge
        forge.template.abilities["hunt"] = False
        forge.template.locked_traits = ["diet", "shape", "brain"]
        forge.template.trait_limits = {"max_speed": [40.0, 90.0]}
        forge.template.description = "A long description " * 8
        forge.focus = "description"
        forge.last_share_code = "SOUL1:" + "x" * 120
        forge._set_message(
            "A long forge status message " * 6, "warn"
        )
        renderer.draw(simulation)
        self.assertTrue(forge.active)


if __name__ == "__main__":
    unittest.main()
