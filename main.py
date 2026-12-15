"""Start the unified Those Souls artificial-life simulation."""

import pygame

from config import (
    MAX_SPEED_MULTIPLIER,
    RENDER_FPS,
    SYSTEM_ORDER,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    WORLD_PIXEL_WIDTH,
)
from rendering.renderer import Renderer
from simulation import Simulation

SYSTEM_KEYS = {
    pygame.K_1: 0,
    pygame.K_2: 1,
    pygame.K_3: 2,
    pygame.K_4: 3,
    pygame.K_5: 4,
    pygame.K_6: 5,
    pygame.K_KP1: 0,
    pygame.K_KP2: 1,
    pygame.K_KP3: 2,
    pygame.K_KP4: 3,
    pygame.K_KP5: 4,
    pygame.K_KP6: 5,
}


def main() -> None:
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption("Those Souls | Unified Artificial Life")
    clock = pygame.time.Clock()
    simulation = Simulation()
    renderer = Renderer(screen)
    accumulator = 0.0
    running = True

    while running:
        frame_time = min(clock.tick(RENDER_FPS) / 1000.0, 0.25)
        accumulator += frame_time

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                continue
            if renderer.forge.active:
                renderer.forge.handle_event(event, simulation)
                continue
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    simulation.paused = not simulation.paused
                elif event.key == pygame.K_r:
                    simulation.reset()
                    accumulator = 0.0
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    simulation.speed_multiplier = min(
                        MAX_SPEED_MULTIPLIER, simulation.speed_multiplier + 1
                    )
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    simulation.speed_multiplier = max(
                        1, simulation.speed_multiplier - 1
                    )
                elif event.key == pygame.K_v:
                    renderer.show_vision = not renderer.show_vision
                elif event.key == pygame.K_s:
                    simulation.paused = True
                    simulation.step_once()
                elif event.key == pygame.K_c:
                    renderer.open_forge(simulation)
                elif event.key in SYSTEM_KEYS:
                    name = SYSTEM_ORDER[SYSTEM_KEYS[event.key]]
                    simulation.toggle_system(name)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if renderer.handle_sidebar_click(event.pos, simulation):
                    continue
                if event.pos[0] < WORLD_PIXEL_WIDTH:
                    simulation.select_at(*event.pos)

        fixed_dt = simulation.fixed_dt
        while accumulator >= fixed_dt:
            simulation.update()
            accumulator -= fixed_dt

        renderer.draw(simulation)
        pygame.display.flip()

    pygame.quit()


if __name__ == "__main__":
    main()
