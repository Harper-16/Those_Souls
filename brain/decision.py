"""Turn network output values into named body controls."""

from typing import NamedTuple


class Actions(NamedTuple):
    forward: float
    turn: float
    accelerate: float
    brake: float
    eat: float
    interact: float
    reproduce: float
    spare: float


def interpret(outputs: list[float]) -> Actions:
    if len(outputs) != 8:
        raise ValueError("the decision network must produce 8 outputs")
    forward, turn, accelerate, brake, eat, interact, reproduce, spare = outputs
    forward = (forward + 1.0) / 2.0
    if forward < 0.0:
        forward = 0.0
    elif forward > 1.0:
        forward = 1.0
    accelerate = (accelerate + 1.0) / 2.0
    if accelerate < 0.0:
        accelerate = 0.0
    elif accelerate > 1.0:
        accelerate = 1.0
    brake = (brake + 1.0) / 2.0
    if brake < 0.0:
        brake = 0.0
    elif brake > 1.0:
        brake = 1.0
    eat = (eat + 1.0) / 2.0
    if eat < 0.0:
        eat = 0.0
    elif eat > 1.0:
        eat = 1.0
    interact = (interact + 1.0) / 2.0
    if interact < 0.0:
        interact = 0.0
    elif interact > 1.0:
        interact = 1.0
    reproduce = (reproduce + 1.0) / 2.0
    if reproduce < 0.0:
        reproduce = 0.0
    elif reproduce > 1.0:
        reproduce = 1.0
    return Actions(
        forward=forward,
        turn=turn,
        accelerate=accelerate,
        brake=brake,
        eat=eat,
        interact=interact,
        reproduce=reproduce,
        spare=spare,
    )


def interpret_clipped(outputs: list[float]) -> Actions:
    """Interpret network outputs already clipped to ``[-1, 1]``."""
    if len(outputs) != 8:
        raise ValueError("the decision network must produce 8 outputs")
    forward, turn, accelerate, brake, eat, interact, reproduce, spare = outputs
    return Actions(
        (forward + 1.0) / 2.0,
        turn,
        (accelerate + 1.0) / 2.0,
        (brake + 1.0) / 2.0,
        (eat + 1.0) / 2.0,
        (interact + 1.0) / 2.0,
        (reproduce + 1.0) / 2.0,
        spare,
    )
