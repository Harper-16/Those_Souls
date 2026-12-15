"""Turn network output values into named body controls."""

from dataclasses import dataclass

from utils.math_utils import clamp


@dataclass(frozen=True)
class Actions:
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
    return Actions(
        forward=clamp((outputs[0] + 1.0) / 2.0, 0.0, 1.0),
        turn=outputs[1],
        accelerate=clamp((outputs[2] + 1.0) / 2.0, 0.0, 1.0),
        brake=clamp((outputs[3] + 1.0) / 2.0, 0.0, 1.0),
        eat=clamp((outputs[4] + 1.0) / 2.0, 0.0, 1.0),
        interact=clamp((outputs[5] + 1.0) / 2.0, 0.0, 1.0),
        reproduce=clamp((outputs[6] + 1.0) / 2.0, 0.0, 1.0),
        spare=outputs[7],
    )
