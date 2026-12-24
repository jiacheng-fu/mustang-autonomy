"""Run one 'visit these objects in order' episode in the simulator."""
import numpy as np

from .planner import SamplingMPC, goal_error
from .policy import features
from .sim import STOP, CarParams, Plant

TIMEOUT_S = 60.0  # the real car is slow to pick up speed: two targets can take 50 s


def run_episode(world, start, targets, params=CarParams(), policy=None, seed=0,
                label_with_teacher=False, record=False):
    """Drive to each named target in turn.

    policy=None drives with the planner. With a policy and label_with_teacher,
    the planner also labels every visited state (DAgger).
    Returns a dict with success, time, the failure reason, and optional logs.
    """
    plant = Plant(start, params, seed=seed)
    teacher = SamplingMPC(params, world, seed=seed) if policy is None or label_with_teacher else None
    data, frames = [], []
    result = {"success": False, "reason": "timeout", "time": TIMEOUT_S}
    queue = list(targets)
    last = STOP

    for tick in range(int(TIMEOUT_S / params.dt)):
        if goal_error(plant.state[:2], world.objects[queue[0]]) == 0:
            queue.pop(0)
            if teacher:
                teacher.reset()
            if not queue:
                result = {"success": True, "reason": "ok", "time": tick * params.dt}
                break
        predicted = plant.predicted()
        label = teacher.act(predicted, world.objects[queue[0]]) if teacher else None
        action = label if policy is None else policy.act(predicted, queue[0], world, last)
        if teacher:
            teacher.last = action
            data.append((features(predicted, queue[0], world, last), label))
        if record:
            frames.append((plant.state.copy(), queue[0], teacher.paths if teacher else None))
        plant.apply(action)
        last = action
        if world.clearance(plant.state[:2], params.radius) < 0:
            result = {"success": False, "reason": "collision", "time": tick * params.dt}
            break

    plant.apply(STOP)
    result["data"], result["frames"] = data, frames
    return result


def wilson(successes, n, z=1.96):
    """95% Wilson score interval for a success rate."""
    if n == 0:
        return 0.0, 1.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half
