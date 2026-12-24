"""The tensor simulator agrees with the NumPy one, and the tree planner is a function of the state."""
import numpy as np
import torch

from mustang import batchsim, policy, sim
from mustang.sim import CarParams

NAMES = ["red box", "shampoo bottle", "mug"]
CAR = CarParams(v_max=0.26, tau_v=0.47, turn_radius=0.175, delay_ticks=4, friction=0.38)
SMALL_TREE = [(5, 1), (5, 2), (6, 4)]


def scenes(n, seed0=0):
    return batchsim.Scenes.random(n, seed0, NAMES, CAR)


def test_step_matches_numpy():
    state = scenes(8).starts.clone()
    state[:, 3] = torch.linspace(-0.2, 0.2, 8)
    for params in (CAR, CarParams(), CarParams(coast=0.6)):
        for a in range(7):
            ref = sim.step(state.numpy().astype(float), np.full(8, a), params)
            got = batchsim.step(state, torch.full((8,), float(sim.STEER[a])),
                                torch.full((8,), float(sim.DRIVE[a])), params, params.dt)
            assert np.abs(ref - got.numpy()).max() < 1e-5


def test_features_match_numpy():
    sc = scenes(8)
    state = sc.starts.clone()
    state[:, 3] = torch.linspace(-0.2, 0.2, 8)
    goal = torch.tensor([0, 1] * 4)
    got = batchsim.features(state, goal, sc, sc.objects).numpy()
    assert got.shape[1] == policy.N_SCENE
    for i in range(8):
        world, _ = sim.random_scene(np.random.default_rng(i), NAMES, CAR)
        ref = policy.features(state[i].numpy().astype(float), NAMES[i % 2], world)[:policy.N_SCENE]
        assert np.abs(ref - got[i]).max() < 1e-4


def test_planner_gives_the_same_costs_for_the_same_state():
    sc = scenes(6)
    planner = batchsim.TreePlanner(CAR, sc, SMALL_TREE)
    a = planner.costs(sc.starts, sc.objects[:, 0], sc.objects)
    b = planner.costs(sc.starts, sc.objects[:, 0], sc.objects)
    assert a.shape == (6, 6) and torch.equal(a, b)
    # and a scene's costs do not depend on what else is in the batch
    alone = batchsim.TreePlanner(CAR, batchsim.Scenes(sc.objects[2:3], sc.starts[2:3]), SMALL_TREE)
    assert torch.allclose(alone.costs(sc.starts[2:3], sc.objects[2:3, 0], sc.objects[2:3]), a[2:3], atol=1e-4)


def test_planner_will_not_drive_into_a_wall():
    objects = torch.tensor([[[1.0, 0.35, 0.04], [0.9, 0.6, 0.04], [0.3, 0.6, 0.04]]])
    start = torch.tensor([[0.09, 0.35, np.pi, 0.25]])     # rolling at the left wall 3 cm away, target behind
    sc = batchsim.Scenes(objects, start)
    q = batchsim.TreePlanner(CAR, sc, SMALL_TREE).costs(start, objects[:, 0], objects)[0]
    assert q[:3].min() > 500 and q[3:].min() < 500        # every plan that starts forward hits; braking is fine


def test_run_records_one_row_per_planned_tick():
    sc = scenes(4)
    won, reason, x, q = batchsim.run(sc, CAR, timeout_s=1.0)
    assert len(reason) == 4 and x.shape[1] == policy.N_SCENE and q.shape == (len(x), 6)
    assert len(x) <= 4 * 25 and len(x) > 0
    net = policy.Policy(hidden=16)
    won, reason, x, q = batchsim.run(sc, CAR, policy=net, label=False, timeout_s=1.0)
    assert len(x) == 0 and set(reason) <= {"ok", "collision", "timeout"}
