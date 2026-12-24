"""Words to a drive, without the models: the fallback parser, obstacles in the allowed area, and
a whole command against the simulated car."""
import json
import os
from pathlib import Path

import numpy as np
import pytest

import command
from mustang import language
from mustang.arena import Arena

CASES = json.loads((Path(__file__).parent / "commands.json").read_text())


def right(got, want):
    return len(got) == len(want) and all(g in w for g, w in zip(got, want))


def test_fallback_parser_takes_objects_in_the_order_mentioned():
    assert language.split("go to the mug, then the shoe") == ["mug", "shoe"]
    assert language.split("Drive to the red box and then to the mug.") == ["red box", "mug"]
    assert language.split("go to the shoe, then the box, then back to the shoe") == ["shoe", "box", "shoe"]


def test_reply_reading():
    assert language.read_list('["Mug",  "red  box"]') == ["mug", "red box"]
    assert language.read_list('Sure! ["shoe"] is the answer') == ["shoe"]
    assert language.read_list("I can go quite fast.") == []
    assert language.read_list("[1, 2]") == []


def test_objects_are_cut_out_of_the_allowed_area():
    arena = Arena.load(path="no_such_file.json")
    cut = arena.with_obstacles([(640, 360, 40)], pad=20)
    assert arena.room(640, 360) > 100
    assert cut.room(640, 360) < -55 and abs(cut.room(700, 360)) < 1.5     # 60 px out is the line
    assert cut.room(1000, 360) == arena.room(1000, 360)
    assert not cut.feasible(400, 360, 0.0, 0, 1, 300)                     # straight at it
    assert cut.feasible(400, 360, np.pi, 0, 1, 200)                       # away from it


def test_a_command_is_driven_in_order_in_simulation(tmp_path):
    arena = Arena.load(path="no_such_file.json")
    found = command.parse_objects("mug:400,250,30;shoe:900,470,45")
    r = command.simulate(["mug", "shoe", "mug"], found, (640, 560, 180.0), arena, tmp_path, echo=False)
    assert [x["name"] for x in r["results"]] == ["mug", "shoe", "mug"]
    assert all(x["reached"] for x in r["results"])
    assert all(x["gap_px"] < command.ARRIVE + 30 for x in r["results"])
    log = np.load(tmp_path / "drive" / "log.npz")
    for x, y, radius, _ in found.values():
        assert (np.hypot(log["x"] - x, log["y"] - y) - radius).min() > 20  # never onto an object


def test_an_object_that_was_not_found_is_skipped(tmp_path):
    arena = Arena.load(path="no_such_file.json")
    found = command.parse_objects("mug:400,250,30")
    r = command.simulate(["banana", "mug"], found, (800, 450, 180.0), arena, tmp_path, echo=False)
    assert [(x["name"], x["found"], x["reached"]) for x in r["results"]] == \
        [("banana", False, False), ("mug", True, True)]


@pytest.mark.skipif(not os.environ.get("MUSTANG_MODELS"), reason="downloads a language model; set MUSTANG_MODELS=1")
def test_language_model_understands_most_instructions():
    parse = language.Parser()
    assert sum(right(parse(c["say"]), c["want"]) for c in CASES) >= 25
