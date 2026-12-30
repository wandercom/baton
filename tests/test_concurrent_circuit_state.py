"""Deterministic interleavings at the local CLI and state persistence boundary."""

import asyncio
import json
import random
from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import patch

import pytest

from baton import cli
from baton.schemas import (
    AdapterState,
    CircuitSpec,
    CircuitState,
    CollapseLevel,
    NodeSpec,
    NodeStatus,
    ServiceSlot,
)
from baton.state import load_state, save_state


@pytest.fixture
def circuit(tmp_path, monkeypatch):
    spec = CircuitSpec(nodes=[NodeSpec(name="a", port=8001), NodeSpec(name="b", port=8002)])
    monkeypatch.setattr(cli, "load_circuit", lambda directory: spec)
    monkeypatch.setattr(cli, "_owner_alive", lambda state: True)
    return tmp_path


def snapshot(live):
    levels = (CollapseLevel.FULL_MOCK, CollapseLevel.PARTIAL, CollapseLevel.FULL_LIVE)
    return CircuitState(
        live_nodes=list(live),
        collapse_level=levels[len(live)],
        adapters={
            name: AdapterState(
                node_name=name,
                status=NodeStatus.ACTIVE if name in live else NodeStatus.LISTENING,
                service=ServiceSlot(is_mock=name not in live),
            )
            for name in "ab"
        },
    )


def check_snapshot(directory, *allowed):
    output = StringIO()
    with redirect_stdout(output):
        assert cli._cmd_status(Namespace(dir=directory)) == 0

    state = load_state(directory)
    assert state in allowed
    lines = [line.split() for line in output.getvalue().splitlines() if line.strip()]
    assert [row for row in lines if row[0] == "State:"] == [["State:", state.collapse_level]]
    live = [["Live:", *", ".join(state.live_nodes).split()]] if state.live_nodes else []
    assert [row for row in lines if row[0] == "Live:"] == live
    for name, adapter in state.adapters.items():
        assert [row[-2] for row in lines if row[0] == name] == [adapter.status]


async def overlap(directory, order):
    # Both requests reach the adapter after load_state. Hold the second reply
    # until the first command has returned and its snapshot has been checked.
    ready = asyncio.Barrier(2)
    release = asyncio.Event()
    first, second = order

    async def respond(host, port, path, body):
        name = {18001: "a", 18002: "b"}[port]
        assert path == "/backend"
        assert body == {"host": "127.0.0.1", "port": port + 10000}
        await ready.wait()
        if name == second:
            await release.wait()
        return 200, "{}"

    async def unslot(name):
        return await cli._cmd_unslot(Namespace(dir=directory, node=name, remote=None))

    with patch.object(cli, "_control_post", respond):
        async with asyncio.timeout(2), asyncio.TaskGroup() as group:
            tasks = {name: group.create_task(unslot(name)) for name in "ab"}
            assert await tasks[first] == 0
            check_snapshot(directory, snapshot(second))
            release.set()
            assert await tasks[second] == 0
    check_snapshot(directory, snapshot(""))


def read_during_save(directory, before, after):
    dump = json.dump
    observed = []

    def paused(*args, **kwargs):
        # Run status synchronously inside the write window, then finish the
        # save even if the reader saw a truncated file.
        try:
            check_snapshot(directory, before, after)
        except (AssertionError, json.JSONDecodeError) as error:
            observed.append(error)
        else:
            observed.append(None)
        return dump(*args, **kwargs)

    with patch.object(json, "dump", paused):
        save_state(after, directory)
    check_snapshot(directory, after)
    assert observed == [None]


def interrupt_save(directory, before, after):
    with patch.object(json, "dump", side_effect=InterruptedError("serialization interrupted")):
        with pytest.raises(InterruptedError, match="serialization interrupted"):
            save_state(after, directory)
    check_snapshot(directory, before)


async def run_action(directory, action, target="a"):
    # Independent trials keep a torn file from contaminating later schedules.
    before = snapshot("ab")
    save_state(before, directory)
    if action in ("ab", "ba"):
        await overlap(directory, action)
    elif action == "read":
        read_during_save(directory, before, snapshot(target))
    else:
        assert action == "interrupt"
        interrupt_save(directory, before, snapshot(target))


ACTIONS = ("ab", "ba", "read", "interrupt")


@pytest.mark.parametrize("action", ACTIONS)
async def test_minimal_schedule(circuit, action):
    await run_action(circuit, action)


@pytest.mark.parametrize("seed", range(10))
async def test_seeded_schedules(circuit, seed):
    rng = random.Random(seed)
    actions = rng.choices(ACTIONS, weights=(3, 3, 2, 2), k=50)
    assert set(actions) == set(ACTIONS)
    failures = []
    for step, action in enumerate(actions):
        target = rng.choice(("a", "b", ""))
        try:
            await run_action(circuit, action, target)
        except (AssertionError, json.JSONDecodeError) as error:
            error.add_note(f"seed={seed} step={step} action={action} target={target!r}")
            failures.append(error)
    if failures:
        raise ExceptionGroup(f"{len(failures)} failed schedules for seed {seed}", failures)
