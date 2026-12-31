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
    # Yield to the second command without requiring it to acquire a writer lock.
    release = asyncio.Event()
    first, second = order

    async def respond(host, port, path, body):
        name = {18001: "a", 18002: "b"}[port]
        assert path == "/backend"
        assert body == {"host": "127.0.0.1", "port": port + 10000}
        if name == first:
            await asyncio.sleep(0)
        if name == second:
            await release.wait()
        return 200, "{}"

    async def unslot(name):
        return await cli._cmd_unslot(Namespace(dir=directory, node=name, remote=None))

    with patch.object(cli, "_control_post", respond):
        async with asyncio.TaskGroup() as group:
            tasks = {name: group.create_task(unslot(name)) for name in order}
            assert await tasks[first] == 0
            check_snapshot(directory, snapshot(second))
            release.set()
            assert await tasks[second] == 0
    check_snapshot(directory, snapshot(""))


@pytest.mark.parametrize("serialized", [False, True])
@pytest.mark.parametrize("order", ["ab", "ba"])
def test_unslot_writer_order(circuit, serialized, order):
    unslot = cli._cmd_unslot
    lock = asyncio.Lock()

    async def serialized_unslot(args):
        async with lock:
            return await unslot(args)

    with patch.object(cli, "_cmd_unslot", serialized_unslot if serialized else unslot):
        asyncio.run(run_action(circuit, order))


@pytest.mark.parametrize("delay", [0, 3])
def test_writer_scheduling_delay(circuit, delay):
    async def schedule():
        loop = asyncio.get_running_loop()
        start = loop.time()
        with patch.object(loop, "time", return_value=start) as clock:
            # Advance the clock on the first yield, before either writer resumes.
            loop.call_soon(setattr, clock, "return_value", start + delay)
            await run_action(circuit, "ab")
            assert loop.time() == start + delay

    asyncio.run(schedule())


@pytest.mark.parametrize("via_link", [False, True])
async def test_repeated_unslot_project_path(tmp_path, monkeypatch, via_link):
    project = tmp_path / "project"
    (project / "sub").mkdir(parents=True)
    link = tmp_path / "link"
    link.symlink_to(project / "sub", target_is_directory=True)
    (project / "baton.yaml").write_text("nodes: [{name: a, port: 8001}]\n")
    save_state(CircuitState(live_nodes=["a"], owner_pid=1234), project)
    monkeypatch.setattr(cli, "_owner_alive", lambda state: True)
    directory = link / ".." if via_link else project
    args = Namespace(dir=str(directory), node="a", remote=None)

    with patch.object(cli, "_control_post", return_value=(200, "{}")) as post:
        for attempt in (1, 2):
            assert await cli._cmd_unslot(args) == 0
            assert post.await_count == attempt
            assert load_state(project).live_nodes == []


@pytest.mark.parametrize("interrupt", [False, True])
def test_partial_write(circuit, interrupt):
    before, after = snapshot("ab"), snapshot("b")
    save_state(before, circuit)

    def partial(data, stream, **kwargs):
        payload = json.dumps(data, **kwargs)
        stream.write(payload[:1])
        stream.flush()
        if interrupt:
            raise InterruptedError("partial write")
        check_snapshot(circuit, before, after)
        stream.write(payload[1:])

    with patch.object(json, "dump", side_effect=partial) as dump:
        if interrupt:
            with pytest.raises(InterruptedError, match="partial write"):
                save_state(after, circuit)
        else:
            save_state(after, circuit)
    dump.assert_called_once()
    check_snapshot(circuit, before if interrupt else after)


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
        except (AssertionError, json.JSONDecodeError, ExceptionGroup) as error:
            error.add_note(f"seed={seed} step={step} action={action} target={target!r}")
            failures.append(error)
    if failures:
        raise ExceptionGroup(f"{len(failures)} failed schedules for seed {seed}", failures)


def test_grouped_failures_keep_replay_details(circuit):
    async def fail(directory, action, target):
        raise ExceptionGroup("writer", [AssertionError("intermediate snapshot")])

    with patch(f"{__name__}.run_action", fail):
        with pytest.raises(ExceptionGroup) as caught:
            asyncio.run(test_seeded_schedules(circuit, 0))
    failures = caught.value.exceptions
    assert len(failures) == 50
    for step, failure in enumerate(failures):
        assert failure.__notes__[0].startswith(f"seed=0 step={step} action=")
