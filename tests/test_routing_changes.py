"""Offline changes to a running weighted route and its saved configuration."""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from threading import Barrier
from unittest.mock import AsyncMock, Mock, patch

import pytest
from pydantic import ValidationError

from baton import cli
from baton.adapter import Adapter, BackendTarget
from baton.adapter_control import AdapterControlServer
from baton.config import load_circuit_config, save_circuit_config
from baton.lifecycle import LifecycleManager
from baton.routing import ab_split
from baton.schemas import CircuitConfig, NodeSpec
from baton.state import load_state

HOST = "127.0.0.1"
NODE = NodeSpec(name="n", port=17001, role="ingress")
ODDS = {
    "set": 15,
    "endpoint": 7,
    "apply": 9,
    "clear": 6,
    "lock": 7,
    "unlock": 9,
    "post": 12,
    "bad_total": 6,
    "bad_pct": 5,
    "truncated": 5,
    "retry": 5,
    "pair": 4,
    "local": 4,
    "show": 6,
}


def _split(pct: int, locked: bool = False) -> dict:
    return {
        "strategy": "weighted",
        "targets": [
            {"name": "a", "host": HOST, "port": 8001, "weight": pct},
            {"name": "b", "host": HOST, "port": 8002, "weight": 100 - pct},
        ],
        "locked": locked,
        "rules": [],
        "default_target": "",
    }


async def _no_listen(self):
    """Keep the real adapters and control handlers without binding ports."""


class _Trial:
    def __init__(self, directory: Path):
        self.directory = directory
        self.mgr = LifecycleManager(directory)
        initial = ab_split(HOST, 8001, 8002)
        save_circuit_config(CircuitConfig(nodes=[NODE], routing={"n": initial}), directory)
        with patch.object(Adapter, "start", _no_listen), patch.object(
            AdapterControlServer, "start", _no_listen
        ):
            asyncio.run(self.mgr.up())
        self.adapter = self.mgr.adapters["n"]
        self.control = self.mgr._controls["n"]
        self.adapter.set_backend(BackendTarget(port=8001))
        self.mgr.set_routing("n", initial)
        self.live = self.saved = _split(80)
        self.verify()

    def verify(self):
        current = self.adapter.routing
        assert (current.model_dump() if current else None) == self.live
        single = {"strategy": "single", "backend": f"{HOST}:8001"}
        assert json.loads(self.control._handle_routing()) == (self.live or single)
        status = json.loads(self.control._handle_status())
        assert status["node"] == "n"
        assert status.get("routing_locked") == (self.live and self.live["locked"])

        # Control writes can change the live split without changing the snapshot.
        assert self.mgr.state.adapters["n"].routing_config == self.saved
        assert load_state(self.directory).adapters["n"].routing_config == self.saved
        output = StringIO()
        with redirect_stdout(output):
            assert cli._cmd_route_show(argparse.Namespace(dir=self.directory, node="n")) == 0
        if self.saved:
            assert json.loads(output.getvalue()) == self.saved
        else:
            assert output.getvalue().strip() == "n: single backend (no routing config)"

        def draw(low, high):
            assert (low, high) == (1, 100)
            return roll

        with patch("baton.adapter.random.randint", draw):
            for roll in range(1, 101):
                target, name = self.adapter._select_backend_named()
                assert target is not None
                if self.live:
                    is_a = roll <= self.live["targets"][0]["weight"]
                    expected = ("a", 8001) if is_a else ("b", 8002)
                else:
                    expected = (None, 8001)
                assert (name, target.port, target.host) == (*expected, HOST)

    def local(self, pct: int) -> int:
        # Bridge the command's HTTP transport to the running owner's handler.
        async def post(host, port, path, payload):
            assert host in (HOST, "localhost")
            assert port == NODE.management_port
            assert path == "/routing"
            return self.control._handle_set_routing(json.dumps(payload).encode())

        args = [
            "route", "set", "n", "--strategy", "weighted",
            "--targets", f"a:{HOST}:8001:{pct},b:{HOST}:8002:{100 - pct}",
            "--dir", str(self.directory),
        ]
        with patch.object(cli, "_owner_alive", return_value=True), patch.object(
            cli, "_control_post", post
        ):
            return cli.main(args)

    def step(self, action: str, pct: int = 80):
        locked = bool(self.live and self.live["locked"])
        post = self.control._handle_set_routing
        if action in ("set", "endpoint", "apply", "clear"):

            def change():
                if action in ("set", "endpoint"):
                    self.mgr.set_routing("n", ab_split(HOST, 8001, 8002, pct))
                elif action == "apply":
                    asyncio.run(self.mgr.apply(load_circuit_config(self.directory)))
                else:
                    asyncio.run(self.mgr.apply(CircuitConfig(nodes=[NODE])))

            if locked:
                with pytest.raises(RuntimeError, match="locked"):
                    change()
            else:
                change()
                expected = _split(80 if action == "apply" else pct)
                self.live = self.saved = None if action == "clear" else expected
        elif action in ("lock", "unlock"):
            toggle = self.mgr.lock_routing if action == "lock" else self.mgr.unlock_routing
            if self.live:
                toggle("n")
                self.live = self.saved = dict(self.live, locked=action == "lock")
            else:
                with pytest.raises(ValueError, match="No routing"):
                    toggle("n")
        elif action == "bad_pct":
            with pytest.raises(ValidationError):
                ab_split(HOST, 8001, 8002, pct)
        elif action in ("bad_total", "truncated"):
            body = _split(60)
            if action == "bad_total":
                body["targets"][1]["weight"] = 30
            raw = json.dumps(body).encode()
            assert post(raw[:-1] if action == "truncated" else raw)[0] == 400
        elif action in ("post", "retry", "pair"):
            desired = _split(pct)
            raw = json.dumps(desired).encode()
            if action == "pair":
                gate = Barrier(2, timeout=5)

                def submit():
                    gate.wait()
                    return post(raw)[0]

                with ThreadPoolExecutor(max_workers=2) as pool:
                    jobs = [pool.submit(submit) for _ in range(2)]
                    codes = [job.result() for job in jobs]
            else:
                codes = [post(raw)[0] for _ in range(2 if action == "retry" else 1)]
            assert codes == [423 if locked else 200] * len(codes)
            if not locked:
                self.live = desired
        elif action == "local":
            result = self.local(pct)
            if locked:
                assert result != 0
            else:
                assert result == 0
                self.live = self.saved = _split(pct)
        else:
            assert action == "show"
        self.verify()


@pytest.fixture
def trial(project_dir: Path) -> _Trial:
    return _Trial(project_dir)


def test_local_set_on_running_node(trial):
    trial.step("local", 12)


@pytest.mark.parametrize("node, expected_rc, pct", [("", 1, 80), ("n", 0, 12)])
def test_separate_owner_set_node(trial, node, expected_rc, pct):
    async def post(host, port, path, payload, **kwargs):
        assert port == NODE.management_port
        assert path == "/routing/set"
        await trial.mgr._owner_route("n", path, payload)
        return 200, "{}"

    args = [
        "route", "set", node, "--strategy", "weighted",
        "--targets", "a:127.0.0.1:8001:12,b:127.0.0.1:8002:88",
        "--dir", str(trial.directory),
    ]
    with patch("baton.lifecycle.running_manager", return_value=None), patch.object(
        cli, "_owner_alive", return_value=True
    ), patch.object(cli, "_control_post", post):
        rc = cli.main(args)
    trial.live = trial.saved = _split(pct)
    trial.verify()
    assert rc == expected_rc


def test_reapply_after_live_update(trial):
    trial.step("post", 6)
    trial.step("apply")


def test_clear_after_live_update_with_no_saved_route(trial):
    trial.step("clear")
    trial.step("post", 58)
    trial.step("clear")


@pytest.mark.parametrize("action", ["set", "apply", "clear", "post", "local"])
def test_locked_route_rejects_change(trial, action):
    trial.step("lock")
    trial.step(action, 25)


@pytest.mark.parametrize("action", ["lock", "unlock"])
def test_toggle_requires_route(trial, action):
    trial.step("clear")
    trial.step(action)


@pytest.mark.parametrize("pct", [-1, 101])
def test_invalid_percentage(trial, pct):
    trial.step("bad_pct", pct)


@pytest.mark.parametrize("action", ["bad_total", "truncated"])
def test_invalid_control_body(trial, action):
    trial.step(action)


def test_routing_sequences(project_dir: Path):
    start = time.monotonic()
    for seed in range(10):
        rng = random.Random(seed)
        directory = project_dir / str(seed)
        directory.mkdir()
        trial = _Trial(directory)
        for step in range(50):
            action = rng.choices(list(ODDS), weights=list(ODDS.values()))[0]
            pct = 80
            if action in ("set", "post", "retry", "pair", "local"):
                pct = rng.randint(1, 99)
            elif action == "endpoint":
                pct = rng.choice([0, 100])
            elif action == "bad_pct":
                pct = rng.choice([-1, 101])
            try:
                trial.step(action, pct)
            except Exception as exc:
                exc.add_note(f"seed={seed} step={step + 1} action={action} pct={pct}")
                raise
    assert time.monotonic() - start < 30


def test_apply_preflights_drifted_lock(project_dir):
    mgr = LifecycleManager(project_dir)
    other = NodeSpec(name="other", port=17002)
    initial = ab_split(HOST, 8001, 8002)
    config = CircuitConfig(nodes=[NODE, other], routing={"n": initial, "other": initial})
    save_circuit_config(config, project_dir)
    with patch.object(Adapter, "start", _no_listen), patch.object(
        AdapterControlServer, "start", _no_listen
    ):
        asyncio.run(mgr.up())
    for name in config.routing:
        mgr.set_routing(name, initial)
        raw = json.dumps(_split(6, locked=name == "other")).encode()
        assert mgr._controls[name]._handle_set_routing(raw)[0] == 200
    before = load_state(project_dir)
    with pytest.raises(RuntimeError, match="locked"):
        asyncio.run(mgr.apply(config))
    assert load_state(project_dir) == mgr.state == before
    assert mgr.adapters["n"].routing.model_dump() == _split(6)
    assert mgr.adapters["other"].routing.model_dump() == _split(6, locked=True)
    mgr.unlock_routing("other")
    asyncio.run(mgr.apply(config))
    assert all(adapter.routing == initial for adapter in mgr.adapters.values())


def test_preview_live_drift(trial, capsys):
    trial.step("apply")
    trial.step("post", 6)
    assert cli.main(["apply", "--dry-run", "--dir", str(trial.directory)]) == 0
    assert "UPDATE ROUTING: n" in capsys.readouterr().out
    trial.verify()
    with patch("baton.lifecycle.running_manager", return_value=None), patch.object(
        cli, "_owner_alive", return_value=True
    ):
        assert cli.main(["apply", "--dry-run", "--dir", str(trial.directory)]) == 0
    assert "saved state only" in capsys.readouterr().out
    trial.verify()


@pytest.mark.parametrize("operation", ["set", "auth", "edited", "apply", "clear"])
def test_separate_owner(project_dir, monkeypatch, operation):
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    node = NodeSpec(name="n", port=port - 10000, role="ingress")
    security = {}
    if operation == "auth":
        monkeypatch.setenv("TEST_ROUTE_TOKEN", "test-only")
        security = {"control": {"auth": True, "token_env": "TEST_ROUTE_TOKEN"}}
    initial = ab_split(HOST, 8001, 8002)
    config = CircuitConfig(nodes=[node], routing={"n": initial}, security=security)
    save_circuit_config(config, project_dir)

    async def run():
        mgr = LifecycleManager(project_dir)
        with patch.object(Adapter, "start", _no_listen):
            await mgr.up(adapter_host="localhost" if operation == "edited" else HOST)
        try:
            adapter = mgr.adapters["n"]
            adapter.set_backend(BackendTarget(port=8001))
            mgr.set_routing("n", initial)
            assert mgr._controls["n"]._handle_set_routing(json.dumps(_split(6)).encode())[0] == 200
            if operation == "edited":
                save_circuit_config(CircuitConfig(nodes=[NODE]), project_dir)
            args = ["route", "set", "n", "--strategy", "weighted",
                    "--targets", f"a:{HOST}:8001:12,b:{HOST}:8002:88"]
            expected = _split(12)
            if operation == "apply":
                args = ["apply"]
                expected = _split(80)
            elif operation == "clear":
                args = ["route", "clear", "n"]
                expected = None
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-B", "-c", "from baton.cli import main; raise SystemExit(main())",
                *args, "--dir", str(project_dir),
            )
            try:
                assert await asyncio.wait_for(child.wait(), 10) == 0
            finally:
                if child.returncode is None:
                    child.kill()
                    await child.wait()
            assert (adapter.routing.model_dump() if adapter.routing else None) == expected
            assert mgr.state.adapters["n"].routing_config == expected
            assert load_state(project_dir).adapters["n"].routing_config == expected
            if expected is None:
                assert adapter._select_backend_named()[0].port == 8001
        finally:
            await mgr.down()

    asyncio.run(run())


@pytest.mark.parametrize("command", ["set", "apply", "clear"])
def test_owner_control_request(project_dir, monkeypatch, command):
    monkeypatch.setenv("TEST_ROUTE_TOKEN", "test-only")
    mgr = LifecycleManager(project_dir)
    initial = ab_split(HOST, 8001, 8002)
    config = CircuitConfig(
        nodes=[NODE], routing={"n": initial},
        security={"control": {"auth": True, "token_env": "TEST_ROUTE_TOKEN"}},
    )
    save_circuit_config(config, project_dir)
    with patch.object(Adapter, "start", _no_listen), patch.object(
        AdapterControlServer, "start", _no_listen
    ):
        asyncio.run(mgr.up(adapter_host="localhost"))
    mgr.set_routing("n", initial)
    mgr.adapters["n"].set_routing(ab_split(HOST, 8001, 8002, 6))

    async def connect(host, port, **kwargs):
        assert (host, port) == ("localhost", NODE.management_port)
        request = asyncio.StreamReader()
        response = asyncio.StreamReader()
        server = Mock(write=response.feed_data, drain=AsyncMock(), close=response.feed_eof)

        async def send():
            await mgr._controls["n"]._handle(request, server)

        client = Mock(write=request.feed_data, drain=send, wait_closed=AsyncMock())
        return response, client

    if command == "set":
        save_circuit_config(CircuitConfig(nodes=[NodeSpec(name="n", port=17003)]), project_dir)
        args = ["route", "set", "n", "--strategy", "weighted",
                "--targets", f"a:{HOST}:8001:12,b:{HOST}:8002:88"]
        expected = _split(12)
    elif command == "apply":
        args = ["apply"]
        expected = _split(80)
    else:
        args = ["route", "clear", "n"]
        expected = None
    with patch("baton.lifecycle.running_manager", return_value=None), patch.object(
        cli, "_owner_alive", return_value=True
    ), patch.object(asyncio, "open_connection", connect), patch.object(
        Adapter, "start", side_effect=AssertionError("second boot")
    ):
        monkeypatch.setenv("TEST_ROUTE_TOKEN", "wrong")
        assert cli.main([*args, "--dir", str(project_dir)]) != 0
        assert mgr.adapters["n"].routing.model_dump() == _split(6)
        assert load_state(project_dir).adapters["n"].routing_config == _split(80)
        monkeypatch.setenv("TEST_ROUTE_TOKEN", "test-only")
        assert cli.main([*args, "--dir", str(project_dir)]) == 0
    routing = mgr.adapters["n"].routing
    assert (routing.model_dump() if routing else None) == expected
    assert mgr.state.adapters["n"].routing_config == expected
    assert load_state(project_dir).adapters["n"].routing_config == expected
