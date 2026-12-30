"""Repeated federation outages and fragmented heartbeat replies."""

from __future__ import annotations

import asyncio
import random
from unittest.mock import patch

import pytest

from baton.schemas import CircuitState, ClusterIdentity, FederationConfig
from baton.federation import FederationManager, FederationServer
from tests.test_federation import _make_local_state


_ODDS = {
    "refuse": 24,
    "up": 14,
    "both": 12,
    "other": 10,
    "timeout": 8,
    "cut": 7,
    "reject": 6,
    "inspect": 6,
    "repeat": 8,
    "split": 5,
}
_SETUP = ("refuse", "refuse", "up")


class _Buffer:
    def __init__(self):
        self.data = b""

    def write(self, data):
        self.data += data

    async def drain(self):
        await asyncio.sleep(0)

    def close(self):
        pass


class _Exchange(_Buffer):
    """Route the manager's HTTP request through the peer's real handler."""

    def __init__(self, server, action):
        super().__init__()
        self.server = server
        self.action = action
        self.reader = asyncio.StreamReader()
        self.response = _Buffer()

    async def drain(self):
        if self.action == "cut":
            self.reader.feed_eof()
            return

        request = asyncio.StreamReader()
        data = self.data
        if self.action == "reject":
            data = data[:-1] + b"!"  # Invalid JSON, unchanged Content-Length
        request.feed_data(data)
        request.feed_eof()
        await self.server._handle_request(request, self.response)

        reply = self.response.data
        if self.action == "cut_body":
            reply = reply[:-1]
        if self.action == "split_both" or (
            self.action in ("split", "interrupted", "cut_body") and data.startswith(b"POST ")
        ):
            if data.startswith(b"GET "):
                boundary = reply.index(b"\r\n\r\n") + 4
            else:
                boundary = len(b"HTTP/1.1 ")
            self.reader.feed_data(reply[:boundary])
            if self.action != "interrupted":
                loop = asyncio.get_running_loop()
                loop.call_soon(self.reader.feed_data, reply[boundary:])
                loop.call_soon(self.reader.feed_eof)
                return
        else:
            self.reader.feed_data(reply)
            if self.action == "late_close" and data.startswith(b"GET "):
                asyncio.get_running_loop().call_later(0.3, self.reader.feed_eof)
                return
        self.reader.feed_eof()


async def _replay(
    actions, *, names=("a", "b"), state_factory=_make_local_state, setup=_SETUP, timeout=10.0,
):
    local = ClusterIdentity(name="local", api_endpoint="local:9000")
    peers = [ClusterIdentity(name=name, api_endpoint=f"{name}:9000") for name in names]
    config = FederationConfig(
        enabled=True,
        identity=local,
        peers=peers,
        failover_threshold=2,
        heartbeat_timeout_s=timeout,
    )
    server = FederationServer(local, state_factory)
    manager = FederationManager(config, server, state_factory)
    servers = {p.name: FederationServer(p, state_factory) for p in peers}
    exchanges = []

    async def connect(host, port):
        await asyncio.sleep(0)
        if action == "both" or (host == "b" and action == "other"):
            raise ConnectionRefusedError
        outcome = action if host == "a" else "up"
        if outcome == "cut_body" and exchanges:
            raise ConnectionRefusedError
        if outcome in ("refuse", "inspect"):
            raise ConnectionRefusedError
        if outcome == "timeout":
            raise TimeoutError
        exchange = _Exchange(servers[host], outcome)
        exchanges.append(exchange)
        return exchange.reader, exchange

    rounds = []
    with patch.object(asyncio, "open_connection", connect):
        for action in (*setup, *actions):
            exchanges.clear()
            if action == "inspect":
                await asyncio.gather(manager._heartbeat_round(), server._handle_status(_Buffer()))
            else:
                await manager._heartbeat_round()

            # Check outside the manager, which catches transport exceptions.
            for exchange in exchanges:
                reply = exchange.response.data
                if exchange.action == "cut":
                    assert reply == b""
                elif exchange.action == "reject":
                    assert reply.startswith(b"HTTP/1.1 400 ")
                else:
                    assert reply.startswith(b"HTTP/1.1 200 OK\r\n")

            states = {name: peer.reachable for name, peer in manager.peer_states.items()}
            if action == "split_both" and state_factory is _make_local_state:
                assert manager.peer_states["a"].node_count == len(state_factory().adapters)
            events = [(e["type"], e["peer"], e.get("failures")) for e in manager.events]
            rounds.append((states, events))
    return rounds


def test_split_delivers_status_on_next_turn():
    async def check():
        peer = ClusterIdentity(name="a", api_endpoint="a:9000")
        exchange = _Exchange(FederationServer(peer, _make_local_state), "split")
        exchange.write(b"POST /federation/heartbeat HTTP/1.1\r\nContent-Length: 2\r\n\r\n{}")
        await exchange.drain()
        assert await exchange.reader.read(4096) == b"HTTP/1.1 "
        tail = await asyncio.wait_for(exchange.reader.read(), timeout=1.0)
        assert tail.startswith(b"200 OK\r\n")
        assert b"HTTP/1.1 " + tail == exchange.response.data

    asyncio.run(check())


@pytest.mark.parametrize("recovery", ["split", "split_both"])
def test_recovery_with_fragmented_replies(recovery):
    actions = ["refuse", "refuse", recovery, recovery]
    rounds = asyncio.run(_replay(actions, names=("a",), state_factory=CircuitState, setup=()))
    failover = ("federated_failover", "a", 2)
    restore = ("federated_restore", "a", None)
    assert rounds == [
        ({"a": False}, []),
        ({"a": False}, [failover]),
        ({"a": True}, [failover, restore]),
        ({"a": True}, [failover, restore]),
    ]


@pytest.mark.parametrize("recovery", ["up", "late_close"])
def test_complete_peer_state_restores_before_eof(recovery):
    rounds = asyncio.run(_replay(
        [recovery], names=("a",), state_factory=CircuitState, setup=("refuse", "refuse"),
        timeout=0.1,
    ))
    assert rounds[-1] == (
        {"a": True},
        [("federated_failover", "a", 2), ("federated_restore", "a", None)],
    )


@pytest.mark.parametrize("reply", ["cut_body", "split"])
def test_only_complete_heartbeat_ends_outage(reply):
    actions = ["refuse", "refuse", reply, "refuse", "refuse", "up", "up"]
    rounds = asyncio.run(_replay(actions, names=("a",), setup=()))
    failover = ("federated_failover", "a", 2)
    restore = ("federated_restore", "a", None)
    cycle = [failover, restore]
    complete = reply == "split"
    previous = cycle if complete else []
    assert rounds == [
        ({"a": False}, []),
        ({"a": False}, [failover]),
        ({"a": complete}, cycle if complete else [failover]),
        ({"a": False}, cycle if complete else [failover]),
        ({"a": False}, previous + [failover]),
        ({"a": True}, previous + cycle),
        ({"a": True}, previous + cycle),
    ]


def _large_state():
    adapter = _make_local_state().adapters["api"]
    return _make_local_state(adapters={f"node-{i}": adapter for i in range(1200)})


@pytest.mark.parametrize("state_factory", [lambda: None, _large_state, _make_local_state])
def test_split_recovery_with_different_peer_states(state_factory):
    rounds = asyncio.run(_replay(
        ["split_both"], names=("a",), state_factory=state_factory, setup=("refuse", "refuse"),
    ))
    assert rounds[-1] == (
        {"a": True},
        [("federated_failover", "a", 2), ("federated_restore", "a", None)],
    )


def test_split_heartbeat_keeps_peer_reachable():
    states, _ = asyncio.run(_replay(["split"]))[-1]
    assert states == {"a": True, "b": True}


@pytest.mark.parametrize("action", ["refuse", "timeout", "cut", "interrupted", "reject"])
def test_one_disconnect_after_recovery(action):
    rounds = asyncio.run(_replay([action]))
    states, events = rounds[-1]
    assert states == {"a": False, "b": True}
    assert events == [("federated_failover", "a", 2), ("federated_restore", "a", None)]


@pytest.mark.parametrize("actions", [("split", "refuse"), ("refuse", "split", "refuse")])
def test_split_success_breaks_failure_streak(actions):
    _, events = asyncio.run(_replay(actions))[-1]
    assert events == [("federated_failover", "a", 2), ("federated_restore", "a", None)]


@pytest.mark.parametrize("recovery", ["up", "split"])
def test_one_failover_and_restore_per_outage(recovery):
    rounds = asyncio.run(_replay(["refuse", "refuse", "refuse", recovery, "up"]))
    failover = ("federated_failover", "a", 2)
    restore = ("federated_restore", "a", None)
    cycle = [failover, restore]
    assert [events for _, events in rounds] == [
        [],
        [failover],
        cycle,
        cycle,
        cycle + [failover],
        cycle + [failover],
        cycle * 2,
        cycle * 2,
    ]


def _draw(seed):
    actions = []
    for action in random.Random(seed).choices(list(_ODDS), weights=list(_ODDS.values()), k=50):
        if action == "repeat":
            action = actions[-1] if actions else "up"
        actions.append(action)
    return actions


async def _run_seeds():
    differences = []
    for seed in range(10):
        actions = _draw(seed)
        rounds = await _replay(actions)
        history = {"a": [True, True], "b": [True, True]}
        expected = []
        for index, action in enumerate((*_SETUP, *actions)):
            outcomes = {
                "a": action in ("up", "other", "split"),
                "b": action not in ("both", "other"),
            }
            # Only transitions into and out of a run of misses emit events.
            for name, success in outcomes.items():
                history[name].append(success)
                last = history[name][-3:]
                if last == [True, False, False]:
                    expected.append(("federated_failover", name, 2))
                elif last == [False, False, True]:
                    expected.append(("federated_restore", name, None))

            states, events = rounds[index]
            if states != outcomes or events != expected:
                differences.append((seed, index, action, outcomes, states, expected.copy(), events))
    assert not differences, differences[0]


def test_ten_reconnect_sequences():
    asyncio.run(asyncio.wait_for(_run_seeds(), timeout=30))
