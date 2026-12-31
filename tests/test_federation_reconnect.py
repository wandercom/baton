"""Offline heartbeat rounds with fragmented federation HTTP responses."""

from __future__ import annotations

import asyncio
import gzip
import json
import random
from unittest.mock import AsyncMock, Mock

import pytest

from baton.schemas import (
    AdapterState,
    ClusterIdentity,
    FederationConfig,
    HealthVerdict,
    NodeStatus,
    PeerState,
)
from baton.federation import FederationManager, FederationServer
from tests.test_federation import _make_local_state


def _response(body, status=200):
    writer = Mock()
    FederationServer._write_response(writer, status, body)
    return writer.write.call_args.args[0]


ACK = _response('{"ok": true}')
PREFIX = b"HTTP/1.1 "
CHUNK_HEADER = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    b"Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
)
CHUNKED = CHUNK_HEADER + b'c\r\n{"ok": true}\r\n0\r\n\r\n'
CLOSE = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n"
OK = (ACK,)
SPLIT = (PREFIX, ACK[len(PREFIX):])
REFUSED = None
DEFAULT_STATE = (_response('{"nodes": {}, "live_nodes": []}'),)
FAIL = "federated_failover"
RESTORE = "federated_restore"


class _Reader(asyncio.StreamReader):
    """Release one fragment only when a stream operation needs more bytes."""

    def __init__(self, parts, end="eof"):
        super().__init__()
        self.parts = iter(parts)
        self.end = end
        self.past_body = False
        self.feed_data(next(self.parts))

    async def _wait_for_data(self, func_name):
        await asyncio.sleep(0)
        part = next(self.parts, None)
        if part is not None:
            self.feed_data(part)
        elif self.end == "eof":
            self.feed_eof()
        else:
            self.past_body = True
            if self.end == "reset":
                raise ConnectionResetError
            raise TimeoutError


def _writer():
    writer = Mock()
    writer.drain = AsyncMock()
    writer.wait_closed = AsyncMock()
    return writer


async def _nodes(names):
    state = None
    if names:
        state = _make_local_state(
            live_nodes=names,
            adapters={
                name: AdapterState(
                    node_name=name,
                    status=NodeStatus.ACTIVE,
                    last_health_verdict=HealthVerdict.HEALTHY,
                )
                for name in names
            },
        )
    server = FederationServer(ClusterIdentity(name="a", api_endpoint="a:9000"), lambda: state)
    writer = _writer()
    await server._handle_nodes(writer)
    header, body = writer.write.call_args.args[0].split(b"\r\n\r\n", 1)
    return header + b"\r\n\r\n", body


class _Rounds:
    def __init__(self, monkeypatch, names="a", scheme=""):
        identity = ClusterIdentity(name="local", api_endpoint="local:9000")
        peers = [ClusterIdentity(name=name, api_endpoint=f"{scheme}{name}:9000") for name in names]
        config = FederationConfig(
            enabled=True,
            identity=identity,
            peers=peers,
            heartbeat_timeout_s=0.5,
            failover_threshold=2,
        )
        server = FederationServer(identity, lambda: None)
        self.manager = FederationManager(config, server, lambda: None)
        self.names = names
        self.failures = dict.fromkeys(names, 0)
        self.events = []
        self.pulls = []
        pull = self.manager._pull_peer_state

        async def record_pull(peer):
            state = await pull(peer)
            self.pulls.append(state)
            return state

        monkeypatch.setattr(self.manager, "_pull_peer_state", record_pull)
        monkeypatch.setattr(asyncio, "open_connection", self.connect)

    async def connect(self, host, port):
        reply = self.replies[(host, port)].pop(0)
        if reply is REFUSED:
            raise ConnectionRefusedError
        if reply == "timeout":
            raise TimeoutError
        reader = reply if isinstance(reply, asyncio.StreamReader) else _Reader(reply)
        writer = _writer()
        expected = (
            b"POST /federation/heartbeat HTTP/1.1"
            if self.replies[(host, port)] else b"GET /federation/nodes HTTP/1.1"
        )
        self.requests.append((writer, expected))
        return reader, writer

    async def step(self, posts, expected, nodes=DEFAULT_STATE):
        self.requests = []
        self.replies = {(name, 9000): [post, nodes] for name, post in zip(self.names, posts)}
        previous = {name: state.last_heartbeat for name, state in self.manager.peer_states.items()}
        await self.manager._heartbeat_round()
        for writer, request_line in self.requests:
            assert writer.write.call_args.args[0].split(b"\r\n", 1)[0] == request_line
        for name, bit in zip(self.names, expected, strict=True):
            state = self.manager.peer_states[name]
            assert state.reachable is (bit == "1"), name
            if bit == "1":
                assert state.last_heartbeat
                if self.failures[name] >= 2:
                    self.events.append((RESTORE, name, None))
                self.failures[name] = 0
            else:
                assert state.last_heartbeat == previous.get(name, "")
                self.failures[name] += 1
                if self.failures[name] == 2:
                    self.events.append((FAIL, name, 2))
        assert [
            (event["type"], event["peer"], event.get("failures"))
            for event in self.manager.events
        ] == self.events
        return self.manager.peer_states["a"]

    async def outage(self):
        await self.step([REFUSED], "0")
        await self.step([REFUSED], "0")


def _check_nodes(state, names):
    assert isinstance(state, PeerState)
    assert state.cluster_name == "a"
    assert state.node_count == len(names)
    assert state.live_nodes == names
    assert state.health_summary == dict.fromkeys(names, "healthy")


@pytest.mark.parametrize(("reply", "expected"), [
    (ACK, "1"),
    (
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
        b"Content-Encoding: gzip\r\nContent-Length: 32\r\n\r\n"
        + gzip.compress(b'{"ok": true}', mtime=0),
        "1",
    ),
    (ACK.replace(b"200 OK", b"200 O\x00K"), "0"),
])
def test_relay_heartbeat(monkeypatch, reply, expected):
    async def check():
        rounds = _Rounds(monkeypatch, scheme="http://")
        await rounds.outage()
        state = await rounds.step([(reply,)], expected, await _nodes(["fern"]))
        if expected == "1":
            _check_nodes(state, ["fern"])
        else:
            assert not rounds.pulls

    asyncio.run(check())


def test_gzip_state_limit(monkeypatch):
    async def check():
        rounds = _Rounds(monkeypatch, scheme="http://")
        _, body = await _nodes(["fern"])
        compressed = gzip.compress(body + b" " * 256, mtime=0)
        header = CHUNK_HEADER.replace(
            b"Transfer-Encoding:", b"Content-Encoding: gzip\r\nTransfer-Encoding:"
        )
        reply = (header, f"{len(compressed):x}\r\n".encode(), compressed, b"\r\n0\r\n\r\n")
        monkeypatch.setattr("baton.federation._MAX_BODY_BYTES", len(body) + 256)
        state = await rounds.step([OK], "1", reply)
        _check_nodes(state, ["fern"])
        monkeypatch.setattr("baton.federation._MAX_BODY_BYTES", len(body) + 255)
        await rounds.step([OK], "1", reply)
        assert rounds.pulls[-1] is None

    asyncio.run(check())


def test_split_heartbeat_and_nodes(monkeypatch):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        state = await rounds.step([SPLIT], "1", await _nodes(["fern"]))
        _check_nodes(state, ["fern"])

    asyncio.run(check())


@pytest.mark.parametrize("reply", [
    (CHUNKED,),
    (PREFIX, CHUNKED[len(PREFIX):]),
    (
        PREFIX, CHUNK_HEADER[len(PREFIX):] + b"c\r", b'\n{"ok":', b" true}\r", b"\n0\r", b"\n\r", b"\n",
    ),
])
def test_chunked_success_clears_streak(monkeypatch, reply):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        await rounds.step([OK], "1")
        await rounds.step([reply], "1")
        await rounds.step([REFUSED], "0")

    asyncio.run(check())


@pytest.mark.parametrize("end", ["held", "reset"])
def test_complete_state_before_close(monkeypatch, end):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        reader = _Reader(await _nodes(["moss"]), end)
        state = await rounds.step([OK], "1", reader)
        assert not reader.past_body
        _check_nodes(state, ["moss"])
        reader.feed_eof()

    asyncio.run(check())


@pytest.mark.parametrize("reply", [(ACK[:-1],), (PREFIX, ACK[len(PREFIX):-1])])
def test_short_heartbeat_does_not_restore(monkeypatch, reply):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        await rounds.step([reply], "0", REFUSED)
        await rounds.step([REFUSED], "0")
        await rounds.step([REFUSED], "0")
        await rounds.step([OK], "1")
        await rounds.step([OK], "1")

    asyncio.run(check())


def test_interrupted_state_does_not_undo_restore(monkeypatch):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        header, body = await _nodes(["reed"])
        state = await rounds.step([OK], "1", (header, body[:len(body) // 2]))
        _check_nodes(state, [])
        assert rounds.pulls == [None]
        await rounds.step([REFUSED], "0")
        state = await rounds.step([OK], "1", (header, body))
        _check_nodes(state, ["reed"])

    asyncio.run(check())


@pytest.mark.parametrize("count", [0, 1200])
@pytest.mark.parametrize("fragmented", [True, False])
def test_server_state(monkeypatch, count, fragmented):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        names = [f"node-{i:04d}" for i in range(count)]
        header, body = await _nodes(names)
        if count:
            assert len(body) > 65536
        else:
            assert json.loads(body) == {"nodes": [], "live_nodes": []}
        reply = (header, body[:10], body[10:]) if fragmented else (header + body,)
        state = await rounds.step([OK], "1", reply)
        _check_nodes(rounds.pulls[-1], names)
        _check_nodes(state, names)

    asyncio.run(check())


def test_two_outages_are_peer_local(monkeypatch):
    async def check():
        rounds = _Rounds(monkeypatch, "ab")
        for bit in "0010100011":
            await rounds.step([SPLIT if bit == "1" else REFUSED, OK], bit + "1")

    asyncio.run(check())


@pytest.mark.parametrize("seed", range(10))
def test_seeded_heartbeat_rounds(monkeypatch, seed):
    async def check():
        rng = random.Random(seed)
        rounds = _Rounds(monkeypatch, "ab")
        actions = [
            (OK, "1"), (SPLIT, "1"), ((CHUNKED,), "1"),
            (REFUSED, "0"), ("timeout", "0"), ((ACK[:-1],), "0"),
            ((_response('{"ok": false}'),), "0"), ((_response("{}", 400),), "0"),
        ]
        indices = range(len(actions))
        pairs = [(3, 0), (3, 0), (1, 0), (0, 3), (3, 3), (4, 5), (6, 7)]
        while len(pairs) < 50:
            if rng.randrange(5) == 0:
                pairs.append(pairs[-1])
            else:
                pairs.append((rng.choice(indices), rng.choice(indices)))
        for left, right in pairs:
            a, first = actions[left]
            b, second = actions[right]
            await rounds.step([a, b], first + second)

    asyncio.run(check())


@pytest.mark.parametrize("reply", [
    ACK.replace(b"200 OK", b"503 Expected 200"),
    ACK.replace(b"200 OK", b"2000 OK"),
    ACK.replace(b"HTTP/1.1", b"INVALID"),
    _response('{"ok": false}'),
    _response('{"ok": 1}'),
    _response('{"ok": "true"}'),
    _response("{}"),
    _response("[]"),
    _response("invalid"),
    ACK.replace(b"Length: 12", b"Length: invalid"),
    ACK.replace(b"Length: 12", b"Length: 13"),
    CHUNKED[:-5],
    CHUNKED[:-2] + b"X-Relay: relay\r\n",
    CHUNKED.replace(b"\r\nc\r\n", b"\r\nx\r\n"),
])
def test_invalid_heartbeat(monkeypatch, reply):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        await rounds.step([(reply,)], "0", REFUSED)
        assert not rounds.pulls

    asyncio.run(check())


@pytest.mark.parametrize("kind", ["status", "short", "chunk", "json", "refused"])
def test_invalid_state_is_not_published(monkeypatch, kind):
    async def check():
        rounds = _Rounds(monkeypatch)
        header, body = await _nodes(["fern"])
        replies = {
            "status": (header.replace(b"200 OK", b"500 Error"), body),
            "short": (header.replace(str(len(body)).encode(), str(len(body) + 1).encode()), body),
            "chunk": (CHUNK_HEADER, f"{len(body):x}\r\n".encode() + body + b"\r\n"),
            "json": (_response("invalid"),),
            "refused": REFUSED,
        }
        state = await rounds.step([OK], "1", replies[kind])
        _check_nodes(state, [])
        assert rounds.pulls == [None]

    asyncio.run(check())


def test_chunked_trailers_and_multiple_chunks(monkeypatch):
    async def check():
        rounds = _Rounds(monkeypatch)
        _, body = await _nodes(["moss"])
        trailer = b"0\r\nX-Relay: relay\r\n\r\n"
        post = _Reader((CHUNKED[:-5], trailer), "held")
        nodes = _Reader((
            CHUNK_HEADER, b"1\r\n" + body[:1] + b"\r\n",
            f"{len(body) - 1:x}\r\n".encode(), body[1:], b"\r\n", trailer,
        ), "held")
        state = await rounds.step([post], "1", nodes)
        for reader in (post, nodes):
            assert next(reader.parts, None) is None
            assert not reader.past_body
        _check_nodes(state, ["moss"])

    asyncio.run(check())


def test_close_delimited_replies(monkeypatch):
    async def check():
        rounds = _Rounds(monkeypatch)
        _, body = await _nodes(["reed"])
        state = await rounds.step([(CLOSE, b'{"ok":', b" true}")], "1", (CLOSE, body))
        _check_nodes(state, ["reed"])

    asyncio.run(check())


@pytest.mark.parametrize("method", ["post", "get"])
def test_timeout_during_body(monkeypatch, method):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        if method == "post":
            await rounds.step([_Reader((ACK[:-1],), "timeout")], "0", REFUSED)
        else:
            header, body = await _nodes(["reed"])
            state = await rounds.step([OK], "1", _Reader((header, body[:-1]), "timeout"))
            _check_nodes(state, [])
            assert rounds.pulls == [None]

    asyncio.run(check())


def test_complete_heartbeat_before_close(monkeypatch):
    async def check():
        rounds = _Rounds(monkeypatch)
        reader = _Reader((ACK[:-1], ACK[-1:]), "held")
        await rounds.step([reader], "1")
        assert next(reader.parts, None) is None
        assert not reader.past_body
        reader.feed_eof()

    asyncio.run(check())


@pytest.mark.parametrize("method", ["post", "get"])
def test_configured_timeout_cancels_stalled_read(monkeypatch, method):
    async def check():
        rounds = _Rounds(monkeypatch)
        loop = asyncio.get_running_loop()
        clock = Mock(return_value=loop.time())
        monkeypatch.setattr(loop, "time", clock)

        class StalledReader(asyncio.StreamReader):
            cancelled = False

            async def _wait_for_data(self, func_name):
                # Advance the virtual clock past the configured half-second deadline.
                clock.return_value += 0.51
                try:
                    for _ in range(5):
                        await asyncio.sleep(0)
                except asyncio.CancelledError:
                    self.cancelled = True
                    raise
                raise TimeoutError

        reader = StalledReader()
        if method == "post":
            reader.feed_data(ACK[:-1])
            await rounds.step([reader], "0", REFUSED)
        else:
            header, body = await _nodes(["reed"])
            reader.feed_data(header + body[:-1])
            state = await rounds.step([OK], "1", reader)
            _check_nodes(state, [])
        assert reader.cancelled

    asyncio.run(check())


def test_failed_pull_preserves_last_snapshot(monkeypatch):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.step([OK], "1", await _nodes(["fern"]))
        for post in (OK, REFUSED, OK):
            state = await rounds.step([post], "0" if post is REFUSED else "1", REFUSED)
            _check_nodes(state, ["fern"])
        state = await rounds.step([OK], "1", await _nodes([]))
        _check_nodes(state, [])

    asyncio.run(check())


def test_buffered_reset(monkeypatch):
    def reset_reader(data):
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.set_exception(ConnectionResetError())
        return reader

    async def check():
        rounds = _Rounds(monkeypatch)
        header, body = await _nodes(["moss"])
        state = await rounds.step([reset_reader(CHUNKED)], "1", reset_reader(header + body))
        _check_nodes(state, ["moss"])
        await rounds.step([reset_reader(ACK[:-1])], "0")
        await rounds.step([reset_reader(CLOSE + b'{"ok": true}')], "0")

    asyncio.run(check())


def test_reply_limits(monkeypatch):
    async def check():
        rounds = _Rounds(monkeypatch)
        monkeypatch.setattr("baton.federation._MAX_HEADER_BYTES", 256)
        monkeypatch.setattr("baton.federation._MAX_BODY_BYTES", 12)
        await rounds.step([OK], "1")
        await rounds.step([(ACK.replace(b"200 OK", b"200 OK" + b"\r\nX: abc" * 40),)], "0")
        await rounds.step([(_response('{"ok": true} '),)], "0")
        await rounds.step([(CHUNKED[:-5] + b"1\r\n \r\n0\r\n\r\n",)], "0")
        await rounds.step([(CLOSE, b'{"ok": true}', b" ")], "0")

    asyncio.run(check())


@pytest.mark.parametrize(("latency", "expected"), [("NaN", "0"), ("1.5", "1")])
def test_split_ack_latency(monkeypatch, latency, expected):
    async def check():
        rounds = _Rounds(monkeypatch, scheme="http://")
        await rounds.outage()
        reply = _response('{"ok": true, "latency": ' + latency + '}')
        await rounds.step([(PREFIX, reply[len(PREFIX):])], expected, REFUSED)
        assert rounds.manager._consecutive_failures["a"] == (3 if expected == "0" else 0)
        assert rounds.pulls == ([] if expected == "0" else [None])

    asyncio.run(check())


@pytest.mark.parametrize(("extension", "expected"), [
    (b';relay="open', "0"),
    (b';relay="open;closed";flag', "1"),
])
def test_chunk_extension(monkeypatch, extension, expected):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        reply = CHUNKED.replace(b"c\r\n", b"c" + extension + b"\r\n")
        await rounds.step([(reply,)], expected)

    asyncio.run(check())


@pytest.mark.parametrize(("count", "width"), [(1200, 3), (1200, 4), (2000, None)])
def test_small_state_chunks(monkeypatch, count, width):
    async def check():
        rounds = _Rounds(monkeypatch)
        await rounds.outage()
        names = [f"node-{i:04d}" for i in range(count)]
        _, body = await _nodes(names)
        if width is None:
            parts = (s.encode() for s in json.JSONEncoder().iterencode(json.loads(body)))
        else:
            parts = (body[i:i + width] for i in range(0, len(body), width))
        chunks = b"".join(
            f"{len(part):x}\r\n".encode() + part + b"\r\n" for part in parts if part
        )
        state = await rounds.step([OK], "1", (CHUNK_HEADER, chunks, b"0\r\n\r\n"))
        _check_nodes(state, names)

    asyncio.run(check())
