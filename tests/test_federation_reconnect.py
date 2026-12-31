"""Federation recovery over fragmented, in-memory HTTP streams."""

from __future__ import annotations

import asyncio
import gzip
import random
import zlib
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


_STATUS = b"HTTP/1.1 "
_OK = _STATUS + b"200 OK\r\nContent-Type: application/json\r\n"
_CLOSE = b"Connection: close\r\n\r\n"
_ACK = b'{"ok": true}'
_CHUNK_HEADER = _OK + b"Transfer-Encoding: chunked\r\n" + _CLOSE
_CHUNKED = _CHUNK_HEADER + b"c\r\n" + _ACK + b"\r\n0\r\n\r\n"


def _response(body, headers=b""):
    return _OK + headers + f"Content-Length: {len(body)}\r\n".encode() + _CLOSE + body


_SUCCESS = _response(_ACK)
_SPLIT = (_STATUS, _SUCCESS[len(_STATUS):])


def _split_body(reply):
    headers, body = reply.split(b"\r\n\r\n", 1)
    return headers + b"\r\n\r\n", body


def _fragments(reply):
    return tuple(reply[i:i + 1] for i in range(len(reply)))


class _Reader(asyncio.StreamReader):
    """Supply the next delivery only when a read actually needs more bytes."""

    def __init__(self, reply, end):
        super().__init__()
        self.parts = list(reply if isinstance(reply, tuple) else (reply,))
        self.end = end
        self.overread = False

    async def _wait_for_data(self, func_name):
        await asyncio.sleep(0)
        if self.parts:
            part = self.parts.pop(0)
            if part is TimeoutError:
                raise TimeoutError
            if callable(part):
                await part()
                return
            self.feed_data(part)
            if not self.parts and self.end == "buffered-reset":
                self.set_exception(ConnectionResetError())
        elif self.end == "eof":
            self.feed_eof()
        else:
            self.overread = True
            if self.end == "reset":
                raise ConnectionResetError
            raise AssertionError("read beyond a complete reply with EOF withheld")


def _writer():
    return Mock(drain=AsyncMock(), wait_closed=AsyncMock())


class _Rounds:
    def __init__(self, runner, monkeypatch, names, endpoint):
        self.runner = runner
        local = ClusterIdentity(name="local", api_endpoint="local:9000")
        self.peers = [
            ClusterIdentity(name=name, api_endpoint=endpoint if name == "a" else "b:9000")
            for name in names
        ]
        self.config = FederationConfig(
            enabled=True, identity=local, peers=self.peers,
            heartbeat_timeout_s=2.5, failover_threshold=2,
        )
        server = FederationServer(local, _make_local_state)
        self.manager = FederationManager(self.config, server, _make_local_state)
        self.number = 0
        self.failures = dict.fromkeys(names, 0)
        self.last = dict.fromkeys(names, "")
        self.events = []
        self.pulls = []
        self.gets = []
        self.default = self.nodes("fern")
        monkeypatch.setattr(asyncio, "open_connection", self.connect)
        monkeypatch.setattr("baton.federation._now_iso", lambda: self.now)
        pull = self.manager._pull_peer_state

        async def record_pull(peer):
            result = await pull(peer)
            self.pulls.append(result)
            return result

        monkeypatch.setattr(self.manager, "_pull_peer_state", record_pull)

    def nodes(self, *names):
        adapters = {
            name: AdapterState(
                node_name=name, status=NodeStatus.ACTIVE,
                last_health_verdict=HealthVerdict.HEALTHY,
            )
            for name in names
        }
        state = _make_local_state(adapters=adapters, live_nodes=list(names)) if names else None
        server = FederationServer(self.peers[0], lambda: state)
        writer = _writer()
        self.runner.run(server._handle_nodes(writer))
        return b"".join(call.args[0] for call in writer.write.call_args_list)

    async def connect(self, host, port):
        assert host in self.replies and port == 9000
        is_get = host in self.connected
        self.connected.add(host)
        if is_get:
            self.gets.append(host)
        post, nodes, end = self.replies[host]
        reply = nodes if is_get else post
        if reply is None:
            raise ConnectionRefusedError
        reader = _Reader(reply, end if is_get else self.post_end)
        writer = _writer()
        self.streams.append((reader, writer, is_get))
        return reader, writer

    def step(self, post=None, *, success=False, nodes="default", end="eof",
             post_end="eof", other=(_SUCCESS, True)):
        self.number += 1
        self.now = f"2026-01-01T00:00:{self.number:02d}+00:00"
        self.connected = set()
        self.streams = []
        self.post_end = post_end
        self.replies = {"a": (post, self.default if nodes == "default" else nodes, end)}
        expected = {"a": success}
        if "b" in self.failures:
            self.replies["b"] = (other[0], self.default, "eof")
            expected["b"] = other[1]

        self.runner.run(self.manager._heartbeat_round())
        for reader, writer, is_get in self.streams:
            assert not reader.overread
            request = b"".join(call.args[0] for call in writer.write.call_args_list)
            path = b"GET /federation/nodes " if is_get else b"POST /federation/heartbeat "
            assert request.startswith(path)

        for name, ok in expected.items():
            previous = self.failures[name]
            self.failures[name] = 0 if ok else previous + 1
            if ok:
                self.last[name] = self.now
                if previous >= 2:
                    self.events.append(("federated_restore", name, None))
            elif previous == 1:
                self.events.append(("federated_failover", name, 2))
            state = self.manager.peer_states[name]
            assert state.reachable is ok, (self.number, name)
            assert state.last_heartbeat == self.last[name]
        assert [
            (event["type"], event["peer"], event.get("failures"))
            for event in self.manager.events
        ] == self.events
        return self.manager.peer_states["a"]

    def outage(self):
        self.step()
        self.step()


@pytest.fixture()
def rounds(monkeypatch):
    with asyncio.Runner() as runner:
        # No wall-clock deadlines. Timeout deliveries are scripted like other reads.
        loop = runner.get_loop()
        monkeypatch.setattr(loop, "time", lambda: 100.0)
        monkeypatch.setattr(loop, "call_at", Mock())

        def make(names=("a",), endpoint="a:9000"):
            return _Rounds(runner, monkeypatch, names, endpoint)

        yield make


def _assert_nodes(state, *names):
    assert isinstance(state, PeerState)
    assert state.reachable
    assert state.node_count == len(names)
    assert state.live_nodes == list(names)
    assert state.health_summary == dict.fromkeys(names, "healthy")


def test_split_heartbeat_and_nodes(rounds):
    run = rounds()
    run.outage()
    state = run.step(_SPLIT, success=True, nodes=_split_body(run.default))
    _assert_nodes(state, "fern")


@pytest.mark.parametrize("reply", [
    _CHUNKED,
    (_STATUS, _CHUNKED[len(_STATUS):]),
    _fragments(_CHUNKED),
], ids=["whole", "status", "bytewise"])
def test_chunked_success_clears_streak(rounds, reply):
    run = rounds()
    run.outage()
    run.step(_SUCCESS, success=True)
    run.step(reply, success=True, post_end="held")
    run.step()


@pytest.mark.parametrize("reply", [
    (b"HTTP/1.0 ", b'200 OK\r\nTransfer-Encoding: chunked\r\n\r\nc\r\n{"ok": true}\r\n0\r\n\r\n'),
    _CHUNKED.replace(_STATUS, b"HTTP/1.0 "),
    b"HTTP/1.0 200 OK\r\ntRaNsFeR-EnCoDiNg: identity\r\n\r\n" + _ACK,
    b"HTTP/1.1 103 Early Hints\r\n\r\n" + _CHUNKED.replace(_STATUS, b"HTTP/1.0 "),
    b"HTTP/1.0 100 Continue\r\nTransfer-Encoding: chunked\r\n\r\n" + _SUCCESS,
], ids=["split", "whole", "identity", "after-hints", "interim"])
def test_http10_transfer_encoding_does_not_restore(rounds, reply):
    run = rounds(endpoint="http://a:9000")
    run.outage()
    state = run.step(reply)
    assert run.manager._consecutive_failures["a"] == 3
    assert run.gets == []
    assert state.live_nodes == []


@pytest.mark.parametrize("reply", [
    (_STATUS, b'200 OK\r\nTransfer-Encoding: chunked\r\n\r\nc\r\n{"ok": true}\r\n0\r\n\r\n'),
    b"HTTP/1.1 103 Early Hints\r\n\r\n" + _CHUNKED,
    _SUCCESS.replace(_STATUS, b"HTTP/1.0 "),
    b"HTTP/1.0 200 OK\r\n\r\n" + _ACK,
    _response(zlib.compress(_ACK), b"Content-Encoding: deflate\r\n").replace(_STATUS, b"HTTP/1.0 "),
], ids=["http11-chunked", "after-hints", "http10-length", "http10-close", "http10-deflate"])
def test_valid_relay_framing_restores_peer(rounds, reply):
    run = rounds(endpoint="http://a:9000")
    run.outage()
    _assert_nodes(run.step(reply, success=True), "fern")
    assert run.manager._consecutive_failures["a"] == 0
    assert run.gets == ["a"]


@pytest.mark.parametrize("interim", [
    b"HTTP/1.1 100 Continue\r\nContent-Length: 0\r\n\r\n",
    b"HTTP/1.1 103 Early Hints\r\nTransfer-Encoding: chunked\r\n\r\n",
], ids=["length", "transfer"])
def test_informational_body_framing_does_not_restore(rounds, interim):
    run = rounds(endpoint="http://a:9000")
    run.outage()
    run.step(interim + _CHUNKED)
    assert run.gets == []


def test_http10_transfer_encoding_does_not_replace_cached_nodes(rounds):
    run = rounds(endpoint="http://a:9000")
    _assert_nodes(run.step(_SUCCESS, success=True), "fern")
    nodes = run.nodes("reed").replace(_STATUS, b"HTTP/1.0 ")
    _, body = _split_body(nodes)
    headers = b"HTTP/1.0 200 OK\r\nTransfer-Encoding: identity\r\ntransfer-encoding: , ChUnKeD\r\n\r\n"
    chunks = f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n"
    _assert_nodes(run.step(_SUCCESS, success=True, nodes=(headers, chunks)), "fern")
    assert run.pulls[-1] is None
    _assert_nodes(run.step(_SUCCESS, success=True, nodes=nodes, end="held"), "reed")


@pytest.mark.parametrize("end", ["held", "reset"])
def test_stop_at_declared_length(rounds, end):
    run = rounds()
    run.outage()
    state = run.step(_SUCCESS, success=True, nodes=_split_body(run.nodes("moss")), end=end)
    _assert_nodes(state, "moss")
    for reader, _, _ in run.streams:
        reader.feed_eof()


@pytest.mark.parametrize("chunked", [False, True])
def test_reset_with_complete_frame_already_buffered(rounds, chunked):
    run = rounds()
    run.outage()
    post = _CHUNKED if chunked else _SUCCESS
    nodes = run.nodes("moss")
    if chunked:
        _, body = _split_body(nodes)
        nodes = _CHUNK_HEADER + f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n"
    state = run.step(
        (_STATUS, post[len(_STATUS):]), success=True, post_end="buffered-reset",
        nodes=nodes, end="buffered-reset",
    )
    _assert_nodes(state, "moss")
    _assert_nodes(run.pulls[-1], "moss")


def test_reset_with_header_terminator_and_body_at_limit(rounds, monkeypatch):
    run = rounds()
    headers, body = _split_body(run.nodes("moss"))
    monkeypatch.setattr("baton.federation._MAX_HEADER_BYTES", len(headers))
    monkeypatch.setattr("baton.federation._MAX_BODY_BYTES", len(body))
    nodes = (headers[:-2], headers[-2:] + body)
    state = run.step(_SUCCESS, success=True, nodes=nodes, end="buffered-reset")
    _assert_nodes(state, "moss")


@pytest.mark.parametrize("reply", [_SUCCESS[:-1], _CHUNKED[:-2], _OK + _CLOSE + _ACK])
def test_reset_is_not_a_complete_reply(rounds, reply):
    run = rounds()
    run.step(reply, post_end="buffered-reset")
    assert run.gets == []


@pytest.mark.parametrize("body", [
    b'{"error": "unavailable"}',
    b'{"nodes": {}}',
    b'{"live_nodes": []}',
    b'{"nodes": null, "live_nodes": []}',
    b'{"nodes": [], "live_nodes": null}',
])
def test_invalid_snapshot_preserves_cached_nodes(rounds, body):
    run = rounds()
    _assert_nodes(run.step(_SUCCESS, success=True), "fern")
    state = run.step(_SUCCESS, success=True, nodes=_split_body(_response(body)))
    assert run.pulls[-1] is None
    _assert_nodes(state, "fern")
    _assert_nodes(run.step(_SUCCESS, success=True, nodes=run.nodes()))


def test_transformed_snapshot_but_not_heartbeat(rounds):
    run = rounds(endpoint="http://a:9000")
    status = b"203 Non-Authoritative Information"
    run.step(_SUCCESS.replace(b"200 OK", status))
    assert run.gets == []
    nodes = run.nodes("reed").replace(b"200 OK", status)
    _assert_nodes(run.step(_SUCCESS, success=True, nodes=_split_body(nodes)), "reed")


@pytest.mark.parametrize("reply", [
    _SUCCESS[:-1],
    (_STATUS, _SUCCESS[len(_STATUS):-1]),
], ids=["whole", "split"])
def test_missing_final_byte_does_not_restore(rounds, reply):
    run = rounds()
    run.outage()
    run.step(reply, nodes=None)
    run.step()
    run.step()
    run.step(_SUCCESS, success=True)
    run.step(_SUCCESS, success=True)


@pytest.mark.parametrize("failure", ["half", "timeout", "refused", "status", "short", "json"])
def test_failed_pull_does_not_undo_restore(rounds, failure):
    run = rounds()
    run.outage()
    headers, body = _split_body(run.nodes("moss"))
    reply = {
        "half": (headers, body[:len(body) // 2]),
        "timeout": (headers, TimeoutError),
        "refused": None,
        "status": headers.replace(b"200 OK", b"503 Unavailable") + body,
        "short": _response(body + b" ")[:-1],
        "json": _response(b"{"),
    }[failure]
    state = run.step(_SUCCESS, success=True, nodes=reply)
    assert run.pulls == [None]
    _assert_nodes(state)
    run.step()
    _assert_nodes(run.step(_SUCCESS, success=True, nodes=run.nodes("reed")), "reed")


@pytest.mark.parametrize("fragmented", [True, False])
@pytest.mark.parametrize("count", [0, 1200])
def test_server_state(rounds, count, fragmented):
    run = rounds()
    run.outage()
    names = [f"node-{i:04d}" for i in range(count)]
    reply = run.nodes(*names)
    if count:
        assert len(reply) > 65536
    else:
        assert reply.endswith(b'{"nodes": [], "live_nodes": []}')
    nodes = _split_body(reply) if fragmented else reply
    state = run.step(_SUCCESS, success=True, nodes=nodes)
    assert len(run.pulls) == 1
    _assert_nodes(run.pulls[0], *names)
    _assert_nodes(state, *names)


def test_repeated_outages_are_peer_local(rounds):
    run = rounds(("a", "b"))
    for reply in (None, None, _SPLIT, None, _SPLIT, None, None, None, _SPLIT, _SPLIT):
        run.step(reply, success=reply is not None)


@pytest.mark.parametrize("seed", range(10))
def test_consecutive_failures(rounds, seed):
    run = rounds(("a", "b"))
    rng = random.Random(seed)
    ok = (_SUCCESS, True)
    split = (_SPLIT, True)
    refused = (None, False)
    choices = [
        ok, split, refused, ((TimeoutError,), False), (_SUCCESS[:-1], False),
        (_response(b'{"ok": false}'), False), (_CHUNKED, True),
    ]
    actions = [(refused, ok), (refused, ok), (split, ok), (ok, refused),
               (refused, refused), (refused, refused)]
    while len(actions) < 50:
        if rng.randrange(5) == 0:
            actions.append(actions[-1])
        else:
            actions.append((rng.choice(choices), rng.choice(choices)))
    for (post, success), other in actions:
        run.step(post, success=success, other=other)


@pytest.mark.parametrize("encoding, body", [
    (b"deflate", zlib.compress(_ACK)),
    (b"gzip", gzip.compress(_ACK, mtime=0)),
    (b"identity", _ACK),
], ids=["deflate", "gzip", "identity"])
def test_relay_acknowledgment(rounds, encoding, body):
    run = rounds(endpoint="http://a:9000")
    run.outage()
    reply = _response(body, b"Content-Encoding: " + encoding + b"\r\n")
    state = run.step(reply, success=True)
    assert run.manager._consecutive_failures["a"] == 0
    assert run.gets == ["a"]
    _assert_nodes(state, "fern")


@pytest.mark.parametrize("reply", [
    _response(zlib.compress(_ACK), b"Content-Encoding: , DeFlAtE, ,\r\n"),
    _CHUNKED.replace(b"chunked", b", ChUnKeD,\t,"),
    _CHUNKED.replace(b"chunked", b"identity,\r\nTransfer-Encoding: ,chunked"),
], ids=["content", "transfer", "repeated"])
def test_empty_coding_elements(rounds, reply):
    run = rounds()
    run.outage()
    _assert_nodes(run.step(_fragments(reply), success=True, post_end="held"), "fern")


@pytest.mark.parametrize("reply", [
    _CHUNKED.replace(b"chunked", b"," * 100 + b"chunked"),
    _response(_ACK, b"Content-Encoding: identity" + b"," * 100 + b"\r\n"),
    _CHUNKED.replace(b"chunked", b"chunked, ,gzip"),
    _response(_ACK, b"Transfer-Encoding: , chunked,\r\n"),
], ids=["many-transfer", "many-content", "nonfinal-chunked", "ambiguous"])
def test_invalid_coding_lists(rounds, reply):
    run = rounds()
    run.step(reply)
    assert run.gets == []


@pytest.mark.parametrize("reply", [
    _response(_ACK, b"X-Test: padding\r\n" * 20),
    b"HTTP/1.1 103 Early Hints\r\n\r\n" * 10 + _SUCCESS,
    _CHUNKED[:-2] + b"X-Trailer: padding\r\n" * 20 + b"\r\n",
], ids=["headers", "informational", "trailers"])
def test_aggregate_header_limit(rounds, monkeypatch, reply):
    monkeypatch.setattr("baton.federation._MAX_HEADER_BYTES", 256)
    run = rounds()
    run.step(reply)
    assert run.gets == []


_PADDED = _ACK + b" " * 245


@pytest.mark.parametrize("reply", [
    _response(_PADDED),
    _OK + _CLOSE + _PADDED,
    _CHUNK_HEADER + b"c\r\n" + _ACK + b"\r\nf5\r\n" + b" " * 245 + b"\r\n0\r\n\r\n",
    _response(zlib.compress(_PADDED), b"Content-Encoding: deflate\r\n"),
    _response(gzip.compress(_PADDED, mtime=0), b"Content-Encoding: gzip\r\n"),
], ids=["length", "close", "chunks", "deflate", "gzip"])
def test_wire_and_decoded_body_limits(rounds, monkeypatch, reply):
    monkeypatch.setattr("baton.federation._MAX_BODY_BYTES", 256)
    run = rounds()
    run.step(reply)
    assert run.gets == []
    run.step(_response(_PADDED[:-1]), success=True, post_end="held")


def test_oversized_decoded_snapshot_preserves_cache(rounds, monkeypatch):
    run = rounds()
    _assert_nodes(run.step(_SUCCESS, success=True), "fern")
    monkeypatch.setattr("baton.federation._MAX_BODY_BYTES", 256)
    _, body = _split_body(run.nodes("reed"))
    encoded = gzip.compress(body.ljust(257), mtime=0)
    assert len(encoded) < 256
    nodes = _response(encoded, b"Content-Encoding: gzip\r\n")
    _assert_nodes(run.step(_SUCCESS, success=True, nodes=nodes), "fern")
    assert run.pulls[-1] is None


@pytest.mark.parametrize("headers", [
    _OK + b"Content-Length: 999999999999\r\n" + _CLOSE,
    _CHUNK_HEADER + b"FFFFFFFFFF\r\n",
])
def test_oversized_length_rejected_before_reading_body(rounds, headers):
    run = rounds()
    run.step(headers, post_end="held")
    assert run.gets == []


@pytest.mark.parametrize("reply", [
    pytest.param(_SUCCESS.replace(b"200 OK", b"503 retry in 200"), id="reason"),
    pytest.param(_SUCCESS.replace(b"200 OK", b"2000 OK"), id="status"),
    pytest.param(_SUCCESS.replace(_STATUS, b"OTHER "), id="protocol"),
    pytest.param(_OK, id="no-header-terminator"),
    pytest.param(_response(b""), id="empty"),
    pytest.param(_response(b"{"), id="invalid-json"),
    pytest.param(_response(b"null"), id="null"),
    pytest.param(_response(b"{}"), id="missing-ok"),
    pytest.param(_response(b'{"ok": null}'), id="null-ok"),
    pytest.param(_response(b'{"ok": false}'), id="false"),
    pytest.param(_response(b'{"ok": 1}'), id="integer"),
    pytest.param(_response(b'{"ok": "true"}'), id="string"),
    pytest.param(_response(_ACK + b" ")[:-1], id="valid-json-short-body"),
    pytest.param(_SUCCESS.replace(b": 12", b": -1"), id="negative-length"),
    pytest.param(_SUCCESS.replace(b": 12", b": bad"), id="invalid-length"),
    pytest.param(_response(_ACK, b"Content-Length: 10\r\n"), id="conflicting-lengths"),
    pytest.param(_CHUNKED.replace(b"c\r\n", b"z\r\n"), id="chunk-size"),
    pytest.param(_CHUNKED[:-5], id="missing-zero-chunk"),
    pytest.param(_CHUNKED[:-2] + b"X-Test: done\r\n", id="unfinished-trailers"),
    pytest.param((_OK, TimeoutError), id="header-timeout"),
    pytest.param((_SUCCESS[:-1], TimeoutError), id="body-timeout"),
])
def test_rejected_heartbeat(rounds, reply):
    run = rounds()
    run.outage()
    run.step(reply)
    assert run.gets == []


def test_chunked_nodes_and_trailers(rounds):
    run = rounds()
    _, body = _split_body(run.default)
    chunks = b"".join(
        f"{len(part):X}\r\n".encode() + part + b"\r\n"
        for part in (body[:10], body[10:])
    )
    reply = _CHUNK_HEADER + chunks + b"0\r\nX-Test: done\r\n\r\n"
    state = run.step(_SUCCESS, success=True, nodes=_fragments(reply), end="held")
    _assert_nodes(state, "fern")
    assert not run.streams[-1][0].parts


def test_close_delimited_replies(rounds):
    run = rounds()
    _, body = _split_body(run.default)
    post = (_OK + _CLOSE, _ACK, b" ")
    nodes = (_OK + _CLOSE, body, b" ")
    _assert_nodes(run.step(post, success=True, nodes=nodes), "fern")
    assert all(reader.at_eof() for reader, _, _ in run.streams)


def test_mixed_case_length_and_split_utf8(rounds):
    run = rounds()
    reply = _response('{"message": "é", "ok": true}'.encode())
    reply = reply.replace(b"Content-Length", b"cOnTeNt-LeNgTh")
    run.step(_fragments(reply), success=True, post_end="held")


def test_timeout_after_success_preserves_last_heartbeat(rounds):
    run = rounds()
    run.step(_SUCCESS, success=True)
    loop = run.runner.get_loop()
    loop.call_at.reset_mock()
    run.step((TimeoutError,))
    assert any(
        call.args[0] == loop.time() + run.config.heartbeat_timeout_s
        for call in loop.call_at.call_args_list
    )


@pytest.mark.parametrize("during_get", [False, True])
def test_deadline_cancels_stalled_read_and_closes_writer(rounds, monkeypatch, during_get):
    run = rounds()
    loop = run.runner.get_loop()
    deadlines = []
    cancelled = []

    def schedule(when, callback, *args, **kwargs):
        handle = Mock()
        deadlines.append((when, callback, args, handle))
        return handle

    async def stall():
        for when, callback, args, handle in deadlines:
            if when == loop.time() + run.config.heartbeat_timeout_s and not handle.cancel.called:
                loop.call_soon(callback, *args)
        # Bound the test even if the deadline was cancelled after connecting.
        try:
            await asyncio.sleep(0)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        raise AssertionError("read was not cancelled")

    monkeypatch.setattr(loop, "call_at", schedule)
    if during_get:
        state = run.step(_SUCCESS, success=True, nodes=(run.default[:-1], stall))
        assert run.pulls == [None]
        _assert_nodes(state)
    else:
        run.step((_SUCCESS[:-1], stall))
        assert run.gets == []
    assert cancelled == [True]
    for _, writer, _ in run.streams:
        writer.close.assert_called_once_with()
