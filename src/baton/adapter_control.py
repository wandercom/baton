"""Adapter control API.

A small HTTP server on each adapter's management port exposing
/health, /metrics, /status endpoints.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from collections.abc import Awaitable, Callable
from typing import Protocol

from baton.adapter import Adapter
from baton.schemas import SecurityConfig

logger = logging.getLogger(__name__)


class ControlAuthorizer(Protocol):
    """Authorization decision boundary for management API requests."""

    def authorize(self, headers: dict[str, str]) -> bool:
        """Return whether the request is authorized."""
        ...


class EnvironmentBearerAuthorizer:
    """Production bearer-token authorizer loaded from runtime configuration."""

    def __init__(self, expected_token: str):
        self._expected_token = expected_token

    def authorize(self, headers: dict[str, str]) -> bool:
        auth_value = headers.get("authorization", "")
        return auth_value.startswith("Bearer ") and hmac.compare_digest(
            auth_value[7:], self._expected_token
        )


class AdapterControlServer:
    """Management HTTP server for a single adapter."""

    def __init__(
        self,
        adapter: Adapter,
        security: SecurityConfig | None = None,
        authorizer: ControlAuthorizer | None = None,
        owner_route: Callable[[str, str, dict], Awaitable[None]] | None = None,
    ):
        self._adapter = adapter
        self._owner_route = owner_route
        self._server: asyncio.Server | None = None
        self.tls_cert = ""
        self._security = security
        self._auth_required = False
        self._authorizer = authorizer
        self._service_events: list[dict] = []
        if security and security.control.auth:
            self._auth_required = True
            if self._authorizer is None and security.control.token_env:
                runtime_token = os.environ.get(security.control.token_env)
                if runtime_token:
                    self._authorizer = EnvironmentBearerAuthorizer(runtime_token)
            if self._authorizer is None:
                logger.warning(
                    f"Auth enabled but token not found (env: {security.control.token_env}). "
                    "All control API requests will be rejected."
                )

    @property
    def is_running(self) -> bool:
        return self._server is not None and self._server.is_serving()

    async def start(self) -> None:
        """Start the control server on the adapter's management port."""
        node = self._adapter.node
        ssl_ctx = None
        if self._security and self._security.tls.mode in ("circuit", "full"):
            from pathlib import Path as _Path
            cert = _Path(self._security.tls.cert) if self._security.tls.cert else None
            key = _Path(self._security.tls.key) if self._security.tls.key else None
            if cert and key and cert.exists() and key.exists():
                import ssl
                ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
                ssl_ctx.load_cert_chain(str(cert), str(key))
                self.tls_cert = str(cert.resolve())
        self._server = await asyncio.start_server(
            self._handle, node.host, node.management_port,
            ssl=ssl_ctx,
        )
        logger.info(
            f"Control [{node.name}] listening on "
            f"{node.host}:{node.management_port}"
        )

    async def stop(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Handle an incoming HTTP request to the control API."""
        try:
            request_line = await asyncio.wait_for(
                reader.readline(), timeout=5.0
            )
            if not request_line:
                writer.close()
                return

            # Read and accumulate headers
            headers: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if line in (b"\r\n", b"\n", b""):
                    break
                decoded = line.decode("ascii", errors="replace").strip()
                if ":" in decoded:
                    key, val = decoded.split(":", 1)
                    headers[key.strip().lower()] = val.strip()

            content_length = int(headers.get("content-length", "0"))
            request_body = b""
            if content_length > 0:
                request_body = await asyncio.wait_for(
                    reader.readexactly(content_length), timeout=5.0
                )

            parts = request_line.decode("ascii", errors="replace").strip().split()
            method = parts[0] if parts else ""
            path = parts[1] if len(parts) > 1 else ""

            # Auth check (fail-closed: if auth required but no authorizer exists, reject all)
            if self._auth_required:
                if self._authorizer is None:
                    self._write_response(writer, 503, json.dumps({"error": "auth misconfigured"}))
                    await writer.drain()
                    writer.close()
                    return
                if not self._authorizer.authorize(headers):
                    self._write_response(writer, 401, json.dumps({"error": "unauthorized"}))
                    await writer.drain()
                    writer.close()
                    return

            if method == "GET" and path == "/health":
                body = await self._handle_health()
            elif method == "GET" and path == "/metrics":
                body = self._handle_metrics()
            elif method == "GET" and path == "/status":
                body = self._handle_status()
            elif method == "GET" and path == "/routing":
                body = self._handle_routing()
            elif method == "GET" and path == "/taint":
                body = self._handle_taint()
            elif method == "POST" and path == "/events":
                body = self._handle_event(request_body)
                self._write_response(writer, 201, body)
                await writer.drain()
                writer.close()
                return
            elif method == "POST" and path == "/backend":
                status, body = self._handle_set_backend(request_body)
                self._write_response(writer, status, body)
                await writer.drain()
                writer.close()
                return
            elif method == "POST" and self._owner_route and path in (
                "/routing/set", "/routing/clear", "/routing/apply",
            ):
                try:
                    await self._owner_route(self._adapter.node.name, path, json.loads(request_body))
                    body = json.dumps({"ok": True})
                except (ValueError, RuntimeError) as exc:
                    status = 423 if isinstance(exc, RuntimeError) else 400
                    self._write_response(writer, status, json.dumps({"error": str(exc)}))
                    await writer.drain()
                    return
            elif method == "POST" and path == "/routing":
                status, body = self._handle_set_routing(request_body)
                self._write_response(writer, status, body)
                await writer.drain()
                writer.close()
                return
            else:
                body = json.dumps({"error": "not found"})
                self._write_response(writer, 404, body)
                await writer.drain()
                writer.close()
                return

            self._write_response(writer, 200, body)
            await writer.drain()
        except Exception as e:
            logger.debug(f"Control API error: {e}")
        finally:
            writer.close()

    async def _handle_health(self) -> str:
        health = await self._adapter.health_check()
        return json.dumps({
            "node": health.node_name,
            "verdict": str(health.verdict),
            "latency_ms": health.latency_ms,
            "detail": health.detail,
        })

    def _handle_metrics(self) -> str:
        m = self._adapter.metrics
        return json.dumps({
            "requests_total": m.requests_total,
            "requests_failed": m.requests_failed,
            "bytes_forwarded": m.bytes_forwarded,
            "last_latency_ms": m.last_latency_ms,
            "status_2xx": m.status_2xx,
            "status_3xx": m.status_3xx,
            "status_4xx": m.status_4xx,
            "status_5xx": m.status_5xx,
            "active_connections": m.active_connections,
            "latency_p50": m.p50(),
            "latency_p95": m.p95(),
            "latency_p99": m.p99(),
        })

    def _handle_status(self) -> str:
        node = self._adapter.node
        backend = self._adapter.backend
        routing = self._adapter.routing
        result = {
            "node": node.name,
            "listening": f"{node.host}:{node.port}",
            "mode": str(node.proxy_mode),
            "backend": f"{backend.host}:{backend.port}" if backend.is_configured else None,
            "running": self._adapter.is_running,
        }
        if routing:
            result["routing_strategy"] = str(routing.strategy)
            result["routing_locked"] = routing.locked
        return json.dumps(result)

    def _handle_routing(self) -> str:
        routing = self._adapter.routing
        if routing is None:
            backend = self._adapter.backend
            return json.dumps({
                "strategy": "single",
                "backend": f"{backend.host}:{backend.port}" if backend.is_configured else None,
            })
        return json.dumps(routing.model_dump())

    def _handle_taint(self) -> str:
        violations = self._adapter.drain_taint_violations()
        return json.dumps({
            "violations": [v.to_dict() for v in violations],
            "count": len(violations),
        })

    def _handle_set_backend(self, request_body: bytes) -> tuple[int, str]:
        """Handle POST /backend: point this adapter at a new backend.

        Body: {"host": "...", "port": N}. Returns 423 if routing is locked.
        """
        from baton.adapter import BackendTarget

        try:
            data = json.loads(request_body)
        except (json.JSONDecodeError, ValueError):
            return 400, json.dumps({"error": "invalid JSON"})

        host = data.get("host")
        port = data.get("port")
        if not isinstance(host, str) or not host:
            return 400, json.dumps({"error": "host (non-empty str) required"})
        if not isinstance(port, int) or port <= 0 or port > 65535:
            return 400, json.dumps({"error": "port (1..65535) required"})

        try:
            self._adapter.set_backend(BackendTarget(host=host, port=port))
        except RuntimeError as e:
            return 423, json.dumps({"error": str(e)})

        backend = self._adapter.backend
        return 200, json.dumps({
            "node": self._adapter.node.name,
            "backend": {"host": backend.host, "port": backend.port},
        })

    def _handle_set_routing(self, request_body: bytes) -> tuple[int, str]:
        """Handle POST /routing: set routing config for this adapter.

        Body: a serialised RoutingConfig. Returns 423 if routing is locked.
        """
        from baton.schemas import RoutingConfig

        try:
            data = json.loads(request_body)
        except (json.JSONDecodeError, ValueError):
            return 400, json.dumps({"error": "invalid JSON"})

        try:
            config = RoutingConfig.model_validate(data)
        except Exception as e:
            return 400, json.dumps({"error": str(e)})

        try:
            self._adapter.set_routing(config)
        except RuntimeError as e:
            return 423, json.dumps({"error": str(e)})

        return 200, json.dumps({"ok": True, "node": self._adapter.node.name})

    def _handle_event(self, request_body: bytes) -> str:
        """Handle POST /events: accept a service event and buffer it."""
        from datetime import datetime, timezone

        try:
            data = json.loads(request_body)
        except (json.JSONDecodeError, ValueError):
            return json.dumps({"error": "invalid JSON"})

        event_type = data.get("type", "")
        message = data.get("message", "")
        if not isinstance(event_type, str) or not event_type:
            return json.dumps({"error": "missing required field: type"})
        if not isinstance(message, str):
            return json.dumps({"error": "missing required field: message"})

        event = {
            "node_name": self._adapter.node.name,
            "type": event_type,
            "message": message,
            "severity": data.get("severity", "info"),
            "data": data.get("data", {}),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self._service_events.append(event)
        return json.dumps(event)

    def drain_service_events(self) -> list[dict]:
        """Return and clear all buffered service events."""
        events = list(self._service_events)
        self._service_events.clear()
        return events

    @staticmethod
    def _write_response(writer: asyncio.StreamWriter, status: int, body: str) -> None:
        reason = {
            200: "OK",
            201: "Created",
            400: "Bad Request",
            401: "Unauthorized",
            404: "Not Found",
            423: "Locked",
            500: "Internal Server Error",
            503: "Service Unavailable",
        }.get(status, "Unknown")
        body_bytes = body.encode("utf-8")
        writer.write(
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body_bytes)}\r\n"
            f"Connection: close\r\n"
            f"\r\n".encode("ascii")
        )
        writer.write(body_bytes)
