#!/usr/bin/env python3
"""Dependency-free Streamable HTTP MCP client for sandboxed agents.

Usage:
  mcp_client.py list
  mcp_client.py call <tool> ['<json args>'] [--args-file <path|->] [--save-images <dir>]
  mcp_client.py health

Credentials come from environment variables (or matching CLI flags):
  MCP_URL           Full /mcp endpoint (e.g. https://example.trycloudflare.com/mcp)
  MCP_CLIENT_SECRET OAuth client secret (uses MCP_CLIENT_ID, default: repoaccess-client)
  MCP_TOKEN         Optional direct Bearer token (skips OAuth token exchange)
"""
from __future__ import annotations

import argparse
import base64
import dataclasses
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Mapping

DEFAULT_CLIENT_ID = "repoaccess-client"
DEFAULT_PROTOCOL_VERSION = "2025-03-26"
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_USER_AGENT = "RepoAccess-MCP-Client/1.0"
TRANSIENT_HTTP_STATUSES = frozenset({502, 503, 504})
MIME_EXTENSION_MAP = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/gif": "gif",
    "image/webp": "webp",
}


class McpClientError(RuntimeError):
    """Raised when configuration, transport, or protocol handling fails."""


class McpHttpError(McpClientError):
    """Raised for non-2xx HTTP responses with status code and body context."""

    def __init__(self, status: int, url: str, body: str) -> None:
        self.status = status
        self.url = url
        self.body = body
        snippet = body.strip().replace("\n", " ")[:400]
        detail = f": {snippet}" if snippet else ""
        super().__init__(f"HTTP {status} from {url}{detail}")


def normalize_mcp_url(raw_url: str) -> tuple[str, str]:
    """Return normalized (mcp_url, base_url) from a user-provided endpoint URL."""
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        raise McpClientError("MCP_URL cannot be empty.")

    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise McpClientError(f"MCP_URL must be an http(s) URL, got: {raw_url!r}")

    if cleaned.endswith("/mcp"):
        base_url = cleaned[: -len("/mcp")]
        return cleaned, base_url

    base_path = parsed.path.rstrip("/")
    base_url = urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, base_path, "", ""))
    return cleaned, base_url


@dataclasses.dataclass(frozen=True)
class ClientConfig:
    """Immutable connection and credential configuration."""

    mcp_url: str
    client_id: str = DEFAULT_CLIENT_ID
    client_secret: str | None = None
    bearer_token: str | None = None
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    protocol_version: str = DEFAULT_PROTOCOL_VERSION
    retries: int = 1
    client_name: str = "repoaccess-py-client"
    client_version: str = "1.0.0"

    def __post_init__(self) -> None:
        mcp_url, _ = normalize_mcp_url(self.mcp_url)
        object.__setattr__(self, "mcp_url", mcp_url)
        if self.timeout_seconds <= 0:
            raise McpClientError("timeout_seconds must be greater than 0.")
        if self.retries < 0:
            raise McpClientError("retries cannot be negative.")

    def require_auth(self) -> None:
        if not self.bearer_token and not self.client_secret:
            raise McpClientError(
                "Authentication required: set MCP_CLIENT_SECRET (or MCP_TOKEN) or pass --client-secret / --token."
            )

    @property
    def base_url(self) -> str:
        _, base = normalize_mcp_url(self.mcp_url)
        return base

    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        mcp_url: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        bearer_token: str | None = None,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        retries: int = 1,
        require_auth: bool = True,
    ) -> "ClientConfig":
        env = os.environ if environ is None else environ
        resolved_url = mcp_url or env.get("MCP_URL", "")
        if not resolved_url.strip():
            raise McpClientError("MCP_URL is required (set MCP_URL or pass --url).")

        resolved_client_id = client_id or env.get("MCP_CLIENT_ID") or DEFAULT_CLIENT_ID
        resolved_secret = client_secret if client_secret is not None else env.get("MCP_CLIENT_SECRET") or None
        resolved_token = bearer_token if bearer_token is not None else env.get("MCP_TOKEN") or None

        cfg = cls(
            mcp_url=resolved_url,
            client_id=resolved_client_id,
            client_secret=resolved_secret,
            bearer_token=resolved_token,
            timeout_seconds=timeout_seconds,
            retries=retries,
        )
        if require_auth:
            cfg.require_auth()
        return cfg


def parse_sse_messages(body: str) -> list[dict[str, Any]]:
    """Parse complete JSON payloads from a text/event-stream response body."""
    messages: list[dict[str, Any]] = []
    data_lines: list[str] = []

    def flush_event() -> None:
        if not data_lines:
            return
        payload = "\n".join(data_lines).strip()
        data_lines.clear()
        if not payload or payload == "[DONE]":
            return
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise McpClientError(f"Invalid JSON in SSE event: {exc}") from exc
        if isinstance(decoded, dict):
            messages.append(decoded)

    for line in body.splitlines():
        if line == "":
            flush_event()
        elif line.startswith(":"):
            continue
        elif line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            data_lines.append(value)

    flush_event()
    return messages


def parse_mcp_body(
    body: str,
    content_type: str,
    *,
    expected_id: int | None = None,
) -> dict[str, Any] | None:
    """Decode either JSON or SSE MCP HTTP response body."""
    normalized_type = content_type.lower()
    if "text/event-stream" in normalized_type:
        events = parse_sse_messages(body)
        if not events:
            return None
        if expected_id is not None:
            for event in events:
                if event.get("id") == expected_id:
                    return event
        for event in reversed(events):
            if "id" in event:
                return event
        return events[-1]

    if not body.strip():
        return None

    try:
        decoded = json.loads(body)
    except json.JSONDecodeError as exc:
        raise McpClientError(f"Invalid JSON response body: {exc}") from exc

    if not isinstance(decoded, dict):
        raise McpClientError(f"Expected JSON object response, got {type(decoded).__name__}.")
    return decoded


def _http_request(
    method: str,
    url: str,
    *,
    data: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    retries: int = 1,
) -> tuple[int, dict[str, str], str]:
    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)

    attempts = retries + 1
    last_error: Exception | None = None
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                body = resp.read().decode("utf-8", errors="replace")
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                return resp.status, resp_headers, body
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            if exc.code in TRANSIENT_HTTP_STATUSES and attempt + 1 < attempts:
                last_error = McpHttpError(exc.code, url, err_body)
                time.sleep(0.25 * (attempt + 1))
                continue
            raise McpHttpError(exc.code, url, err_body) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(0.25 * (attempt + 1))
                continue
            raise McpClientError(f"Request to {url} failed: {exc}") from exc

    raise McpClientError(f"Request to {url} failed: {last_error}")


def check_health(config: ClientConfig) -> dict[str, Any]:
    """Query the server /health endpoint without creating an MCP session."""
    _, _, body = _http_request(
        "GET",
        f"{config.base_url}/health",
        headers={"Accept": "application/json"},
        timeout_seconds=config.timeout_seconds,
        retries=config.retries,
    )
    try:
        decoded = json.loads(body)
    except json.JSONDecodeError as exc:
        raise McpClientError(f"Invalid JSON from /health: {exc}") from exc
    if not isinstance(decoded, dict):
        raise McpClientError("Unexpected /health response payload.")
    return decoded


class Client:
    """Stateful Streamable HTTP MCP client with OAuth refresh and session recovery."""

    def __init__(self, config: ClientConfig | None = None) -> None:
        self.config = config or ClientConfig.from_env()
        self.config.require_auth()
        self._request_id = 0
        self._access_token: str | None = self.config.bearer_token
        self._session_id: str | None = None
        self.info: dict[str, Any] | None = None
        self.initialize()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _request(
        self,
        method: str,
        url: str,
        *,
        data: bytes | None = None,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], str]:
        return _http_request(
            method,
            url,
            data=data,
            headers=headers,
            timeout_seconds=self.config.timeout_seconds,
            retries=self.config.retries,
        )

    def _fetch_access_token(self) -> str:
        if self.config.bearer_token:
            return self.config.bearer_token
        if not self.config.client_secret:
            raise McpClientError("No OAuth client_secret or bearer_token available.")

        form = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "client_id": self.config.client_id,
                "client_secret": self.config.client_secret,
            }
        ).encode("utf-8")
        _, _, body = self._request(
            "POST",
            f"{self.config.base_url}/oauth/token",
            data=form,
            headers={
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json",
            },
        )
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise McpClientError(f"OAuth token endpoint returned invalid JSON: {exc}") from exc

        token = payload.get("access_token") if isinstance(payload, dict) else None
        if not isinstance(token, str) or not token:
            raise McpClientError(f"OAuth token response missing access_token: {body[:300]}")
        return token

    def _ensure_token(self, force_refresh: bool = False) -> str:
        if force_refresh or not self._access_token:
            self._access_token = self._fetch_access_token()
        return self._access_token

    def _build_mcp_headers(self) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self._ensure_token()}",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        return headers

    def _send_mcp(self, msg: dict[str, Any], expected_id: int | None = None) -> dict[str, Any] | None:
        payload = json.dumps(msg).encode("utf-8")
        _, resp_headers, body = self._request(
            "POST",
            self.config.mcp_url,
            data=payload,
            headers=self._build_mcp_headers(),
        )
        session_id = resp_headers.get("mcp-session-id")
        if session_id:
            self._session_id = session_id
        return parse_mcp_body(body, resp_headers.get("content-type", ""), expected_id=expected_id)

    def initialize(self) -> dict[str, Any] | None:
        """Establish an MCP Streamable HTTP session."""
        self._session_id = None
        self._request_id += 1
        req_id = self._request_id
        init_payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "initialize",
            "params": {
                "protocolVersion": self.config.protocol_version,
                "capabilities": {},
                "clientInfo": {
                    "name": self.config.client_name,
                    "version": self.config.client_version,
                },
            },
        }
        try:
            response = self._send_mcp(init_payload, expected_id=req_id)
        except McpHttpError as exc:
            if exc.status == 401 and self.config.client_secret and not self.config.bearer_token:
                self._ensure_token(force_refresh=True)
                response = self._send_mcp(init_payload, expected_id=req_id)
            else:
                raise

        self.notify("notifications/initialized")
        self.info = response
        return response

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """Send a JSON-RPC notification (no response expected)."""
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self._send_mcp(msg, expected_id=None)

    def rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Send a JSON-RPC request with automatic 401 token refresh and 404 session recovery."""
        self._request_id += 1
        req_id = self._request_id
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}}

        refreshed_token = False
        reinitialized = False
        while True:
            try:
                response = self._send_mcp(msg, expected_id=req_id)
                if response is None:
                    raise McpClientError(f"Empty MCP response for method {method!r}.")
                return response
            except McpHttpError as exc:
                if (
                    exc.status == 401
                    and not refreshed_token
                    and self.config.client_secret
                    and not self.config.bearer_token
                ):
                    refreshed_token = True
                    self._ensure_token(force_refresh=True)
                    continue
                if exc.status == 404 and not reinitialized:
                    reinitialized = True
                    self.initialize()
                    continue
                raise

    def list_tools(self) -> dict[str, Any]:
        return self.rpc("tools/list")

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.rpc("tools/call", {"name": name, "arguments": arguments or {}})

    def health(self) -> dict[str, Any]:
        return check_health(self.config)

    def close(self) -> None:
        """Close the remote MCP session so server memory is released."""
        if not self._session_id or not self._access_token:
            return
        headers = {
            "Authorization": f"Bearer {self._access_token}",
            "Mcp-Session-Id": self._session_id,
        }
        self._session_id = None
        try:
            self._request("DELETE", self.config.mcp_url, headers=headers)
        except McpHttpError as exc:
            if exc.status not in (404, 405):
                raise


def extract_images_from_response(
    response: dict[str, Any],
    output_dir: Path,
    tool_name: str,
) -> dict[str, Any]:
    """Decode any MCP image blocks into files under output_dir and replace inline base64."""
    result = response.get("result")
    if not isinstance(result, dict):
        return response
    content = result.get("content")
    if not isinstance(content, list):
        return response

    safe_prefix = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in tool_name) or "image"
    saved_any = False
    new_content: list[Any] = []

    for index, block in enumerate(content):
        if isinstance(block, dict) and block.get("type") == "image" and isinstance(block.get("data"), str):
            mime_type = str(block.get("mimeType", "application/octet-stream")).lower()
            ext = MIME_EXTENSION_MAP.get(mime_type, "bin")
            raw_bytes = base64.b64decode(block["data"])
            if not saved_any:
                output_dir.mkdir(parents=True, exist_ok=True)
                saved_any = True
            target_path = output_dir / f"{safe_prefix}_{index}.{ext}"
            target_path.write_bytes(raw_bytes)
            sha256 = hashlib.sha256(raw_bytes).hexdigest()
            updated_block = dict(block)
            updated_block["data"] = f"<saved to {target_path} ({len(raw_bytes)} bytes)>"
            updated_block["saved_path"] = str(target_path)
            updated_block["bytes"] = len(raw_bytes)
            updated_block["sha256"] = sha256
            new_content.append(updated_block)
        else:
            new_content.append(block)

    updated_response = dict(response)
    updated_result = dict(result)
    updated_result["content"] = new_content
    updated_response["result"] = updated_result
    return updated_response


def _load_call_arguments(raw_json: str | None, args_file: str | None) -> dict[str, Any]:
    if raw_json is not None and args_file is not None:
        raise McpClientError("Pass either inline JSON arguments or --args-file, not both.")

    text = "{}"
    if args_file is not None:
        if args_file == "-":
            text = sys.stdin.read()
        else:
            try:
                text = Path(args_file).read_text(encoding="utf-8")
            except OSError as exc:
                raise McpClientError(f"Unable to read --args-file {args_file!r}: {exc}") from exc
    elif raw_json is not None:
        text = raw_json

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise McpClientError(f"Invalid JSON tool arguments: {exc}") from exc

    if not isinstance(parsed, dict):
        raise McpClientError(f"Tool arguments must be a JSON object, got {type(parsed).__name__}.")
    return parsed


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dependency-free Streamable HTTP MCP client.")
    parser.add_argument("--url", help="MCP endpoint URL (overrides MCP_URL)")
    parser.add_argument("--client-id", help="OAuth client_id (overrides MCP_CLIENT_ID)")
    parser.add_argument("--client-secret", help="OAuth client_secret (overrides MCP_CLIENT_SECRET)")
    parser.add_argument("--token", help="Direct Bearer token (overrides MCP_TOKEN)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="Request timeout in seconds")
    parser.add_argument("--retries", type=int, default=1, help="Retries on transient network/502/503/504 errors")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list", help="List available MCP tools")
    subparsers.add_parser("health", help="Query server /health endpoint")

    call_parser = subparsers.add_parser("call", help="Call an MCP tool")
    call_parser.add_argument("tool", help="Tool name to invoke")
    call_parser.add_argument("arguments", nargs="?", default=None, help="JSON object string of tool arguments")
    call_parser.add_argument("--args-file", help="Path to JSON arguments file, or '-' for stdin")
    call_parser.add_argument("--save-images", help="Directory to save decoded image blocks into")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        config = ClientConfig.from_env(
            mcp_url=args.url,
            client_id=args.client_id,
            client_secret=args.client_secret,
            bearer_token=args.token,
            timeout_seconds=args.timeout,
            retries=args.retries,
            require_auth=args.command != "health",
        )

        if args.command == "health":
            payload = check_health(config)
            print(json.dumps(payload, indent=2))
            return 0

        if args.command == "list":
            with Client(config) as client:
                response = client.list_tools()
        else:
            tool_args = _load_call_arguments(args.arguments, args.args_file)
            with Client(config) as client:
                response = client.call_tool(args.tool, tool_args)
            if args.save_images:
                response = extract_images_from_response(response, Path(args.save_images), args.tool)

        print(json.dumps(response, indent=2))
        if "error" in response:
            return 1
        result = response.get("result")
        if isinstance(result, dict) and result.get("isError"):
            return 1
        return 0
    except McpClientError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
