#!/usr/bin/env python3
"""Tiny dependency-free MCP (streamable HTTP) client for the remote dev machine.
Usage: mcp_client.py list | call <tool> '<json args>'
Credentials come from env: MCP_URL, MCP_CLIENT_ID, MCP_CLIENT_SECRET (never committed)."""
import json, os, sys, urllib.request, urllib.parse

URL = os.environ["MCP_URL"]
BASE = URL.rsplit("/mcp", 1)[0]

def post(url, data, headers):
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    return urllib.request.urlopen(req, timeout=120)

def token():
    d = urllib.parse.urlencode({"grant_type": "client_credentials",
        "client_id": os.environ["MCP_CLIENT_ID"],
        "client_secret": os.environ["MCP_CLIENT_SECRET"]}).encode()
    return json.load(post(BASE + "/oauth/token", d, {}))["access_token"]

def parse(resp):
    body = resp.read().decode()
    if "text/event-stream" in resp.headers.get("content-type", ""):
        for line in body.splitlines():
            if line.startswith("data:"):
                return json.loads(line[5:].strip())
        return None
    return json.loads(body) if body.strip() else None

class Client:
    def __init__(self):
        self.h = {"Authorization": "Bearer " + token(), "Content-Type": "application/json",
                  "Accept": "application/json, text/event-stream"}
        self.n = 0
        r = self.rpc("initialize", {"protocolVersion": "2025-03-26", "capabilities": {},
                     "clientInfo": {"name": "hh-agent", "version": "0.1"}})
        self.notify("notifications/initialized")
        self.info = r
    def _send(self, msg):
        resp = post(URL, json.dumps(msg).encode(), self.h)
        sid = resp.headers.get("mcp-session-id")
        if sid: self.h["Mcp-Session-Id"] = sid
        return parse(resp)
    def rpc(self, method, params=None):
        self.n += 1
        return self._send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}})
    def notify(self, method):
        try: self._send({"jsonrpc": "2.0", "method": method})
        except Exception: pass

if __name__ == "__main__":
    c = Client()
    if sys.argv[1] == "list":
        print(json.dumps(c.rpc("tools/list"), indent=1))
    else:
        print(json.dumps(c.rpc("tools/call", {"name": sys.argv[2], "arguments": json.loads(sys.argv[3] if len(sys.argv) > 3 else "{}")}), indent=1))
