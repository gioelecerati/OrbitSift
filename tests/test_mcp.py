"""The MCP tools are thin wrappers of the CLI's --json mode (the server itself needs the 'mcp' extra)."""
import asyncio

import pytest

from orbitsift import mcp_server


def test_tools_return_cli_json():
    r = mcp_server.list_plugins()
    assert r["schema"] == "orbitsift/1" and r["command"] == "plugins" and r["ok"]
    r = mcp_server.fit_orbit("missing.psv")
    assert r["exit_code"] == 2 and r["error"]["kind"] == "bad_input"
    r = mcp_server.fit_orbit("--version")                              # a value never becomes an option
    assert r["exit_code"] == 2 and "may not start with" in r["error"]["message"]


def test_server_lists_tools():
    pytest.importorskip("mcp")
    server = mcp_server.build()
    assert {t.name for t in asyncio.run(server.list_tools())} == {f.__name__ for f in mcp_server.TOOLS}
    assert '"verdict": "listed"' in str(asyncio.run(server.call_tool("list_plugins", {})))
