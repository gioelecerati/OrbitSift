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


def test_lov_and_known_check_tools(tmp_path):
    """Dry runs only (offline); values that look like options are refused before the CLI runs."""
    from orbitsift import ades, orbit
    X = orbit.state_from_elements(44.0, 0.08, 12.0, 110.0, 60.0, 0.0, 2457450.5)
    am = [57447.1, 57447.12, 57457.1, 57457.12, 57468.1, 57468.12]
    ra, de = orbit.predict(X, 2457450.5, am, "W84")
    psv = tmp_path / "syn.psv"
    ades.write(psv, [(ades.header("J. Smith", ["A. Observer"]), [ades.row("OS0001", m, r, d, 0.1, 0.1, 22.0, 0.1, "r")
                                                                 for m, r, d in zip(am, ra[0], de[0])])])
    r = mcp_server.known_check(str(psv), mpcorb=True, dry_run=True)
    assert r["ok"] and r["command"] == "known-check" and r["result"]["verdict"] == "dry_run"
    assert "MPCORB.DAT.gz" in str(r["result"]["fetch"])
    r = mcp_server.lov_search(str(psv), controls="", verify=True, dry_run=True)
    assert r["ok"] and r["command"] == "lov" and r["result"]["tiles"] > 0
    assert any(i["service"] == "noirlab_archive" for i in r["result"]["fetch"])
    for r in (mcp_server.lov_search(str(psv), controls="-1,2"), mcp_server.lov_search(str(psv), end="--output"),
              mcp_server.known_check(str(psv), trk="--refresh"), mcp_server.known_check("--backend")):
        assert r["exit_code"] == 2 and "may not start with" in r["error"]["message"]
    for r in (mcp_server.lov_search(str(psv), start="--verify"), mcp_server.known_check("--mpcorb")):
        assert r["exit_code"] == 2 and r["error"]["kind"] == "bad_input"     # an option's name as a value: argparse refuses
    assert mcp_server.known_check("missing.psv")["error"]["kind"] == "bad_input"


def test_every_tool_option_is_allowed():
    """An option a tool passes but FLAGS lacks makes that tool always fail (export_ades allow_ids did)."""
    import re
    used = set(re.findall(r'"(--?[a-z][a-z-]*)"', open(mcp_server.__file__).read())) - {"--json", "--dry-run", "-m"}
    assert used <= mcp_server.FLAGS, used - mcp_server.FLAGS
    r = mcp_server.export_ades("missing.json", "out.psv", "J. Smith", "A. Observer", links="0", allow_ids=True)
    assert "may not start with" not in str(r.get("error", ""))


def test_server_lists_tools():
    pytest.importorskip("mcp")
    server = mcp_server.build()
    assert {t.name for t in asyncio.run(server.list_tools())} == {f.__name__ for f in mcp_server.TOOLS}
    assert '"verdict": "listed"' in str(asyncio.run(server.call_tool("list_plugins", {})))
