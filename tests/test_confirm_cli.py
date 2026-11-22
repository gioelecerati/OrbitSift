"""orbitsift confirm on the command line: --dry-run --json plans without a request, exit codes."""
import json

import numpy as np

from orbitsift import ades, cli, expindex as E, orbit


def _inputs(tmp_path):
    t = np.array([57000.1, 57000.15, 57010.1, 57030.1, 57030.13])
    x0, v0 = np.array([40.0 * np.cos(0.3), 40.0 * np.sin(0.3), 0.3]), np.array([-0.0005, 0.0015, 0.0])
    R, D = orbit.radec(x0[None], v0[None], 2457000.5, *orbit.observer(t, "W84"))
    rows = [ades.row("SYN2", m, r, d, 0.1, 0.1, 22.5, 0.1, "r") for m, r, d in zip(t, R[0], D[0])]
    ades.write(tmp_path / "syn.psv", [(["# version=2017"], rows)])
    mids = [57031.1, 57031.12, 57032.1]
    Rm, Dm = orbit.radec(x0[None], v0[None], 2457000.5, *orbit.observer(np.array(mids), "W84"))
    cx, cy = E.GEOM[20]
    E.write(tmp_path / "exp.csv", E._arrays([E._row(f"c4d_{k}", "DECam", m, 90.0, "r", r - cx / np.cos(np.radians(d)), d - cy, 24.0)
                                             for k, (m, r, d) in enumerate(zip(mids, Rm[0], Dm[0]))]))
    return str(tmp_path / "syn.psv"), str(tmp_path / "exp.csv")


def run(capsys, *argv):
    code = cli.main([*argv, "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert doc["exit_code"] == code
    return code, doc


def test_dry_run_plans_and_sends_nothing(tmp_path, monkeypatch, capsys):
    psv, exp = _inputs(tmp_path)
    monkeypatch.setenv("ORBITSIFT_CONTACT", "Test; test@example.org")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli.net, "fetch", lambda *a, **k: (_ for _ in ()).throw(AssertionError("no request in a dry run")))
    code, doc = run(capsys, "confirm", psv, "--exposures", exp, "--dry-run")
    p = doc["result"]["tracks"]["SYN2"]["plan"]
    assert code == 0 and doc["result"]["verdict"] == "dry_run" and len(p["exposures"]) == 3 and p["testable"]
    assert doc["result"]["tracks"]["SYN2"]["rule_sha256"] == json.loads(open(cli.Path(cli.__file__).parent / "presets" / "confirm_v2.json").read())["rule_sha256"]
    assert not list(tmp_path.glob("*_confirm.json"))


def test_exit_codes(tmp_path, monkeypatch, capsys):
    psv, exp = _inputs(tmp_path)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ORBITSIFT_CONTACT", raising=False)
    monkeypatch.setattr(cli.net, "contact", lambda: "")
    code, doc = run(capsys, "confirm", psv, "--exposures", exp)
    assert code == 2 and "contact" in doc["error"]["message"]                       # no contact: refused
    monkeypatch.setattr(cli.net, "contact", lambda: "Test; test@example.org")
    (tmp_path / "orbitsift.toml").write_text('[confirm]\nrule = {rms_maxx = 0.2}\n')
    code, doc = run(capsys, "confirm", psv, "--exposures", exp, "--dry-run")
    assert code == 2 and "rms_maxx" in doc["error"]["message"]                      # unknown rule key
    (tmp_path / "orbitsift.toml").unlink()
    code, doc = run(capsys, "confirm", psv)
    assert code == 2 and "exposure table" in doc["error"]["message"]
