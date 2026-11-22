"""Identity replay I9 of `orbitsift confirm`: the known-object check (known.check, fixed) against the survey's known-object
audit of 21 Nov 2026 (private: it reads the survey's folders, prints counts and differences only, and writes nothing into
the repository or the survey). Offline: the audit's MPC files and cached get-obs answers; any network request fails,
except, with --fetch-missing, MPC get-obs by designation for screened pairs the audit never fitted (kept in the
package's own cache, so a second run is offline).
Not part of pytest.

    python benchmarks/confirm_replay_known.py --survey-root S [--findorb FO] [--cases FILE] [--limit N] [--fetch-missing] I9

The decisive fits use Find_Orb (as the audit did): FO defaults to S/findorb/src/find_orb/fo, run with a temporary copy of
S/findorb/home whose environ.dat is the audit's (S/scoperte/known/env_full.txt). --cases names a JSON list of extra
row sets [{"rows": path under S (ADES PSV, or a classified.json entry as "file#name"), "expect": designation,
"rule": "strict"|"loose"|null}] (default S/orbitsift_confirm_plan_20261121/i9_cases.json).
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from orbitsift import ades, external, known, net, orbit  # noqa: E402

ARGS = None
GETOBS = Path.home() / "Library" / "Caches" / "orbitsift" / "known" / "getobs"   # the package's get-obs cache (not the survey's)
NAME = {}                                                   # designation -> MPC name, '(33001) 1997 CU29'


def _offline(tmp):
    """Package cache in a temp dir (the MPC site list linked from the user cache), no network, Find_Orb wrapped."""
    os.environ["ORBITSIFT_CACHE"] = str(tmp / "cache")
    (tmp / "cache").mkdir()
    from orbitsift import config
    real = Path.home() / "Library" / "Caches" / "orbitsift" / "ObsCodes.html"
    if real.exists():
        (tmp / "cache" / "ObsCodes.html").symlink_to(real)

    real_fetch = net.fetch
    net.USER_AGENT = "orbitsift-survey/0.1"
    net.settings["contact"] = ARGS.contact

    def no_net(url, *a, **k):
        if ARGS.fetch_missing and url == known.GET_OBS:            # get-obs by designation of a designated object only
            return real_fetch(url, *a, **k)
        raise net.ServiceError(f"offline replay: refused {url.split('?')[0]}")
    net.fetch = no_net
    assert str(config.cache_dir()) == str(tmp / "cache")
    fo = ARGS.findorb or f"{ARGS.survey_root}/findorb/src/find_orb/fo"
    home = tmp / "home"
    shutil.copytree(f"{ARGS.survey_root}/findorb/home", home, symlinks=True)
    shutil.copy(f"{ARGS.survey_root}/scoperte/known/env_full.txt", home / ".find_orb" / "environ.dat")
    w = tmp / "fo"
    w.write_text(f'#!/bin/sh\nHOME="{home}" exec "{fo}" "$@"\n')
    w.chmod(0o755)
    external.findorb_exe = lambda: str(w)


def _getobs(d):
    """The audit's cached get-obs answer of a designation ([{"ADES_DF": rows}]; files named by the provisional one), else
    the package's own get-obs cache in GETOBS (rows; filled by --fetch-missing, one request per designation)."""
    for f in {d, _prov(d)}:
        f = f.replace(" ", "_") + ".json"
        for p in (f"{ARGS.survey_root}/audit_lessons_20261121/c1/getobs/{f}", f"{ARGS.survey_root}/mpc_cache/getobs/{f}"):
            if os.path.exists(p):
                return json.load(open(p))[0]["ADES_DF"]
    p = GETOBS / (d.replace(" ", "_").replace("/", "_") + ".json")
    if p.exists():
        return json.loads(p.read_text())
    if not ARGS.fetch_missing:
        raise net.ServiceError(f"no cached get-obs for {NAME.get(d, d)} (--fetch-missing asks the MPC by designation)")
    rows = known.get_obs(d)                                        # into the temp cache, then kept in GETOBS
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rows))
    return rows


def _registry():
    """The survey's registry rows (scoperte/known/rows.load, read-only; no bytecode written) -> {id: ades-like rows}."""
    sys.dont_write_bytecode = True
    sys.path.insert(0, f"{ARGS.survey_root}/scoperte/known")
    import rows as RW
    obs, _ = RW.load()
    from astropy.time import Time
    out = {}
    for t, v in obs.items():
        out[t] = sorted([dict(mjd=float(Time(x[3].rstrip("Z"), scale="utc").mjd), ra=float(x[4]), dec=float(x[5]),
                              rmsRA=float(x[6] or 0.15), rmsDec=float(x[7] or 0.15), stn=x[2], astCat=x[8] or "UNK") for x in v],
                        key=lambda r: r["mjd"])
    return out


def _case_rows(spec):
    """Rows of a --cases entry: an ADES PSV, or 'classified.json#name' (det_ra_dec_mjd_V, times as the hand run used)."""
    path, _, name = spec.partition("#")
    path = f"{ARGS.survey_root}/{path}"
    if not name:
        return [r for v in ades.read(path).values() for r in v]
    c = next(x for x in json.load(open(path)) if x["name"] == name)
    return [dict(mjd=m, ra=a, dec=d, rmsRA=0.15, rmsDec=0.15, stn="W84", astCat="Gaia2")
            for a, d, m, _ in sorted(c["det_ra_dec_mjd_V"], key=lambda x: x[2])]


def _check(rows, C):
    arc = orbit.Arc([r["mjd"] for r in rows], [r["ra"] for r in rows], [r["dec"] for r in rows],
                    [max(r["rmsRA"] or 0.15, r["rmsDec"] or 0.15) for r in rows], [r["stn"] for r in rows])
    R = known.check(arc, C, obs_of=_getobs, backend="findorb", our_obs=rows, r_min=5.0, r_max=300.0, log=lambda *a: None)
    return R, {_prov(p["desig"]): p.get("joint", {}).get("rule") for p in R["pairs"] if p["match"]}


def _prov(d):
    """The provisional designation of an MPC object (what the audit's files name): '33001' -> '1997 CU29'."""
    n = NAME.get(d, d)
    return n.split(") ")[-1] if n.startswith("(") else n


def i9():
    """The 19 registry objects that are designated objects found, nothing else; the extra cases found by their rule."""
    S = ARGS.survey_root
    A = f"{S}/audit_lessons_20261121"
    exp = {x["id"]: x["desig"] for x in json.load(open(f"{A}/c1/judge.json"))}
    t = time.time()
    C = known.mpc_orbits([f"{A}/mpc/Distant.txt", f"{A}/mpc/MPCORB.DAT"])
    NAME.update(zip(C["desig"], C["name"]))
    print(f"I9: {len(C['epoch'])} MPC orbits with Q >= 5 AU (audit 29,084), {time.time() - t:.0f} s")
    reg = _registry()
    audit = set(json.load(open(f"{A}/c1/fits_status.json")))                  # the 339 objects of the audit's registry
    ids = sorted(set(reg) & audit)[:ARGS.limit or None]
    print(f"    registry today {len(reg)} objects; the audit's {len(audit)}: {len(set(reg) & audit)} found, "
          f"{sum(len(reg[i]) for i in set(reg) & audit)} rows (audit 5,966); checking {len(ids)}")
    got, err, n_joint = {}, {}, 0
    for k, i in enumerate(ids):
        try:
            R, m = _check(reg[i], C)
        except Exception as e:                                       # reported, never a silent skip
            err[i] = repr(e)[:160]
            continue
        n_joint += sum("joint" in p for p in R["pairs"])
        if m:
            got[i] = m
        if k % 20 == 0:
            print(f"    {k + 1}/{len(ids)} {time.time() - t:.0f} s, matches so far {len(got)}, errors {len(err)}", flush=True)
    want = {i: d for i, d in exp.items() if i in ids}
    hit = {i for i in want if want[i] in got.get(i, {})}
    # matches found after the audit and confirmed independently (outside the repository: they name registry ids)
    f = Path(f"{S}/orbitsift_confirm_plan_20261121/i9_expected_extra.json")
    later = json.loads(f.read_text()) if f.exists() else {}
    extra = {i: m for i, m in got.items() if set(m) - {want.get(i), later.get(i)}}
    for i in sorted(set(later) & set(got)):
        print(f"    expected extra {i} {later[i]} (found after the audit, confirmed independently)")
    print(f"    joint fits {n_joint}; expected {len(want)} matches, got {len(hit)}; extra {len(extra)}; errors {len(err)}")
    for i in sorted(set(want) - hit):
        print(f"    MISSING {i} {want[i]}")
    for i, m in sorted(extra.items()):
        print(f"    EXTRA {i} {m}")
    for i, e in sorted(err.items()):
        print(f"    ERROR {i} {e}")
    ok = hit == set(want) and not extra and not err
    cases = json.load(open(ARGS.cases or f"{S}/orbitsift_confirm_plan_20261121/i9_cases.json"))
    for c in cases:
        try:
            R, m = _check(_case_rows(c["rows"]), C)
            res = f"matches {m}"
            good = c["expect"] in m and (c.get("rule") is None or m[c["expect"]] == c["rule"]) and set(m) == {c["expect"]}
        except Exception as e:
            res, good = repr(e)[:160], False
        print(f"    case {c['expect']} (rule {c.get('rule')}): {res} -> {'ok' if good else 'DIFFERS'}")
        ok &= good
    return ok


TESTS = dict(I9=i9)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--survey-root", required=True)
    ap.add_argument("--findorb", default="")
    ap.add_argument("--cases", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fetch-missing", action="store_true", help="MPC get-obs (by designation) for pairs the audit never fitted")
    ap.add_argument("--contact", default="Gioele Cerati; gioele@cerati.org; https://cerati.org/astronomy.html")
    ap.add_argument("tests", nargs="+", choices=sorted(TESTS))
    ARGS = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="orbitsift-i9-") as d:
        _offline(Path(d))
        res = {t: TESTS[t]() for t in ARGS.tests}
    print("result:", ", ".join(f"{t} {'identical' if ok else 'DIFFERS'}" for t, ok in res.items()))
    sys.exit(0 if all(res.values()) else 1)
