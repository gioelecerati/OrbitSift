"""The confirm fixture bundle: designated objects only, ids and checksums, no image cut-outs (the validator downloads the
CCDs by id).

    python benchmarks/confirm_fixture.py build --heldout DIR --names N1,N2,... -o BUNDLE.json
    python benchmarks/confirm_fixture.py check BUNDLE.json

A bundle: {"designations": [...], "tracks": {designation: {"rows": [[ra, dec, mjd, V], ...], "published": [[ra, dec,
mjd], ...], "exposures": [exposure id, ...]}}}. ``check`` refuses it unless (1) every track is a listed designation,
(2) every row lies within 2" and 120 s of one of that object's published MPC observations, (3) no name or value matches
the survey's private id patterns (no undesignated object can ride along).
"""
import json
import re
import sys

import numpy as np

PRIVATE = re.compile(r"dl_\d|GCT\d|GCTN|d25r_|d25m_|NANSC_|MID_|s6_s\d")


def check(B):
    """-> list of problems (empty = the bundle may ship)."""
    bad = [f"private id pattern: {m}" for m in sorted(set(PRIVATE.findall(json.dumps(B))))]
    D = set(B.get("designations", []))
    for d, t in B.get("tracks", {}).items():
        if d not in D:
            bad.append(f"{d}: not a listed designation")
            continue
        P = np.array(t.get("published") or [[np.nan] * 3], float)
        for r in t["rows"]:
            dt = np.abs(P[:, 2] - r[2]) * 86400
            sep = np.hypot((P[:, 0] - r[0]) * np.cos(np.radians(r[1])), P[:, 1] - r[1]) * 3600
            if not ((dt <= 120) & (sep <= 2.0)).any():
                bad.append(f"{d}: row at MJD {r[2]:.5f} is not a published observation of it")
    return bad


def build(heldout, names, out):
    from orbitsift import known
    S = json.load(open(f"{heldout}/sample.json"))["halves"]
    objs = {o["name"]: o for h in S.values() for o in h}
    B = dict(designations=[], tracks={})
    for n in names:
        o = objs[n]
        d = o["designation"]
        pub = [[r["ra"], r["dec"], r["mjd"]] for r in known.their_rows(known.get_obs(d.split(")")[-1].strip()))]
        res = json.load(open(next(p for p in __import__("glob").glob(f"{heldout}/res/*_{n}.json"))))
        B["designations"].append(d)
        B["tracks"][d] = dict(rows=o["det"], published=pub, exposures=[x["exposure"] for x in res["plan"]["exposures"]])
    bad = check(B)
    if bad:
        raise SystemExit("refused: " + "; ".join(bad[:5]))
    json.dump(B, open(out, "w"))
    print(f"{out}: {len(names)} designated objects")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        bad = check(json.load(open(sys.argv[2])))
        print("\n".join(bad) or "ok")
        sys.exit(1 if bad else 0)
    a = dict(zip(sys.argv[2::2], sys.argv[3::2]))
    build(a["--heldout"], a["--names"].split(","), a["-o"])
