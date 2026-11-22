"""Held-out validation of `orbitsift confirm` on designated objects (PLAN 4.3). Private: it reads the survey's d25 link
list; results go to --out (outside the repository); only designated objects are used.

    python benchmarks/confirm_heldout.py sample --survey-root S --out DIR [--n 60] [--full 20]
    python benchmarks/confirm_heldout.py run --out DIR --half A --worker 1 --expo expo.npz [--mpc Distant.txt]
    python benchmarks/confirm_heldout.py table --out DIR

sample: the d25 links matched to MPC objects, minus the round-1 positives and the round-2 knowns (never measured);
half A if sha1(designation) is even, else B; the first --n of each half in sha1 order; the first --full of those also
get the full chain (row checks, fit, LOSO, known-object check). run: one worker (claims objects by mkdir; worker 2 stops
once any halving happened, so the streams go 2 -> 1). table: the arms per half.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def sample(a):
    S = a.survey_root
    C = [o for o in json.load(open(f"{S}/deslink_d25_20261118/collect/out/real/classified.json")) if "mpc" in o["classes"]]
    k1 = json.load(open(f"{S}/deslink_d25_20261118/forced/key.json"))["key"].values()
    k2 = json.load(open(f"{S}/deslink_d25_20261118/forced2/key.json"))["key"].values()
    used = {k["name"] for k in k1 if k["arm"] == "positive"} | {k["name"] for k in k2 if k["arm"] == "known"}
    rest = [o for o in C if o["name"] not in used]
    h = lambda o: hashlib.sha1(o["designations"][0].encode()).hexdigest()
    out = {}
    for half in "AB":
        L = sorted([o for o in rest if (int(h(o), 16) % 2 == 0) == (half == "A")], key=h)[:a.n]
        out[half] = [dict(name=o["name"], designation=o["designations"][0], nights=o["nights"], full=j < a.full,
                          det=o["det_ra_dec_mjd_V"]) for j, o in enumerate(L)]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump(dict(n_pool=len(rest), n_mpc=len(C), excluded=len(used), halves=out), open(f"{a.out}/sample.json", "w"))
    print(f"{len(C)} MPC links, {len(used)} measured before, pool {len(rest)}: half A {len(out['A'])}, half B {len(out['B'])}")


def run(a):
    from orbitsift import confirm as cf, expindex, extend, images, net
    net.USER_AGENT = "orbitsift-survey/0.1"
    net.settings.update(contact="Gioele Cerati; gioele@cerati.org; https://cerati.org/astronomy.html", max_concurrent=1, log="")
    images.CCD_CACHE = a.ccd_cache
    extend.LS10 = False
    T = expindex.read(a.expo)
    D = Path(a.out)
    for d in ("res", "claim"):
        (D / d).mkdir(parents=True, exist_ok=True)
    objs = json.load(open(D / "sample.json"))["halves"][a.half]
    for o in objs:
        if a.worker == 2 and (D / "HALVED").exists():
            print("worker 2: a halving happened, stop", flush=True)
            break
        try:
            os.mkdir(D / "claim" / f"{a.half}_{o['name']}")
        except FileExistsError:
            continue
        full = o["full"] and not a.stack_only
        try:
            rep = cf.run(o["det"], T, o["name"], twins=4, mpc=[a.mpc] if full and a.mpc else None, check_rows=full, preset="confirm_v1", log=lambda *x: None)
        except Exception as e:                                            # noqa: BLE001 - recorded, the run goes on
            rep = dict(verdict="error", error=repr(e)[:300])
        rep = {k: v for k, v in rep.items() if k not in ("measurements",)}
        rep.update(half=a.half, designation=o["designation"], full=full)
        net.save(D / "res" / f"{a.half}_{o['name']}.json", json.dumps(rep, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
        if net.EVENTS:
            (D / "HALVED").write_text(json.dumps(net.EVENTS))
        f = (rep.get("stack") or {}).get("features", {})
        print(a.half, o["name"], rep.get("verdict"), rep.get("tier"), "snr", f.get("snr_tot"), "nights", f.get("nights"),
              "twins", [t["passed"] for t in rep.get("twins", [])], "req", sum((rep.get("requests") or {}).values()), flush=True)


def table(a):
    D = Path(a.out)
    for half in "AB":
        R = [json.load(open(p)) for p in sorted((D / "res").glob(f"{half}_*.json"))]
        if not R:
            continue
        st = [r for r in R if r.get("stack")]
        test = [r for r in st if r["stack"]["features"]["nights"] >= 2]
        ok = [r for r in test if r["stack"]["rule"]["passed"]]
        tw = [t for r in st for t in r.get("twins", []) if t["testable"]]
        nul = [r["stack"]["rule"] for r in st]
        n_t = len(tw)
        up = 1 - 0.05 ** (1 / n_t) if n_t and not sum(t["passed"] for t in tw) else None
        print(f"half {half}: {len(R)} objects, errors {sum(r.get('verdict') == 'error' for r in R)}, incomplete "
              f"{sum(not r.get('complete', True) for r in R)}")
        print(f"  stack rule on known objects: {len(ok)}/{len(test)} testable pass ({len(ok)}/{len(st)} of all)")
        print(f"  twins: {sum(t['passed'] for t in tw)}/{n_t} testable pass" + (f" (95 % limit {100 * up:.1f} %)" if up else ""))
        print(f"  null tracks meeting the flux part: {sum(x['null_pass'] for x in nul)}/{sum(x['null_tracks'] for x in nul)}")
        for lo, hi in ((0, 7), (7, 12), (12, 1e9)):
            b = [r for r in test if lo <= np.sqrt(sum(x["snr_pred"] ** 2 for x in r["plan"]["exposures"])) < hi]
            print(f"  predicted total S/N {lo}-{hi:g}: {sum(r['stack']['rule']['passed'] for r in b)}/{len(b)}")
        F = [r for r in R if r.get("full")]
        if F:
            tiers = {}
            for r in F:
                tiers[r.get("tier")] = tiers.get(r.get("tier"), 0) + 1
            kn = sum(str(r.get("verdict", "")).startswith("known:") for r in F)
            print(f"  full chain on {len(F)}: tiers {dict(sorted(tiers.items(), key=str))}; identity known:<designation> {kn}/{len(F)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("sample", "run", "table"))
    ap.add_argument("--survey-root")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--full", type=int, default=20)
    ap.add_argument("--half", choices=("A", "B"))
    ap.add_argument("--worker", type=int, default=1)
    ap.add_argument("--expo")
    ap.add_argument("--mpc")
    ap.add_argument("--ccd-cache", default="")
    ap.add_argument("--stack-only", action="store_true")
    a = ap.parse_args()
    dict(sample=sample, run=run, table=table)[a.action](a)
