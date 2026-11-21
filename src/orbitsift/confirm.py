"""Confirm a candidate on archival images it was never found on (``orbitsift confirm``).

For a track (its rows: ra, dec, UTC mid-exposure MJD, V): an orbit and 400 clones from the rows alone; the exposures
of the local tables (``expindex``) that hold it, decided here; forced PSF photometry and a shift-and-stack on the
exposures the rows never used, with 8 local and 24 null tracks and shifted twins; the rows checked on their own
images; a joint refit, leave-one-opposition-out, the known-object and registry checks; a tiered verdict with frozen
thresholds (``presets/confirm_v1.json``). Only exposure and file ids leave the machine (``net`` strict mode).

The rule is the survey's (PREREG_FORCED / FORCED2 / STAGE2 / OTHERARCH, INDEP_REG); the scratch code it ports is
named in each function.
"""
import hashlib
import json
import math
import random

import numpy as np
from scipy import ndimage, optimize

from . import expindex, extend, growth, images, net, orbit

PRESET = "confirm_v1"


def load_rule(over=None, name=PRESET):
    """The frozen rule of the preset with single keys overridden -> (rule, preset dict, modified)."""
    p = growth.preset(name)
    r = dict(p["rule"])
    bad = set(over or {}) - set(r)
    if bad:
        raise ValueError(f"unknown [confirm.rule] key(s): {', '.join(sorted(bad))}")
    r.update(over or {})
    return r, p, growth.rule_sha(r) != p["rule_sha256"]


RULE = growth.preset(PRESET)["rule"]


# ---------------------------------------------------------------- orbit, clones, the exposure plan
def start(det, rule=RULE, site="W84", T=None):
    """Orbit and clones from the rows alone (sel.plan_one): det = [[ra, dec, mjd, V or None], ...]. With an exposure
    table T, each row is matched to its exposure: 'mid' (within 1 s of the mid time), 'start' (within 1 s of the start:
    moved to mid, as NSC DR2 rows give the start), else 'unmatched' (kept as given). -> dict."""
    d = np.array(sorted([[r[0], r[1], r[2], np.nan if r[3] is None else r[3]] for r in det], key=lambda r: r[2]), float)
    ra, de, t, V = d[:, 0], d[:, 1], d[:, 2].copy(), d[:, 3]
    tc = []
    if T is not None and len(T["exposure"]):
        mid, half = T["mjd_mid"], T["exptime"] / 172800
        o = np.argsort(mid)
        for i, ti in enumerate(t):
            j = o[np.clip(np.searchsorted(mid[o], [ti - half.max() - 1e-4, ti + 1e-4]), 0, len(o))[0]:
                  np.clip(np.searchsorted(mid[o], ti + half.max() + 1e-4), 0, len(o))]
            dm, ds = np.abs(mid[j] - ti) * 86400, np.abs(mid[j] - half[j] - ti) * 86400
            if len(j) and dm.min() <= 1:
                tc.append(dict(row=i, time_src="mid", exposure=str(T["exposure"][j[dm.argmin()]])))
            elif len(j) and ds.min() <= 1:
                k = j[ds.argmin()]
                t[i] = mid[k]
                tc.append(dict(row=i, time_src="start", moved_s=round(float(half[k] * 86400), 3), exposure=str(T["exposure"][k])))
            else:
                tc.append(dict(row=i, time_src="unmatched"))
    arc = orbit.Arc(t, ra, de, rule["sigma"], site)
    f = orbit.fit(arc, rule["r_min"], rule["r_max"])
    if f is None:
        return dict(arc=arc, orbit=None, used_mjd=t, time_check=tc)
    S = orbit.sample(arc, f, rule["clones"], seed=rule["clone_seed"])
    jd, obs = orbit.observer(t, site)
    p = orbit.kepler(S[:1, :3], S[:1, 3:], jd - f.t0)[0]
    g = 5 * np.log10(np.linalg.norm(p, axis=1) * np.linalg.norm(p - obs, axis=1))
    ok = np.isfinite(V)
    H, flag = (float(np.mean(V[ok] - g[ok])), None) if ok.any() else (float(rule["V_default"] - np.mean(g)), "no magnitudes: V 23.5")
    return dict(arc=arc, orbit=f, S=S, t0=float(f.t0), state=[float(v) for v in S[0]], H=H, H_flag=flag, used_mjd=t,
                fit_rms=float(f.rms), time_check=tc)


def plan(st, T, rule=RULE, have=(), sites=None):
    """The exposure plan, fixed before any fetch (sel.plan_one + sel2.pick): unused exposures with predicted S/N >=
    snr_pred_min and clone extent <= ext95_max (mode P); per night its per_night best; then at most max_exposures,
    exposures of ``have`` (already measured for this orbit) first, then nights round-robin over the oppositions (gap >
    season_gap d; best predicted night S/N first inside one, oppositions in order of their best night). Exposures with
    q99 up to s_q99_max go to search mode (S); larger clouds are listed for ``extend``. Own exposures (a row's) go to
    the row check. -> dict."""
    E = expindex.covered(T, st["S"], st["t0"], st["H"], st["used_mjd"], rule, sites)
    own = [x for x in E if x["arm"] == "own"]
    U = [x for x in E if x["arm"] == "unused" and x["snr_raw"] >= rule["snr_pred_min"]]
    P = [dict(x, mode="P") for x in U if x["ext_raw"] <= rule["ext95_max"]]
    Sx = [dict(x, mode="S") for x in U if x["ext_raw"] > rule["ext95_max"] and x["q99"] <= rule["s_q99_max"]]
    listed = [x for x in U if x["ext_raw"] > rule["ext95_max"] and x["q99"] > rule["s_q99_max"]]
    by = {}
    for x in sorted(P, key=lambda x: -x["snr_pred"]):
        by.setdefault(x["night"], []).append(x)
    by = {n: v[:rule["per_night"]] for n, v in by.items()}
    take = _pick(by, set(have), rule)
    return dict(exposures=take, search=Sx, own=own, listed=listed, n_eligible_exp=sum(len(v) for v in by.values()),
                n_eligible_nights=len(by), testable=len({x["night"] for x in take}) >= rule["testable_nights"])


def _pick(by, have, rule):
    """sel2.pick: exposures already measured first, then nights round-robin over the oppositions."""
    E = [x for n in by for x in by[n]]
    take = [x for x in sorted(E, key=lambda x: x["mid"]) if x["exposure"] in have]
    got = {x["night"] for x in take}
    ns = sorted(by, key=lambda n: -math.hypot(*[x["snr_pred"] for x in by[n]]))
    seas = []
    for n in sorted(by):
        if seas and n - seas[-1][-1] <= rule["season_gap"]:
            seas[-1].append(n)
        else:
            seas.append([n])
    q = [[n for n in ns if n in s and n not in got] for s in seas]
    q.sort(key=lambda l: ns.index(l[0]) if l else 10 ** 9)
    while len(take) < rule["max_exposures"] and any(q):
        for l in q:
            if l and len(take) + len(by[l[0]]) <= rule["max_exposures"]:
                take += by[l.pop(0)]
            elif l:
                l.pop(0)
    return sorted(take, key=lambda x: x["mid"])
