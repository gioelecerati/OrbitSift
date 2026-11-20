"""Linker cost against detection density on a synthetic Rubin-like tile (docs/RUBIN.md, "Scaling").

    python benchmarks/rubin_scaling.py                      # the table of docs/RUBIN.md (minutes to an hour, 1 core)
    python benchmarks/rubin_scaling.py --densities 30 100 --nights 10 -o out.json

One tile with its margin (1.3 x 1.3 deg), N nights spread over SPAN days, one or two visits per night that cover the
whole tile, D random single-night detections per deg2 per visit and 20 injected movers at 30-80 au (the motion model of
``link.synthetic_movers``; each seen in a visit with probability 0.9, 0.05" astrometric noise). Not real data: the junk
is uniform (no trails, ghosts or star residuals, which are what costs on a real tile) and the movers follow the linker's
own model, so the times are lower bounds for a real tile of that density and the recall says the linker did not break,
not what a survey would find. Each case runs in its own process under a time and an address-space limit (the latter
only where the system enforces RLIMIT_AS); a case that hits one is reported as such, and denser cases of that linker
are skipped.
"""
import argparse
import json
import subprocess
import sys
import time

import numpy as np

BOX = 1.3            # deg: the tile's cell and its 0.15 deg margin
MOVERS = 20


def make(density, nights, span, visits, seed=1):
    """-> (detections as ``catalog.detections``, exposures as ``catalog.exposures``, mover index per detection or -1)."""
    from orbitsift import link
    rng = np.random.default_rng(seed)
    ra0, dec0 = 200.0, -10.0
    day = 61200 + np.sort(rng.choice(np.arange(span), nights, replace=False))
    mjd = np.concatenate([day + 0.2 + 0.021 * v for v in range(visits)])
    mjd.sort()
    _, _, mv = link.synthetic_movers(rng, MOVERS, ra0, dec0, mjd, dist=(30, 80), site="X05")
    ra, dec, t, V, who = [], [], [], [], []
    n = rng.poisson(density * BOX * BOX, len(mjd))
    for k, m in enumerate(mjd):
        ra.append(ra0 + rng.uniform(-BOX / 2, BOX / 2, n[k]) / np.cos(np.radians(dec0)))
        dec.append(dec0 + rng.uniform(-BOX / 2, BOX / 2, n[k]))
        V.append(np.clip(24.2 - rng.exponential(0.5, n[k]), 21.0, None))
        t.append(np.full(n[k], m))
        who.append(np.full(n[k], -1))
    vm = rng.uniform(21.5, 23.5, MOVERS)
    for j, (_, th) in enumerate(mv):
        seen = rng.random(len(mjd)) < 0.9
        a, d = link.from_plane(th[seen] + rng.normal(0, 0.05, (seen.sum(), 2)) * link.AS, ra0, dec0)
        ra.append(a), dec.append(d), t.append(mjd[seen]), V.append(vm[j] + rng.normal(0, 0.1, seen.sum())), who.append(np.full(seen.sum(), j))
    ra, dec, t, V, who = (np.concatenate(x) for x in (ra, dec, t, V, who))
    d = dict(ra=ra, dec=dec, mjd=t, V=V, night=np.floor(t - 0.5).astype(int), id=np.arange(len(ra)).astype(str), ndet=np.ones(len(ra)),
             fwhm=np.full(len(ra), 0.9), flags=np.zeros(len(ra)), bmag=V - 0.17)
    ex = dict(name=np.array([f"v{k}" for k in range(len(mjd))]), mjd=mjd, ra=np.full(len(mjd), ra0), dec=np.full(len(mjd), dec0),
              filt=np.full(len(mjd), "r"), exptime=np.full(len(mjd), 30.0), depth=np.full(len(mjd), 24.5), fwhm=np.full(len(mjd), 0.9),
              nmeas=n.astype(float))
    return d, ex, who


def case(linker, visits, density, nights, span, limit_gb):
    import resource
    if limit_gb:
        try:
            resource.setrlimit(resource.RLIMIT_AS, (int(limit_gb * 2 ** 30), resource.RLIM_INFINITY))
        except (ValueError, OSError):
            pass
    from orbitsift import _native, dense, link, orbit
    d, ex, who = make(density, nights, span, visits)
    orbit.observer(d["mjd"][:1], "X05")              # astropy's one-time set-up stays out of the clock
    t0 = time.time()
    if linker == "link":
        L = link.link_detections(d, 200.0, -10.0, site="X05")
    else:
        L, info = dense.link_tile(d, ex, 200.0, -10.0, "X05")
    sec = time.time() - t0
    found, false = set(), 0
    for l in L:
        w = who[np.array(l["ids"], int)]
        j = np.bincount(w[w >= 0], minlength=MOVERS).argmax() if (w >= 0).any() else -1
        if j >= 0 and (w == j).mean() >= 0.8:
            found.add(int(j))
        elif (w >= 0).mean() < 0.5:
            false += 1
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2 ** 20 if sys.platform == "darwin" else 2 ** 10)
    return dict(rows=len(d["ra"]), seconds=round(sec, 2), rss_mb=round(rss), links=len(L), movers_found=len(found), false_links=false,
                native=bool(_native.lib))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--densities", nargs="+", type=float, default=[30, 100, 300, 1000, 3000, 10000], help="detections per deg2 per visit")
    ap.add_argument("--nights", type=int, default=10)
    ap.add_argument("--span", type=int, default=40, help="days the nights are spread over")
    ap.add_argument("--limit-s", type=float, default=900.0)
    ap.add_argument("--limit-gb", type=float, default=3.0)
    ap.add_argument("-o", "--output", default="rubin_scaling.json")
    ap.add_argument("--case", nargs=3, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.case:
        print(json.dumps(case(a.case[0], int(a.case[1]), float(a.case[2]), a.nights, a.span, a.limit_gb)))
        return
    out = []
    for linker in ("dense", "link"):
        for visits in (2, 1):
            stop = None
            for dns in a.densities:
                r = dict(linker=linker, visits=visits, density=dns, nights=a.nights, span=a.span)
                if stop:
                    r["status"] = f"skipped ({stop} at a lower density)"
                else:
                    try:
                        p = subprocess.run([sys.executable, __file__, "--case", linker, str(visits), str(dns), "--nights", str(a.nights),
                                            "--span", str(a.span), "--limit-gb", str(a.limit_gb)], capture_output=True, text=True, timeout=a.limit_s)
                        if p.returncode == 0:
                            r.update(json.loads(p.stdout.strip().splitlines()[-1]), status="ok")
                        else:
                            stop = "memory limit" if "MemoryError" in p.stderr or "alloc" in p.stderr.lower() else "error"
                            r.update(status=stop, error=p.stderr.strip().splitlines()[-1][:200] if p.stderr.strip() else "")
                    except subprocess.TimeoutExpired:
                        stop = r["status"] = f"time limit ({a.limit_s:g} s)"
                out.append(r)
                print(json.dumps(r), flush=True)
                with open(a.output, "w") as f:
                    json.dump(out, f, indent=1)
    print("\n| linker | visits per night | detections / deg2 / visit | rows | link time [s] | peak memory [MB] | links | movers found (of 20) | "
          "links of junk |\n|---|---|---|---|---|---|---|---|---|")
    for r in out:
        g = lambda k: r.get(k, "-")
        print(f"| {r['linker']} | {r['visits']} | {r['density']:g} | {g('rows')} | {g('seconds') if r['status'] == 'ok' else r['status']} | "
              f"{g('rss_mb')} | {g('links')} | {g('movers_found')} | {g('false_links')} |")


if __name__ == "__main__":
    main()
