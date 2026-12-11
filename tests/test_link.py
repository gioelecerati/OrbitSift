import numpy as np

from orbitsift import link, orbit

RA0, DEC0 = 20.0, -10.0
MJD = 57000 + np.array([0, 2, 30, 60, 365, 367, 395, 425.0])


def synthetic_field(rng, n_movers=3, n_background=400, noise=0.1):
    """Random single-night detections in ~1 deg^2 on 8 nights over two seasons, plus injected movers.
    Returns the detection table (as catalog.detections makes it) and the true mover label (-1 = noise)."""
    t, E, movers = link.synthetic_movers(rng, n_movers, RA0, DEC0, MJD, dist=(30, 150))
    th, mjd, lab = [], [], []
    for k, m in enumerate(MJD):
        th.append(rng.uniform(-0.009, 0.009, (n_background, 2)))
        th.append(np.array([mv[1][k] + rng.normal(0, noise * link.AS, 2) for mv in movers]))
        mjd += [m] * (n_background + n_movers)
        lab += [-1] * n_background + list(range(n_movers))
    ra, dec = link.from_plane(np.vstack(th), RA0, DEC0)
    mjd = np.array(mjd)
    d = dict(ra=ra, dec=dec, mjd=mjd, V=np.full(len(mjd), 22.0), night=np.floor(mjd - 0.5).astype(int),
             id=np.array([f"obj{k}" for k in range(len(mjd))]))
    return d, np.array(lab), movers


def test_finds_injected_tnos():
    rng = np.random.default_rng(1)
    d, lab, movers = synthetic_field(rng)
    links = link.link_detections(d, RA0, DEC0, sig=0.15, dtmax=40)
    idx = {i: k for k, i in enumerate(d["id"])}
    found = {}
    for l in links:
        labs = lab[[idx[i] for i in l["ids"]]]
        if l["nights"] == 8 and len(set(labs)) == 1 and labs[0] >= 0:
            found[int(labs[0])] = l
    assert sorted(found) == list(range(len(movers)))
    for k, l in found.items():
        assert abs(l["dist_au"] * movers[k][0][4] - 1) < 0.02      # distance from the link fit
        assert l["rms"] < 0.25


def test_plane_round_trip():
    ra, dec = np.array([19.5, 20.3]), np.array([-10.4, -9.6])
    th, _ = link.to_plane(ra, dec, np.array([57000.0, 57000.0]), RA0, DEC0)
    r2, d2 = link.from_plane(th, RA0, DEC0)
    assert np.allclose(r2, ra) and np.allclose(d2, dec)


def test_kepler_test_rejects_chance_links():
    """A real mover passes; chimeras of two movers and a parallax-free straight line do not."""
    t0 = 2457000.5
    a = orbit.state_from_elements(40.0, 0.1, 5.0, 30.0, 60.0, 200.0, t0)
    b = orbit.state_from_elements(44.0, 0.05, 3.0, 25.0, 70.0, 200.3, t0)
    mjd = 57000 + np.array([0, 2, 30, 365, 367, 395.0])
    ra_a, dec_a = orbit.predict(a, t0, mjd)
    ra_b, dec_b = orbit.predict(b, t0, mjd)
    real = orbit.Arc(mjd, ra_a[0], dec_a[0])
    assert orbit.kepler_test(real)["passed"]
    chimera = orbit.Arc(mjd, np.r_[ra_a[0, :3], ra_b[0, 3:]], np.r_[dec_a[0, :3], dec_b[0, 3:]])
    assert not orbit.kepler_test(chimera)["passed"]
    line_ra = ra_a[0, 0] + (mjd - mjd[0]) * 0.002
    line_dec = dec_a[0, 0] + (mjd - mjd[0]) * 0.0007
    assert not orbit.kepler_test(orbit.Arc(mjd, line_ra, line_dec))["passed"]


def test_gate_and_native_candidates_keep_the_links():
    """gate=4 (extension candidates outside the linearised reach are not fitted) and the native candidate search
    (orbitsift_native.NightGrid, when installed) give the same links, bit for bit, as the plain search."""
    from orbitsift import _native
    rng = np.random.default_rng(3)
    d, _, _ = synthetic_field(rng, n_movers=4, n_background=900)
    ref = link.link_detections(d, RA0, DEC0, sig=0.15, dtmax=40)
    assert link.link_detections(d, RA0, DEC0, sig=0.15, dtmax=40, gate=4) == ref
    lib, _native.lib = _native.lib, None
    try:
        assert link.link_detections(d, RA0, DEC0, sig=0.15, dtmax=40) == ref
    finally:
        _native.lib = lib
    chunk, link._PAIRCHUNK = link._PAIRCHUNK, 1.0                  # every night pair in blocks
    try:
        assert link.link_detections(d, RA0, DEC0, sig=0.15, dtmax=40) == ref
    finally:
        link._PAIRCHUNK = chunk


def test_cr_threshold_follows_the_depth_margin():
    """Calibrated cosmic-ray test: ratio 0.468 below margin 0, 0.651 to 0.5, 0.8 above; unknown margin -> lowest."""
    from orbitsift import vet
    ex = dict(mjd=np.array([59000.0]), ra=np.array([10.0]), dec=np.array([0.0]), fwhm=np.array([1.0]),
              filt=np.array(["r"]), depth=np.array([23.5]))
    d = (10.0, 0.0, 59000.0)
    for mag, fw, flagged in ((23.6, 0.47, False), (23.6, 0.46, True), (23.2, 0.66, False), (23.2, 0.64, True),
                             (22.0, 0.79, True), (22.0, 0.81, False), ("", 0.47, False), ("", 0.46, True)):
        assert vet.cr_test(d, fw, ex, 0.8, {"rmag": str(mag)}) is flagged, (mag, fw)
    assert vet.cr_test(d, 0.79, ex, 0.8, {"rmag": "23.6"}, margins=()) is True      # old flat rule


def test_block_tiles_and_merged_rows(monkeypatch):
    from orbitsift import catalog, tiles
    t = tiles.tile(359.5, 10.5)
    b = tiles.block(t)
    assert len(b) == 9 and b[4]["id"] == t["id"] and {x["ra0"] for x in b} == {358, 359, 0}     # RA wraps
    assert len(tiles.block(tiles.tile(10.5, 89.5))) == 6                                         # nothing beyond the pole
    row = lambda i: dict(id=i, ra="0", dec="0", mjd="57000", fwhm="1.5", flags="0", gaia="", ls="", gmag="22", rmag="",
                         imag="", zmag="", ymag="", vrmag="")
    rows = {x["id"]: [row("shared"), row(x["id"])] for x in b}
    rows[b[0]["id"]] = [row(f"dense{k}") for k in range(80000)]                          # a crowded neighbour is left out
    monkeypatch.setattr(catalog, "orphans", lambda box: rows[next(x["id"] for x in b if x["box"] == box)])
    assert sorted(r["id"] for r in catalog.block_orphans(t, b)) == sorted(["shared"] + [x["id"] for x in b[1:]])
    rows[t["id"]] = rows[b[0]["id"]]
    assert catalog.block_orphans(t, b) == []                                              # a crowded centre: nothing


def test_near_mode_finds_8_to_35_au_movers_in_any_direction():
    """The near options (two passes, Earth-curvature seed tolerance, 1.1 x escape speed, core seed mask) link
    synthetic 8-35 AU movers moving in random directions, each on all of its nights and with nothing else."""
    rng = np.random.default_rng(5)
    mjd_n = 57000 + np.array([0, 1, 3, 8, 15, 22, 30, 38.0])
    movers = link.synthetic_movers(rng, 4, RA0, DEC0, mjd_n, dist=(8, 14))[2] + link.synthetic_movers(rng, 4, RA0, DEC0, mjd_n, dist=(14, 35))[2]
    th, mjd, lab = [], [], []
    for k, m in enumerate(mjd_n):
        th += [rng.uniform(-0.03, 0.03, (300, 2)), np.array([mv[1][k] + rng.normal(0, 0.1 * link.AS, 2) for mv in movers])]
        mjd += [m] * (300 + len(movers))
        lab += [-1] * 300 + list(range(len(movers)))
    ra, dec = link.from_plane(np.vstack(th), RA0, DEC0)
    mjd, lab = np.array(mjd), np.array(lab)
    theta, E = link.to_plane(ra, dec, mjd, RA0, DEC0)
    night, t = np.floor(mjd - 0.5).astype(int), mjd - mjd.mean()
    found = {}
    for gmin, gmax, dtmax in ((1 / 14, 1 / 8, 20.0), (1 / 35, 1 / 14, 40.0)):
        for s, p, rms in link.link(theta, t, night, E, gmin=gmin, gmax=gmax, dtmax=dtmax, dgam=2e-3, rcap=900.0, vfac=1.1,
                                   curvature=True, amask=np.ones(len(t), bool), ext_days=3 * dtmax, mag=np.full(len(t), 22.0)):
            m = set(lab[list(s)])
            if len(m) == 1 and -1 not in m:
                k = m.pop()
                found[k] = max(found.get(k, 0), len(s))
    assert found == {k: len(mjd_n) for k in range(len(movers))}


def test_far_mode_links_slow_movers():
    """Preset far (80-1500 AU, seeds within 120 days): synthetic movers at 80-1500 AU on 6 nights over ~110 days are
    linked on all their nights, at the right distance to within 20%."""
    from orbitsift.cli import MODES
    m = MODES["far"]
    rng = np.random.default_rng(2)
    mjd_n = 57000 + np.array([0, 2, 30, 31, 70, 110.0])
    _, _, movers = link.synthetic_movers(rng, 6, RA0, DEC0, mjd_n, dist=(m["dist_min"], m["dist_max"]))
    th, mjd, lab = [], [], []
    for k, mj in enumerate(mjd_n):
        th += [rng.uniform(-0.009, 0.009, (400, 2)), np.array([mv[1][k] + rng.normal(0, 0.1 * link.AS, 2) for mv in movers])]
        mjd += [mj] * (400 + len(movers))
        lab += [-1] * 400 + list(range(len(movers)))
    ra, dec = link.from_plane(np.vstack(th), RA0, DEC0)
    d = dict(ra=ra, dec=dec, mjd=np.array(mjd), V=np.full(len(mjd), 22.0), night=np.floor(np.array(mjd) - 0.5).astype(int),
             id=np.array([str(k) for k in range(len(mjd))]))
    lab = np.array(lab)
    L = link.link_detections(d, RA0, DEC0, dist_min=m["dist_min"], dist_max=m["dist_max"], dtmax=m["dtmax"])
    got = {}
    for l in L:
        s = set(lab[[int(i) for i in l["ids"]]])
        if len(s) == 1 and -1 not in s:
            got[s.pop()] = (l["nights"], l["dist_au"])
    assert sorted(got) == list(range(len(movers)))
    assert all(n == len(mjd_n) and abs(r * movers[k][0][4] - 1) < 0.2 for k, (n, r) in got.items())


def test_multiyear_links_what_season_seeds_miss():
    """Slow movers on scattered nights (no 3 nights within 40 days; 3 within 250): the multiyear passes link them on all
    their nights; the far preset (seeds within 120 days) cannot seed the ones beyond 150 AU."""
    from orbitsift.cli import MODES, _one_per_object
    rng = np.random.default_rng(4)
    mjd_n = 57000 + np.array([0, 90, 200, 365, 370, 600.0])
    movers = link.synthetic_movers(rng, 3, RA0, DEC0, mjd_n, dist=(160, 290))[2]
    th, mjd, lab = [], [], []
    for k, mj in enumerate(mjd_n):
        th += [rng.uniform(-0.009, 0.009, (300, 2)), np.array([mv[1][k] + rng.normal(0, 0.1 * link.AS, 2) for mv in movers])]
        mjd += [mj] * (300 + len(movers))
        lab += [-1] * 300 + list(range(len(movers)))
    ra, dec = link.from_plane(np.vstack(th), RA0, DEC0)
    d = dict(ra=ra, dec=dec, mjd=np.array(mjd), V=np.full(len(mjd), 22.0), night=np.floor(np.array(mjd) - 0.5).astype(int),
             id=np.array([str(k) for k in range(len(mjd))]))
    lab = np.array(lab)

    def found(links):
        got = {}
        for l in links:
            s = set(lab[[int(i) for i in l["ids"]]])
            if len(s) == 1 and -1 not in s:
                got[s.pop()] = l["nights"]
        return got
    multi = _one_per_object([l for r0, r1, dt in MODES["multiyear"]["passes"]
                             for l in link.link_detections(d, RA0, DEC0, dist_min=r0, dist_max=r1, dtmax=dt)])
    far = link.link_detections(d, RA0, DEC0, dist_min=80, dist_max=1500, dtmax=120)
    assert found(multi) == {k: len(mjd_n) for k in range(len(movers))} and found(far) == {}


def test_link_across_ra_zero_is_kept_and_vetted():
    """An arc straddling RA 0/360: its mean position is near RA 0, one tile owns it, the miss test sees its nights."""
    from orbitsift import tiles, vet
    dec0, mjd = -10.5, 57000 + np.array([0, 1, 3, 8, 15, 22, 30.0])
    t = mjd - mjd.mean()
    _, E = link.to_plane(np.zeros(len(mjd)), np.full(len(mjd), dec0), mjd, 0.0, dec0)
    g = 1 / 40
    p = np.array([0, 0, -np.sqrt(orbit.GM_SUN * g) * g, 0, g])
    p[:2] -= link.predict(p, t, E).mean(0)                                 # parallax offset: centre the arc on RA 0
    th = link.predict(p, t, E)
    rng = np.random.default_rng(3)
    th = np.vstack([th, rng.uniform(-0.009, 0.009, (300 * len(mjd), 2))])
    m = np.r_[mjd, np.repeat(mjd, 300)]
    ra, dec = link.from_plane(th, 0.0, dec0)
    assert ra[:7].min() < 0.05 and ra[:7].max() > 359.95                  # the arc does cross RA 0
    d = dict(ra=ra, dec=dec, mjd=m, V=np.full(len(m), 22.0), night=np.floor(m - 0.5).astype(int),
             id=np.array([f"obj{k}" for k in range(len(m))]))
    l = next(l for l in link.link_detections(d, 0.0, dec0, sig=0.15) if set(l["ids"]) == {f"obj{k}" for k in range(7)})
    assert min(l["ra"], 360 - l["ra"]) < 0.1
    assert sum(bool(tiles.in_core(tiles.tile(c, dec0), l["ra"], l["dec"])) for c in (0.5, 359.5)) == 1
    ex = dict(mjd=mjd, ra=np.zeros(7), dec=np.full(7, dec0))
    r = vet.miss_test(l, (d["ra"], d["dec"], d["mjd"]), ex, np.full(7, 24.0), {})
    assert r["exp_nights"] == 7 and r["found_nights"] == 7


def test_dense_block_is_not_searched(monkeypatch, tmp_path, capsys):
    """A centre tile too dense to link is written as not_searched, not as a field with no links."""
    import json
    from orbitsift import catalog, cli
    row = lambda i: dict(id=i, ra="0", dec="0", mjd="57000", fwhm="1.5", flags="0", gaia="", ls="", gmag="22", rmag="",
                         imag="", zmag="", ymag="", vrmag="")
    monkeypatch.setattr(catalog, "orphans", lambda box: [row(f"d{k}") for k in range(80000)])
    monkeypatch.chdir(tmp_path)
    code = cli.main(["link", "--tile", "18.5", "-7.5", "--blocks", "3", "--json"])
    r = json.loads(capsys.readouterr().out)["result"]
    assert r["verdict"] == "not_searched" and r["not_searched"] == "too_dense" and "018-08" in r["tiles_left_out"] and code == 1


def test_mid_times_of_a_two_exposure_object():
    """An NSC object measured on two 300 s exposures has mjd = mean of the starts: it still gets half an exposure."""
    from orbitsift import vet
    ex = dict(mjd=np.array([57000.1, 57000.11]), exptime=np.array([300.0, 300.0]), filt=np.array(["r", "r"]),
              name=np.array(["a", "b"]))
    t = vet.mid_times([[0, 0, 57000.1, 22], [0, 0, 57000.105, 22]], ex)
    assert t[0][1] == "r" and abs((t[1][0] - 57000.105) * 86400 - 150) < 1e-3


def test_static_veto_needs_ten_days(monkeypatch):
    """vet's static test: a slow mover whose own detections 1-4 nights away are other NSC objects within 1" is not
    flagged (all their epochs within static_min_dt = 10 d); a source seen there over two years is, and so is one whose
    epochs may reach 17 d away (mean t+8 d, span 18 d)."""
    from orbitsift import catalog, vet
    det = [(10.0, 5.0, 57000.0 + k, 23.0) for k in (0, 1, 3, 4)]
    link = dict(det=det, ids=["a", "b", "c", "d"])
    own = [dict(id=i, ra=10.0, dec=5.0 + 0.4 / 3600, mjd=57000.0 + k, deltamjd=0.03) for i, k in zip("abcd", (0, 1, 3, 4))]
    own.append(dict(id="ab", ra=10.0, dec=5.0, mjd=57000.5, deltamjd=1.0))      # two of its nights merged in one object
    monkeypatch.setattr(catalog, "objects_near", lambda ra, dec, r: own)
    assert vet.static_test(link) == [False] * 4
    star = own + [dict(id="s", ra=10.0, dec=5.0 + 0.3 / 3600, mjd=57400.0, deltamjd=700.0)]
    monkeypatch.setattr(catalog, "objects_near", lambda ra, dec, r: star)
    assert vet.static_test(link) == [True] * 4
    assert vet.static_test(link, static_min_dt=1000.0) == [False] * 4
    monkeypatch.setattr(catalog, "objects_near", lambda ra, dec, r: own + [dict(id="s", ra=10.0, dec=5.0, mjd=57008.0, deltamjd=18.0)])
    assert vet.static_test(link) == [True] * 4
