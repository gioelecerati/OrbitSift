"""expindex: the table formats the survey has, chip footprints, header mid-exposure times, local coverage."""
import gzip

import numpy as np

from orbitsift import expindex as E, orbit

RULE = dict(colour=dict(g=0.45, r=-0.30, i=-0.60, z=-0.75, Y=-0.80, VR=-0.15), min_exptime=30.0, ccd_margin=15.0,
            row_time_match=60.0, unused_dt=0.45)


def test_reads_the_known_formats(tmp_path):
    (tmp_path / "ext.csv").write_text("Image,MJD,Filter,Exptime,Telescope/Instrument,ra,dec\n"
                                      "c4d_150101_010101_ooi_r,57023.0,r DECam SDSS c0002,90,CTIO-4m/DECam,10.0,-5.0\n")
    (tmp_path / "cfht.csv").write_text("productID,mjd,band,exptime,ra,dec,public\n1790049p,59000.0,r,120,10.0,5.0,1\n")
    with gzip.open(tmp_path / "hsc.csv.gz", "wt") as f:
        f.write("expid,visit,date,mjd_start,mjd_mid,night,band,exptime,ra,dec,lim_mag\n"
                "HSCA00023800,238,2014-03-25,56741.2,56741.21,56741,HSC-r2,150,150.1,2.2,----\n")
    (tmp_path / "nsc.csv").write_text("exposure,mjd,filter,exptime,ra,dec,depth95\nc4d_150101_010101_ooi_g,57023.0,g,90,1,2,23.5\n")
    np.savez(tmp_path / "expo.npz", name=np.array(["c4d_x"]), mid=np.array([57000.5]), ra=np.array([1.0]),
             dec=np.array([2.0]), band=np.array(["z"]), exptime=np.array([90.0]), depth=np.array([23.0]), era=np.array(["nsc"]))
    T = {p: E.read(tmp_path / p) for p in ("ext.csv", "cfht.csv", "hsc.csv.gz", "nsc.csv", "expo.npz")}
    assert T["ext.csv"]["inst"][0] == "DECam" and T["ext.csv"]["band"][0] == "r"
    assert abs(T["ext.csv"]["mjd_mid"][0] - (57023.0 + 45 / 86400)) < 1e-9          # MJD = start -> mid
    assert T["cfht.csv"]["site"][0] == "568" and T["cfht.csv"]["depth_src"][0] == "model"
    assert abs(T["cfht.csv"]["depth"][0] - 24.1) < 1e-9                              # r, 120 s: the model's zero point
    assert T["hsc.csv.gz"]["band"][0] == "r" and T["hsc.csv.gz"]["site"][0] == "T09" and T["hsc.csv.gz"]["mjd_mid"][0] == 56741.21
    assert T["nsc.csv"]["depth"][0] == 23.5 and T["expo.npz"]["mjd_mid"][0] == 57000.5
    both = E.load([tmp_path / "nsc.csv", tmp_path / "nsc.csv", tmp_path / "cfht.csv"])
    assert len(both["exposure"]) == 2                                                # de-duplicated
    E.write(tmp_path / "own.csv.gz", both)
    again = E.read(tmp_path / "own.csv.gz")
    assert list(again["exposure"]) == list(both["exposure"]) and np.allclose(again["mjd_mid"], both["mjd_mid"])


def test_chip_gaps_and_the_dead_ccd():
    cx, cy = E.GEOM[10]
    ra0, dec0 = 30.0, 0.0
    on = E.on_chip("DECam", [ra0 + cx], [dec0 + cy], [ra0], [dec0], [57000.0])
    assert on[0] == 10
    gap = E.on_chip("DECam", [ra0 + cx + E.DECAM_HALF[0] - 5 / 3600], [dec0 + cy], [ra0], [dec0], [57000.0])
    assert gap[0] == -1                                                              # inside the 15" margin
    sx, sy = E.GEOM[1]
    assert E.on_chip("DECam", [ra0 + sx], [dec0 + sy], [ra0], [dec0], [57000.0])[0] == -1     # S30 dead
    assert E.on_chip("DECam", [ra0 + sx], [dec0 + sy], [ra0], [dec0], [58000.0])[0] == 1
    assert E.on_chip("MegaCam", [ra0 + 0.3], [dec0], [ra0], [dec0], [0])[0] == 0
    assert E.on_chip("MegaCam", [ra0 + 0.6], [dec0], [ra0], [dec0], [0])[0] == -1
    assert E.on_chip(np.array(["HSC", "HSC"]), [ra0 + 0.7, ra0 + 0.8], [dec0] * 2, [ra0] * 2, [dec0] * 2, [0] * 2).tolist() == [0, -1]


def test_mid_time_per_instrument():
    m, t, src = E.mid_time({"MJD-OBS": 57000.1, "EXPTIME": 90.0}, "DECam")
    assert abs(m - (57000.1 + 45 / 86400)) < 1e-10 and src == "MJD-OBS+EXPTIME/2"
    # a public MegaCam header (2576158p): the shutter opens 2.4 s after MJD-OBS
    h = {"MJD-OBS": 59231.6456598, "EXPTIME": 60.118, "SHUTOPEN": "2021-01-17T15:29:47.405", "SHUTCLOS": "2021-01-17T15:30:47.497"}
    m, t, src = E.mid_time(h, "MegaCam")
    assert src == "SHUTOPEN/SHUTCLOS" and 2.0 < (m - (h["MJD-OBS"] + t / 172800)) * 86400 < 3.0
    assert "fallback" in E.mid_time({"MJD-OBS": 1.0, "EXPTIME": 2.0, "SHUTOPEN": 0.0}, "MegaCam")[2]
    m, _, src = E.mid_time({"MJD-STR": 57000.0, "MJD-END": 57000.002, "EXPTIME": 150}, "HSC")
    assert abs(m - 57000.001) < 1e-9 and src == "MJD-STR/MJD-END"


def test_coverage_of_a_synthetic_orbit():
    t = np.array([57000.1, 57000.15, 57001.1, 57030.1])
    x0 = np.array([40.0 * np.cos(0.3), 40.0 * np.sin(0.3), 0.3])
    v0 = np.array([-0.0005, 0.0015, 0.0])
    R, D = orbit.radec(x0[None], v0[None], 2457000.5, *orbit.observer(t, "W84"))
    arc = orbit.Arc(t, R[0], D[0], 0.15, "W84")
    o = orbit.fit(arc, 5.0, 300.0)
    S = orbit.sample(arc, o, 50)
    mids = np.array([57000.1, 57000.4, 57002.0, 57010.0])
    R, D = orbit.predict(S[:1], o.t0, mids, "W84")
    cx, cy = E.GEOM[20]
    T = E._arrays([E._row(f"c4d_{k}", "DECam", m, 90.0, "r", r - cx / np.cos(np.radians(d)), d - cy, 30.0)
                   for k, (m, r, d) in enumerate(zip(mids, R[0], D[0]))]
                  + [E._row("c4d_off", "DECam", 57003.0, 90.0, "r", 0.0, 60.0, 30.0)])
    C = E.covered(T, S, o.t0, 5.0, t, RULE)
    assert [c["exposure"] for c in C] == ["c4d_0", "c4d_1", "c4d_2", "c4d_3"]
    assert [c["arm"] for c in C] == ["own", "near", "unused", "unused"]
    assert all(c["snr_pred"] > 3 for c in C) and C[3]["ext95"] > C[2]["ext95"]


def test_old_tables_get_the_cfht_station_by_date(tmp_path):
    """A table written by 0.1.0 holds 568 for MegaCam after 2022-10-04: read back as T14 (also from its sidecar), and
    ades.lint flags 568 rows from that date (the MPC rejects the whole file)."""
    import csv
    from orbitsift import ades
    p = tmp_path / "cfht_010.csv.gz"
    with gzip.open(p, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(E.COLUMNS)
        for e, mid in (("1p", "59855.50000000"), ("2p", "60200.50000000")):
            w.writerow([e, "MegaCam", "568", mid, "120", "r", "18.6", "-7.5", "24.1", "model", "1", "", "0"])
    for _ in range(2):                                                       # the table, then its .npz sidecar
        assert E.load([str(p)])["site"].tolist() == ["568", "T14"]
    rows = [ades.row("OS0001", m, 18.6, -7.5, 0.1, 0.1, None, None, "r", stn="568", ast_cat="Gaia3") for m in (60200.5, 60200.55)]
    ades.write(str(tmp_path / "c.psv"), [(["# version=2017"], rows)])
    assert [w["code"] for w in ades.lint(str(tmp_path / "c.psv"))] == ["station_retired"]
