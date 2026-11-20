"""Multi-year seeds: the seed stage of the survey's DES-style sparse linker on NSC DR2 (2026 pilot, PREREG A1/A2).

The dense anchor linker (``dense``) is run with DES-style windows instead of the production ones: three nights within
120 days (``dtmax``) among the 64 nearest covering nights (``k``), kept from 3 nights on. Each kept link is a *seed*: a
few rows and a distance and radial rate (gamma, gamma-dot). The growth stage (not here) extends seeds over all years.

Steps, each one function, all on local files (nothing here touches the network). The growth stage is ``growth``.

1. ``load_tile``: one tile's orphan rows (the ``catalog.orphans`` CSV: id, ra, dec, mjd, ... gaia, ls) and the NSC DR2
   exposure table -> loader rows. Each row is given its exposure (``dense.exposure_of``) and a magnitude error from the
   exposure depth; then the survey's cuts (flags <= 1, no band magnitude brighter than 20, 0.7 <= fwhm <= 3.0, flags < 4,
   no Gaia or Legacy Survey counterpart). ``cut=False`` keeps every row (the growth catalogue's second level).
2. ``reduce``: the exposure cap and clump mask of ``dense`` (per tile, before any pairing).
3. ``key64``: one 64-bit key per row (rule F2): NSC ids "a_b" -> (a << 32) | b; any other id -> 63 bits of
   blake2b(exposure | RA | Dec) with the top bit set, so a detection has the same key in every tile file that holds it.
4. ``merge``: the rows of several reduced tiles as one region (a 2-degree box), each key once.
5. ``seeds``: exposures of the rows (``exposures``) -> ``dense.prep`` -> ``dense.link`` with ``WINDOWS`` -> a seed
   table (row keys per seed, gamma, gamma-dot, nights). Above ``DEEP_ROWS`` rows a tile is seeded with the production
   windows (amendment A1) and a box is not seeded at all.
6. ``catalogue``: the rows of many tiles as one table, each key once, sorted by key, with per-row sigma, exposure index
   and level (0 = loader row, 1 = other orphan row of a non-deep tile).

Tiles here are the survey's: 1 x 1 degree cells, files cut with a 0.15 deg margin (RA margin 0.15 / cos(dec0 + 0.5)).
Boxes: n x n tiles from a lower-left corner tile, on a lattice of stride n with an offset (``box_corners``).
"""
import csv
import gzip
import hashlib
import json
import math
import os
import warnings

import numpy as np

from . import dense, growth

MAGS = ("gmag", "rmag", "imag", "zmag", "ymag", "vrmag")
VCOL = np.array([-0.27, 0.17, 0.28, 0.31, 0.31, 0.1])    # V - band, MAGS order (catalog.VCOL)
FILT_VCOL = dict(zip(("g", "r", "i", "z", "Y", "VR"), VCOL.tolist()))   # by exposure filter; any other filter: 0
WINDOWS = dict(gmin=1 / 80, gmax=1 / 25, dtmax=120.0, k=64, nmin=3, nminu=3)   # DES-style seed windows (PREREG section 5)
DEEP_ROWS = 100000                                       # A1: a denser tile is seeded with PRODUCTION; a denser box is skipped
PRODUCTION = dict(gmin=1 / 80, gmax=1 / 25)              # the dense defaults: dtmax 40, k 8, nmin 4, nminu 6
SHIFT = (20.0, 60.0)                                     # arcsec per axis of the shift controls (not used for real seeds)


# ---------------------------------------------------------------- tiles and boxes
def tile_id(ra0, dec0):
    """Integer tile id ra0 * 1000 + dec0 + 100 (the survey's) of the cell with lower-left corner (ra0, dec0)."""
    return (int(ra0) % 360) * 1000 + int(dec0) + 100


def tile_corner(tid):
    return tid // 1000, tid % 1000 - 100


def tile_name(tid):
    """File stem of a tile: '026+00'."""
    a, d = tile_corner(tid)
    return f"{a:03d}{d:+03d}"


def tile_box(tid):
    """The survey's query box of a tile [ra0, ra1, dec0, dec1] (margin 0.15 deg; RA margin at the cell's mid Dec)."""
    a, d = tile_corner(tid)
    pr = round(0.15 / max(math.cos(math.radians(d + 0.5)), 0.05), 3)
    return [round(a - pr, 3), round(a + 1 + pr, 3), round(d - 0.15, 2), round(d + 1.15, 2)]


def tiles_of(ra0, ra1, dec0, dec1):
    """Tile ids of a region of whole degrees, RA-major (the catalogue's order)."""
    return [tile_id(a, d) for a in range(int(ra0), int(ra1)) for d in range(int(dec0), int(dec1))]


def box_corners(ra0, ra1, dec0, dec1, n=2, off=0, origin=None):
    """Lower-left tiles of the n x n boxes of a region: a lattice of stride n through origin (default: the region's corner),
    moved by off in both axes; corners inside the region (boxes may overhang it). The 2026 pilot's lattice: origin (0, -7)."""
    oa, od = (ra0, dec0) if origin is None else origin
    a0, d0 = int(ra0) + (int(oa) + off - int(ra0)) % n, int(dec0) + (int(od) + off - int(dec0)) % n
    return [tile_id(a, d) for a in range(a0, int(ra1), n) for d in range(d0, int(dec1), n)]


def box_tiles(corner, n):
    a, d = tile_corner(corner)
    return [tile_id(a + i, d + j) for i in range(n) for j in range(n)]


def centre(tid, n=1):
    """Tangent point of a tile (n = 1) or of the n x n box whose corner it is."""
    a, d = tile_corner(tid)
    return a + 0.5 * n, d + 0.5 * n


# ---------------------------------------------------------------- exposures
def read_exposures(path):
    """NSC DR2 exposure table (CSV, optionally gzipped; columns exposure, mjd = start, filter, exptime [s], ra, dec,
    depth95) -> dict of arrays in file order, plus ``mid`` = mjd + exptime / 2 (the time the linker uses)."""
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt") as f:
        rows = list(csv.DictReader(f))
    g = lambda k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows])
    ex = dict(name=np.array([r["exposure"] for r in rows]), mjd=g("mjd"), exptime=g("exptime"), ra=g("ra"), dec=g("dec"),
              depth=g("depth95"), filt=np.array([r["filter"] for r in rows]))
    ex["mid"] = ex["mjd"] + ex["exptime"] / 2 / 86400
    if rows and "radius" in rows[0]:                     # deg: tables of single detectors (``rubin.write``)
        ex["radius"] = g("radius")
    return ex


def exposures(d, ex):
    """Per exposure of loader rows d (d['expname']): mid, ra, dec, depth (V limit) as the linker wants them. From the
    exposure table when it has the exposure (depth = depth95 + V - band; missing depth: median V of its rows if >= 20),
    else from the rows. Still missing: the median depth of the region (23 if none). Exposures in d['expbad'] cover
    nothing (depth -99)."""
    pos = {n: i for i, n in enumerate(ex["name"])}
    ne = len(d["expname"])
    o = dict(mid=np.full(ne, np.nan), ra=np.full(ne, np.nan), dec=np.full(ne, np.nan), depth=np.full(ne, np.nan))
    order = np.argsort(d["expi"], kind="stable")
    cut = np.searchsorted(d["expi"][order], np.arange(ne + 1))
    for e, nm in enumerate(d["expname"]):
        i = pos.get(str(nm))
        r = order[cut[e]:cut[e + 1]]
        vmed = np.nanmedian(d["V"][r]) if len(r) >= 20 and np.isfinite(d["V"][r]).any() else np.nan
        if i is not None:
            o["mid"][e], o["ra"][e], o["dec"][e] = ex["mid"][i], ex["ra"][i], ex["dec"][i]
            dp = ex["depth"][i]
            o["depth"][e] = dp + FILT_VCOL.get(str(ex["filt"][i]), 0.0) if np.isfinite(dp) else vmed
        elif len(r):
            o["mid"][e], o["ra"][e], o["dec"][e], o["depth"][e] = d["mjd"][r].min(), d["ra"][r].mean(), d["dec"][r].mean(), vmed
    bad = ~np.isfinite(o["depth"])
    o["depth"][bad] = np.nanmedian(o["depth"]) if (~bad).any() else 23.0
    if "expbad" in d:
        o["depth"][d["expbad"]] = -99.0
    return o


# ---------------------------------------------------------------- loader
def read_rows(path):
    """An orphan-tile CSV (``catalog.orphans`` columns) -> list of dicts (strings)."""
    with gzip.open(path, "rt") as f:
        return [r for r in csv.DictReader(f)]


def load_tile(rows, ex, cut=True):
    """Orphan rows of one tile file + the exposure table -> loader dict (numpy arrays per row: ra, dec, mjd, V, night,
    fwhm, magerr, ndet, flags, band, row; id; expname = sorted names of the exposures of all rows with one, expi;
    nraw = rows with an exposure). Rows without an exposure are dropped first. magerr = min(0.217 x 10^(0.4 (m -
    depth95)), 0.5) with m the brightest band magnitude (depth95 if none, 23 if no depth), rounded to 4 decimals."""
    fl = lambda s: float(s) if s else np.nan
    mjd = np.array([float(r["mjd"]) for r in rows])
    ndet = np.array([fl(r["ndet"]) for r in rows])
    ei = dense.exposure_of(mjd, np.where(np.isfinite(ndet), np.trunc(ndet), 1.0), ex["mjd"], ex["exptime"]) if len(rows) \
        else np.zeros(0, int)
    has = np.flatnonzero(ei >= 0)
    rows = [rows[k] for k in has]
    ei = ei[has]
    m = np.array([[float(r[k]) if r[k] and float(r[k]) < 50 else np.nan for k in MAGS] for r in rows]).reshape(-1, len(MAGS))
    num = lambda k: np.array([fl(r[k]) for r in rows])
    ra, dec, mjd, fwhm, flags, ndet, dmjd = (num(k) for k in ("ra", "dec", "mjd", "fwhm", "flags", "ndet", "deltamjd"))
    gaia = np.array([1.0 if r["gaia"] else 0.0 for r in rows])
    ls = np.array([1.0 if r["ls"] else 0.0 for r in rows])
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mband = np.nanmin(m, axis=1) if len(m) else np.zeros(0)
        V = np.nanmin(m + VCOL, axis=1) if len(m) else np.zeros(0)
        band = np.where(np.isfinite(mband), np.nanargmin(np.where(np.isfinite(m), m, 1e9), axis=1), -1) if len(m) \
            else np.zeros(0, int)
    dp = np.where(np.isfinite(ex["depth"][ei]), ex["depth"][ei], 23.0)
    me = np.minimum(0.217 * 10 ** (0.4 * (np.where(np.isfinite(mband), mband, dp) - dp)), 0.5)
    magerr = np.array([float(f"{x:.4f}") for x in me])               # the survey's tile files hold it as text, 4 decimals
    fz = np.where(np.isfinite(flags), flags, 0.0)
    keep = np.ones(len(rows), bool)
    if cut:
        with np.errstate(invalid="ignore"):
            keep = (fz <= 1) & ~(mband < 20) & (fwhm >= 0.7) & (fwhm <= 3.0) & (flags < 4) & (gaia == 0) & (ls == 0)
    names = np.array(sorted(set(ex["name"][ei].tolist())))
    expi = np.searchsorted(names, ex["name"][ei]).astype(np.int64)
    d = dict(ra=ra, dec=dec, mjd=mjd, V=V, night=np.floor(mjd - 0.5).astype(np.int64), fwhm=fwhm, magerr=magerr, ndet=ndet,
             dmjd=dmjd, flags=fz, band=band.astype(np.int64), row=np.arange(len(rows)), expi=expi)
    d = {k: v[keep] for k, v in d.items()}
    d["id"] = np.array([r["id"] for r in rows])[keep] if len(rows) else np.zeros(0, str)
    d["expname"], d["nraw"] = names, np.array([len(rows)])
    return d


ROWCOLS = ("ra", "dec", "mjd", "V", "night", "fwhm", "magerr", "ndet", "dmjd", "flags", "band", "row", "expi", "id", "key")


def subset(d, m):
    return {k: (v[m] if k in ROWCOLS else v) for k, v in d.items()}


def reduce(d, expmax=dense.EXPMAX, clump_factor=dense.CLUMP):
    """The exposure cap, then the clump mask (``dense.expcap``, ``dense.clump``) -> new loader dict with 'expbad'."""
    bad = dense.expcap(d["expi"], len(d["expname"]), expmax)
    d = subset(d, ~bad[d["expi"]])
    d["expbad"] = bad
    m, _ = dense.clump(d["expi"], d["ra"], d["dec"], len(d["expname"]), clump_factor)
    return subset(d, ~m)


# ---------------------------------------------------------------- row keys
def key1(s):
    """Key of an NSC id 'a_b' ((a << 32) | b), or None for any other id."""
    q = str(s).split("_")
    return (int(q[0]) << 32) | int(q[1]) if len(q) == 2 and q[0].isdigit() and q[1].isdigit() else None


def key64(d):
    """F2 row keys of loader dict d (id, expname, expi, ra, dec) -> uint64 array. NSC ids keep their value; any other id
    (e.g. '<exposure>_<row number in the file>', not unique between files) is replaced by 63 bits of
    blake2b(exposure name | RA | Dec as float64 little-endian) with the top bit set."""
    en = [str(n).encode() + b"|" for n in d["expname"]]
    pos = np.ascontiguousarray(np.column_stack([d["ra"], d["dec"]]), "<f8").tobytes()
    out = np.empty(len(d["ra"]), np.uint64)
    for i, (s, e) in enumerate(zip(d["id"], d["expi"])):
        k = key1(s)
        out[i] = k if k is not None else int.from_bytes(hashlib.blake2b(en[e] + pos[16 * i:16 * i + 16], digest_size=8).digest(),
                                                       "little") | (1 << 63)
    return out


# ---------------------------------------------------------------- regions
def merge(parts):
    """Reduced loader dicts of several tiles -> one: rows concatenated in the given order, each key once (first copy),
    in that order; exposures renamed into the union of names; an exposure capped in any tile is capped in the region."""
    parts = [p for p in parts if p is not None and len(p["ra"])]
    if not parts:
        return None
    names = np.unique(np.concatenate([p["expname"] for p in parts]))
    cols = [k for k in ROWCOLS if k in parts[0] and k != "expi"]
    d = {k: np.concatenate([p[k] for p in parts]) for k in cols}
    d["expi"] = np.concatenate([np.searchsorted(names, p["expname"][p["expi"]]) for p in parts]).astype(np.int64)
    bad = np.zeros(len(names), bool)
    for p in parts:
        bad[np.searchsorted(names, p["expname"][p["expbad"]])] = True
    ix = np.sort(np.unique(d["key"], return_index=True)[1])
    d = {k: v[ix] for k, v in d.items()}
    d.update(expname=names, expbad=bad, nraw=np.array([0]))
    return d


# ---------------------------------------------------------------- observer
CTIO = (math.radians(-30.1652), math.radians(-70.8150), 6378.137 / 1.495978707e8 * 0.9984)   # lat, lon, radius [AU]
_GEO = {}


def ctio(mjd):
    """The survey's observer (the one the 2026 seeds were made with): astropy's geocentre at the UTC MJD rounded to 1e-6 d,
    plus CTIO rotated by GMST only. It differs from ``orbit.observer(mjd, 'W84')`` (MPC parallax constants) by a few
    km; that is enough to flip borderline links: on the public fixture 17 of 64 seed tables differ with 'W84' (and gamma
    of the other 47 by up to 1e-3 relative); with this one all 64 are the survey's (gamma to 1e-10)."""
    mjd = np.asarray(mjd, float)
    key = np.round(mjd, 6)
    miss = np.setdiff1d(key, list(_GEO))
    if len(miss):
        from astropy.coordinates import get_body_barycentric
        from astropy.time import Time
        _GEO.update(zip(miss.tolist(), get_body_barycentric("earth", Time(miss, format="mjd", scale="utc")).xyz.to("au").value.T))
    lat, lon, re = CTIO
    lst = np.radians((280.46061837 + 360.98564736629 * (mjd - 51544.5)) % 360) + lon
    geo = np.array([_GEO[k] for k in key.tolist()]).reshape(*key.shape, 3)
    return geo + re * np.stack([np.cos(lat) * np.cos(lst), np.cos(lat) * np.sin(lst), np.full_like(lst, np.sin(lat))], -1)


# ---------------------------------------------------------------- seeds
def seeds(d, ex, ctr, box=False, site=ctio, native=None, control=None, **par):
    """Seed table of a reduced tile (box=False) or merged box: dict(off (row offsets), key (row keys, uint64), g, gd,
    nights, stat). A tile above DEEP_ROWS rows is seeded with PRODUCTION; a box above it is not seeded
    (stat skipped=1). control 'shiftN': the rows are first moved by ``growth.shift`` (SHIFT; exposures from the real rows)."""
    deep = len(d["ra"]) > DEEP_ROWS
    empty = dict(off=np.zeros(1, np.int64), key=np.zeros(0, np.uint64), g=np.zeros(0), gd=np.zeros(0), nights=np.zeros(0, np.int64))
    if box and deep:
        return dict(empty, stat=dict(skipped=1, rows=len(d["ra"]), control=control or "real"))
    e = exposures(d, ex)
    n = growth.control_seed(control)
    if n is not None:
        d = growth.shift(d, n, *SHIFT)
    rows = dict(ra=d["ra"], dec=d["dec"], mjd=d["mjd"], V=d["V"], night=d["night"], ndet=d["ndet"],
                sig=dense.sigma(d["fwhm"], d["magerr"]), expi=d["expi"])
    P = dense.prep(rows, e, ctr[0], ctr[1], site)
    links, st = dense.link(P, native=native, **(PRODUCTION if deep else dict(WINDOWS, **par)))
    ks = [d["key"][P["src"][lk["m"]]] for lk in links]
    return dict(off=np.concatenate([[0], np.cumsum([len(k) for k in ks])]).astype(np.int64),
                key=np.concatenate(ks).astype(np.uint64) if ks else np.zeros(0, np.uint64),
                g=np.array([lk["p"][4] for lk in links], float), gd=np.array([lk["p"][5] for lk in links], float),
                nights=np.array([lk["nights"] for lk in links], np.int64), stat=dict(st, rows=len(d["ra"]), deep=int(deep),
                                                                                       control=control or "real"))


def save_seeds(s, path):
    tmp = f"{path}.{os.getpid()}.tmp.npz"
    np.savez(tmp, off=s["off"], key=s["key"], g=s["g"], gd=s["gd"], nights=s["nights"], stat=json.dumps(s["stat"]))
    os.replace(tmp, path)


def load_seeds(path):
    with np.load(path) as z:
        out = {k: z[k] for k in z.files if k != "stat"}
        out["stat"] = json.loads(str(z["stat"]))
    if "id64" in out:                                     # the survey's own files
        out["key"] = out.pop("id64")
    return out


def _tid(stem):
    """'003-06' (tile_name) or '3094' (the survey's file names) -> tile id."""
    return int(stem) if stem.isdigit() else tile_id(int(stem[:3]), int(stem[3:]))


def seed_tables(*outdirs):
    """Seed tables of ``run`` folders (tiles/, b20/, b21/; e.g. one per region) in the survey's reading order: tiles first,
    then the box sets in name order; within a set by str(tile id) (the survey's file names were tile ids).
    -> list of ('set/name', table)."""
    from pathlib import Path
    fs = [(p.name, f) for d in outdirs for p in Path(d).iterdir() if p.is_dir() and (p.name == "tiles" or p.name.startswith("b"))
          for f in p.glob("*.npz")]
    fs.sort(key=lambda x: (x[0] != "tiles", x[0], str(_tid(x[1].stem))))
    return [(f"{s}/{f.stem}", load_seeds(f)) for s, f in fs]


# ---------------------------------------------------------------- catalogue
def catalogue(loader, raw=None, deep=()):
    """Growth catalogue of a region. loader: reduced loader dicts in tile order (level 0); raw: unreduced, uncut loader
    dicts of the same tiles (level 1, ``cut=False``) or None; deep: tile indices whose raw rows are left out. Each key
    once (first copy in that order), sorted by key -> dict(key, ra, dec, mjd, V (f4), sig (f4), exp, lvl, night, expname)."""
    parts, names = [], {}
    for lvl, ds in ((0, loader), (1, raw or ())):
        for n, a in enumerate(ds):
            if a is None or (lvl and n in deep):
                continue
            ok = np.isfinite(a["V"]) & np.isfinite(a["ra"])
            lut = np.array([names.setdefault(str(x), len(names)) for x in a["expname"]], np.int32)
            fw, me = (a["fwhm"], a["magerr"]) if lvl == 0 else (a["fwhm"].astype("f4"), a["magerr"].astype("f4"))
            parts.append(dict(key=a["key"][ok], ra=a["ra"][ok], dec=a["dec"][ok], mjd=a["mjd"][ok], V=a["V"][ok].astype("f4"),
                              sig=dense.sigma(fw[ok], me[ok]).astype("f4"), exp=lut[a["expi"][ok]] if len(lut) else np.zeros(int(ok.sum()), np.int32),
                              lvl=np.full(int(ok.sum()), lvl, np.int32)))
    c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    _, ix = np.unique(c["key"], return_index=True)
    c = {k: v[ix] for k, v in c.items()}
    c["night"] = np.floor(c["mjd"] - 0.5).astype(np.int32)
    c["expname"] = np.array(list(names))
    return c


def join_catalogues(cats):
    """Several ``catalogue`` dicts (e.g. one per region) -> one: rows in the given order, each key once (first copy), sorted by
    key; exposure indices renamed into the union of names (first appearance)."""
    names, parts = {}, []
    for c in cats:
        lut = np.array([names.setdefault(str(x), len(names)) for x in c["expname"]], np.int32)
        parts.append(dict({k: np.asarray(c[k]) for k in ("key", "ra", "dec", "mjd", "V", "sig", "lvl")}, exp=lut[np.asarray(c["exp"])]))
    c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    _, ix = np.unique(c["key"], return_index=True)
    c = {k: v[ix] for k, v in c.items()}
    c["night"] = np.floor(c["mjd"] - 0.5).astype(np.int32)
    c["expname"] = np.array(list(names))
    return c


# ---------------------------------------------------------------- a region, end to end
def run(rows_dir, exposures_path, region, outdir, boxes=2, origin=None, site=ctio, cat=False, force=False, native=None, log=print,
        control=None, **par):
    """Seed tables of every tile of region (ra0, ra1, dec0, dec1; whole degrees) and of every n x n box (n = boxes, both
    lattice offsets, lattice through origin: ``box_corners``) that lies inside it, from rows_dir/<tile_name>.csv.gz and the
    exposure table. control 'shiftN': the seeds of that shift control (the catalogue is always the real one).
    -> outdir/tiles/<tile>.npz, outdir/b<n><off>/<corner tile>.npz, and with cat outdir/catalogue.npz (levels 0 and 1).
    An existing table is kept unless force. Returns a summary (units, seeds, rows, missing tile files)."""
    from pathlib import Path
    ex = read_exposures(exposures_path)
    out = Path(outdir)
    ts = tiles_of(*region)
    files = {t: Path(rows_dir) / f"{tile_name(t)}.csv.gz" for t in ts}
    missing = [tile_name(t) for t in ts if not files[t].exists()]
    units = [(t, 1, "tiles") for t in ts if files[t].exists()]
    if boxes > 1:
        units += [(c, boxes, f"b{boxes}{o}") for o in range(2) for c in box_corners(*region, boxes, o, origin)
                  if all(files.get(x) and files[x].exists() for x in box_tiles(c, boxes))]
    todo = [u for u in units if force or not (out / u[2] / f"{tile_name(u[0])}.npz").exists()]
    need = sorted({x for t, n, _ in todo for x in box_tiles(t, n)} | (set(files) if cat else set()))
    loaded, raw = {}, {}           # ponytail: every needed tile in RAM at once; stream box by box for regions of hundreds of tiles
    for t in need:
        if files[t].exists():
            rows = read_rows(files[t])
            d = load_tile(rows, ex)
            d["key"] = key64(d)
            loaded[t] = reduce(d)
            if cat:
                r = load_tile(rows, ex, cut=False)
                r["key"] = key64(r)
                raw[t] = r
    summ = dict(units=len(units), computed=len(todo), seeds=0, missing_tiles=missing, region=list(region), boxes=boxes)
    for t, n, kind in todo:
        d = loaded[t] if n == 1 else merge([loaded[x] for x in box_tiles(t, n)])
        if d is None:
            continue
        s = seeds(d, ex, centre(t, n), box=n > 1, site=site, native=native, control=control, **par)
        (out / kind).mkdir(parents=True, exist_ok=True)
        save_seeds(s, out / kind / f"{tile_name(t)}.npz")
        summ["seeds"] += len(s["g"])
        log(f"{kind}/{tile_name(t)}: {s['stat'].get('rows')} rows, {len(s['g'])} seeds")
    if cat:
        L = [loaded.get(t) for t in ts]
        c = catalogue(L, [raw.get(t) for t in ts], {i for i, a in enumerate(L) if a is not None and len(a["ra"]) > DEEP_ROWS})
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "catalogue.npz", **c)
        summ["catalogue_rows"] = len(c["key"])
        log(f"catalogue: {len(c['key'])} rows ({int(c['lvl'].sum())} of level 1) -> {out / 'catalogue.npz'}")
    return summ
