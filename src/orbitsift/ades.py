"""ADES PSV (pipe-separated) observation files: writer, reader, and the MPC *validator*.

orbitsift never submits to the MPC. Validate your file, review it, and submit it yourself
(see README, "Reporting to the MPC").
"""
import math
import re
import urllib.error
import uuid
from datetime import datetime, timedelta

from . import net

VALIDATOR_URL = "https://minorplanetcenter.net/submit_psv_test"
COLUMNS = ["trkSub", "mode", "stn", "obsTime", "ra", "dec", "rmsRA", "rmsDec", "astCat", "mag", "rmsMag", "band"]
_FMT = {"trkSub": "{:<8}", "mode": "{:<4}", "stn": "{:<4}", "obsTime": "{:<24}", "ra": "{:11.7f}", "dec": "{:+11.7f}",
        "rmsRA": "{:5.3f}", "rmsDec": "{:6.3f}", "astCat": "{:<6}", "mag": "{:5.2f}", "rmsMag": "{:6.2f}", "band": "{}"}
_WIDTH = {"trkSub": 8, "mode": 4, "stn": 4, "obsTime": 24, "ra": 11, "dec": 11, "rmsRA": 5, "rmsDec": 6, "astCat": 6,
          "mag": 5, "rmsMag": 6, "band": 4}


def obs_time(mjd_utc):
    """UTC MJD -> ADES obsTime string (ISO 8601, milliseconds, Z)."""
    t = datetime(1858, 11, 17) + timedelta(milliseconds=round(float(mjd_utc) * 86400000))
    return t.strftime("%Y-%m-%dT%H:%M:%S.") + f"{t.microsecond // 1000:03d}Z"


def initials(name):
    """'Firstname Lastname' -> 'F. Lastname' (ADES name style); names already initialled are kept."""
    parts = name.split()
    if len(parts) < 2 or re.fullmatch(r"([A-Z]\.)+", parts[0]):
        return name.strip()
    return " ".join(p[0] + "." for p in parts[:-1]) + " " + parts[-1]


def header(submitter, observers, measurers=None, stn="W84", design="Reflector", aperture=4.0, detector="CCD",
           comment=(), version="2017"):
    """ADES header lines for one observation block (observatory, submitter, observers, measurers,
    telescope, comment)."""
    if not submitter:
        raise ValueError("ADES needs a submitter name (config [ades] submitter or --submitter)")
    if not observers:
        raise ValueError("ADES needs the observers of the images (config [ades] observers or FITS OBSERVER)")
    for v in [submitter, stn, design, detector, *observers, *(measurers or []), *comment]:
        if "\n" in str(v) or "\r" in str(v):
            raise ValueError(f"ADES header field with a line break: {v!r}")
    L = [f"# version={version}"] if version else []
    L += ["# observatory", f"! mpcCode {stn}", "# submitter", f"! name {submitter}", "# observers"]
    L += [f"! name {n}" for n in observers]
    L += ["# measurers"] + [f"! name {n}" for n in (measurers or [submitter])]
    L += ["# telescope", f"! design {design}", f"! aperture {aperture}", f"! detector {detector}"]
    if comment:
        L += ["# comment"] + [f"! line {c}" for c in comment]
    return L


def row(trk, mjd_utc, ra, dec, rms_ra, rms_dec, mag, rms_mag, band, stn="W84", ast_cat="Gaia2", mode="CCD"):
    """One PSV data line; rmsRA is the RA error times cos(Dec), in arcsec."""
    v = dict(trkSub=trk, mode=mode, stn=stn, obsTime=obs_time(mjd_utc), ra=ra, dec=dec, rmsRA=rms_ra, rmsDec=rms_dec,
             astCat=ast_cat, mag=mag, rmsMag=rms_mag, band=band)
    if len(trk) > 8:
        raise ValueError(f"trkSub '{trk}' longer than 8 characters")
    return "|".join(" " * _WIDTH[c] if v[c] is None else _FMT[c].format(v[c]) for c in COLUMNS)


def column_line():
    return "|".join(f"{c:<{_WIDTH[c]}}" for c in COLUMNS[:-1]) + "|band"


def write(path, blocks):
    """Write blocks [(header lines, data lines)] to an ADES PSV file (the version line only once)."""
    out = []
    for k, (hdr, rows) in enumerate(blocks):
        out += [h for h in hdr if not (k and h.startswith("# version"))]
        out += [column_line()] + sorted(rows, key=lambda r: (r.split("|")[0], r.split("|")[3]))
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def read(path):
    """ADES PSV -> {track id: [dict(mjd, ra, dec, rmsRA, rmsDec, mag, band, stn, astCat), ...]} sorted by time.
    Track id = trkSub, else provID, else permID. Header lines are ignored; any column order works."""
    from astropy.time import Time
    out, cols = {}, None
    for line in open(path):
        line = line.rstrip("\n")
        if not line.strip() or line[0] in "#!":
            continue
        f = [x.strip() for x in line.split("|")]
        if "obsTime" in f:
            cols = f
            continue
        if cols is None:
            raise ValueError(f"{path}: data line before the column line")
        r = dict(zip(cols, f))
        trk = r.get("trkSub") or r.get("provID") or r.get("permID")
        num = lambda k, d=None: float(r[k]) if r.get(k) else d
        out.setdefault(trk, []).append(dict(mjd=float(Time(r["obsTime"].rstrip("Z"), scale="utc").mjd), ra=float(r["ra"]),
                                             dec=float(r["dec"]), rmsRA=num("rmsRA"), rmsDec=num("rmsDec"),
                                             mag=num("mag"), band=r.get("band", ""), stn=r.get("stn", "W84"),
                                             astCat=r.get("astCat", "")))
    return {k: sorted(v, key=lambda o: o["mjd"]) for k, v in out.items()}


# astCat that matches the reference catalogue of each kind of measurement written by orbitsift
AST_CAT = {"nsc": "Gaia2", "forced": "Gaia3", "extend": "Gaia3"}

# extend points: the cutout's instrument (INSTRUME written by the archive connector) -> (MPC station, aperture [m],
# telescope). The station is the archive's SITE except Subaru (T09, the connector's parallax uses 568) and 90Prime
# (V00, as for NSC rows; the connector uses 695): metres apart, no effect on a distant object's parallax. MegaCam's
# station depends on the date (orbit.cfht_site: 568 before 2022-10-04, T14 from then): use ``station``.
# An instrument missing here is not exported.
ARCHIVAL = {"DECam": ("W84", 4.0, "DECam (CTIO Blanco 4m)"), "Mosaic2": ("807", 4.0, "Mosaic2 (CTIO Blanco 4m)"),
            "Mosaic3": ("695", 4.0, "Mosaic3 (Kitt Peak Mayall 4m)"), "Mosaic1.1": ("695", 4.0, "Mosaic1.1 (Kitt Peak Mayall 4m)"),
            "90prime": ("V00", 2.3, "90Prime (Kitt Peak Bok 2.3m)"), "MegaCam": ("568", 3.6, "MegaCam (CFHT 3.6m, Maunakea)"),
            "HSC": ("T09", 8.2, "Hyper Suprime-Cam (Subaru 8.2m)"), "SuprimeCam": ("T09", 8.2, "Suprime-Cam (Subaru 8.2m)"),
            "OmegaCAM": ("309", 2.6, "OmegaCAM (VST 2.6m, Paranal)"), "VIMOS": ("309", 8.2, "VIMOS (VLT 8.2m, Paranal)"),
            "WFI": ("809", 2.2, "WFI (MPG/ESO 2.2m, La Silla)"), "EMMI": ("809", 3.58, "EMMI (NTT 3.58m, La Silla)"),
            "GPC1": ("F51", 1.8, "GPC1 (Pan-STARRS1 1.8m, Haleakala)"), "SDSS": ("645", 2.5, "SDSS 2.5m (Apache Point)"),
            "INT/WFC": ("950", 2.5, "WFC (INT 2.5m, La Palma)")}


def station(inst, mjd_utc):
    """MPC station of an ARCHIVAL instrument at a UTC MJD."""
    from .orbit import cfht_site
    return cfht_site(mjd_utc) if inst == "MegaCam" else ARCHIVAL[inst][0]


def lint(path, expect_astcat=None):
    """Warnings about an ADES file before a human submits it: [dict(code, trk, message, ...)].

    singleton_night: a night with one observation of a track (the MPC asks for >= 2 per night, and
    single observations are rarely linked); mixed_astcat: one track with positions reduced against
    different catalogues; astcat_mismatch: astCat differs from ``expect_astcat`` (the catalogue the
    positions were actually tied to: Gaia2 for NSC DR2, Gaia3 for forced measurements); station_retired: station 568
    on or after 2022-10-04 (the MPC rejects the whole file; CFHT is T14 from then)."""
    from .orbit import CFHT_T14_MJD
    out = []
    for trk, obs in read(path).items():
        late = [o for o in obs if o["stn"] == "568" and o["mjd"] >= CFHT_T14_MJD]
        if late:
            out.append(dict(code="station_retired", trk=trk, n=len(late),
                            message=f"{trk}: {len(late)} row(s) with station 568 on or after 2022-10-04; the MPC rejects them "
                                    "(and the whole file): CFHT is T14 from then"))
        per = {}
        for o in obs:                   # ponytail: nights split at 12 UT (right for the Americas), local noon if needed
            per.setdefault(math.floor(o["mjd"] - 0.5), []).append(o)
        for n, os_ in sorted(per.items()):
            if len(os_) == 1:
                d = obs_time(n)[:10]
                out.append(dict(code="singleton_night", trk=trk, night=d,
                                message=f"{trk}: one observation in the night starting {d}; the MPC discourages single "
                                        "observations per night (drop it or add a second measurement)"))
        cats = sorted({o["astCat"] for o in obs})
        if len(cats) > 1:
            out.append(dict(code="mixed_astcat", trk=trk, astcat=cats,
                            message=f"{trk}: astCat {', '.join(cats)} in one track; each row must name the catalogue "
                                    "its own position was reduced against"))
        if expect_astcat and any(c != expect_astcat for c in cats):
            out.append(dict(code="astcat_mismatch", trk=trk, astcat=cats, expected=expect_astcat,
                            message=f"{trk}: astCat {', '.join(cats)} but these positions are tied to {expect_astcat}"))
    return out


def validate(path, email, obj_type="TNO", ack="orbitsift validation"):
    """Send a PSV file to the MPC's validation-only endpoint (nothing is submitted as observations) and
    return its answer as plain text. The endpoint requires an acknowledgement e-mail address (ac2)."""
    if not email:
        raise ValueError("the MPC validator needs an e-mail address (config [ades] email or --email)")
    b = uuid.uuid4().hex
    body = b"".join(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
                    for k, v in (("ack", ack), ("ac2", email), ("obj_type", obj_type)))
    body += f"--{b}\r\nContent-Disposition: form-data; name=\"source\"\r\n\r\n".encode()
    body += open(path, "rb").read() + f"\r\n--{b}--\r\n".encode()
    try:
        txt = net.fetch(VALIDATOR_URL, body, {"Content-Type": f"multipart/form-data; boundary={b}"}, timeout=120, retries=1)
    except urllib.error.HTTPError as e:
        txt = e.read()
    txt = re.sub(r"<script.*?</script>|<style.*?</style>", "", txt.decode(errors="replace"), flags=re.S)
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"<[^>]+>", "", txt)).strip()
