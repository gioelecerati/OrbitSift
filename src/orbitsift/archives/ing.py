"""ING archive at CASU (INT/WFC). Search and headers are public and anonymous (the SSOIS image id is the archive's record
number); the download goes through a request with an e-mail address and the data link arrives by mail, so it is only
prepared here (``request``), never submitted. Exposures are listed, with the request to make."""
import html
import re
import urllib.parse

from .. import net
from . import cache, cached_json

INSTRUMENTS = ("INT/WFC",)
SITE = "950"
ARCH = "http://casu.ast.cam.ac.uk/casuadc/ingarch/"
COLS = ("run", "coords", "object", "filter", "exptime", "ut", "night", "airmass", "obstype", "instrument")


def exposures(rows, V=None):
    out = {}
    for r in rows:
        if r["Telescope/Instrument"] in INSTRUMENTS and float(r["Exptime"]) >= 30:
            out.setdefault(r["Image"], dict(archive="ing", id=r["Image"], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                            filt=r["Filter"], inst="INT/WFC", site=SITE, run=int(r["Image"][8:16]), night=r["Image"][:8],
                                            listed="ING archive (CASU): orbitsift.archives.ing.request(...) prepares the request; "
                                                   "submitting it needs an e-mail address, the data link comes by mail"))
    return list(out.values())


def search(night, run):
    """ING archive rows of one run on one night (YYYYMMDD) -> [dict(recno, run, coords, object, filter, exptime, ...)]."""
    def get():
        q = dict(objname="", coordinates="", radius="", nightobs=night, telescope="", instrument="", waveband="", pattref="", runno=run)
        t = net.fetch(ARCH + "displayResults", urllib.parse.urlencode(q).encode(), timeout=300).decode(errors="replace")
        out = []
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", t, re.S):
            m = re.search(r"displayHeader\?recno=(\d+)", tr)
            cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)]
            if m and len(cells) >= len(COLS) + 1:
                out.append(dict(recno=m.group(1), **dict(zip(COLS, cells[-len(COLS):]))))
        return out
    return cached_json(cache("ing", f"{night}_{run}.json"), get)


def header(recno):
    """Primary header of a record (public header page) -> dict of keyword: value (strings and floats)."""
    def get():
        t = html.unescape(re.sub(r"<[^>]+>", "", net.fetch(f"{ARCH}displayHeader?recno={recno}", timeout=300).decode(errors="replace")))
        h = {}
        for line in t.splitlines():
            if len(line) > 9 and line[8] == "=" and line[:8].strip() not in h:      # first HDU first
                v = line[10:].split(" /")[0].strip()
                try:
                    v = float(v)
                except ValueError:
                    v = v.strip("'").strip()
                h[line[:8].strip()] = v
        return h
    return cached_json(cache("ing", f"hdr_{recno}.json"), get)


def request(exps):
    """The data request to submit by hand: POST ``url`` with ``data`` (the record numbers), then the page asks for an
    e-mail address and the data link arrives by mail. Nothing is sent from here."""
    rec = sorted({x["id"] for x in exps})
    return dict(url=ARCH + "request", data=urllib.parse.urlencode([("recno", r) for r in rec]), recno=rec,
                note="POST the record numbers to the request page (or tick them in the archive's results page), "
                     "then give an e-mail address; CASU mails the download link.")


def fetch(exp, pos, outdir):
    return []
