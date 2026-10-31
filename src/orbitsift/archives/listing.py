"""Archives that are not downloaded here (an account is needed, or no anonymous cutout service is wired up):
their exposures are only listed, with where to get them. No login is ever attempted."""
INSTRUCTIONS = {
    "Subaru/HSC": "SMOKA (https://smoka.nao.ac.jp/): free account; search by frame ID, request the raw frames (HSCA... IDs), "
                  "reduce with the LSST/HSC pipeline, then measure the CCD cutouts like the others",
    "Subaru/SuprimeCam": "SMOKA (https://smoka.nao.ac.jp/): free account; request the SUPA... frames and reduce them (SDFRED)",
    "Gemini/GMOS": "Gemini Observatory Archive (https://archive.gemini.edu/): search by file name; public after the proprietary period",
    "Gemini-N/GMOS": "Gemini Observatory Archive (https://archive.gemini.edu/): search by file name",
    "Gemini-S/GMOS": "Gemini Observatory Archive (https://archive.gemini.edu/): search by file name",
    "INT/WFC": "ING archive (http://casu.ast.cam.ac.uk/casuadc/ingarch/): search by run number",
}
INSTRUMENTS = tuple(INSTRUCTIONS)


def exposures(rows, V=None):
    out = {}
    for r in rows:
        ti = r["Telescope/Instrument"]
        if ti in INSTRUCTIONS and float(r["Exptime"]) >= 30:
            out.setdefault(r["Image"], dict(archive="listing", id=r["Image"], mjd=float(r["MJD"]), exptime=float(r["Exptime"]),
                                            filt=r["Filter"], inst=ti, site=None, listed=INSTRUCTIONS[ti]))
    return list(out.values())


def fetch(exp, pos, outdir):
    return []
