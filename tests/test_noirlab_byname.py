"""by_name: one CCD per position, from the preferred reduction, when two reductions number their HDUs differently."""
from orbitsift.archives import noirlab


def _hdr(crval1):
    return {"CRVAL1": crval1, "CRVAL2": 0.0, "CRPIX1": 1000.5, "CRPIX2": 2000.5, "CD1_1": -7.3e-5, "CD1_2": 0.0, "CD2_1": 0.0,
            "CD2_2": 7.3e-5, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN", "NAXIS1": 2000, "NAXIS2": 4000}


def test_one_copy_from_preferred_file(monkeypatch):
    files = [dict(md5sum="d3", archive_filename="/x/c4d_991231_000000_ooi_g_d3.fits.fz", release_date="2014-01-01"),
             dict(md5sum="l9", archive_filename="/x/c4d_991231_000000_ooi_g_ls9.fits.fz", release_date="2014-01-01")]
    # the same CCD (CRVAL1 10.0) is HDU 2 in the d3 file and HDU 3 in the ls9 file (one extra HDU before it)
    H = {"d3": [{}, _hdr(9.0), _hdr(10.0), _hdr(11.0)], "l9": [{}, _hdr(8.0), _hdr(9.0), _hdr(10.0), _hdr(11.0)]}
    calls = []
    monkeypatch.setattr(noirlab, "files_by_name", lambda eid, mjd=None: files)
    monkeypatch.setattr(noirlab, "_headers", lambda md5: calls.append(md5) or H[md5])
    got = noirlab.by_name(dict(id="c4d_991231_000000"), [10.0], [0.0])
    assert [(g["md5sum"], g["hdu_idx"]) for g in got] == [("l9", 2)]
    assert calls == ["l9"]                                      # the lower reduction's headers are not fetched
