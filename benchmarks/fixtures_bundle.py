"""The large benchmark fixtures (public NSC DR2 tiles, DECam/VST cutouts, JPL truth) are not in the repository: they
live in a bundle next to it. Without them, the tests that need them are skipped and benchmarks/run.py and
benchmarks/validate.py stop with a message.

    python benchmarks/fixtures_bundle.py pack BUNDLE.tar.gz      # the fixtures present here -> a bundle
    python benchmarks/fixtures_bundle.py unpack BUNDLE.tar.gz    # a bundle -> benchmarks/fixtures
    python benchmarks/fixtures_bundle.py status                  # which parts are present
    python benchmarks/fixtures_bundle.py pack-multiyear FIXTURE_DIR MULTIYEAR.tar.gz   # the multi-year fixture -> its own bundle

The multi-year fixture (49 NSC DR2 tiles, ~95 MB, docs/guide-multiyear.md) is a separate bundle; `unpack` puts it in
benchmarks/fixtures/multiyear, where the tests find it (or point ORBITSIFT_MULTIYEAR_FIXTURE at any folder holding it).

Both bundles are in the Zenodo archive of the release (doi:10.5281/zenodo.24568670). Everything in it is public and can be rebuilt with the network:
`python benchmarks/validate.py --refresh` (tiles and truth) and `--extend` (cutouts); the catalogue tiles of
benchmarks/run.py are the ones `orbitsift precover` downloads for the 2014 QX441 arc (benchmarks/fixtures/qx441_arc.json).
"""
import sys
import tarfile
from pathlib import Path

FIX = Path(__file__).resolve().parent / "fixtures"
PARTS = ("cache/nsc", "validation/tiles", "validation/extend", "validation/precovery")
MULTIYEAR = "multiyear"
IN_TREE = {"cache/nsc/orphans_17.849_19.151_-8.150_-6.850_0.6.csv.gz", "cache/nsc/exposures_16.226_20.774_-9.750_-5.250.csv.gz"}


def files():
    return sorted(p for part in PARTS for p in (FIX / part).rglob("*") if p.is_file() and str(p.relative_to(FIX)) not in IN_TREE)


def pack(out):
    with tarfile.open(out, "w:gz") as t:
        for p in files():
            t.add(p, arcname=str(p.relative_to(FIX)))
    print(f"{out}: {len(files())} files")


def pack_multiyear(src, out):
    with tarfile.open(out, "w:gz") as t:
        t.add(src, arcname=MULTIYEAR)
    print(f"{out}: {sum(1 for p in Path(src).rglob('*') if p.is_file())} files")


def unpack(src):
    with tarfile.open(src) as t:
        members = [m for m in t.getmembers() if m.isfile() and m.name.split("/")[0] in ("cache", "validation", MULTIYEAR) and ".." not in m.name]
        t.extractall(FIX, members=members, filter="data")
    print(f"{len(members)} files into {FIX}")


def status():
    for part in PARTS:
        n = sum(1 for p in (FIX / part).rglob("*") if p.is_file() and str(p.relative_to(FIX)) not in IN_TREE) if (FIX / part).exists() else 0
        print(f"{part:24s} {'present' if n else 'missing'} ({n} files)")
    n = sum(1 for p in (FIX / MULTIYEAR).rglob("*") if p.is_file())
    print(f"{MULTIYEAR:24s} {'present' if n else 'missing'} ({n} files; separate bundle)")


def complete():
    """True if every part of the bundle is present."""
    return all((FIX / part).exists() and any(p.is_file() and str(p.relative_to(FIX)) not in IN_TREE for p in (FIX / part).rglob("*"))
               for part in PARTS)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    {"pack": pack, "unpack": unpack, "status": status, "pack-multiyear": pack_multiyear}[cmd](*sys.argv[2:])
