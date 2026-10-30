"""Example OrbitSift plugin: a CSV exporter and a flag-only vetter.

Install it next to orbitsift (``pip install ./examples/plugin``), then:

    orbitsift plugins                                   # both listed as ok
    orbitsift export 018-08_vet.json -o links.csv --format csv
    orbitsift run --tile 18.5 -7.5                      # vet output gains vet.plugins.four_nights
"""
import csv


class CsvExporter:
    """One row per detection of the surviving links of a ``vet`` output (all links of a ``link`` output)."""
    api_version = 1

    def export(self, doc, path, cfg):
        n = 0
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["link", "ra", "dec", "mjd", "V", "object_id"])
            for k, l in enumerate(doc["links"]):
                if l.get("vet", {}).get("survives", True):
                    for (ra, dec, mjd, V), oid in zip(l["det"], l["ids"]):
                        w.writerow([k, f"{ra:.7f}", f"{dec:.7f}", f"{mjd:.6f}", f"{V:.2f}", oid])
                        n += 1
        return {"rows": n}


class FourNights:
    """Flags links with only four nights (no veto): they are mostly chance alignments, five or more are reliable."""
    api_version = 1

    def check(self, link, ctx):
        return {"veto": False, "flags": ["four_nights"] if link["nights"] <= 4 else []}
