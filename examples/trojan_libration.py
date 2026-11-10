"""Reproduce the Neptune-Trojan libration test on known L4 Trojans, offline (after a one-time 32 MB DE440s download).

Elements: JPL SBDB, heliocentric ecliptic J2000, epoch JD 2461200.5 TDB (embedded below). For each
object the nominal orbit plus 20 clones (relative perturbation 1e-6, a chaos check) are integrated for
100 kyr under the Sun and the four giant planets. Expected: 100% L4 librators with libration centres
near 60 deg (validation runs gave 59.7 / 69.9 / 61.9 deg for the three objects below).

    python examples/trojan_libration.py            # 2005 TN53 only, ~1 min
    python examples/trojan_libration.py --all      # all three
"""
import sys

from orbitsift import dynamics, orbit

EPOCH = 2461200.5
TROJANS = {   # a [AU], e, i, node, peri, M [deg]
    "2005 TN53": (30.27173372567155, 0.07037824859610423, 24.99960356378421, 9.304773057031948, 86.41521750627403, 324.8745321844738),
    "2001 QR322": (30.35584598909031, 0.0262186163207767, 1.323274168033858, 151.6046777173173, 166.6732179854637, 90.36094285117987),
    "2006 RJ103": (30.1881311956817, 0.03223764733167953, 8.155042012710174, 120.9386148320725, 18.95731993806003, 285.3944176812714),
}

if __name__ == "__main__":
    names = list(TROJANS) if "--all" in sys.argv else ["2005 TN53"]
    for name in names:
        state = orbit.state_from_elements(*TROJANS[name], EPOCH)
        R = dynamics.libration(EPOCH, dynamics.clones(state, 20), kyr=100)
        s = R["summary"]
        print(f"{name}: L4 {s['frac_L4']:.0%} of {s['n']} orbits, libration centre {s['centre_median']:.1f} deg, "
              f"amplitude {s['amp_median']:.1f} deg ({s['seconds']:.0f} s)")
