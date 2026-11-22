"""confirm: the frozen stack rule (feat.py), the registration bar item by item, the tier order, the rule hash."""
import numpy as np
import pytest

from orbitsift import confirm as cf

RULE = cf.RULE


def _records(n_nights=3, per=2, flux=1.0, err=0.2, shift=(0.0, 0.0), seed=1):
    """Measured records in the survey's format: track 0 carries the source, tracks 1-32 noise; stamps with a Gaussian of
    sigma 1.6 px at the centre (+ shift px)."""
    rng = np.random.default_rng(seed)
    R, Z = {}, {}
    yy, xx = np.mgrid[:51, :51]
    for k in range(n_nights * per):
        e = f"c4d_{k}"
        f = [[flux + rng.normal(0, err), err]] + [[rng.normal(0, err), err] for _ in range(32)]
        R[e] = dict(status="measured", plan=dict(exp=e, night=100 + 10 * (k // per), mid=100.0 + 10 * (k // per) + 0.01 * k),
                    f=f, fwhm=2.355 * 1.6 * 0.263, pixscale=0.263, stamp_xy=[25.0, 25.0], frame_mid=100.0 + k, filt="r",
                    fit=dict(ra=1.0, dec=2.0, snr=6.0, offset=0.2, shape=1.0, mag=22.0, sig=0.1))
        Z[e] = (flux * np.exp(-((xx - 25 - shift[0]) ** 2 + (yy - 25 - shift[1]) ** 2) / (2 * 1.6 ** 2)) + rng.normal(0, 0.05, (51, 51))).astype(np.float32)
    return R, Z


def test_a_source_passes_and_noise_does_not():
    f = cf.features(*_records())
    assert f["nights"] == 3 and f["snr_tot"] > 10 and f["jk"] > 8 and f["off"] < 0.2
    assert cf.stack_rule(f)["passed"]
    g = cf.features(*_records(flux=0.0))
    assert not cf.stack_rule(g)["passed"] and "snr_tot" in cf.stack_rule(g)["failed"]


def test_clip_drops_one_bright_exposure():
    R, Z = _records(flux=0.0, seed=3)
    R["c4d_0"]["f"][0] = [50.0, 0.2]                    # a star under the track on one exposure
    assert len(cf.keep(list(R.values()), 0)) == len(R) - 1
    assert cf.features(R, Z)["snr_tot"] < 5


def test_each_condition_alone():
    base = cf.features(*_records())
    for key, change in (("nights", dict(nights=1)), ("jk", dict(jk=3.9)), ("snr_tot", dict(snr_tot=4.9)),
                        ("centroid", dict(off=1.01))):
        r = cf.stack_rule(dict(base, **change))
        assert not r["passed"] and key in r["failed"], key
    loc = [list(t) for t in base["null"]]
    loc[3][0] = base["snr_tot"] + 0.1                    # a local track brighter than the target
    assert cf.stack_rule(dict(base, null=loc))["failed"] == ["local"]
    nul = [list(t) for t in base["null"]]
    for j in (10, 20):
        nul[j][:2] = [6.0, 5.0]                          # two null tracks meet the flux part
    assert cf.stack_rule(dict(base, null=nul))["failed"] == ["nulls"]
    nul[20][:2] = [0.0, 0.0]
    assert cf.stack_rule(dict(base, null=nul))["passed"]  # one is allowed


def test_centroid_of_a_shifted_stack():
    f = cf.features(*_records(shift=(5.0, 0.0)))         # 5 px = 1.3": the stack centre is off the prediction
    assert abs(f["off"] - 5 * 0.263) < 0.1 and "centroid" in cf.stack_rule(f)["failed"]


def _bar_inputs():
    inp = [dict(ok=True, mid=57000.1 + 400 * k, site="W84", kind="input") for k in range(3)]
    new = [dict(ok=True, mid=57010.1, site="W84", kind="new")]
    J = dict(ok=True, rms=0.08, rms_zero=False, bound=True, a=40.0, a_sig=0.5)
    L = [dict(passed=True, pred_max=0.4)] * 3
    return inp, new, J, L, dict(status="none_found"), dict(status="checked", duplicates=[]), True


def test_bar_items_and_tier_order():
    B = cf.bar(*_bar_inputs())
    assert all(v["ok"] for v in B.values()) and cf.tier(B, None, True) == ("full_bar", [])
    inp, new, J, L, idn, reg, comp = _bar_inputs()
    for key, args in (("3_fit", (inp, new, dict(J, rms=0.129), L, idn, reg, comp)),
                      ("3_fit", (inp, new, dict(J, rms=0.0, rms_zero=True), L, idn, reg, comp)),
                      ("3_fit", (inp, new, dict(J, a_sig=5.0), L, idn, reg, comp)),
                      ("4_arc", (inp, new, J, [dict(passed=False, pred_max=2.12)] + L[1:], idn, reg, comp)),
                      ("2_unused", (inp, [], J, L, idn, reg, comp)),
                      ("5_static", (inp, [dict(new[0], static_positive=1)], J, L, idn, reg, comp)),
                      ("6_identity", (inp, new, J, L, dict(status="known:2026 AP33"), reg, comp)),
                      ("6_identity", (inp, new, J, L, idn, dict(status="not_run"), comp)),
                      ("7_complete", (inp, new, J, L, idn, reg, False))):
        B = cf.bar(*args)
        assert [k for k, v in B.items() if not v["ok"]] == [key], key
    S_pass = dict(passed=True)
    B = cf.bar(inp, [], J, L, idn, reg, comp)                       # no unused night: probable, or the stack's tier
    assert cf.tier(B, None, True)[0] == "probable" and cf.tier(B, S_pass, True)[0] == "stack_confirmed"
    B = cf.bar(inp, new, dict(J, rms=0.129), L, idn, reg, comp)     # rms by a hair: not_confirmed, the item is shown
    t, fails = cf.tier(B, None, True)
    assert t == "not_confirmed" and fails == ["3_fit"] and B["3_fit"]["value"]["rms"] == 0.129
    B = cf.bar(inp, new, J, [dict(passed=False, pred_max=2.12)] + L[1:], idn, reg, comp)
    assert cf.tier(B, None, True)[0] == "not_confirmed"            # a failed LOSO is evidence against, not probable
    two = [inp[0], dict(inp[1])]                                    # two oppositions: 2 unused nights instead of LOSO
    B = cf.bar(two, new, J, [], idn, reg, comp)
    assert [k for k, v in B.items() if not v["ok"]] == ["4_arc"] and cf.tier(B, None, True)[0] == "probable"


def test_verdict_overrides_keep_the_tier():
    J = dict(ok=True, bound=True)
    assert cf.verdict("full_bar", dict(status="known:2014 YA50"), {}, True, J) == "known:2014 YA50"
    assert cf.verdict("not_confirmed", dict(status="none_found"), {}, False, J) == "incomplete"
    assert cf.verdict("stack_confirmed", dict(status="none_found"), {}, False, J) == "stack_confirmed"
    assert cf.verdict("not_confirmed", {}, {}, True, dict(ok=True, bound=False)) == "no_bound_orbit"


def test_rule_hash_and_modified_flag():
    r, p, mod = cf.load_rule()
    assert not mod and p["rule_sha256"] == cf.growth.rule_sha(r)
    r2, _, mod2 = cf.load_rule({"rms_max": 0.13})
    assert mod2 and r2["rms_max"] == 0.13
    with pytest.raises(ValueError, match="unknown"):
        cf.load_rule({"rms_maxx": 1})


def test_findorb_fit_keeping_few_rows_is_redone_seeded(monkeypatch):
    """A Find_Orb fit that keeps < 80 % of the rows is redone from the internal orbit; if it stays below, no fit."""
    calls = []
    good = type("O", (), dict(t0=2460000.5, state=np.array([30.0, 1, 1, 0, 0.003, 0]), bound=True))()

    def fake(rows, rule, backend, weights=None, start=None, seed=None):
        calls.append((backend, seed is not None))
        n = len(rows)
        used = np.ones(n, bool)
        if backend == "findorb" and seed is None:
            used[: n // 2] = False                            # the false minimum: half the rows rejected
        return good, np.full(n, 0.05), used, dict(rms=0.05, a=30.0, a_sig=0.1, backend=backend)
    monkeypatch.setattr(cf, "_fit", fake)
    rows = [dict(ra=1.0, dec=2.0, mid=57000.0 + k, sig=0.1, site="W84") for k in range(10)]
    J = cf.joint(rows, cf.RULE, "findorb")
    assert J["ok"] and J["used"] == 10 and ("findorb", True) in calls
    monkeypatch.setattr(cf, "_fit", lambda rows, rule, backend, **k: fake(rows, rule, backend))   # seeding does not help
    assert not cf.joint(rows, cf.RULE, "findorb")["ok"]
