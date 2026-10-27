import pytest

from orbitsift import cli, config, tiles


def test_toml_overrides_and_unknown_keys(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('site = "807"\n[link]\ndist_max = 90.0\n')
    cfg = config.load(p)
    assert cfg["site"] == "807" and cfg["link"]["dist_max"] == 90.0 and cfg["link"]["dist_min"] == 30.0
    p.write_text("[link]\nnot_a_key = 1\n")
    with pytest.raises(ValueError):
        config.load(p)


def test_cache_dir_override(tmp_path):
    cfg = config.load(None)
    cfg["cache_dir"] = str(tmp_path / "c")
    config.apply(cfg)
    try:
        assert config.cache_dir() == tmp_path / "c"
    finally:
        config.apply(config.load(None))


def test_tiles():
    t = tiles.tile(18.5, -7.5)
    assert t["id"] == "018-08" and t["ra0"] == 18 and t["dec0"] == -8
    assert t["box"][0] < 18 and t["box"][1] > 19 and t["box"][2] == -8.15
    assert tiles.in_core(t, 18.2, -7.9) and not tiles.in_core(t, 19.05, -7.9)
    assert len(tiles.tiles_in(10, 12, -1, 1)) == 4


def test_cli_help():
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0
