# Plugins

A plugin is an installed Python distribution that declares
[entry points](https://packaging.python.org/en/latest/specifications/entry-points/) in one of four
groups. OrbitSift finds them with the standard library (`importlib.metadata`); there is no plugin
framework to install. The entry-point name is the plugin's name. A complete example (a CSV exporter
and a flag-only vetter, about 40 lines) is in [examples/plugin](../examples/plugin).

```toml
# the plugin's pyproject.toml
[project.entry-points."orbitsift.exporters"]
csv = "orbitsift_csv:CsvExporter"

[project.entry-points."orbitsift.vetters"]
four_nights = "orbitsift_csv:FourNights"
```

Each entry point names an object, or a class that is called with no arguments. It must have
`api_version = 1` (`orbitsift.plugins.API_VERSION`) and the methods of its kind. A plugin with another
API version, a missing method or an import error is not loaded; `orbitsift plugins` lists it with the
reason, and nothing else is affected.

| Group | Methods | Used by |
|---|---|---|
| `orbitsift.sources` | `detections(box) -> dict` of equal-length arrays `ra`, `dec` (deg), `mjd` (UTC), `V`, `night` (int), `id` (str), static sources already removed, as `catalog.detections` | `orbitsift link --source NAME` |
| `orbitsift.vetters` | `check(link, ctx) -> dict` with optional `veto` (bool), `reason`, `flags`, any other JSON values | `vet`, `run` (every installed vetter, after the core checks) |
| `orbitsift.commands` | `add_arguments(parser)`, `run(args, cfg) -> dict` with a `verdict`; optional attribute `help` | `orbitsift NAME ...` |
| `orbitsift.exporters` | `export(doc, path, cfg) -> dict` | `orbitsift export INPUT -o FILE --format NAME` |

The protocols, with their docstrings, are in `src/orbitsift/plugins.py` (`Source`, `Vetter`,
`Command`, `Exporter`).

The first official plugin is [plugins/satellites](../plugins/satellites): two commands (`satfit`, `satmoons`) for objects
bound to a giant planet, with their heavy dependencies (REBOUND, the DE440s kernel) kept out of the core.

## When to write a plugin

If a user asks for something OrbitSift does only in part or not at all and you (person or agent) build the solution
(a script, a fit, a check), propose turning it into a plugin (source, vetter, command or exporter) and publishing it:
others with the same problem can use it. Ask the user first and publish nothing on your own; a plugin carries no data,
positions or orbits of undesignated objects (tests and examples use synthetic or designated ones). `satellites` began
this way, as the scripts of one check of a possible satellite of Jupiter.

## Rules

- **Vetters only add.** A vetter gets a copy of the link (with the core `vet` block) and of the
  document's other fields (`ctx`: box, site, params, tile). Its result is stored in
  `vet.plugins[name]`; a true `veto` adds `plugin_<name>` to the link's vetoes and clears `survives`.
  It cannot remove a core veto. To drop a core check, the user turns it off explicitly
  (`--no-static`, `--no-kepler`) and the vetter can replace it. A vetter that raises is recorded as
  `{"error": ...}` and does not veto.
- **Sources feed the linker only.** The core vetoes use NSC DR2 data (single-night objects, exposure
  depths and seeing), so `vet` refuses links from another source; a source plugin brings its own vetter.
- **Commands** get `--json`, `--dry-run` and `--force` from the core and should honour `args.dry_run`.
  A command whose name is taken by a core command is not added (status `conflict`).
- **Nothing leaves the machine.** Exporters write files; no plugin kind submits anything. Do not add a
  submission step to a plugin.
- **Results are JSON.** Returned dicts go into the `--json` output and the output files: use plain
  numbers, strings, lists and dicts.
- Installed vetters and sources are part of the inputs key of the outputs they affect, so installing
  or upgrading one makes `vet`/`run` recompute.

## Try the example

```bash
pip install ./examples/plugin
orbitsift plugins
orbitsift run --tile 18.5 -7.5 --outdir quick          # links gain vet.plugins.four_nights
orbitsift export quick/018-08_vet.json -o links.csv --format csv
```
